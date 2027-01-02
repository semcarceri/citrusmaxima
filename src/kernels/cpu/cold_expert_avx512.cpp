#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
// CitrusMaxima CPU cold-expert engine + mapped-pinned lock-free atomic
// doorbell. Phase 8F: nproc-aware worker pool + runtime CPUID ISA dispatch to
// AVX-512 VNNI / AVX2+FMA+F16C / scalar backends (cold_expert_backend_*.cpp).
// Worker threads are pinned to the first logical CPU of physical cores 1..N-1
// (physical core 0 reserved for the GPU/CUDA runtime); on the 8-physical-core
// reference host this reproduces the previous 7 workers pinned to cores 1..7.

#include "kernels/cpu/cold_expert_avx512.h"

#include "common/cpu_dispatch.h"
#include "common/half.h"
#include "format/gguf_loader.h"
#include "kernels/cpu/cold_expert_kernels.h"

#include <cuda_runtime.h>
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <time.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace q4 {

namespace {

static constexpr int kMaxWorkers = 64;  // upper bound on cold worker threads
constexpr int kMaxBatch = cold::kMaxBatch;
constexpr size_t kMatElems = 2048ull * 512ull;            // 1,048,576
constexpr size_t kInt8WeightBytes = 3ull * kMatElems;     // 3,145,728 B per expert
constexpr size_t kInt8MetaPerMatrix = kMatElems / 128;    // 8192
constexpr size_t kInt8MetaPerExpert = 3 * kInt8MetaPerMatrix;  // 24576
constexpr size_t kInt8ExpertBytes =
    kInt8WeightBytes + kInt8MetaPerExpert * (sizeof(uint16_t) + sizeof(int16_t));
constexpr int kNumExperts = 256;

#define COLD_CUDA_TRY(expr)                                                              \
    do {                                                                                 \
        cudaError_t cold_err__ = (expr);                                                 \
        if (cold_err__ != cudaSuccess) {                                                 \
            throw std::runtime_error(std::string(#expr " failed: ") + cudaGetErrorString(cold_err__)); \
        }                                                                                \
    } while (0)

// ---------------------------------------------------------------------------
// CPU topology pinning: map physical core_id 0..7 to its first logical CPU.
// ---------------------------------------------------------------------------
bool pin_thread_to_cpu(int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    return pthread_setaffinity_np(pthread_self(), sizeof(set), &set) == 0;
}

int cpu_for_physical_core(int core) {
    for (int cpu = 0; cpu < 256; ++cpu) {
        char path[128];
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/core_id", cpu);
        FILE* f = std::fopen(path, "r");
        if (!f) break;
        int cid = -1;
        if (std::fscanf(f, "%d", &cid) != 1) cid = -1;
        std::fclose(f);
        if (cid == core) return cpu;
    }
    if (core >= 0 && core < cpu_detail::logical_cpus()) return core;
    return -1;
}

// ---- Phase 8F: backend-driven packing helpers ----
static void pack_exl3_matrix_full(const cold::Backend* be, const Exl3MatrixHost& m,
                                  int8_t* out_w, uint16_t* out_sc, int16_t* out_rs) {
    const int TO = m.O / 16;
    const int NB = m.I / 128;
    const size_t entries = size_t(TO) * size_t(NB) * 16;
    std::vector<float> bmax(entries, 0.0f);
    std::vector<float> winv(entries, 0.0f);
    std::vector<int32_t> rsum32(entries, 0);
    be->decode_matrix_to_int8_packed_range(m, out_w, out_sc, out_rs, 0, TO, bmax.data(),
                                           winv.data(), rsum32.data());
}

// Dequantize one raw GGUF expert matrix [O][I] (rows = output dim), apply the
// normalized FWHT128 to each input 128-block per row and to each output
// 128-row group per column (H*W*H), then pack to INT8-VNNI.
static void pack_gguf_matrix_hwh(const cold::Backend* be, uint32_t type, const uint8_t* raw,
                                 int O, int I, std::vector<float>& wbuf, int8_t* out_weights,
                                 uint16_t* out_scales, int16_t* out_rowsums) {
    const uint64_t rb = gguf_row_bytes(type, uint64_t(I));
    if (rb == 0)
        throw std::runtime_error("cold_pack_expert_fp32_int8: unsupported GGUF type " +
                                 std::to_string(type));
    wbuf.resize(size_t(O) * size_t(I));
    float* W = wbuf.data();
    for (int o = 0; o < O; ++o) {
        float* row = W + size_t(o) * I;
        gguf_dequant_row(type, raw + uint64_t(o) * rb, I, row);
        for (int b = 0; b < I; b += 128) be->fwht128(row + b);
    }
    alignas(64) float col[128];
    for (int og = 0; og < O; og += 128) {
        for (int i = 0; i < I; ++i) {
            for (int k = 0; k < 128; ++k) col[k] = W[size_t(og + k) * I + i];
            be->fwht128(col);
            for (int k = 0; k < 128; ++k) W[size_t(og + k) * I + i] = col[k];
        }
    }
    be->quantize_f32_matrix_to_int8_packed(W, O, I, out_weights, out_scales, out_rowsums);
}

static std::vector<int> worker_pin_cpus(int n_workers) {
    std::vector<int> pin = auto_cold_worker_cpus(n_workers);
    pin.resize(size_t(n_workers), -1);
    return pin;
}


}  // namespace

struct ColdExpertEngine {
    const cold::Backend* be = nullptr;    // runtime-selected ISA backend
    int n_workers = 0;                    // nproc-aware worker count
    const ExpertHost* experts = nullptr;  // pooled or Layer-0 expert views
    int n_experts = 0;
    int trunk_slots = 0;     // layers 0..39 slot count (40 * cold_per_layer)
    int mtp_slot_base = -1;  // trunk_slots when layer-40 MTP is enabled, else -1
    int mtp_slots = 0;       // 256 when layer-40 MTP is enabled, else 0
    ColdDoorbell* doorbell_host = nullptr;
    ColdDoorbell* doorbell_dev = nullptr;
    int8_t* int8_weights = nullptr;
    uint16_t* int8_wscales = nullptr;
    int16_t* int8_rowsums = nullptr;
    // Phase 7B-2d2: externally owned row-major FP16 GGUF cold pool (null for
    // EXL3 loads). Used only by kColdModeFp16 tasks.
    const uint16_t* fp16_weights = nullptr;
    bool owns_int8 = true;
    bool int8_ready = false;
    // P5L-1: per-job hoisted split-mode activations (quantized u8 + block scales).
    // Layout per projection: gate [N][2048], up [N][2048], down [N][512] bytes;
    // sx gate [N][16], up [N][16], down [N][4] floats. Indexed by ColdSlot job.
    uint8_t* split_act = nullptr;
    float* split_sx = nullptr;
    // Optional Q4_COLD_STATS=1 diagnostics (task/route/ns histograms by M).
    bool cold_stats = false;
    std::atomic<uint64_t> st_tasks[kMaxBatch + 1];
    std::atomic<uint64_t> st_routes[kMaxBatch + 1];
    std::atomic<uint64_t> st_ns[kMaxBatch + 1];
    std::atomic<bool> armed{false};
    std::atomic<bool> quit{false};
    std::atomic<int> ready{0};
    std::atomic<int> wake_ack{0};
    std::atomic<int> sleep_ack{0};
    std::mutex mu;
    std::condition_variable cv;
    // Parallel repack batch state (host -> armed workers).
    std::vector<ColdRepackJob> repack_jobs;
    std::atomic<uint32_t> repack_seq{0};
    std::atomic<uint32_t> repack_next_chunk{0};
    std::atomic<uint32_t> repack_done_chunks{0};
    std::atomic<int> repack_workers_done{0};
    std::atomic<int> repack_pending{0};
    int repack_total_chunks = 0;
    struct Worker {
        ColdExpertEngine* eng = nullptr;
        int pin_cpu = -1;
        pthread_t tid{};
        cold::Scratch* sc = nullptr;
        uint32_t last_repack_seq = 0;
    };
    Worker workers[kMaxWorkers];
};

namespace {

constexpr int kRepackTbSplits = 8;
constexpr int kRepackChunksPerJob = 3 * kRepackTbSplits;  // gate/up/down split over tb
constexpr int kRepackMaxEntries = 1024;  // (TO/splits)*NB*16 = 4*16*16 == 16*4*16

// P5L-1: allocate per-job hoisted split-mode activation buffers and parse the
// optional Q4_COLD_STATS=1 diagnostic enable. Throws on allocation failure.
static void init_engine_extras(ColdExpertEngine* e) {
    for (int m = 0; m <= kMaxBatch; ++m) {
        e->st_tasks[m].store(0, std::memory_order_relaxed);
        e->st_routes[m].store(0, std::memory_order_relaxed);
        e->st_ns[m].store(0, std::memory_order_relaxed);
    }
    const char* se = std::getenv("Q4_COLD_STATS");
    e->cold_stats = (se && se[0] == '1');
    const size_t act_bytes = size_t(kColdMaxEntries) * (2048ull + 2048ull + 512ull);
    const size_t sx_elems = size_t(kColdMaxEntries) * (16ull + 16ull + 4ull);
    e->split_act = nullptr;
    e->split_sx = nullptr;
    if (posix_memalign(reinterpret_cast<void**>(&e->split_act), 64, act_bytes) != 0) {
        e->split_act = nullptr;
        throw std::runtime_error("posix_memalign split_act failed");
    }
    if (posix_memalign(reinterpret_cast<void**>(&e->split_sx), 64,
                       sx_elems * sizeof(float)) != 0) {
        std::free(e->split_act);
        e->split_act = nullptr;
        e->split_sx = nullptr;
        throw std::runtime_error("posix_memalign split_sx failed");
    }
}

static void free_engine_extras(ColdExpertEngine* e) {
    if (!e) return;
    std::free(e->split_act);
    std::free(e->split_sx);
    e->split_act = nullptr;
    e->split_sx = nullptr;
}

static void dump_cold_stats(const ColdExpertEngine* e) {
    if (!e || !e->cold_stats) return;
    uint64_t total_t = 0, total_r = 0, total_ns = 0;
    std::fprintf(stderr, "COLD_STATS prefill int8 tasks by M:\n");
    for (int m = 1; m <= kMaxBatch; ++m) {
        const uint64_t t = e->st_tasks[m].load(std::memory_order_relaxed);
        const uint64_t r = e->st_routes[m].load(std::memory_order_relaxed);
        const uint64_t ns = e->st_ns[m].load(std::memory_order_relaxed);
        total_t += t; total_r += r; total_ns += ns;
        if (t) {
            std::fprintf(stderr, "  M=%2d tasks=%8llu routes=%8llu avg_us=%.2f total_ms=%.1f\n",
                         m, (unsigned long long)t, (unsigned long long)r,
                         ns ? double(ns) / 1e3 / double(t) : 0.0, double(ns) / 1e6);
        }
    }
    std::fprintf(stderr,
                 "COLD_STATS TOTAL tasks=%llu routes=%llu sum_task_ms=%.1f avg_task_us=%.2f\n",
                 (unsigned long long)total_t, (unsigned long long)total_r,
                 double(total_ns) / 1e6,
                 total_t ? double(total_ns) / 1e3 / double(total_t) : 0.0);
}

static void execute_repack_chunk(ColdExpertEngine* e, int job_idx, int chunk) {
    const ColdRepackJob& job = e->repack_jobs[size_t(job_idx)];
    if (!job.expert || job.slot < 0) return;
    const int mat = chunk / kRepackTbSplits;
    const int split = chunk % kRepackTbSplits;
    const Exl3MatrixHost& m =
        (mat == 0) ? job.expert->gate : ((mat == 1) ? job.expert->up : job.expert->down);
    const int TO = m.O / 16;
    const int NB = m.I / 128;
    const int per = (TO + kRepackTbSplits - 1) / kRepackTbSplits;
    const int tb_lo = split * per;
    const int tb_hi = std::min(TO, tb_lo + per);
    if (tb_lo >= tb_hi) return;
    const size_t woff = size_t(job.slot) * kInt8WeightBytesPerExpert + size_t(mat) * kMatElems;
    const size_t moff =
        size_t(job.slot) * kInt8MetaPerExpert + size_t(mat) * kInt8MetaPerMatrix;
    alignas(64) float bmax[kRepackMaxEntries];
    alignas(64) float winv[kRepackMaxEntries];
    alignas(64) int32_t rsum[kRepackMaxEntries];
    const int entries = (tb_hi - tb_lo) * NB * 16;
    if (entries > kRepackMaxEntries) {
        // Unreachable for Qwen4 shapes (gate/up 32 tb, down 128 tb); keep safe.
        std::vector<float> bmaxv(size_t(entries), 0.0f);
        std::vector<float> winvv(size_t(entries), 0.0f);
        std::vector<int32_t> rsumv(size_t(entries), 0);
        e->be->decode_matrix_to_int8_packed_range(m, e->int8_weights + woff,
                                                  e->int8_wscales + moff,
                                                  e->int8_rowsums + moff, tb_lo, tb_hi,
                                                  bmaxv.data(), winvv.data(), rsumv.data());
        return;
    }
    e->be->decode_matrix_to_int8_packed_range(m, e->int8_weights + woff,
                                              e->int8_wscales + moff,
                                              e->int8_rowsums + moff, tb_lo, tb_hi, bmax, winv,
                                              rsum);
}

static void process_repack_batch(ColdExpertEngine* e) {
    const uint32_t total = uint32_t(e->repack_total_chunks);
    for (;;) {
        const uint32_t c = e->repack_next_chunk.fetch_add(1, std::memory_order_acq_rel);
        if (c >= total) break;
        execute_repack_chunk(e, int(c / kRepackChunksPerJob), int(c % kRepackChunksPerJob));
        std::atomic_thread_fence(std::memory_order_release);
        e->repack_done_chunks.fetch_add(1, std::memory_order_acq_rel);
    }
    e->repack_workers_done.fetch_add(1, std::memory_order_release);
}

static void execute_direct_single(ColdExpertEngine* e, cold::Scratch& sc, ColdSlot* s, int job) {
    ColdDoorbell* d = e->doorbell_host;
    const int expert = s->job_expert[job];
    if (!e->experts || expert < 0 || expert >= e->n_experts) return;
    const ExpertHost& ex = e->experts[expert];
    const float* xin[1] = {d->x_host + size_t(s->job_token[job]) * 2048};
    float* out[1] = {d->partial_host + size_t(s->job_orig[job]) * 2048};
    float wgt[1];
    std::memcpy(&wgt[0], &s->job_weight_bits[job], sizeof(float));
    e->be->expert_forward_direct(1, ex, sc, xin, out, wgt);
}

// P2c split INT8-VNNI subtask: op 0..3 = gate 128-row blocks, 4..7 = up
// 128-row blocks, 8..14 = down output chunks (blocks 3,2,2,2,2,2,3 of 128
// rows). The 8th gate/up finisher computes SwiGLU + down input rotation; down
// tasks wait on job_phase2_ready.
//
// P5L-1 hoist: the full 2048-element gate/up rotate_suh_fwht128 + INT8
// quantization (and the 512-element down quantization) is computed ONCE per
// (job, projection) by the first subtask that claims it (phase1_done high
// bits) and shared through engine-owned per-job buffers instead of being
// recomputed by every one of the 4+4+7 subtasks. Bit-identical to the
// unhoisted per-subtask path (same operations, same fma order).
static void execute_split_subtask(ColdExpertEngine* e, cold::Scratch& sc, ColdSlot* s, int job,
                                  int op, bool xf16, bool of16) {
    ColdDoorbell* d = e->doorbell_host;
    const int expert = s->job_expert[job];
    if (!e->experts || !e->int8_ready || expert < 0 || expert >= e->n_experts) return;
    const ExpertHost& ex = e->experts[expert];
    const size_t eo = size_t(expert) * kInt8WeightBytes;
    const size_t mo = size_t(expert) * kInt8MetaPerExpert;
    const int8_t* wg = e->int8_weights + eo;
    const int8_t* wu = wg + kMatElems;
    const int8_t* wd = wu + kMatElems;
    const uint16_t* sg = e->int8_wscales + mo;
    const uint16_t* su = sg + kInt8MetaPerMatrix;
    const uint16_t* sd = su + kInt8MetaPerMatrix;
    const int16_t* gs = e->int8_rowsums + mo;
    const int16_t* us = gs + kInt8MetaPerMatrix;
    const int16_t* ds = us + kInt8MetaPerMatrix;
    const int token = s->job_token[job];
    const float* xin = xf16 ? nullptr
                            : d->x_host + size_t(token) * 2048;
    const uint16_t* xin16 = xf16 ? reinterpret_cast<const uint16_t*>(d->x_host) +
                                       size_t(token) * 2048
                                 : nullptr;
    float* g = d->split_g + size_t(job) * 512;
    float* u = d->split_u + size_t(job) * 512;
    float* xd = d->split_xd + size_t(job) * 512;
    // Per-job hoisted activation slices (offset layout documented in engine).
    const size_t jb = size_t(job);
    uint8_t* const gq = e->split_act + jb * 2048;
    uint8_t* const uq = e->split_act + size_t(kColdMaxEntries) * 2048 + jb * 2048;
    uint8_t* const dq = e->split_act + size_t(kColdMaxEntries) * 4096 + jb * 512;
    float* const gsx = e->split_sx + jb * 16;
    float* const usx = e->split_sx + size_t(kColdMaxEntries) * 16 + jb * 16;
    float* const dsx = e->split_sx + size_t(kColdMaxEntries) * 32 + jb * 4;
    constexpr int32_t kGateClaimed = 1 << 8;
    constexpr int32_t kGateReady = 1 << 9;
    constexpr int32_t kUpClaimed = 1 << 10;
    constexpr int32_t kUpReady = 1 << 11;
    if (op < 8) {
        const bool is_up = op >= 4;
        const int block = op & 3;
        const uint16_t* suh = is_up ? ex.up.suh : ex.gate.suh;
        uint8_t* qbuf = is_up ? uq : gq;
        float* sxb = is_up ? usx : gsx;
        std::atomic_ref<int32_t> phase(s->job_phase1_done[job]);
        const int claim = is_up ? kUpClaimed : kGateClaimed;
        const int ready = is_up ? kUpReady : kGateReady;
        if ((phase.fetch_or(claim, std::memory_order_acq_rel) & claim) == 0) {
            if (xf16)
                e->be->rotate_suh_fwht128_f16(xin16, suh, 2048, sc.xrot);
            else
                e->be->rotate_suh_fwht128(xin, suh, 2048, sc.xrot);
            e->be->quantize_act_to_buf(sc.xrot, 2048, qbuf, sxb);
            phase.fetch_or(ready, std::memory_order_release);
        } else {
            while ((phase.load(std::memory_order_acquire) & ready) == 0) _mm_pause();
        }
        const int8_t* wm = is_up ? wu : wg;
        const uint16_t* sm = is_up ? su : sg;
        const int16_t* rm = is_up ? us : gs;
        e->be->int8_linear_q_m1(wm, rm, sm, 2048, block * 8, 8, qbuf, sxb, sc.ytmp);
        e->be->scale_svh_fwht128(sc.ytmp, 128,
                                 (is_up ? ex.up.svh : ex.gate.svh) + block * 128);
        float* dst = (is_up ? u : g) + block * 128;
        std::memcpy(dst, sc.ytmp, 128 * sizeof(float));
        std::atomic_thread_fence(std::memory_order_release);
        const int old = phase.fetch_add(1, std::memory_order_acq_rel);
        if ((old & 0xFF) == 7) {
            float* h = sc.h;
            for (int i = 0; i < 512; ++i) {
                const float gv = g[i];
                h[i] = (gv / (1.0f + std::exp(-gv))) * u[i];
            }
            e->be->rotate_suh_fwht128(h, ex.down.suh, 512, xd);
            e->be->quantize_act_to_buf(xd, 512, dq, dsx);
            std::atomic_thread_fence(std::memory_order_release);
            std::atomic_ref<int32_t>(s->job_phase2_ready[job])
                .store(1, std::memory_order_release);
        }
        return;
    }
    while (std::atomic_ref<int32_t>(s->job_phase2_ready[job]).load(std::memory_order_acquire) == 0)
        _mm_pause();
    static constexpr int kDownEdge[8] = {0, 3, 5, 7, 9, 11, 13, 16};
    const int chunk = op - 8;
    const int b0 = kDownEdge[chunk];
    const int b1 = kDownEdge[chunk + 1];
    const int nrows = (b1 - b0) * 128;
    (void)xd;
    e->be->int8_linear_q_m1(wd, ds, sd, 512, b0 * 8, (b1 - b0) * 8, dq, dsx, sc.ytmp);
    e->be->scale_svh_fwht128(sc.ytmp, nrows, ex.down.svh + b0 * 128);
    float wgt;
    std::memcpy(&wgt, &s->job_weight_bits[job], sizeof(float));
    const int orig = s->job_orig[job];
    if (of16) {
        alignas(64) float tmp[384];
        for (int i = 0; i < nrows; ++i) tmp[i] = sc.ytmp[i] * wgt;
        // FP16 partial rows keep the FP32 8 KiB row stride (4096 halves) so
        // compact rows never overlap other routes' float rows in partial_host.
        uint16_t* out16 = reinterpret_cast<uint16_t*>(d->partial_host) +
                          size_t(orig) * 4096 + size_t(b0) * 128;
        e->be->f32_to_f16_host(tmp, out16, nrows);
    } else {
        float* out = d->partial_host + size_t(orig) * 2048 + b0 * 128;
        for (int i = 0; i < nrows; ++i) out[i] = sc.ytmp[i] * wgt;
    }
}

// Wave 8B I2: cooperative 15-subtask FP16 GGUF cold expert. Output rows only
// are split across the 7 pinned workers (never K), so every output row keeps
// the exact per-row K-loop order and _mm512_reduce_add_ps tree of
// expert_forward_fp16_m M=1 -> bit-identical partial_host rows. Duplicate
// cold-expert entries within a layer (same expert across verify tokens) are
// grouped so each weight row is read once for all tokens in the group.
static void execute_fp16_split_subtask(ColdExpertEngine* e, cold::Scratch& sc, ColdSlot* s,
                                       int task_idx) {
    (void)sc;
    ColdDoorbell* d = e->doorbell_host;
    if (!e->fp16_weights) return;
    const int ncl = s->n_entries;
    if (ncl <= 0) return;
    constexpr int kMaxSplitJobs = 256;
    if (ncl > kMaxSplitJobs) return;
    int uniq_exp[kMaxSplitJobs];
    int grp_leader[kMaxSplitJobs];
    int grp_of[kMaxSplitJobs];
    int U = 0;
    for (int j = 0; j < ncl; ++j) {
        const int ex = s->job_expert[j];
        int g = -1;
        for (int k = 0; k < U; ++k) {
            if (uniq_exp[k] == ex) {
                g = k;
                break;
            }
        }
        if (g < 0) {
            g = U;
            uniq_exp[U] = ex;
            grp_leader[U] = j;
            ++U;
        }
        grp_of[j] = g;
    }
    // Extra tasks (ncl*15 - U*15) are no-ops; GPU still waits for all
    // ncl*15 done_tasks entries.
    if (task_idx >= U * kColdSplitSubTasks) return;
    const int g = task_idx / kColdSplitSubTasks;
    const int op = task_idx % kColdSplitSubTasks;
    const int leader = grp_leader[g];
    const int expert = uniq_exp[g];
    if (expert < 0 || expert >= e->n_experts) return;
    int mjobs[kMaxSplitJobs];
    int M = 0;
    for (int j = 0; j < ncl; ++j)
        if (grp_of[j] == g) mjobs[M++] = j;
    const float* xptrs[kMaxSplitJobs];
    float* yptrs[kMaxSplitJobs];
    const size_t eoff = size_t(expert) * size_t(kFp16ExpertElems);
    const uint16_t* wg = e->fp16_weights + eoff;
    const uint16_t* wu = wg + size_t(512) * 2048;
    const uint16_t* wd = wu + size_t(512) * 2048;
    if (op < 8) {
        // 7 balanced gate+up chunks (ops 0..6) run in parallel on the 7
        // workers; op 7 is a zero-work phasing slot so the first finisher can
        // immediately advance the phase counter and queue down work. Any of
        // ops 0..7 that observes old==7 finalizes SwiGLU -> xd.
        static constexpr int kGateUpEdge[8] = {0, 74, 147, 220, 293, 366, 439, 512};
        if (op < 7) {
            const int o0 = kGateUpEdge[op];
            const int nrows = kGateUpEdge[op + 1] - o0;
            for (int m = 0; m < M; ++m) {
                const int j = mjobs[m];
                xptrs[m] = d->x_host + size_t(s->job_token[j]) * 2048;
                yptrs[m] = d->split_g + size_t(j) * 512 + o0;
            }
            e->be->fp16_linear_row_range(wg, 2048, o0, nrows, M, xptrs, yptrs);
            for (int m = 0; m < M; ++m) {
                yptrs[m] = d->split_u + size_t(mjobs[m]) * 512 + o0;
            }
            e->be->fp16_linear_row_range(wu, 2048, o0, nrows, M, xptrs, yptrs);
        }
        std::atomic_thread_fence(std::memory_order_release);
        std::atomic_ref<int32_t> phase(s->job_phase1_done[leader]);
        const int old = phase.fetch_add(1, std::memory_order_acq_rel);
        if ((old & 0xFF) == 7) {
            for (int m = 0; m < M; ++m) {
                const int j = mjobs[m];
                const float* gbuf = d->split_g + size_t(j) * 512;
                const float* ubuf = d->split_u + size_t(j) * 512;
                float* xdbuf = d->split_xd + size_t(j) * 512;
                for (int i = 0; i < 512; ++i) {
                    const float gv = gbuf[i];
                    xdbuf[i] = (gv / (1.0f + std::exp(-gv))) * ubuf[i];
                }
            }
            std::atomic_thread_fence(std::memory_order_release);
            std::atomic_ref<int32_t>(s->job_phase2_ready[leader])
                .store(1, std::memory_order_release);
        }
        return;
    }
    while (std::atomic_ref<int32_t>(s->job_phase2_ready[leader])
               .load(std::memory_order_acquire) == 0)
        _mm_pause();
    // 7 balanced output-row chunks over the 2048 down rows (rows are
    // independent; each row keeps the identical K order/reduction).
    static constexpr int kDownEdge[8] = {0, 293, 586, 879, 1172, 1465, 1758, 2048};
    const int chunk = op - 8;
    const int b0 = kDownEdge[chunk];
    const int b1 = kDownEdge[chunk + 1];
    const int nrows = b1 - b0;
    for (int m = 0; m < M; ++m) {
        const int j = mjobs[m];
        xptrs[m] = d->split_xd + size_t(j) * 512;
        yptrs[m] = d->partial_host + size_t(s->job_orig[j]) * 2048 + size_t(b0);
    }
    e->be->fp16_linear_row_range(wd, 512, b0, nrows, M, xptrs, yptrs);
    for (int m = 0; m < M; ++m) {
        const int j = mjobs[m];
        float wgt;
        std::memcpy(&wgt, &s->job_weight_bits[j], sizeof(float));
        float* out = yptrs[m];
        for (int i = 0; i < nrows; ++i) out[i] *= wgt;
    }
}

void execute_task(ColdExpertEngine* e, cold::Scratch& sc, ColdSlot* s, int task_idx, int mode_raw,
                  bool xf16, bool of16) {
    ColdDoorbell* d = e->doorbell_host;
    const int mode0 = mode_raw & kColdModeBaseMask;
    const int b = s->task_offset[task_idx];
    const int en = s->task_offset[task_idx + 1];
    const int n_entries = en - b;
    if (n_entries <= 0) return;
    const int expert = s->entry_expert[b];
    if (!e->experts || expert < 0 || expert >= e->n_experts) return;
    const ExpertHost& ex = e->experts[expert];
    if (mode0 == kColdModeDirectExl3) {
        // Direct EXL3 decode templates cover M<=8; slice larger tasks.
        for (int base = 0; base < n_entries; base += 8) {
            const int M = std::min(8, n_entries - base);
            const float* xin[8];
            float* out[8];
            float wgt[8];
            for (int i = 0; i < M; ++i) {
                const int ei = b + base + i;
                xin[i] = d->x_host + size_t(s->entry_token[ei]) * 2048;
                out[i] = d->partial_host + size_t(s->entry_orig[ei]) * 2048;
                std::memcpy(&wgt[i], &s->entry_weight_bits[ei], sizeof(float));
            }
            e->be->expert_forward_direct(M, ex, sc, xin, out, wgt);
        }
        return;
    }
    if (mode0 == kColdModeFp16) {
        if (!e->fp16_weights) return;
        const size_t eoff = size_t(expert) * size_t(kFp16ExpertElems);
        const uint16_t* wg = e->fp16_weights + eoff;
        const uint16_t* wu = wg + size_t(512) * 2048;
        const uint16_t* wd = wu + size_t(512) * 2048;
        // FP16 backend dispatch covers M=1..16: keep the 16-entry cap even
        // though kMaxBatch is 32 for the INT8-VNNI path.
        constexpr int kFp16MaxBatch = 16;
        for (int base = 0; base < n_entries; base += kFp16MaxBatch) {
            const int M = std::min(kFp16MaxBatch, n_entries - base);
            const float* xin[kFp16MaxBatch];
            float* out[kFp16MaxBatch];
            float wgt[kFp16MaxBatch];
            for (int i = 0; i < M; ++i) {
                const int ei = b + base + i;
                xin[i] = d->x_host + size_t(s->entry_token[ei]) * 2048;
                out[i] = d->partial_host + size_t(s->entry_orig[ei]) * 2048;
                std::memcpy(&wgt[i], &s->entry_weight_bits[ei], sizeof(float));
            }
            e->be->expert_forward_fp16(M, wg, wu, wd, sc, xin, out, wgt);
        }
        return;
    }
    if (!e->int8_ready) return;
    const size_t eo = size_t(expert) * kInt8WeightBytes;
    const size_t mo = size_t(expert) * kInt8MetaPerExpert;
    const int8_t* wg = e->int8_weights + eo;
    const int8_t* wu = wg + kMatElems;
    const int8_t* wd = wu + kMatElems;
    const uint16_t* sg = e->int8_wscales + mo;
    const uint16_t* su = sg + kInt8MetaPerMatrix;
    const uint16_t* sd = su + kInt8MetaPerMatrix;
    const int16_t* gs = e->int8_rowsums + mo;
    const int16_t* us = gs + kInt8MetaPerMatrix;
    const int16_t* ds = us + kInt8MetaPerMatrix;
    for (int base = 0; base < n_entries; base += kMaxBatch) {
        const int M = std::min(kMaxBatch, n_entries - base);
        const float* xin[kMaxBatch];
        float* out[kMaxBatch];
        float wgt[kMaxBatch];
        const uint16_t* xhost16 = reinterpret_cast<const uint16_t*>(d->x_host);
        for (int i = 0; i < M; ++i) {
            const int ei = b + base + i;
            if (xf16)
                xin[i] = reinterpret_cast<const float*>(
                    xhost16 + size_t(s->entry_token[ei]) * 2048);
            else
                xin[i] = d->x_host + size_t(s->entry_token[ei]) * 2048;
            out[i] = d->partial_host + size_t(s->entry_orig[ei]) * 2048;
            std::memcpy(&wgt[i], &s->entry_weight_bits[ei], sizeof(float));
        }
        const bool st = e->cold_stats;
        auto t0 = st ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        e->be->expert_forward_int8(M, xf16, of16, ex, wg, wu, wd, sg, su, sd, gs, us, ds,
                                   sc, xin, out, wgt);
        if (st) {
            const auto t1 = std::chrono::steady_clock::now();
            const uint64_t ns = uint64_t(
                std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
            e->st_tasks[M].fetch_add(1, std::memory_order_relaxed);
            e->st_routes[M].fetch_add(uint64_t(M), std::memory_order_relaxed);
            e->st_ns[M].fetch_add(ns, std::memory_order_relaxed);
        }
    }
}

void* worker_entry(void* arg) {
    auto* w = static_cast<ColdExpertEngine::Worker*>(arg);
    ColdExpertEngine* e = w->eng;
    if (w->pin_cpu >= 0) pin_thread_to_cpu(w->pin_cpu);
    e->ready.fetch_add(1, std::memory_order_release);
    ColdDoorbell* d = e->doorbell_host;
    uint32_t last_seq = std::atomic_ref<uint32_t>(d->ring_seq).load(std::memory_order_acquire);
    int idle_spins = 0;
    // W7B gap-adaptive idle spin: keep a ~1.5 ms tight spin when consecutive
    // doorbell generations arrive quickly (decode rounds), but only ~0.1 ms
    // when they are ~10+ ms apart (prefill layer-chunks) so idle workers
    // sleep promptly and do not dissipate package power / heat.
    auto mono_ns = []() -> uint64_t {
        struct timespec ts;
        ::clock_gettime(CLOCK_MONOTONIC, &ts);
        return uint64_t(ts.tv_sec) * 1000000000ull + uint64_t(ts.tv_nsec);
    };
    uint64_t last_change_ns = mono_ns();
    int spin_limit = 24000;
    while (!e->quit.load(std::memory_order_acquire)) {
        if (!e->armed.load(std::memory_order_acquire)) {
            e->sleep_ack.fetch_add(1, std::memory_order_acq_rel);
            {
                std::unique_lock<std::mutex> lk(e->mu);
                e->cv.wait(lk, [&] {
                    return e->armed.load(std::memory_order_acquire) ||
                           e->quit.load(std::memory_order_acquire);
                });
            }
            if (e->quit.load(std::memory_order_acquire)) break;
            last_seq = std::atomic_ref<uint32_t>(d->ring_seq).load(std::memory_order_acquire);
            w->last_repack_seq = e->repack_seq.load(std::memory_order_acquire);
            e->wake_ack.fetch_add(1, std::memory_order_release);
            continue;
        }
        const uint32_t rseq = e->repack_seq.load(std::memory_order_acquire);
        if (rseq != w->last_repack_seq) {
            w->last_repack_seq = rseq;
            process_repack_batch(e);
            idle_spins = 0;
        }
        const uint32_t seq = std::atomic_ref<uint32_t>(d->ring_seq).load(std::memory_order_acquire);
        if (seq == last_seq) {
            if (++idle_spins < spin_limit) {
                _mm_pause();
            } else {
                const struct timespec ts{0, 50000};
                ::nanosleep(&ts, nullptr);
            }
            continue;
        }
        (void)last_change_ns;
        spin_limit = 24000;
        idle_spins = 0;
        last_seq = seq;
        ColdSlot* slot = &d->slots[seq & kColdRingMask];
        const int n_tasks = slot->n_tasks;
        const int mode_raw = slot->mode;
        const bool xf16 = (mode_raw & kColdModeXhostFp16) != 0;
        const bool of16 = (mode_raw & kColdModeOutFp16) != 0;
        const int mode = mode_raw & kColdModeBaseMask;
        const int n_entries = slot->n_entries;
        (void)n_entries;
        std::atomic_thread_fence(std::memory_order_acquire);
        for (;;) {
            const uint32_t idx = std::atomic_ref<uint32_t>(slot->next_task).fetch_add(
                1, std::memory_order_acq_rel);
            if (idx >= uint32_t(n_tasks)) break;
            if (mode == kColdModeInt8VnniSplit) {
                execute_split_subtask(e, *w->sc, slot, int(idx) / kColdSplitSubTasks,
                                      int(idx) % kColdSplitSubTasks, xf16, of16);
            } else if (mode == kColdModeFp16Split) {
                execute_fp16_split_subtask(e, *w->sc, slot, int(idx));
            } else if (mode == kColdModeDirectSingle) {
                execute_direct_single(e, *w->sc, slot, int(idx));
            } else {
                execute_task(e, *w->sc, slot, int(idx), mode_raw, xf16, of16);
            }
            std::atomic_thread_fence(std::memory_order_release);
            std::atomic_ref<uint32_t>(slot->done_tasks).fetch_add(1, std::memory_order_acq_rel);
        }
    }
    return nullptr;
}

}  // namespace

bool cold_pin_thread_to_core(int core) {
    const int cpu = cpu_for_physical_core(core);
    if (cpu < 0) return false;
    return pin_thread_to_cpu(cpu);
}

ColdDoorbell* cold_engine_doorbell_host(ColdExpertEngine* engine) {
    return engine ? engine->doorbell_host : nullptr;
}
ColdDoorbell* cold_engine_doorbell_dev(ColdExpertEngine* engine) {
    return engine ? engine->doorbell_dev : nullptr;
}
float* cold_engine_x_host(ColdExpertEngine* engine) {
    return engine ? engine->doorbell_host->x_host : nullptr;
}
float* cold_engine_partial_host(ColdExpertEngine* engine) {
    return engine ? engine->doorbell_host->partial_host : nullptr;
}
float* cold_engine_x_dev(ColdExpertEngine* engine) {
    return engine ? reinterpret_cast<float*>(reinterpret_cast<char*>(engine->doorbell_dev) +
                                             offsetof(ColdDoorbell, x_host)) : nullptr;
}
float* cold_engine_partial_dev(ColdExpertEngine* engine) {
    return engine ? reinterpret_cast<float*>(reinterpret_cast<char*>(engine->doorbell_dev) +
                                             offsetof(ColdDoorbell, partial_host)) : nullptr;
}

bool cold_engine_init(ColdExpertEngine*& engine, const Layer0Model& model,
                      bool prepare_int8, std::string& err) {
    engine = nullptr;
    ColdExpertEngine* e = new ColdExpertEngine();
    try {
        e->be = &cold::backend_select();
        e->n_workers = auto_cold_worker_threads(kMaxWorkers);
        const std::vector<int> pin = worker_pin_cpus(e->n_workers);
        e->experts = model.experts.data();
        e->n_experts = int(model.experts.size());
        e->trunk_slots = e->n_experts;
        e->mtp_slot_base = -1;
        e->mtp_slots = 0;
        e->owns_int8 = true;
        init_engine_extras(e);
        COLD_CUDA_TRY(cudaHostAlloc(reinterpret_cast<void**>(&e->doorbell_host), sizeof(ColdDoorbell),
                                    cudaHostAllocMapped | cudaHostAllocPortable));
        std::memset(e->doorbell_host, 0, sizeof(ColdDoorbell));
        COLD_CUDA_TRY(cudaHostGetDevicePointer(reinterpret_cast<void**>(&e->doorbell_dev),
                                               e->doorbell_host, 0));
        if (prepare_int8) {
            const size_t nw = size_t(kNumExperts) * kInt8WeightBytes;
            const size_t nm = size_t(kNumExperts) * kInt8MetaPerExpert;
            if (posix_memalign(reinterpret_cast<void**>(&e->int8_weights), 64, nw) != 0)
                throw std::runtime_error("posix_memalign int8_weights failed");
            if (posix_memalign(reinterpret_cast<void**>(&e->int8_wscales), 64, nm * sizeof(uint16_t)) != 0)
                throw std::runtime_error("posix_memalign int8_wscales failed");
            if (posix_memalign(reinterpret_cast<void**>(&e->int8_rowsums), 64, nm * sizeof(int16_t)) != 0)
                throw std::runtime_error("posix_memalign int8_rowsums failed");
            std::vector<std::thread> prep;
            for (int t = 0; t < e->n_workers; ++t) {
                prep.emplace_back([&, t] {
                    if (pin[size_t(t)] >= 0) pin_thread_to_cpu(pin[size_t(t)]);
                    for (int ex_id = t; ex_id < kNumExperts; ex_id += e->n_workers) {
                        const ExpertHost& ex = model.experts[ex_id];
                        int8_t* base = e->int8_weights + size_t(ex_id) * kInt8WeightBytes;
                        uint16_t* sc = e->int8_wscales + size_t(ex_id) * kInt8MetaPerExpert;
                        int16_t* rs = e->int8_rowsums + size_t(ex_id) * kInt8MetaPerExpert;
                        pack_exl3_matrix_full(e->be, ex.gate, base, sc, rs);
                        pack_exl3_matrix_full(e->be, ex.up, base + kMatElems,
                                               sc + kInt8MetaPerMatrix, rs + kInt8MetaPerMatrix);
                        pack_exl3_matrix_full(e->be, ex.down, base + 2 * kMatElems,
                                               sc + 2 * kInt8MetaPerMatrix,
                                               rs + 2 * kInt8MetaPerMatrix);
                    }
                });
            }
            for (auto& th : prep) th.join();
            e->int8_ready = true;
        }
        for (int i = 0; i < e->n_workers; ++i) {
            auto& w = e->workers[i];
            w.eng = e;
            w.pin_cpu = pin[size_t(i)];
            if (posix_memalign(reinterpret_cast<void**>(&w.sc), 64, sizeof(cold::Scratch)) != 0)
                throw std::runtime_error("posix_memalign worker scratch failed");
            std::memset(w.sc, 0, sizeof(cold::Scratch));
            if (pthread_create(&w.tid, nullptr, worker_entry, &w) != 0)
                throw std::runtime_error("pthread_create worker failed");
        }
        while (e->ready.load(std::memory_order_acquire) < e->n_workers) _mm_pause();
        while (e->sleep_ack.load(std::memory_order_acquire) < e->n_workers) _mm_pause();
        engine = e;
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        if (e->doorbell_host) cudaFreeHost(e->doorbell_host);
        if (e->owns_int8) {
            std::free(e->int8_weights);
            std::free(e->int8_wscales);
            std::free(e->int8_rowsums);
        }
        free_engine_extras(e);
        for (auto& w : e->workers) std::free(w.sc);
        delete e;
        return false;
    }
}

static bool cold_engine_init_pool_impl(ColdExpertEngine*& engine, const ExpertHost* experts,
                                       int n_slots, const int8_t* int8_weights,
                                       const uint16_t* int8_wscales, const int16_t* int8_rowsums,
                                       bool int8_ready, const uint16_t* fp16_weights,
                                       int trunk_slots, int mtp_slots, std::string& err) {
    engine = nullptr;
    ColdExpertEngine* e = new ColdExpertEngine();
    try {
        e->be = &cold::backend_select();
        e->n_workers = auto_cold_worker_threads(kMaxWorkers);
        const std::vector<int> pin = worker_pin_cpus(e->n_workers);
        if (!experts || n_slots <= 0) throw std::runtime_error("cold_engine_init_pool_ext: empty pool");
        if (trunk_slots < 0 || mtp_slots < 0 || trunk_slots + mtp_slots != n_slots)
            throw std::runtime_error("cold_engine_init_pool_ext: slot layout mismatch");
        if (mtp_slots != 0 && mtp_slots != kColdMtpExperts)
            throw std::runtime_error("cold_engine_init_pool_ext: mtp_slots must be 0 or 256");
        e->experts = experts;
        e->n_experts = n_slots;
        e->trunk_slots = trunk_slots;
        e->mtp_slot_base = mtp_slots > 0 ? trunk_slots : -1;
        e->mtp_slots = mtp_slots;
        e->int8_weights = const_cast<int8_t*>(int8_weights);
        e->int8_wscales = const_cast<uint16_t*>(int8_wscales);
        e->int8_rowsums = const_cast<int16_t*>(int8_rowsums);
        e->fp16_weights = fp16_weights;
        e->owns_int8 = false;
        e->int8_ready = int8_ready && int8_weights && int8_wscales && int8_rowsums;
        init_engine_extras(e);
        COLD_CUDA_TRY(cudaHostAlloc(reinterpret_cast<void**>(&e->doorbell_host), sizeof(ColdDoorbell),
                                    cudaHostAllocMapped | cudaHostAllocPortable));
        std::memset(e->doorbell_host, 0, sizeof(ColdDoorbell));
        COLD_CUDA_TRY(cudaHostGetDevicePointer(reinterpret_cast<void**>(&e->doorbell_dev),
                                               e->doorbell_host, 0));
        for (int i = 0; i < e->n_workers; ++i) {
            auto& w = e->workers[i];
            w.eng = e;
            w.pin_cpu = pin[size_t(i)];
            if (posix_memalign(reinterpret_cast<void**>(&w.sc), 64, sizeof(cold::Scratch)) != 0)
                throw std::runtime_error("posix_memalign worker scratch failed");
            std::memset(w.sc, 0, sizeof(cold::Scratch));
            if (pthread_create(&w.tid, nullptr, worker_entry, &w) != 0)
                throw std::runtime_error("pthread_create worker failed");
        }
        while (e->ready.load(std::memory_order_acquire) < e->n_workers) _mm_pause();
        while (e->sleep_ack.load(std::memory_order_acquire) < e->n_workers) _mm_pause();
        engine = e;
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        if (e->doorbell_host) cudaFreeHost(e->doorbell_host);
        free_engine_extras(e);
        for (auto& w : e->workers) std::free(w.sc);
        delete e;
        return false;
    }
}

bool cold_engine_init_pool_ext(ColdExpertEngine*& engine, const ExpertHost* experts, int n_slots,
                               const int8_t* int8_weights, const uint16_t* int8_wscales,
                               const int16_t* int8_rowsums, bool int8_ready, int trunk_slots,
                               int mtp_slots, std::string& err) {
    return cold_engine_init_pool_impl(engine, experts, n_slots, int8_weights, int8_wscales,
                                      int8_rowsums, int8_ready, nullptr, trunk_slots, mtp_slots,
                                      err);
}

bool cold_engine_init_pool_fp16_ext(ColdExpertEngine*& engine, const ExpertHost* experts,
                                    int n_slots, const int8_t* int8_weights,
                                    const uint16_t* int8_wscales, const int16_t* int8_rowsums,
                                    bool int8_ready, const uint16_t* fp16_weights,
                                    int trunk_slots, int mtp_slots, std::string& err) {
    return cold_engine_init_pool_impl(engine, experts, n_slots, int8_weights, int8_wscales,
                                      int8_rowsums, int8_ready, fp16_weights, trunk_slots,
                                      mtp_slots, err);
}

bool cold_engine_init_pool(ColdExpertEngine*& engine, const ExpertHost* experts, int n_slots,
                           const int8_t* int8_weights, const uint16_t* int8_wscales,
                           const int16_t* int8_rowsums, bool int8_ready, std::string& err) {
    return cold_engine_init_pool_ext(engine, experts, n_slots, int8_weights, int8_wscales,
                                     int8_rowsums, int8_ready, n_slots, 0, err);
}

int cold_engine_total_slots(const ColdExpertEngine* engine) {
    return engine ? engine->n_experts : 0;
}

bool cold_engine_has_mtp_layer(const ColdExpertEngine* engine) {
    return engine && engine->mtp_slot_base >= 0 && engine->mtp_slots > 0;
}

int cold_engine_mtp_slot_base(const ColdExpertEngine* engine) {
    return engine ? engine->mtp_slot_base : -1;
}

void cold_engine_int8_pool(const ColdExpertEngine* engine, int8_t** weights,
                           uint16_t** scales, int16_t** rowsums) {
    if (weights) *weights = engine ? engine->int8_weights : nullptr;
    if (scales) *scales = engine ? engine->int8_wscales : nullptr;
    if (rowsums) *rowsums = engine ? engine->int8_rowsums : nullptr;
}

int cold_engine_layer_slot(const ColdExpertEngine* engine, int layer, int cold_slot,
                           int cold_per_layer) {
    if (!engine || cold_slot < 0) return -1;
    if (layer >= 0 && layer < kColdTrunkLayers) {
        if (cold_per_layer <= 0 || cold_slot >= cold_per_layer) return -1;
        const int slot = layer * cold_per_layer + cold_slot;
        return slot < engine->trunk_slots ? slot : -1;
    }
    if (layer == kColdMtpLayer) {
        if (engine->mtp_slot_base < 0 || cold_slot >= engine->mtp_slots) return -1;
        return engine->mtp_slot_base + cold_slot;
    }
    return -1;
}

void cold_pack_mtp_experts_int8(const ExpertHost* mtp_experts, int n_experts, int mtp_slot_base,
                                int8_t* pool_weights, uint16_t* pool_scales,
                                int16_t* pool_rowsums) {
    if (!mtp_experts || n_experts <= 0 || mtp_slot_base < 0) return;
    for (int e = 0; e < n_experts; ++e) {
        const size_t slot = size_t(mtp_slot_base) + size_t(e);
        cold_pack_expert_int8(mtp_experts[e], pool_weights + slot * kInt8WeightBytesPerExpert,
                              pool_scales + slot * kInt8MetaEntriesPerExpert,
                              pool_rowsums + slot * kInt8MetaEntriesPerExpert);
    }
}

void cold_engine_free(ColdExpertEngine*& engine) {
    if (!engine) return;
    ColdExpertEngine* e = engine;
    {
        std::lock_guard<std::mutex> lk(e->mu);
        e->quit.store(true, std::memory_order_release);
        e->armed.store(true, std::memory_order_release);
        e->cv.notify_all();
    }
    for (auto& w : e->workers) {
        if (w.tid) pthread_join(w.tid, nullptr);
    }
    for (auto& w : e->workers) std::free(w.sc);
    if (e->doorbell_host) cudaFreeHost(e->doorbell_host);
    if (e->owns_int8) {
        std::free(e->int8_weights);
        std::free(e->int8_wscales);
        std::free(e->int8_rowsums);
    }
    dump_cold_stats(e);
    free_engine_extras(e);
    delete e;
    engine = nullptr;
}

void cold_engine_arm(ColdExpertEngine* engine) {
    if (!engine) return;
    {
        std::lock_guard<std::mutex> lk(engine->mu);
        if (engine->armed.load(std::memory_order_acquire)) return;
        engine->wake_ack.store(0, std::memory_order_release);
        engine->armed.store(true, std::memory_order_release);
        engine->cv.notify_all();
    }
    while (engine->wake_ack.load(std::memory_order_acquire) < engine->n_workers) _mm_pause();
}

void cold_engine_disarm(ColdExpertEngine* engine) {
    if (!engine) return;
    {
        std::lock_guard<std::mutex> lk(engine->mu);
        if (!engine->armed.load(std::memory_order_acquire)) return;
        engine->sleep_ack.store(0, std::memory_order_release);
        engine->armed.store(false, std::memory_order_release);
        engine->cv.notify_all();
    }
    while (engine->sleep_ack.load(std::memory_order_acquire) < engine->n_workers) _mm_pause();
}

void cold_engine_set_x_host(ColdExpertEngine* engine, const float* x, int T) {
    if (!engine || !x || T <= 0) return;
    if (T > kColdMaxTokens) T = kColdMaxTokens;
    std::memcpy(engine->doorbell_host->x_host, x, size_t(T) * 2048 * sizeof(float));
}

void cold_engine_submit_host(ColdExpertEngine* engine,
                             const std::vector<int>& task_offset,
                             const std::vector<int>& entry_expert,
                             const std::vector<int>& entry_token,
                             const std::vector<int>& entry_orig,
                             const std::vector<float>& entry_weight,
                             int mode) {
    ColdDoorbell* d = engine->doorbell_host;
    const int n_entries = int(entry_expert.size());
    const int mode0 = mode & kColdModeBaseMask;
    const bool job_mode =
        (mode0 == kColdModeInt8VnniSplit || mode0 == kColdModeDirectSingle ||
         mode0 == kColdModeFp16Split);
    const int n_tasks =
        (mode0 == kColdModeInt8VnniSplit || mode0 == kColdModeFp16Split)
            ? n_entries * kColdSplitSubTasks
            : int(task_offset.size()) - 1;
    const uint32_t gen =
        std::atomic_ref<uint32_t>(d->ring_seq).load(std::memory_order_relaxed) + 1u;
    ColdSlot* slot = &d->slots[gen & kColdRingMask];
    if (!job_mode) {
        for (int i = 0; i <= n_tasks; ++i) slot->task_offset[i] = task_offset[i];
    }
    for (int i = 0; i < n_entries; ++i) {
        slot->entry_expert[i] = entry_expert[i];
        slot->entry_token[i] = entry_token[i];
        slot->entry_orig[i] = entry_orig[i];
        std::memcpy(&slot->entry_weight_bits[i], &entry_weight[i], sizeof(uint32_t));
    }
    if (job_mode) {
        for (int i = 0; i < n_entries; ++i) {
            slot->job_expert[i] = entry_expert[i];
            slot->job_token[i] = entry_token[i];
            slot->job_orig[i] = entry_orig[i];
            std::memcpy(&slot->job_weight_bits[i], &entry_weight[i], sizeof(uint32_t));
            if (mode0 == kColdModeInt8VnniSplit || mode0 == kColdModeFp16Split) {
                slot->job_phase1_done[i] = 0;
                slot->job_phase2_ready[i] = 0;
            }
        }
    }
    slot->n_tasks = n_tasks;
    slot->mode = mode;
    slot->n_entries = n_entries;
    std::atomic_ref<uint32_t>(slot->next_task).store(0, std::memory_order_relaxed);
    std::atomic_ref<uint32_t>(slot->done_tasks).store(0, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    std::atomic_ref<uint32_t>(d->ring_seq).store(gen, std::memory_order_release);
}

void cold_engine_wait_done(ColdExpertEngine* engine, int n_tasks) {
    ColdDoorbell* d = engine->doorbell_host;
    const uint32_t seq =
        std::atomic_ref<uint32_t>(d->ring_seq).load(std::memory_order_acquire);
    ColdSlot* slot = &d->slots[seq & kColdRingMask];
    while (std::atomic_ref<uint32_t>(slot->done_tasks).load(std::memory_order_acquire) <
           uint32_t(n_tasks)) {
        _mm_pause();
    }
}

bool cold_engine_repack_async(ColdExpertEngine* engine, const ColdRepackJob* jobs, int n_jobs) {
    if (!engine || n_jobs <= 0 || !jobs) return true;
    if (!engine->armed.load(std::memory_order_acquire) || !engine->int8_ready) {
        // Inline fallback (workers not armed): sequential per-expert repack.
        for (int i = 0; i < n_jobs; ++i) {
            const ColdRepackJob& job = jobs[i];
            if (!job.expert || job.slot < 0) continue;
            const size_t woff = size_t(job.slot) * kInt8WeightBytesPerExpert;
            const size_t moff = size_t(job.slot) * kInt8MetaPerExpert;
            pack_exl3_matrix_full(engine->be, job.expert->gate, engine->int8_weights + woff,
                                  engine->int8_wscales + moff, engine->int8_rowsums + moff);
            pack_exl3_matrix_full(engine->be, job.expert->up,
                                  engine->int8_weights + woff + kMatElems,
                                  engine->int8_wscales + moff + kInt8MetaPerMatrix,
                                  engine->int8_rowsums + moff + kInt8MetaPerMatrix);
            pack_exl3_matrix_full(engine->be, job.expert->down,
                                  engine->int8_weights + woff + 2 * kMatElems,
                                  engine->int8_wscales + moff + 2 * kInt8MetaPerMatrix,
                                  engine->int8_rowsums + moff + 2 * kInt8MetaPerMatrix);
        }
        return false;
    }
    engine->repack_jobs.assign(jobs, jobs + n_jobs);
    engine->repack_total_chunks = n_jobs * kRepackChunksPerJob;
    engine->repack_next_chunk.store(0, std::memory_order_relaxed);
    engine->repack_done_chunks.store(0, std::memory_order_relaxed);
    engine->repack_workers_done.store(0, std::memory_order_relaxed);
    engine->repack_pending.store(1, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_release);
    engine->repack_seq.fetch_add(1, std::memory_order_release);
    return true;
}

void cold_engine_repack_wait(ColdExpertEngine* engine) {
    if (!engine || engine->repack_pending.load(std::memory_order_acquire) == 0) return;
    const uint32_t total = uint32_t(engine->repack_total_chunks);
    while (engine->repack_done_chunks.load(std::memory_order_acquire) < total) _mm_pause();
    while (engine->repack_workers_done.load(std::memory_order_acquire) < engine->n_workers) _mm_pause();
    engine->repack_pending.store(0, std::memory_order_release);
}

void cold_engine_run_host(ColdExpertEngine* engine, const float* x, int T,
                          const std::vector<int>& task_offset,
                          const std::vector<int>& entry_expert,
                          const std::vector<int>& entry_token,
                          const std::vector<int>& entry_orig,
                          const std::vector<float>& entry_weight,
                          int mode) {
    cold_engine_set_x_host(engine, x, T);
    cold_engine_submit_host(engine, task_offset, entry_expert, entry_token, entry_orig,
                            entry_weight, mode);
    const int mode0_wait = mode & kColdModeBaseMask;
    const int n_wait = (mode0_wait == kColdModeInt8VnniSplit ||
                        mode0_wait == kColdModeFp16Split)
                           ? int(entry_expert.size()) * kColdSplitSubTasks
                           : int(task_offset.size()) - 1;
    cold_engine_wait_done(engine, n_wait);
}

bool cold_ping_init(ColdPing** host_ptr, ColdPing** dev_ptr, std::string& err) {
    try {
        COLD_CUDA_TRY(cudaHostAlloc(reinterpret_cast<void**>(host_ptr), sizeof(ColdPing),
                                    cudaHostAllocMapped | cudaHostAllocPortable));
        std::memset(*host_ptr, 0, sizeof(ColdPing));
        COLD_CUDA_TRY(cudaHostGetDevicePointer(reinterpret_cast<void**>(dev_ptr), *host_ptr, 0));
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        *host_ptr = nullptr;
        *dev_ptr = nullptr;
        return false;
    }
}

void cold_ping_free(ColdPing* host_ptr) {
    if (host_ptr) cudaFreeHost(host_ptr);
}

int cold_validate_mul1_cpu() {
    const auto& lut = mul1_codebook_float();
    return cold::backend_select().validate_mul1(lut.data());
}

void cold_pack_expert_int8(const ExpertHost& ex, int8_t* out_weights,
                           uint16_t* out_scales, int16_t* out_rowsums) {
    const cold::Backend* be = &cold::backend_select();
    pack_exl3_matrix_full(be, ex.gate, out_weights, out_scales, out_rowsums);
    pack_exl3_matrix_full(be, ex.up, out_weights + kMatElems,
                          out_scales + kInt8MetaPerMatrix,
                          out_rowsums + kInt8MetaPerMatrix);
    pack_exl3_matrix_full(be, ex.down, out_weights + 2 * kMatElems,
                          out_scales + 2 * kInt8MetaPerMatrix,
                          out_rowsums + 2 * kInt8MetaPerMatrix);
}

void cold_pack_expert_fp32_int8(uint32_t gate_type, uint32_t up_type, uint32_t down_type,
                                const uint8_t* gate_raw, const uint8_t* up_raw,
                                const uint8_t* down_raw, int8_t* out_weights,
                                uint16_t* out_scales, int16_t* out_rowsums) {
    const cold::Backend* be = &cold::backend_select();
    std::vector<float> wbuf;
    pack_gguf_matrix_hwh(be, gate_type, gate_raw, 512, 2048, wbuf, out_weights, out_scales,
                         out_rowsums);
    pack_gguf_matrix_hwh(be, up_type, up_raw, 512, 2048, wbuf, out_weights + kMatElems,
                         out_scales + kInt8MetaPerMatrix, out_rowsums + kInt8MetaPerMatrix);
    pack_gguf_matrix_hwh(be, down_type, down_raw, 2048, 512, wbuf, out_weights + 2 * kMatElems,
                         out_scales + 2 * kInt8MetaPerMatrix,
                         out_rowsums + 2 * kInt8MetaPerMatrix);
}

void cold_pack_expert_fp16(uint32_t gate_type, uint32_t up_type, uint32_t down_type,
                           const uint8_t* gate_raw, const uint8_t* up_raw,
                           const uint8_t* down_raw, uint16_t* out_fp16) {
    constexpr int kO = 512;
    constexpr int kI = 2048;
    const uint64_t grb = gguf_row_bytes(gate_type, uint64_t(kI));
    const uint64_t urb = gguf_row_bytes(up_type, uint64_t(kI));
    const uint64_t drb = gguf_row_bytes(down_type, uint64_t(kO));
    if (grb == 0 || urb == 0 || drb == 0)
        throw std::runtime_error("cold_pack_expert_fp16: unsupported GGUF type");
    uint16_t* g = out_fp16;
    uint16_t* u = g + size_t(kO) * size_t(kI);
    uint16_t* d = u + size_t(kO) * size_t(kI);
    struct MatJob {
        uint32_t type;
        const uint8_t* raw;
        uint64_t rb;
        int rows, cols;
        uint16_t* dst;
    };
    const MatJob jobs[3] = {
        {gate_type, gate_raw, grb, kO, kI, g},
        {up_type, up_raw, urb, kO, kI, u},
        {down_type, down_raw, drb, 2048, kO, d},
    };
    // L9: convert independent rows in parallel across worker threads (each row
    // produces identical FP16 bits regardless of thread assignment). This
    // cuts the ~17 s serial eviction pack stall at 256K by ~6-7x.
    const int ntot = kO + kO + 2048;
    const int nthreads = std::max(1, std::min(8, auto_worker_threads(8)));
    std::atomic<int> next_row{0};
    auto run = [&]() {
        alignas(64) float rowbuf[kI];
        for (;;) {
            const int idx = next_row.fetch_add(4, std::memory_order_relaxed);
            if (idx >= ntot) break;
            const int end = std::min(ntot, idx + 4);
            for (int r = idx; r < end; ++r) {
                int mi, row;
                if (r < kO) {
                    mi = 0;
                    row = r;
                } else if (r < 2 * kO) {
                    mi = 1;
                    row = r - kO;
                } else {
                    mi = 2;
                    row = r - 2 * kO;
                }
                const MatJob& J = jobs[mi];
                gguf_dequant_row(J.type, J.raw + uint64_t(row) * J.rb, J.cols, rowbuf);
                uint16_t* drow = J.dst + size_t(row) * size_t(J.cols);
                for (int k = 0; k < J.cols; ++k) drow[k] = float_to_half_bits(rowbuf[k]);
            }
        }
    };
    if (nthreads <= 1) {
        run();
        return;
    }
    std::vector<std::thread> th;
    th.reserve(size_t(nthreads - 1));
    for (int t = 1; t < nthreads; ++t) th.emplace_back(run);
    run();
    for (auto& x : th) x.join();
}

}  // namespace q4

namespace q4 {
namespace cold {

const Backend& backend_select() {
    const CpuIsa isa = cpu_isa();
    if (isa >= CpuIsa::kAvx512) return backend_avx512();
    if (isa == CpuIsa::kAvx2) return backend_avx2();
    return backend_scalar();
}

}  // namespace cold
}  // namespace q4
