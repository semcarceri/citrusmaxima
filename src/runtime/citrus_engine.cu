#include "runtime/citrus_engine.h"

#include "common/half.h"
#include "kernels/cpu/cold_expert_avx512.h"
#include "kernels/cpu/ple_engram.h"
#include "kernels/cuda/dense_ops.h"
#include "kernels/cuda/gdn.h"
#include "kernels/cuda/hc_norm.h"
#include "kernels/cuda/hybrid_moe.h"
#include "kernels/cuda/moe_exl3.h"
#include "kernels/cuda/moe_gguf.h"
#include "kernels/cuda/qsa.h"
#include "kernels/cuda/ple_gpu.h"
#include "kernels/cuda/subprof.h"
#include "kernels/cuda/tree_meta.h"
#include "runtime/dflash2.h"
#include "runtime/mtp_drafter.h"
#include "spec/suffix_matcher.h"
#include "spec/tree_builder.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <time.h>
#include <unistd.h>
#include <vector>
#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace {
// Wave 7B: EXL3 INT8 cold-engine x_host PCIe transfer in IEEE binary16
// (11-bit mantissa vs the 8-bit activation quantizer downstream) halves the
// x_host PCIe bytes. Env Q4_EXL3_XHOST_FP16=0 restores FP32 x_host.
bool exl3_xhost_fp16_enabled() {
    static const bool v = []() {
        const char* e = std::getenv("Q4_EXL3_XHOST_FP16");
        return !(e && e[0] == '0');
    }();
    return v;
}
// Wave 7B: EXL3 cold-engine partial_host output in IEEE binary16 (halves the
// mapped-host PCIe read bytes in the combine kernels). Env
// Q4_EXL3_PARTIAL_FP16=0 restores FP32 cold partials.
bool exl3_partial_fp16_enabled() {
    static const bool v = []() {
        const char* e = std::getenv("Q4_EXL3_PARTIAL_FP16");
        return !(e && e[0] == '0');
    }();
    return v;
}
// Wave 7B: decode-round cold partials stay FP32 by default (the FP16 partial
// rounding perturbs the T=4/T=8 verify tree's greedy acceptance trajectory at
// short/medium contexts; A/B 4K decode acc 1.41 vs 1.75). Prefill keeps the
// FP16 partial transfer for the PCIe win.
bool exl3_partial_fp16_decode_auto() {
    static const int mode = []() {
        const char* e = std::getenv("Q4_EXL3_PARTIAL_FP16_DECODE");
        if (e && e[0] == '0') return 0;
        if (e && e[0] == '1') return 1;
        return 2;  // auto: FP16 cold partials only at prompt >= 8192
    }();
    return mode != 0;
}
// Wave 7B thermal: block the host thread while waiting for a stream instead
// of cudaStreamSynchronize's default host spin-wait. Used only for the long
// per-layer / KV-growth GPU waits of the EXL3 prefill (where spin-wait burned
// a CPU core at max turbo and pushed CPU temperature toward the thermal
// guard); decode syncs keep the low-latency default spin. The event is created
// with cudaEventBlockingSync so cudaEventSynchronize sleeps in the driver
// (no poll loop, no spin).
void stream_sync_sleep(cudaStream_t st) {
    static thread_local cudaEvent_t ev = nullptr;
    if (!ev) {
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming | cudaEventBlockingSync) !=
            cudaSuccess) {
            (void)cudaStreamSynchronize(st);
            return;
        }
    }
    if (cudaEventRecord(ev, st) != cudaSuccess) {
        (void)cudaStreamSynchronize(st);
        return;
    }
    if (cudaEventSynchronize(ev) != cudaSuccess) (void)cudaStreamSynchronize(st);
}
}  // namespace

namespace q4 {
// Wave 8B temporary timing probe: skip selected verify components to measure
// exact CG verify cost per family (never enabled in normal runs).
inline int q4_bench_skip_mask() {
    static const int m = []() {
        const char* e = std::getenv("Q4_BENCH_SKIP");
        return e ? std::atoi(e) : 0;
    }();
    return m;
}

namespace {

#define ENG_CUDA_TRY(expr)                                                                     \
    do {                                                                                       \
        cudaError_t eng_err__ = (expr);                                                        \
        if (eng_err__ != cudaSuccess)                                                          \
            throw std::runtime_error(std::string(#expr " failed: ") + cudaGetErrorString(eng_err__)); \
    } while (0)

using Clock = std::chrono::steady_clock;
inline double secs_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

__global__ void add_vec_kernel(const float* __restrict__ a, const float* __restrict__ b,
                               float* __restrict__ out, int n4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 av = *reinterpret_cast<const float4*>(a + size_t(i) * 4);
    const float4 bv = *reinterpret_cast<const float4*>(b + size_t(i) * 4);
    float4 ov;
    ov.x = av.x + bv.x;
    ov.y = av.y + bv.y;
    ov.z = av.z + bv.z;
    ov.w = av.w + bv.w;
    *reinterpret_cast<float4*>(out + size_t(i) * 4) = ov;
}

void add_vec_launch(const float* a, const float* b, float* out, int n, cudaStream_t stream) {
    const int n4 = n / 4;
    const int blocks = (n4 + 255) / 256;
    add_vec_kernel<<<blocks, 256, 0, stream>>>(a, b, out, n4);
}

__device__ __forceinline__ float warp_max_f(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ double warp_sum_d(double v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

// NLL of each target token from the full logits row:
//   nll[t] = log(sum_v exp(logit[v])) - logits[target[t]]
// One 256-thread block per token; exp sum accumulated in double.
__global__ void lm_logprob_kernel(const float* __restrict__ logits,
                                  const int32_t* __restrict__ targets, int T, int V,
                                  float* __restrict__ nll) {
    __shared__ float shf[8];
    __shared__ double shd[8];
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int w = tid >> 5;
    const float* row = logits + size_t(t) * V;
    float mx = -INFINITY;
    for (int i = tid; i < V; i += blockDim.x) mx = fmaxf(mx, row[i]);
    mx = warp_max_f(mx);
    if (lane == 0) shf[w] = mx;
    __syncthreads();
    if (tid == 0) {
        float m = -INFINITY;
        for (int i = 0; i < 8; ++i) m = fmaxf(m, shf[i]);
        shf[0] = m;
    }
    __syncthreads();
    const float rmax = shf[0];
    double s = 0.0;
    for (int i = tid; i < V; i += blockDim.x) s += exp(double(row[i]) - double(rmax));
    s = warp_sum_d(s);
    if (lane == 0) shd[w] = s;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int i = 0; i < 8; ++i) tot += shd[i];
        shd[0] = tot;
    }
    __syncthreads();
    if (tid == 0) {
        const int tg = targets[t];
        const float tlogit = (tg >= 0 && tg < V) ? row[tg] : -INFINITY;
        const double nllv = double(shd[0] > 0.0 ? log(shd[0]) : 0.0) + double(rmax) - double(tlogit);
        nll[t] = float(std::isfinite(nllv) ? nllv : 1e30);
    }
}

// P5L-3B: fused NLL + exact top-K reference KLD + top-1 match per token.
// One 256-thread block per token; logits read once for (max, argmax) and once
// for the double-precision exp sum (same accumulation as lm_logprob_kernel).
// KLD = sum_i probs[i] * (log(max(probs[i], 1e-30)) - (logit[ids[i]] - lse))
// computed in double; top1_match = (argmax == ids[0], max value / lower id
// tie-break).
__device__ __forceinline__ bool eng_key_better(float va, int ia, float vb, int ib) {
    if (va != vb) return va > vb;
    if (ia < 0) return false;
    if (ib < 0) return true;
    return ia < ib;
}

__global__ void lm_kld_nll_kernel(const float* __restrict__ logits,
                                  const int32_t* __restrict__ targets,
                                  const int32_t* __restrict__ ref_ids,
                                  const float* __restrict__ ref_probs,
                                  int T, int V, int topk,
                                  float* __restrict__ nll,
                                  float* __restrict__ kld,
                                  int32_t* __restrict__ top1_match) {
    __shared__ float shv[8];
    __shared__ int32_t shi[8];
    __shared__ double shd[8];
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int w = tid >> 5;
    const float* row = logits + size_t(t) * size_t(V);
    float best = -INFINITY;
    int bi = -1;
    for (int i = tid; i < V; i += blockDim.x) {
        const float v = row[i];
        if (v > best || (v == best && (bi < 0 || i < bi))) {
            best = v;
            bi = i;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best, off);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (eng_key_better(ov, oi, best, bi)) {
            best = ov;
            bi = oi;
        }
    }
    if (lane == 0) {
        shv[w] = best;
        shi[w] = bi;
    }
    __syncthreads();
    if (tid == 0) {
        float bb = shv[0];
        int32_t ii = shi[0];
        for (int k = 1; k < 8; ++k) {
            if (eng_key_better(shv[k], shi[k], bb, ii)) {
                bb = shv[k];
                ii = shi[k];
            }
        }
        shv[0] = bb;
        shi[0] = ii;
    }
    __syncthreads();
    const float rmax = shv[0];
    double s = 0.0;
    for (int i = tid; i < V; i += blockDim.x) s += exp(double(row[i]) - double(rmax));
    s = warp_sum_d(s);
    if (lane == 0) shd[w] = s;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int i = 0; i < 8; ++i) tot += shd[i];
        const double lse = (tot > 0.0 ? log(tot) : 0.0) + double(rmax);
        const int tg = targets[t];
        const float tlogit = (tg >= 0 && tg < V) ? row[tg] : -INFINITY;
        const double nllv = lse - double(tlogit);
        nll[t] = float(std::isfinite(nllv) ? nllv : 1e30);
        const int32_t* ids = ref_ids + size_t(t) * size_t(topk);
        const float* pr = ref_probs + size_t(t) * size_t(topk);
        double kv = 0.0;
        for (int i = 0; i < topk; ++i) {
            const int id = ids[i];
            const float p = pr[i];
            const float lp = logf(p > 1e-30f ? p : 1e-30f);
            const double lq = (id >= 0 && id < V) ? (double(row[id]) - lse) : -1e30;
            kv += double(p) * (double(lp) - lq);
        }
        kld[t] = float(kv);
        top1_match[t] = (shi[0] == ids[0]) ? 1 : 0;
    }
}

enum Family {
    F_EMBED = 0,
    F_PLE = 1,
    F_HC = 2,
    F_GDN = 3,
    F_QSA = 4,
    F_ROUTER_SHARED = 5,
    F_MOE = 6,
    F_LM = 7,
    F_COUNT = 8
};

constexpr int kMaxProfEvents = 2048;

// ---- spec-decode target tap capture kernels ----
// Post-layer HC residual mean: 0.25 * sum_s (res_s + block_out * inj[s]),
// written into dst[t * 10240 + slot * 2048 + e].
__global__ void __launch_bounds__(256) capture_tap_post_mean_kernel(
    const float* __restrict__ res, const float* __restrict__ block_out,
    const float* __restrict__ inj, int T, int slot, float* __restrict__ dst) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int e = tid * 8;
    const float4 b0 = *reinterpret_cast<const float4*>(block_out + size_t(t) * 2048 + e);
    const float4 b1 = *reinterpret_cast<const float4*>(block_out + size_t(t) * 2048 + e + 4);
    const float bo[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
    float mean[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float w = inj[size_t(t) * 4 + s];
        const float* rp = res + size_t(t) * 8192 + size_t(s) * 2048 + e;
        const float4 r0 = *reinterpret_cast<const float4*>(rp);
        const float4 r1 = *reinterpret_cast<const float4*>(rp + 4);
        const float rv[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
#pragma unroll
        for (int k = 0; k < 8; ++k) mean[k] = fmaf(bo[k], w, mean[k] + rv[k]);
    }
    float* o = dst + size_t(t) * 10240 + size_t(slot) * 2048 + e;
#pragma unroll
    for (int k = 0; k < 8; ++k) o[k] = 0.25f * mean[k];
}

// Copy one 2048-dim tap slice into packed [T][10240] at slot offset.
__global__ void capture_tap_copy_slot_kernel(const float* __restrict__ src, int T, int slot,
                                             float* __restrict__ dst) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = T * 2048;
    if (idx >= total) return;
    const int t = idx >> 11;
    const int e = idx & 2047;
    dst[size_t(t) * 10240 + size_t(slot) * 2048 + e] = src[idx];
}

// P5L-4: update QSA position scalar between <=512 prefill sub-slices.
__global__ void set_prefill_pos_kernel(int32_t* __restrict__ pos_dev, int pos) {
    if (blockIdx.x == 0 && threadIdx.x == 0) *pos_dev = pos;
}

// Multimodal decode M-RoPE offset scalar (uniform t/h/w = slot + offset for
// text tokens decoded after a multimodal prompt).
__global__ void set_rope_off_kernel(int32_t* __restrict__ rope_off, int off) {
    if (blockIdx.x == 0 && threadIdx.x == 0) *rope_off = off;
}

// Phase 5E-1C: materialize the exact layer-39 combined 4-stream residual
// entering head_hc: dst[t][s][e] = res[t][s][e] + inj[t][s] * block_out[t][e].
// 256 threads x 8 elems per 2048 channel span; one block per token.
__global__ void __launch_bounds__(256) capture_mtp_residual_kernel(
    const float* __restrict__ res, const float* __restrict__ block_out,
    const float* __restrict__ inj, int T, float* __restrict__ dst) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int off = tid * 8;
    const float4 b0 = *reinterpret_cast<const float4*>(block_out + size_t(t) * 2048 + off);
    const float4 b1 = *reinterpret_cast<const float4*>(block_out + size_t(t) * 2048 + off + 4);
    const float bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float w = inj[size_t(t) * 4 + s];
        const size_t rbase = size_t(t) * 8192 + size_t(s) * 2048 + off;
        const float4 r0 = *reinterpret_cast<const float4*>(res + rbase);
        const float4 r1 = *reinterpret_cast<const float4*>(res + rbase + 4);
        float4 o0, o1;
        o0.x = fmaf(bv[0], w, r0.x);
        o0.y = fmaf(bv[1], w, r0.y);
        o0.z = fmaf(bv[2], w, r0.z);
        o0.w = fmaf(bv[3], w, r0.w);
        o1.x = fmaf(bv[4], w, r1.x);
        o1.y = fmaf(bv[5], w, r1.y);
        o1.z = fmaf(bv[6], w, r1.z);
        o1.w = fmaf(bv[7], w, r1.w);
        *reinterpret_cast<float4*>(dst + rbase) = o0;
        *reinterpret_cast<float4*>(dst + rbase + 4) = o1;
    }
}

// Phase 5E-1C: 2 MiB-aligned THP-backed pinned host arena for the extended
// trunk + layer-40 MTP cold INT8 pool (same ownership rules as loader).
void* alloc_cold_host_arena(size_t bytes, bool& pinned, bool& registered) {
    void* raw = nullptr;
    pinned = false;
    registered = false;
    if (posix_memalign(&raw, size_t(2) << 20, bytes) != 0) raw = nullptr;
    if (raw) {
#if defined(MADV_HUGEPAGE)
        (void)madvise(raw, bytes, MADV_HUGEPAGE);
#endif
        if (cudaHostRegister(raw, bytes, cudaHostRegisterDefault) == cudaSuccess) {
            pinned = true;
            registered = true;
        } else {
            cudaGetLastError();
            std::free(raw);
            raw = nullptr;
        }
    }
    if (!raw) {
        if (cudaHostAlloc(&raw, bytes, cudaHostAllocPortable) == cudaSuccess) {
            pinned = true;
        } else {
            cudaGetLastError();
            if (posix_memalign(&raw, 64, bytes) != 0) raw = nullptr;
        }
    }
    return raw;
}

void free_cold_host_arena(void* raw, bool pinned, bool registered) {
    if (!raw) return;
    if (registered) {
        cudaHostUnregister(raw);
        std::free(raw);
    } else if (pinned) {
        cudaFreeHost(raw);
    } else {
        std::free(raw);
    }
}

// ---- O8 hybrid prefix state anchor host layout (SERVER_WIREUP.md section 3) ----
constexpr uint32_t kPrefixSnapMagic = 0x41345143u;  // 'CQ4A'
// v3: kv_reset_epoch (invalidated only by KV reset/reclaim/zero or cold-chunk
// transition; hot-expert eviction no longer invalidates prefix anchors).
constexpr uint32_t kPrefixSnapVersion = 3;
constexpr size_t kPrefixSnapHeaderBytes = 256;

struct PrefixSnapHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t n_gdn;
    uint32_t n_qsa;
    uint32_t raw_bytes;
    uint32_t flags;
    uint64_t prefix_tokens;
    uint64_t generation;
    uint64_t off_rec;
    uint64_t off_conv;
    uint64_t off_ple;
    uint64_t off_ring;
    uint64_t off_ring_sc;
    uint64_t bytes_rec;
    uint64_t bytes_conv;
    uint64_t bytes_ple;
    uint64_t bytes_ring;
    uint64_t bytes_ring_sc;
    uint64_t total_bytes;
    int64_t pc_seq_len;
    int64_t cur_pos;
    int32_t last_tokens[2];
    int32_t qsa_pos;
    uint64_t off_draft_k;
    uint64_t off_draft_v;
    uint64_t bytes_draft_kv;
    // Phase 8M (O2 + O8): KV-reset epoch. An anchor is restorable only when
    // the KV pages it depends on were not reclaimed/zeroed (or the prefill
    // chunk grid changed via lazy-cold activation) since capture. Hot-expert
    // composition changes (eviction/restore) do NOT invalidate anchors: KV
    // pages already in VRAM are unchanged and suffix tokens simply use the
    // current hot/cold placement.
    uint64_t kv_reset_epoch;
    // Multimodal M-RoPE state at the captured prefix boundary:
    //   mrope_text_pos  = M-RoPE text position corresponding to slot prefix_tokens
    //   mrope_pos_delta = next_text_pos - prompt_len (decode RoPE offset) of the
    //                     capturing request; 0 for text-only prefixes.
    int32_t mrope_text_pos;
    int32_t mrope_pos_delta;
    uint64_t reserved[7];
};
static_assert(sizeof(PrefixSnapHeader) == kPrefixSnapHeaderBytes, "prefix snap header size");


// ===========================================================================
// Exact stochastic sampling (temperature / top_p / top_k / presence_penalty /
// frequency_penalty / repetition_penalty / seed) on GPU logits rows.
//
// Design:
//  - Greedy (temperature <= 0) never touches any of these buffers/kernels.
//  - Penalties + exact top-K candidate selection run on the GPU (MSD radix
//    select over order-preserving float keys, fully device-side across 4
//    passes with zero host syncs between passes).  Penalties use a dense
//    per-request packed count table: low 20 bits = generated-token count,
//    bit 31 = repetition-penalty presence (prompt + generated tokens).
//  - Per verify chain row the draft prefix is injected as a tiny extra-token
//    list (<= 15 entries), so one base top-(top_k+m) candidate set plus the
//    adjusted extra-token logits is mathematically exact.
//  - softmax / top_p / seed RNG / rejection sampling run on the host over the
//    small exact candidate set (<= kSampMaxK), or a full-vocab CPU fallback
//    when top_k is disabled or larger than the GPU candidate cap.
//  - Speculative decoding uses exact Leviathan/Chen delta-proposal rejection:
//    accept draft x with probability p(x); on first rejection sample from
//    p(.)/(1-p(x)) over all y != x.  P(emit y) == p(y) exactly for every y.
// ===========================================================================
constexpr int kSampMaxRows = 16;
constexpr int kSampMaxK = 256;         // GPU top-k candidate cap (after +m)
constexpr int kSampGatherCap = 512;    // per-row >threshold + tie gather cap
constexpr int kSampBlocks = 16;        // CTAs per row for radix histograms
constexpr int kSampMaxExtra = 128;     // 16 rows -> m=15 -> 15*16/2 = 120
constexpr int kSampUpdCap = 64;
constexpr int kSampHistBins = 256;
constexpr uint32_t kSampCountMask = (1u << 20) - 1u;
constexpr uint32_t kSampRepBit = 0x80000000u;

struct EngRadixState {
    uint32_t prefix;
    uint32_t rem_k;
    uint32_t total_k;
    uint32_t thresh;
    uint32_t c_gt;
    uint32_t c_eq;
    uint32_t gather_n;
    uint32_t tie_n;
};

__device__ __forceinline__ uint32_t eng_samp_float_key(float f) {
    if (f == 0.0f) f = 0.0f;
    const uint32_t u = __float_as_uint(f);
    const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ float eng_samp_penalized(float raw, uint32_t packed,
                                                     float rep, float pres, float freq) {
    const uint32_t gc = packed & kSampCountMask;
    const bool rep_hit = (packed & kSampRepBit) != 0u;
    float v = raw;
    if (rep_hit && rep != 1.0f) v = (v > 0.0f) ? (v / rep) : (v * rep);
    if (gc > 0u) {
        if (pres != 0.0f) v -= pres;
        if (freq != 0.0f) v -= freq * float(gc);
    }
    return v;
}

__global__ void eng_samp_radix_init_kernel(EngRadixState* __restrict__ st, int n_rows,
                                           int K) {
    const int r = blockIdx.x;
    if (r >= n_rows || threadIdx.x != 0) return;
    EngRadixState s{};
    s.prefix = 0u;
    s.rem_k = uint32_t(K);
    s.total_k = uint32_t(K);
    st[r] = s;
}

__global__ void __launch_bounds__(256) eng_samp_radix_hist_kernel(
    const float* __restrict__ logits, const int32_t* __restrict__ row_idx, int V,
    const uint32_t* __restrict__ counts, float rep, float pres, float freq, int shift,
    int nb, const EngRadixState* __restrict__ state, uint32_t* __restrict__ hist_out) {
    __shared__ uint32_t sh[256];
    const int r = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    sh[tid] = 0u;
    __syncthreads();
    const int row = row_idx[r];
    const float* rp = logits + size_t(row) * size_t(V);
    const uint32_t pref = state[r].prefix;
    const int stride = nb * 256;
    const int hs = shift + 8;
    for (int i = b * 256 + tid; i < V; i += stride) {
        const float v = eng_samp_penalized(rp[i], counts[i], rep, pres, freq);
        const uint32_t key = eng_samp_float_key(v);
        if (hs < 32) {
            if ((key >> hs) != (pref >> hs)) continue;
        }
        const uint32_t bin = (key >> shift) & 0xFFu;
        atomicAdd(&sh[bin], 1u);
    }
    __syncthreads();
    hist_out[(size_t(r) * size_t(nb) + size_t(b)) * size_t(kSampHistBins) + size_t(tid)] =
        sh[tid];
}

__global__ void __launch_bounds__(256) eng_samp_radix_finalize_kernel(
    EngRadixState* __restrict__ state, const uint32_t* __restrict__ hist_in, int n_rows,
    int nb, int shift) {
    __shared__ uint32_t sh_tot[256];
    const int r = blockIdx.x;
    if (r >= n_rows) return;
    const int tid = threadIdx.x;
    uint32_t sum = 0u;
    for (int b = 0; b < nb; ++b)
        sum += hist_in[(size_t(r) * size_t(nb) + size_t(b)) * size_t(kSampHistBins) +
                       size_t(tid)];
    sh_tot[tid] = sum;
    __syncthreads();
    if (tid == 0) {
        EngRadixState s = state[r];
        const uint32_t need = s.rem_k;
        uint32_t cum = 0u;
        int chosen = -1;
        for (int bin = 255; bin >= 0; --bin) {
            const uint32_t c = sh_tot[bin];
            if (c == 0u) continue;
            if (cum + c >= need) {
                chosen = bin;
                break;
            }
            cum += c;
        }
        if (chosen < 0) chosen = 0;
        s.rem_k = (need > cum) ? (need - cum) : 1u;
        s.prefix |= (uint32_t(chosen) << shift);
        if (shift == 0) {
            s.thresh = s.prefix;
            s.c_gt = (s.total_k >= s.rem_k) ? (s.total_k - s.rem_k) : 0u;
            s.c_eq = sh_tot[chosen];
            s.gather_n = 0u;
            s.tie_n = 0u;
        }
        state[r] = s;
    }
}

__global__ void __launch_bounds__(256) eng_samp_radix_gather_kernel(
    const float* __restrict__ logits, const int32_t* __restrict__ row_idx, int V,
    const uint32_t* __restrict__ counts, float rep, float pres, float freq,
    EngRadixState* __restrict__ state, int nb, int cap, uint32_t* __restrict__ out_keys,
    int32_t* __restrict__ out_ids, uint32_t* __restrict__ tie_keys,
    int32_t* __restrict__ tie_ids) {
    const int r = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int row = row_idx[r];
    const float* rp = logits + size_t(row) * size_t(V);
    const uint32_t thresh = state[r].thresh;
    const int stride = nb * 256;
    for (int i = b * 256 + tid; i < V; i += stride) {
        const float v = eng_samp_penalized(rp[i], counts[i], rep, pres, freq);
        const uint32_t key = eng_samp_float_key(v);
        if (key > thresh) {
            const uint32_t pos = atomicAdd(&state[r].gather_n, 1u);
            if (pos < uint32_t(cap)) {
                out_keys[size_t(r) * size_t(cap) + size_t(pos)] = key;
                out_ids[size_t(r) * size_t(cap) + size_t(pos)] = i;
            }
        } else if (key == thresh) {
            const uint32_t pos = atomicAdd(&state[r].tie_n, 1u);
            if (pos < uint32_t(cap)) {
                tie_keys[size_t(r) * size_t(cap) + size_t(pos)] = key;
                tie_ids[size_t(r) * size_t(cap) + size_t(pos)] = i;
            }
        }
    }
}

__global__ void eng_samp_gather_extra_kernel(const float* __restrict__ logits,
                                             const int32_t* __restrict__ row_idx, int V,
                                             const int32_t* __restrict__ extra_pos,
                                             const int32_t* __restrict__ extra_tok,
                                             int n_extra, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_extra) return;
    const int row = row_idx[extra_pos[i]];
    out[i] = logits[size_t(row) * size_t(V) + size_t(extra_tok[i])];
}

__global__ void eng_samp_counts_update_kernel(uint32_t* __restrict__ counts,
                                              const uint32_t* __restrict__ ids,
                                              const uint32_t* __restrict__ vals, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) counts[ids[i]] = vals[i];
}

inline uint32_t samp_float_key_host(float f) {
    if (f == 0.0f) f = 0.0f;
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

inline float samp_key_to_float_host(uint32_t key) {
    const uint32_t mask = (key & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    const uint32_t u = key ^ mask;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline double samp_apply_penalties_host(double z, uint32_t base_packed, int extra_count,
                                        double rep, double pres, double freq) {
    const uint32_t base_gc = base_packed & kSampCountMask;
    const bool rep_hit = ((base_packed & kSampRepBit) != 0u) || (extra_count > 0);
    double v = z;
    if (rep_hit && rep != 1.0) v = (v > 0.0) ? (v / rep) : (v * rep);
    const double total_gc = double(base_gc) + double(extra_count);
    if (total_gc > 0.0) {
        if (pres != 0.0) v -= pres;
        if (freq != 0.0) v -= freq * total_gc;
    }
    return v;
}

struct SampRng {
    uint64_t s = 0x9E3779B97F4A7C15ull;
    void seed(uint64_t v) {
        uint64_t z = v + 0x9E3779B97F4A7C15ull;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        s = z ^ (z >> 31);
        if (s == 0) s = 0x9E3779B97F4A7C15ull;
    }
    uint64_t next_u64() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    double uniform() {
        return double(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
};

struct SampRowDist {
    bool sparse = false;
    std::vector<int32_t> ids;
    std::vector<double> weights;
    std::vector<double> w;  // dense fallback only
    double Z = 0.0;

    double weight_of(int tok) const {
        if (tok < 0) return 0.0;
        if (sparse) {
            for (size_t k = 0; k < ids.size(); ++k)
                if (ids[k] == tok) return weights[k];
            return 0.0;
        }
        if (size_t(tok) >= w.size()) return 0.0;
        return w[size_t(tok)];
    }

    uint32_t sample(double u, int exclude) const {
        if (sparse) {
            const double wx = exclude >= 0 ? weight_of(exclude) : 0.0;
            const double zres = Z - wx;
            if (!(zres > 0.0)) {
                for (int32_t id : ids)
                    if (id != exclude) return uint32_t(id);
                return 0u;
            }
            const double target = u * zres;
            double cum = 0.0;
            int last = -1;
            for (size_t k = 0; k < ids.size(); ++k) {
                if (ids[k] == exclude) continue;
                const double wk = weights[k];
                if (!(wk > 0.0)) continue;
                cum += wk;
                last = ids[k];
                if (target < cum) return uint32_t(ids[k]);
            }
            if (last >= 0) return uint32_t(last);
            for (int32_t id : ids)
                if (id != exclude) return uint32_t(id);
            return 0u;
        }
        const double wx =
            (exclude >= 0 && size_t(exclude) < w.size()) ? w[size_t(exclude)] : 0.0;
        const double zres = Z - wx;
        if (!(zres > 0.0)) {
            for (size_t v = 0; v < w.size(); ++v)
                if (int(v) != exclude && w[v] > 0.0) return uint32_t(v);
            return 0u;
        }
        const double target = u * zres;
        double cum = 0.0;
        int last = -1;
        const int V = int(w.size());
        for (int v = 0; v < V; ++v) {
            if (v == exclude) continue;
            const double wv = w[size_t(v)];
            if (!(wv > 0.0)) continue;
            cum += wv;
            last = v;
            if (target < cum) return uint32_t(v);
        }
        if (last >= 0) return uint32_t(last);
        for (int v = 0; v < V; ++v)
            if (v != exclude && w[size_t(v)] > 0.0) return uint32_t(v);
        return 0u;
    }
};

// Exact host-side nucleus (top_p) filter over dense weights w indexed by
// scalar key sc[v] (descending sc, ascending vocab id tie-break). Zeros out
// excluded weights and returns the kept mass.
inline double samp_nucleus_filter_host(const std::vector<float>& sc,
                                       std::vector<double>& w, double top_p,
                                       double total_Z) {
    const int V = int(sc.size());
    if (!(top_p < 1.0) || !(total_Z > 0.0)) return total_Z;
    const double target = top_p * total_Z;
    if (!(target > 0.0)) {
        int best = -1;
        for (int v = 0; v < V; ++v) {
            if (!(w[size_t(v)] > 0.0)) continue;
            if (best < 0 || sc[size_t(v)] > sc[size_t(best)]) best = v;
        }
        if (best < 0) return total_Z;
        double kept = w[size_t(best)];
        for (int v = 0; v < V; ++v)
            if (v != best) w[size_t(v)] = 0.0;
        return kept;
    }
    uint32_t prefix = 0u;
    double mass_above = 0.0;
    bool failed = false;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        const int hs = shift + 8;
        double bins[256] = {};
        for (int v = 0; v < V; ++v) {
            const double wv = w[size_t(v)];
            if (!(wv > 0.0)) continue;
            const uint32_t key = samp_float_key_host(sc[size_t(v)]);
            if (hs < 32 && (key >> hs) != (prefix >> hs)) continue;
            bins[(key >> shift) & 0xFF] += wv;
        }
        double cum = mass_above;
        int chosen = -1;
        for (int b = 255; b >= 0; --b) {
            const double c = bins[b];
            if (!(c > 0.0)) continue;
            if (cum + c >= target) {
                chosen = b;
                break;
            }
            cum += c;
        }
        if (chosen < 0) {
            failed = true;
            break;
        }
        mass_above = cum;
        prefix |= uint32_t(chosen) << shift;
    }
    if (failed) return total_Z;
    const uint32_t thresh = prefix;
    double mass_gt = 0.0;
    for (int v = 0; v < V; ++v) {
        const double wv = w[size_t(v)];
        if (!(wv > 0.0)) continue;
        if (samp_float_key_host(sc[size_t(v)]) > thresh) mass_gt += wv;
    }
    bool done = (mass_gt >= target);
    double cum = mass_gt;
    double kept = 0.0;
    for (int v = 0; v < V; ++v) {
        const double wv = w[size_t(v)];
        if (!(wv > 0.0)) continue;
        const uint32_t key = samp_float_key_host(sc[size_t(v)]);
        bool keep = false;
        if (key > thresh) {
            keep = true;
        } else if (key == thresh && !done) {
            keep = true;
            cum += wv;
            if (cum >= target) done = true;
        }
        if (keep)
            kept += wv;
        else
            w[size_t(v)] = 0.0;
    }
    return kept;
}

struct SampRun {
    SamplingParams sp;
    bool greedy = true;
    bool gpu_capable = false;
    uint64_t base_seed = 0;
    SampRng rng;
    double ms = 0.0;
    int64_t calls = 0;
    std::vector<uint16_t> extra_tab;
    std::vector<int> extra_touched;
    std::vector<float> cpu_pl;
};

}  // namespace

// End-of-turn stop set for greedy generation (matches Qwen4 generation_config:
// eos_token_id = [<|im_end|>, <|endoftext|>]).
inline bool is_eos_token(uint32_t t) {
    return t == uint32_t(Qwen4Config::kEosTokenId) || t == 248046u;
}

struct CitrusEngine::Impl {
    EngineOptions opts;
    int kv_mode = 0;  // P5F-2: resolved 0 INT8, 1 Q4Rot, 2 K8V4Rot
    EngineInfo info;
    Qwen4Model model;
    Qwen4Gpu gpu;
    VramPlan plan;
    cudaStream_t stream = nullptr;
    // P7C-5A: second stream for the tree-round rollback (GDN/PLE/QSA restore)
    // overlapped with the next round's draft on the main stream.
    cudaStream_t rollback_stream = nullptr;
    // Wave 8B: auxiliary stream/events for overlapping the shared-expert
    // gate/up with routed MoE decode work (bit-identical, event-ordered).
    cudaStream_t aux_stream = nullptr;
    cudaEvent_t ev_aux_fork[40] = {};
    cudaEvent_t ev_aux_join[40] = {};

    bool rb_side_pending = false;
    // P7C-5A: pending winning-path rollback launched after the next round's
    // draft graph is enqueued (so it runs on the side stream only while the
    // host builds/prepares the tree, never competing with draft GPU work).
    bool rb_pending = false;
    RollbackPath rb_pending_win;
    QsaCommitDesc rb_pending_cd;
    bool rb_pending_has_cd = false;
    DenseScratch dense;
    PrefillDenseScratch pf_dense;
    LmHeadContext lhc;
    RouterSharedScratch rss;
    RouterSharedScratch rss_pf;
    GdnContext gctx;
    GdnPrefillContext gdn_pf;
    QsaContext qctx;
    PleContext pc;
    PleGpuContext ple_gpu;
    GpuHcContext hc_scratch;
    HcPrefillContext hc_pf;
    std::vector<GpuHcContext> hc_attn;
    std::vector<GpuHcContext> hc_mlp;
    GpuHcContext hc_head;
    GpuMoeContext moe_ctx;
    ColdExpertEngine* cold = nullptr;
    bool cold_armed = false;
    int pf_max_M = 0;
    // Adaptive dense/attention sub-slice for the large-M prefill path
    // (<= pf_slice tokens per HC/GDN/QSA/PLE/router/shared call). 1024 lifts
    // the dense GEMM token-batch (better wave fill on O<=2048 projections,
    // half the per-slice launch count) when the loaded model leaves enough
    // free VRAM; tight-VRAM EXL3 keeps the 512-token slices.
    int pf_slice = 512;
    float* pf_tap_buf = nullptr;  // [pf_max_M][10240] prefill spec tap capture
    // P5J: shared prefill arena. Overlaps sequential HC/GDN/QSA/PLE/MoE
    // prefill scratch AND decode buffers that are idle during prefill.
    uint8_t* prefill_arena = nullptr;
    size_t prefill_arena_bytes = 0;
    size_t prefill_overlay_used = 0;
    size_t prefill_late_token_off = 0, prefill_late_token_bytes = 0;
    size_t prefill_late_ple_off = 0, prefill_late_ple_bytes = 0;
    bool prefill_arena_active = false;
    bool prefill_late_bound = false;
    bool last_forward_prefill = false;
    int hot_per_layer = 0, cold_per_layer = 0, pages_per_layer = 0;
    // Phase 8E O2: elastic VMM KV cache + lendable hot-expert tail.
    bool elastic_active = false;
    int cold_stride = 0;       // per-layer cold pool stride (>= cold_per_layer)
    int elastic_cold_cap = 0;  // max cold slots per layer (lendable tail)
    int elastic_hot_floor = 0; // min hot slots per layer after eviction
    int elastic_base_hot = 0;  // load-time hot slots per layer
    bool elastic_maps_dirty = false;
    int elastic_last_log_tokens = 0;
    uint64_t elastic_last_log_evicted = 0;
    // GGUF elastic cold==0 -> cold>0 transition: the FP16 cold engine +
    // cold-capable CUDA graphs are only created when the first tail-slot
    // eviction is actually required (zero overhead for short/medium prompts).
    bool elastic_lazy_cold = false;
    // O8 anchor invalidation epoch: bumped only on KV reclaim/shrink/zero.
    // Fresh-chunk KV growth, hot-expert evictions, and lazy-cold activation
    // leave prefix KV pages intact and do not change the epoch.
    uint64_t kv_reset_epoch = 0;
    // Phase 12C: transient vision-encode VRAM borrow state.
    bool vision_borrow_active = false;
    int vision_yielded_chunks = 0;
    std::vector<ExpertHost> cold_experts;
    std::vector<uint16_t> gguf_unit_f16;  // 2048 x fp16 1.0 (0x3C00) for GGUF cold views
    int64_t cur_pos = 0;
    // Phase 8V: active multimodal run (nullptr = text-only path).
    const MultimodalInput* mm_cur = nullptr;
    // Multimodal M-RoPE state restored from a prefix anchor snapshot.
    int restored_mrope_text_pos = -1;
    int restored_mrope_pos_delta = 0;
    // Sets the device scalar RoPE offset used by decode/verify kernels. Must be
    // 0 before text prefill/decode; set to (next_text_pos - prompt_len) for
    // multimodal decode (text tokens after an image carry uniform t=h=w pos).
    void set_rope_pos_offset(int32_t off) {
        if (!initialized || !qctx.rope_pos_off) return;
        set_rope_off_kernel<<<1, 1, 0, stream>>>(qctx.rope_pos_off, off);
    }
    bool initialized = false;
    // Phase 8D (F3): L2 persisting window for the first QSA layer's compact
    // pooled indexer keys, sized to the active KV span. Measured on the
    // router-fixed build: opt-in F3 is neutral in short runs but -0.3%
    // (active window) to -1.3% (full-ctx window) on 64K-active agent_long
    // because reserving L2 set-aside costs more than the persisted keys save
    // on the 4 MB L2. Therefore left OFF by default; Q4_L2_PERSIST=1 opts in,
    // Q4_L2_PERSIST_DEBUG=1 prints the applied window.
    int l2p_mode = 0;  // 0 default off, 1 opt-in on
    bool l2p_dbg = false;
    bool l2p_set = false;
    void* l2p_base = nullptr;
    size_t l2p_bytes = 0;
    void configure_l2_persist(int active_tokens) {
        if (l2p_mode != 1 || plan.ctx_tokens <= 0) return;
        int win_tok = active_tokens;
        if (win_tok > plan.ctx_tokens) win_tok = plan.ctx_tokens;
        if (win_tok < 1) win_tok = 1;
        int maxpers = 0;
        cudaDeviceGetAttribute(&maxpers, cudaDevAttrMaxPersistingL2CacheSize, 0);
        if (maxpers <= 0) return;
        void* base = nullptr;
        int il_sel = -1;
        for (int il = 0; il < Qwen4Config::kLayers; ++il) {
            Qwen4LayerGpu& L = gpu.layers[il];
            if (L.is_gdn) continue;
            base = reinterpret_cast<void*>(L.qsa.idx_pool);
            il_sel = il;
            break;
        }
        if (!base) return;
        const size_t pool_slots = size_t(win_tok) / 4ull + 2ull;
        size_t key_bytes = pool_slots * size_t(qsa_kv_idx_pool_key_bytes(kv_mode));
        if (key_bytes > size_t(maxpers)) key_bytes = size_t(maxpers);
        if (key_bytes == 0) return;
        if (l2p_set && l2p_base == base && l2p_bytes == key_bytes) return;
        size_t setaside = (key_bytes + 65535ull) & ~size_t(65535ull);
        if (setaside > size_t(maxpers)) setaside = size_t(maxpers);
        cudaError_t le = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, setaside);
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.base_ptr = base;
        attr.accessPolicyWindow.num_bytes = key_bytes;
        attr.accessPolicyWindow.hitRatio = 1.0f;
        attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
        cudaError_t e = cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow,
                                               &attr);
        l2p_set = true;
        l2p_base = base;
        l2p_bytes = key_bytes;
        if (l2p_dbg)
            std::fprintf(stderr,
                         "[F3 L2 persist] active=%d layer=%d bytes=%zu setaside=%zu "
                         "maxpers=%d limit_rc=%d attr_rc=%d\n",
                         win_tok, il_sel, key_bytes, setaside, maxpers, int(le), int(e));
    }

    // ---- Speculative decoding (DFlash2 + Suffix) state ----
    bool spec_enabled = false;
    bool spec_use_suffix = false;
    bool tree_pipeline = false;  // P5B-2D: Tree-DFlash2 / T=16 chain verification
    DFlash2Gpu df;
    GdnRollbackState gdn_rb;
    std::vector<int> gdn_slot_of_layer;  // 40 -> slot 0..29 or -1
    SuffixMatcher suffix;
    int suffix_upto = 0;               // tokens already appended to suffix matcher
    // P5B-2D tree metadata: pinned host struct copied into the device struct
    // by a captured cudaMemcpyAsync (zero graph recapture per round).
    TreeMeta* p_tree_meta = nullptr;
    TreeMeta* d_tree_meta = nullptr;
    cudaGraphExec_t graph_t1_tree_lo = nullptr;
    cudaGraphExec_t graph_t1_tree_hi = nullptr;
    cudaGraphExec_t graph_t2_tree_lo = nullptr;
    cudaGraphExec_t graph_t2_tree_hi = nullptr;
    cudaGraphExec_t graph_t3_tree_lo = nullptr;
    cudaGraphExec_t graph_t3_tree_hi = nullptr;
    cudaGraphExec_t graph_t4_tree_lo = nullptr;
    cudaGraphExec_t graph_t4_tree_hi = nullptr;
    cudaGraphExec_t graph_t8_tree_lo = nullptr;
    cudaGraphExec_t graph_t8_tree_hi = nullptr;
    cudaGraphExec_t graph_t16_tree_lo = nullptr;
    cudaGraphExec_t graph_t16_tree_hi = nullptr;
    // P5K-2A EVICT per-round tree sizing model (locked defaults).
    TreeEvictParams evict_params;
    // Spec-decode phase timing events (stream-ordered, read after syncs).
    bool spec_timing_ready = false;
    cudaEvent_t ev_snap0 = nullptr, ev_snap1 = nullptr;
    cudaEvent_t ev_ver0 = nullptr, ev_ver1 = nullptr;
    cudaEvent_t ev_rb0 = nullptr, ev_rb1 = nullptr;
    cudaEvent_t ev_dr0 = nullptr, ev_dr1 = nullptr;
    cudaEvent_t ev_sel1 = nullptr;
    cudaEvent_t ev_rb_done = nullptr;
    cudaEvent_t ev_work_done = nullptr;
    cudaEvent_t ev_pr0 = nullptr, ev_pr1 = nullptr;
    float* d_ple_hist_snap = nullptr;  // [8192*9]
    // Wave 7B: runtime decode cold-partial format flag (device int, read by
    // captured decode graphs; 1 = FP16 partials, 0 = FP32).
    int* d_partial_fp16 = nullptr;
    int partial_fp16_host = -1;
    void set_moe_partial_fp16_flag(int P) {
        if (!d_partial_fp16) return;
        int v = 0;
        if (model.format == ModelFormat::EXL3 && exl3_partial_fp16_enabled() &&
            exl3_partial_fp16_decode_auto())
            v = (P >= 8192) ? 1 : 0;
        const char* e = std::getenv("Q4_EXL3_PARTIAL_FP16_DECODE");
        if (e && e[0] == '1' && model.format == ModelFormat::EXL3 &&
            exl3_partial_fp16_enabled())
            v = 1;
        if (v != partial_fp16_host) {
            (void)cudaMemcpyAsync(d_partial_fp16, &v, sizeof(int),
                                  cudaMemcpyHostToDevice, stream);
            partial_fp16_host = v;
        }
    }
    float* d_ple_nvec_save = nullptr;  // [8*8192]
    int32_t* d_topk_ids = nullptr;     // [7*16]
    float* d_topk_vals = nullptr;      // [7*16]
    int32_t* p_topk_ids = nullptr;     // pinned [7*16]
    float* p_topk_vals = nullptr;      // pinned [7*16]
    float* p_hproj = nullptr;          // pinned [7*256]
    float* p_noise_embed = nullptr;    // pinned [8*2048]
    std::vector<float> mask_embed;     // [2048]
    // Per-forward tap capture / rollback save controls.
    bool cap_taps = false;
    bool cap_active = false;
    int cap_tap_mode = 0;
    float* cap_tap_buf = nullptr;
    float* gdn_rb_token_save = nullptr;
    int gdn_rb_save_T = 0;
    uint64_t spec_rollback_bytes = 0;

    // ---- Phase 5E-1C native MTP drafter (--drafter mtp) ----
    bool use_mtp = false;
    MtpModel mtp_model;
    MtpGpu mtp_gpu;
    float* d_mtp_tgt_res = nullptr;  // [mtp_rows][8192] target layer-39 residual
    float* d_mtp_r_last = nullptr;   // [8192] MTP R_in for next round / last prompt R
    float* d_mtp_r_tmp = nullptr;    // [8192] draft ping-pong R_out
    float* d_mtp_emb = nullptr;      // [mtp_chunk][2048] FP32 target embeddings
    uint32_t* d_mtp_tok_dev = nullptr;  // [1] MTP lm_head argmax
    uint32_t* p_mtp_tok = nullptr;      // pinned [1]
    float* p_mtp_emb_ring = nullptr;    // pinned [4][mtp_chunk][2048]
    int mtp_chunk = 0;
    int mtp_rows = 0;
    static constexpr int kMtpEmbRing = 4;
    cudaEvent_t mtp_emb_ev[kMtpEmbRing] = {};
    bool mtp_emb_ev_ready[kMtpEmbRing] = {};
    uint64_t mtp_engine_scratch_bytes = 0;

    // Device buffers
    float* d_res = nullptr;       // [rows][8192]
    float* d_mixed = nullptr;     // [rows][2048]
    float* d_attn_out = nullptr;  // [min(rows,512)][2048]; P5L-4 aliases arena tail
    bool d_attn_out_arena = false;
    float* d_block = nullptr;     // [rows][2048] final MLP block_out
    float* d_logprobs = nullptr;  // [rows]
    int32_t* d_targets = nullptr; // [rows]

    // Pinned host staging
    int32_t* p_ids = nullptr;     // [128]
    float* p_weights = nullptr;   // [128]
    float* p_res_in = nullptr;    // [rows*8192]
    float* p_res_out = nullptr;   // [rows*8192] mapped pinned; slice-1 tap storage
    float* p_res_out_dev = nullptr; // cudaHostGetDevicePointer(p_res_out)
    float* p_logprobs = nullptr;  // [16]
    int32_t* p_argmax = nullptr;  // [16]
    uint8_t* p_is_host = nullptr; // [128]
    int32_t* p_targets = nullptr; // [16]
    float* p_ple_z = nullptr;     // pinned [16][2048] n-gram gather
    std::vector<float> emb_tmp;

    // Phase 12 stochastic sampling scratch (lazily allocated on first
    // temperature > 0 request; zero allocations/calls on the greedy path).
    bool samp_bufs_ready = false;
    uint32_t* d_samp_counts = nullptr;  // [V] dense packed penalty counts
    uint32_t* p_samp_counts = nullptr;  // pinned host mirror [V]
    int32_t* d_samp_rowidx = nullptr;   // [kSampMaxRows]
    int32_t* p_samp_rowidx = nullptr;   // pinned [kSampMaxRows]
    uint32_t* d_samp_hist = nullptr;    // [rows][NB][256]
    EngRadixState* d_samp_state = nullptr;  // [kSampMaxRows]
    EngRadixState* p_samp_state = nullptr;  // pinned [kSampMaxRows]
    uint32_t* d_samp_ckey = nullptr;    // [rows][kSampGatherCap]
    int32_t* d_samp_cid = nullptr;
    uint32_t* d_samp_tkey = nullptr;
    int32_t* d_samp_tid = nullptr;
    uint32_t* p_samp_ckey = nullptr;    // pinned host copies
    int32_t* p_samp_cid = nullptr;
    uint32_t* p_samp_tkey = nullptr;
    int32_t* p_samp_tid = nullptr;
    int32_t* d_samp_epos = nullptr;     // [kSampMaxExtra]
    int32_t* d_samp_etok = nullptr;
    float* d_samp_eraw = nullptr;
    int32_t* p_samp_epos = nullptr;     // pinned
    int32_t* p_samp_etok = nullptr;
    float* p_samp_eraw = nullptr;
    uint32_t* d_samp_uid = nullptr;     // [kSampUpdCap]
    uint32_t* d_samp_uval = nullptr;
    uint32_t* p_samp_uid = nullptr;     // pinned
    uint32_t* p_samp_uval = nullptr;
    float* p_samp_full_logits = nullptr;  // lazily pinned [16][V] CPU fallback
    uint64_t samp_seed_counter = 1;

    // Profiler
    struct Prof {
        bool enabled = false;
        cudaEvent_t pool[kMaxProfEvents] = {};
        int npool = 0;
        int next_ev = 0;
        int open_fam = -1, open_ev = -1;
        struct Rec { int fam, e0, e1; };
        std::vector<Rec> recs;
        double acc[F_COUNT] = {};
        int64_t steps = 0;
    } prof;

    MoeStats moe_stats;
    // Router selection histogram for the most recent run_ppl(): [40][256].
    std::vector<uint64_t> expert_freq;
    // P2c expert placement profile [40][256] (host copy held for load).
    bool expert_profile_loaded = false;
    std::vector<uint64_t> placement_profile;
    // P2d single-graph captures: T=1 decode and T=8 verify rounds (lo/hi QSA
    // indexer pool-score variants). Graph covers memcpy(pos/res/ple_z) +
    // 40 layers (GPU PLE) + head + lm_head + argmax.
    cudaGraphExec_t graph_t1_lo = nullptr;
    cudaGraphExec_t graph_t1_hi = nullptr;
    cudaGraphExec_t graph_t8_lo = nullptr;
    cudaGraphExec_t graph_t8_hi = nullptr;
    // Dedicated T=8 speculative verify graphs (tap capture + GDN rollback save
    // baked into the captured forward/head/lm_head/argmax sequence).
    cudaGraphExec_t graph_t8_spec_lo = nullptr;
    cudaGraphExec_t graph_t8_spec_hi = nullptr;
    // P5B-2B: captured DFlash2 draft forward (+hidden_proj) and selector
    // graphs; start position read from d_draft_start so replay needs no rebuild.
    cudaGraphExec_t graph_draft = nullptr;
    cudaGraphExec_t graph_sel = nullptr;        // T_sel=7 fused selector (T=8)
    cudaGraphExec_t graph_sel_t3 = nullptr;     // T_sel=3 fused selector (T=4)
    // P7C-5A: combined draft forward + hidden_proj + selector + all H2D/D2H
    // copies in one graph (adaptive EVICT path; removes 2 launches + 5 copies
    // per round from the host critical path).
    cudaGraphExec_t graph_draft_sel = nullptr;
    int32_t* d_draft_start = nullptr;
    int32_t* p_draft_start = nullptr;  // pinned host staging for graph node
    // Suffix adaptive gate (P5B-2D): tracks the EMA of accepted draft tokens
    // per suffix round vs the DFlash2 EMA, with periodic re-probes, so suffix
    // proposals never degrade edit/agent_short acceptance.
    int suffix_rounds_used = 0;
    int suffix_rounds_accepted = 0;
    double suffix_acc_ema = 0.0;
    double dflash_acc_ema = 0.0;
    int suffix_ema_n = 0;
    int dflash_ema_n = 0;
    int rounds_since_suffix = 0;
    int32_t* p_pos = nullptr;

    // P5G-2 suffix confidence gate: initial warmup probes require a long
    // >=32-token exact suffix match (edit/repetition only); code/agent_short
    // never match >=32 so dflash2+suffix is bit-identical to dflash2 there.
    // Once >=2 suffix probes and >=2 DFlash rounds are observed and the
    // suffix EMA >= DFlash EMA, the configured suffix_min_match (8) applies.
    // P7C-5B: short-history suffix gate. For histories < 8192 tokens a
    // suffix probe is cheap (bounded postings) and an exact >=min_match
    // continuation can be verified with the T=16 chain graph at zero quality
    // loss (exact verify). Allow probing every round and use the configured
    // min_match directly; long histories keep the adaptive EMA gate so
    // 64K/128K prompts never pay repeated O(64 * postings) scans.
    // Wave 2A calibration knobs (env-gated; 0/-1 = locked defaults).
    int suffix_long_min = 0;
    int suffix_long_use = -1;
    // Wave 2A C2/C3 long-context tree policy: in the 96K..192K-token regime
    // the EVICT T=4/T=8 cost model systematically under-predicted T=8
    // acceptance at 128K (measured 0.764 acc/rnd T=4 vs 1.761 acc/rnd T=8 on
    // the 128K benchmark prompt); deterministically use the T=8 tree there.
    // At >=192K the verify cost per round grows with the O(L) indexer / cold
    // routes and the adaptive EVICT mix is faster (256K measured: adaptive
    // 116.9 tok/s vs fixed T=8 101.2), so the upper bound restores EVICT.
    // Optional acceptance-gated switching (long_t8_acc_thresh >= 0) and env
    // overrides Q4_LONG_T8_CTX/ACC/WARMUP/MAX_CTX remain available.
    int long_t8_min_ctx = 96000;
    int long_t8_max_ctx = 196608;
    double long_t8_acc_thresh = -1.0;
    int long_t8_warmup = 8;
    // Wave 7A 1-Policy: below the 96K forced-T8 window, require the T=8
    // candidate's predicted tokens/ms score to beat T=4's by at least
    // t8_margin before paying the T=8 verify cost. Suppresses marginal T=8
    // probes (bit-identical greedy output; measured +2.1 tok/s at 64K) while
    // keeping high-confidence T=8 streaks. t8_margin_min_ctx leaves short
    // contexts (<=4K) untouched. Forced-T8 [96K,192K] and adaptive >=192K
    // remain untouched.
    double t8_margin = 1.16;
    bool t8_margin_explicit = false;
    int t8_margin_min_ctx = 8192;
    bool long_t8_force(int start) const {
        if (long_t8_min_ctx <= 0 || start < long_t8_min_ctx) return false;
        if (long_t8_max_ctx > 0 && start >= long_t8_max_ctx) return false;
        if (long_t8_acc_thresh < 0.0) return true;
        return dflash_ema_n >= long_t8_warmup && dflash_acc_ema < long_t8_acc_thresh;
    }
    // Unified adaptive/fixed tree-plan builder with the optional long-context
    // T=8 policy. Returns the plan's node count (4/8 for adaptive, Tmax fixed).
    int build_tree_plan(int npos, int Tmax, int start, uint32_t anchor, TreePlan& plan) const {
        if (opts.spec_adaptive != 0) {
            if (Tmax == 8 && long_t8_force(start)) {
                build_dflash_tree(df, anchor, npos, 8, p_topk_ids, p_topk_vals, p_hproj,
                                  evict_params, plan);
                return plan.n_nodes;
            }
            // Wave 7B: the 1.16 T=8 score-margin policy is scoped to GGUF
            // (Q3_K, where it was calibrated) unless Q4_T8_MARGIN is set
            // explicitly; EXL3 keeps the calibrated EVICT cost model (A/B:
            // EXL3 16K decode 131.3 -> 138.4 tok/s at margin 1.0, 64K 120.9).
            const bool apply_margin =
                (model.format == ModelFormat::GGUF) || t8_margin_explicit;
            if (Tmax == 8 && apply_margin && t8_margin > 1.0 && long_t8_min_ctx > 0 &&
                start < long_t8_min_ctx && start >= t8_margin_min_ctx) {
                TreeEvictParams ev = evict_params;
                ev.t8_min_ratio = t8_margin;
                return build_dflash_tree_evict(df, anchor, npos, Tmax, start, p_topk_ids,
                                               p_topk_vals, p_hproj, ev, plan);
            }
            return build_dflash_tree_evict(df, anchor, npos, Tmax, start, p_topk_ids,
                                           p_topk_vals, p_hproj, evict_params, plan);
        }
        build_dflash_tree(df, anchor, npos, Tmax, p_topk_ids, p_topk_vals, p_hproj,
                          evict_params, plan);
        return Tmax;
    }
    bool suffix_short_hist() const { return suffix.size() < size_t(8192); }
    int suffix_effective_min_match() const {
        if (suffix_short_hist()) return opts.suffix_min_match;
        if (suffix_long_min > 0)
            return std::max(opts.suffix_min_match, suffix_long_min);
        const bool confident = suffix_ema_n >= 2 && dflash_ema_n >= 2 &&
                               suffix_acc_ema >= dflash_acc_ema;
        const bool long_ctx = suffix.size() >= size_t(32768);
        if (!confident && !long_ctx)
            return std::max(opts.suffix_min_match, 32);
        return opts.suffix_min_match;
    }
    bool suffix_gate_allow() const {
        if (!spec_use_suffix) return false;
        if (suffix_short_hist()) return true;  // probe cheaply every round
        if (dflash_ema_n < 2) {
            // Warmup: alternate suffix probes with DFlash rounds so both EMAs
            // are sampled (rounds_since_suffix increments on DFlash rounds).
            return suffix_ema_n < 2 && rounds_since_suffix >= 1;
        }
        if (suffix_acc_ema >= dflash_acc_ema) return true;
        return rounds_since_suffix >= 24;          // sparse re-probe
    }
    // After a cheap probe found a >=min_match continuation, decide whether to
    // spend a T=16 chain verify on it: always during the two warmup samples,
    // when suffix has out-accepted dflash, or on the sparse re-probe cadence.
    bool suffix_use_allowed(int match_len) const {
        if (!suffix_short_hist()) {
            if (suffix_long_use >= 0) return suffix_long_use != 0;
            return true;
        }
        // Short-history profitability: the T=16 chain verify costs ~3x a T=4
        // tree round, so a trial needs either a strong >=32-token exact suffix
        // or a >=10-token suffix while dflash acceptance is low (< 2.5 drafts
        // per round, where even moderate suffix gains pay back the T=16 cost).
        // Continued use requires >=10-token matches and an observed suffix
        // acceptance EMA that clearly outperforms dflash (>= 8 drafts and
        // >= 1.75x dflash EMA). Non-profitable histories stop probe spend
        // (propose stays cheap); edit/repetitive streams keep suffix on.
        if (suffix_ema_n == 0)
            return match_len >= 32 || (dflash_acc_ema < 2.5 && match_len >= 10);
        return match_len >= 10 && suffix_acc_ema >= 8.0 &&
               suffix_acc_ema >= 1.75 * dflash_acc_ema;
    }
    void suffix_gate_observe(bool used_suffix, int accepted_drafts) {
        if (used_suffix) {
            if (suffix_ema_n == 0) suffix_acc_ema = double(accepted_drafts);
            else suffix_acc_ema = 0.75 * suffix_acc_ema + 0.25 * double(accepted_drafts);
            ++suffix_ema_n;
            rounds_since_suffix = 0;
        } else {
            if (dflash_ema_n == 0) dflash_acc_ema = double(accepted_drafts);
            else dflash_acc_ema = 0.75 * dflash_acc_ema + 0.25 * double(accepted_drafts);
            ++dflash_ema_n;
            ++rounds_since_suffix;
        }
    }

    void spec_timing_init() {
        if (spec_timing_ready) return;
        ENG_CUDA_TRY(cudaEventCreate(&ev_snap0));
        ENG_CUDA_TRY(cudaEventCreate(&ev_snap1));
        ENG_CUDA_TRY(cudaEventCreate(&ev_ver0));
        ENG_CUDA_TRY(cudaEventCreate(&ev_ver1));
        ENG_CUDA_TRY(cudaEventCreate(&ev_rb0));
        ENG_CUDA_TRY(cudaEventCreate(&ev_rb1));
        ENG_CUDA_TRY(cudaEventCreate(&ev_dr0));
        ENG_CUDA_TRY(cudaEventCreate(&ev_dr1));
        ENG_CUDA_TRY(cudaEventCreate(&ev_sel1));
        ENG_CUDA_TRY(cudaEventCreate(&ev_pr0));
        ENG_CUDA_TRY(cudaEventCreate(&ev_pr1));
        ENG_CUDA_TRY(cudaEventCreateWithFlags(&ev_rb_done, cudaEventDisableTiming));
        ENG_CUDA_TRY(cudaEventCreateWithFlags(&ev_work_done, cudaEventDisableTiming));
        spec_timing_ready = true;
    }
    void spec_timing_free() {
        auto ef = [](cudaEvent_t& e) {
            if (e) {
                cudaEventDestroy(e);
                e = nullptr;
            }
        };
        ef(ev_snap0); ef(ev_snap1); ef(ev_ver0); ef(ev_ver1);
        ef(ev_rb0); ef(ev_rb1); ef(ev_dr0); ef(ev_dr1); ef(ev_sel1);
        ef(ev_pr0); ef(ev_pr1); ef(ev_rb_done); ef(ev_work_done);
        spec_timing_ready = false;
    }


    void prof_init() {
        if (!opts.profile || prof.npool > 0) return;
        prof.enabled = true;
        for (int i = 0; i < kMaxProfEvents; ++i) ENG_CUDA_TRY(cudaEventCreate(&prof.pool[i]));
        prof.npool = kMaxProfEvents;
    }
    void prof_begin(int fam) {
        if (!prof.enabled) return;
        if (prof.next_ev + 2 > prof.npool) throw std::runtime_error("profile event pool exhausted");
        prof.open_fam = fam;
        prof.open_ev = prof.next_ev;
        ENG_CUDA_TRY(cudaEventRecord(prof.pool[prof.next_ev++], stream));
    }
    void prof_end() {
        if (!prof.enabled) return;
        ENG_CUDA_TRY(cudaEventRecord(prof.pool[prof.next_ev++], stream));
        prof.recs.push_back({prof.open_fam, prof.open_ev, prof.next_ev - 1});
    }
    void prof_reset_unit() {
        prof.recs.clear();
        prof.next_ev = 0;
        prof.open_fam = -1;
    }
    void prof_add_host(int fam, double ms) {
        if (!prof.enabled) return;
        prof.acc[fam] += ms;
    }
    void prof_finalize_add() {
        if (!prof.enabled) return;
        for (const auto& r : prof.recs) {
            float ms = 0.0f;
            cudaError_t e = cudaEventElapsedTime(&ms, prof.pool[r.e0], prof.pool[r.e1]);
            if (e != cudaSuccess) throw std::runtime_error(std::string("event elapsed: ") + cudaGetErrorString(e));
            prof.acc[r.fam] += double(ms);
        }
        prof.recs.clear();
        prof.next_ev = 0;
    }
    void prof_reset_acc() {
        std::memset(prof.acc, 0, sizeof(prof.acc));
        prof.steps = 0;
    }
    FamilyTimes prof_snapshot(int64_t steps) {
        FamilyTimes t;
        const double inv = steps > 0 ? 1.0 / double(steps) : 0.0;
        t.embed_ms = prof.acc[F_EMBED] * inv;
        t.ple_ms = prof.acc[F_PLE] * inv;
        t.hc_ms = prof.acc[F_HC] * inv;
        t.gdn_ms = prof.acc[F_GDN] * inv;
        t.qsa_ms = prof.acc[F_QSA] * inv;
        t.router_shared_ms = prof.acc[F_ROUTER_SHARED] * inv;
        t.moe_ms = prof.acc[F_MOE] * inv;
        t.lm_head_ms = prof.acc[F_LM] * inv;
        t.steps = steps;
        return t;
    }

    void reset_moe_stats() {
        moe_stats.reset();
        gpu_moe_reset_stats(moe_ctx, stream);
        gpu_moe_reset_freq(moe_ctx, stream);
    }

    void sync_moe_stats() {
        ENG_CUDA_TRY(cudaStreamSynchronize(stream));
        std::vector<uint32_t> h(size_t(Qwen4Config::kLayers) * 3, 0);
        gpu_moe_copy_stats(moe_ctx, h.data(), stream);
        ENG_CUDA_TRY(cudaStreamSynchronize(stream));
        MoeStats s;
        for (int il = 0; il < Qwen4Config::kLayers; ++il) {
            const uint32_t r = h[size_t(il) * 3 + 0];
            const uint32_t ho = h[size_t(il) * 3 + 1];
            const uint32_t co = h[size_t(il) * 3 + 2];
            s.per_layer_routes[size_t(il)] = r;
            s.per_layer_hot[size_t(il)] = ho;
            s.per_layer_cold[size_t(il)] = co;
            s.routes += r;
            s.hot += ho;
            s.cold += co;
        }
        moe_stats = s;
    }

    void sync_expert_freq() {
        ENG_CUDA_TRY(cudaStreamSynchronize(stream));
        expert_freq.assign(size_t(Qwen4Config::kLayers) * 256, 0);
        gpu_moe_copy_freq(moe_ctx, expert_freq.data(), stream);
        ENG_CUDA_TRY(cudaStreamSynchronize(stream));
    }

    // ---- Deterministic dynamic hot-expert promotion (P5B-1) ----
    struct DynSwap {
        int layer = 0, hot_slot = 0, cold_slot = 0, evicted = 0, promoted = 0, pool_slot = 0;
    };
    struct DynUpload {
        int layer = 0, slot = 0, expert = 0;
    };
    static constexpr int kDynPrefillMaxSwaps = 64;
    static constexpr int kDynOnlineMaxSwapsT8 = 2;
    static constexpr int kDynOnlineMaxSwapsT1 = 1;
    static constexpr int kDynSwapCooldown = 8;
    static constexpr uint64_t kDynMinColdHits = 2;
    // P5G-2 A/B: keeping 2 swaps/round and the 97% churn gate preserves the
    // decode hot-hit rate (95.6% vs 92.8% at 128K essay with 1 swap / 96%),
    // and the async copy-stream overlap hides the H2D/repack cost behind
    // the next round's draft phase.
    static constexpr uint64_t kDynOnlineMinColdHits = 3;
    static constexpr uint64_t kDynOnlineMinHitPct = 97;
    static constexpr uint64_t kDynVictimMargin = 2;
    static constexpr int kDynStagingSlices = 5;
    static constexpr size_t kDynExpertBytes = 1588224;
    static constexpr size_t kDynStagingBytes = 8ull << 20;
    static constexpr int64_t kDynNeverSwapped = -1000000000LL;
    static constexpr size_t kDynExpertTrellisBytes = 524288;
    static constexpr size_t kDynStageGateTrellis = 0;
    static constexpr size_t kDynStageUpTrellis = 524288;
    static constexpr size_t kDynStageDownTrellis = 1048576;
    static constexpr size_t kDynStageGateSuh = 1572864;
    static constexpr size_t kDynStageGateSvh = 1576960;
    static constexpr size_t kDynStageUpSuh = 1577984;
    static constexpr size_t kDynStageUpSvh = 1582080;
    static constexpr size_t kDynStageDownSuh = 1583104;
    static constexpr size_t kDynStageDownSvh = 1584128;

    bool dyn_enabled = false;
    int dyn_hot = 0, dyn_cold = 0;
    std::vector<int16_t> dyn_base_hot_map, dyn_base_cold_map;
    std::vector<int16_t> dyn_base_hot_ids, dyn_base_cold_owner;
    std::vector<int16_t> dyn_hot_map, dyn_cold_map;
    std::vector<int16_t> dyn_hot_ids, dyn_cold_owner;
    std::vector<uint64_t> dyn_priority, dyn_hits;
    std::vector<int64_t> dyn_last_swap;
    int64_t dyn_round = 0;
    bool dyn_dirty = false;
    uint8_t* dyn_stage = nullptr;
    size_t dyn_stage_bytes = 0;
    int16_t* dyn_route_ids_host = nullptr;
    int16_t* dyn_route_ids_dev = nullptr;
    cudaEvent_t dyn_stage_ev[kDynStagingSlices] = {};
    bool dyn_stage_ev_pending[kDynStagingSlices] = {};
    // P5G-2: decode swaps are staged on a dedicated copy stream and overlapped
    // with the next round's DFlash2 draft/selector; the compute stream waits on
    // dyn_copy_ev (and CPU repack completes) in dyn_wait_decode() before the
    // verify forward reads the updated hot weights/slot maps.
    cudaStream_t dyn_stream = nullptr;
    cudaEvent_t dyn_copy_ev = nullptr;
    bool dyn_decode_pending = false;
    // P5G-2 deferred decode swaps: host selection/map updates happen at the
    // end of a round; the CPU staging + copy-stream upload + cold repack are
    // launched after the next round's DFlash2 draft/selector is enqueued so
    // they overlap the ~1.6 ms draft GPU phase instead of blocking the round.
    std::vector<DynUpload> dyn_def_ups;
    std::vector<ColdRepackJob> dyn_def_colds;
    bool dyn_deferred_pending = false;
    uint64_t dyn_swaps_prefill = 0, dyn_swaps_decode = 0, dyn_committed_tokens = 0;
    uint64_t dyn_prefill_routes = 0, dyn_prefill_hot = 0;
    uint64_t dyn_committed_routes = 0, dyn_committed_hot = 0;
    // Running decode-only verify route stats (all verified rows, matches
    // moe_stats decode_hot_hit_rate) used by the P5B-2A churn gate.
    uint64_t dyn_dec_routes = 0, dyn_dec_hot = 0;
    double dyn_swap_ms_prefill = 0, dyn_swap_ms_decode = 0, dyn_restore_ms = 0;

    const ExpertHost& dyn_expert(int layer, int orig) const {
        return model.experts[size_t(model.layers[size_t(layer)].expert_base) + size_t(orig)];
    }

    void dyn_init() {
        dyn_enabled = opts.dynamic_hot;
        if (!dyn_enabled) return;
        if (cold == nullptr) throw std::runtime_error("dynamic_hot requires cold engine");
        const int L = Qwen4Config::kLayers, E = Qwen4Config::kExperts;
        dyn_hot = hot_per_layer;
        dyn_cold = cold_stride;
        dyn_base_hot_map = gpu.hot_slot_map_host;
        dyn_base_cold_map = gpu.cold_slot_map_host;
        if (dyn_base_hot_map.size() != size_t(L) * E || dyn_base_cold_map.size() != size_t(L) * E)
            throw std::runtime_error("dynamic_hot: slot map size mismatch");
        dyn_hot_map = dyn_base_hot_map;
        dyn_cold_map = dyn_base_cold_map;
        dyn_base_hot_ids.assign(size_t(L) * size_t(dyn_hot), -1);
        for (int l = 0; l < L; ++l) {
            const auto& ids = gpu.layers[size_t(l)].hot_moe.expert_ids;
            if (int(ids.size()) != dyn_hot)
                throw std::runtime_error("dynamic_hot: hot expert id count mismatch");
            for (int s = 0; s < dyn_hot; ++s)
                dyn_base_hot_ids[size_t(l) * dyn_hot + s] = int16_t(ids[size_t(s)]);
        }
        dyn_base_cold_owner.assign(size_t(L) * size_t(dyn_cold), -1);
        for (int l = 0; l < L; ++l) {
            for (int e = 0; e < E; ++e) {
                const int cs = dyn_base_cold_map[size_t(l) * E + size_t(e)];
                if (cs >= 0 && cs < dyn_cold)
                    dyn_base_cold_owner[size_t(l) * dyn_cold + size_t(cs)] = int16_t(e);
            }
            if (!gpu.plan.elastic_kv) {
                for (int cs = 0; cs < dyn_cold; ++cs) {
                    if (dyn_base_cold_owner[size_t(l) * dyn_cold + size_t(cs)] < 0)
                        throw std::runtime_error("dynamic_hot: incomplete cold slot map");
                }
            }
        }
        dyn_hot_ids = dyn_base_hot_ids;
        dyn_cold_owner = dyn_base_cold_owner;
        dyn_priority.assign(size_t(L) * E, 0);
        if (expert_profile_loaded && placement_profile.size() == size_t(L) * E)
            dyn_priority = placement_profile;
        dyn_hits.assign(size_t(L) * E, 0);
        dyn_last_swap.assign(size_t(L) * E, kDynNeverSwapped);
        dyn_round = 0;
        dyn_dirty = false;
        dyn_swaps_prefill = dyn_swaps_decode = dyn_committed_tokens = 0;
        dyn_swap_ms_prefill = dyn_swap_ms_decode = dyn_restore_ms = 0.0;
        void* sp = nullptr;
        ENG_CUDA_TRY(cudaHostAlloc(&sp, kDynStagingBytes, cudaHostAllocPortable));
        dyn_stage = reinterpret_cast<uint8_t*>(sp);
        dyn_stage_bytes = kDynStagingBytes;
        for (int i = 0; i < kDynStagingSlices; ++i) {
            ENG_CUDA_TRY(cudaEventCreateWithFlags(&dyn_stage_ev[i], cudaEventDisableTiming));
            dyn_stage_ev_pending[i] = false;
        }
        ENG_CUDA_TRY(cudaStreamCreateWithFlags(&dyn_stream, cudaStreamNonBlocking));
        ENG_CUDA_TRY(cudaEventCreateWithFlags(&dyn_copy_ev, cudaEventDisableTiming));
        dyn_decode_pending = false;
        void* rp = nullptr;
        ENG_CUDA_TRY(cudaHostAlloc(&rp, size_t(L) * 128 * sizeof(int16_t),
                                   cudaHostAllocMapped | cudaHostAllocPortable));
        dyn_route_ids_host = reinterpret_cast<int16_t*>(rp);
        std::memset(dyn_route_ids_host, 0, size_t(L) * 128 * sizeof(int16_t));
        void* rdp = nullptr;
        ENG_CUDA_TRY(cudaHostGetDevicePointer(&rdp, rp, 0));
        dyn_route_ids_dev = reinterpret_cast<int16_t*>(rdp);
    }

    void dyn_free() {
        dyn_deferred_pending = false;
        dyn_def_ups.clear();
        dyn_def_colds.clear();
        if (dyn_decode_pending) {
            if (dyn_stream) cudaStreamSynchronize(dyn_stream);
            if (cold) cold_engine_repack_wait(cold);
            dyn_decode_pending = false;
        }
        if (dyn_stream) {
            cudaStreamDestroy(dyn_stream);
            dyn_stream = nullptr;
        }
        if (dyn_copy_ev) {
            cudaEventDestroy(dyn_copy_ev);
            dyn_copy_ev = nullptr;
        }
        for (int i = 0; i < kDynStagingSlices; ++i) {
            if (dyn_stage_ev[i]) {
                cudaEventDestroy(dyn_stage_ev[i]);
                dyn_stage_ev[i] = nullptr;
            }
            dyn_stage_ev_pending[i] = false;
        }
        if (dyn_stage) {
            cudaFreeHost(dyn_stage);
            dyn_stage = nullptr;
        }
        if (dyn_route_ids_host) {
            cudaFreeHost(dyn_route_ids_host);
            dyn_route_ids_host = nullptr;
            dyn_route_ids_dev = nullptr;
        }
        dyn_stage_bytes = 0;
    }

    void dyn_stage_expert(const ExpertHost& ex, uint8_t* dst) const {
        std::memcpy(dst + kDynStageGateTrellis, ex.gate.trellis, kDynExpertTrellisBytes);
        std::memcpy(dst + kDynStageUpTrellis, ex.up.trellis, kDynExpertTrellisBytes);
        std::memcpy(dst + kDynStageDownTrellis, ex.down.trellis, kDynExpertTrellisBytes);
        std::memcpy(dst + kDynStageGateSuh, ex.gate.suh, 4096);
        std::memcpy(dst + kDynStageGateSvh, ex.gate.svh, 1024);
        std::memcpy(dst + kDynStageUpSuh, ex.up.suh, 4096);
        std::memcpy(dst + kDynStageUpSvh, ex.up.svh, 1024);
        std::memcpy(dst + kDynStageDownSuh, ex.down.suh, 1024);
        std::memcpy(dst + kDynStageDownSvh, ex.down.svh, 4096);
    }

    void dyn_wait_decode() {
        if (dyn_deferred_pending) dyn_launch_deferred();
        if (!dyn_decode_pending) return;
        const auto t0 = Clock::now();
        // Order the compute stream after the copy-stream H2D uploads, then
        // finish the CPU cold-pool repacks before the next forward triggers
        // cold-engine doorbells. Both overlap the next round's draft phase.
        ENG_CUDA_TRY(cudaStreamWaitEvent(stream, dyn_copy_ev, 0));
        if (cold) cold_engine_repack_wait(cold);
        dyn_swap_ms_decode += secs_since(t0) * 1000.0;
        dyn_decode_pending = false;
    }

    void dyn_issue_upload(int layer, int slot, const uint8_t* src, cudaStream_t cs) {
        GpuMoeWeights& w = gpu.layers[size_t(layer)].hot_moe;
        const size_t s = size_t(slot);
        ENG_CUDA_TRY(cudaMemcpyAsync(w.gate_trellis + s * 131072,
                                     src + kDynStageGateTrellis, kDynExpertTrellisBytes,
                                     cudaMemcpyHostToDevice, cs));
        ENG_CUDA_TRY(cudaMemcpyAsync(w.up_trellis + s * 131072,
                                     src + kDynStageUpTrellis, kDynExpertTrellisBytes,
                                     cudaMemcpyHostToDevice, cs));
        ENG_CUDA_TRY(cudaMemcpyAsync(w.down_trellis + s * 131072,
                                     src + kDynStageDownTrellis, kDynExpertTrellisBytes,
                                     cudaMemcpyHostToDevice, cs));
        ENG_CUDA_TRY(cudaMemcpyAsync(w.gate_suh + s * 2048, src + kDynStageGateSuh, 4096,
                                     cudaMemcpyHostToDevice, cs));
        ENG_CUDA_TRY(cudaMemcpyAsync(w.gate_svh + s * 512, src + kDynStageGateSvh, 1024,
                                     cudaMemcpyHostToDevice, cs));
        ENG_CUDA_TRY(cudaMemcpyAsync(w.up_suh + s * 2048, src + kDynStageUpSuh, 4096,
                                     cudaMemcpyHostToDevice, cs));
        ENG_CUDA_TRY(cudaMemcpyAsync(w.up_svh + s * 512, src + kDynStageUpSvh, 1024,
                                     cudaMemcpyHostToDevice, cs));
        ENG_CUDA_TRY(cudaMemcpyAsync(w.down_suh + s * 512, src + kDynStageDownSuh, 1024,
                                     cudaMemcpyHostToDevice, cs));
        ENG_CUDA_TRY(cudaMemcpyAsync(w.down_svh + s * 2048, src + kDynStageDownSvh, 4096,
                                     cudaMemcpyHostToDevice, cs));
    }

    double dyn_execute(const std::vector<DynUpload>& ups,
                       const std::vector<ColdRepackJob>& colds, bool async_decode = false) {
        const auto t0 = Clock::now();
        if (dyn_decode_pending) dyn_wait_decode();
        if (!colds.empty()) cold_engine_repack_async(cold, colds.data(), int(colds.size()));
        cudaStream_t cstream = async_decode ? dyn_stream : stream;
        for (size_t i = 0; i < ups.size(); ++i) {
            const int s = int(i % kDynStagingSlices);
            if (dyn_stage_ev_pending[s]) {
                ENG_CUDA_TRY(cudaEventSynchronize(dyn_stage_ev[s]));
                dyn_stage_ev_pending[s] = false;
            }
            uint8_t* stage = dyn_stage + size_t(s) * kDynExpertBytes;
            dyn_stage_expert(dyn_expert(ups[i].layer, ups[i].expert), stage);
            dyn_issue_upload(ups[i].layer, ups[i].slot, stage, cstream);
            ENG_CUDA_TRY(cudaEventRecord(dyn_stage_ev[s], cstream));
            dyn_stage_ev_pending[s] = true;
        }
        const int L = Qwen4Config::kLayers, E = Qwen4Config::kExperts;
        const size_t map_bytes = size_t(L) * E * sizeof(int16_t);
        const size_t tail_off = size_t(kDynStagingSlices) * kDynExpertBytes;
        std::memcpy(dyn_stage + tail_off, dyn_hot_map.data(), map_bytes);
        std::memcpy(dyn_stage + tail_off + map_bytes, dyn_cold_map.data(), map_bytes);
        ENG_CUDA_TRY(cudaMemcpyAsync(gpu.hot_slot_map, dyn_stage + tail_off, map_bytes,
                                     cudaMemcpyHostToDevice, cstream));
        ENG_CUDA_TRY(cudaMemcpyAsync(gpu.cold_slot_map, dyn_stage + tail_off + map_bytes,
                                     map_bytes, cudaMemcpyHostToDevice, cstream));
        gpu.hot_slot_map_host = dyn_hot_map;
        gpu.cold_slot_map_host = dyn_cold_map;
        if (async_decode) {
            ENG_CUDA_TRY(cudaEventRecord(dyn_copy_ev, cstream));
            dyn_decode_pending = true;
        } else {
            ENG_CUDA_TRY(cudaStreamSynchronize(stream));
            cold_engine_repack_wait(cold);
            for (int i = 0; i < kDynStagingSlices; ++i) dyn_stage_ev_pending[i] = false;
        }
        const double t_total = secs_since(t0) * 1000.0;
        return t_total;
    }

    void dyn_launch_deferred() {
        if (!dyn_deferred_pending) return;
        dyn_deferred_pending = false;
        const auto t0 = Clock::now();
        dyn_execute(dyn_def_ups, dyn_def_colds, true);
        dyn_swap_ms_decode += secs_since(t0) * 1000.0;
        dyn_def_ups.clear();
        dyn_def_colds.clear();
    }

    void dyn_reset_sequence() {
        if (!dyn_enabled) return;
        dyn_wait_decode();
        std::fill(dyn_hits.begin(), dyn_hits.end(), 0);
        std::fill(dyn_last_swap.begin(), dyn_last_swap.end(), kDynNeverSwapped);
        dyn_round = 0;
        dyn_dirty = false;
        dyn_swaps_prefill = dyn_swaps_decode = dyn_committed_tokens = 0;
        dyn_prefill_routes = dyn_prefill_hot = 0;
        dyn_committed_routes = dyn_committed_hot = 0;
        dyn_dec_routes = dyn_dec_hot = 0;
        dyn_swap_ms_prefill = dyn_swap_ms_decode = 0.0;
    }

    void dyn_restore_baseline() {
        if (!dyn_enabled) return;
        dyn_wait_decode();
        if (!dyn_dirty) {
            // Phase 8E O2: with elastic cold slots, elastic eviction/restore
            // touches dyn_cold_owner even without dyn swaps; fall through so
            // the shadow maps/owners are reset to the load-time baseline.
            if (!gpu.plan.elastic_kv) return;
            bool elastic_shadow_changed = false;
            for (int l = 0; l < Qwen4Config::kLayers; ++l) {
                for (int cs = 0; cs < dyn_cold; ++cs) {
                    if (dyn_cold_owner[size_t(l) * dyn_cold + size_t(cs)] !=
                        dyn_base_cold_owner[size_t(l) * dyn_cold + size_t(cs)]) {
                        elastic_shadow_changed = true;
                        break;
                    }
                }
                if (elastic_shadow_changed) break;
            }
            if (!elastic_shadow_changed) {
                dyn_hot_map = dyn_base_hot_map;
                dyn_cold_map = dyn_base_cold_map;
                dyn_hot_ids = dyn_base_hot_ids;
                dyn_cold_owner = dyn_base_cold_owner;
                return;
            }
        }
        ENG_CUDA_TRY(cudaStreamSynchronize(stream));
        const auto t0 = Clock::now();
        const int L = Qwen4Config::kLayers, E = Qwen4Config::kExperts;
        std::vector<DynUpload> ups;
        std::vector<ColdRepackJob> colds;
        ups.reserve(size_t(L) * 4);
        colds.reserve(size_t(L) * 4);
        for (int l = 0; l < L; ++l) {
            for (int s = 0; s < dyn_hot; ++s) {
                const size_t idx = size_t(l) * dyn_hot + s;
                const int cur = dyn_hot_ids[idx];
                const int base = dyn_base_hot_ids[idx];
                if (cur != base) {
                    ups.push_back(DynUpload{l, s, base});
                    gpu.layers[size_t(l)].hot_moe.expert_ids[size_t(s)] = base;
                }
            }
            for (int cs = 0; cs < dyn_cold; ++cs) {
                const size_t idx = size_t(l) * dyn_cold + cs;
                const int cur = dyn_cold_owner[idx];
                const int base = dyn_base_cold_owner[idx];
                if (cur != base) {
                    const int pool = l * dyn_cold + cs;
                    if (base >= 0) {
                        const ExpertHost& src = dyn_expert(l, base);
                        colds.push_back(ColdRepackJob{&src, pool});
                        cold_experts[size_t(pool)] = src;
                    }
                }
            }
        }
        dyn_hot_map = dyn_base_hot_map;
        dyn_cold_map = dyn_base_cold_map;
        dyn_hot_ids = dyn_base_hot_ids;
        dyn_cold_owner = dyn_base_cold_owner;
        dyn_execute(ups, colds);
        dyn_dirty = false;
        dyn_restore_ms += secs_since(t0) * 1000.0;
    }

    void dyn_on_prefill_done() {
        if (!dyn_enabled) return;
        dyn_wait_decode();
        const int L = Qwen4Config::kLayers, E = Qwen4Config::kExperts;
        gpu_moe_copy_freq(moe_ctx, dyn_hits.data(), stream);
        ENG_CUDA_TRY(cudaStreamSynchronize(stream));
        const auto t0 = Clock::now();
        std::vector<DynUpload> ups;
        std::vector<ColdRepackJob> colds;
        std::vector<uint8_t> touched(size_t(L) * E, 0);
        int nsw = 0;
        for (int it = 0; it < kDynPrefillMaxSwaps; ++it) {
            int bl = -1, bc = -1, bv = -1;
            uint64_t bch = 0, bcp = 0;
            for (int l = 0; l < L; ++l) {
                int c = -1;
                uint64_t ch = 0, cp = 0;
                for (int e = 0; e < E; ++e) {
                    const size_t idx = size_t(l) * E + e;
                    if (dyn_cold_map[idx] < 0 || touched[idx]) continue;
                    const uint64_t h = dyn_hits[idx];
                    if (h < kDynMinColdHits) continue;
                    const uint64_t p = dyn_priority[idx];
                    if (c < 0 || h > ch || (h == ch && (p > cp || (p == cp && e < c)))) {
                        c = e;
                        ch = h;
                        cp = p;
                    }
                }
                if (c < 0) continue;
                int v = -1;
                uint64_t vh = 0, vp = 0;
                for (int e = 0; e < E; ++e) {
                    const size_t idx = size_t(l) * E + e;
                    if (dyn_hot_map[idx] < 0 || touched[idx]) continue;
                    const uint64_t h = dyn_hits[idx];
                    const uint64_t p = dyn_priority[idx];
                    if (v < 0 || h < vh || (h == vh && (p < vp || (p == vp && e > v)))) {
                        v = e;
                        vh = h;
                        vp = p;
                    }
                }
                if (v < 0 || ch <= vh) continue;
                if (bl < 0 || ch > bch ||
                    (ch == bch && (cp > bcp ||
                                   (cp == bcp && (l < bl || (l == bl && c < bc)))))) {
                    bl = l;
                    bc = c;
                    bv = v;
                    bch = ch;
                    bcp = cp;
                }
            }
            if (bl < 0) break;
            const int hs = dyn_hot_map[size_t(bl) * E + size_t(bv)];
            const int cs = dyn_cold_map[size_t(bl) * E + size_t(bc)];
            if (hs < 0 || cs < 0) break;
            dyn_hot_map[size_t(bl) * E + size_t(bv)] = -1;
            dyn_hot_map[size_t(bl) * E + size_t(bc)] = int16_t(hs);
            dyn_cold_map[size_t(bl) * E + size_t(bc)] = -1;
            dyn_cold_map[size_t(bl) * E + size_t(bv)] = int16_t(cs);
            dyn_hot_ids[size_t(bl) * dyn_hot + size_t(hs)] = int16_t(bc);
            dyn_cold_owner[size_t(bl) * dyn_cold + size_t(cs)] = int16_t(bv);
            gpu.layers[size_t(bl)].hot_moe.expert_ids[size_t(hs)] = bc;
            const int pool = bl * dyn_cold + cs;
            cold_experts[size_t(pool)] = dyn_expert(bl, bv);
            dyn_last_swap[size_t(bl) * E + size_t(bc)] = 0;
            dyn_last_swap[size_t(bl) * E + size_t(bv)] = 0;
            touched[size_t(bl) * E + size_t(bc)] = 1;
            touched[size_t(bl) * E + size_t(bv)] = 1;
            ups.push_back(DynUpload{bl, hs, bc});
            colds.push_back(ColdRepackJob{&dyn_expert(bl, bv), pool});
            ++nsw;
        }
        if (nsw > 0) {
            dyn_execute(ups, colds);
            dyn_dirty = true;
            dyn_swaps_prefill += uint64_t(nsw);
            dyn_swap_ms_prefill += secs_since(t0) * 1000.0;
        }
        // Snapshot prefill GPU route/hot stats so decode-only hot hit rate can be
        // derived from the final moe_stats (which includes both phases).
        std::vector<uint32_t> hpre(size_t(L) * 3, 0);
        gpu_moe_copy_stats(moe_ctx, hpre.data(), stream);
        ENG_CUDA_TRY(cudaStreamSynchronize(stream));
        dyn_prefill_routes = 0;
        dyn_prefill_hot = 0;
        for (int il = 0; il < L; ++il) {
            dyn_prefill_routes += uint64_t(hpre[size_t(il) * 3 + 0]);
            dyn_prefill_hot += uint64_t(hpre[size_t(il) * 3 + 1]);
        }
    }

    void dyn_on_decode_round(int committed_rows, int verify_rows, int max_swaps,
                             const int32_t* committed_row_map = nullptr,
                             bool async_decode = false) {
        if (!dyn_enabled) return;
        const int L = Qwen4Config::kLayers, E = Qwen4Config::kExperts;
        int rows = committed_rows;
        if (rows < 0) rows = 0;
        if (rows > 16) rows = 16;
        int vrows = verify_rows;
        if (vrows < rows) vrows = rows;
        if (vrows > 16) vrows = 16;
        for (int l = 0; l < L; ++l) {
            const int16_t* ids = dyn_route_ids_host + size_t(l) * 128;
            uint64_t* hits = dyn_hits.data() + size_t(l) * E;
            for (int rw = 0; rw < vrows; ++rw) {
                for (int k = 0; k < 8; ++k) {
                    const int id = int(ids[size_t(rw) * 8 + size_t(k)]);
                    if (id >= 0 && id < E) {
                        const size_t idx = size_t(l) * E + size_t(id);
                        const bool is_hot = dyn_hot_map[idx] >= 0;
                        ++dyn_dec_routes;
                        if (is_hot) ++dyn_dec_hot;
                        if (rw < rows && !committed_row_map) {
                            ++hits[id];
                            ++dyn_committed_routes;
                            if (is_hot) ++dyn_committed_hot;
                        }
                    }
                }
            }
            if (committed_row_map) {
                for (int rw = 0; rw < rows; ++rw) {
                    const int row = committed_row_map[rw];
                    for (int k = 0; k < 8; ++k) {
                        const int id = int(ids[size_t(row) * 8 + size_t(k)]);
                        if (id >= 0 && id < E) {
                            const size_t idx = size_t(l) * E + size_t(id);
                            const bool is_hot = dyn_hot_map[idx] >= 0;
                            ++hits[id];
                            ++dyn_committed_routes;
                            if (is_hot) ++dyn_committed_hot;
                        }
                    }
                }
            }
        }
        dyn_committed_tokens += uint64_t(rows);
        ++dyn_round;
        if (max_swaps <= 0) return;
        // P5B-2A rolling decode hit-rate churn gate: once the decode-only route
        // hit rate is >= 97.0%, stop online swapping (0 swap overhead).
        if (dyn_dec_routes > 0 &&
            dyn_dec_hot * 100ull >= kDynOnlineMinHitPct * dyn_dec_routes)
            return;
        const auto t0 = Clock::now();
        std::vector<DynUpload> ups;
        std::vector<ColdRepackJob> colds;
        std::vector<uint8_t> touched(size_t(L) * E, 0);
        int nsw = 0;
        for (int it = 0; it < max_swaps; ++it) {
            int bl = -1, bc = -1, bv = -1;
            uint64_t bch = 0, bcp = 0;
            for (int l = 0; l < L; ++l) {
                int c = -1;
                uint64_t ch = 0, cp = 0;
                for (int e = 0; e < E; ++e) {
                    const size_t idx = size_t(l) * E + e;
                    if (dyn_cold_map[idx] < 0 || touched[idx]) continue;
                    if (dyn_round - dyn_last_swap[idx] < kDynSwapCooldown) continue;
                    const uint64_t h = dyn_hits[idx];
                    if (h < kDynOnlineMinColdHits) continue;
                    const uint64_t p = dyn_priority[idx];
                    if (c < 0 || h > ch || (h == ch && (p > cp || (p == cp && e < c)))) {
                        c = e;
                        ch = h;
                        cp = p;
                    }
                }
                if (c < 0) continue;
                int v = -1;
                uint64_t vh = 0, vp = 0;
                for (int e = 0; e < E; ++e) {
                    const size_t idx = size_t(l) * E + e;
                    if (dyn_hot_map[idx] < 0 || touched[idx]) continue;
                    if (dyn_round - dyn_last_swap[idx] < kDynSwapCooldown) continue;
                    const uint64_t h = dyn_hits[idx];
                    const uint64_t p = dyn_priority[idx];
                    if (v < 0 || h < vh || (h == vh && (p < vp || (p == vp && e > v)))) {
                        v = e;
                        vh = h;
                        vp = p;
                    }
                }
                if (v < 0 || ch < vh + kDynVictimMargin) continue;
                if (bl < 0 || ch > bch ||
                    (ch == bch && (cp > bcp ||
                                   (cp == bcp && (l < bl || (l == bl && c < bc)))))) {
                    bl = l;
                    bc = c;
                    bv = v;
                    bch = ch;
                    bcp = cp;
                }
            }
            if (bl < 0) break;
            const int hs = dyn_hot_map[size_t(bl) * E + size_t(bv)];
            const int cs = dyn_cold_map[size_t(bl) * E + size_t(bc)];
            if (hs < 0 || cs < 0) break;
            dyn_hot_map[size_t(bl) * E + size_t(bv)] = -1;
            dyn_hot_map[size_t(bl) * E + size_t(bc)] = int16_t(hs);
            dyn_cold_map[size_t(bl) * E + size_t(bc)] = -1;
            dyn_cold_map[size_t(bl) * E + size_t(bv)] = int16_t(cs);
            dyn_hot_ids[size_t(bl) * dyn_hot + size_t(hs)] = int16_t(bc);
            dyn_cold_owner[size_t(bl) * dyn_cold + size_t(cs)] = int16_t(bv);
            gpu.layers[size_t(bl)].hot_moe.expert_ids[size_t(hs)] = bc;
            const int pool = bl * dyn_cold + cs;
            cold_experts[size_t(pool)] = dyn_expert(bl, bv);
            dyn_last_swap[size_t(bl) * E + size_t(bc)] = dyn_round;
            dyn_last_swap[size_t(bl) * E + size_t(bv)] = dyn_round;
            touched[size_t(bl) * E + size_t(bc)] = 1;
            touched[size_t(bl) * E + size_t(bv)] = 1;
            ups.push_back(DynUpload{bl, hs, bc});
            colds.push_back(ColdRepackJob{&dyn_expert(bl, bv), pool});
            ++nsw;
        }
        if (nsw > 0) {
            if (async_decode) {
                // Selection + host shadow map updates are already applied;
                // defer the CPU staging/upload/repack until after the next
                // round's draft launch (dyn_launch_deferred / dyn_wait_decode).
                if (dyn_deferred_pending || dyn_decode_pending) dyn_wait_decode();
                dyn_def_ups = std::move(ups);
                dyn_def_colds = std::move(colds);
                dyn_deferred_pending = true;
            } else {
                dyn_execute(ups, colds, false);
            }
            dyn_dirty = true;
            dyn_swaps_decode += uint64_t(nsw);
            dyn_swap_ms_decode += secs_since(t0) * 1000.0;
        }
    }

    // Builds the per-layer HC mixer contexts as views into the dense arena.
    void build_hc_contexts() {
        hc_attn.resize(40);
        hc_mlp.resize(40);
        auto fill_ctx = [&](GpuHcContext& c, const HcGpu& w) {
            c.down_w = w.down.w;
            c.down_sc = w.down.scale;
            c.up_w = w.up.w;
            c.up_sc = w.up.scale;
            c.inject_w = w.inject.w;
            c.inject_sc = w.inject.scale;
            c.norm = reinterpret_cast<const __half*>(w.norm);
            c.xn = hc_scratch.xn;
            c.lo = hc_scratch.lo;
            c.inj = hc_scratch.inj;
            c.gate_buf = hc_scratch.gate_buf;
            c.partial = hc_scratch.partial;
            c.bpack = hc_scratch.bpack;
            c.bscale = hc_scratch.bscale;
            c.Tmax = hc_scratch.Tmax;
            c.R = hc_scratch.R;
            c.E = hc_scratch.E;
            c.HC = hc_scratch.HC;
        };
        for (int il = 0; il < 40; ++il) {
            fill_ctx(hc_attn[il], gpu.layers[il].hc_attn);
            fill_ctx(hc_mlp[il], gpu.layers[il].hc_mlp);
        }
        std::memset(&hc_head, 0, sizeof(hc_head));
        hc_head.down_w = gpu.head_hc.down.w;
        hc_head.down_sc = gpu.head_hc.down.scale;
        hc_head.up_w = gpu.head_hc.up.w;
        hc_head.up_sc = gpu.head_hc.up.scale;
        hc_head.inject_w = nullptr;
        hc_head.inject_sc = nullptr;
        hc_head.norm = reinterpret_cast<const __half*>(gpu.head_hc.norm);
        hc_head.xn = hc_scratch.xn;
        hc_head.lo = hc_scratch.lo;
        hc_head.inj = hc_scratch.inj;
        hc_head.gate_buf = hc_scratch.gate_buf;
        hc_head.partial = hc_scratch.partial;
        hc_head.bpack = hc_scratch.bpack;
        hc_head.bscale = hc_scratch.bscale;
        hc_head.Tmax = hc_scratch.Tmax;
        hc_head.R = hc_scratch.R;
        hc_head.E = hc_scratch.E;
        hc_head.HC = hc_scratch.HC;
    }

    // ---------------- core forward helpers ----------------
    // prev_block/prev_inj fuse the previous layer's deferred MLP/attn combine
    // into this mixer (P2d). Layer 0/1 special cases handle the explicit layer0
    // combine before PLE and the PLE-modified residual entering layer 1.
    int tap_slot_for(int il, int mode) const {
        for (int s = 0; s < dflash2::kLayers; ++s) {
            int lid = 0;
            if (mode == 0 || mode == 1) lid = dflash2::kTargetLayerIds[s];
            else if (mode == 2) lid = dflash2::kShiftedLayerIds[s];
            else return -1;
            if (lid == il) return s;
        }
        return -1;
    }

    bool launch_layer(int il, int T, int pos, bool prof_this, int qsa_pool_mode,
                      const float* prev_block, const float* prev_inj,
                      std::string& err) {
        try {
            Qwen4LayerGpu& LG = gpu.layers[il];
            if (prof_this) prof_begin(F_HC);
            subprof_begin("hc.mix", stream);
            const float* pb = (il <= 1) ? nullptr : prev_block;
            const float* pi = (il <= 1) ? nullptr : prev_inj;
            hc_gpu_mix_combine_launch(hc_attn[il], d_res, pb, pi, T, d_mixed, stream);
            subprof_end("hc.mix", stream);
            if (cap_taps && cap_active && (cap_tap_mode == 1 || cap_tap_mode == 2)) {
                const int slot = tap_slot_for(il, cap_tap_mode);
                if (slot >= 0) {
                    const int total = T * 2048;
                    capture_tap_copy_slot_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
                        d_mixed, T, slot, cap_tap_buf);
                }
            }
            if (prof_this) prof_end();
            if (LG.is_gdn) {
                if (prof_this) prof_begin(F_GDN);
                float* rb_save = nullptr;
                if (gdn_rb_token_save && gdn_rb_save_T > 0 && il < int(gdn_slot_of_layer.size())) {
                    const int gs = gdn_slot_of_layer[il];
                    if (gs >= 0)
                        rb_save = gdn_rb_token_save +
                                  size_t(gs) * size_t(gdn_rb_save_T) *
                                      kGdnRollbackTokenFloats;
                }
                gdn_forward_launch(LG.gdn, d_mixed, T, gctx, dense, d_attn_out, stream, rb_save,
                                   rb_save ? gdn_rb_save_T : 0);
                if (prof_this) prof_end();
            } else {
                if (prof_this) prof_begin(F_QSA);
                const int32_t* pt = gpu.page_table + size_t(LG.qsa.slot) * size_t(pages_per_layer);
                bool compute_scores;
                if (qsa_pool_mode >= 0) {
                    compute_scores = (qsa_pool_mode != 0);
                } else {
                    compute_scores = (((pos + T) >> 2) > (Qwen4Config::kIndexerBudget / 4));
                }
                qsa_forward_launch_dev(LG.qsa, pt, pages_per_layer, d_mixed, T, qctx, dense,
                                       d_attn_out, compute_scores, stream);
                if (prof_this) prof_end();
            }
            if (prof_this) prof_begin(F_HC);
            subprof_begin("hc.mix", stream);
            hc_gpu_mix_combine_launch(hc_mlp[il], d_res, d_attn_out, hc_attn[il].inj,
                                      T, d_mixed, stream);
            subprof_end("hc.mix", stream);
            if (prof_this) prof_end();
            if (!moe_layer(il, T, prof_this, err)) return false;
            if (cap_taps && cap_active && cap_tap_mode == 0) {
                const int slot = tap_slot_for(il, 0);
                if (slot >= 0) {
                    capture_tap_post_mean_kernel<<<T, 256, 0, stream>>>(
                        d_res, d_block, hc_mlp[il].inj, T, slot, cap_tap_buf);
                }
            }
            if (il == 0) {
                // Layer0's MLP merge must land before the Layer-1 PLE update.
                if (prof_this) prof_begin(F_HC);
                subprof_begin("hc.combine", stream);
                hc_gpu_combine_launch(hc_mlp[0], d_res, d_block, T, d_res, stream);
                subprof_end("hc.combine", stream);
                if (prof_this) prof_end();
            }
            return true;
        } catch (const std::exception& ex) {
            err = ex.what();
            return false;
        }
    }

    // GPU-only forward for T tokens: memcpy(pos, res, ple_z) + 40 layers +
    // GPU PLE at Layer 1 (no host round trips; graph-capturable).
    bool launch_forward_gpu(int T, int pos, int qsa_pool_mode, bool prof_this,
                            std::string& err) {
        try {
            if (last_forward_prefill) {
                gpu_moe_zero_decode_sentinels(moe_ctx, stream);
                last_forward_prefill = false;
            }
            ENG_CUDA_TRY(cudaMemcpyAsync(qctx.pos_dev, p_pos, sizeof(int32_t),
                                         cudaMemcpyHostToDevice, stream));
            ENG_CUDA_TRY(cudaMemcpyAsync(d_res, p_res_in, size_t(T) * 8192 * sizeof(float),
                                         cudaMemcpyHostToDevice, stream));
            ENG_CUDA_TRY(cudaMemcpyAsync(ple_gpu.z, p_ple_z, size_t(T) * 2048 * sizeof(float),
                                         cudaMemcpyHostToDevice, stream));
            for (int il = 0; il < Qwen4Config::kLayers; ++il) {
                if (il == Qwen4Config::kPleLayer) {
                    if (prof_this) prof_begin(F_PLE);
                    subprof_begin("ple.gpu", stream);
                    ple_gpu_forward_launch(gpu, ple_gpu, ple_gpu.z, d_res, T, dense, stream);
                    subprof_end("ple.gpu", stream);
                    if (prof_this) prof_end();
                }
                const float* pb = (il >= 2) ? static_cast<const float*>(d_block) : nullptr;
                const float* pi = (il >= 2) ? hc_mlp[il - 1].inj : nullptr;
                if (!launch_layer(il, T, pos, prof_this, qsa_pool_mode, pb, pi, err)) return false;
            }
            capture_mtp_residual(T, false);
            return true;
        } catch (const std::exception& ex) {
            err = ex.what();
            return false;
        }
    }

    // ---- Phase 5J: shared prefill arena (one workspace for sequential
    // HC/GDN/QSA/PLE/MoE scratch, overlapped with decode buffers idle during
    // prefill: LHC logits, GDN branch/tree scratch, QSA decode scratch, MoE
    // decode workspace, GDN rollback token_save, PLE rollback snapshots).
    static size_t pf_align256(size_t v) { return (v + 255ull) & ~255ull; }

    bool setup_prefill_arena(std::string& err) {
        if (pf_max_M <= 0) return true;
        try {
            // P5L-4: all NPU/attention/PLE/MoE scratch stays sized for the
            // <=512 sub-slice (55.0 MiB arena, zero growth); M>512 chunks run
            // these kernels in <=512-token slices while the routed MoE runs
            // once over the full M.
            const int pm = std::min(pf_max_M, pf_slice);
            const size_t M = size_t(pm);
            if (pm <= 0 || pm > 2048) throw std::runtime_error("prefill arena: pm out of range");
            const size_t A_xn = pf_align256(M * 8192 * sizeof(float));
            const size_t A_qkv = A_xn;
            const size_t A_z = pf_align256(M * 4096 * sizeof(float));
            const size_t A_qnkn = pf_align256(M * 4096 * sizeof(float));
            const size_t A_tiny = pf_align256(M * 256 * sizeof(float));
            const int gy = (pm + 127) / 128;
            const int maxO = std::max(64, std::min(512, (8 / std::max(1, gy)) * 64));
            const size_t A_bpack = pf_align256(M * 8192);
            const size_t A_bscale = pf_align256(size_t(256) * M * sizeof(float));
            size_t A_part = pf_align256(size_t(8) * M * size_t(maxO) * sizeof(float));
            // Always reserve at least 2 MiB for split-K partials so chunk
            // sizes such as 384 cannot under-allocate the 8x512x128 layout.
            A_part = std::max(A_part, pf_align256(8ull * 512ull * 128ull * sizeof(float)));
            const size_t off_xn = 0;
            const size_t off_qkv = off_xn + A_xn;
            const size_t off_z = off_qkv + A_qkv;
            const size_t off_qnkn = off_z + A_z;
            const size_t off_tiny = off_qnkn + A_qnkn;
            const size_t off_bpack = off_tiny + A_tiny;
            const size_t off_bscale = off_bpack + A_bpack;
            const size_t off_part = off_bscale + A_bscale;
            const size_t nonmoe = off_part + A_part;
            // Single-pass MoE (T<=512) route scratch only needs 4096 routes;
            // the M>512 large path uses the LP scratch below.
            const int max_routes = std::min(pm, 512) * 8;
            const size_t M1 = pf_align256(size_t(max_routes + 1) * 2048 * sizeof(uint32_t));
            const size_t M2 = pf_align256(size_t(max_routes + 1) * 512 * sizeof(float));
            const size_t M3 = pf_align256(size_t(max_routes) * 512 * sizeof(float));
            size_t moe_bytes = M1 + M2 + M3;
            // Phase 8D: the M>512 large prefill path uses the col-block partial
            // + orig-indexed hilo_down layout. P5: size it for the actual
            // chunk (chunk<=2048 keeps the original 64 MiB total; chunk=4096
            // uses 128 MiB) and runtime pass route cap (2720 vs 5440).
            const int large_pass_cap = (pf_max_M > 2048) ? kMoeLargePassRoutes : 2720;
            const int large_max_routes = pf_max_M > 2048 ? kMoeLargeMaxRoutes : 16384;
            const size_t large_proj = ((size_t(large_pass_cap + 1) * 2048 * 4 + 255) & ~size_t(255));
            const size_t large_yg = ((size_t(large_pass_cap + 1) * 512 * 4 + 255) & ~size_t(255));
            const size_t large_yu = ((size_t(large_pass_cap) * 512 * 4 + 255) & ~size_t(255));
            const size_t large_phasea = large_proj + large_yg + large_yu;
            const size_t large_part = ((size_t(large_max_routes) * kMoeLargeColBlock * 4 + 255) & ~size_t(255));
            const size_t large_hilo_off = large_part > large_phasea ? large_part : large_phasea;
            const size_t large_hilo_bytes = ((size_t(large_max_routes + 1) * 512u * 4 + 255) & ~size_t(255));
            const size_t large_arena = ((large_hilo_off + large_hilo_bytes + 255) & ~size_t(255));
            if (pf_max_M > 512 && moe_bytes < large_arena)
                moe_bytes = large_arena;

            const size_t lhc_bytes = pf_align256(size_t(lhc.vocab) * 16 * sizeof(float));
            const uint64_t gdn_ov = gdn_context_overlay_bytes(gctx);
            const uint64_t qsa_ov = qsa_decode_overlay_bytes(qctx);
            const uint64_t moe_ov = gpu_moe_overlay_bytes(moe_ctx);
            size_t ov = 0;
            ov = pf_align256(ov + lhc_bytes);
            ov = pf_align256(ov + size_t(gdn_ov));
            ov = pf_align256(ov + size_t(qsa_ov));
            ov = pf_align256(ov + size_t(moe_ov));

            size_t late_tok = 0, late_ple = 0;
            if (spec_enabled || use_mtp) {
                const int spec_max_T =
                    tree_pipeline ? (opts.spec_adaptive ? 16 : opts.spec_tokens) : 8;
                size_t lin_tok = 0, tree_nodes = 0;
                if (use_mtp) {
                    lin_tok = 0;
                    tree_nodes = size_t(spec_max_T);
                } else {
                    lin_tok = tree_pipeline ? 0 : 7;
                    tree_nodes = tree_pipeline ? size_t(spec_max_T) : 0;
                }
                const size_t lin_stride = lin_tok * size_t(kGdnRollbackTokenFloats);
                const size_t tree_stride = tree_nodes * size_t(kGdnTreeSaveFloats);
                const size_t layer_stride = std::max(lin_stride, tree_stride);
                late_tok = pf_align256(size_t(30) * layer_stride * sizeof(float));
                late_ple = pf_align256(size_t(8192) * 9 * sizeof(float)) +
                           pf_align256(size_t(16) * 8192 * sizeof(float));
            }
            const size_t overlay_total = pf_align256(ov + late_tok + late_ple);
            size_t arena_bytes = std::max(nonmoe, moe_bytes);
            arena_bytes = std::max(arena_bytes, overlay_total);
            arena_bytes = pf_align256(arena_bytes);

            uint8_t* arena = nullptr;
            ENG_CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&arena), arena_bytes));
            ENG_CUDA_TRY(cudaMemset(arena, 0, arena_bytes));
            prefill_arena = arena;
            prefill_arena_bytes = arena_bytes;
            prefill_arena_active = true;

            // ---- stage 1 overlay: decode buffers idle during prefill ----
            size_t o = 0;
            if (lhc.logits) cudaFree(lhc.logits);
            lhc.logits = reinterpret_cast<float*>(arena + o);
            o = pf_align256(o + lhc_bytes);
            {
                void* end = gdn_context_overlay_rebind(gctx, arena + o);
                o = pf_align256(size_t(reinterpret_cast<uint8_t*>(end) - arena));
            }
            {
                void* end = qsa_decode_overlay_rebind(qctx, arena + o);
                o = pf_align256(size_t(reinterpret_cast<uint8_t*>(end) - arena));
            }
            const size_t moe_ov_begin = o;
            size_t moe_ov_end = o;
            {
                void* end = gpu_moe_overlay_rebind(moe_ctx, arena + o);
                o = pf_align256(size_t(reinterpret_cast<uint8_t*>(end) - arena));
                moe_ov_end = o;
            }
            if (o > arena_bytes)
                throw std::runtime_error("prefill arena: stage1 overlay overflow");
            prefill_overlay_used = o;
            prefill_late_token_off = o;
            prefill_late_token_bytes = late_tok;
            o += late_tok;
            prefill_late_ple_off = o;
            prefill_late_ple_bytes = late_ple;
            o += late_ple;
            if (o > arena_bytes)
                throw std::runtime_error("prefill arena: late reservation overflow");

            // P5L-4: d_attn_out is live only between the attention output
            // write and the MLP HC mixer (which consumes block_out while
            // touching only off_xn/off_qkv/off_tiny/bpack/bscale). Keep it in
            // the second half of the attention scratch range (off_z), inside
            // the decode MoE overlay range (moe overlay is dead during
            // attention + HC mix in decode). Saves the separate 4 MiB buffer.
            const size_t attn_bytes = size_t(pm) * 2048 * sizeof(float);
            size_t attn_lo = std::max(off_z, moe_ov_begin);
            attn_lo = pf_align256(attn_lo);
            const size_t attn_hi = std::min(off_z + A_z, moe_ov_end);
            if (attn_bytes > 0 && attn_lo + attn_bytes <= attn_hi &&
                attn_lo + attn_bytes <= arena_bytes) {
                d_attn_out = reinterpret_cast<float*>(arena + attn_lo);
                d_attn_out_arena = true;
            } else {
                // Fallback for tiny contexts/chunks whose decode MoE overlay
                // does not cover the attention scratch span.
                ENG_CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&d_attn_out), attn_bytes));
                d_attn_out_arena = false;
            }

            // ---- bind prefill scratch views (each phase reuses arena base) ----
            pf_dense.bpack = reinterpret_cast<uint2*>(arena + off_bpack);
            pf_dense.bscale = reinterpret_cast<float*>(arena + off_bscale);
            pf_dense.part = reinterpret_cast<float*>(arena + off_part);
            pf_dense.max_M = pm;
            pf_dense.max_I = 8192;
            pf_dense.initialized = true;

            gdn_pf = GdnPrefillContext{};
            gdn_pf.max_M = pm;
            gdn_pf.initialized = true;
            gdn_pf.qkv = reinterpret_cast<float*>(arena + off_qkv);
            gdn_pf.outv = gdn_pf.qkv;  // qkv dead before recurrence writes outv
            gdn_pf.xbar = reinterpret_cast<float*>(arena + off_xn);
            gdn_pf.z = reinterpret_cast<float*>(arena + off_z);
            gdn_pf.qn = reinterpret_cast<float*>(arena + off_qnkn);
            gdn_pf.kn = gdn_pf.qn + M * 2048;
            gdn_pf.beta_log = reinterpret_cast<float*>(arena + off_tiny);
            gdn_pf.alpha = gdn_pf.beta_log + M * 32;
            gdn_pf.beta = gdn_pf.alpha + M * 32;
            gdn_pf.decay = gdn_pf.beta + M * 32;

            hc_pf = HcPrefillContext{};
            hc_pf.max_M = pm;
            hc_pf.xn = reinterpret_cast<float*>(arena + off_xn);
            hc_pf.gate_buf = reinterpret_cast<float*>(arena + off_qkv);
            hc_pf.lo = reinterpret_cast<float*>(arena + off_tiny);
            hc_pf.owns_xn = false;
            hc_pf.owns_gate = false;
            hc_pf.initialized = true;
            // P5L-4: inj covers the full chunk (<=1024 rows) so head/capture
            // and per-slice writes at row offsets stay valid.
            ENG_CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&hc_pf.inj),
                                    size_t(pf_max_M) * 4 * sizeof(float)));
            ENG_CUDA_TRY(cudaMemset(hc_pf.inj, 0, size_t(pf_max_M) * 4 * sizeof(float)));

            ple_gpu.z_l = reinterpret_cast<float*>(arena + off_z);
            ple_gpu.kappa_l = reinterpret_cast<float*>(arena + off_xn);
            ple_gpu.val_l = ple_gpu.z_l + M * 2048;
            ple_gpu.max_M_l = pm;

            qctx.max_M_l = pm;
            qctx.owns_l = false;
            qctx.owns_aux = false;
            qctx.qg_l = reinterpret_cast<float*>(arena + off_qkv);
            qctx.gated_l = reinterpret_cast<float*>(arena + off_z);
            float* rest = reinterpret_cast<float*>(arena + off_xn);
            qctx.kproj_l = rest;
            qctx.vproj_l = rest + M * 512;
            qctx.idx_qk_l = rest + M * (512 + 512);
            qctx.qn_l = rest + M * (512 + 512 + 640);
            qctx.qidx_l = reinterpret_cast<float*>(arena + off_qnkn);
            const size_t qidx_bytes = pf_align256(M * 512 * sizeof(float));
            int32_t* meta = reinterpret_cast<int32_t*>(arena + off_qnkn + qidx_bytes);
            const size_t kept_w = M * 2052, sel_w = M * 512;
            qctx.kept_cells_l = meta;
            qctx.sel_pools_l = meta + kept_w;
            qctx.kept_count_l = meta + kept_w + sel_w;
            qctx.sel_count_l = qctx.kept_count_l + M;
            if (qidx_bytes + (kept_w + sel_w + 2 * M) * sizeof(int32_t) > A_qnkn)
                throw std::runtime_error("prefill arena: qsa meta overflow");
            const size_t rest_used = pf_align256(M * (512 + 512 + 640 + 4096) * sizeof(float));
            if (rest_used >= A_xn) throw std::runtime_error("prefill arena: qsa rest overflow");
            const size_t pool_tail = A_xn - rest_used;
            int rows = int(pool_tail / (size_t(qctx.max_pools) * sizeof(float)));
            if (rows > 64) rows = 64;
            if (rows < 1) throw std::runtime_error("prefill arena: qsa pool tail too small");
            qctx.pool_scores_rows = rows;
            qctx.pool_scores_l = reinterpret_cast<float*>(arena + off_xn + rest_used);

            MoePrefillScratch mps;
            mps.proj_hilo = reinterpret_cast<uint32_t*>(arena);
            mps.y_gate = reinterpret_cast<float*>(arena + M1);
            mps.y_up = reinterpret_cast<float*>(arena + M1 + M2);
            mps.partial = reinterpret_cast<float*>(arena);
            mps.max_routes = max_routes;
            if (pf_max_M > 512) {
                // P5L-4/8D bit-exact large-chunk scratch with runtime sizing.
                if (large_phasea > large_hilo_off || large_hilo_off + large_hilo_bytes > moe_bytes)
                    throw std::runtime_error("prefill arena: large MoE scratch overflow");
                mps.lp_proj_hilo = reinterpret_cast<uint32_t*>(arena);
                mps.lp_y_gate = reinterpret_cast<float*>(arena + large_proj);
                mps.lp_y_up = reinterpret_cast<float*>(arena + large_proj + large_yg);
                mps.lp_partial = reinterpret_cast<float*>(arena);
                mps.lp_hilo_down = reinterpret_cast<uint32_t*>(arena + large_hilo_off);
                mps.lp_max_routes = large_pass_cap;
                mps.lp_max_nall = large_max_routes;
                mps.lp_col_block = kMoeLargeColBlock;
            }
            gpu_moe_bind_prefill_scratch(moe_ctx, mps);

            return true;
        } catch (const std::exception& ex) {
            err = ex.what();
            release_prefill_arena();
            return false;
        }
    }

    bool bind_late_prefill_overlay(std::string& err) {
        if (!prefill_arena) return true;
        try {
            if (gdn_rb.token_save && prefill_late_token_bytes > 0) {
                const size_t bytes =
                    size_t(gdn_rb.nlayers) * gdn_rb.layer_stride_floats * sizeof(float);
                if (bytes > prefill_late_token_bytes)
                    throw std::runtime_error("late overlay: token_save exceeds reservation");
                cudaFree(gdn_rb.token_save);
                gdn_rb.token_save =
                    reinterpret_cast<float*>(prefill_arena + prefill_late_token_off);
                gdn_rb.token_save_overlaid = true;
            }
            if ((d_ple_hist_snap || d_ple_nvec_save) && prefill_late_ple_bytes > 0) {
                const size_t hb = pf_align256(size_t(8192) * 9 * sizeof(float));
                const size_t nb = pf_align256(size_t(16) * 8192 * sizeof(float));
                if (hb + nb > prefill_late_ple_bytes)
                    throw std::runtime_error("late overlay: PLE snapshots exceed reservation");
                if (d_ple_hist_snap) cudaFree(d_ple_hist_snap);
                if (d_ple_nvec_save) cudaFree(d_ple_nvec_save);
                d_ple_hist_snap =
                    reinterpret_cast<float*>(prefill_arena + prefill_late_ple_off);
                d_ple_nvec_save =
                    reinterpret_cast<float*>(prefill_arena + prefill_late_ple_off + hb);
                prefill_late_bound = true;
            }
            return true;
        } catch (const std::exception& ex) {
            err = ex.what();
            return false;
        }
    }

    void release_prefill_arena() {
        if (!prefill_arena) return;
        if (prefill_arena_active) {
            if (d_attn_out_arena) {
                d_attn_out = nullptr;
                d_attn_out_arena = false;
            }
            lhc.logits = nullptr;
            if (prefill_late_bound) {
                d_ple_hist_snap = nullptr;
                d_ple_nvec_save = nullptr;
            }
            pf_dense.bpack = nullptr;
            pf_dense.bscale = nullptr;
            pf_dense.part = nullptr;
            pf_dense.max_M = 0;
            pf_dense.initialized = false;
            gdn_pf.qkv = nullptr;
            gdn_pf.z = nullptr;
            gdn_pf.xbar = nullptr;
            gdn_pf.beta_log = nullptr;
            gdn_pf.alpha = nullptr;
            gdn_pf.beta = nullptr;
            gdn_pf.decay = nullptr;
            gdn_pf.qn = nullptr;
            gdn_pf.kn = nullptr;
            gdn_pf.outv = nullptr;
            gdn_pf.initialized = false;
            hc_pf.xn = nullptr;
            hc_pf.lo = nullptr;
            hc_pf.gate_buf = nullptr;
            hc_pf.owns_xn = false;
            hc_pf.owns_gate = false;
            hc_pf.initialized = false;
            ple_gpu.z_l = nullptr;
            ple_gpu.kappa_l = nullptr;
            ple_gpu.val_l = nullptr;
            ple_gpu.max_M_l = 0;
            qctx.qg_l = nullptr;
            qctx.kproj_l = nullptr;
            qctx.vproj_l = nullptr;
            qctx.idx_qk_l = nullptr;
            qctx.qn_l = nullptr;
            qctx.qidx_l = nullptr;
            qctx.gated_l = nullptr;
            qctx.pool_scores_l = nullptr;
            qctx.kept_cells_l = nullptr;
            qctx.kept_count_l = nullptr;
            qctx.sel_pools_l = nullptr;
            qctx.sel_count_l = nullptr;
            qctx.max_M_l = 0;
            qctx.pool_scores_rows = 0;
        }
        cudaFree(prefill_arena);
        prefill_arena = nullptr;
        prefill_arena_bytes = 0;
        prefill_overlay_used = 0;
        prefill_arena_active = false;
        prefill_late_bound = false;
    }

    // ---- Phase 5C-2 large-M (17..pf_max_M) prefill layer forward ----
    bool moe_layer_prefill(int il, int T, bool prof_this, std::string& err) {
        try {
            Qwen4LayerGpu& LG = gpu.layers[il];
            const int16_t* hot_map = gpu.hot_slot_map + size_t(il) * 256;
            const int16_t* cold_map = gpu.cold_slot_map + size_t(il) * 256;
            if (prof_this) prof_begin(F_ROUTER_SHARED);
            router_prefill_launch(LG.router, d_mixed, T, rss_pf, hot_map, cold_map, stream,
                                  nullptr);
            // Wave 7B: the FP16 x_host / partial transfer is scoped to the
            // large-M prefill path (T>512); small-prompt prefill (essay/code)
            // keeps the exact FP32 cold numerics (zero trajectory drift).
            const int cm = (gpu.is_gguf && cold_ready()) ? kColdModeFp16
                                                         : kColdModeInt8Vnni;
            subprof_begin("moe.bucketize", stream);
            gpu_moe_build_schedule_prefill_launch(
                moe_ctx, rss_pf.top_weights, rss_pf.route_hot_slot, rss_pf.route_cold_slot,
                rss_pf.top_ids, T, il, LG.cold_base,
                cold_ready() ? cold_engine_doorbell_dev(cold) : nullptr, d_mixed,
                stream, cm);
            subprof_end("moe.bucketize", stream);
            const GpuMoeColdView cv = gpu_moe_cold_view(moe_ctx);
            subprof_begin("rs.shared.total", stream);
            shared_expert_prefill_launch(LG.shared, d_mixed, rss_pf, pf_dense, T, stream);
            subprof_end("rs.shared.total", stream);
            if (prof_this) prof_end();
            if (prof_this) prof_begin(F_MOE);
            moe_ctx.w = LG.hot_moe;
            if (gpu.is_gguf) {
                moe_gguf_launch_prefill(moe_ctx, LG.gguf_moe, d_mixed, T, stream);
            } else {
                gpu_moe_launch_prefill_dev(moe_ctx, d_mixed, T, stream);
            }
            gpu_moe_combine_add_wait_prefill_launch(
                moe_ctx, cold_engine_partial_dev(cold), gpu_moe_host_mask_dev(moe_ctx),
                rss_pf.sh_gated, cold_engine_doorbell_dev(cold), cv.n_cold, cm, T, d_block,
                stream, (cm & kColdModeOutFp16) ? 1 : 0);
            if (prof_this) prof_end();
            return true;
        } catch (const std::exception& ex) {
            err = ex.what();
            return false;
        }
    }

    bool launch_layer_prefill(int il, int T, int pos, bool prof_this, const float* prev_block,
                              const float* prev_inj, std::string& err) {
        try {
            Qwen4LayerGpu& LG = gpu.layers[il];
            if (prof_this) prof_begin(F_HC);
            subprof_begin("hc.mix", stream);
            {
                const float* pb = (il <= 1) ? nullptr : prev_block;
                const float* pi = (il <= 1) ? nullptr : prev_inj;
                hc_prefill_mix_combine_launch(hc_attn[il], hc_pf, pf_dense, d_res, pb, pi, T,
                                              d_mixed, stream);
            }
            subprof_end("hc.mix", stream);
            if (cap_taps && cap_active && (cap_tap_mode == 1 || cap_tap_mode == 2)) {
                const int slot = tap_slot_for(il, cap_tap_mode);
                if (slot >= 0) {
                    const int total = T * 2048;
                    float* tbuf = p_res_out_dev ? p_res_out_dev : cap_tap_buf;
                    capture_tap_copy_slot_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
                        d_mixed, T, slot, tbuf);
                }
            }
            if (prof_this) prof_end();
            if (LG.is_gdn) {
                if (prof_this) prof_begin(F_GDN);
                gdn_debug_set_layer(il);
                gdn_prefill_forward_launch(LG.gdn, d_mixed, T, gdn_pf, pf_dense, d_attn_out,
                                           stream);
                if (prof_this) prof_end();
            } else {
                if (prof_this) prof_begin(F_QSA);
                const int32_t* pt =
                    gpu.page_table + size_t(LG.qsa.slot) * size_t(pages_per_layer);
                const bool compute_scores =
                    (((pos + T) >> 2) > (Qwen4Config::kIndexerBudget / 4));
                qsa_forward_prefill_launch_dev(LG.qsa, pt, pages_per_layer, d_mixed, T, pos,
                                               qctx, pf_dense, d_attn_out, compute_scores,
                                               stream);
                if (prof_this) prof_end();
            }
            if (prof_this) prof_begin(F_HC);
            subprof_begin("hc.mix", stream);
            hc_prefill_mix_combine_launch(hc_mlp[il], hc_pf, pf_dense, d_res, d_attn_out,
                                          hc_pf.inj, T, d_mixed, stream);
            subprof_end("hc.mix", stream);
            if (prof_this) prof_end();
            if (!moe_layer_prefill(il, T, prof_this, err)) return false;
            if (cap_taps && cap_active && cap_tap_mode == 0) {
                const int slot = tap_slot_for(il, 0);
                if (slot >= 0) {
                    float* tbuf = p_res_out_dev ? p_res_out_dev : cap_tap_buf;
                    capture_tap_post_mean_kernel<<<T, 256, 0, stream>>>(
                        d_res, d_block, hc_pf.inj, T, slot, tbuf);
                }
            }
            if (il == 0) {
                if (prof_this) prof_begin(F_HC);
                subprof_begin("hc.combine", stream);
                hc_prefill_combine_launch(hc_pf, d_res, d_block, T, d_res, stream);
                subprof_end("hc.combine", stream);
                if (prof_this) prof_end();
            }
            return true;
        } catch (const std::exception& ex) {
            err = ex.what();
            return false;
        }
    }

    bool launch_forward_gpu_prefill(int T, int pos, bool prof_this, std::string& err) {
        if (T > 512) return launch_forward_gpu_prefill_large(T, pos, prof_this, err);
        try {
            ENG_CUDA_TRY(cudaMemcpyAsync(qctx.pos_dev, p_pos, sizeof(int32_t),
                                         cudaMemcpyHostToDevice, stream));
            ENG_CUDA_TRY(cudaMemcpyAsync(d_res, p_res_in, size_t(T) * 8192 * sizeof(float),
                                         cudaMemcpyHostToDevice, stream));
            // P5J: ple_gpu.z_l aliases the shared prefill arena's GDN/QSA z
            // region (off_z), which layer 0 overwrites before the layer-1 PLE
            // update runs.  Copy the gathered n-gram embeddings in only after
            // layer 0 has finished, immediately before PLE consumes them.
            for (int il = 0; il < Qwen4Config::kLayers; ++il) {
                if (il == Qwen4Config::kPleLayer) {
                    ENG_CUDA_TRY(cudaMemcpyAsync(ple_gpu.z_l, p_ple_z,
                                                 size_t(T) * 2048 * sizeof(float),
                                                 cudaMemcpyHostToDevice, stream));
                    if (prof_this) prof_begin(F_PLE);
                    subprof_begin("ple.gpu", stream);
                    ple_gpu_forward_prefill_launch(gpu, ple_gpu, ple_gpu.z_l, d_res, T,
                                                   pf_dense, stream);
                    subprof_end("ple.gpu", stream);
                    if (prof_this) prof_end();
                }
                const float* pb = (il >= 2) ? static_cast<const float*>(d_block) : nullptr;
                const float* pi = (il >= 2) ? hc_pf.inj : nullptr;
                if (!launch_layer_prefill(il, T, pos, prof_this, pb, pi, err)) return false;
            }
            capture_mtp_residual(T, true);
            return true;
        } catch (const std::exception& ex) {
            err = ex.what();
            return false;
        }
    }

    // ---- P5L-4: M>512 super-chunk prefill (<=512 sub-slices for attention /
    // PLE / router / shared; routed MoE runs once over all M tokens with
    // disjoint expert-range hot passes and one CPU cold doorbell dispatch) ----
    bool moe_layer_prefill_large(int il, int T, bool prof_this, std::string& err) {
        try {
            Qwen4LayerGpu& LG = gpu.layers[il];
            const int16_t* hot_map = gpu.hot_slot_map + size_t(il) * 256;
            const int16_t* cold_map = gpu.cold_slot_map + size_t(il) * 256;
            if (prof_this) prof_begin(F_ROUTER_SHARED);
            // Router over all M tokens in sub-slices (outputs at global rows).
            // W5A A/B at 32K: slice 512/1024/2048 measured p.rt.linear
            // 485.5/456.9/447.2 ms -> 2048 (full chunk) is fastest.
            static const int kRouterSlice = []() {
                const char* e = std::getenv("Q4_ROUTER_SLICE");
                int v = (e && *e) ? std::atoi(e) : 4096;
                if (v < 64) v = 64;
                if (v > 4096) v = 4096;
                return v;
            }();
            for (int s = 0; s < T; s += kRouterSlice) {
                const int m_sub = std::min(kRouterSlice, T - s);
                RouterSharedScratch rv = rss_pf;
                const size_t off = size_t(s) * 8;
                rv.top_ids = rss_pf.top_ids + off;
                rv.top_weights = rss_pf.top_weights + off;
                rv.route_hot_slot = rss_pf.route_hot_slot + off;
                rv.route_cold_slot = rss_pf.route_cold_slot + off;
                if (rss_pf.is_cold) rv.is_cold = rss_pf.is_cold + off;
                router_prefill_launch(LG.router, d_mixed + size_t(s) * 2048, m_sub, rv,
                                      hot_map, cold_map, stream, nullptr,
                                      rss_pf.sh_gate_scalar + s);
            }
            // Wave 8A I2: overlap the shared-expert prefill GEMMs (aux stream)
            // with plan + routed MoE gu/down; join before the MoE combine reads
            // d_block (sh_gated). Shared only depends on d_mixed + router
            // sh_gate_scalar (fork event recorded after the router loop).
            static const bool prefill_aux_shared = []() {
                const char* e = std::getenv("Q4_PREFILL_AUX_SHARED");
                return !(e && e[0] == '0' && e[1] == '\0');
            }();
            const bool aux_shared =
                (prefill_aux_shared && aux_stream != nullptr && !(q4_bench_skip_mask() & 128));
            if (aux_shared) {
                ENG_CUDA_TRY(cudaEventRecord(ev_aux_fork[il], stream));
                ENG_CUDA_TRY(cudaStreamWaitEvent(aux_stream, ev_aux_fork[il], 0));
                subprof_begin("rs.shared.total", aux_stream);
                for (int s = 0; s < T; s += pf_slice) {
                    const int m_sub = std::min(pf_slice, T - s);
                    RouterSharedScratch sv = rss_pf;
                    sv.sh_gated = d_block + size_t(s) * 2048;
                    shared_expert_prefill_launch(LG.shared, d_mixed + size_t(s) * 2048, sv,
                                                 pf_dense, m_sub, aux_stream,
                                                 rss_pf.sh_gate_scalar + s, 1);
                }
                subprof_end("rs.shared.total", aux_stream);
                ENG_CUDA_TRY(cudaEventRecord(ev_aux_join[il], aux_stream));
            }
            // Plan + range-0 bucketize + ALL cold routes -> single CPU doorbell.
            const int cm =
                gpu.is_gguf
                    ? (cold_ready() ? kColdModeFp16 : kColdModeInt8Vnni)
                    : (kColdModeInt8Vnni |
                       (exl3_xhost_fp16_enabled() ? kColdModeXhostFp16 : 0) |
                       (exl3_partial_fp16_enabled() ? kColdModeOutFp16 : 0));
            subprof_begin("moe.plan", stream);
            gpu_moe_build_schedule_prefill_plan_launch(
                moe_ctx, rss_pf.top_weights, rss_pf.route_hot_slot,
                rss_pf.route_cold_slot, rss_pf.top_ids, T, il, LG.cold_base,
                cold_ready() ? cold_engine_doorbell_dev(cold) : nullptr, d_mixed,
                stream, cm);
            subprof_end("moe.plan", stream);
            const GpuMoeColdView cv = gpu_moe_cold_view(moe_ctx);
            // Shared expert slices write their gated output into d_block (y_moe).
            if (!aux_shared) {
                subprof_begin("rs.shared.total", stream);
                for (int s = 0; s < T; s += pf_slice) {
                    const int m_sub = std::min(pf_slice, T - s);
                    RouterSharedScratch sv = rss_pf;
                    sv.sh_gated = d_block + size_t(s) * 2048;
                    shared_expert_prefill_launch(LG.shared, d_mixed + size_t(s) * 2048, sv,
                                                 pf_dense, m_sub, stream,
                                                 rss_pf.sh_gate_scalar + s, 1);
                }
                subprof_end("rs.shared.total", stream);
            }
            if (prof_this) prof_end();
            if (prof_this) prof_begin(F_MOE);
            moe_ctx.w = LG.hot_moe;
            // Phase A: gate/up projection. GGUF repacked same-type layers run
            // one-shot over the complete global group schedule (dn_group_*);
            // mixed/raw fallbacks and EXL3 run disjoint hot-slot range passes.
            const bool gguf_oneshot =
                gpu.is_gguf && moe_gguf_large_oneshot_ok(LG.gguf_moe);
            if (gguf_oneshot) {
                subprof_begin("moe.gguf_gu", stream);
                moe_gguf_launch_prefill_pass(moe_ctx, LG.gguf_moe, d_mixed, T, stream);
                subprof_end("moe.gguf_gu", stream);
            } else {
                // Only launch the passes the plan actually populated: the plan
                // kernel is ordered before the shared-expert slices, so wait
                // for it (and the already-issued shared work) once, then read
                // n_passes and skip all idle passes. Sleep-poll the wait so the
                // host does not burn a full CPU core spinning for ~20 ms per
                // layer-chunk.
                stream_sync_sleep(stream);
                const int n_passes = gpu_moe_prefill_npasses_sync(moe_ctx);
                for (int pass = 0; pass < n_passes; ++pass) {
                    if (pass > 0) {
                        subprof_begin("moe.pass", stream);
                        gpu_moe_build_schedule_prefill_pass_launch(
                            moe_ctx, rss_pf.top_weights, rss_pf.route_hot_slot,
                            rss_pf.route_cold_slot, rss_pf.top_ids, T, pass, stream);
                        subprof_end("moe.pass", stream);
                    }
                    if (gpu.is_gguf) {
                        moe_gguf_launch_prefill_pass(moe_ctx, LG.gguf_moe, d_mixed, T, stream);
                    } else {
                        gpu_moe_launch_prefill_pass_dev(moe_ctx, d_mixed, T, stream);
                    }
                }
            }
            // Phase B: orig-indexed down projection in column blocks (global
            // hot group list; all hot partials materialized), then the single
            // cold doorbell wait and the bit-exact k=0..7 route-order combine.
            // Down block 0 overlaps the remaining CPU cold work.
            if (gpu.is_gguf) {
                moe_gguf_launch_prefill_down(moe_ctx, LG.gguf_moe, T, 0, stream);
            } else {
                gpu_moe_launch_prefill_down_dev(moe_ctx, T, 0, stream);
            }
            if (cold_ready())
                gpu_moe_wait_cold_prefill_dev(moe_ctx, cold_engine_doorbell_dev(cold),
                                              cv.n_cold, cm, stream);
            if (aux_shared)
                ENG_CUDA_TRY(cudaStreamWaitEvent(stream, ev_aux_join[il], 0));
            for (int cb = 0; cb < kMoeLargeColBlocks; ++cb) {
                if (cb > 0) {
                    if (gpu.is_gguf) {
                        moe_gguf_launch_prefill_down(moe_ctx, LG.gguf_moe, T, cb, stream);
                    } else {
                        gpu_moe_launch_prefill_down_dev(moe_ctx, T, cb, stream);
                    }
                }
                gpu_moe_combine_large_block_dev(
                    moe_ctx, cold_engine_partial_dev(cold), gpu_moe_host_mask_dev(moe_ctx),
                    d_block, T, cb, d_block, stream, !gpu.is_gguf,
                    (cm & kColdModeOutFp16) ? 1 : 0);
            }
            if (prof_this) prof_end();
            return true;
        } catch (const std::exception& ex) {
            err = ex.what();
            return false;
        }
    }

    bool launch_layer_prefill_large(int il, int T, int pos, bool prof_this,
                                    const float* prev_block, const float* prev_inj,
                                    std::string& err) {
        try {
            Qwen4LayerGpu& LG = gpu.layers[il];
            for (int s = 0; s < T; s += pf_slice) {
                const int m_sub = std::min(pf_slice, T - s);
                const int pos_s = pos + s;
                HcPrefillContext hcv = hc_pf;
                hcv.inj = hc_pf.inj + size_t(s) * 4;
                if (prof_this) prof_begin(F_HC);
                subprof_begin("hc.mix", stream);
                {
                    const float* pb_s = (il >= 2 && prev_block)
                                            ? (prev_block + size_t(s) * 2048)
                                            : nullptr;
                    const float* pi_s = (il >= 2 && prev_inj)
                                            ? (prev_inj + size_t(s) * 4)
                                            : nullptr;
                    hc_prefill_mix_combine_launch(hc_attn[il], hcv, pf_dense,
                                                  d_res + size_t(s) * 8192, pb_s, pi_s,
                                                  m_sub, d_mixed + size_t(s) * 2048,
                                                  stream);
                }
                subprof_end("hc.mix", stream);
                if (cap_taps && cap_active &&
                    (cap_tap_mode == 1 || cap_tap_mode == 2)) {
                    const int slot = tap_slot_for(il, cap_tap_mode);
                    if (slot >= 0) {
                        const int total = m_sub * 2048;
                        float* tbuf = p_res_out_dev ? p_res_out_dev + size_t(s) * 10240 : nullptr;
                        if (tbuf)
                            capture_tap_copy_slot_kernel<<<(total + 255) / 256, 256, 0,
                                                           stream>>>(
                                d_mixed + size_t(s) * 2048, m_sub, slot, tbuf);
                    }
                }
                if (prof_this) prof_end();
                if (LG.is_gdn) {
                    if (prof_this) prof_begin(F_GDN);
                    gdn_debug_set_layer(il);
                    gdn_prefill_forward_launch(LG.gdn, d_mixed + size_t(s) * 2048,
                                               m_sub, gdn_pf, pf_dense, d_attn_out,
                                               stream);
                    if (prof_this) prof_end();
                } else {
                    if (prof_this) prof_begin(F_QSA);
                    const int32_t* pt = gpu.page_table +
                                        size_t(LG.qsa.slot) * size_t(pages_per_layer);
                    const bool compute_scores =
                        (((pos_s + m_sub) >> 2) > (Qwen4Config::kIndexerBudget / 4));
                    set_prefill_pos_kernel<<<1, 1, 0, stream>>>(qctx.pos_dev, pos_s);
                    qsa_forward_prefill_launch_dev(
                        LG.qsa, pt, pages_per_layer, d_mixed + size_t(s) * 2048,
                        m_sub, pos_s, qctx, pf_dense, d_attn_out, compute_scores,
                        stream);
                    if (prof_this) prof_end();
                }
                if (prof_this) prof_begin(F_HC);
                subprof_begin("hc.mix", stream);
                {
                    const float* inj_s = hc_pf.inj + size_t(s) * 4;
                    hc_prefill_mix_combine_launch(hc_mlp[il], hcv, pf_dense,
                                                  d_res + size_t(s) * 8192, d_attn_out,
                                                  inj_s, m_sub,
                                                  d_mixed + size_t(s) * 2048, stream);
                }
                subprof_end("hc.mix", stream);
                if (prof_this) prof_end();
            }
            if (!moe_layer_prefill_large(il, T, prof_this, err)) return false;
            for (int s = 0; s < T; s += pf_slice) {
                const int m_sub = std::min(pf_slice, T - s);
                if (cap_taps && cap_active && cap_tap_mode == 0) {
                    const int slot = tap_slot_for(il, 0);
                    if (slot >= 0) {
                        float* tbuf = p_res_out_dev ? p_res_out_dev + size_t(s) * 10240 : nullptr;
                        if (tbuf)
                            capture_tap_post_mean_kernel<<<m_sub, 256, 0, stream>>>(
                                d_res + size_t(s) * 8192, d_block + size_t(s) * 2048,
                                hc_pf.inj + size_t(s) * 4, m_sub, slot, tbuf);
                    }
                }
                if (il == 0) {
                    if (prof_this) prof_begin(F_HC);
                    subprof_begin("hc.combine", stream);
                    HcPrefillContext hcv = hc_pf;
                    hcv.inj = hc_pf.inj + size_t(s) * 4;
                    hc_prefill_combine_launch(hcv, d_res + size_t(s) * 8192,
                                              d_block + size_t(s) * 2048, m_sub,
                                              d_res + size_t(s) * 8192, stream);
                    subprof_end("hc.combine", stream);
                    if (prof_this) prof_end();
                }
            }
            return true;
        } catch (const std::exception& ex) {
            err = ex.what();
            return false;
        }
    }

    bool launch_forward_gpu_prefill_large(int T, int pos, bool prof_this,
                                          std::string& err) {
        try {
            ENG_CUDA_TRY(cudaMemcpyAsync(d_res, p_res_in,
                                         size_t(T) * 8192 * sizeof(float),
                                         cudaMemcpyHostToDevice, stream));
            for (int il = 0; il < Qwen4Config::kLayers; ++il) {
                if (il == Qwen4Config::kPleLayer) {
                    if (prof_this) prof_begin(F_PLE);
                    for (int s = 0; s < T; s += pf_slice) {
                        const int m_sub = std::min(pf_slice, T - s);
                        ENG_CUDA_TRY(cudaMemcpyAsync(
                            ple_gpu.z_l, p_ple_z + size_t(s) * 2048,
                            size_t(m_sub) * 2048 * sizeof(float),
                            cudaMemcpyHostToDevice, stream));
                        subprof_begin("ple.gpu", stream);
                        ple_gpu_forward_prefill_launch(gpu, ple_gpu, ple_gpu.z_l,
                                                       d_res + size_t(s) * 8192,
                                                       m_sub, pf_dense, stream);
                        subprof_end("ple.gpu", stream);
                    }
                    if (prof_this) prof_end();
                }
                const float* pb = (il >= 2) ? static_cast<const float*>(d_block) : nullptr;
                const float* pi = (il >= 2) ? hc_pf.inj : nullptr;
                if (!launch_layer_prefill_large(il, T, pos, prof_this, pb, pi, err))
                    return false;
            }
            capture_mtp_residual(T, true);
            return true;
        } catch (const std::exception& ex) {
            err = ex.what();
            return false;
        }
    }
    // embed/HC/router/shared/MoE/lm_head are token-independent and unchanged).
    bool launch_layer_tree(int il, int T, int start, bool prof_this, int qsa_pool_mode,
                           const float* prev_block, const float* prev_inj,
                           std::string& err) {
        try {
            Qwen4LayerGpu& LG = gpu.layers[il];
            if (prof_this) prof_begin(F_HC);
            const bool skip_hc = (q4_bench_skip_mask() & 1) != 0;
            if (!skip_hc) {
                subprof_begin("hc.mix", stream);
                const float* pb = (il <= 1) ? nullptr : prev_block;
                const float* pi = (il <= 1) ? nullptr : prev_inj;
                hc_gpu_mix_combine_launch(hc_attn[il], d_res, pb, pi, T, d_mixed, stream);
                subprof_end("hc.mix", stream);
            }
            if (cap_taps && cap_active && (cap_tap_mode == 1 || cap_tap_mode == 2)) {
                const int slot = tap_slot_for(il, cap_tap_mode);
                if (slot >= 0) {
                    const int total = T * 2048;
                    capture_tap_copy_slot_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
                        d_mixed, T, slot, cap_tap_buf);
                }
            }
            if (prof_this) prof_end();
            if (LG.is_gdn) {
                if (!(q4_bench_skip_mask() & 2)) {
                    if (prof_this) prof_begin(F_GDN);
                    float* rb_save = nullptr;
                    if (gdn_rb.initialized && il < int(gdn_slot_of_layer.size())) {
                        const int gs = gdn_slot_of_layer[il];
                        if (gs >= 0)
                            rb_save = gdn_rb.token_save +
                                      size_t(gs) * gdn_rb.layer_stride_floats;
                    }
                    gdn_forward_tree_launch(LG.gdn, d_mixed, T, gctx, dense, d_attn_out, stream,
                                            d_tree_meta, rb_save);
                    if (prof_this) prof_end();
                }
            } else {
                if (!(q4_bench_skip_mask() & 4)) {
                    if (prof_this) prof_begin(F_QSA);
                    const int32_t* pt = gpu.page_table + size_t(LG.qsa.slot) * size_t(pages_per_layer);
                    bool compute_scores;
                    if (qsa_pool_mode >= 0) {
                        compute_scores = (qsa_pool_mode != 0);
                    } else {
                        compute_scores = (((start + T) >> 2) > (Qwen4Config::kIndexerBudget / 4));
                    }
                    qsa_forward_tree_launch_dev(LG.qsa, pt, pages_per_layer, d_mixed, T, qctx,
                                                dense, d_attn_out, compute_scores, d_tree_meta,
                                                stream);
                    if (prof_this) prof_end();
                }
            }
            if (prof_this) prof_begin(F_HC);
            if (!skip_hc) {
                subprof_begin("hc.mix", stream);
                hc_gpu_mix_combine_launch(hc_mlp[il], d_res, d_attn_out, hc_attn[il].inj,
                                          T, d_mixed, stream);
                subprof_end("hc.mix", stream);
            }
            if (prof_this) prof_end();
            if (!(q4_bench_skip_mask() & 8)) {
                if (!moe_layer(il, T, prof_this, err)) return false;
            }
            if (cap_taps && cap_active && cap_tap_mode == 0) {
                const int slot = tap_slot_for(il, 0);
                if (slot >= 0) {
                    capture_tap_post_mean_kernel<<<T, 256, 0, stream>>>(
                        d_res, d_block, hc_mlp[il].inj, T, slot, cap_tap_buf);
                }
            }
            if (il == 0) {
                if (prof_this) prof_begin(F_HC);
                subprof_begin("hc.combine", stream);
                hc_gpu_combine_launch(hc_mlp[0], d_res, d_block, T, d_res, stream);
                subprof_end("hc.combine", stream);
                if (prof_this) prof_end();
            }
            return true;
        } catch (const std::exception& ex) {
            err = ex.what();
            return false;
        }
    }

    bool launch_forward_gpu_tree(int T, int start, int qsa_pool_mode, bool prof_this,
                                 std::string& err) {
        try {
            if (last_forward_prefill) {
                gpu_moe_zero_decode_sentinels(moe_ctx, stream);
                last_forward_prefill = false;
            }
            ENG_CUDA_TRY(cudaMemcpyAsync(qctx.pos_dev, p_pos, sizeof(int32_t),
                                         cudaMemcpyHostToDevice, stream));
            ENG_CUDA_TRY(cudaMemcpyAsync(d_tree_meta, p_tree_meta, sizeof(TreeMeta),
                                         cudaMemcpyHostToDevice, stream));
            ENG_CUDA_TRY(cudaMemcpyAsync(d_res, p_res_in, size_t(T) * 8192 * sizeof(float),
                                         cudaMemcpyHostToDevice, stream));
            ENG_CUDA_TRY(cudaMemcpyAsync(ple_gpu.z, p_ple_z, size_t(T) * 2048 * sizeof(float),
                                         cudaMemcpyHostToDevice, stream));
            for (int il = 0; il < Qwen4Config::kLayers; ++il) {
                if (il == Qwen4Config::kPleLayer) {
                    if (prof_this) prof_begin(F_PLE);
                    subprof_begin("ple.gpu", stream);
                    ple_gpu_forward_launch_tree(gpu, ple_gpu, ple_gpu.z, d_res, T, dense,
                                                d_tree_meta, stream);
                    subprof_end("ple.gpu", stream);
                    if (prof_this) prof_end();
                }
                const float* pb = (il >= 2) ? static_cast<const float*>(d_block) : nullptr;
                const float* pi = (il >= 2) ? hc_mlp[il - 1].inj : nullptr;
                if (!launch_layer_tree(il, T, start, prof_this, qsa_pool_mode, pb, pi, err))
                    return false;
            }
            capture_mtp_residual(T, false);
            return true;
        } catch (const std::exception& ex) {
            err = ex.what();
            return false;
        }
    }

    bool prepare_batch_tree_host(const TreePlan& plan, int T, int start, bool prof_this,
                                 std::string& err) {
        try {
            if (dyn_enabled) dyn_wait_decode();
            if (T < 1 || T > 16)
                throw std::runtime_error("prepare_batch_tree_host: T must be 1..16");
            if (plan.n_nodes != T) throw std::runtime_error("prepare_batch_tree_host: plan node count mismatch");
            for (int t = 0; t < T; ++t) {
                if (plan.node_ids[t] >= uint32_t(Qwen4Config::kVocab))
                    throw std::runtime_error("token id out of range");
            }
            if (elastic_active && !ensure_elastic_kv(int64_t(start) + int64_t(T), err))
                return false;
            p_pos[0] = start;
            const auto te0 = Clock::now();
            for (int t = 0; t < T; ++t) {
                const uint32_t tok = plan.node_ids[t];
                embed_decode_row(model.embed, int(tok), emb_tmp.data());
                float* dst = p_res_in + size_t(t) * 8192;
                for (int s = 0; s < 4; ++s)
                    std::memcpy(dst + size_t(s) * 2048, emb_tmp.data(), 2048 * sizeof(float));
            }
            if (prof_this) prof_add_host(F_EMBED, secs_since(te0) * 1000.0);
            const auto tp0 = Clock::now();
            tree_plan_fill_meta(plan, start, *p_tree_meta);
            p_tree_meta->T = T;
            if (!ple_gather_z_tree_host(pc, reinterpret_cast<const int*>(plan.node_ids),
                                        *p_tree_meta, start, p_ple_z, T, err))
                return false;
            if (prof_this) prof_add_host(F_PLE, secs_since(tp0) * 1000.0);
            return true;
        } catch (const std::exception& ex) {
            err = ex.what();
            return false;
        }
    }

    // Builds the QSA winning-path cache commit descriptor across all 10 layers.
    bool build_qsa_commit_desc(QsaCommitDesc& cd, int start, const RollbackPath& path) const {
        cd = QsaCommitDesc{};
        cd.start = start;
        cd.path = path;
        cd.kv_mode = qctx.kv_mode;
        cd.k_tree = qctx.k_tree;
        cd.k_tree_sc = qctx.k_tree_sc;
        cd.v_tree = qctx.v_tree;
        cd.v_tree_sc = qctx.v_tree_sc;
        cd.idx_tree = qctx.idx_tree;
        cd.idx_tree_sc = qctx.idx_tree_sc;
        cd.pool_tree = qctx.pool_tree;
        cd.pool_tree_sc = qctx.pool_tree_sc;
        int max_slot = -1;
        for (int il = 0; il < Qwen4Config::kLayers; ++il) {
            if (gpu.layers[il].is_gdn) continue;
            const int s = gpu.layers[il].qsa.slot;
            if (s < 0 || s >= kQsaTreeSlots) continue;
            cd.k_pool[s] = gpu.layers[il].qsa.k_pool;
            cd.k_scale[s] = gpu.layers[il].qsa.k_scale;
            cd.v_pool[s] = gpu.layers[il].qsa.v_pool;
            cd.v_scale[s] = gpu.layers[il].qsa.v_scale;
            cd.idx_pool[s] = gpu.layers[il].qsa.idx_pool;
            cd.idx_scale[s] = gpu.layers[il].qsa.idx_scale;
            cd.idx_ring[s] = gpu.layers[il].qsa.idx_ring;
            cd.idx_ring_sc[s] = gpu.layers[il].qsa.idx_ring_sc;
            cd.page_table[s] = gpu.page_table + size_t(s) * size_t(pages_per_layer);
            if (s > max_slot) max_slot = s;
        }
        cd.nlayers = max_slot + 1;
        return cd.nlayers > 0;
    }

    // ---- Phase 8E O2: elastic VMM KV cache + lendable hot-expert tail ----
    bool cold_ready() const {
        return cold != nullptr &&
               (cold_per_layer > 0 || (elastic_active && elastic_cold_cap > 0));
    }

    void elastic_bind_callbacks() {
        if (!elastic_active || !gpu.elastic) return;
        ElasticKvCallbacks cb;
        cb.slot_expert = [this](int l, int s) -> int {
            Qwen4LayerGpu& LG = gpu.layers[size_t(l)];
            if (gpu.is_gguf) {
                if (s < 0 || s >= int(LG.gguf_moe.hot_ids.size())) return -1;
                return LG.gguf_moe.hot_ids[size_t(s)];
            }
            if (s < 0 || s >= int(LG.hot_moe.expert_ids.size())) return -1;
            return LG.hot_moe.expert_ids[size_t(s)];
        };
        cb.on_evict = [this](int l, int s, int e, int cs, std::string& err) -> bool {
            return elastic_on_evict(l, s, e, cs, err);
        };
        cb.on_restore = [this](int l, int s, int e, std::string& err) -> bool {
            return elastic_on_restore(l, s, e, err);
        };
        cb.on_yield = [this](int l, int s, int e, std::string& err) -> bool {
            return elastic_on_yield(l, s, e, err);
        };
        gpu.elastic->set_callbacks(std::move(cb));
    }

    // B1: transient vision borrow drops a hot slot without touching the cold
    // pool (the slot is re-uploaded from base_hot_ids by elastic_on_restore
    // when release_vision_vram() ends the borrow). Only host slot maps are
    // cleared here; no KV pages and no kv_reset_epoch state change.
    bool elastic_on_yield(int l, int s, int e, std::string& err) {
        if (l < 0 || l >= Qwen4Config::kLayers || e < 0 || e >= 256) {
            err = "elastic_on_yield: invalid layer/expert";
            return false;
        }
        const size_t mi = size_t(l) * 256 + size_t(e);
        gpu.hot_slot_map_host[mi] = int16_t(-1);
        gpu.cold_slot_map_host[mi] = int16_t(-1);
        if (dyn_enabled) {
            dyn_hot_map[mi] = int16_t(-1);
            dyn_cold_map[mi] = int16_t(-1);
            if (s >= 0 && s < dyn_hot)
                dyn_hot_ids[size_t(l) * size_t(dyn_hot) + size_t(s)] = int16_t(-1);
        }
        elastic_maps_dirty = true;
        return true;
    }

    bool elastic_on_evict(int l, int s, int e, int cs, std::string& err) {
        if (cold_stride <= 0 || cs < 0 || cs >= cold_stride) {
            err = "elastic_on_evict: bad cold slot " + std::to_string(cs);
            return false;
        }
        const size_t mi = size_t(l) * 256 + size_t(e);
        const int pool = l * cold_stride + cs;
        if (gpu.is_gguf) {
            Qwen4LayerGpu& LG = gpu.layers[size_t(l)];
            const GgufMoeGpu& GM = LG.gguf_moe;
            if (elastic_lazy_cold) {
                err = "elastic_on_evict: GGUF lazy cold engine not activated yet";
                return false;
            }
            if (!gpu.cold_fp16 || !GM.cold_gate.raw_ptr || !GM.cold_up.raw_ptr ||
                !GM.cold_down.raw_ptr) {
                err = "elastic_on_evict: GGUF cold pool/raw pointers missing";
                return false;
            }
            uint16_t* dst = gpu.cold_fp16 + size_t(pool) * size_t(kFp16ExpertElems);
            cold_pack_expert_fp16(
                GM.gate_type, GM.up_type, GM.down_type,
                GM.cold_gate.raw_ptr + size_t(e) * size_t(GM.gate_stride),
                GM.cold_up.raw_ptr + size_t(e) * size_t(GM.up_stride),
                GM.cold_down.raw_ptr + size_t(e) * size_t(GM.down_stride), dst);
            if (pool < int(cold_experts.size()) && !cold_experts.empty())
                cold_experts[size_t(pool)] = cold_experts[0];
        } else {
            if (!gpu.cold_w || !gpu.cold_scales || !gpu.cold_rowsums) {
                err = "elastic_on_evict: EXL3 cold pool missing";
                return false;
            }
            const ExpertHost& ex =
                model.experts[size_t(model.layers[size_t(l)].expert_base) + size_t(e)];
            // W7B: repack the evicted expert into the shared INT8 cold pool
            // using the armed worker pool (24 independent output-tile chunks
            // across all workers) instead of a serial ~2.4 ms main-thread pack.
            // Falls back to the inline serial pack when workers are unarmed.
            if (cold_armed && cold) {
                ColdRepackJob job{&ex, pool};
                if (cold_engine_repack_async(cold, &job, 1)) cold_engine_repack_wait(cold);
            } else {
                cold_pack_expert_int8(
                    ex, gpu.cold_w + size_t(pool) * kInt8WeightBytesPerExpert,
                    gpu.cold_scales + size_t(pool) * size_t(kInt8MetaEntriesPerExpert),
                    gpu.cold_rowsums + size_t(pool) * size_t(kInt8MetaEntriesPerExpert));
            }
            if (pool < int(cold_experts.size())) cold_experts[size_t(pool)] = ex;
        }
        gpu.hot_slot_map_host[mi] = int16_t(-1);
        gpu.cold_slot_map_host[mi] = int16_t(cs);
        if (dyn_enabled) {
            dyn_hot_map[mi] = int16_t(-1);
            dyn_cold_map[mi] = int16_t(cs);
            dyn_hot_ids[size_t(l) * size_t(dyn_hot) + size_t(s)] = int16_t(-1);
            if (cs < dyn_cold)
                dyn_cold_owner[size_t(l) * size_t(dyn_cold) + size_t(cs)] = int16_t(e);
        }
        elastic_maps_dirty = true;
        // O8: a hot-expert eviction only changes which expert copy (VRAM hot or
        // host INT8 cold) computes future tokens. Already-computed KV pages are
        // untouched, so prefix anchors remain valid (kv_reset_epoch unchanged).
        return true;
    }

    bool elastic_on_restore(int l, int s, int base_e, std::string& err) {
        const size_t mi = size_t(l) * 256 + size_t(base_e);
        Qwen4LayerGpu& LG = gpu.layers[size_t(l)];
        try {
            if (gpu.is_gguf) {
                GgufMoeGpu& GM = LG.gguf_moe;
                if (!GM.cold_gate.raw_ptr || !GM.cold_up.raw_ptr || !GM.cold_down.raw_ptr) {
                    err = "elastic_on_restore: GGUF raw pointers missing";
                    return false;
                }
                auto cp = [&](void* dst, const void* src, size_t bytes) {
                    cudaError_t ce =
                        cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream);
                    if (ce != cudaSuccess)
                        throw std::runtime_error(cudaGetErrorString(ce));
                };
                cp(GM.gate + size_t(s) * size_t(GM.gate_stride),
                   GM.cold_gate.raw_ptr + size_t(base_e) * size_t(GM.gate_stride),
                   size_t(GM.gate_stride));
                cp(GM.up + size_t(s) * size_t(GM.up_stride),
                   GM.cold_up.raw_ptr + size_t(base_e) * size_t(GM.up_stride),
                   size_t(GM.up_stride));
                cp(GM.down + size_t(s) * size_t(GM.down_stride),
                   GM.cold_down.raw_ptr + size_t(base_e) * size_t(GM.down_stride),
                   size_t(GM.down_stride));
                if (s < int(GM.hot_ids.size())) GM.hot_ids[size_t(s)] = base_e;
                // Phase 8B+8E: the slot was populated with raw GGUF blocks; if
                // the layer's hot arena is L32-repacked (O1), re-apply the
                // in-place repack on this stream before the slot is read.
                moe_gguf_repack_slot_launch(GM, s, stream);
            } else {
                GpuMoeWeights& w = LG.hot_moe;
                const ExpertHost& ex =
                    model.experts[size_t(model.layers[size_t(l)].expert_base) + size_t(base_e)];
                auto cp = [&](void* dst, const void* src, size_t bytes) {
                    cudaError_t ce =
                        cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream);
                    if (ce != cudaSuccess)
                        throw std::runtime_error(cudaGetErrorString(ce));
                };
                cp(w.gate_trellis + size_t(s) * 131072, ex.gate.trellis, 524288);
                cp(w.up_trellis + size_t(s) * 131072, ex.up.trellis, 524288);
                cp(w.down_trellis + size_t(s) * 131072, ex.down.trellis, 524288);
                cp(w.gate_suh + size_t(s) * 2048, ex.gate.suh, 4096);
                cp(w.gate_svh + size_t(s) * 512, ex.gate.svh, 1024);
                cp(w.up_suh + size_t(s) * 2048, ex.up.suh, 4096);
                cp(w.up_svh + size_t(s) * 512, ex.up.svh, 1024);
                cp(w.down_suh + size_t(s) * 512, ex.down.suh, 1024);
                cp(w.down_svh + size_t(s) * 2048, ex.down.svh, 4096);
                if (s < int(w.expert_ids.size())) w.expert_ids[size_t(s)] = base_e;
                if (dyn_enabled) {
                    dyn_hot_ids[size_t(l) * size_t(dyn_hot) + size_t(s)] = int16_t(base_e);
                    dyn_hot_map[mi] = int16_t(s);
                    dyn_cold_map[mi] = int16_t(-1);
                }
            }
        } catch (const std::exception& ex) {
            err = ex.what();
            return false;
        }
        gpu.hot_slot_map_host[mi] = int16_t(s);
        gpu.cold_slot_map_host[mi] = int16_t(-1);
        elastic_maps_dirty = true;
        return true;
    }

    void flush_elastic_maps() {
        if (!elastic_maps_dirty || !gpu.hot_slot_map || !gpu.cold_slot_map) return;
        const size_t map_bytes = size_t(Qwen4Config::kLayers) * 256 * sizeof(int16_t);
        cudaError_t e1 = cudaMemcpyAsync(gpu.hot_slot_map, gpu.hot_slot_map_host.data(),
                                         map_bytes, cudaMemcpyHostToDevice, stream);
        cudaError_t e2 = cudaMemcpyAsync(gpu.cold_slot_map, gpu.cold_slot_map_host.data(),
                                         map_bytes, cudaMemcpyHostToDevice, stream);
        if (e1 != cudaSuccess || e2 != cudaSuccess)
            throw std::runtime_error("elastic: slot map H2D copy failed");
        elastic_maps_dirty = false;
    }

    // ---- Phase 12C: transient VRAM borrow around vision encode ----
    bool ensure_vision_vram_impl(uint64_t needed_vision_bytes, std::string& err) {
        try {
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
                err = "vision vram: cudaMemGetInfo failed";
                return false;
            }
            const uint64_t need = needed_vision_bytes + (64ull << 20);
            if (uint64_t(free_b) >= need) {
                vision_borrow_active = false;
                vision_yielded_chunks = 0;
                err.clear();
                return true;
            }
            if (!elastic_active || !gpu.elastic) {
                err = "vision vram: free " + std::to_string(free_b >> 20) + " MiB < need " +
                      std::to_string(need >> 20) + " MiB (no elastic VRAM pool)";
                return false;
            }
            // B1: borrow lendable hot-expert chunks FIRST, without reclaiming
            // grown KV pages and without bumping kv_reset_epoch. The LLM is
            // idle during the vision encode and release_vision_vram() (also
            // runs if encode fails) immediately re-uploads every yielded base
            // hot expert before any LLM token runs, so anchored KV prefixes
            // survive new-image requests at long context.
            if (vision_yielded_chunks != 0 || gpu.elastic->has_yielded()) {
                std::string re;
                if (!gpu.elastic->restore_yielded(re)) {
                    err = "vision vram: stale borrow restore failed: " + re;
                    return false;
                }
                vision_yielded_chunks = 0;
                vision_borrow_active = false;
                flush_elastic_maps();
            }
            ENG_CUDA_TRY(cudaStreamSynchronize(stream));
            if (dyn_enabled) {
                dyn_wait_decode();
                if (dyn_stream) ENG_CUDA_TRY(cudaStreamSynchronize(dyn_stream));
                ENG_CUDA_TRY(cudaStreamSynchronize(stream));
            }
            std::string yield_err;
            {
                int released = 0;
                std::string ye;
                // min_hot=0: the borrow is fully restored right after encode,
                // so even the whole hot tail can be lent temporarily.
                const bool ok = gpu.elastic->yield_vram_until(need, released, ye, 0);
                vision_yielded_chunks += released;
                if (released > 0) {
                    flush_elastic_maps();
                    elastic_log("vision-yield");
                }
                if (ok) {
                    flush_elastic_maps();
                    vision_borrow_active = true;
                    err.clear();
                    return true;
                }
                // Roll back the partial borrow before any last-resort reclaim.
                if (gpu.elastic->has_yielded()) {
                    std::string re;
                    if (!gpu.elastic->restore_yielded(re)) {
                        err = "vision vram: yield rollback restore failed: " + re;
                        return false;
                    }
                    if (released > 0) elastic_log("vision-restore");
                    flush_elastic_maps();
                }
                vision_yielded_chunks = 0;
                yield_err = ye;
                cudaMemGetInfo(&free_b, &total_b);
            }
            // 2) Absolute last resort: even yielding every lendable hot expert
            //    could not cover the vision peak. Reclaim grown KV chunks (the
            //    only vision path that unmaps anchored KV pages and bumps the
            //    epoch), then borrow again if reclaim alone was not enough.
            if (!gpu.elastic->needs_reclaim()) {
                err = "vision vram: free " + std::to_string(free_b >> 20) + " MiB, need " +
                      std::to_string(need >> 20) + " MiB (" + yield_err + ")";
                return false;
            }
            ENG_CUDA_TRY(cudaStreamSynchronize(stream));
            if (dyn_enabled) {
                dyn_wait_decode();
                if (dyn_stream) ENG_CUDA_TRY(cudaStreamSynchronize(dyn_stream));
                ENG_CUDA_TRY(cudaStreamSynchronize(stream));
            }
            std::string ee;
            if (!gpu.elastic->reclaim(ee))
                throw std::runtime_error("vision elastic reclaim: " + ee);
            ++kv_reset_epoch;  // KV mapping reclaimed (prefix pages gone)
            elastic_log("vision-reclaim");
            flush_elastic_maps();
            if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
                err = "vision vram: cudaMemGetInfo failed after reclaim";
                return false;
            }
            if (uint64_t(free_b) < need) {
                if (dyn_enabled) dyn_wait_decode();
                int released = 0;
                std::string ye;
                const bool ok = gpu.elastic->yield_vram_until(need, released, ye, 0);
                vision_yielded_chunks += released;
                if (released > 0) elastic_log("vision-yield");
                if (!ok) {
                    if (gpu.elastic->has_yielded()) {
                        std::string re;
                        if (!gpu.elastic->restore_yielded(re))
                            ye += "; rollback restore failed: " + re;
                        if (released > 0) elastic_log("vision-restore");
                    }
                    vision_yielded_chunks = 0;
                    flush_elastic_maps();
                    err = "vision vram: free " + std::to_string(free_b >> 20) + " MiB, need " +
                          std::to_string(need >> 20) + " MiB (" + ye + ")";
                    return false;
                }
                flush_elastic_maps();
            }
            vision_borrow_active = true;
            err.clear();
            return true;
        } catch (const std::exception& ex) {
            err = ex.what();
            return false;
        }
    }

    bool release_vision_vram_impl(std::string& err) {
        try {
            if (gpu.elastic && (vision_yielded_chunks > 0 || gpu.elastic->has_yielded())) {
                ENG_CUDA_TRY(cudaStreamSynchronize(stream));
                std::string re;
                if (!gpu.elastic->restore_yielded(re)) {
                    err = "vision restore: " + re;
                    return false;
                }
                vision_yielded_chunks = 0;
                // Only the borrowed hot-expert slots are restored here; KV
                // pages were never touched, so prefix anchors stay valid.
                elastic_log("vision-restore");
                flush_elastic_maps();
            }
            vision_borrow_active = false;
            err.clear();
            return true;
        } catch (const std::exception& ex) {
            err = ex.what();
            return false;
        }
    }

    void elastic_log(const char* what) {
        if (!gpu.elastic) return;
        const ElasticKvStats& st = gpu.elastic->stats();
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        std::printf("[elastic_kv] %s mapped_tokens=%d kv_chunks=%d/%d fresh=%llu released=%llu "
                    "lent=%llu returned=%llu evicted=%llu reclaimed=%llu hot_floor=%d "
                    "cold_cap=%d free=%.1fMiB\n",
                    what, gpu.elastic->mapped_tokens(), int(st.kv_mapped_chunks),
                    int(st.kv_full_chunks), (unsigned long long)st.fresh_chunks_created,
                    (unsigned long long)st.fresh_chunks_released,
                    (unsigned long long)st.chunks_lent_from_experts,
                    (unsigned long long)st.chunks_returned_to_experts,
                    (unsigned long long)st.evicted_slots,
                    (unsigned long long)st.reclaimed_slots, elastic_hot_floor, elastic_cold_cap,
                    double(free_b) / 1048576.0);
        std::fflush(stdout);
    }

    bool activate_lazy_cold(std::string& err) {
        if (!elastic_lazy_cold) return true;
        const int n_slots = Qwen4Config::kLayers * cold_stride;
        if (n_slots <= 0 || !gpu.cold_fp16) {
            err = "elastic lazy cold: GGUF FP16 pool not ready";
            return false;
        }
        if (!cold_engine_init_pool_fp16_ext(cold, cold_experts.data(), n_slots, nullptr,
                                            nullptr, nullptr, false, gpu.cold_fp16, n_slots, 0,
                                            err)) {
            err = "elastic lazy cold: cold_engine_init_pool_fp16_ext: " + err;
            return false;
        }
        cold_engine_arm(cold);
        cold_armed = true;
        elastic_lazy_cold = false;
        // L9/O8: the cold-ready transition does NOT invalidate existing prefix
        // anchors. KV pages already mapped are untouched, evictions only move
        // hot expert copies to the host cold pool, and every anchor captured
        // before the transition sits on the 2048-token grid (a multiple of the
        // 1024 cold chunk size), so restore remains exact. Keeping
        // kv_reset_epoch unchanged preserves anchors captured earlier in a
        // long prefill that lazily crossed the eviction ceiling.
        if (opts.cuda_graph && info.cuda_graph_enabled) {
            // Preserve in-flight prefill tap capture flags across recapture.
            const bool s_taps = cap_taps, s_active = cap_active;
            const int s_mode = cap_tap_mode;
            float* s_buf = cap_tap_buf;
            float* s_rb = gdn_rb_token_save;
            const int s_rbT = gdn_rb_save_T;
            const auto tg0 = Clock::now();
            std::string gerr;
            const bool ok = capture_graphs(gerr);
            cap_taps = s_taps;
            cap_active = s_active;
            cap_tap_mode = s_mode;
            cap_tap_buf = s_buf;
            gdn_rb_token_save = s_rb;
            gdn_rb_save_T = s_rbT;
            if (!ok) {
                err = "elastic lazy cold: CUDA graph recapture failed: " + gerr;
                return false;
            }
            const double ms = secs_since(tg0) * 1000.0;
            info.graph_capture_ms += ms;
            std::printf("[elastic_kv] lazy cold activated: FP16 cold engine + CUDA graphs recaptured (+%.2f ms)\n",
                        ms);
        } else {
            std::printf("[elastic_kv] lazy cold activated: FP16 cold engine ready\n");
        }
        std::fflush(stdout);
        return true;
    }

    bool ensure_elastic_kv(int64_t needed_in, std::string& err) {
        if (!elastic_active || !gpu.elastic) return true;
        if (needed_in <= 0) return true;
        if (needed_in > int64_t(plan.ctx_tokens)) {
            err = "elastic KV: sequence (" + std::to_string(needed_in) +
                  ") exceeds max-seq-len (" + std::to_string(plan.ctx_tokens) + ")";
            return false;
        }
        const int needed = int(needed_in);
        if (!gpu.elastic->needs_mapping(needed)) return true;
        // Drain prior GPU work before unmapping / re-mapping device VA.
        stream_sync_sleep(stream);
        if (rollback_stream) ENG_CUDA_TRY(cudaStreamSynchronize(rollback_stream));
        if (dyn_enabled) {
            dyn_wait_decode();
            if (dyn_stream) ENG_CUDA_TRY(cudaStreamSynchronize(dyn_stream));
            ENG_CUDA_TRY(cudaStreamSynchronize(stream));
        }
        const int prev_tokens = gpu.elastic->mapped_tokens();
        const uint64_t prev_evicted = gpu.elastic->stats().evicted_slots;
        // Phase 13I/L4 full-T pool-score cache is transient scratch: if it
        // would force hot-expert eviction to back fresh KV chunks, release it
        // FIRST so growth does not steal the elastic headroom reserve (and so
        // releasing it can avoid an unnecessary lazy-cold activation).
        {
            const int miss = gpu.elastic->chunks_to_map(needed);
            if (miss > 0) {
                size_t fb = 0, tb = 0;
                if (cudaMemGetInfo(&fb, &tb) == cudaSuccess &&
                    uint64_t(fb) < gpu.elastic->headroom_bytes() +
                                       uint64_t(miss) * kElasticKvChunkBytes)
                    qsa_prefill_cache_release();
            }
        }
        // GGUF cold==0 -> cold>0: activate the FP16 cold engine + recapture
        // cold-capable graphs only when this growth step will need evictions.
        if (elastic_lazy_cold) {
            const int miss = gpu.elastic->chunks_to_map(needed);
            if (miss > 0) {
                size_t fb = 0, tb = 0;
                if (cudaMemGetInfo(&fb, &tb) == cudaSuccess &&
                    uint64_t(fb) < gpu.elastic->headroom_bytes() +
                                       uint64_t(miss) * kElasticKvChunkBytes) {
                    if (!activate_lazy_cold(err)) return false;
                }
            }
        }
        if (!gpu.elastic->ensure_tokens(needed, err)) {
            if (elastic_lazy_cold) {
                if (!activate_lazy_cold(err)) return false;
                if (!gpu.elastic->ensure_tokens(needed, err)) return false;
            } else {
                return false;
            }
        }
        flush_elastic_maps();
        const int now_tokens = gpu.elastic->mapped_tokens();
        const bool evicted_now = gpu.elastic->stats().evicted_slots != prev_evicted;
        // Fresh-chunk KV growth only maps new high pages, lazy-cold activation
        // only prepares the host cold engine/graphs (chunk grid 1024 keeps
        // 2048-grid anchors aligned), and hot-expert evictions only move an
        // expert to the host cold pool (elastic_on_evict); none of these touch
        // prefix KV pages or bump kv_reset_epoch. Only KV reclaim
        // (reset_sequence / last-resort vision-reclaim) and KV zeroing bump it.
        const bool reached_full = (now_tokens == plan.ctx_tokens);
        const bool milestone = (now_tokens >= elastic_last_log_tokens + 32768) ||
                               (reached_full && elastic_last_log_tokens < now_tokens);
        if (evicted_now || milestone) {
            elastic_log("grow");
            elastic_last_log_tokens = now_tokens;
            elastic_last_log_evicted = gpu.elastic->stats().evicted_slots;
        }
        return true;
    }

    // P0/L9 anchor-safe pre-map: pre-map elastic KV for the prompt (+ 2048
    // headroom when it fits) BEFORE the first prefill chunk runs, but stop at
    // the fresh-chunk no-eviction ceiling that also preserves the elastic
    // headroom and the QSA prefill pool-score cache budget (128 MiB + 66 MiB
    // alloc slack). Upfront 256K mapping previously forced hundreds of hot
    // experts to be evicted and FP16-packed before token 0 (+17 s TTFT, higher
    // cold-route CPU load). Tail chunks now grow lazily without touching
    // existing KV pages or invalidating anchors (kv_reset_epoch unchanged).
    bool pre_map_kv_for_prefill(int prompt_tokens, std::string& err) {
        if (!elastic_active || !gpu.elastic) {
            err.clear();
            return true;
        }
        if (prompt_tokens <= 0) {
            err.clear();
            return true;
        }
        int want = prompt_tokens;
        const int64_t head = int64_t(prompt_tokens) + 2048;
        if (head >= plan.ctx_tokens) {
            want = plan.ctx_tokens;
        } else {
            want = int(head);
        }
        if (want < prompt_tokens) want = prompt_tokens;
        {
            size_t fb = 0, tb = 0;
            if (cudaMemGetInfo(&fb, &tb) == cudaSuccess) {
                // The QSA prefill pool-score cache is allocated opportunistically
                // (with its own free-VRAM margin check) and never allowed to
                // starve KV growth, so the no-eviction ceiling only reserves the
                // allocator's own headroom. When the prompt itself fits without
                // evictions, cap pre_map at the ceiling so no hot expert is
                // evicted for speculative +2048 headroom; when the prompt does
                // not fit, map the full want upfront (evictions are unavoidable
                // and doing them once here avoids per-chunk growth stalls).
                const uint64_t reserve = gpu.elastic->headroom_bytes();
                const int ceil_tok =
                    gpu.elastic->fresh_token_ceiling(int64_t(fb), reserve, want);
                if (ceil_tok >= prompt_tokens) {
                    if (ceil_tok < want) want = ceil_tok;
                } else {
                    // Prompt itself cannot fit without evictions: activate the
                    // lazy cold engine + graph recapture NOW while VRAM is
                    // still free (graph recapture OOMed after growing KV), then
                    // map only the fresh (non-evicting) ceiling upfront and let
                    // tail chunks grow lazily. That spreads hot-expert
                    // eviction/FP16-pack across chunks instead of a synchronous
                    // multi-hundred-slot burst before token 0 (which spiked CPU
                    // temperature and TTFT at 256K).
                    if (elastic_lazy_cold) {
                        std::string ce;
                        if (!activate_lazy_cold(ce)) {
                            err = ce;
                            return false;
                        }
                    }
                    want = ceil_tok > 0 ? ceil_tok : 0;
                }
            }
        }
        if (want > 0 && !ensure_elastic_kv(want, err)) {
            if (want != prompt_tokens) {
                std::string e2;
                if (ensure_elastic_kv(prompt_tokens, e2)) {
                    err.clear();
                    return true;
                }
            }
            return false;
        }
        err.clear();
        return true;
    }

    // Host-side per-batch preparation: embed decode + n-gram hash/gather.

    // Phase 8E O2 + O7 combined: ensure elastic KV backing for a prefill slice
    // and cap the chunk to <=kColdMaxTokens (2048) once a cold engine is
    // active (the mapped FP16/INT8 cold doorbell + cold-engine token scratch
    // cover 2048 tokens / 16384 routes).
    bool elastic_prefill_clamp(int off, int& T, int tail_extra, std::string& err) {
        if (!elastic_active || !gpu.elastic) {
            if (cold_ready() && T > kColdMaxTokens) T = kColdMaxTokens;
            return true;
        }
        int need_T = T;
        if (cold_ready() && need_T > kColdMaxTokens) need_T = kColdMaxTokens;
        int64_t need = int64_t(off) + int64_t(need_T);
        // W7B: on the final prefill chunk also ensure the KV capacity for the
        // whole decode window so no hot-expert eviction/cold-pack stalls occur
        // inside the decode loop (the needed mapping is identical, just done
        // before decode starts).
        if (tail_extra > 0) {
            need += int64_t(tail_extra);
            if (need > int64_t(plan.ctx_tokens)) need = plan.ctx_tokens;
        }
        if (!ensure_elastic_kv(need, err)) return false;
        if (cold_ready() && T > kColdMaxTokens) T = kColdMaxTokens;
        return true;
    }

    // Host-side per-batch preparation: embed decode + n-gram hash/gather.
    bool prepare_batch_host(const uint32_t* toks, int T, int pos, bool prof_this,
                            std::string& err) {
        try {
            if (dyn_enabled) dyn_wait_decode();
            const int max_t = pf_max_M > 16 ? pf_max_M : 16;
            if (T < 1 || T > max_t)
                throw std::runtime_error("prepare_batch_host: T out of range");
            for (int t = 0; t < T; ++t) {
                if (toks[t] >= uint32_t(Qwen4Config::kVocab))
                    throw std::runtime_error("token id out of range");
            }
            if (elastic_active && !ensure_elastic_kv(int64_t(pos) + int64_t(T), err))
                return false;
            p_pos[0] = pos;
            const auto te0 = Clock::now();
            if (mm_cur == nullptr) {
                for (int t = 0; t < T; ++t) {
                    const uint32_t tok = toks[t];
                    embed_decode_row(model.embed, int(tok), emb_tmp.data());
                    float* dst = p_res_in + size_t(t) * 8192;
                    for (int s = 0; s < 4; ++s)
                        std::memcpy(dst + size_t(s) * 2048, emb_tmp.data(), 2048 * sizeof(float));
                }
            } else {
                const MultimodalInput& mm = *mm_cur;
                for (int t = 0; t < T; ++t) {
                    const int g = pos + t;
                    const float* erow = nullptr;
                    for (const MmImageSpan& sp : mm.images) {
                        if (g >= sp.token_start && g < sp.token_start + sp.n_tokens) {
                            erow = sp.embd.data() + size_t(g - sp.token_start) * 2048;
                            break;
                        }
                    }
                    if (!erow) {
                        embed_decode_row(model.embed, int(toks[t]), emb_tmp.data());
                        erow = emb_tmp.data();
                    }
                    float* dst = p_res_in + size_t(t) * 8192;
                    for (int s = 0; s < 4; ++s)
                        std::memcpy(dst + size_t(s) * 2048, erow, 2048 * sizeof(float));
                }
            }
            if (prof_this) prof_add_host(F_EMBED, secs_since(te0) * 1000.0);
            const auto tp0 = Clock::now();
            if (!ple_gather_z_host(pc, reinterpret_cast<const int*>(toks), T, pos,
                                   p_ple_z, T, err))
                return false;
            if (prof_this) prof_add_host(F_PLE, secs_since(tp0) * 1000.0);
            return true;
        } catch (const std::exception& ex) {
            err = ex.what();
            return false;
        }
    }

    // Runs the 40 GPU layers for T tokens; PLE prepare + embed happened on host.
    bool forward_layers(const uint32_t* toks, int T, int pos, bool prof_this,
                        std::string& err) {
        if (int64_t(pos) != pc.seq_len) {
            err = "forward_layers: PLE pos mismatch";
            return false;
        }
        if (prof_this) prof_reset_unit();
        if (!prepare_batch_host(toks, T, pos, prof_this, err)) return false;
        if (T > 16) {
            if (pf_max_M < T) {
                err = "forward_layers: T exceeds prefill scratch capacity";
                return false;
            }
            last_forward_prefill = true;
            if (!launch_forward_gpu_prefill(T, pos, prof_this, err)) return false;
        } else {
            if (last_forward_prefill) {
                gpu_moe_zero_decode_sentinels(moe_ctx, stream);
                last_forward_prefill = false;
            }
            if (!launch_forward_gpu(T, pos, -1, prof_this, err)) return false;
        }
        cur_pos = int64_t(pos) + T;
        return true;
    }

    bool moe_layer(int il, int T, bool prof_this, std::string& err) {
        try {
            Qwen4LayerGpu& LG = gpu.layers[il];
            const int16_t* hot_map = gpu.hot_slot_map + size_t(il) * 256;
            const int16_t* cold_map = gpu.cold_slot_map + size_t(il) * 256;
            int cold_mode = (opts.hybrid_mode == "direct") ? kColdModeDirectSingle
                                                           : kColdModeInt8VnniSplit;
            if (gpu.is_gguf)
                cold_mode = cold_ready() ? kColdModeFp16Split : kColdModeInt8VnniSplit;
            // Wave 7B: the FP16 x_host transfer is applied to the prefill
            // INT8 cold modes only (kColdModeInt8Vnni). Decode cold jobs use
            // the split-subtask path where x_host PCIe traffic is tiny
            // (~0.2 ms/round) and the FP32 path preserves the locked decode
            // acceptance trajectory.
            // No cold experts resident => skip cold doorbell launch/wait.
            ColdDoorbell* cold_db = cold_ready() ? cold_engine_doorbell_dev(cold) : nullptr;
            const float* cold_partial =
                cold_ready() ? cold_engine_partial_dev(cold) : nullptr;
            const int bskip = q4_bench_skip_mask();
            const bool fuse_combine = (cold_per_layer == 0 && cold == nullptr &&
                                       LG.shared.gate.quant == Q8 && LG.shared.up.quant == Q8 &&
                                       LG.shared.down.quant == Q8);
            const bool aux_shared = fuse_combine && aux_stream != nullptr && il >= 0 &&
                                    il < 40 && !(bskip & 128);
            if (aux_shared) {
                ENG_CUDA_TRY(cudaEventRecord(ev_aux_fork[il], stream));
                ENG_CUDA_TRY(cudaStreamWaitEvent(aux_stream, ev_aux_fork[il], 0));
                shared_expert_fused_combine_gate_up_launch(LG.shared, d_mixed, rss, dense, T,
                                                            aux_stream);
                ENG_CUDA_TRY(cudaEventRecord(ev_aux_join[il], aux_stream));
            }
            if (prof_this) prof_begin(F_ROUTER_SHARED);
            int16_t* route_ids_out =
                dyn_enabled ? (dyn_route_ids_dev + size_t(il) * 128) : nullptr;
            // P7C-5A: split router linear from top-8 and fuse top-8 into the
            // MoE bucketize kernel (one CTA computes top-8 for all T tokens
            // then runs the unchanged bucketize body; bit-identical outputs).
            if (!(bskip & 32)) router_linear_launch(LG.router, d_mixed, T, rss, stream);
            if (!(bskip & 64))
                gpu_moe_build_schedule_router_launch(
                    moe_ctx, rss.router_gate_out, 257, hot_map, cold_map, rss.top_weights,
                    rss.route_hot_slot, rss.route_cold_slot, rss.top_ids, route_ids_out,
                    d_mixed, T, il, LG.cold_base, cold_db, cold_mode, stream, d_partial_fp16);
            const GpuMoeColdView cv = gpu_moe_cold_view(moe_ctx);
            // P7C-5A cold==0 path: fold the 8-route combine + shared-expert
            // add into the shared Q8 down epilogue (no moe.combine_add node).
            if (!fuse_combine) {
                if (!(bskip & 128)) {
                    subprof_begin("rs.shared.total", stream);
                    shared_expert_fused_launch(LG.shared, d_mixed, rss, dense, T, stream);
                    subprof_end("rs.shared.total", stream);
                }
            }
            if (prof_this) prof_end();

            if (prof_this) prof_begin(F_MOE);
            moe_ctx.w = LG.hot_moe;
            if (!(bskip & 256)) {
                if (gpu.is_gguf) {
                    moe_gguf_launch_decode(moe_ctx, LG.gguf_moe, d_mixed, T, stream);
                } else {
                    gpu_moe_launch_compute_dev(moe_ctx, d_mixed, T, stream);
                }
            }
            if (fuse_combine) {
                if (!(bskip & 128)) {
                    if (aux_shared) {
                        ENG_CUDA_TRY(cudaStreamWaitEvent(stream, ev_aux_join[il], 0));
                        shared_expert_fused_combine_down_launch(
                            LG.shared, rss, dense, T, gpu_moe_partial_dev(moe_ctx), d_block,
                            stream);
                    } else {
                        subprof_begin("rs.shared.total", stream);
                        shared_expert_fused_combine_launch(
                            LG.shared, d_mixed, rss, dense, T, gpu_moe_partial_dev(moe_ctx),
                            d_block, stream);
                        subprof_end("rs.shared.total", stream);
                    }
                }
            } else if (!(bskip & 512)) {
                // Fused cold wait + combine + shared-expert add (no separate
                // wait / add_vec kernels; n_cold == 0 skips mapped memory).
                gpu_moe_combine_add_wait_launch(
                    gpu_moe_partial_dev(moe_ctx), cold_partial,
                    gpu_moe_host_mask_dev(moe_ctx), rss.sh_gated, cold_db, cv.n_cold,
                    cold_mode, T, d_block, stream, 0, d_partial_fp16);
            }
            if (prof_this) prof_end();
            return true;
        } catch (const std::exception& ex) {
            err = ex.what();
            return false;
        }
    }

    void head_mix_combine(int T) {
        // Fuses Layer-39 MLP merge (d_block * hc_mlp[39].inj) into the head mixer.
        hc_gpu_mix_combine_launch(hc_head, d_res, d_block, hc_mlp[Qwen4Config::kLayers - 1].inj,
                                  T, d_mixed, stream);
    }

    void capture_mtp_residual(int T, bool prefill_path) {
        if (!use_mtp || d_mtp_tgt_res == nullptr) return;
        const float* inj = prefill_path ? hc_pf.inj : hc_scratch.inj;
        capture_mtp_residual_kernel<<<T, 256, 0, stream>>>(d_res, d_block, inj, T,
                                                           d_mtp_tgt_res);
    }

    bool launch_mtp_tree_graph(int T, int start, std::string& err) {
        const bool hi = (((start + T) >> 2) > (Qwen4Config::kIndexerBudget / 4));
        cudaGraphExec_t g = nullptr;
        if (T == 2) g = hi ? graph_t2_tree_hi : graph_t2_tree_lo;
        else if (T == 3) g = hi ? graph_t3_tree_hi : graph_t3_tree_lo;
        else if (T == 4) g = hi ? graph_t4_tree_hi : graph_t4_tree_lo;
        if (!g) {
            err = "MTP tree CUDA graph not captured for T=" + std::to_string(T);
            return false;
        }
        ENG_CUDA_TRY(cudaGraphLaunch(g, stream));
        return true;
    }

    // Capture P2d full graphs: memcpy(pos,res,ple_z) + 40 layers (GPU PLE) +
    // head mixer (fused last MLP merge) + lm_head + argmax. Lo/hi variants fix
    // QSA indexer pool scoring off/on.
    bool capture_graphs(std::string& err) {
        auto clear_spec_flags = [&]() {
            cap_taps = false;
            cap_active = false;
            gdn_rb_token_save = nullptr;
            gdn_rb_save_T = 0;
        };
        try {
            ENG_CUDA_TRY(cudaStreamSynchronize(stream));
            // Graphs are always captured with the exact text decode instantiation
            // (M-RoPE=false, per-request scalar offset read from device memory at
            // replay), even when a lazy-cold recapture fires during a multimodal
            // prefill with qctx.mrope_pos3 active.
            const int32_t* saved_mrope_pos3 = qctx.mrope_pos3;
            qctx.mrope_pos3 = nullptr;
            struct MropeCaptureGuard {
                const int32_t** slot;
                const int32_t* saved;
                ~MropeCaptureGuard() { *slot = saved; }
            } mrope_guard{&qctx.mrope_pos3, saved_mrope_pos3};
            if (use_mtp) {
                clear_spec_flags();
                auto cap_mtp = [&](cudaGraphExec_t& out, int TT, int qsa_mode) {
                    cudaGraph_t g = nullptr;
                    std::string e2;
                    try {
                        ENG_CUDA_TRY(cudaStreamBeginCapture(stream,
                                                            cudaStreamCaptureModeThreadLocal));
                        if (!launch_forward_gpu_tree(TT, 0, qsa_mode, false, e2))
                            throw std::runtime_error("MTP graph capture forward: " + e2);
                        head_mix_combine(TT);
                        lm_head_forward_argmax_launch(gpu.lm_head, d_mixed, TT, lhc, lhc.argmax, stream);
                        ENG_CUDA_TRY(cudaStreamEndCapture(stream, &g));
                        ENG_CUDA_TRY(cudaGraphInstantiate(&out, g, 0));
                        ENG_CUDA_TRY(cudaGraphDestroy(g));
                    } catch (...) {
                        cudaStreamCaptureStatus cst = cudaStreamCaptureStatusNone;
                        if (cudaStreamIsCapturing(stream, &cst) == cudaSuccess &&
                            cst != cudaStreamCaptureStatusNone) {
                            cudaGraph_t tmp = nullptr;
                            if (cudaStreamEndCapture(stream, &tmp) == cudaSuccess && tmp)
                                cudaGraphDestroy(tmp);
                        } else if (g) {
                            cudaGraphDestroy(g);
                        }
                        throw;
                    }
                };
                for (int TT = 2; TT <= opts.mtp_steps + 1; ++TT) {
                    cudaGraphExec_t& lo = (TT == 2) ? graph_t2_tree_lo
                                        : (TT == 3) ? graph_t3_tree_lo
                                                    : graph_t4_tree_lo;
                    cudaGraphExec_t& hi = (TT == 2) ? graph_t2_tree_hi
                                        : (TT == 3) ? graph_t3_tree_hi
                                                    : graph_t4_tree_hi;
                    cap_mtp(lo, TT, 0);
                    cap_mtp(hi, TT, 1);
                }
                return true;
            }
            auto cap_one = [&](cudaGraphExec_t& out, int T, int qsa_mode) {
                cudaGraph_t g = nullptr;
                std::string e2;
                ENG_CUDA_TRY(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                if (!launch_forward_gpu(T, 0, qsa_mode, false, e2))
                    throw std::runtime_error("graph capture forward: " + e2);
                head_mix_combine(T);
                lm_head_forward_argmax_launch(gpu.lm_head, d_mixed, T, lhc, lhc.argmax, stream);
                ENG_CUDA_TRY(cudaStreamEndCapture(stream, &g));
                ENG_CUDA_TRY(cudaGraphInstantiate(&out, g, 0));
                ENG_CUDA_TRY(cudaGraphDestroy(g));
            };
            // P5K-2A VRAM: the T=1 decode graphs are only used by the
            // non-speculative decode loop; with a drafter the tree/spec verify
            // graphs cover T=1. Skipping them saves 2 graphs (~10-16 MiB).
            if (!spec_enabled) {
                cap_one(graph_t1_lo, 1, 0);
                cap_one(graph_t1_hi, 1, 1);
                cap_one(graph_t8_lo, 8, 0);
                cap_one(graph_t8_hi, 8, 1);
            }
            if (spec_enabled) {
                if (!tree_pipeline) {
                    auto cap_spec = [&](cudaGraphExec_t& out, int qsa_mode) {
                    cudaGraph_t g = nullptr;
                    std::string e2;
                    cap_taps = true;
                    cap_active = true;
                    cap_tap_mode = opts.tap_mode;
                    cap_tap_buf = df.tap_buf;
                    gdn_rb_token_save = gdn_rb.token_save;
                    gdn_rb_save_T = gdn_rb.max_save_T;
                    try {
                        ENG_CUDA_TRY(
                            cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                        if (!launch_forward_gpu(8, 0, qsa_mode, false, e2))
                            throw std::runtime_error("spec graph capture forward: " + e2);
                        head_mix_combine(8);
                        lm_head_forward_argmax_launch(gpu.lm_head, d_mixed, 8, lhc, lhc.argmax, stream);
                        ENG_CUDA_TRY(cudaStreamEndCapture(stream, &g));
                        ENG_CUDA_TRY(cudaGraphInstantiate(&out, g, 0));
                        ENG_CUDA_TRY(cudaGraphDestroy(g));
                    } catch (...) {
                        clear_spec_flags();
                        cudaStreamCaptureStatus cst = cudaStreamCaptureStatusNone;
                        if (cudaStreamIsCapturing(stream, &cst) == cudaSuccess &&
                            cst != cudaStreamCaptureStatusNone) {
                            cudaGraph_t tmp = nullptr;
                            if (cudaStreamEndCapture(stream, &tmp) == cudaSuccess && tmp)
                                cudaGraphDestroy(tmp);
                        } else if (g) {
                            cudaGraphDestroy(g);
                        }
                        throw;
                    }
                    clear_spec_flags();
                };
                cap_spec(graph_t8_spec_lo, 0);
                cap_spec(graph_t8_spec_hi, 1);
                }
                // Draft pass: warm modules once, then capture forward+hidden_proj
                // and the fused lm_head selector as separate graphs (start pos
                // comes from device memory d_draft_start on replay).
                {
                    int32_t z = 0;
                    ENG_CUDA_TRY(cudaMemcpyAsync(d_draft_start, &z, sizeof(int32_t),
                                                 cudaMemcpyHostToDevice, stream));
                    dflash2_forward_launch(df, 0, nullptr, 0, false, stream, d_draft_start);
                    dflash2_hidden_proj_launch(df, dflash2::kDraft, stream);
                    lm_head_topk16_fused_launch(gpu.lm_head, df.draft_hidden, dflash2::kDraft,
                                                lhc, d_topk_ids, d_topk_vals, stream);
                    ENG_CUDA_TRY(cudaStreamSynchronize(stream));
                    cudaGraph_t g = nullptr;
                    ENG_CUDA_TRY(
                        cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                    dflash2_forward_launch(df, 0, nullptr, 0, false, stream, d_draft_start);
                    dflash2_hidden_proj_launch(df, dflash2::kDraft, stream);
                    ENG_CUDA_TRY(cudaStreamEndCapture(stream, &g));
                    ENG_CUDA_TRY(cudaGraphInstantiate(&graph_draft, g, 0));
                    ENG_CUDA_TRY(cudaGraphDestroy(g));
                    g = nullptr;
                    auto cap_sel = [&](cudaGraphExec_t& out, int Tsel) {
                        cudaGraph_t sg = nullptr;
                        ENG_CUDA_TRY(cudaStreamBeginCapture(
                            stream, cudaStreamCaptureModeThreadLocal));
                        lm_head_topk16_fused_launch(gpu.lm_head, df.draft_hidden, Tsel, lhc,
                                                    d_topk_ids, d_topk_vals, stream);
                        ENG_CUDA_TRY(cudaStreamEndCapture(stream, &sg));
                        ENG_CUDA_TRY(cudaGraphInstantiate(&out, sg, 0));
                        ENG_CUDA_TRY(cudaGraphDestroy(sg));
                    };
                    // T_sel=7 selector for T=8/T=16 (and adaptive/linear)
                    // rounds; T_sel=3 selector only for fixed T=4 rounds.
                    if (!(tree_pipeline && opts.spec_tokens == 4))
                        cap_sel(graph_sel, dflash2::kDraft);
                    if (tree_pipeline && opts.spec_tokens == 4)
                        cap_sel(graph_sel_t3, 3);
                    // P7C-5A: single combined draft+selector graph with all
                    // H2D/D2H transfers captured as graph memcpy nodes for the
                    // adaptive EVICT path (Tsel=7). ev_dr1 is recorded inside
                    // the graph between hidden_proj and the selector so the
                    // existing per-phase timing split stays populated.
                    if (tree_pipeline && opts.spec_adaptive) {
                        cudaGraph_t cg = nullptr;
                        ENG_CUDA_TRY(cudaStreamBeginCapture(
                            stream, cudaStreamCaptureModeThreadLocal));
                        ENG_CUDA_TRY(cudaMemcpyAsync(d_draft_start, p_draft_start,
                                                     sizeof(int32_t), cudaMemcpyHostToDevice,
                                                     stream));
                        ENG_CUDA_TRY(cudaMemcpyAsync(
                            df.noise_embed_dev, p_noise_embed,
                            size_t(2048) * sizeof(float), cudaMemcpyHostToDevice, stream));
                        dflash2_forward_launch(df, 0, nullptr, 0, false, stream, d_draft_start);
                        dflash2_hidden_proj_launch(df, dflash2::kDraft, stream);
                        lm_head_topk16_fused_launch(gpu.lm_head, df.draft_hidden,
                                                    dflash2::kDraft, lhc, d_topk_ids,
                                                    d_topk_vals, stream);
                        ENG_CUDA_TRY(cudaMemcpyAsync(
                            p_topk_ids, d_topk_ids,
                            size_t(dflash2::kDraft) * dflash2::kTopK * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, stream));
                        ENG_CUDA_TRY(cudaMemcpyAsync(
                            p_topk_vals, d_topk_vals,
                            size_t(dflash2::kDraft) * dflash2::kTopK * sizeof(float),
                            cudaMemcpyDeviceToHost, stream));
                        ENG_CUDA_TRY(cudaMemcpyAsync(
                            p_hproj, df.h_proj,
                            size_t(dflash2::kDraft) * dflash2::kRank * sizeof(float),
                            cudaMemcpyDeviceToHost, stream));
                        ENG_CUDA_TRY(cudaStreamEndCapture(stream, &cg));
                        ENG_CUDA_TRY(cudaGraphInstantiate(&graph_draft_sel, cg, 0));
                        ENG_CUDA_TRY(cudaGraphDestroy(cg));
                    }
                }
                if (tree_pipeline) {
                    auto cap_tree = [&](cudaGraphExec_t& out, int TT, int qsa_mode) {
                        cudaGraph_t g = nullptr;
                        std::string e2;
                        cap_taps = true;
                        cap_active = true;
                        cap_tap_mode = opts.tap_mode;
                        cap_tap_buf = df.tap_buf;
                        try {
                            ENG_CUDA_TRY(cudaStreamBeginCapture(stream,
                                                                cudaStreamCaptureModeThreadLocal));
                            if (!launch_forward_gpu_tree(TT, 0, qsa_mode, false, e2))
                                throw std::runtime_error("tree graph capture forward: " + e2);
                            head_mix_combine(TT);
                            if (!(q4_bench_skip_mask() & 16))
                                lm_head_forward_argmax_launch(gpu.lm_head, d_mixed, TT, lhc, lhc.argmax, stream);
                            // P5K-2A: fold the per-round PLE nvec save and
                            // argmax D2H copy into the verify graph (2 fewer
                            // eager launches per round; both destinations are
                            // fixed pinned/device buffers).
                            ple_gpu_save_nvec(ple_gpu, TT, d_ple_nvec_save, stream);
                            ENG_CUDA_TRY(cudaMemcpyAsync(p_argmax, lhc.argmax,
                                                         size_t(TT) * sizeof(int32_t),
                                                         cudaMemcpyDeviceToHost, stream));
                            ENG_CUDA_TRY(cudaStreamEndCapture(stream, &g));
                            ENG_CUDA_TRY(cudaGraphInstantiate(&out, g, 0));
                            ENG_CUDA_TRY(cudaGraphDestroy(g));
                        } catch (...) {
                            clear_spec_flags();
                            cudaStreamCaptureStatus cst = cudaStreamCaptureStatusNone;
                            if (cudaStreamIsCapturing(stream, &cst) == cudaSuccess &&
                                cst != cudaStreamCaptureStatusNone) {
                                cudaGraph_t tmp = nullptr;
                                if (cudaStreamEndCapture(stream, &tmp) == cudaSuccess && tmp)
                                    cudaGraphDestroy(tmp);
                            } else if (g) {
                                cudaGraphDestroy(g);
                            }
                            throw;
                        }
                        clear_spec_flags();
                    };
                    // P5B-3B/P5K-2A: capture lo+hi verify graphs per tree size
                    // needed by the resolved mode. For adaptive tree sizing
                    // the EVICT candidate set is T in {4, 8}: 2 sizes x lo/hi
                    // = 4 verify graphs so free_after_init stays >=64 MiB at
                    // 8K/64K/128K. T=1 is excluded because its FP32 GEMV
                    // verify path diverges from the T>=4 MMA path. The lo
                    // variant runs QSA without indexer pool scoring
                    // (pos+T < 2048 budget) and the hi variant enables it;
                    // picking the exact variant at replay keeps short-context
                    // rounds free of dead indexer launches.
                    if (opts.spec_tokens == 4) {
                        cap_tree(graph_t4_tree_lo, 4, 0);
                        cap_tree(graph_t4_tree_hi, 4, 1);
                    } else if (opts.spec_tokens == 8) {
                        if (opts.spec_adaptive) {
                            cap_tree(graph_t4_tree_lo, 4, 0);
                            cap_tree(graph_t4_tree_hi, 4, 1);
                            cap_tree(graph_t8_tree_lo, 8, 0);
                            cap_tree(graph_t8_tree_hi, 8, 1);
                            // P7C-5A: T=16 linear suffix-chain verify graphs.
                            cap_tree(graph_t16_tree_lo, 16, 0);
                            cap_tree(graph_t16_tree_hi, 16, 1);
                        } else {
                            cap_tree(graph_t8_tree_lo, 8, 0);
                            cap_tree(graph_t8_tree_hi, 8, 1);
                        }
                    } else {
                        cap_tree(graph_t16_tree_lo, 16, 0);
                        cap_tree(graph_t16_tree_hi, 16, 1);
                    }
                }
            }
            return true;
        } catch (const std::exception& ex) {
            clear_spec_flags();
            cudaGetLastError();
            auto dest = [](cudaGraphExec_t& g) {
                if (g) { cudaGraphExecDestroy(g); g = nullptr; }
            };
            dest(graph_t1_lo); dest(graph_t1_hi); dest(graph_t8_lo); dest(graph_t8_hi);
            dest(graph_t8_spec_lo); dest(graph_t8_spec_hi);
            dest(graph_draft); dest(graph_sel); dest(graph_sel_t3); dest(graph_draft_sel);
            dest(graph_t1_tree_lo); dest(graph_t1_tree_hi);
            dest(graph_t2_tree_lo); dest(graph_t2_tree_hi);
            dest(graph_t3_tree_lo); dest(graph_t3_tree_hi);
            dest(graph_t4_tree_lo); dest(graph_t4_tree_hi);
            dest(graph_t8_tree_lo); dest(graph_t8_tree_hi);
            dest(graph_t16_tree_lo); dest(graph_t16_tree_hi);
            err = ex.what();
            return false;
        }
    }

    // Selects the captured tree verify graph matching the exact hi/lo indexer
    // predicate at this verify position (nullptr when not captured).
    cudaGraphExec_t tree_graph_for(int T, int start) const {
        const bool hi = (((start + T) >> 2) > (Qwen4Config::kIndexerBudget / 4));
        if (T == 1) return hi ? graph_t1_tree_hi : graph_t1_tree_lo;
        if (T == 2) return hi ? graph_t2_tree_hi : graph_t2_tree_lo;
        if (T == 3) return hi ? graph_t3_tree_hi : graph_t3_tree_lo;
        if (T == 4) return hi ? graph_t4_tree_hi : graph_t4_tree_lo;
        if (T == 8) return hi ? graph_t8_tree_hi : graph_t8_tree_lo;
        if (T == 16) return hi ? graph_t16_tree_hi : graph_t16_tree_lo;
        return nullptr;
    }

    bool launch_tree_graph(int T, int start, std::string& err) {
        cudaGraphExec_t g = tree_graph_for(T, start);
        if (!g) {
            err = "tree CUDA graph not captured for T=" + std::to_string(T);
            return false;
        }
        ENG_CUDA_TRY(cudaGraphLaunch(g, stream));
        return true;
    }

    bool launch_spec_t8_graph(int pos, std::string& err) {
        const bool hi = (((pos + 8) >> 2) > (Qwen4Config::kIndexerBudget / 4));
        cudaGraphExec_t g = hi ? graph_t8_spec_hi : graph_t8_spec_lo;
        if (!g) {
            err = "speculative T=8 CUDA graph not captured";
            return false;
        }
        ENG_CUDA_TRY(cudaGraphLaunch(g, stream));
        return true;
    }

    bool launch_graph_for(int T, int pos, std::string& err) {
        const bool hi = (((pos + T) >> 2) > (Qwen4Config::kIndexerBudget / 4));
        cudaGraphExec_t g = nullptr;
        if (T == 1) g = hi ? graph_t1_hi : graph_t1_lo;
        else if (T == 8) g = hi ? graph_t8_hi : graph_t8_lo;
        if (!g) {
            err = "CUDA graph not captured for T=" + std::to_string(T);
            return false;
        }
        ENG_CUDA_TRY(cudaGraphLaunch(g, stream));
        return true;
    }

    // One T=1 decode step via the single full CUDA graph.
    bool decode_step_graph(uint32_t tok, int pos, uint32_t& next_tok, std::string& err) {
        try {
            if (int64_t(pos) != pc.seq_len)
                throw std::runtime_error("decode_step_graph: PLE pos mismatch");
            uint32_t tk = tok;
            if (!prepare_batch_host(&tk, 1, pos, false, err)) return false;
            if (!launch_graph_for(1, pos, err)) return false;
            cur_pos = int64_t(pos) + 1;
            ENG_CUDA_TRY(cudaMemcpyAsync(p_argmax, lhc.argmax, sizeof(int32_t),
                                         cudaMemcpyDeviceToHost, stream));
            ENG_CUDA_TRY(cudaStreamSynchronize(stream));
            next_tok = uint32_t(p_argmax[0]);
            return true;
        } catch (const std::exception& ex) {
            err = ex.what();
            return false;
        }
    }

    // One T=8 verify round via the captured T=8 graph.
    bool round_t8_graph(const uint32_t* toks8, int pos, std::string& err) {
        try {
            if (int64_t(pos) != pc.seq_len) {
                err = "round_t8_graph: PLE pos mismatch";
                return false;
            }
            if (!prepare_batch_host(toks8, 8, pos, false, err)) return false;
            if (!launch_graph_for(8, pos, err)) return false;
            cur_pos = int64_t(pos) + 8;
            return true;
        } catch (const std::exception& ex) {
            err = ex.what();
            return false;
        }
    }

    // Runs head HC mix + lm_head + argmax on the last token of the last chunk
    // (row is its row index in d_res) and returns the greedy token id.
    bool head_last_argmax(int row, bool prof_this, uint32_t& tok, std::string& err) {
        try {
            if (prof_this) prof_begin(F_HC);
            subprof_begin("hc.head_mix", stream);
            // Layer-39 MLP injection lives in hc_scratch.inj for T<=16 forwards
            // and in hc_pf.inj for large-M prefill chunk rows (row <= max_M-1).
            const float* prev_inj =
                last_forward_prefill ? (hc_pf.inj + size_t(row) * 4)
                                     : (hc_scratch.inj + size_t(row) * 4);
            hc_gpu_mix_combine_launch(hc_head, d_res + size_t(row) * 8192,
                                      d_block + size_t(row) * 2048,
                                      prev_inj, 1, d_mixed, stream);
            subprof_end("hc.head_mix", stream);
            if (prof_this) prof_end();
            if (prof_this) prof_begin(F_LM);
            lm_head_forward_argmax_launch(gpu.lm_head, d_mixed, 1, lhc, lhc.argmax, stream);
            if (prof_this) prof_end();
            ENG_CUDA_TRY(cudaMemcpyAsync(p_argmax, lhc.argmax, sizeof(int32_t), cudaMemcpyDeviceToHost,
                                         stream));
            ENG_CUDA_TRY(cudaStreamSynchronize(stream));
            tok = uint32_t(p_argmax[0]);
            return true;
        } catch (const std::exception& ex) {
            err = ex.what();
            return false;
        }
    }

    // Head HC mix + lm_head + argmax for all T rows of d_res (T=8 bench).
    bool head_all_argmax(int T, bool prof_this, std::string& err) {
        try {
            if (prof_this) prof_begin(F_HC);
            subprof_begin("hc.head_mix", stream);
            head_mix_combine(T);
            subprof_end("hc.head_mix", stream);
            if (prof_this) prof_end();
            if (prof_this) prof_begin(F_LM);
            lm_head_forward_argmax_launch(gpu.lm_head, d_mixed, T, lhc, lhc.argmax, stream);
            if (prof_this) prof_end();
            return true;
        } catch (const std::exception& ex) {
            err = ex.what();
            return false;
        }
    }

    // Head HC mix + lm_head + per-token NLL for all T rows of d_res. Large-M
    // prefill (T>16) runs in 16-row sub-batches through the T<=16 head/lm_head
    // scratch; optional argmax_out fills per-token argmax for --ppl-debug.
    bool head_all_logprob(int T, const uint32_t* targets, float* nll_out,
                          int32_t* argmax_out, std::string& err,
                          int kld_topk = 0, const int32_t* d_ref_ids = nullptr,
                          const float* d_ref_probs = nullptr,
                          float* d_kld_out = nullptr, int32_t* d_match_out = nullptr) {
        try {
            if (kld_topk > 0 &&
                (!d_ref_ids || !d_ref_probs || !d_kld_out || !d_match_out))
                throw std::runtime_error("head_all_logprob: kld scratch missing");
            if (T <= 16) {
                head_mix_combine(T);
                lm_head_forward_launch(gpu.lm_head, d_mixed, T, lhc, stream);
                for (int t = 0; t < T; ++t) p_targets[t] = int32_t(targets[t]);
                ENG_CUDA_TRY(cudaMemcpyAsync(d_targets, p_targets, size_t(T) * sizeof(int32_t),
                                             cudaMemcpyHostToDevice, stream));
                if (kld_topk > 0)
                    lm_kld_nll_kernel<<<T, 256, 0, stream>>>(
                        lhc.logits, d_targets, d_ref_ids, d_ref_probs, T,
                        Qwen4Config::kVocab, kld_topk, d_logprobs, d_kld_out, d_match_out);
                else
                    lm_logprob_kernel<<<T, 256, 0, stream>>>(lhc.logits, d_targets, T,
                                                             Qwen4Config::kVocab, d_logprobs);
                ENG_CUDA_TRY(cudaGetLastError());
                if (argmax_out) {
                    lm_head_argmax_launch(lhc.logits, T, Qwen4Config::kVocab, lhc.argmax,
                                          stream);
                    ENG_CUDA_TRY(cudaMemcpyAsync(p_argmax, lhc.argmax,
                                                 size_t(T) * sizeof(int32_t),
                                                 cudaMemcpyDeviceToHost, stream));
                }
                ENG_CUDA_TRY(cudaMemcpyAsync(p_logprobs, d_logprobs, size_t(T) * sizeof(float),
                                             cudaMemcpyDeviceToHost, stream));
                ENG_CUDA_TRY(cudaStreamSynchronize(stream));
                std::memcpy(nll_out, p_logprobs, size_t(T) * sizeof(float));
                if (argmax_out)
                    std::memcpy(argmax_out, p_argmax, size_t(T) * sizeof(int32_t));
                return true;
            }
            if (!last_forward_prefill || T > pf_max_M)
                throw std::runtime_error("head_all_logprob: T exceeds prefill capacity");
            for (int t = 0; t < T; ++t) p_targets[t] = int32_t(targets[t]);
            ENG_CUDA_TRY(cudaMemcpyAsync(d_targets, p_targets, size_t(T) * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, stream));
            for (int off = 0; off < T; off += 16) {
                const int tb = std::min(16, T - off);
                hc_gpu_mix_combine_launch(hc_head, d_res + size_t(off) * 8192,
                                          d_block + size_t(off) * 2048,
                                          hc_pf.inj + size_t(off) * 4, tb,
                                          d_mixed + size_t(off) * 2048, stream);
                lm_head_forward_launch(gpu.lm_head, d_mixed + size_t(off) * 2048, tb, lhc,
                                       stream);
                if (kld_topk > 0)
                    lm_kld_nll_kernel<<<tb, 256, 0, stream>>>(
                        lhc.logits, d_targets + off,
                        d_ref_ids + size_t(off) * size_t(kld_topk),
                        d_ref_probs + size_t(off) * size_t(kld_topk), tb,
                        Qwen4Config::kVocab, kld_topk, d_logprobs + off, d_kld_out + off,
                        d_match_out + off);
                else
                    lm_logprob_kernel<<<tb, 256, 0, stream>>>(
                        lhc.logits, d_targets + off, tb, Qwen4Config::kVocab,
                        d_logprobs + off);
                ENG_CUDA_TRY(cudaGetLastError());
                if (argmax_out) {
                    lm_head_argmax_launch(lhc.logits, tb, Qwen4Config::kVocab, lhc.argmax,
                                          stream);
                    ENG_CUDA_TRY(cudaMemcpyAsync(p_argmax + off, lhc.argmax,
                                                 size_t(tb) * sizeof(int32_t),
                                                 cudaMemcpyDeviceToHost, stream));
                }
            }
            ENG_CUDA_TRY(cudaMemcpyAsync(p_logprobs, d_logprobs, size_t(T) * sizeof(float),
                                         cudaMemcpyDeviceToHost, stream));
            ENG_CUDA_TRY(cudaStreamSynchronize(stream));
            std::memcpy(nll_out, p_logprobs, size_t(T) * sizeof(float));
            if (argmax_out)
                std::memcpy(argmax_out, p_argmax, size_t(T) * sizeof(int32_t));
            return true;
        } catch (const std::exception& ex) {
            err = ex.what();
            return false;
        }
    }

    // P8D: deterministic static cold==0 verify costs (ms) for the EVICT
    // T=4/T=8 tree-size model, re-measured on the combined O1+O4 (+F1 select)
    // engine: isolated graph replays with --drafter dflash2 --spec-adaptive 0
    // --spec-tokens {4,8} at lo (pos < 2048) and hi (pos >= 2048) contexts
    // (verify_ms/round measured over repeat rounds on the reference hardware).
    // EXL3 (cold_per_layer > 0) keeps the locked TreeEvictParams defaults.
    static constexpr double kEvictCold0CVerify4Lo = 12.958;
    static constexpr double kEvictCold0CVerify8Lo = 18.188;
    static constexpr double kEvictCold0CVerify4Hi = 13.714;
    static constexpr double kEvictCold0CVerify8Hi = 18.922;
    // Phase 8F reference memory bandwidth (GB/s) of the RTX A5000 Laptop.
    static constexpr double kEvictRefBandwidthGBs = 433.0;

    // Purely deterministic device-bandwidth scaling factor for the EVICT
    // verify-latency model. The RTX A5000 Laptop keeps the exact locked
    // P8D constants (scale == 1.0, bit-identical); every other GPU scales
    // linearly by 433.0 / (memoryClockRate * memoryBusWidth * 2 / 8).
    double evict_gpu_bandwidth_scale() const {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return 1.0;
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return 1.0;
        if (std::strstr(prop.name, "RTX A5000 Laptop") != nullptr) return 1.0;
        const double bw_gbs =
            double(prop.memoryClockRate) * double(prop.memoryBusWidth) * 2.0 / 8.0 / 1e6;
        if (bw_gbs <= 0.0) return 1.0;
        return kEvictRefBandwidthGBs / bw_gbs;
    }

    void apply_static_evict_costs() {
        if (!tree_pipeline) return;
        if (opts.spec_adaptive) {
            const double scale = evict_gpu_bandwidth_scale();
            if (cold_per_layer == 0) {
                evict_params.c_verify[4] = kEvictCold0CVerify4Lo * scale;
                evict_params.c_verify[8] = kEvictCold0CVerify8Lo * scale;
                evict_params.c_verify_hi[4] = kEvictCold0CVerify4Hi * scale;
                evict_params.c_verify_hi[8] = kEvictCold0CVerify8Hi * scale;
                // W5A A/B: forcing fixed T8 at 64K (long_t8_min_ctx=48K)
                // regressed 64K decode 154.7->125.3 tok/s vs the ADAPTIVE
                // EVICT mix (52 T4 + 2 T8 rounds measured 145+ tok/s), so the
                // 96K forced-T8 window is retained.
            } else {
                // W5A EXL3 calibrated hi-indexer verify costs (measured ms/
                // round: T4 17.5-19.2, T8 22.8-26.6; ratio ~1.35 vs locked
                // defaults 1.254) so the EVICT cost model reflects cold-route
                // verify cost. Exact greedy verify; no numeric output change.
                evict_params.c_verify_hi[4] = 18.3 * scale;
                evict_params.c_verify_hi[8] = 24.6 * scale;
            }
        }
        // Calibration/AB knobs (env-gated, defaults unchanged).
        auto getd = [](const char* name, double& v, double lo) {
            const char* e = std::getenv(name);
            if (!e || !e[0]) return;
            char* end = nullptr;
            const double x = std::strtod(e, &end);
            if (end != e && x >= lo) v = x;
        };
        auto geti = [](const char* name, int& v, int lo, int hi) {
            const char* e = std::getenv(name);
            if (!e || !e[0]) return;
            char* end = nullptr;
            const long x = std::strtol(e, &end, 10);
            if (end != e && x >= lo && x <= hi) v = int(x);
        };
        getd("Q4_EVICT_ALPHA", evict_params.alpha, 0.0);
        getd("Q4_EVICT_BETA", evict_params.beta, 0.0);
        getd("Q4_EVICT_CDRAFT", evict_params.c_draft, 0.0);
        getd("Q4_EVICT_CV4", evict_params.c_verify[4], 0.0);
        getd("Q4_EVICT_CV8", evict_params.c_verify[8], 0.0);
        getd("Q4_EVICT_CV4_HI", evict_params.c_verify_hi[4], 0.0);
        getd("Q4_EVICT_CV8_HI", evict_params.c_verify_hi[8], 0.0);
        getd("Q4_EVICT_CONF", evict_params.conf_gate, 0.0);
        geti("Q4_EVICT_BRANCH", evict_params.max_branch_points, 0, 4);
    }

    // Phase 7C-5B TIER 1A-2 diagnostic dump: writes the captured kept_cells
    // probe buffer to Q4_PROBE_KV_LRU_OUT as a raw little-endian file used by
    // bench/run_p7c5b_verify.py to compute kept-cell LRU overlap.
    void dump_qsa_probe() {
        if (!qctx.probe_enabled) return;
        const char* path = std::getenv("Q4_PROBE_KV_LRU_OUT");
        if (!path || !path[0]) return;
        ENG_CUDA_TRY(cudaStreamSynchronize(stream));
        int32_t rdev = 0;
        ENG_CUDA_TRY(cudaMemcpy(&rdev, qctx.probe_round, sizeof(int32_t),
                                cudaMemcpyDeviceToHost));
        int used = std::max(0, std::min(rdev, qctx.probe_cap_rounds));
        const int cap = qctx.probe_cap_rounds;
        const size_t ncounts = size_t(10) * size_t(cap) * 16ull;
        std::vector<int32_t> hc(ncounts);
        ENG_CUDA_TRY(cudaMemcpy(hc.data(), qctx.probe_counts, ncounts * sizeof(int32_t),
                                cudaMemcpyDeviceToHost));
        std::vector<int32_t> hb;
        if (used > 0) {
            const size_t per_layer = size_t(cap) * 16ull * 2052ull;
            const size_t per_layer_used = size_t(used) * 16ull * 2052ull;
            hb.resize(size_t(10) * per_layer_used);
            for (int l = 0; l < 10; ++l) {
                ENG_CUDA_TRY(cudaMemcpy(hb.data() + size_t(l) * per_layer_used,
                                        qctx.probe_buf + size_t(l) * per_layer,
                                        per_layer_used * sizeof(int32_t),
                                        cudaMemcpyDeviceToHost));
            }
        }
        FILE* f = std::fopen(path, "wb");
        if (!f) return;
        int32_t hdr[6] = {0x51505242, used, cap, 10, 16, 2052};
        std::fwrite(hdr, sizeof(int32_t), 6, f);
        std::fwrite(hc.data(), sizeof(int32_t), hc.size(), f);
        if (used > 0)
            std::fwrite(hb.data(), sizeof(int32_t), hb.size(), f);
        std::fclose(f);
    }

    // P7C-5A: launch the deferred rollback on the side stream (gated on
    // ev_work_done recorded on the main stream after the next round's draft
    // graph, or after the previous project for suffix rounds). Host calls this
    // right before CPU tree build + prepare_batch_tree_host so the rollback
    // GPU work overlaps that host-only window with zero GPU contention.
    void launch_pending_rollback() {
        if (!rb_pending) return;
        rb_pending = false;
        const bool side = (rollback_stream != nullptr) && !dyn_enabled;
        cudaStream_t rs = side ? rollback_stream : stream;
        if (side) {
            ENG_CUDA_TRY(cudaStreamWaitEvent(rs, ev_work_done, 0));
            rb_side_pending = true;
        }
        ENG_CUDA_TRY(cudaEventRecord(ev_rb0, rs));
        gdn_rollback_restore_tree_launch(gdn_rb, rb_pending_win, rs);
        ple_gpu_rollback_hist_tree_launch(ple_gpu, d_ple_hist_snap, d_ple_nvec_save,
                                          rb_pending_win, rs);
        if (rb_pending_has_cd) qsa_tree_commit_launch(rb_pending_cd, rs);
        ENG_CUDA_TRY(cudaEventRecord(ev_rb1, rs));
        if (side) ENG_CUDA_TRY(cudaEventRecord(ev_rb_done, rs));
    }

    void reset_sequence() {
        if (!initialized) return;
        if (rollback_stream) cudaStreamSynchronize(rollback_stream);
        rb_side_pending = false;
        rb_pending = false;
        // Phase 8E O2: reclaim grown KV chunks back into the expert VA tail
        // and restore the load-time hot slots before resetting dynamic state.
        if (elastic_active && gpu.elastic && gpu.elastic->needs_reclaim()) {
            ENG_CUDA_TRY(cudaStreamSynchronize(stream));
            if (dyn_enabled) {
                dyn_wait_decode();
                if (dyn_stream) ENG_CUDA_TRY(cudaStreamSynchronize(dyn_stream));
                ENG_CUDA_TRY(cudaStreamSynchronize(stream));
            }
            std::string ee;
            if (!gpu.elastic->reclaim(ee))
                throw std::runtime_error("elastic reclaim: " + ee);
            ++kv_reset_epoch;  // O8: KV mapping reclaimed (prefix pages gone)
            elastic_log("reclaim");
        }
        if (dyn_enabled) {
            dyn_restore_baseline();
            dyn_reset_sequence();
        }
        flush_elastic_maps();
        ENG_CUDA_TRY(cudaMemsetAsync(gpu.gdn_state_arena, 0, size_t(plan.gdn_state_bytes), stream));
        if (elastic_active && gpu.elastic) {
            std::string ee;
            if (!gpu.elastic->zero_mapped_pools(stream, ee))
                throw std::runtime_error("elastic reset zero: " + ee);
            ++kv_reset_epoch;  // O8: KV pools zeroed
        } else {
            // The per-layer KV/index pools occupy kv_arena[0, page_table). The
            // identity page tables live at the arena tail (allocated after the
            // pools in load_qwen4_gpu) and must survive sequence resets; clearing
            // plan.kv_cache_bytes here used to zero them, aliasing every page >0
            // onto page 0 (long-context corruption for T=1 and future-token leak
            // inside T>1 chunks).
            const uint8_t* pt_begin = reinterpret_cast<const uint8_t*>(gpu.page_table);
            const size_t kv_pool_bytes = size_t(pt_begin - gpu.kv_arena);
            ENG_CUDA_TRY(cudaMemsetAsync(gpu.kv_arena, 0, kv_pool_bytes, stream));
        }
        ple_context_reset(pc);
        ple_gpu_reset(ple_gpu, stream);
        if (use_mtp && mtp_gpu.initialized) {
            mtp_gpu_reset(mtp_gpu, stream);
            mtp_gpu.kv_mtp.seq_len = 0;
        }
        gpu_moe_zero_decode_sentinels(moe_ctx, stream);
        last_forward_prefill = false;
        if (spec_enabled) {
            suffix.reset();
            suffix_upto = 0;
            suffix_rounds_used = 0;
            suffix_rounds_accepted = 0;
            suffix_acc_ema = 0.0;
            dflash_acc_ema = 0.0;
            suffix_ema_n = 0;
            dflash_ema_n = 0;
            rounds_since_suffix = 0;
            cap_taps = false;
            cap_active = false;
            gdn_rb_token_save = nullptr;
            gdn_rb_save_T = 0;
            if (df.loaded) {
                ENG_CUDA_TRY(cudaMemsetAsync(df.k_cache, 0, size_t(df.kv_bytes), stream));
                ENG_CUDA_TRY(cudaMemsetAsync(df.v_cache, 0, size_t(df.kv_bytes), stream));
                if (df.target_hidden_ring)
                    ENG_CUDA_TRY(cudaMemsetAsync(df.target_hidden_ring, 0,
                                                 size_t(2048) * 2048 * sizeof(float), stream));
                if (df.tap_buf)
                    ENG_CUDA_TRY(cudaMemsetAsync(df.tap_buf, 0,
                                                 size_t(16) * 10240 * sizeof(float), stream));
                // df.noise_embed_dev rows 1..7 hold the constant mask embedding;
                // row 0 is overwritten by every draft round (anchor embedding).
            }
            if (gdn_rb.initialized) {
                const size_t nl = size_t(gdn_rb.nlayers);
                if (gdn_rb.rec_snap)
                    ENG_CUDA_TRY(cudaMemsetAsync(gdn_rb.rec_snap, 0,
                                                 nl * 32ull * 128ull * 128ull * sizeof(float), stream));
                if (gdn_rb.conv_snap)
                    ENG_CUDA_TRY(cudaMemsetAsync(gdn_rb.conv_snap, 0,
                                                 nl * 24576ull * sizeof(float), stream));
                if (gdn_rb.token_save && gdn_rb.layer_stride_floats > 0)
                    ENG_CUDA_TRY(cudaMemsetAsync(
                        gdn_rb.token_save, 0,
                        nl * gdn_rb.layer_stride_floats * sizeof(float), stream));
            }
            if (d_ple_hist_snap)
                ENG_CUDA_TRY(cudaMemsetAsync(d_ple_hist_snap, 0,
                                             size_t(8192) * 9 * sizeof(float), stream));
            if (d_ple_nvec_save)
                ENG_CUDA_TRY(cudaMemsetAsync(d_ple_nvec_save, 0,
                                             size_t(16) * 8192 * sizeof(float), stream));
        }
        set_rope_pos_offset(0);
        restored_mrope_text_pos = -1;
        restored_mrope_pos_delta = 0;
        cur_pos = 0;
    }

    // ---- O8 hybrid prefix state anchors (SERVER_WIREUP.md section 3) ----
    // Exact state required to resume prefill/decoding at absolute position P
    // (on the prefill chunk grid) with bit-identical logits vs a cold full
    // prefill:
    //   - all GDN layers: FP32 rec_state [32][128][128] + conv_state [8192][3]
    //   - PLE GPU conv history [8192][9] f32 (last 9 nvec rows)
    //   - per-QSA-layer raw indexer ring (kQsaRawRing cells + f16 scales)
    //   - DFlash2 draft K/V ring caches when a DFlash2 drafter is loaded
    //   - host position metadata (PLE seq_len/last_tokens, cur_pos)
    // QSA paged KV + pooled indexer keys stay in the VRAM KV arena (not stored;
    // single-stream serving keeps prefix pages intact). The DFlash2 draft K/V
    // ring is stored so a resumed request produces the same draft proposals and
    // verify T/tree schedule as a cold full prefill; target_hidden_ring is only
    // read for freshly projected rows and is not stored. The suffix matcher is
    // rebuilt from the full prompt on resume.
    struct PrefixLayout {
        int n_gdn = 0;
        int n_qsa = 0;
        size_t raw_bytes = 0;
        size_t rec_per = 0, conv_per = 0, ple_bytes = 0;
        size_t ring_per = 0, ring_sc_per = 0;
        size_t off_rec = 0, off_conv = 0, off_ple = 0, off_ring = 0, off_ring_sc = 0;
        bool has_draft_kv = false;
        size_t draft_kv_bytes = 0, off_draft_k = 0, off_draft_v = 0;
        size_t total = 0;
    };

    PrefixLayout prefix_layout() const {
        PrefixLayout L;
        L.rec_per = size_t(Qwen4Config::kGdnHeadsV) * Qwen4Config::kGdnDim *
                    Qwen4Config::kGdnDim * sizeof(float);
        L.conv_per = size_t(3) * Qwen4Config::kGdnConvDim * sizeof(float);
        L.ple_bytes = size_t(8192) * 9 * sizeof(float);
        L.raw_bytes = size_t(qsa_kv_idx_raw_bytes(kv_mode));
        L.ring_per = size_t(kQsaRawRing) * L.raw_bytes;
        L.ring_sc_per = size_t(kQsaRawRing) * 4 * sizeof(uint16_t);
        if (initialized) {
            for (int il = 0; il < Qwen4Config::kLayers; ++il) {
                if (gpu.layers[size_t(il)].is_gdn) ++L.n_gdn;
                else ++L.n_qsa;
            }
        }
        size_t off = kPrefixSnapHeaderBytes;
        L.off_rec = off; off += size_t(L.n_gdn) * L.rec_per;
        L.off_conv = off; off += size_t(L.n_gdn) * L.conv_per;
        L.off_ple = off; off += L.ple_bytes;
        L.off_ring = off; off += size_t(L.n_qsa) * L.ring_per;
        L.off_ring_sc = off; off += size_t(L.n_qsa) * L.ring_sc_per;
        // DFlash2 draft KV ring caches (k + v). Exact ring contents are
        // required so a resumed request proposes the same drafts (and therefore
        // runs the same verify T/tree schedule) as a cold full prefill; a stale
        // ring can change near-tie greedy tokens via schedule-dependent
        // rounding. target_hidden_ring is only read for freshly projected rows
        // and is not part of the anchor.
        L.has_draft_kv = df.loaded;
        if (L.has_draft_kv) {
            L.draft_kv_bytes = size_t(df.kv_bytes);
            L.off_draft_k = off; off += L.draft_kv_bytes;
            L.off_draft_v = off; off += L.draft_kv_bytes;
        }
        L.total = off;
        return L;
    }

    size_t prefix_state_bytes_impl() const {
        if (!initialized) return 0;
        return prefix_layout().total;
    }

    // Effective cold-prefill chunk grid for O8 anchors. elastic_prefill_clamp()
    // caps runtime prefill chunks at kColdMaxTokens once the cold engine is
    // active, so an anchor is bit-exact only on multiples of
    // min(prefill_chunk, kColdMaxTokens).
    int prefix_anchor_alignment_impl() const {
        if (!initialized) return 0;
        int c = opts.prefill_chunk > 0 ? opts.prefill_chunk : 1;
        if (cold_ready() && c > kColdMaxTokens) c = kColdMaxTokens;
        return c;
    }

    bool snapshot_prefix_state_impl(void* host_dst, size_t bytes, uint64_t prefix_tokens,
                                    uint64_t generation, uint32_t flags, std::string& err) {
        try {
            if (!initialized) { err = "snapshot: engine not initialized"; return false; }
            if (use_mtp) {
                err = "prefix snapshots are not supported with the MTP drafter";
                return false;
            }
            if (!host_dst) { err = "snapshot: null destination"; return false; }
            const PrefixLayout L = prefix_layout();
            if (L.n_gdn <= 0 || L.n_qsa <= 0) {
                err = "snapshot: unsupported layer layout";
                return false;
            }
            if (bytes < L.total) {
                err = "snapshot: buffer too small (" + std::to_string(bytes) + " < " +
                      std::to_string(L.total) + ")";
                return false;
            }
            if (int64_t(prefix_tokens) != cur_pos || int64_t(prefix_tokens) != pc.seq_len ||
                prefix_tokens == 0) {
                err = "snapshot: engine position mismatch (cur_pos=" + std::to_string(cur_pos) +
                      " ple_seq=" + std::to_string(pc.seq_len) + " prefix=" +
                      std::to_string(prefix_tokens) + ")";
                return false;
            }
            // Bit-exact parity with a cold full prefill requires the anchor to
            // sit on the effective cold prefill chunk grid: only then are the
            // prefix tokens processed by the same chunk boundaries/kernel path
            // in both runs. A non-aligned trailing prompt_len position (e.g.,
            // end of a T<=16 tail chunk) uses the small-T kernels and does not
            // reproduce cold logits.
            {
                const uint64_t chunk = uint64_t(prefix_anchor_alignment_impl());
                if (prefix_tokens % chunk != 0) {
                    err = "snapshot: prefix " + std::to_string(prefix_tokens) +
                          " is not aligned to prefill chunk " + std::to_string(chunk) +
                          " (non-exact anchor refused)";
                    return false;
                }
            }
            if (!ple_gpu.hist) { err = "snapshot: PLE GPU history missing"; return false; }
            // Check real KV backing coverage with the allocator's exact chunk
            // condition: mapped_tokens() is only a coarse watermark updated
            // when a 2 MiB chunk is actually mapped, so it lags far behind the
            // tokens those chunks cover (2 MiB covers ~5.4K K-pool tokens) and
            // must not reject valid anchors.
            if (elastic_active && gpu.elastic &&
                gpu.elastic->needs_mapping(int(prefix_tokens))) {
                err = "snapshot: elastic KV backing behind prefix position";
                return false;
            }
            // L2: one batched async D2H capture on `stream`. All prior forward
            // work is stream-ordered ahead of the copies, so no pre-drain
            // cudaStreamSynchronize(stream) is needed; only cross-stream state
            // (rollback side work / dynamic decode) is synchronized before the
            // snapshot is issued. The single sync at the end waits for all
            // copies to land in the pinned host anchor.
            if (dyn_enabled) dyn_wait_decode();
            if (rollback_stream) ENG_CUDA_TRY(cudaStreamSynchronize(rollback_stream));
            rb_side_pending = false;

            PrefixSnapHeader h{};
            h.magic = kPrefixSnapMagic;
            h.version = kPrefixSnapVersion;
            h.n_gdn = uint32_t(L.n_gdn);
            h.n_qsa = uint32_t(L.n_qsa);
            h.raw_bytes = uint32_t(L.raw_bytes);
            h.flags = flags;
            h.prefix_tokens = prefix_tokens;
            h.generation = generation;
            h.off_rec = L.off_rec;
            h.off_conv = L.off_conv;
            h.off_ple = L.off_ple;
            h.off_ring = L.off_ring;
            h.off_ring_sc = L.off_ring_sc;
            h.bytes_rec = size_t(L.n_gdn) * L.rec_per;
            h.bytes_conv = size_t(L.n_gdn) * L.conv_per;
            h.bytes_ple = L.ple_bytes;
            h.bytes_ring = size_t(L.n_qsa) * L.ring_per;
            h.bytes_ring_sc = size_t(L.n_qsa) * L.ring_sc_per;
            h.total_bytes = L.total;
            h.pc_seq_len = pc.seq_len;
            h.cur_pos = cur_pos;
            h.last_tokens[0] = pc.last_tokens[0];
            h.last_tokens[1] = pc.last_tokens[1];
            h.qsa_pos = int32_t(prefix_tokens);
            h.off_draft_k = L.off_draft_k;
            h.off_draft_v = L.off_draft_v;
            h.bytes_draft_kv = L.draft_kv_bytes;
            h.kv_reset_epoch = kv_reset_epoch;
            h.mrope_text_pos = int32_t(prefix_tokens);
            h.mrope_pos_delta = 0;
            if (mm_cur != nullptr) {
                const int Pmm = int(mm_cur->token_pos3.size() / 3);
                const int Lmm = int(prefix_tokens);
                if (Lmm >= 0 && Lmm <= Pmm) {
                    h.mrope_text_pos =
                        (Lmm < Pmm) ? mm_cur->token_pos3[size_t(3) * size_t(Lmm)]
                                    : mm_cur->next_text_pos;
                    h.mrope_pos_delta = mm_cur->next_text_pos - Pmm;
                }
            }

            uint8_t* dp = static_cast<uint8_t*>(host_dst);
            std::memcpy(dp, &h, sizeof(h));
            int gi = 0, qi = 0;
            for (int il = 0; il < Qwen4Config::kLayers; ++il) {
                Qwen4LayerGpu& LGp = gpu.layers[size_t(il)];
                if (LGp.is_gdn) {
                    if (!LGp.gdn.rec_state || !LGp.gdn.conv_state) {
                        err = "snapshot: GDN state pointer missing";
                        return false;
                    }
                    ENG_CUDA_TRY(cudaMemcpyAsync(dp + L.off_rec + size_t(gi) * L.rec_per,
                                                 LGp.gdn.rec_state, L.rec_per,
                                                 cudaMemcpyDeviceToHost, stream));
                    ENG_CUDA_TRY(cudaMemcpyAsync(dp + L.off_conv + size_t(gi) * L.conv_per,
                                                 LGp.gdn.conv_state, L.conv_per,
                                                 cudaMemcpyDeviceToHost, stream));
                    ++gi;
                } else {
                    if (!LGp.qsa.idx_ring || !LGp.qsa.idx_ring_sc) {
                        err = "snapshot: QSA indexer ring pointer missing";
                        return false;
                    }
                    ENG_CUDA_TRY(cudaMemcpyAsync(dp + L.off_ring + size_t(qi) * L.ring_per,
                                                 LGp.qsa.idx_ring, L.ring_per,
                                                 cudaMemcpyDeviceToHost, stream));
                    ENG_CUDA_TRY(cudaMemcpyAsync(dp + L.off_ring_sc + size_t(qi) * L.ring_sc_per,
                                                 LGp.qsa.idx_ring_sc, L.ring_sc_per,
                                                 cudaMemcpyDeviceToHost, stream));
                    ++qi;
                }
            }
            ENG_CUDA_TRY(cudaMemcpyAsync(dp + L.off_ple, ple_gpu.hist, L.ple_bytes,
                                         cudaMemcpyDeviceToHost, stream));
            if (L.has_draft_kv) {
                if (!df.k_cache || !df.v_cache || df.kv_bytes != L.draft_kv_bytes) {
                    err = "snapshot: DFlash2 KV ring missing";
                    return false;
                }
                ENG_CUDA_TRY(cudaMemcpyAsync(dp + L.off_draft_k, df.k_cache, L.draft_kv_bytes,
                                             cudaMemcpyDeviceToHost, stream));
                ENG_CUDA_TRY(cudaMemcpyAsync(dp + L.off_draft_v, df.v_cache, L.draft_kv_bytes,
                                             cudaMemcpyDeviceToHost, stream));
            }
            ENG_CUDA_TRY(cudaStreamSynchronize(stream));
            ENG_CUDA_TRY(cudaGetLastError());
            err.clear();
            return true;
        } catch (const std::exception& ex) {
            err = ex.what();
            return false;
        }
    }

    bool restore_prefix_state_impl(const void* host_src, size_t bytes, uint64_t prefix_tokens,
                                   uint64_t generation, uint32_t flags, std::string& err) {
        (void)generation;
        (void)flags;
        try {
            if (!initialized) { err = "restore: engine not initialized"; return false; }
            if (use_mtp) {
                err = "prefix restore is not supported with the MTP drafter";
                return false;
            }
            if (!host_src) { err = "restore: null source"; return false; }
            if (bytes < kPrefixSnapHeaderBytes) {
                err = "restore: snapshot buffer too small";
                return false;
            }
            PrefixSnapHeader h{};
            std::memcpy(&h, host_src, sizeof(h));
            if (h.magic != kPrefixSnapMagic || h.version != kPrefixSnapVersion) {
                err = "restore: bad snapshot magic/version";
                return false;
            }
            const PrefixLayout L = prefix_layout();
            if (h.n_gdn != uint32_t(L.n_gdn) || h.n_qsa != uint32_t(L.n_qsa) ||
                h.raw_bytes != uint32_t(L.raw_bytes) ||
                h.off_rec != L.off_rec || h.off_conv != L.off_conv ||
                h.off_ple != L.off_ple || h.off_ring != L.off_ring ||
                h.off_ring_sc != L.off_ring_sc || h.bytes_rec != size_t(L.n_gdn) * L.rec_per ||
                h.bytes_conv != size_t(L.n_gdn) * L.conv_per || h.bytes_ple != L.ple_bytes ||
                h.bytes_ring != size_t(L.n_qsa) * L.ring_per ||
                h.bytes_ring_sc != size_t(L.n_qsa) * L.ring_sc_per ||
                h.off_draft_k != L.off_draft_k || h.off_draft_v != L.off_draft_v ||
                h.bytes_draft_kv != L.draft_kv_bytes ||
                h.total_bytes > bytes || h.total_bytes != L.total) {
                err = "restore: snapshot layout does not match engine config";
                return false;
            }
            if (h.prefix_tokens != prefix_tokens || prefix_tokens == 0 ||
                h.pc_seq_len != int64_t(prefix_tokens) || h.cur_pos != int64_t(prefix_tokens)) {
                err = "restore: snapshot prefix/position mismatch";
                return false;
            }
            if (int64_t(prefix_tokens) > int64_t(opts.max_ctx_tokens)) {
                err = "restore: prefix exceeds max context";
                return false;
            }
            {
                const uint64_t chunk = uint64_t(prefix_anchor_alignment_impl());
                if (prefix_tokens % chunk != 0) {
                    err = "restore: prefix " + std::to_string(prefix_tokens) +
                          " is not aligned to prefill chunk " + std::to_string(chunk);
                    return false;
                }
            }
            // O2 + O8: reject anchors captured before an elastic KV reclaim/zero
            // (the KV pages they depend on were unmapped/zeroed). Fresh-chunk
            // growth, hot-expert evictions, and lazy-cold activation do not
            // invalidate anchors (kv_reset_epoch unchanged).
            if (h.kv_reset_epoch != kv_reset_epoch) {
                err = "restore: KV reset/reclaim state changed since snapshot";
                return false;
            }
            if (elastic_active && gpu.elastic &&
                gpu.elastic->needs_mapping(int(prefix_tokens))) {
                err = "restore: elastic KV prefix pages not mapped";
                return false;
            }
            if (!ple_gpu.hist) { err = "restore: PLE GPU history missing"; return false; }

            if (dyn_enabled) dyn_wait_decode();
            if (rollback_stream) ENG_CUDA_TRY(cudaStreamSynchronize(rollback_stream));
            ENG_CUDA_TRY(cudaStreamSynchronize(stream));
            rb_pending = false;
            rb_pending_has_cd = false;
            rb_side_pending = false;
            cap_taps = false;
            cap_active = false;
            gdn_rb_token_save = nullptr;
            gdn_rb_save_T = 0;

            const uint8_t* sp = static_cast<const uint8_t*>(host_src);
            int gi = 0, qi = 0;
            for (int il = 0; il < Qwen4Config::kLayers; ++il) {
                Qwen4LayerGpu& LGp = gpu.layers[size_t(il)];
                if (LGp.is_gdn) {
                    if (!LGp.gdn.rec_state || !LGp.gdn.conv_state) {
                        err = "restore: GDN state pointer missing";
                        return false;
                    }
                    ENG_CUDA_TRY(cudaMemcpyAsync(LGp.gdn.rec_state,
                                                 sp + L.off_rec + size_t(gi) * L.rec_per,
                                                 L.rec_per, cudaMemcpyHostToDevice, stream));
                    ENG_CUDA_TRY(cudaMemcpyAsync(LGp.gdn.conv_state,
                                                 sp + L.off_conv + size_t(gi) * L.conv_per,
                                                 L.conv_per, cudaMemcpyHostToDevice, stream));
                    ++gi;
                } else {
                    if (!LGp.qsa.idx_ring || !LGp.qsa.idx_ring_sc) {
                        err = "restore: QSA indexer ring pointer missing";
                        return false;
                    }
                    ENG_CUDA_TRY(cudaMemcpyAsync(LGp.qsa.idx_ring,
                                                 sp + L.off_ring + size_t(qi) * L.ring_per,
                                                 L.ring_per, cudaMemcpyHostToDevice, stream));
                    ENG_CUDA_TRY(cudaMemcpyAsync(LGp.qsa.idx_ring_sc,
                                                 sp + L.off_ring_sc + size_t(qi) * L.ring_sc_per,
                                                 L.ring_sc_per, cudaMemcpyHostToDevice, stream));
                    ++qi;
                }
            }
            ENG_CUDA_TRY(cudaMemcpyAsync(ple_gpu.hist, sp + L.off_ple, L.ple_bytes,
                                         cudaMemcpyHostToDevice, stream));
            if (L.has_draft_kv) {
                if (!df.k_cache || !df.v_cache || df.kv_bytes != L.draft_kv_bytes) {
                    err = "restore: DFlash2 KV ring missing";
                    return false;
                }
                ENG_CUDA_TRY(cudaMemcpyAsync(df.k_cache, sp + L.off_draft_k, L.draft_kv_bytes,
                                             cudaMemcpyHostToDevice, stream));
                ENG_CUDA_TRY(cudaMemcpyAsync(df.v_cache, sp + L.off_draft_v, L.draft_kv_bytes,
                                             cudaMemcpyHostToDevice, stream));
            }

            pc.seq_len = h.pc_seq_len;
            pc.last_tokens[0] = h.last_tokens[0];
            pc.last_tokens[1] = h.last_tokens[1];
            pc.pending_T = 0;
            pc.pending_pos = -1;
            cur_pos = h.cur_pos;
            // Restore multimodal M-RoPE boundary state carried by the anchor.
            mm_cur = nullptr;
            qctx.mrope_pos3 = nullptr;
            restored_mrope_text_pos = h.mrope_text_pos;
            restored_mrope_pos_delta = h.mrope_pos_delta;
            suffix.reset();
            suffix_upto = int(prefix_tokens);
            suffix_rounds_used = 0;
            suffix_rounds_accepted = 0;
            suffix_acc_ema = 0.0;
            dflash_acc_ema = 0.0;
            suffix_ema_n = 0;
            dflash_ema_n = 0;
            rounds_since_suffix = 0;
            last_forward_prefill = false;
            p_pos[0] = int32_t(prefix_tokens);
            ENG_CUDA_TRY(cudaMemcpyAsync(qctx.pos_dev, p_pos, sizeof(int32_t),
                                         cudaMemcpyHostToDevice, stream));
            if (qctx.rope_pos_off)
                set_rope_off_kernel<<<1, 1, 0, stream>>>(qctx.rope_pos_off,
                                                         h.mrope_pos_delta);
            gpu_moe_zero_decode_sentinels(moe_ctx, stream);
            ENG_CUDA_TRY(cudaStreamSynchronize(stream));
            ENG_CUDA_TRY(cudaGetLastError());
            err.clear();
            return true;
        } catch (const std::exception& ex) {
            err = ex.what();
            return false;
        }
    }

    // ---- Phase 12: exact stochastic sampling runtime ----
    void samp_free_buffers() {
        auto df = [](auto*& p) {
            if (p) {
                cudaFree(p);
                p = nullptr;
            }
        };
        auto hf = [](auto*& p) {
            if (p) {
                cudaFreeHost(p);
                p = nullptr;
            }
        };
        df(d_samp_counts); hf(p_samp_counts);
        df(d_samp_rowidx); hf(p_samp_rowidx);
        df(d_samp_hist);
        df(d_samp_state); hf(p_samp_state);
        df(d_samp_ckey); df(d_samp_cid); df(d_samp_tkey); df(d_samp_tid);
        hf(p_samp_ckey); hf(p_samp_cid); hf(p_samp_tkey); hf(p_samp_tid);
        df(d_samp_epos); df(d_samp_etok); df(d_samp_eraw);
        hf(p_samp_epos); hf(p_samp_etok); hf(p_samp_eraw);
        df(d_samp_uid); df(d_samp_uval); hf(p_samp_uid); hf(p_samp_uval);
        hf(p_samp_full_logits);
        samp_bufs_ready = false;
    }

    void samp_ensure_buffers() {
        if (samp_bufs_ready) return;
        const int V = Qwen4Config::kVocab;
        auto dm = [](void** p, size_t bytes, const char* what) {
            cudaError_t e = cudaMalloc(p, bytes);
            if (e != cudaSuccess)
                throw std::runtime_error(std::string("sampler cudaMalloc ") + what + ": " +
                                         cudaGetErrorString(e));
        };
        auto hm = [](void** p, size_t bytes, const char* what) {
            cudaError_t e = cudaHostAlloc(p, bytes, cudaHostAllocDefault);
            if (e != cudaSuccess)
                throw std::runtime_error(std::string("sampler cudaHostAlloc ") + what + ": " +
                                         cudaGetErrorString(e));
        };
        dm(reinterpret_cast<void**>(&d_samp_counts), size_t(V) * sizeof(uint32_t), "counts");
        hm(reinterpret_cast<void**>(&p_samp_counts), size_t(V) * sizeof(uint32_t), "pcounts");
        dm(reinterpret_cast<void**>(&d_samp_rowidx), kSampMaxRows * sizeof(int32_t), "rowidx");
        hm(reinterpret_cast<void**>(&p_samp_rowidx), kSampMaxRows * sizeof(int32_t), "prowidx");
        dm(reinterpret_cast<void**>(&d_samp_hist),
           size_t(kSampMaxRows) * kSampBlocks * kSampHistBins * sizeof(uint32_t), "hist");
        dm(reinterpret_cast<void**>(&d_samp_state), kSampMaxRows * sizeof(EngRadixState),
           "state");
        hm(reinterpret_cast<void**>(&p_samp_state), kSampMaxRows * sizeof(EngRadixState),
           "pstate");
        const size_t gbytes = size_t(kSampMaxRows) * kSampGatherCap *
                              (sizeof(uint32_t) + sizeof(int32_t));
        dm(reinterpret_cast<void**>(&d_samp_ckey), gbytes, "ckey");
        dm(reinterpret_cast<void**>(&d_samp_cid), gbytes, "cid");
        dm(reinterpret_cast<void**>(&d_samp_tkey), gbytes, "tkey");
        dm(reinterpret_cast<void**>(&d_samp_tid), gbytes, "tid");
        hm(reinterpret_cast<void**>(&p_samp_ckey), gbytes, "pckey");
        hm(reinterpret_cast<void**>(&p_samp_cid), gbytes, "pcid");
        hm(reinterpret_cast<void**>(&p_samp_tkey), gbytes, "ptkey");
        hm(reinterpret_cast<void**>(&p_samp_tid), gbytes, "ptid");
        dm(reinterpret_cast<void**>(&d_samp_epos), kSampMaxExtra * sizeof(int32_t), "epos");
        dm(reinterpret_cast<void**>(&d_samp_etok), kSampMaxExtra * sizeof(int32_t), "etok");
        dm(reinterpret_cast<void**>(&d_samp_eraw), kSampMaxExtra * sizeof(float), "eraw");
        hm(reinterpret_cast<void**>(&p_samp_epos), kSampMaxExtra * sizeof(int32_t), "pepos");
        hm(reinterpret_cast<void**>(&p_samp_etok), kSampMaxExtra * sizeof(int32_t), "petok");
        hm(reinterpret_cast<void**>(&p_samp_eraw), kSampMaxExtra * sizeof(float), "peraw");
        dm(reinterpret_cast<void**>(&d_samp_uid), kSampUpdCap * sizeof(uint32_t), "uid");
        dm(reinterpret_cast<void**>(&d_samp_uval), kSampUpdCap * sizeof(uint32_t), "uval");
        hm(reinterpret_cast<void**>(&p_samp_uid), kSampUpdCap * sizeof(uint32_t), "puid");
        hm(reinterpret_cast<void**>(&p_samp_uval), kSampUpdCap * sizeof(uint32_t), "puval");
        samp_bufs_ready = true;
    }

    void samp_ensure_full_logits() {
        if (p_samp_full_logits) return;
        const size_t bytes = size_t(kSampMaxRows) * size_t(Qwen4Config::kVocab) * sizeof(float);
        cudaError_t e = cudaHostAlloc(reinterpret_cast<void**>(&p_samp_full_logits), bytes,
                                      cudaHostAllocDefault);
        if (e != cudaSuccess)
            throw std::runtime_error(std::string("sampler full-logits host alloc: ") +
                                     cudaGetErrorString(e));
    }

    void samp_reset_repeat(SampRun& S, const std::vector<uint32_t>& prompt) {
        if (S.greedy) return;
        const int V = Qwen4Config::kVocab;
        ENG_CUDA_TRY(cudaStreamSynchronize(stream));
        std::memset(p_samp_counts, 0, size_t(V) * sizeof(uint32_t));
        for (uint32_t t : prompt)
            if (t < uint32_t(V)) p_samp_counts[t] |= kSampRepBit;
        S.rng.seed(S.base_seed);
        if (S.gpu_capable) {
            ENG_CUDA_TRY(cudaMemcpyAsync(d_samp_counts, p_samp_counts,
                                         size_t(V) * sizeof(uint32_t),
                                         cudaMemcpyHostToDevice, stream));
            ENG_CUDA_TRY(cudaGetLastError());
        }
    }

    void samp_begin_run(SampRun& S, const SamplingParams& sp,
                        const std::vector<uint32_t>& prompt) {
        S = SampRun{};
        S.sp = sp;
        S.greedy = !(sp.temperature > 0.0) || !std::isfinite(sp.temperature);
        if (S.greedy) return;
        S.sp.temperature = sp.temperature;
        double tp = std::isfinite(sp.top_p) ? sp.top_p : 1.0;
        if (tp > 1.0) tp = 1.0;
        S.sp.top_p = tp;
        int tk = sp.top_k;
        if (tk < 0) tk = 0;
        if (tk > Qwen4Config::kVocab) tk = Qwen4Config::kVocab;
        S.sp.top_k = tk;
        S.sp.presence_penalty = std::isfinite(sp.presence_penalty) ? sp.presence_penalty : 0.0;
        S.sp.frequency_penalty =
            std::isfinite(sp.frequency_penalty) ? sp.frequency_penalty : 0.0;
        double rp = std::isfinite(sp.repetition_penalty) ? sp.repetition_penalty : 1.0;
        if (!(rp > 0.0)) rp = 1.0;
        S.sp.repetition_penalty = rp;
        uint64_t seed = 0;
        if (sp.seed >= 0) {
            seed = uint64_t(sp.seed);
        } else {
            const uint64_t ctr = samp_seed_counter++;
            const uint64_t ns = uint64_t(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    Clock::now().time_since_epoch()).count());
            seed = ns ^ (ctr * 0x9E3779B97F4A7C15ull);
        }
        S.base_seed = seed;
        S.gpu_capable = (tk >= 1 && tk <= kSampMaxK);
        samp_ensure_buffers();
        samp_reset_repeat(S, prompt);
    }

    void samp_update_tokens(SampRun& S, const uint32_t* toks, int n) {
        if (S.greedy || n <= 0) return;
        const uint32_t V = uint32_t(Qwen4Config::kVocab);
        int nupd = 0;
        for (int i = 0; i < n; ++i) {
            const uint32_t t = toks[i];
            if (t >= V) continue;
            const uint32_t old = p_samp_counts[t];
            uint32_t gc = old & kSampCountMask;
            if (gc < kSampCountMask) ++gc;
            p_samp_counts[t] = kSampRepBit | gc;
            bool dup = false;
            for (int k = 0; k < nupd; ++k) {
                if (p_samp_uid[k] == t) {
                    dup = true;
                    break;
                }
            }
            if (!dup && nupd < kSampUpdCap) p_samp_uid[nupd++] = t;
        }
        if (!S.gpu_capable || nupd <= 0) return;
        for (int k = 0; k < nupd; ++k) p_samp_uval[k] = p_samp_counts[p_samp_uid[k]];
        ENG_CUDA_TRY(cudaMemcpyAsync(d_samp_uid, p_samp_uid,
                                     size_t(nupd) * sizeof(uint32_t),
                                     cudaMemcpyHostToDevice, stream));
        ENG_CUDA_TRY(cudaMemcpyAsync(d_samp_uval, p_samp_uval,
                                     size_t(nupd) * sizeof(uint32_t),
                                     cudaMemcpyHostToDevice, stream));
        eng_samp_counts_update_kernel<<<1, kSampUpdCap, 0, stream>>>(
            d_samp_counts, d_samp_uid, d_samp_uval, nupd);
        ENG_CUDA_TRY(cudaGetLastError());
    }

    // Exact chain sampling for one verification round.
    // rows[j] is the lhc.logits row of chain node j (j=0 anchor root, 1..m
    // drafts); node_tokens[0] is the anchor, node_tokens[1..m] the drafts.
    // Emits `accepted` drafts (0..m) plus final_tok (correction if a draft was
    // rejected, or bonus sampled from row m if all m drafts were accepted).
    bool samp_chain_round(SampRun& S, const std::vector<int>& rows,
                          const std::vector<uint32_t>& node_tokens, int& accepted,
                          uint32_t& final_tok, std::string& err) {
        const auto ts0 = Clock::now();
        try {
            const int R = int(rows.size());
            const int m = R - 1;
            const int V = lhc.vocab;
            if (S.greedy || R < 1 || R > kSampMaxRows || int(node_tokens.size()) != R)
                throw std::runtime_error("samp_chain_round: invalid chain");
            const SamplingParams& P = S.sp;
            bool gpu_path = S.gpu_capable && (P.top_k + m <= kSampMaxK);
            int Kp = gpu_path ? std::min(V, P.top_k + m) : 0;
            int n_extra = 0;
            bool gpu_ready = false;
            if (gpu_path) {
                for (int j = 0; j < R; ++j) p_samp_rowidx[j] = rows[j];
                for (int j = 1; j <= m; ++j) {
                    for (int i = 1; i <= j; ++i) {
                        p_samp_epos[n_extra] = j;
                        p_samp_etok[n_extra] = int32_t(node_tokens[size_t(i)]);
                        ++n_extra;
                    }
                }
                if (n_extra > kSampMaxExtra)
                    throw std::runtime_error("samp_chain_round: extra overflow");
                ENG_CUDA_TRY(cudaMemcpyAsync(d_samp_rowidx, p_samp_rowidx,
                                             size_t(R) * sizeof(int32_t),
                                             cudaMemcpyHostToDevice, stream));
                if (n_extra > 0) {
                    ENG_CUDA_TRY(cudaMemcpyAsync(d_samp_epos, p_samp_epos,
                                                 size_t(n_extra) * sizeof(int32_t),
                                                 cudaMemcpyHostToDevice, stream));
                    ENG_CUDA_TRY(cudaMemcpyAsync(d_samp_etok, p_samp_etok,
                                                 size_t(n_extra) * sizeof(int32_t),
                                                 cudaMemcpyHostToDevice, stream));
                }
                const float repf = float(P.repetition_penalty);
                const float presf = float(P.presence_penalty);
                const float freqf = float(P.frequency_penalty);
                eng_samp_radix_init_kernel<<<R, 32, 0, stream>>>(d_samp_state, R, Kp);
                for (int pass = 0; pass < 4; ++pass) {
                    const int shift = 24 - 8 * pass;
                    eng_samp_radix_hist_kernel<<<dim3(R, kSampBlocks), 256, 0, stream>>>(
                        lhc.logits, d_samp_rowidx, V, d_samp_counts, repf, presf, freqf,
                        shift, kSampBlocks, d_samp_state, d_samp_hist);
                    eng_samp_radix_finalize_kernel<<<R, 256, 0, stream>>>(
                        d_samp_state, d_samp_hist, R, kSampBlocks, shift);
                }
                eng_samp_radix_gather_kernel<<<dim3(R, kSampBlocks), 256, 0, stream>>>(
                    lhc.logits, d_samp_rowidx, V, d_samp_counts, repf, presf, freqf,
                    d_samp_state, kSampBlocks, kSampGatherCap, d_samp_ckey, d_samp_cid,
                    d_samp_tkey, d_samp_tid);
                if (n_extra > 0)
                    eng_samp_gather_extra_kernel<<<(n_extra + 255) / 256, 256, 0, stream>>>(
                        lhc.logits, d_samp_rowidx, V, d_samp_epos, d_samp_etok, n_extra,
                        d_samp_eraw);
                ENG_CUDA_TRY(cudaGetLastError());
                const size_t gbytes =
                    size_t(R) * kSampGatherCap * sizeof(uint32_t);
                ENG_CUDA_TRY(cudaMemcpyAsync(p_samp_state, d_samp_state,
                                             size_t(R) * sizeof(EngRadixState),
                                             cudaMemcpyDeviceToHost, stream));
                ENG_CUDA_TRY(cudaMemcpyAsync(p_samp_ckey, d_samp_ckey, gbytes,
                                             cudaMemcpyDeviceToHost, stream));
                ENG_CUDA_TRY(cudaMemcpyAsync(p_samp_cid, d_samp_cid, gbytes,
                                             cudaMemcpyDeviceToHost, stream));
                ENG_CUDA_TRY(cudaMemcpyAsync(p_samp_tkey, d_samp_tkey, gbytes,
                                             cudaMemcpyDeviceToHost, stream));
                ENG_CUDA_TRY(cudaMemcpyAsync(p_samp_tid, d_samp_tid, gbytes,
                                             cudaMemcpyDeviceToHost, stream));
                if (n_extra > 0)
                    ENG_CUDA_TRY(cudaMemcpyAsync(p_samp_eraw, d_samp_eraw,
                                                 size_t(n_extra) * sizeof(float),
                                                 cudaMemcpyDeviceToHost, stream));
                ENG_CUDA_TRY(cudaStreamSynchronize(stream));
                bool ok = true;
                for (int r = 0; r < R; ++r) {
                    const EngRadixState& st = p_samp_state[r];
                    if (st.gather_n != st.c_gt || st.tie_n > uint32_t(kSampGatherCap) ||
                        st.c_gt > uint32_t(kSampGatherCap) ||
                        st.c_gt + st.tie_n < uint32_t(Kp) || st.c_eq != st.tie_n)
                        ok = false;
                }
                if (ok) {
                    gpu_path = true;
                    gpu_ready = true;
                } else {
                    gpu_path = false;
                }
            }
            bool cpu_path = !gpu_ready;
            if (cpu_path) {
                samp_ensure_full_logits();
                for (int j = 0; j < R; ++j) {
                    const float* src = lhc.logits + size_t(rows[size_t(j)]) * size_t(V);
                    ENG_CUDA_TRY(cudaMemcpyAsync(p_samp_full_logits + size_t(j) * size_t(V),
                                                 src, size_t(V) * sizeof(float),
                                                 cudaMemcpyDeviceToHost, stream));
                }
                ENG_CUDA_TRY(cudaStreamSynchronize(stream));
                if (int(S.extra_tab.size()) != V) S.extra_tab.assign(size_t(V), 0);
                if (int(S.cpu_pl.size()) != V) S.cpu_pl.resize(size_t(V));
                for (int tok : S.extra_touched) S.extra_tab[size_t(tok)] = 0;
                S.extra_touched.clear();
            }

            auto add_extra_tok = [&](uint32_t tok) {
                if (int(tok) >= V) return;
                if (S.extra_tab[size_t(tok)] == 0) S.extra_touched.push_back(int(tok));
                ++S.extra_tab[size_t(tok)];
            };
            auto extra_count_for = [&](int j, int tok) -> int {
                int c = 0;
                for (int i = 1; i <= j; ++i)
                    if (int(node_tokens[size_t(i)]) == tok) ++c;
                return c;
            };
            auto extra_raw_for = [&](int j, uint32_t tok) -> float {
                const int base = (j - 1) * j / 2;
                for (int i = 1; i <= j; ++i) {
                    if (node_tokens[size_t(i)] == tok) {
                        if (gpu_ready) return p_samp_eraw[base + (i - 1)];
                        if (cpu_path)
                            return p_samp_full_logits[size_t(j) * size_t(V) + size_t(tok)];
                        return 0.0f;
                    }
                }
                return 0.0f;
            };
            auto build_sparse = [&](std::vector<std::pair<double, int32_t>>& cand,
                                    SampRowDist& dist) {
                dist = SampRowDist{};
                dist.sparse = true;
                if (cand.empty()) {
                    dist.Z = 0.0;
                    return;
                }
                auto better = [](const std::pair<double, int32_t>& a,
                                 const std::pair<double, int32_t>& b) {
                    if (a.first != b.first) return a.first > b.first;
                    return a.second < b.second;
                };
                std::sort(cand.begin(), cand.end(), better);
                const size_t n = cand.size();
                const double maxv = cand[0].first;
                std::vector<double> wts(n);
                double ztot = 0.0;
                for (size_t i = 0; i < n; ++i) {
                    const double wv =
                        std::exp((cand[i].first - maxv) / P.temperature);
                    wts[i] = wv;
                    ztot += wv;
                }
                size_t nkeep = n;
                if (P.top_p < 1.0) {
                    if (P.top_p <= 0.0) {
                        nkeep = 1;
                    } else {
                        const double target = P.top_p * ztot;
                        double cum = 0.0;
                        nkeep = n;
                        for (size_t i = 0; i < n; ++i) {
                            cum += wts[i];
                            if (cum >= target) {
                                nkeep = i + 1;
                                break;
                            }
                        }
                    }
                }
                double z = 0.0;
                dist.ids.reserve(nkeep);
                dist.weights.reserve(nkeep);
                for (size_t i = 0; i < nkeep; ++i) {
                    dist.ids.push_back(cand[i].second);
                    dist.weights.push_back(wts[i]);
                    z += wts[i];
                }
                dist.Z = z;
            };
            auto build_gpu_dist = [&](int j, SampRowDist& dist) {
                const EngRadixState& st = p_samp_state[j];
                std::vector<std::pair<double, int32_t>> cand;
                cand.reserve(size_t(st.c_gt) + size_t(st.tie_n) + size_t(j) + 4);
                for (uint32_t k = 0; k < st.c_gt; ++k) {
                    const size_t idx = size_t(j) * kSampGatherCap + k;
                    cand.emplace_back(double(samp_key_to_float_host(p_samp_ckey[idx])),
                                      p_samp_cid[idx]);
                }
                for (uint32_t k = 0; k < st.tie_n; ++k) {
                    const size_t idx = size_t(j) * kSampGatherCap + k;
                    cand.emplace_back(double(samp_key_to_float_host(p_samp_tkey[idx])),
                                      p_samp_tid[idx]);
                }
                // Replace base values of extra-prefix tokens and inject all
                // extra tokens (adjusted with the row's full draft-prefix
                // penalty count).
                for (auto& cd : cand) {
                    if (cd.second < 0 || cd.second >= V) continue;
                    const int ec = extra_count_for(j, cd.second);
                    if (ec > 0) {
                        const float raw = extra_raw_for(j, uint32_t(cd.second));
                        cd.first = samp_apply_penalties_host(
                            double(raw), p_samp_counts[size_t(cd.second)], ec,
                            P.repetition_penalty, P.presence_penalty, P.frequency_penalty);
                    }
                }
                for (int i = 1; i <= j; ++i) {
                    const uint32_t tok = node_tokens[size_t(i)];
                    if (int(tok) >= V) continue;
                    const int ec = extra_count_for(j, int(tok));
                    const float raw = extra_raw_for(j, tok);
                    const double adj = samp_apply_penalties_host(
                        double(raw), p_samp_counts[tok], ec, P.repetition_penalty,
                        P.presence_penalty, P.frequency_penalty);
                    bool found = false;
                    for (auto& cd : cand) {
                        if (cd.second == int32_t(tok)) {
                            cd.first = adj;
                            found = true;
                            break;
                        }
                    }
                    if (!found) cand.emplace_back(adj, int32_t(tok));
                }
                // Dedupe token ids (base list may contain the same id more
                // than once only in pathological tie paths; keep adjusted one).
                auto better = [](const std::pair<double, int32_t>& a,
                                 const std::pair<double, int32_t>& b) {
                    if (a.first != b.first) return a.first > b.first;
                    return a.second < b.second;
                };
                std::sort(cand.begin(), cand.end(), better);
                std::vector<std::pair<double, int32_t>> uniq;
                uniq.reserve(cand.size());
                for (auto& cd : cand) {
                    bool dup = false;
                    for (auto& u : uniq)
                        if (u.second == cd.second) {
                            dup = true;
                            break;
                        }
                    if (!dup) uniq.push_back(cd);
                }
                const size_t take = std::min<size_t>(uniq.size(), size_t(P.top_k));
                uniq.resize(take);
                build_sparse(uniq, dist);
            };
            auto build_cpu_dist = [&](int j, SampRowDist& dist) {
                const float* raw = p_samp_full_logits + size_t(j) * size_t(V);
                std::vector<float>& pl = S.cpu_pl;
                double max_pl = -std::numeric_limits<double>::infinity();
                for (int v = 0; v < V; ++v) {
                    const double val = samp_apply_penalties_host(
                        double(raw[v]), p_samp_counts[size_t(v)],
                        int(S.extra_tab[size_t(v)]), P.repetition_penalty,
                        P.presence_penalty, P.frequency_penalty);
                    const float pf = float(val);
                    pl[size_t(v)] = pf;
                    if (double(pf) > max_pl) max_pl = double(pf);
                }
                dist = SampRowDist{};
                dist.sparse = false;
                if (P.top_k == 0) {
                    dist.w.assign(size_t(V), 0.0);
                    double z = 0.0;
                    for (int v = 0; v < V; ++v) {
                        const double wv =
                            std::exp((double(pl[size_t(v)]) - max_pl) / P.temperature);
                        dist.w[size_t(v)] = wv;
                        z += wv;
                    }
                    if (P.top_p < 1.0)
                        dist.Z = samp_nucleus_filter_host(pl, dist.w, P.top_p, z);
                    else
                        dist.Z = z;
                } else {
                    const int kk = std::min(P.top_k, V);
                    std::vector<std::pair<float, int32_t>> arr(static_cast<size_t>(V));
                    for (int v = 0; v < V; ++v)
                        arr[size_t(v)] = {pl[size_t(v)], int32_t(v)};
                    auto better = [](const std::pair<float, int32_t>& a,
                                     const std::pair<float, int32_t>& b) {
                        if (a.first != b.first) return a.first > b.first;
                        return a.second < b.second;
                    };
                    if (kk < V) {
                        std::nth_element(arr.begin(), arr.begin() + kk, arr.end(), better);
                        arr.resize(size_t(kk));
                    }
                    std::sort(arr.begin(), arr.end(), better);
                    dist.w.assign(size_t(V), 0.0);
                    std::vector<double> cw(static_cast<size_t>(kk));
                    const double maxv = double(arr[0].first);
                    double ztot = 0.0;
                    for (int i = 0; i < kk; ++i) {
                        const double wv =
                            std::exp((double(arr[size_t(i)].first) - maxv) / P.temperature);
                        cw[size_t(i)] = wv;
                        ztot += wv;
                    }
                    size_t nkeep = size_t(kk);
                    if (P.top_p < 1.0) {
                        if (P.top_p <= 0.0) {
                            nkeep = 1;
                        } else {
                            const double target = P.top_p * ztot;
                            double cum = 0.0;
                            nkeep = size_t(kk);
                            for (int i = 0; i < kk; ++i) {
                                cum += cw[size_t(i)];
                                if (cum >= target) {
                                    nkeep = size_t(i + 1);
                                    break;
                                }
                            }
                        }
                    }
                    double z = 0.0;
                    for (size_t i = 0; i < nkeep; ++i) {
                        dist.w[size_t(arr[i].second)] = cw[i];
                        z += cw[i];
                    }
                    dist.Z = z;
                }
            };

            int acc = 0;
            uint32_t final_token = 0;
            bool decided = false;
            int last_extra_added = 0;
            for (int j = 0; j < m; ++j) {
                if (cpu_path) {
                    for (int k = last_extra_added + 1; k <= j; ++k)
                        add_extra_tok(node_tokens[size_t(k)]);
                    if (j > last_extra_added) last_extra_added = j;
                }
                SampRowDist dist;
                if (gpu_ready)
                    build_gpu_dist(j, dist);
                else
                    build_cpu_dist(j, dist);
                const uint32_t x = node_tokens[size_t(j + 1)];
                const double wx = dist.weight_of(int(x));
                const double u = S.rng.uniform();
                const bool accept = (dist.Z > 0.0) && (u < wx / dist.Z);
                if (accept) continue;
                acc = j;
                final_token = dist.sample(S.rng.uniform(), int(x));
                decided = true;
                break;
            }
            if (!decided) {
                if (cpu_path) {
                    for (int k = last_extra_added + 1; k <= m; ++k)
                        add_extra_tok(node_tokens[size_t(k)]);
                    last_extra_added = m;
                }
                SampRowDist dist;
                if (gpu_ready)
                    build_gpu_dist(m, dist);
                else
                    build_cpu_dist(m, dist);
                acc = m;
                final_token = dist.sample(S.rng.uniform(), -1);
            }
            if (cpu_path) {
                for (int tok : S.extra_touched) S.extra_tab[size_t(tok)] = 0;
                S.extra_touched.clear();
            }
            accepted = acc;
            final_tok = final_token;
            S.ms += secs_since(ts0) * 1000.0;
            ++S.calls;
            return true;
        } catch (const std::exception& ex) {
            if (!S.extra_touched.empty()) {
                for (int tok : S.extra_touched) S.extra_tab[size_t(tok)] = 0;
                S.extra_touched.clear();
            }
            err = ex.what();
            return false;
        }
    }

    void free_runtime() {
        SubProf::global().init_once();
        SubProf::global().dump("engine");
        if (rollback_stream) cudaStreamSynchronize(rollback_stream);
        if (aux_stream) cudaStreamSynchronize(aux_stream);
        if (stream) cudaStreamSynchronize(stream);
        samp_free_buffers();
        // P5J: free the shared prefill arena first and null every arena view so
        // module frees never release interior slices (decode overlay fields are
        // skipped via their overlaid flags).
        release_prefill_arena();
        // P5C-2 large-M prefill scratch (aliased views are nulled by their
        // owners / free helpers before the backing GDN/PLE buffers go away).
        prefill_dense_scratch_free(pf_dense);
        router_shared_scratch_free(rss_pf);
        hc_prefill_context_free(hc_pf);
        qsa_prefill_scratch_free(qctx);
        gdn_prefill_context_free(gdn_pf);
        if (pf_tap_buf) {
            cudaFree(pf_tap_buf);
            pf_tap_buf = nullptr;
        }
        pf_max_M = 0;
        last_forward_prefill = false;
        ple_context_free(pc);
        ple_gpu_context_free(ple_gpu);
        auto gd = [](cudaGraphExec_t& g) {
            if (g) { cudaGraphExecDestroy(g); g = nullptr; }
        };
        gd(graph_t1_lo); gd(graph_t1_hi); gd(graph_t8_lo); gd(graph_t8_hi);
        gd(graph_t8_spec_lo); gd(graph_t8_spec_hi);
        gd(graph_draft); gd(graph_sel); gd(graph_sel_t3); gd(graph_draft_sel);
        gd(graph_t1_tree_lo); gd(graph_t1_tree_hi);
        gd(graph_t2_tree_lo); gd(graph_t2_tree_hi);
        gd(graph_t3_tree_lo); gd(graph_t3_tree_hi);
        gd(graph_t4_tree_lo); gd(graph_t4_tree_hi);
        gd(graph_t8_tree_lo); gd(graph_t8_tree_hi);
        gd(graph_t16_tree_lo); gd(graph_t16_tree_hi);
        if (prof.npool > 0) {
            for (int i = 0; i < prof.npool; ++i) cudaEventDestroy(prof.pool[i]);
            prof.npool = 0;
        }
        if (stream) cudaStreamSynchronize(stream);
        dyn_free();
        spec_timing_free();
        if (cold_armed && cold) {
            cold_engine_disarm(cold);
            cold_armed = false;
        }
        if (cold) {
            cold_engine_free(cold);
            cold = nullptr;
        }
        // Phase 5E-1C: cold engine workers must be gone before freeing the
        // persistent MTP expert scale snapshot owned by MtpGpu.
        if (use_mtp || mtp_gpu.initialized) {
            mtp_gpu_free(mtp_gpu);
        }
        {
            auto dmf = [](auto*& p) {
                if (p) {
                    cudaFree(p);
                    p = nullptr;
                }
            };
            dmf(d_mtp_tgt_res); dmf(d_mtp_r_last); dmf(d_mtp_r_tmp);
            dmf(d_mtp_emb); dmf(d_mtp_tok_dev);
            if (p_mtp_emb_ring) { cudaFreeHost(p_mtp_emb_ring); p_mtp_emb_ring = nullptr; }
            if (p_mtp_tok) { cudaFreeHost(p_mtp_tok); p_mtp_tok = nullptr; }
            for (int i = 0; i < kMtpEmbRing; ++i) {
                if (mtp_emb_ev[i]) { cudaEventDestroy(mtp_emb_ev[i]); mtp_emb_ev[i] = nullptr; }
                mtp_emb_ev_ready[i] = false;
            }
            mtp_engine_scratch_bytes = 0;
            use_mtp = false;
        }
        gpu_moe_workspace_free(moe_ctx);
        hc_gpu_scratch_free(hc_scratch);
        dense_scratch_free(dense);
        lm_head_context_free(lhc);
        router_shared_scratch_free(rss);
        gdn_context_free(gctx);
        qsa_context_free(qctx);
        auto dcf = [](auto*& p) {
            if (p) {
                cudaFree(p);
                p = nullptr;
            }
        };
        dcf(d_res); dcf(d_mixed); dcf(d_attn_out); dcf(d_block);
        dcf(d_logprobs); dcf(d_targets);
        auto hcf = [](auto*& p) {
            if (p) {
                cudaFreeHost(p);
                p = nullptr;
            }
        };
        hcf(p_ids); hcf(p_weights); hcf(p_res_in); hcf(p_res_out);
        p_res_out_dev = nullptr;
        hcf(p_logprobs); hcf(p_argmax); hcf(p_is_host); hcf(p_targets);
        hcf(p_pos); hcf(p_ple_z);
        if (spec_enabled || df.loaded || gdn_rb.initialized || d_ple_hist_snap) {
            if (stream) cudaStreamSynchronize(stream);
            suffix.reset();
            suffix_upto = 0;
            cap_taps = false;
            cap_active = false;
            cap_tap_buf = nullptr;
            gdn_rb_token_save = nullptr;
            gdn_rb_save_T = 0;
            dflash2_free(df);
            gdn_rollback_free(gdn_rb);
            dcf(d_ple_hist_snap); dcf(d_ple_nvec_save);
            dcf(d_topk_ids); dcf(d_topk_vals); dcf(d_draft_start);
            dcf(d_tree_meta);
            hcf(p_topk_ids); hcf(p_topk_vals); hcf(p_hproj); hcf(p_noise_embed);
            if (p_tree_meta) {
                cudaFreeHost(p_tree_meta);
                p_tree_meta = nullptr;
            }
            mask_embed.clear();
            spec_enabled = false;
            spec_use_suffix = false;
            tree_pipeline = false;
        }
        if (rollback_stream) {
            cudaStreamDestroy(rollback_stream);
            if (aux_stream) cudaStreamDestroy(aux_stream);
            aux_stream = nullptr;
            for (int i = 0; i < Qwen4Config::kLayers; ++i) {
                if (ev_aux_fork[i]) { cudaEventDestroy(ev_aux_fork[i]); ev_aux_fork[i] = nullptr; }
                if (ev_aux_join[i]) { cudaEventDestroy(ev_aux_join[i]); ev_aux_join[i] = nullptr; }

            }
            rollback_stream = nullptr;
        }
        if (stream) {
            cudaStreamDestroy(stream);
            stream = nullptr;
        }
        if (d_partial_fp16) {
            cudaFree(d_partial_fp16);
            d_partial_fp16 = nullptr;
        }
        if (initialized) {
            free_qwen4_gpu(gpu);
            initialized = false;
        }
    }
};

CitrusEngine::CitrusEngine() : impl_(std::make_unique<Impl>()) {}
CitrusEngine::~CitrusEngine() { shutdown(); }

const EngineInfo& CitrusEngine::info() const { return impl_->info; }
const EngineOptions& CitrusEngine::options() const { return impl_->opts; }

bool CitrusEngine::init(const EngineOptions& opts, std::string& err) {
    Impl& M = *impl_;
    try {
        M.opts = opts;
        if (opts.hybrid_mode != "int8" && opts.hybrid_mode != "direct")
            throw std::runtime_error("hybrid_mode must be int8 or direct");
        if (opts.kv_mode == "int8") M.kv_mode = 0;
        else if (opts.kv_mode == "q4rot") M.kv_mode = 1;
        else if (opts.kv_mode == "k8v4rot") M.kv_mode = 2;
        else if (opts.kv_mode == "k6v4rot") M.kv_mode = 3;
        else if (opts.kv_mode == "k8v2rot") M.kv_mode = 4;
        else if (opts.kv_mode == "k6v2rot") M.kv_mode = 5;
        else if (opts.kv_mode == "k6v3rot") M.kv_mode = 6;
        else if (opts.kv_mode == "k5v3rot") M.kv_mode = 7;
        else throw std::runtime_error(
            "kv_mode must be int8, q4rot, k8v4rot, k6v4rot, k8v2rot, k6v2rot, k6v3rot or k5v3rot");
        if (opts.drafter != "none" && opts.drafter != "dflash2" &&
            opts.drafter != "dflash2+suffix" && opts.drafter != "mtp")
            throw std::runtime_error("drafter must be none, dflash2, dflash2+suffix, or mtp");
        if (opts.tap_mode < 0 || opts.tap_mode > 2)
            throw std::runtime_error("tap_mode must be 0 (post-layer HC mean), 1 (hc_mixed) or 2 (shifted hc_mixed)");
        M.use_mtp = (opts.drafter == "mtp");
        M.spec_enabled = (opts.drafter != "none");
        M.spec_use_suffix = (opts.drafter == "dflash2+suffix");
        // Resolve verification mode (P5B-3B): spec_tree auto = 1 with a
        // drafter; spec_tokens auto = 8 (T=4/16 require spec_tree=1).
        // spec_adaptive auto = 1 when spec_tree=1 && spec_tokens=8 (online
        // deterministic T=4/T=8 switching); 0 locks fixed T; explicit
        // --spec-tokens 4 locks fixed T=4.
        int resolved_tree = opts.spec_tree;
        int resolved_tokens = opts.spec_tokens;
        int resolved_adaptive = opts.spec_adaptive;
        if (M.use_mtp) {
            // Phase 5E-1C: native MTP drafter (K=1..3, verify T=K+1 in 2..4).
            if (opts.mtp_steps < 1 || opts.mtp_steps > 3)
                throw std::runtime_error("mtp_steps must be 1..3");
            resolved_tree = 1;
            resolved_tokens = opts.mtp_steps + 1;
            resolved_adaptive = 0;
            M.opts.mtp_steps = opts.mtp_steps;
        } else {
        if (resolved_tree == -1) resolved_tree = M.spec_enabled ? 1 : 0;
        if (resolved_tree != 0 && resolved_tree != 1)
            throw std::runtime_error("spec_tree must be 0 or 1 (-1 = auto)");
        if (!M.spec_enabled) resolved_tree = 0;
        // P5E-2: tree_pipeline must be resolved BEFORE the adaptive checks
        // below (it previously sat after them, breaking --spec-adaptive 1 and
        // auto-adaptive for dflash2 / dflash2+suffix).
        const bool is_tree = M.spec_enabled && (resolved_tree == 1);
        M.tree_pipeline = is_tree;
        if (resolved_tokens == 0) resolved_tokens = 8;
        if (resolved_tokens != 4 && resolved_tokens != 8 && resolved_tokens != 16)
            throw std::runtime_error("spec_tokens must be 4, 8 or 16 (0 = auto)");
        if (resolved_tree == 0 && resolved_tokens != 8)
            throw std::runtime_error("spec_tokens=4/16 requires spec_tree=1");
        if (resolved_adaptive == -1)
            resolved_adaptive = (M.tree_pipeline && resolved_tokens == 8) ? 1 : 0;
        if (resolved_adaptive != 0 && resolved_adaptive != 1)
            throw std::runtime_error("spec_adaptive must be 0 or 1 (-1 = auto)");
        if (resolved_adaptive && (!M.tree_pipeline || resolved_tokens != 8))
            throw std::runtime_error("spec_adaptive=1 requires spec_tree=1 and spec_tokens=8");
        }
        M.opts.spec_tree = resolved_tree;
        M.opts.spec_tokens = resolved_tokens;
        M.tree_pipeline = M.spec_enabled && resolved_tree == 1;
        M.opts.spec_adaptive = resolved_adaptive;
        M.info.spec_tree = resolved_tree;
        M.info.spec_tokens = resolved_tokens;
        M.info.spec_adaptive = resolved_adaptive;
        M.info.tree_pipeline = M.tree_pipeline;
        if (opts.hot_cap < 0 || opts.hot_cap > Qwen4Config::kExperts)
            throw std::runtime_error("hot_cap must be 1..256 (0 = auto default)");
        // P5C-1: INT8 paged KV+indexer cache (1360 B/token/layer, 106.25 MiB
        // at 8K vs 200 MiB FP16) would lift the auto spec hot_cap 221 -> 223
        // under the reduced fixed footprint. The locked expert profile's PPL
        // at hot_cap 222/223 is 2.91700670 / 2.91320545 (> 2.9111 gate), so
        // legacy KV modes keep the auto spec hot_cap capped at 221. P5I-1:
        // default KV mode is k6v4rot (kv_mode=3); the planner picks hot_cap
        // 223/8K (PPL 2.9100, free 126.1 MiB), 216/64K (PPL 2.9089, free
        // 82.1 MiB) and 207/128K (PPL 2.9092, free 94.1 MiB). Plain
        // --drafter none keeps the full planner cap (no spec PPL gate).
        const int eff_hot_cap =
            opts.hot_cap > 0
                ? opts.hot_cap
                : (M.spec_enabled
                       ? (M.kv_mode >= kQsaKvK6V4Rot ? Qwen4Config::kExperts : 221)
                       : Qwen4Config::kExperts);
        if (opts.max_T != 16) throw std::runtime_error("max_T must be 16");
        if (opts.prefill_chunk < 1 || opts.prefill_chunk > 4096)
            throw std::runtime_error("prefill_chunk must be 1..4096");
        // Phase 8D: large-M prefill scratch (17..4096 tokens); T<=16 paths keep
        // the decode-only allocations (no prefill arena at all).
        M.pf_max_M = opts.prefill_chunk > 16 ? ((opts.prefill_chunk + 7) / 8) * 8 : 0;
        if (M.pf_max_M < 0 || M.pf_max_M > 4096)
            throw std::runtime_error("prefill max_M out of range");
        size_t rows = M.pf_max_M > 16 ? size_t(M.pf_max_M) : 16;
        int pm_sub = int(std::min<size_t>(rows, 512));
        M.info = EngineInfo();
        M.info.model_dir = opts.model_dir;
        M.info.hybrid_mode = opts.hybrid_mode;
        M.info.kv_mode = opts.kv_mode;
        M.info.drafter = opts.drafter;
        M.info.tap_mode = opts.tap_mode;
        M.info.spec_tree = M.opts.spec_tree;
        M.info.spec_tokens = M.opts.spec_tokens;
        M.info.spec_adaptive = M.opts.spec_adaptive;
        M.info.tree_pipeline = M.tree_pipeline;

        double mtp_load_acc = 0.0;
        const auto ts0 = Clock::now();
        if (!load_qwen4_schema(opts.model_dir, M.model, err)) return false;
        M.info.schema_s = secs_since(ts0);

        // L1: GGUF PLE n-gram mmap page advice + optional background startup
        // prefault. The Q8_0 n-gram table is a 21.76 GiB uniformly random
        // 136 B-row region; file-backed MADV_HUGEPAGE turns cold faults into
        // multi-MiB readahead, so clear it and use MADV_RANDOM. "read"
        // additionally streams the file range into the OS page cache on
        // background threads while the rest of engine init runs (joined before
        // init returns / /health). Mathematically a pure cache warm-up.
        struct PlePrefetchOutcome {
            bool started = false;
            bool ok = false;
            bool skipped = false;
            size_t bytes = 0;
            size_t resident_bytes = 0;
            double resident_frac = 0.0;
            double ms = 0.0;
            int threads = 0;
            std::string mode;
            std::string err;
            bool mlock_tried = false;
            bool mlock_ok = false;
            size_t mlock_bytes = 0;
            std::string mlock_err;
        } ple_pref;
        struct PleJoinGuard {
            std::thread t;
            ~PleJoinGuard() {
                if (t.joinable()) t.join();
            }
        } ple_join;
        if (M.model.format == ModelFormat::GGUF && M.model.ngram.q8_rows != nullptr) {
            std::string ple_mode = opts.ple_ngram_prefetch;
            if (ple_mode.empty()) {
                const char* pe = std::getenv("Q4_PLE_PREFETCH");
                ple_mode = (pe && *pe) ? pe : "random";
            }
            ple_pref.mode = ple_mode;
            static constexpr const char* kNgName = "per_layer_token_embd.weight";
            if (ple_mode == "random" || ple_mode == "read" || ple_mode == "prefetch") {
                if (!M.model.gguf.file.advise_tensor_mapping(
                        kNgName, GgufFile::GgufMmapAdvice::Random)) {
                    std::fprintf(stderr, "[ple-prefetch] warn: MADV_RANDOM advise failed\n");
                    std::fflush(stderr);
                }
            } else if (ple_mode == "willneed") {
                if (!M.model.gguf.file.advise_tensor_mapping(
                        kNgName, GgufFile::GgufMmapAdvice::WillNeed)) {
                    std::fprintf(stderr, "[ple-prefetch] warn: MADV_WILLNEED advise failed\n");
                    std::fflush(stderr);
                }
            }
            if (ple_mode == "read" || ple_mode == "prefetch") {
                int threads = 8;
                if (const char* te = std::getenv("Q4_PLE_PREFETCH_THREADS")) {
                    const int v = std::atoi(te);
                    if (v > 0) threads = std::min(v, 16);
                }
                ple_pref.started = true;
                ple_pref.threads = threads;
                ple_join.t = std::thread([&ple_pref, &M, threads]() {
                    const auto t0 = Clock::now();
                    GgufFile::GgufPrefetchResult res = M.model.gguf.file.prefetch_tensor_pages(
                        kNgName, threads, size_t(8) << 20, true);
                    ple_pref.ok = res.ok;
                    ple_pref.skipped = res.skipped_resident;
                    ple_pref.bytes = res.bytes;
                    ple_pref.resident_bytes = res.resident_bytes;
                    ple_pref.resident_frac = res.resident_frac;
                    ple_pref.err = res.err;
                    ple_pref.ms = secs_since(t0) * 1000.0;
                });
            }
        } else if (M.model.format == ModelFormat::EXL3 && M.model.ngram_file &&
                   !M.model.ngram.shard_rows.empty()) {
            // W5A: EXL3 PLE n-gram shards live in ngram_embedding.safetensors
            // (128 x ~155 MiB). Apply the same MADV_RANDOM + background warm
            // read as GGUF so random n-gram rows never pay per-request cold
            // page faults (the 4K fixed overhead).
            std::string ple_mode = opts.ple_ngram_prefetch;
            if (ple_mode.empty()) {
                const char* pe = std::getenv("Q4_PLE_PREFETCH");
                ple_mode = (pe && *pe) ? pe : "random";
            }
            ple_pref.mode = ple_mode;
            if (ple_mode == "random" || ple_mode == "read" || ple_mode == "prefetch") {
                if (!advise_qwen4_ngram_mapping(M.model, false)) {
                    std::fprintf(stderr, "[ple-prefetch] warn: MADV_RANDOM advise failed\n");
                    std::fflush(stderr);
                }
            } else if (ple_mode == "willneed") {
                if (!advise_qwen4_ngram_mapping(M.model, true)) {
                    std::fprintf(stderr, "[ple-prefetch] warn: MADV_WILLNEED advise failed\n");
                    std::fflush(stderr);
                }
            }
            const char* mle = std::getenv("Q4_PLE_MLOCK");
            const bool use_mlock = !(mle && std::string(mle) == "0");
            if (ple_mode == "read" || ple_mode == "prefetch" || use_mlock) {
                int threads = 8;
                if (const char* te = std::getenv("Q4_PLE_PREFETCH_THREADS")) {
                    const int v = std::atoi(te);
                    if (v > 0) threads = std::min(v, 16);
                }
                const bool do_read = (ple_mode == "read" || ple_mode == "prefetch");
                ple_pref.started = true;
                ple_pref.threads = threads;
                ple_pref.mlock_tried = use_mlock;
                ple_join.t = std::thread([&ple_pref, &M, threads, do_read, use_mlock]() {
                    const auto t0 = Clock::now();
                    if (do_read) {
                        NgramPrefetchResult res =
                            prefetch_qwen4_ngram(M.model, threads, size_t(8) << 20, true);
                        ple_pref.ok = res.ok;
                        ple_pref.skipped = res.skipped;
                        ple_pref.bytes = res.bytes;
                        ple_pref.resident_bytes = res.resident_bytes;
                        ple_pref.resident_frac = res.resident_frac;
                        ple_pref.err = res.err;
                        ple_pref.ms = secs_since(t0) * 1000.0;
                    }
                    if (use_mlock) {
                        size_t lb = 0;
                        std::string le;
                        ple_pref.mlock_ok =
                            lock_qwen4_ngram_mapping(M.model, lb, le);
                        ple_pref.mlock_bytes = lb;
                        ple_pref.mlock_err = le;
                        if (!ple_pref.ok) {
                            ple_pref.bytes = lb;
                            ple_pref.ms = secs_since(t0) * 1000.0;
                        }
                    }
                });
            }
        } else {
            ple_pref.mode = "skip";
        }
        // Wave 4A: the mapped cold doorbell holds 16384 routes / 2048 tokens,
        // so non-GGUF (cold experts present) runs the full M<=2048 large-M
        // path. Wave 8A P5: GGUF Q3_K allows --chunk 4096 while all experts
        // are hot (<=128K); the runtime cold clamp falls back to 2048 once a
        // cold expert is active, and contexts with cold_per_layer>0 clamp below.
        if (M.pf_max_M > kColdMaxTokens && M.model.format != ModelFormat::GGUF) {
            M.opts.prefill_chunk = kColdMaxTokens;
            M.pf_max_M = ((M.opts.prefill_chunk + 7) / 8) * 8;
            rows = size_t(M.pf_max_M);
            pm_sub = int(std::min<size_t>(rows, 512));
        }
        if (M.use_mtp && M.model.format == ModelFormat::GGUF)
            throw std::runtime_error("--drafter mtp is not supported for GGUF models");
        if (M.use_mtp) {
            const auto tm0 = Clock::now();
            if (!load_mtp_schema(opts.model_dir, M.mtp_model, err)) return false;
            mtp_load_acc = secs_since(tm0);
        }

        // Optional expert-usage histogram for frequency-pinned placement.
        if (!opts.expert_profile.empty()) {
            std::ifstream pf(opts.expert_profile, std::ios::binary | std::ios::ate);
            if (!pf) {
                err = "cannot open expert profile: " + opts.expert_profile;
                return false;
            }
            const std::streamoff sz = pf.tellg();
            const size_t want = size_t(Qwen4Config::kLayers) * 256 * sizeof(uint64_t);
            if (sz != std::streamoff(want)) {
                err = "expert profile size mismatch: expected " + std::to_string(want) +
                      " bytes, got " + std::to_string(sz);
                return false;
            }
            pf.seekg(0);
            M.placement_profile.resize(size_t(Qwen4Config::kLayers) * 256);
            if (!pf.read(reinterpret_cast<char*>(M.placement_profile.data()), sz)) {
                err = "expert profile read failed";
                return false;
            }
            M.expert_profile_loaded = true;
        }

        // P5B-3B: DFlash2 default is now selective Q8_0 (hidden,k,v,aconv,
        // mconv) + Q4_0 rest + Q8 fc. It still saves ~110 MiB vs the legacy
        // all-Q8_0 draft, but costs 7.5 MiB more than the P5B-3A Q4_0 build,
        // which would leave the planner's 32 MiB headroom check at only
        // ~39 MiB (even though actual free_after_init stays ~66 MiB). Credit
        // the saved draft bytes plus a 16 MiB graph headroom allowance so the
        // auto planner keeps hot_cap 213/256 while capturing the T=4 + T=8
        // tree graphs and keeping free_after_init >= 64 MiB. Q4_DFLASH2_Q8=1
        // (A/B) has saved == 0 and keeps the old 512 MiB reserve (hot_cap 211).
        // Plain --drafter none loads no DFlash2 draft weights, GDN rollback
        // snapshots, or PLE rollback buffers: reserve only the runtime CUDA
        // graph / allocator headroom (128 MiB covers the measured ~75 MiB
        // non-spec graph+misc usage and keeps free_after_init >= 64 MiB),
        // allowing the auto planner to claim hot_cap 216-217/256.
        // P5B-5 (tree root-commit rollback): tree mode no longer allocates the
        // per-layer GDN rec_state/conv_state snapshots (30 * (32*128*128 +
        // 24576) * 4 B; spec_rollback_bytes 77.15 -> 14.34 MiB) and so saves
        // ~62.8 MiB of actual runtime VRAM (free_after_init rises ~63 MiB).
        // That freed snapshot headroom is deliberately NOT credited to the
        // auto hot_cap reserve: crediting even just the 13.8 MiB GDN snapshot
        // bytes lifts the planner 221 -> 222, and with the locked expert
        // profile the full 8x2048 PPL at hot_cap=222 is 2.91700670 (> 2.9111
        // gate), vs 2.90561363 at hot_cap=221 (identical to P5B-4). With the
        // 62.8 MiB saving, auto hot_cap stays 221 while free_after_init grows
        // to ~171 MiB adaptive (~187 MiB fixed T=8).
        uint64_t reserve_eff = opts.reserve_bytes;
        if (opts.hot_cap <= 0) {
            if (!M.spec_enabled) {
                reserve_eff = 128ull << 20;
            } else if (M.use_mtp) {
                // Phase 5E-1C: no DFlash2 draft loaded; keep full reserve.
            } else {
                const uint64_t full = dflash2_weight_bytes_estimate(true);
                const uint64_t cur = dflash2_weight_bytes_estimate(false);
                const uint64_t saved = full > cur ? (full - cur) : 0;
                constexpr uint64_t kSpecGraphHeadroom = 16ull << 20;
                const uint64_t credit = saved > 0 ? (saved + kSpecGraphHeadroom) : 0;
                reserve_eff = reserve_eff > credit ? (reserve_eff - credit) : 0;
            }
        }
        // P5B-4 locked dense layout (VramPlanConfig defaults): GDN qkvz Q4_0,
        // GDN out Q5_0, QSA q/k/v Q6_0, QSA o Q5_0 (-525 MiB vs all-Q8).
        // Phase 8E O2: resolve elastic VMM KV cache (default on; --elastic-kv 0
        // or Q4_ELASTIC_KV=0 disables; MTP drafter keeps the legacy flat path).
        bool elastic_on = true;
        if (const char* ee = std::getenv("Q4_ELASTIC_KV")) {
            if (ee[0] == '0') elastic_on = false;
            else if (ee[0] == '1') elastic_on = true;
        }
        if (opts.elastic_kv == 0) elastic_on = false;
        else if (opts.elastic_kv == 1) elastic_on = true;
        if (M.use_mtp) elastic_on = false;
        M.opts.elastic_kv = elastic_on ? 1 : 0;
        VramPlanConfig vcfg;
        vcfg.max_ctx_tokens = opts.max_ctx_tokens;
        vcfg.kv_page_size = 128;
        vcfg.max_seqs = 1;
        vcfg.max_T = opts.max_T;
        vcfg.hot_experts_per_layer_cap = eff_hot_cap;
        vcfg.enforce_headroom = (opts.hot_cap <= 0);
        vcfg.reserve_bytes = reserve_eff;
        vcfg.usable_vram_bytes = 0;
        vcfg.expert_freq_profile = M.expert_profile_loaded ? M.placement_profile.data() : nullptr;
        vcfg.use_mtp = M.use_mtp;
        vcfg.kv_mode = M.kv_mode;
        vcfg.elastic_kv = elastic_on;
        vcfg.elastic_initial_tokens = 16384;
        // Phase 7B-2: GGUF-only dense packing spec (env override for sweeps).
        // EXL3 keeps the locked 4565 VramPlanConfig defaults untouched.
        if (M.model.format == ModelFormat::GGUF) {
            const char* env_spec = std::getenv("Q4_GGUF_DENSE_SPEC");
            const char* spec = (env_spec && env_spec[0]) ? env_spec : kGgufDenseSpecDefault;
            if (!parse_dense_spec(spec, vcfg))
                throw std::runtime_error(
                    std::string("invalid Q4_GGUF_DENSE_SPEC (want 4 digits of 4/5/6/8): ") +
                    spec);
        }
        M.info.dense_spec = dense_spec_string(vcfg);

        const auto tl0 = Clock::now();
        if (!load_qwen4_gpu(M.model, vcfg, M.gpu, &M.info.load, err)) return false;
        M.initialized = true;
        M.info.load_wall_s = secs_since(tl0);
        M.plan = M.gpu.plan;
        if (M.plan.kv_mode != M.kv_mode) throw std::runtime_error("planner kv_mode mismatch");
        M.hot_per_layer = M.plan.hot_per_layer;
        M.cold_per_layer = M.plan.cold_per_layer;
        M.elastic_active = M.plan.elastic_kv;
        M.elastic_cold_cap = M.plan.elastic_cold_cap;
        M.elastic_hot_floor = M.plan.elastic_hot_floor;
        M.elastic_base_hot = M.plan.hot_per_layer;
        M.cold_stride = M.elastic_active ? M.plan.elastic_cold_cap : M.plan.cold_per_layer;
        M.opts.hot_cap = M.hot_per_layer;  // resolved auto cap (or explicit) for reporting
        M.pages_per_layer = M.plan.kv_pages_per_layer;
        M.info.hot_per_layer = M.hot_per_layer;
        M.info.cold_per_layer = M.cold_per_layer;
        M.info.ctx_tokens = M.plan.ctx_tokens;
        M.info.kv_pages_per_layer = M.pages_per_layer;
        M.info.total_tensors = int(M.model.total_tensors);
        // Safety: the mapped CPU cold-expert doorbell caps per-chunk cold
        // routes at M<=2048 (16384 entries). GGUF normally keeps all 256
        // experts hot (cold_per_layer == 0, full M=2048); very large contexts
        // (e.g. 256K) lower hot_cap and introduce cold experts, which now run
        // the full M=2048 path within the expanded doorbell capacity.
        if (M.cold_per_layer > 0 && M.pf_max_M > kColdMaxTokens) {
            M.opts.prefill_chunk = kColdMaxTokens;
            M.pf_max_M = kColdMaxTokens;
            rows = size_t(M.pf_max_M);
            pm_sub = int(std::min<size_t>(rows, 512));
        }
        M.info.free_before = M.info.load.mem_free_before;
        M.info.free_after_load = M.info.load.mem_free_after;
        M.info.total_vram = M.info.load.mem_total;
        // GGUF Q3_K loads with >1 GiB free: use 1024-token dense slices;
        // elastic EXL3 (572 MiB free) keeps 512-token slices to preserve KV
        // headroom / hot-expert residency.
        M.pf_slice = (M.model.format == ModelFormat::GGUF &&
                      M.info.free_after_load >= (900ull << 20))
                         ? (opts.prefill_chunk >= 4096 ? 2048 : 1024)
                         : 512;
        pm_sub = int(std::min<size_t>(rows, size_t(M.pf_slice)));
        M.info.dense_arena = M.plan.dense_total_bytes;
        M.info.lm_arena = M.plan.lm_head_bytes;
        M.info.kv_arena = M.plan.kv_cache_bytes;
        M.info.gdn_state = M.plan.gdn_state_bytes;
        M.info.hot_arena = M.plan.hot_experts_bytes;
        M.info.cold_host_bytes = M.gpu.cold_bytes;
        M.info.cold_pinned = M.gpu.cold_pinned;
        M.info.arena_total = M.plan.dense_total_bytes + M.plan.lm_head_bytes +
                             M.plan.kv_cache_bytes + M.plan.gdn_state_bytes +
                             M.plan.hot_experts_bytes;
        M.info.elastic_kv = M.plan.elastic_kv;
        M.info.elastic_initial_tokens = M.plan.elastic_initial_tokens;
        M.info.elastic_hot_floor = M.plan.elastic_hot_floor;
        M.info.elastic_cold_cap = M.plan.elastic_cold_cap;
        M.info.elastic_kv_initial_bytes = M.plan.elastic_kv_initial_bytes;
        M.info.elastic_kv_full_bytes = M.plan.kv_cache_bytes;
        M.info.elastic_hot_mapped_bytes = M.plan.elastic_hot_mapped_bytes;
        M.info.cuda_graph_requested = opts.cuda_graph;
        M.info.cuda_graph_enabled = false;
        M.info.expert_profile_loaded = M.expert_profile_loaded;
        M.info.cuda_graph_note =
            "P2c: T=1 decode CUDA graphs (A=layer0, B=layers1..39+head+lm_head+"
            "argmax, lo/hi indexer-pool variants); PLE host join between A/B.";

        // P5B-3B: scope verify-only GDN buffers to the resolved max verify T:
        // adaptive T=4/T=8 (or fixed T=4/8) uses at most 3 tree branch slots
        // (a tree of <=8 nodes has <=3 branch points) and only needs compact
        // tree rollback rows instead of the legacy 4-slot / 16-node / linear
        // buffers; T=16 / linear modes keep the full sizes. This recovers the
        // ~9.6 MiB needed for free_after_init >= 64 MiB with both T=4 and T=8
        // tree graphs captured at hot_cap 213 without touching the Q8 draft.
        const int spec_max_T =
            M.tree_pipeline ? (M.opts.spec_adaptive ? 16 : M.opts.spec_tokens) : 8;
        const int tree_branch_slots =
            (M.spec_enabled && M.tree_pipeline && spec_max_T >= 16) ? 4 : 3;
        ENG_CUDA_TRY(cudaStreamCreateWithFlags(&M.stream, cudaStreamNonBlocking));
        ENG_CUDA_TRY(cudaStreamCreateWithFlags(&M.rollback_stream, cudaStreamNonBlocking));
        ENG_CUDA_TRY(cudaStreamCreateWithFlags(&M.aux_stream, cudaStreamNonBlocking));
        for (int i = 0; i < Qwen4Config::kLayers; ++i) {
            ENG_CUDA_TRY(cudaEventCreateWithFlags(&M.ev_aux_fork[i], cudaEventDisableTiming));
            ENG_CUDA_TRY(cudaEventCreateWithFlags(&M.ev_aux_join[i], cudaEventDisableTiming));

        }
        if (!dense_scratch_init(M.dense, 16, 4096, M.stream, err)) throw std::runtime_error(err);
        M.dense.need_rowmajor = false;  // Qwen4 dense weights are all packed mma layout
        if (!lm_head_context_init(M.lhc, 16, M.stream, err)) throw std::runtime_error(err);
        if (!router_shared_scratch_init(M.rss, 16, M.stream, err)) throw std::runtime_error(err);
        if (!gdn_context_init(M.gctx, 16, M.stream, err, tree_branch_slots))
            throw std::runtime_error(err);
        if (!qsa_context_init(M.qctx, 16, M.plan.ctx_tokens, M.stream, err)) throw std::runtime_error(err);
        M.qctx.kv_mode = M.kv_mode;
        if (!hc_gpu_scratch_init(M.hc_scratch, 16, M.stream, err)) throw std::runtime_error(err);
        if (!gpu_moe_workspace_init(M.moe_ctx, M.stream, err)) throw std::runtime_error(err);
        M.build_hc_contexts();

        // PLE Engram host context (model mmap views) + GPU PLE scratch.
        const int ple_max_T = int(rows > 16 ? rows : 16);
        if (!ple_context_init(M.pc, M.model, ple_max_T, opts.ple_threads, err))
            throw std::runtime_error(err);
        if (!ple_gpu_context_init(M.ple_gpu, 16, M.stream, err)) throw std::runtime_error(err);
        if (M.pf_max_M > 0) {
            // P5J: shared prefill arena is allocated/bound after decode modules
            // and the spec/MTP scratch exist (setup_prefill_arena below).
            // P5L-4: router/shared compute scratch stays sized <=512 sub-slice
            // while route arrays span the full pf_max_M chunk.
            if (!router_shared_scratch_init(M.rss_pf, pm_sub, M.stream, err, M.pf_max_M))
                throw std::runtime_error(err);
        }
        M.emb_tmp.assign(2048, 0.0f);

        // Pooled cold-expert views ordered by the loader's cold slot maps.
        // When no cold/MTP slots exist (e.g. GGUF at 8K/64K/128K: all 256
        // experts hot), skip the cold engine entirely (no threads, no pool).
        // Dynamic hot-expert promotion requires a cold engine, so disable it
        // for GGUF and for cold == 0.
        if (M.gpu.is_gguf || M.cold_per_layer == 0) M.opts.dynamic_hot = false;
        const int n_cold = 40 * M.cold_stride;
        const int mtp_slots = M.use_mtp ? 256 : 0;
        const int n_total_slots = n_cold + mtp_slots;
        if (n_total_slots > 0) {
            M.cold_experts.assign(size_t(n_total_slots), ExpertHost{});
            if (M.gpu.is_gguf) {
                // Phase 7B: GGUF cold experts were pre-packed H*W*H into the
                // INT8-VNNI host pool by the loader. Synthesize 4-bit-view-free
                // ExpertHost entries whose suh/svh are fp16 ones (0x3C00), so
                // the cold engine's built-in FWHT128 cancels the packing
                // transform and evaluates the exact dequantized GGUF linear.
                M.gguf_unit_f16.assign(2048, uint16_t(0x3C00));
                for (int il = 0; il < 40; ++il) {
                    for (int cs = 0; cs < M.cold_stride; ++cs) {
                        ExpertHost& eh =
                            M.cold_experts[size_t(il * M.cold_stride) + size_t(cs)];
                        eh.gate.I = 2048;
                        eh.gate.O = 512;
                        eh.gate.suh = M.gguf_unit_f16.data();
                        eh.gate.svh = M.gguf_unit_f16.data();
                        eh.up = eh.gate;
                        eh.down.I = 512;
                        eh.down.O = 2048;
                        eh.down.suh = M.gguf_unit_f16.data();
                        eh.down.svh = M.gguf_unit_f16.data();
                    }
                }
            } else {
                if (M.gpu.cold_slot_map_host.size() != size_t(40) * 256)
                    throw std::runtime_error("missing cold slot map");
                for (int il = 0; il < 40; ++il) {
                    for (int orig = 0; orig < 256; ++orig) {
                        const int16_t cs =
                            M.gpu.cold_slot_map_host[size_t(il) * 256 + size_t(orig)];
                        if (cs >= 0 && cs < M.cold_stride) {
                            M.cold_experts[size_t(il * M.cold_stride) + size_t(cs)] =
                                M.model.experts[size_t(il) * Qwen4Config::kExperts +
                                                size_t(orig)];
                        }
                    }
                }
            }
            if (M.use_mtp) {
                // Phase 5E-1C: append 256 layer-40 MTP expert views + a contiguous
                // extended pinned INT8 pool (trunk slots [0,n_cold), MTP [n_cold,+256)).
                for (int e = 0; e < 256; ++e)
                    M.cold_experts[size_t(n_cold + e)] = M.mtp_model.experts[size_t(e)];
                const size_t w_per = kInt8WeightBytesPerExpert;
                const size_t meta_per = size_t(kInt8MetaEntriesPerExpert);
                const size_t trunk_n = size_t(n_cold);
                const size_t total_n = size_t(n_total_slots);
                const size_t new_bytes = total_n * kInt8ExpertBytes;
                bool npinned = false, nreg = false;
                void* nraw = alloc_cold_host_arena(new_bytes, npinned, nreg);
                if (!nraw) throw std::runtime_error("MTP extended cold pool allocation failed");
                int8_t* nw = reinterpret_cast<int8_t*>(nraw);
                uint16_t* ns = reinterpret_cast<uint16_t*>(
                    reinterpret_cast<uint8_t*>(nraw) + total_n * w_per);
                int16_t* nr = reinterpret_cast<int16_t*>(
                    reinterpret_cast<uint8_t*>(nraw) + total_n * w_per +
                    total_n * meta_per * sizeof(uint16_t));
                if (trunk_n > 0) {
                    std::memcpy(nw, M.gpu.cold_w, trunk_n * w_per);
                    std::memcpy(ns, M.gpu.cold_scales, trunk_n * meta_per * sizeof(uint16_t));
                    std::memcpy(nr, M.gpu.cold_rowsums, trunk_n * meta_per * sizeof(int16_t));
                }
                free_cold_host_arena(M.gpu.cold_w, M.gpu.cold_pinned, M.gpu.cold_registered);
                M.gpu.cold_w = nw;
                M.gpu.cold_scales = ns;
                M.gpu.cold_rowsums = nr;
                M.gpu.cold_pinned = npinned;
                M.gpu.cold_registered = nreg;
                M.gpu.cold_bytes = new_bytes;
                M.info.cold_host_bytes = M.gpu.cold_bytes;
                M.info.mtp_host_bytes = uint64_t(256) * kInt8ExpertBytes;
            }
            if (M.gpu.is_gguf) {
                // Phase 7B-2d2: GGUF cold experts use the row-major FP16 host
                // pool loaded by load_qwen4_gpu_gguf (no INT8-VNNI pool).
                // Phase 8E O2: when all experts start hot (elastic 256/256 at
                // 256K), defer cold-engine creation + graph recapture until the
                // first actual tail eviction (zero steady-state overhead).
                const bool lazy_gguf_cold =
                    (M.elastic_active && M.cold_per_layer == 0 && M.elastic_cold_cap > 0 &&
                     !M.use_mtp);
                if (lazy_gguf_cold) {
                    M.elastic_lazy_cold = true;
                } else if (!cold_engine_init_pool_fp16_ext(
                               M.cold, M.cold_experts.data(), n_total_slots, nullptr, nullptr,
                               nullptr, false, M.gpu.cold_fp16, n_cold, mtp_slots, err)) {
                    throw std::runtime_error("cold_engine_init_pool_fp16_ext: " + err);
                }
            } else {
                if (!cold_engine_init_pool_ext(M.cold, M.cold_experts.data(), n_total_slots,
                                               reinterpret_cast<const int8_t*>(M.gpu.cold_w),
                                               M.gpu.cold_scales, M.gpu.cold_rowsums, true,
                                               n_cold, mtp_slots, err))
                    throw std::runtime_error("cold_engine_init_pool_ext: " + err);
            }
        } else {
            M.cold_experts.clear();
            M.cold = nullptr;
        }
        M.dyn_init();
        M.elastic_bind_callbacks();

        // Device scratch buffers (resized to the prefill chunk when chunk > 16).
        ENG_CUDA_TRY(cudaMalloc(&M.d_partial_fp16, sizeof(int)));
        ENG_CUDA_TRY(cudaMemset(M.d_partial_fp16, 0, sizeof(int)));
        M.partial_fp16_host = 0;
        ENG_CUDA_TRY(cudaMalloc(&M.d_res, rows * 8192 * sizeof(float)));
        ENG_CUDA_TRY(cudaMalloc(&M.d_mixed, rows * 2048 * sizeof(float)));
        if (M.pf_max_M <= 0)
            ENG_CUDA_TRY(cudaMalloc(&M.d_attn_out, rows * 2048 * sizeof(float)));
        ENG_CUDA_TRY(cudaMalloc(&M.d_block, rows * 2048 * sizeof(float)));
        ENG_CUDA_TRY(cudaMalloc(&M.d_logprobs, rows * sizeof(float)));
        ENG_CUDA_TRY(cudaMalloc(&M.d_targets, rows * sizeof(int32_t)));

        // Pinned host staging.
        auto pal = [](auto** p, size_t bytes) {
            void* raw = nullptr;
            cudaError_t e = cudaHostAlloc(&raw, bytes, cudaHostAllocPortable);
            if (e != cudaSuccess) throw std::runtime_error(std::string("cudaHostAlloc: ") + cudaGetErrorString(e));
            *p = reinterpret_cast<std::remove_reference_t<decltype(*p)>>(raw);
        };
        pal(&M.p_ids, size_t(kColdMaxEntries) * sizeof(int32_t));
        pal(&M.p_weights, size_t(kColdMaxEntries) * sizeof(float));
        pal(&M.p_res_in, rows * 8192 * sizeof(float));
        {
            // P5L-4: slice-1 prefill taps (rows 512..T-1, compacted at row 0)
            // are captured into this mapped-pinned buffer and copied back to
            // pf_tap_buf for projection in run_gen.
            void* raw = nullptr;
            cudaError_t e = cudaHostAlloc(&raw, rows * 10240 * sizeof(float),
                                          cudaHostAllocMapped | cudaHostAllocPortable);
            if (e != cudaSuccess)
                throw std::runtime_error(std::string("cudaHostAlloc p_res_out: ") +
                                         cudaGetErrorString(e));
            M.p_res_out = reinterpret_cast<float*>(raw);
            e = cudaHostGetDevicePointer(reinterpret_cast<void**>(&M.p_res_out_dev),
                                         raw, 0);
            if (e != cudaSuccess)
                throw std::runtime_error(std::string("cudaHostGetDevicePointer p_res_out: ") +
                                         cudaGetErrorString(e));
        }
        pal(&M.p_logprobs, rows * sizeof(float));
        pal(&M.p_argmax, rows * sizeof(int32_t));
        pal(&M.p_is_host, size_t(kColdMaxEntries));
        pal(&M.p_targets, rows * sizeof(int32_t));
        pal(&M.p_pos, sizeof(int32_t));
        pal(&M.p_ple_z, rows * 2048 * sizeof(float));

        // P5J: allocate the shared prefill arena and overlay idle decode
        // buffers BEFORE the MTP/spec branches so MTP can borrow the target
        // QSA-prefill/dense views and CUDA graphs capture arena pointers.
        if (!M.setup_prefill_arena(err)) {
            err = "setup_prefill_arena: " + err;
            return false;
        }

        // ---- Phase 5E-1C: native MTP drafter (dense + 1-layer QSA KV + cold layer-40 MoE) ----
        if (M.use_mtp) {
            const auto tm0 = Clock::now();
            const int mtp_chunk = std::max(8, std::min(128, ((opts.prefill_chunk + 7) / 8) * 8));
            M.mtp_chunk = mtp_chunk;
            M.mtp_rows = std::max({mtp_chunk, int(rows), 16});
            ENG_CUDA_TRY(cudaMalloc(&M.d_mtp_tgt_res,
                                    size_t(M.mtp_rows) * 8192 * sizeof(float)));
            ENG_CUDA_TRY(cudaMalloc(&M.d_mtp_r_last, size_t(8192) * sizeof(float)));
            ENG_CUDA_TRY(cudaMalloc(&M.d_mtp_r_tmp, size_t(8192) * sizeof(float)));
            ENG_CUDA_TRY(cudaMalloc(&M.d_mtp_emb, size_t(mtp_chunk) * 2048 * sizeof(float)));
            ENG_CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&M.d_mtp_tok_dev),
                                    sizeof(uint32_t)));
            {
                void* pr = nullptr;
                cudaError_t e = cudaHostAlloc(
                    &pr, size_t(M.kMtpEmbRing) * size_t(mtp_chunk) * 2048 * sizeof(float),
                    cudaHostAllocPortable);
                if (e != cudaSuccess)
                    throw std::runtime_error(std::string("cudaHostAlloc mtp emb: ") +
                                             cudaGetErrorString(e));
                M.p_mtp_emb_ring = reinterpret_cast<float*>(pr);
                pr = nullptr;
                e = cudaHostAlloc(&pr, sizeof(uint32_t), cudaHostAllocPortable);
                if (e != cudaSuccess)
                    throw std::runtime_error(std::string("cudaHostAlloc mtp tok: ") +
                                             cudaGetErrorString(e));
                M.p_mtp_tok = reinterpret_cast<uint32_t*>(pr);
                for (int i = 0; i < M.kMtpEmbRing; ++i) {
                    ENG_CUDA_TRY(cudaEventCreateWithFlags(&M.mtp_emb_ev[i],
                                                          cudaEventDisableTiming));
                    M.mtp_emb_ev_ready[i] = false;
                }
            }
            ENG_CUDA_TRY(cudaMalloc(&M.d_ple_hist_snap, size_t(8192) * 9 * sizeof(float)));
            ENG_CUDA_TRY(cudaMalloc(&M.d_ple_nvec_save, size_t(16) * 8192 * sizeof(float)));
            ENG_CUDA_TRY(cudaMalloc(&M.d_tree_meta, sizeof(TreeMeta)));
            {
                void* tm = nullptr;
                ENG_CUDA_TRY(cudaHostAlloc(&tm, sizeof(TreeMeta), cudaHostAllocPortable));
                M.p_tree_meta = reinterpret_cast<TreeMeta*>(tm);
                std::memset(M.p_tree_meta, 0, sizeof(TreeMeta));
                ENG_CUDA_TRY(cudaMemcpyAsync(M.d_tree_meta, M.p_tree_meta, sizeof(TreeMeta),
                                             cudaMemcpyHostToDevice, M.stream));
                ENG_CUDA_TRY(cudaStreamSynchronize(M.stream));
            }
            if (!gdn_rollback_init(M.gdn_rb, M.gpu, M.stream, err, 0, spec_max_T))
                return false;
            M.gdn_slot_of_layer.assign(Qwen4Config::kLayers, -1);
            {
                int gs = 0;
                for (int il = 0; il < Qwen4Config::kLayers; ++il)
                    if (M.model.layers[size_t(il)].is_gdn) M.gdn_slot_of_layer[size_t(il)] = gs++;
            }
            M.cap_tap_mode = opts.tap_mode;
            mtp_gpu_set_cold_pool(M.mtp_gpu, M.gpu.cold_w, M.gpu.cold_scales,
                                  M.gpu.cold_rowsums);
            MtpBorrowedScratch borrow;
            borrow.dense_dec = &M.dense;
            borrow.dense_pre = &M.pf_dense;
            borrow.rs_dec = &M.rss;
            borrow.moe = &M.moe_ctx;
            borrow.qsa_prefill = &M.qctx;
            borrow.hc_scratch = &M.hc_scratch;
            if (!mtp_gpu_init(M.mtp_gpu, M.mtp_model, *M.cold, opts.max_ctx_tokens,
                              mtp_chunk, M.stream, err, &borrow, M.kv_mode))
                return false;
            for (int e = 0; e < 256; ++e)
                M.cold_experts[size_t(n_cold + e)] = M.mtp_model.experts[size_t(e)];
            M.info.mtp_loaded = true;
            M.info.mtp_steps = opts.mtp_steps;
            M.info.mtp_load_s = mtp_load_acc + secs_since(tm0);
            M.info.mtp_dense_bytes = M.mtp_gpu.dense_bytes;
            M.info.mtp_kv_bytes = M.mtp_gpu.kv_bytes;
            M.info.mtp_scratch_bytes = M.mtp_gpu.scratch_bytes;
            const uint64_t eng_scratch =
                uint64_t(M.mtp_rows) * 8192 * 4 + 2ull * 8192 * 4 +
                uint64_t(mtp_chunk) * 2048 * 4 + 4 +
                uint64_t(8192) * 9 * 4 + uint64_t(16) * 8192 * 4 + sizeof(TreeMeta);
            M.mtp_engine_scratch_bytes = eng_scratch;
            M.info.mtp_engine_scratch_bytes = eng_scratch;
            M.spec_timing_init();
            M.info.tap_mode = opts.tap_mode;
        } else if (M.spec_enabled) {
            if (!dflash2_load(opts.dflash2_dir, M.df, M.stream, err)) return false;
            // Phase 8D: prefill spec taps are captured directly into the
            // mapped pinned p_res_out buffer (rows x 10240) so the 20.97 MiB
            // pf_tap_buf device allocation is eliminated (VRAM freed for
            // chunk=2048 / T=32 verify buffers).
            M.pf_tap_buf = nullptr;
            M.info.dflash2_loaded = true;
            M.info.dflash2_load_s = M.df.load_s;
            M.cap_tap_mode = opts.tap_mode;
            M.cap_tap_buf = M.df.tap_buf;
            M.gdn_slot_of_layer.assign(Qwen4Config::kLayers, -1);
            {
                int gs = 0;
                for (int il = 0; il < Qwen4Config::kLayers; ++il)
                    if (M.model.layers[size_t(il)].is_gdn) M.gdn_slot_of_layer[size_t(il)] = gs++;
            }
            // Tree modes only use compact tree rollback rows (no linear
            // 7-token save); linear spec keeps the 7-token linear buffer.
            if (!gdn_rollback_init(M.gdn_rb, M.gpu, M.stream, err,
                                   M.tree_pipeline ? 0 : 7,
                                   M.tree_pipeline ? spec_max_T : 0))
                return false;
            ENG_CUDA_TRY(cudaMalloc(&M.d_ple_hist_snap,
                                    size_t(8192) * 9 * sizeof(float)));
            ENG_CUDA_TRY(cudaMalloc(&M.d_ple_nvec_save,
                                    size_t(16) * 8192 * sizeof(float)));
            ENG_CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&M.d_topk_ids),
                                    size_t(7) * 16 * sizeof(int32_t)));
            ENG_CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&M.d_topk_vals),
                                    size_t(7) * 16 * sizeof(float)));
            ENG_CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&M.d_draft_start),
                                    sizeof(int32_t)));
            auto pal2 = [&](auto** p, size_t bytes) {
                void* raw = nullptr;
                cudaError_t e = cudaHostAlloc(&raw, bytes, cudaHostAllocPortable);
                if (e != cudaSuccess)
                    throw std::runtime_error(std::string("cudaHostAlloc: ") + cudaGetErrorString(e));
                *p = reinterpret_cast<std::remove_reference_t<decltype(*p)>>(raw);
            };
            pal2(&M.p_topk_ids, size_t(7) * 16 * sizeof(int32_t));
            pal2(&M.p_topk_vals, size_t(7) * 16 * sizeof(float));
            pal2(&M.p_hproj, size_t(7) * dflash2::kRank * sizeof(float));
            pal2(&M.p_draft_start, sizeof(int32_t));
            *M.p_draft_start = 0;
            pal2(&M.p_noise_embed, size_t(8) * 2048 * sizeof(float));
            M.mask_embed.assign(2048, 0.0f);
            embed_decode_row(M.model.embed, dflash2::kMaskToken, M.mask_embed.data());
            for (int r = 1; r < 8; ++r)
                std::memcpy(M.p_noise_embed + size_t(r) * 2048, M.mask_embed.data(),
                            2048 * sizeof(float));
            // Rows 1..7 (mask embedding) are constant for the whole engine
            // lifetime; each draft round overwrites only row 0 (anchor embed).
            ENG_CUDA_TRY(cudaMemcpyAsync(M.df.noise_embed_dev + 2048, M.p_noise_embed + 2048,
                                         size_t(7) * 2048 * sizeof(float),
                                         cudaMemcpyHostToDevice, M.stream));
            ENG_CUDA_TRY(cudaStreamSynchronize(M.stream));
            M.info.dflash2_vram_bytes = M.df.weight_bytes + M.df.kv_bytes + M.df.scratch_bytes;
            M.info.dflash2_host_bytes = M.df.codebook_host_bytes;
            const uint64_t gdn_rb_snap_floats =
                (M.gdn_rb.rec_snap || M.gdn_rb.conv_snap)
                    ? (32ull * 128ull * 128ull + 24576ull)
                    : 0ull;
            M.spec_rollback_bytes =
                uint64_t(M.gdn_rb.nlayers) *
                    (gdn_rb_snap_floats + uint64_t(M.gdn_rb.layer_stride_floats)) *
                    sizeof(float) +
                (size_t(8192) * 9 + size_t(16) * 8192) * sizeof(float) +
                (M.tree_pipeline
                     ? uint64_t(tree_branch_slots) * 32ull * 128ull * 128ull * sizeof(float)
                     : 0ull);
            M.info.spec_rollback_bytes = M.spec_rollback_bytes;
            M.spec_timing_init();
            M.info.dflash2_vram_bytes = M.df.weight_bytes + M.df.kv_bytes + M.df.scratch_bytes;
            M.info.tap_mode = opts.tap_mode;
            if (M.tree_pipeline) {
                // P5B-2D tree metadata: pinned host struct copied into the
                // device struct by a captured cudaMemcpyAsync (zero recapture).
                ENG_CUDA_TRY(cudaMalloc(&M.d_tree_meta, sizeof(TreeMeta)));
                void* tm = nullptr;
                ENG_CUDA_TRY(cudaHostAlloc(&tm, sizeof(TreeMeta), cudaHostAllocPortable));
                M.p_tree_meta = reinterpret_cast<TreeMeta*>(tm);
                std::memset(M.p_tree_meta, 0, sizeof(TreeMeta));
                ENG_CUDA_TRY(cudaMemcpyAsync(M.d_tree_meta, M.p_tree_meta, sizeof(TreeMeta),
                                             cudaMemcpyHostToDevice, M.stream));
                ENG_CUDA_TRY(cudaStreamSynchronize(M.stream));
            }
        }

        if (!M.bind_late_prefill_overlay(err)) {
            err = "bind_late_prefill_overlay: " + err;
            return false;
        }
        cold_engine_arm(M.cold);
        M.cold_armed = true;
        M.prof_init();
        M.reset_moe_stats();
        M.apply_static_evict_costs();
        // Phase 8D (F3): opt-in only (Q4_L2_PERSIST=1); the window is sized
        // per run from the active KV span (see configure_l2_persist). Measured
        // neutral/slightly negative on the router-fixed build, so default off.
        M.l2p_mode = 0;
        if (const char* pe = std::getenv("Q4_L2_PERSIST")) {
            if (pe[0] == '1') M.l2p_mode = 1;
        }
        if (const char* pd = std::getenv("Q4_L2_PERSIST_DEBUG"))
            M.l2p_dbg = (pd[0] == '1');
        if (const char* e = std::getenv("Q4_SUFFIX_LONG_MIN")) {
            const int v = std::atoi(e);
            if (v > 0) M.suffix_long_min = v;
        }
        if (const char* e = std::getenv("Q4_SUFFIX_LONG_USE")) {
            const int v = std::atoi(e);
            if (v == 0 || v == 1) M.suffix_long_use = v;
        }
        if (const char* e = std::getenv("Q4_LONG_T8_CTX")) {
            const int v = std::atoi(e);
            if (v >= 0) M.long_t8_min_ctx = v;
        }
        if (const char* e = std::getenv("Q4_LONG_T8_ACC")) {
            char* end = nullptr;
            const double v = std::strtod(e, &end);
            if (end != e && v >= 0.0) M.long_t8_acc_thresh = v;
        }
        if (const char* e = std::getenv("Q4_LONG_T8_WARMUP")) {
            const int v = std::atoi(e);
            if (v >= 0) M.long_t8_warmup = v;
        }
        if (const char* e = std::getenv("Q4_LONG_T8_MAX_CTX")) {
            const int v = std::atoi(e);
            if (v >= 0) M.long_t8_max_ctx = v;
        }
        if (const char* e = std::getenv("Q4_T8_MARGIN")) {
            const double v = std::atof(e);
            if (v >= 1.0) {
                M.t8_margin = v;
                M.t8_margin_explicit = true;
            }
        }
        if (const char* e = std::getenv("Q4_T8_MARGIN_MIN_CTX")) {
            const int v = std::atoi(e);
            if (v >= 0) M.t8_margin_min_ctx = v;
        }
        if (opts.cuda_graph) {
            const auto tg0 = Clock::now();
            std::string gerr;
            if (M.capture_graphs(gerr)) {
                M.info.cuda_graph_enabled = true;
                if (M.use_mtp) {
                    M.info.cuda_graph_note =
                        "P5E-1C: CUDA Graphs (MTP chain verify T=2.." +
                        std::to_string(opts.mtp_steps + 1) +
                        " tree kernels + residual capture + winning-path commit; lo/hi "
                        "indexer variants)";
                } else if (M.tree_pipeline) {
                    const std::string spec =
                        M.opts.spec_adaptive ? std::string("adaptive T=4/T=8 + T=16 suffix-chain")
                                             : ("T=" + std::to_string(M.opts.spec_tokens));
                    M.info.cuda_graph_note =
                        "P5B-3B: CUDA Graphs (T=1 decode + " + spec +
                        " Tree-DFlash2/suffix-chain verify graph with GDN/QSA/PLE tree "
                        "kernels + tap capture + GDN rollback + winning-path commit; draft "
                        "+ fused T=7/T=3 selector; lo/hi indexer variants)";
                } else if (M.spec_enabled) {
                    M.info.cuda_graph_note =
                        "P5B-2C: CUDA Graphs (T=1 decode + T=8 linear spec verify graph "
                        "with tap capture + GDN rollback; draft + fused selector; lo/hi "
                        "indexer variants)";
                } else {
                    M.info.cuda_graph_note =
                        "P2d: full forward CUDA Graphs (T=1 decode + T=8 verify; memcpy "
                        "pos/res/ple_z + 40 layers + GPU PLE + head + lm_head + argmax; lo/hi "
                        "indexer variants).";
                }
            } else {
                M.info.cuda_graph_enabled = false;
                M.info.cuda_graph_note = "P2c: CUDA graph capture failed (" + gerr +
                                         "); running normal stream path.";
            }
            M.info.graph_capture_ms = secs_since(tg0) * 1000.0;
        }

        // Final memory stats.
        ENG_CUDA_TRY(cudaDeviceSynchronize());
        size_t free_now = 0;
        ENG_CUDA_TRY(cudaMemGetInfo(&free_now, nullptr));
        M.info.free_after_init = free_now;
        {
            std::ifstream in("/proc/self/status");
            std::string line;
            while (std::getline(in, line)) {
                if (line.rfind("VmRSS:", 0) == 0) M.info.rss_kb = std::atol(line.c_str() + 6);
                else if (line.rfind("VmHWM:", 0) == 0) M.info.hwm_kb = std::atol(line.c_str() + 6);
            }
        }
        if (ple_join.t.joinable()) ple_join.t.join();
        if (ple_pref.started) {
            const double gbps = ple_pref.ms > 0.0
                                    ? (double(ple_pref.bytes) / 1e9) / (ple_pref.ms / 1000.0)
                                    : 0.0;
            std::printf("[ple-prefetch] mode=%s ok=%d threads=%d bytes=%zu resident=%.3f "
                        "skip=%d gbps=%.2f ms=%.1f%s%s",
                        ple_pref.mode.c_str(), ple_pref.ok ? 1 : 0, ple_pref.threads,
                        ple_pref.bytes, ple_pref.resident_frac, ple_pref.skipped ? 1 : 0,
                        gbps, ple_pref.ms, ple_pref.err.empty() ? "" : " err=",
                        ple_pref.err.c_str());
            if (ple_pref.mlock_tried)
                std::printf(" mlock=%d mlock_bytes=%zu%s%s",
                            ple_pref.mlock_ok ? 1 : 0, ple_pref.mlock_bytes,
                            ple_pref.mlock_err.empty() ? "" : " mlock_err=",
                            ple_pref.mlock_err.c_str());
            std::printf("\n");
            std::fflush(stdout);
        }
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        M.free_runtime();
        return false;
    }
}

void CitrusEngine::shutdown() {
    if (!impl_) return;
    impl_->free_runtime();
}

void CitrusEngine::reset_sequence() { impl_->reset_sequence(); }

bool CitrusEngine::ensure_vision_vram(uint64_t needed_vision_bytes, std::string& err) {
    if (!impl_ || !impl_->initialized) {
        err = "vision vram: engine not initialized";
        return false;
    }
    return impl_->ensure_vision_vram_impl(needed_vision_bytes, err);
}

bool CitrusEngine::release_vision_vram(std::string& err) {
    if (!impl_ || !impl_->initialized) {
        err.clear();
        return true;
    }
    return impl_->release_vision_vram_impl(err);
}

size_t CitrusEngine::prefix_state_bytes() const {
    if (!impl_) return 0;
    return impl_->prefix_state_bytes_impl();
}

int CitrusEngine::prefix_anchor_alignment() const {
    if (!impl_) return 0;
    return impl_->prefix_anchor_alignment_impl();
}

bool CitrusEngine::snapshot_prefix_state(void* host_dst, size_t bytes, uint64_t prefix_tokens,
                                         uint64_t generation, uint32_t flags, std::string& err) {
    if (!impl_) {
        err = "snapshot: engine not initialized";
        return false;
    }
    return impl_->snapshot_prefix_state_impl(host_dst, bytes, prefix_tokens, generation, flags,
                                             err);
}

bool CitrusEngine::restore_prefix_state(const void* host_src, size_t bytes, uint64_t prefix_tokens,
                                        uint64_t generation, uint32_t flags, std::string& err) {
    if (!impl_) {
        err = "restore: engine not initialized";
        return false;
    }
    const bool ok =
        impl_->restore_prefix_state_impl(host_src, bytes, prefix_tokens, generation, flags, err);
    if (!ok) {
        std::fprintf(stderr, "[anchor] restore pos=%llu failed: %s\n",
                     static_cast<unsigned long long>(prefix_tokens),
                     err.empty() ? "unknown error" : err.c_str());
        std::fflush(stderr);
    }
    return ok;
}

bool CitrusEngine::save_expert_freq(const std::string& path, std::string& err) const {
    const Impl& M = *impl_;
    if (M.expert_freq.size() != size_t(40) * 256) {
        err = "save_expert_freq: no histogram collected";
        return false;
    }
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        err = "save_expert_freq: cannot open " + path;
        return false;
    }
    out.write(reinterpret_cast<const char*>(M.expert_freq.data()),
              std::streamsize(M.expert_freq.size() * sizeof(uint64_t)));
    if (!out) {
        err = "save_expert_freq: write failed";
        return false;
    }
    return true;
}

bool CitrusEngine::run_ppl(const std::vector<uint32_t>& tokens, int window, int stride, int chunks,
                           PplResult& out, std::string& err) {
    Impl& M = *impl_;
    try {
        M.set_rope_pos_offset(0);
        out = PplResult();
        out.window = window;
        out.stride = stride;
        if (window < 2 || stride < 1 || stride >= window)
            throw std::runtime_error("ppl: require window>=2 and 1<=stride<window");
        const int n_avail = int(tokens.size() / size_t(window));
        int nchunks = chunks > 0 ? std::min(chunks, n_avail) : n_avail;
        if (nchunks <= 0) throw std::runtime_error("ppl: not enough tokens for one window");
        M.configure_l2_persist(window);
        const int chunk = M.opts.prefill_chunk;
        const int eval_start = window - stride;
        const int ctx_n = eval_start - 1;  // context positions [0, eval_start-1)
        // ---- optional --kld-ref QKLD reference distribution file ----
        // Format (little-endian): magic "QKLD", u32 version=1, u32 n_scored,
        // u32 topk, then n_scored records of {u32 ids[topk], f32 probs[topk],
        // f32 tail_mass, f32 ref_entropy}. Records are in eval scoring order
        // (chunk-major, stride tokens per chunk).
        const bool kld_en = !M.opts.kld_ref_path.empty();
        const int kld_expected = nchunks * stride;
        int kld_topk = 0;
        std::vector<int32_t> kld_ids_h;
        std::vector<float> kld_probs_h;
        if (kld_en) {
            std::ifstream kf(M.opts.kld_ref_path, std::ios::binary);
            if (!kf) throw std::runtime_error("kld-ref: cannot open " + M.opts.kld_ref_path);
            char magic[4] = {0, 0, 0, 0};
            uint32_t ver = 0, nsc = 0, tk = 0;
            kf.read(magic, 4);
            kf.read(reinterpret_cast<char*>(&ver), 4);
            kf.read(reinterpret_cast<char*>(&nsc), 4);
            kf.read(reinterpret_cast<char*>(&tk), 4);
            if (!kf || std::memcmp(magic, "QKLD", 4) != 0)
                throw std::runtime_error("kld-ref: bad magic or truncated header");
            if (ver != 1)
                throw std::runtime_error("kld-ref: unsupported version " + std::to_string(ver));
            if (tk < 1 || tk > 4096)
                throw std::runtime_error("kld-ref: unsupported topk " + std::to_string(tk));
            if (nsc != uint32_t(kld_expected))
                throw std::runtime_error("kld-ref: n_scored=" + std::to_string(nsc) +
                                         " expected " + std::to_string(kld_expected));
            kld_topk = int(tk);
            kld_ids_h.resize(size_t(nsc) * size_t(kld_topk));
            kld_probs_h.resize(size_t(nsc) * size_t(kld_topk));
            std::vector<uint32_t> ids32((size_t(kld_topk)));
            for (uint32_t r = 0; r < nsc; ++r) {
                kf.read(reinterpret_cast<char*>(ids32.data()),
                        std::streamsize(size_t(kld_topk) * sizeof(uint32_t)));
                for (int i = 0; i < kld_topk; ++i) {
                    if (ids32[size_t(i)] >= uint32_t(Qwen4Config::kVocab))
                        throw std::runtime_error("kld-ref: record " + std::to_string(r) +
                                                 " id out of range");
                    kld_ids_h[size_t(r) * size_t(kld_topk) + size_t(i)] =
                        int32_t(ids32[size_t(i)]);
                }
                kf.read(reinterpret_cast<char*>(&kld_probs_h[size_t(r) * size_t(kld_topk)]),
                        std::streamsize(size_t(kld_topk) * sizeof(float)));
                float tail_mass = 0.0f, ref_entropy = 0.0f;
                kf.read(reinterpret_cast<char*>(&tail_mass), 4);
                kf.read(reinterpret_cast<char*>(&ref_entropy), 4);
                if (!kf) throw std::runtime_error("kld-ref: truncated record stream");
            }
            if (kf.peek() != std::char_traits<char>::eof())
                throw std::runtime_error("kld-ref: trailing bytes after records");
        }
        struct KldDevBuf {
            void* p = nullptr;
            ~KldDevBuf() { if (p) cudaFree(p); }
        };
        KldDevBuf kld_ids_d, kld_probs_d, kld_out_d, kld_match_d;
        if (kld_en) {
            const size_t nrec = kld_ids_h.size();
            ENG_CUDA_TRY(cudaMalloc(&kld_ids_d.p, nrec * sizeof(int32_t)));
            ENG_CUDA_TRY(cudaMalloc(&kld_probs_d.p, nrec * sizeof(float)));
            ENG_CUDA_TRY(cudaMalloc(&kld_out_d.p, size_t(kld_expected) * sizeof(float)));
            ENG_CUDA_TRY(cudaMalloc(&kld_match_d.p, size_t(kld_expected) * sizeof(int32_t)));
            ENG_CUDA_TRY(cudaMemcpy(kld_ids_d.p, kld_ids_h.data(),
                                    nrec * sizeof(int32_t), cudaMemcpyHostToDevice));
            ENG_CUDA_TRY(cudaMemcpy(kld_probs_d.p, kld_probs_h.data(),
                                    nrec * sizeof(float), cudaMemcpyHostToDevice));
        }
        M.reset_moe_stats();
        M.expert_freq.assign(size_t(40) * 256, 0);
        const auto tall0 = Clock::now();
        double total_nll = 0.0;
        int total_scored = 0;
        std::vector<uint32_t> tg(static_cast<size_t>(chunk));
        std::vector<float> nlls(static_cast<size_t>(chunk));
        std::vector<int32_t> dbg_arg(M.opts.ppl_debug > 0 ? size_t(chunk) : 0);
        for (int ch = 0; ch < nchunks; ++ch) {
            const size_t base = size_t(ch) * size_t(window);
            M.reset_sequence();
            ENG_CUDA_TRY(cudaStreamSynchronize(M.stream));
            const auto tc0 = Clock::now();
            // Context prefill (no logits needed).
            for (int off = 0; off < ctx_n;) {
                int T = std::min(chunk, ctx_n - off);
                if (!M.elastic_prefill_clamp(off, T, 0, err)) return false;
                if (!M.forward_layers(tokens.data() + base + off, T, off, false, err)) return false;
                off += T;
            }
            // Score tokens [eval_start, window): logits at positions
            // [eval_start-1, window-1) predict tokens [eval_start, window).
            double ch_nll = 0.0;
            int ch_scored = 0;
            int p = ctx_n;
            while (p < window - 1) {
                int T = std::min(chunk, window - 1 - p);
                if (!M.elastic_prefill_clamp(p, T, 0, err)) return false;
                if (!M.forward_layers(tokens.data() + base + p, T, p, false, err)) return false;
                for (int t = 0; t < T; ++t) tg[t] = tokens[base + size_t(p + t + 1)];
                const bool want_dbg =
                    M.opts.ppl_debug > 0 && int(out.dbg_pos.size()) < M.opts.ppl_debug;
                int32_t* arg_out = want_dbg ? dbg_arg.data() : nullptr;
                const size_t kld_off = size_t(ch) * size_t(stride) + size_t(ch_scored);
                const int32_t* kld_ids_ptr =
                    kld_en ? static_cast<const int32_t*>(kld_ids_d.p) +
                                 kld_off * size_t(kld_topk)
                           : nullptr;
                const float* kld_probs_ptr =
                    kld_en ? static_cast<const float*>(kld_probs_d.p) +
                                 kld_off * size_t(kld_topk)
                           : nullptr;
                float* kld_out_ptr =
                    kld_en ? static_cast<float*>(kld_out_d.p) + kld_off : nullptr;
                int32_t* kld_match_ptr =
                    kld_en ? static_cast<int32_t*>(kld_match_d.p) + kld_off : nullptr;
                if (!M.head_all_logprob(T, tg.data(), nlls.data(), arg_out, err,
                                        kld_en ? kld_topk : 0, kld_ids_ptr, kld_probs_ptr,
                                        kld_out_ptr, kld_match_ptr))
                    return false;
                if (want_dbg) {
                    for (int t = 0; t < T && int(out.dbg_pos.size()) < M.opts.ppl_debug; ++t) {
                        out.dbg_pos.push_back(ch * window + p + t);
                        out.dbg_target.push_back(int32_t(tg[t]));
                        out.dbg_argmax.push_back(dbg_arg[t]);
                        out.dbg_nll.push_back(nlls[t]);
                    }
                }
                for (int t = 0; t < T; ++t) {
                    ch_nll += double(nlls[t]);
                    ++ch_scored;
                }
                p += T;
            }
            PplChunkResult cr;
            cr.index = ch;
            cr.scored = ch_scored;
            cr.nll = ch_scored > 0 ? ch_nll / double(ch_scored) : 0.0;
            cr.ppl = std::exp(cr.nll);
            cr.wall_s = secs_since(tc0);
            out.chunks.push_back(cr);
            total_nll += ch_nll;
            total_scored += ch_scored;
            std::printf("[%d/%d] ppl %.4f  (%.1f s, scored %d)\n", ch + 1, nchunks, cr.ppl,
                        cr.wall_s, ch_scored);
            std::fflush(stdout);
        }
        out.scored_total = total_scored;
        out.mean_nll = total_scored > 0 ? total_nll / double(total_scored) : 0.0;
        out.ppl = std::exp(out.mean_nll);
        if (kld_en) {
            if (total_scored != kld_expected)
                throw std::runtime_error("kld-ref: scored token count mismatch");
            std::vector<float> klds((size_t(kld_expected)));
            std::vector<int32_t> matches((size_t(kld_expected)));
            ENG_CUDA_TRY(cudaMemcpy(klds.data(), kld_out_d.p,
                                    size_t(kld_expected) * sizeof(float),
                                    cudaMemcpyDeviceToHost));
            ENG_CUDA_TRY(cudaMemcpy(matches.data(), kld_match_d.p,
                                    size_t(kld_expected) * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost));
            double ksum = 0.0;
            float kmax = 0.0f;
            int64_t match_cnt = 0;
            for (int i = 0; i < kld_expected; ++i) {
                if (!std::isfinite(klds[size_t(i)]))
                    throw std::runtime_error("kld-ref: non-finite KLD");
                ksum += double(klds[size_t(i)]);
                if (klds[size_t(i)] > kmax) kmax = klds[size_t(i)];
                if (matches[size_t(i)] != 0) ++match_cnt;
            }
            std::sort(klds.begin(), klds.end());
            auto pct = [&](double q) -> float {
                if (kld_expected <= 0) return 0.0f;
                size_t idx = size_t(std::ceil(q * double(kld_expected))) - 1;
                if (idx >= size_t(kld_expected)) idx = size_t(kld_expected) - 1;
                return klds[idx];
            };
            out.kld_ref = true;
            out.kld_topk = kld_topk;
            out.kld_scored = kld_expected;
            out.mean_kld = kld_expected > 0 ? ksum / double(kld_expected) : 0.0;
            out.p95_kld = pct(0.95);
            out.p99_kld = pct(0.99);
            out.max_kld = kmax;
            out.top1_match_count = match_cnt;
            out.top1_match_pct =
                kld_expected > 0 ? 100.0 * double(match_cnt) / double(kld_expected) : 0.0;
        }
        out.wall_s = secs_since(tall0);
        M.sync_moe_stats();
        M.sync_expert_freq();
        out.moe = M.moe_stats;
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        return false;
    }
}

bool CitrusEngine::run_gen(const std::vector<uint32_t>& prompt, int gen_n, int repeats,
                           GenResult& out, std::string& err,
                           const SamplingParams& sampling) {
    Impl& M = *impl_;
    try {
        M.set_rope_pos_offset(0);
        out = GenResult();
        if (prompt.empty()) throw std::runtime_error("gen: empty prompt");
        if (gen_n <= 0) throw std::runtime_error("gen: gen_n must be positive");
        if (repeats < 1) repeats = 1;
        out.prompt_tokens = int(prompt.size());
        out.gen_tokens = gen_n;
        out.repeats = repeats;
        const int chunk = M.opts.prefill_chunk;
        const int P = int(prompt.size());
        M.set_moe_partial_fp16_flag(P);
        const bool spec = M.spec_enabled;
        const bool mtp = M.use_mtp;
        M.configure_l2_persist(P + gen_n);
        if (spec && !mtp) {
            if (!M.df.loaded) throw std::runtime_error("gen: drafter enabled but DFlash2 not loaded");
            if (!M.gdn_rb.initialized)
                throw std::runtime_error("gen: drafter enabled but GDN rollback not initialized");
            M.spec_timing_init();
            if (M.suffix_upto != P) M.suffix_upto = P;
        }
        if (mtp) {
            if (!M.mtp_gpu.initialized)
                throw std::runtime_error("gen: drafter=mtp but MTP module not initialized");
            if (!M.gdn_rb.initialized)
                throw std::runtime_error("gen: drafter=mtp but GDN rollback not initialized");
            M.spec_timing_init();
        }
        const bool samp_greedy =
            !(sampling.temperature > 0.0) || !std::isfinite(sampling.temperature);
        const bool ignore_eos = sampling.ignore_eos;
        SampRun samp;
        if (!samp_greedy) M.samp_begin_run(samp, sampling, prompt);
        // Stochastic sampling reads lhc.logits; make the fused lm_head
        // argmax kernels materialize full logits in this mode (greedy keeps
        // the zero-logits-traffic Wave 8 fast path).
        lm_head_set_materialize_logits(!samp_greedy, M.stream);
        std::vector<std::vector<uint32_t>> all_gen;
        double decode_sum = 0.0;
        int profiled_steps = 0;
        M.prof_reset_acc();
        for (int rep = 0; rep < repeats; ++rep) {
            M.reset_moe_stats();
            M.reset_sequence();
            if (!samp_greedy && rep > 0) M.samp_reset_repeat(samp, prompt);
            ENG_CUDA_TRY(cudaStreamSynchronize(M.stream));
            const auto t0 = Clock::now();
            int last_T = 0;
            if (spec && !mtp) M.suffix.append_tokens(prompt);
            // Diagnostic prefill chunk profile: --profile --gen 1 non-graph.
            // Each chunk is reset/finalized independently (sync per chunk) so
            // per-family ms/chunk stays exact; gated off for gen>1 so existing
            // decode/verify profile semantics are unchanged.
            const bool pf_prof =
                M.opts.profile && !M.opts.cuda_graph && gen_n == 1 && repeats == 1;
            int mtp_cidx = 0;
            for (int off = 0; off < P;) {
                int T = std::min(chunk, P - off);
                {
                    const int tail_extra = (off + T >= P && P > 16) ? (gen_n + 32) : 0;
                    if (!M.elastic_prefill_clamp(off, T, tail_extra, err)) {
                        if (spec && !mtp) { M.cap_taps = false; M.cap_active = false; }
                        return false;
                    }
                }
                if (spec && !mtp) {
                    M.cap_taps = true;
                    // P13B: chunks fully older than the DFlash2 kWindow tail are never
                    // projected into the draft ring, so skip their tap capture too.
                    M.cap_active = (off + T > std::max(0, P - dflash2::kWindow));
                    M.cap_tap_mode = M.opts.tap_mode;
                    M.cap_tap_buf = M.df.tap_buf;
                }
                if (!M.forward_layers(prompt.data() + off, T, off, pf_prof, err)) {
                    if (spec && !mtp) { M.cap_taps = false; M.cap_active = false; }
                    return false;
                }
                if (pf_prof) {
                    ENG_CUDA_TRY(cudaStreamSynchronize(M.stream));
                    M.prof_finalize_add();
                    ++profiled_steps;
                }
                if (mtp) {
                    // P5J: MTP keeps its internal chunk <= 128; slice target
                    // chunks > mtp_chunk into <= mtp_chunk MTP prefill cells.
                    // Pair (R_i, emb(t_{i+1})) into MTP KV cells i:
                    //   off==0: cells 0..T-2 at pos 0..T-2
                    //   off>0 : boundary cell off-1 (saved R_last, emb(t_off))
                    //           plus cells off..off+T-2 (R[0..T-2], emb(t_{off+1..}))
                    auto prep_emb_slice = [&](int c0, int count) -> bool {
                        const int slot = mtp_cidx % M.kMtpEmbRing;
                        if (M.mtp_emb_ev_ready[slot]) {
                            ENG_CUDA_TRY(cudaEventSynchronize(M.mtp_emb_ev[slot]));
                            M.mtp_emb_ev_ready[slot] = false;
                        }
                        float* pbuf = M.p_mtp_emb_ring +
                                      size_t(slot) * size_t(M.mtp_chunk) * 2048;
                        for (int r = 0; r < count; ++r) {
                            const uint32_t tk = prompt[size_t(off + 1 + c0 + r)];
                            embed_decode_row(M.model.embed, int(tk),
                                             pbuf + size_t(r) * 2048);
                        }
                        ENG_CUDA_TRY(cudaMemcpyAsync(
                            M.d_mtp_emb, pbuf, size_t(count) * 2048 * sizeof(float),
                            cudaMemcpyHostToDevice, M.stream));
                        ENG_CUDA_TRY(cudaEventRecord(M.mtp_emb_ev[slot], M.stream));
                        M.mtp_emb_ev_ready[slot] = true;
                        return true;
                    };
                    if (off > 0) {
                        // Boundary cell off-1: exact (saved R_{off-1}, emb(t_off)).
                        {
                            const int slot = mtp_cidx % M.kMtpEmbRing;
                            if (M.mtp_emb_ev_ready[slot]) {
                                ENG_CUDA_TRY(cudaEventSynchronize(M.mtp_emb_ev[slot]));
                                M.mtp_emb_ev_ready[slot] = false;
                            }
                            float* pbuf = M.p_mtp_emb_ring +
                                          size_t(slot) * size_t(M.mtp_chunk) * 2048;
                            embed_decode_row(M.model.embed, int(prompt[size_t(off)]), pbuf);
                            ENG_CUDA_TRY(cudaMemcpyAsync(
                                M.d_mtp_emb, pbuf, 2048 * sizeof(float),
                                cudaMemcpyHostToDevice, M.stream));
                            ENG_CUDA_TRY(cudaEventRecord(M.mtp_emb_ev[slot], M.stream));
                            M.mtp_emb_ev_ready[slot] = true;
                            ++mtp_cidx;
                        }
                        mtp_gpu_step_emb(M.mtp_gpu, M.d_mtp_emb, nullptr, nullptr, *M.cold,
                                         M.d_mtp_r_last, off - 1, nullptr, nullptr, nullptr,
                                         M.stream);
                    }
                    const int cells = T - 1;
                    const int base_pos = off;
                    for (int c0 = 0; c0 < cells; c0 += M.mtp_chunk) {
                        const int ms = std::min(M.mtp_chunk, cells - c0);
                        if (!prep_emb_slice(c0, ms)) return false;
                        mtp_gpu_prefill_chunk_emb(M.mtp_gpu, M.d_mtp_emb, *M.cold,
                                                  M.d_mtp_tgt_res + size_t(c0) * 8192, ms,
                                                  base_pos + c0, M.stream);
                        ++mtp_cidx;
                    }
                    ENG_CUDA_TRY(cudaMemcpyAsync(
                        M.d_mtp_r_last, M.d_mtp_tgt_res + size_t(T - 1) * 8192,
                        size_t(8192) * sizeof(float), cudaMemcpyDeviceToDevice, M.stream));
                } else if (spec) {
                    // P13B: DFlash2 draft context is a kWindow=2048 K/V ring indexed by
                    // pos & (kWin-1); draft attention only reads the last kWin positions.
                    // Earlier prompt commits are fully overwritten before decode, so only
                    // the tail (rounded down to a 16-row tap slice) changes the final ring
                    // state -> skip the rest (bit-identical draft state, ~1.3 s at 64K).
                    const int keep_start = std::max(0, P - dflash2::kWindow);
                    const int r_first = ((std::max(0, keep_start - off)) / 16) * 16;
                    if (r_first < T) {
                        if (T > 16) {
                            if (!M.p_res_out || !M.p_res_out_dev) {
                                err = "prefill spec tap buffer not allocated";
                                M.cap_taps = false;
                                M.cap_active = false;
                                return false;
                            }
                            // Phase 8D: all prefill taps live in the mapped-pinned
                            // p_res_out (rows x 10240) and are projected directly.
                            for (int r0 = r_first; r0 < T; r0 += 16) {
                                const int tr = std::min(16, T - r0);
                                dflash2_project_taps_to_ring_launch(
                                    M.df, M.p_res_out_dev + size_t(r0) * 10240, tr, off + r0,
                                    M.stream);
                            }
                        } else {
                            dflash2_project_taps_to_ring_launch(M.df, M.df.tap_buf, T, off,
                                                                M.stream);
                        }
                        dflash2_commit_ctx_launch(M.df, off + r_first, T - r_first, M.stream);
                    }
                }
                last_T = T;
                off += T;
                if (!mtp) ++mtp_cidx;
            }
            if (spec && !mtp) {
                M.cap_taps = false;
                M.cap_active = false;
            }
            ENG_CUDA_TRY(cudaStreamSynchronize(M.stream));
            const double prefill_layers_s = secs_since(t0);
            if (M.opts.profile && !M.opts.cuda_graph) {
                SubProf::global().dump("prefill");
                subprof_reset();
            }
            // First generated token from the last prompt token's residual row.
            uint32_t tok = 0;
            if (!M.head_last_argmax(last_T - 1, false, tok, err)) return false;
            if (!samp_greedy) {
                std::vector<int> srows{0};
                std::vector<uint32_t> stoks{tok};
                int acc0 = 0;
                uint32_t sampled = 0;
                if (!M.samp_chain_round(samp, srows, stoks, acc0, sampled, err))
                    return false;
                tok = sampled;
                M.samp_update_tokens(samp, &tok, 1);
            }
            const double ttft_s = secs_since(t0);
            if (M.dyn_enabled) M.dyn_on_prefill_done();
            // Decode T=2..16 MMA kernels read the hilo zero sentinel rows from
            // the shared arena; re-zero them once after a large-M prefill.
            if (M.last_forward_prefill) {
                gpu_moe_zero_decode_sentinels(M.moe_ctx, M.stream);
                M.last_forward_prefill = false;
            }
            std::vector<uint32_t> gen;
            gen.reserve(size_t(gen_n));
            gen.push_back(tok);
            uint32_t prev = tok;
            int pos = P;
            const bool use_graph = M.opts.cuda_graph && M.info.cuda_graph_enabled;
            const auto td0 = Clock::now();
            if (mtp) {
                // ---- Phase 5E-1C native MTP speculative decode ----
                const int K = M.opts.mtp_steps;
                const int TT = K + 1;
                M.mtp_gpu.kv_mtp.seq_len = P - 1;
                int64_t s_rounds = 0, s_acc = 0, s_p1 = 0, s_prod = 0;
                std::vector<uint64_t> s_hist(16, 0);
                double s_draft_ms = 0, s_refresh_ms = 0, s_verify_ms = 0;
                auto event_ms = [](cudaEvent_t a, cudaEvent_t b) {
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, a, b);
                    return double(ms);
                };
                bool stop = !ignore_eos && is_eos_token(tok);
                while (!stop && int(gen.size()) < gen_n) {
                    const int start = pos;
                    if (int64_t(start) != M.pc.seq_len)
                        throw std::runtime_error("gen mtp: PLE pos mismatch at " +
                                                 std::to_string(start) + " vs " +
                                                 std::to_string(M.pc.seq_len));
                    // ---- K draft steps: step 0 uses exact prompt R_last and
                    // cur_tok at MTP cell start-1; step k chains R_mtp. ----
                    const auto td0 = Clock::now();
                    uint32_t draft[3] = {0u, 0u, 0u};
                    for (int k = 0; k < K; ++k) {
                        const uint32_t tk = (k == 0) ? gen.back() : draft[k - 1];
                        embed_decode_row(M.model.embed, int(tk), M.p_mtp_emb_ring);
                        ENG_CUDA_TRY(cudaMemcpyAsync(
                            M.d_mtp_emb, M.p_mtp_emb_ring, 2048 * sizeof(float),
                            cudaMemcpyHostToDevice, M.stream));
                        const float* hin = (k & 1) ? M.d_mtp_r_tmp : M.d_mtp_r_last;
                        float* rout = (k & 1) ? M.d_mtp_r_last : M.d_mtp_r_tmp;
                        mtp_gpu_step_emb(M.mtp_gpu, M.d_mtp_emb, &M.gpu.lm_head, &M.lhc,
                                         *M.cold, hin, start - 1 + k, rout, nullptr,
                                         M.d_mtp_tok_dev, M.stream);
                        ENG_CUDA_TRY(cudaMemcpyAsync(M.p_mtp_tok, M.d_mtp_tok_dev,
                                                     sizeof(uint32_t),
                                                     cudaMemcpyDeviceToHost, M.stream));
                        ENG_CUDA_TRY(cudaStreamSynchronize(M.stream));
                        draft[k] = *M.p_mtp_tok;
                    }
                    s_draft_ms += secs_since(td0) * 1000.0;

                    // ---- linear chain verify [cur_tok, d1..dK] (T=K+1) ----
                    TreePlan plan;
                    uint32_t chain[4];
                    chain[0] = gen.back();
                    for (int k = 0; k < K; ++k) chain[1 + k] = draft[k];
                    build_chain_plan(chain, TT, TT, false, plan);
                    const int snap_lt1 = M.pc.last_tokens[1];
                    ENG_CUDA_TRY(cudaEventRecord(M.ev_ver0, M.stream));
                    ple_gpu_snapshot_hist(M.ple_gpu, M.d_ple_hist_snap, M.stream);
                    if (!M.prepare_batch_tree_host(plan, TT, start, false, err)) return false;
                    const bool use_mtp_graph =
                        use_graph &&
                        ((TT == 2 && M.graph_t2_tree_lo) ||
                         (TT == 3 && M.graph_t3_tree_lo) ||
                         (TT == 4 && M.graph_t4_tree_lo));
                    if (use_mtp_graph) {
                        if (!M.launch_mtp_tree_graph(TT, start, err)) return false;
                    } else {
                        if (!M.launch_forward_gpu_tree(TT, start, -1, false, err))
                            return false;
                        M.head_mix_combine(TT);
                        lm_head_forward_argmax_launch(M.gpu.lm_head, M.d_mixed, TT, M.lhc, M.lhc.argmax, M.stream);
                    }
                    ple_gpu_save_nvec(M.ple_gpu, TT, M.d_ple_nvec_save, M.stream);
                    ENG_CUDA_TRY(cudaMemcpyAsync(M.p_argmax, M.lhc.argmax,
                                                 size_t(TT) * sizeof(int32_t),
                                                 cudaMemcpyDeviceToHost, M.stream));
                    ENG_CUDA_TRY(cudaEventRecord(M.ev_ver1, M.stream));
                    ENG_CUDA_TRY(cudaStreamSynchronize(M.stream));
                    s_verify_ms += event_ms(M.ev_ver0, M.ev_ver1);

                    int acc = 0;
                    uint32_t final_tok = 0;
                    if (samp_greedy) {
                        while (acc < K && uint32_t(M.p_argmax[acc]) == draft[acc]) ++acc;
                        final_tok = uint32_t(M.p_argmax[acc]);
                    } else {
                        std::vector<int> srows(static_cast<size_t>(TT));
                        std::vector<uint32_t> stoks(static_cast<size_t>(TT));
                        for (int j = 0; j < TT; ++j) srows[size_t(j)] = j;
                        stoks[0] = gen.back();
                        for (int j = 0; j < K; ++j) stoks[size_t(j + 1)] = draft[j];
                        if (!M.samp_chain_round(samp, srows, stoks, acc, final_tok, err))
                            return false;
                    }
                    uint32_t cand[4];
                    for (int i = 0; i < acc; ++i) cand[i] = draft[i];
                    cand[acc] = final_tok;
                    const int produced = acc + 1;
                    int emit = produced;
                    bool eos_hit = false;
                    for (int i = 0; i < produced; ++i) {
                        if (!ignore_eos && is_eos_token(cand[i])) {
                            emit = i + 1;
                            eos_hit = true;
                            break;
                        }
                    }
                    int state_rows = produced;
                    if (eos_hit && (emit - 1) < acc) state_rows = emit + 1;
                    if (state_rows > TT) state_rows = TT;
                    const int room = gen_n - int(gen.size());
                    const int add_n = std::min(emit, room);
                    for (int i = 0; i < add_n; ++i) gen.push_back(cand[i]);
                    if (!samp_greedy) M.samp_update_tokens(samp, cand, add_n);
                    if (M.opts.spec_debug && rep == 0 && s_rounds < 8) {
                        std::fprintf(stderr, "[mtp r%lld start=%d anchor=%u acc=%d] draft=",
                                     (long long)s_rounds, start, chain[0], acc);
                        for (int k = 0; k < K; ++k)
                            std::fprintf(stderr, "%u%s", draft[k], k + 1 == K ? "" : ",");
                        std::fprintf(stderr, " targ=");
                        for (int i = 0; i < TT; ++i)
                            std::fprintf(stderr, "%d%s", M.p_argmax[i],
                                         i + 1 == TT ? "" : ",");
                        std::fprintf(stderr, "\n");
                    }
                    // ---- exact target state rollback/commit for winning chain ----
                    RollbackPath win;
                    win.produced = state_rows;
                    for (int i = 0; i < state_rows; ++i) win.node[i] = i;
                    gdn_rollback_restore_tree_launch(M.gdn_rb, win, M.stream);
                    ple_gpu_rollback_hist_tree_launch(M.ple_gpu, M.d_ple_hist_snap,
                                                      M.d_ple_nvec_save, win, M.stream);
                    {
                        QsaCommitDesc cd;
                        if (M.build_qsa_commit_desc(cd, start, win))
                            qsa_tree_commit_launch(cd, M.stream);
                    }
                    M.pc.seq_len = int64_t(start) + state_rows;
                    if (state_rows >= 2) {
                        M.pc.last_tokens[0] =
                            int(plan.node_ids[win.node[state_rows - 2]]);
                        M.pc.last_tokens[1] =
                            int(plan.node_ids[win.node[state_rows - 1]]);
                    } else {
                        M.pc.last_tokens[0] = snap_lt1;
                        M.pc.last_tokens[1] = int(plan.node_ids[0]);
                    }
                    M.p_pos[0] = start + state_rows;
                    ENG_CUDA_TRY(cudaMemcpyAsync(M.qctx.pos_dev, M.p_pos, sizeof(int32_t),
                                                 cudaMemcpyHostToDevice, M.stream));
                    M.cur_pos = int64_t(start) + state_rows;
                    // ---- refresh exact MTP KV cells [start, start+acc) using
                    // target residual rows R[0..acc-1] + emb(d1..d_acc); cell
                    // start+acc (if any) is written next round step 0. ----
                    ENG_CUDA_TRY(cudaEventRecord(M.ev_rb0, M.stream));
                    if (acc > 0) {
                        for (int j = 0; j < acc; ++j)
                            embed_decode_row(M.model.embed, int(draft[j]),
                                             M.p_mtp_emb_ring + size_t(j) * 2048);
                        ENG_CUDA_TRY(cudaMemcpyAsync(
                            M.d_mtp_emb, M.p_mtp_emb_ring,
                            size_t(acc) * 2048 * sizeof(float), cudaMemcpyHostToDevice,
                            M.stream));
                        for (int j = 0; j < acc; ++j)
                            mtp_gpu_step_emb(M.mtp_gpu, M.d_mtp_emb + size_t(j) * 2048,
                                             nullptr, nullptr, *M.cold,
                                             M.d_mtp_tgt_res + size_t(j) * 8192, start + j,
                                             nullptr, nullptr, nullptr, M.stream);
                    }
                    ENG_CUDA_TRY(cudaMemcpyAsync(
                        M.d_mtp_r_last, M.d_mtp_tgt_res + size_t(acc) * 8192,
                        size_t(8192) * sizeof(float), cudaMemcpyDeviceToDevice, M.stream));
                    M.mtp_gpu.kv_mtp.seq_len = start + acc;
                    ENG_CUDA_TRY(cudaEventRecord(M.ev_rb1, M.stream));
                    ENG_CUDA_TRY(cudaStreamSynchronize(M.stream));
                    s_refresh_ms += event_ms(M.ev_rb0, M.ev_rb1);
                    if (M.dyn_enabled)
                        M.dyn_on_decode_round(state_rows, TT, Impl::kDynOnlineMaxSwapsT8,
                                              win.node);
                    ++s_rounds;
                    s_acc += acc;
                    if (acc >= 1) ++s_p1;
                    s_prod += add_n;
                    if (acc < 16) s_hist[size_t(acc)] += 1;
                    pos = start + state_rows;
                    if (eos_hit) stop = true;
                }
                if (rep == 0) {
                    out.spec_active = true;
                    out.spec_tree = M.opts.spec_tree;
                    out.spec_tokens = M.opts.spec_tokens;
                    out.spec_adaptive = M.opts.spec_adaptive;
                    out.spec_rounds = s_rounds;
                    out.spec_accepted_drafts = s_acc;
                    out.spec_produced_tokens = s_prod;
                    out.spec_accept_hist = s_hist;
                    out.spec_draft_ms = s_draft_ms;
                    out.spec_verify_ms = s_verify_ms;
                    out.mtp_steps = K;
                    out.mtp_rounds = s_rounds;
                    out.mtp_p1_hits = s_p1;
                    out.mtp_accepted_drafts = s_acc;
                    out.mtp_draft_ms = s_draft_ms;
                    out.mtp_refresh_ms = s_refresh_ms;
                    out.mtp_verify_ms = s_verify_ms;
                }
            } else if (spec) {
                M.suffix.append_tokens(&tok, 1);
                const int TT_nom = M.opts.spec_tokens;
                int64_t s_rounds = 0, s_accepted = 0, s_produced = 0;
                int64_t s_t1_rounds = 0, s_t2_rounds = 0, s_t3_rounds = 0;
                int64_t s_t4_rounds = 0, s_t8_rounds = 0;
                std::vector<uint64_t> s_hist;
                int64_t s_suffix_rounds = 0, s_suffix_tokens = 0;
                int64_t s_tree_rounds = 0, s_tree_branch_rounds = 0;
                int64_t s_tree_nodes_sum = 0, s_tree_branch_sum = 0;
                double s_draft_ms = 0, s_selector_ms = 0, s_snap_ms = 0;
                double s_draft_fwd_ms = 0, s_selector_gpu_ms = 0;
                double s_verify_ms = 0, s_rollback_ms = 0, s_project_ms = 0;
                uint32_t toks8[8];
                auto event_ms = [](cudaEvent_t a, cudaEvent_t b) {
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, a, b);
                    return double(ms);
                };
                bool stop = !ignore_eos && is_eos_token(tok);
                if (M.tree_pipeline) {
                    // ---- P5B-2D Tree-DFlash2 / suffix-chain verification ----
                    // P5K-2A EVICT: with spec_adaptive=1 every round builds an
                    // up-to-8-node frontier (always Tsel=7) and selects
                    // T in {4,8} that maximizes calibrated expected tokens /
                    // round cost; suffix matches keep the full T=8 chain.
                    // spec_adaptive=0 locks the fixed TT_nom (T=4/8/16) tree
                    // graph (fixed T=4 uses Tsel=3/Tmax=4 to save draft work).
                    s_hist.assign(16, 0);
                    std::vector<uint32_t> sd;
                    const bool evict = M.opts.spec_adaptive != 0;
                    bool pending_timing = false;
                    while (!stop && int(gen.size()) < gen_n) {
                        int TT = TT_nom;
                        const int start = pos;
                        if (int64_t(start) != M.pc.seq_len)
                            throw std::runtime_error("gen tree: PLE pos mismatch at " +
                                                     std::to_string(start) + " vs " +
                                                     std::to_string(M.pc.seq_len));
                        const uint32_t anchor = gen.back();
                        const auto tdr0 = Clock::now();
                        bool used_suffix = false;
                        int draft_cap = 0;
                        TreePlan plan;
                        if (M.suffix_gate_allow()) {
                            sd.clear();
                            int ml = 0;
                            // P7C-5A: adaptive EVICT probes up to 15 suffix
                            // continuation tokens; an exact chain of >= 8
                            // drafts dispatches the captured T=16 linear-chain
                            // verify graph (graph_t16_tree_lo/hi). Shorter
                            // chains / non-adaptive modes keep TT_nom.
                            const int want =
                                (evict && M.graph_t16_tree_lo) ? 15 : (TT_nom - 1);
                            const int smin = M.suffix_effective_min_match();
                            const int n = M.suffix.propose(want, smin, sd, ml);
                            if (ml >= smin && n > 0 && M.suffix_use_allowed(ml)) {
                                used_suffix = true;
                                const bool use16 =
                                    evict && n >= 8 && M.graph_t16_tree_lo != nullptr;
                                TT = use16 ? 16 : TT_nom;
                                draft_cap = std::min(n, TT - 1);
                                uint32_t chain[16];
                                chain[0] = anchor;
                                for (int i = 0; i < draft_cap; ++i)
                                    chain[1 + i] = sd[size_t(i)];
                                build_chain_plan(chain, 1 + draft_cap, TT, true, plan);
                                ++s_suffix_rounds;
                                s_suffix_tokens += draft_cap;
                                // No draft forward on suffix rounds: release the
                                // pending rollback now so it overlaps the host
                                // plan copy + PLE/embed prepare below.
                                if (M.rb_pending) {
                                    ENG_CUDA_TRY(cudaEventRecord(M.ev_work_done, M.stream));
                                    M.launch_pending_rollback();
                                }
                            }
                        }
                        if (!used_suffix) {
                            embed_decode_row(M.model.embed, int(anchor), M.emb_tmp.data());
                            std::memcpy(M.p_noise_embed, M.emb_tmp.data(), 2048 * sizeof(float));
                            if (evict && M.graph_draft_sel) {
                                // P7C-5A: combined draft+hidden_proj+selector+
                                // H2D/D2H graph (one launch, one sync).
                                *M.p_draft_start = start;
                                ENG_CUDA_TRY(cudaEventRecord(M.ev_dr0, M.stream));
                                ENG_CUDA_TRY(cudaGraphLaunch(M.graph_draft_sel, M.stream));
                                if (M.rb_pending) {
                                    ENG_CUDA_TRY(cudaEventRecord(M.ev_work_done, M.stream));
                                    M.launch_pending_rollback();
                                }
                                ENG_CUDA_TRY(cudaEventRecord(M.ev_sel1, M.stream));
                                if (M.dyn_deferred_pending) M.dyn_launch_deferred();
                                ENG_CUDA_TRY(cudaStreamSynchronize(M.stream));
                                const auto tbuild0 = Clock::now();
                                TT = M.build_tree_plan(dflash2::kDraft, TT_nom, start, anchor,
                                                       plan);
                                const double build_ms = secs_since(tbuild0) * 1000.0;
                                // Combined graph: ev_dr0..ev_sel1 covers the
                                // entire draft forward + hidden_proj + selector
                                // + folded H2D/D2H transfers.
                                const double fwd_ms = event_ms(M.ev_dr0, M.ev_sel1);
                                s_draft_fwd_ms += fwd_ms;
                                s_selector_ms += build_ms;
                                draft_cap = TT - 1;
                                ++s_tree_rounds;
                                s_tree_nodes_sum += plan.n_nodes;
                                s_tree_branch_sum += plan.n_branch;
                                if (plan.n_branch > 0) ++s_tree_branch_rounds;
                            } else {
                                ENG_CUDA_TRY(cudaMemcpyAsync(
                                    M.df.noise_embed_dev, M.p_noise_embed,
                                    size_t(2048) * sizeof(float), cudaMemcpyHostToDevice,
                                    M.stream));
                                int32_t start_i32 = start;
                                ENG_CUDA_TRY(cudaMemcpyAsync(M.d_draft_start, &start_i32,
                                                             sizeof(int32_t),
                                                             cudaMemcpyHostToDevice,
                                                             M.stream));
                                ENG_CUDA_TRY(cudaEventRecord(M.ev_dr0, M.stream));
                                if (M.graph_draft) {
                                    ENG_CUDA_TRY(cudaGraphLaunch(M.graph_draft, M.stream));
                                } else {
                                    dflash2_forward_launch(M.df, start, nullptr, 0, false,
                                                           M.stream);
                                    dflash2_hidden_proj_launch(M.df, dflash2::kDraft,
                                                               M.stream);
                                }
                                // Tsel selection: fixed T=4 uses Tsel=3/Tmax=4;
                                // EVICT (and fixed T=8/16) always uses Tsel=7.
                                int Tsel = dflash2::kDraft;
                                if (!evict && TT_nom == 4 && M.graph_sel_t3) Tsel = 3;
                                ENG_CUDA_TRY(cudaEventRecord(M.ev_dr1, M.stream));
                                if (Tsel == 3 && M.graph_sel_t3) {
                                    ENG_CUDA_TRY(cudaGraphLaunch(M.graph_sel_t3, M.stream));
                                } else if (M.graph_sel) {
                                    ENG_CUDA_TRY(cudaGraphLaunch(M.graph_sel, M.stream));
                                } else {
                                    lm_head_topk16_fused_launch(
                                        M.gpu.lm_head, M.df.draft_hidden, Tsel, M.lhc,
                                        M.d_topk_ids, M.d_topk_vals, M.stream);
                                }
                                ENG_CUDA_TRY(cudaEventRecord(M.ev_sel1, M.stream));
                                ENG_CUDA_TRY(cudaMemcpyAsync(
                                    M.p_topk_ids, M.d_topk_ids,
                                    size_t(Tsel) * dflash2::kTopK * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, M.stream));
                                ENG_CUDA_TRY(cudaMemcpyAsync(
                                    M.p_topk_vals, M.d_topk_vals,
                                    size_t(Tsel) * dflash2::kTopK * sizeof(float),
                                    cudaMemcpyDeviceToHost, M.stream));
                                ENG_CUDA_TRY(cudaMemcpyAsync(
                                    M.p_hproj, M.df.h_proj,
                                    size_t(Tsel) * dflash2::kRank * sizeof(float),
                                    cudaMemcpyDeviceToHost, M.stream));
                                if (M.rb_pending) {
                                    ENG_CUDA_TRY(cudaEventRecord(M.ev_work_done, M.stream));
                                    M.launch_pending_rollback();
                                }
                                if (M.dyn_deferred_pending) M.dyn_launch_deferred();
                                ENG_CUDA_TRY(cudaStreamSynchronize(M.stream));
                                const auto tbuild0 = Clock::now();
                                if (evict) {
                                    TT = M.build_tree_plan(Tsel, TT_nom, start, anchor, plan);
                                } else {
                                    build_dflash_tree(M.df, anchor, Tsel, TT_nom, M.p_topk_ids,
                                                      M.p_topk_vals, M.p_hproj,
                                                      M.evict_params, plan);
                                    TT = TT_nom;
                                }
                                const double build_ms = secs_since(tbuild0) * 1000.0;
                                const double fwd_ms = event_ms(M.ev_dr0, M.ev_dr1);
                                const double sel_gpu_ms = event_ms(M.ev_dr1, M.ev_sel1);
                                s_draft_fwd_ms += fwd_ms;
                                s_selector_gpu_ms += sel_gpu_ms;
                                s_selector_ms += sel_gpu_ms + build_ms;
                                draft_cap = TT - 1;
                                ++s_tree_rounds;
                                s_tree_nodes_sum += plan.n_nodes;
                                s_tree_branch_sum += plan.n_branch;
                                if (plan.n_branch > 0) ++s_tree_branch_rounds;
                            }
                        }
                        s_draft_ms += secs_since(tdr0) * 1000.0;

                        const int snap_lt1 = M.pc.last_tokens[1];

                        const bool use_tree_graph =
                            use_graph && M.tree_graph_for(TT, start) != nullptr;
                        const bool pflag = M.opts.profile && rep == 0 && !use_tree_graph;
                        if (pflag) M.prof_reset_unit();
                        if (!M.prepare_batch_tree_host(plan, TT, start, pflag, err)) {
                            M.cap_taps = false;
                            M.cap_active = false;
                            return false;
                        }
                        // P7C-5A: join the side-stream rollback (overlapped
                        // with tree build + prepare_batch_tree_host above)
                        // before the PLE pre-verify snapshot reads restored
                        // history / overwrites the snapshot buffers.
                        if (M.rb_side_pending) {
                            ENG_CUDA_TRY(cudaStreamWaitEvent(M.stream, M.ev_rb_done, 0));
                            M.rb_side_pending = false;
                        }
                        // PLE pre-verify GPU hist snapshot only (P5B-5: GDN uses
                        // root-commit rollback; no rec/conv snapshot launch).
                        ENG_CUDA_TRY(cudaEventRecord(M.ev_snap0, M.stream));
                        ple_gpu_snapshot_hist(M.ple_gpu, M.d_ple_hist_snap, M.stream);
                        ENG_CUDA_TRY(cudaEventRecord(M.ev_snap1, M.stream));
                        ENG_CUDA_TRY(cudaEventRecord(M.ev_ver0, M.stream));
                        if (use_tree_graph) {
                            if (!M.launch_tree_graph(TT, start, err)) return false;
                        } else {
                            M.cap_taps = true;
                            M.cap_active = true;
                            M.cap_tap_mode = M.opts.tap_mode;
                            M.cap_tap_buf = M.df.tap_buf;
                            bool ok = M.launch_forward_gpu_tree(TT, start, -1, pflag, err);
                            if (ok) {
                                if (pflag) M.prof_begin(F_HC);
                                M.head_mix_combine(TT);
                                if (pflag) M.prof_end();
                                if (pflag) M.prof_begin(F_LM);
                                lm_head_forward_argmax_launch(M.gpu.lm_head, M.d_mixed, TT, M.lhc, M.lhc.argmax, M.stream);
                                if (pflag) M.prof_end();
                            }
                            M.cap_taps = false;
                            M.cap_active = false;
                            if (!ok) return false;
                        }
                        // P5K-2A: the verify CUDA graphs fold ple_gpu_save_nvec
                        // and the argmax D2H copy; eager copies only on the
                        // non-graph fallback path.
                        if (!use_tree_graph) {
                            ple_gpu_save_nvec(M.ple_gpu, TT, M.d_ple_nvec_save, M.stream);
                            ENG_CUDA_TRY(cudaMemcpyAsync(M.p_argmax, M.lhc.argmax,
                                                         size_t(TT) * sizeof(int32_t),
                                                         cudaMemcpyDeviceToHost, M.stream));
                        }
                        ENG_CUDA_TRY(cudaEventRecord(M.ev_ver1, M.stream));
                        ENG_CUDA_TRY(cudaStreamSynchronize(M.stream));
                        if (pflag) {
                            M.prof_finalize_add();
                            ++profiled_steps;
                        }
                        // All GPU work queued since the previous verify sync —
                        // including the prior round's rollback/commit/project —
                        // is complete here, so harvest its event timings now.
                        s_snap_ms += event_ms(M.ev_snap0, M.ev_snap1);
                        s_verify_ms += event_ms(M.ev_ver0, M.ev_ver1);
                        if (pending_timing) {
                            s_rollback_ms += event_ms(M.ev_rb0, M.ev_rb1);
                            s_project_ms += event_ms(M.ev_pr0, M.ev_pr1);
                            pending_timing = false;
                        }

                        // Greedy tree walk: follow the child whose token equals
                        // argmax(logits[cur]) until mismatch/leaf/padding cap.
                        // Stochastic mode follows the draft primary chain
                        // (independent of target p) with exact delta rejection.
                        RollbackPath win;
                        win.produced = 1;
                        win.node[0] = 0;
                        int accepted = 0;
                        uint32_t cand[16];
                        if (samp_greedy) {
                            int cur = 0;
                            while (accepted < draft_cap && accepted < TT - 1) {
                                const uint32_t g = uint32_t(M.p_argmax[cur]);
                                int child = -1;
                                for (int i = 1; i < plan.n_nodes; ++i) {
                                    if (int(plan.parent[i]) == cur && plan.node_ids[i] == g) {
                                        child = i;
                                        break;
                                    }
                                }
                                if (child < 0) break;
                                cur = child;
                                ++accepted;
                                win.node[accepted] = child;
                                win.produced = accepted + 1;
                            }
                            const uint32_t bonus = uint32_t(M.p_argmax[cur]);
                            for (int i = 0; i < accepted; ++i)
                                cand[i] = plan.node_ids[win.node[i + 1]];
                            cand[accepted] = bonus;
                        } else {
                            int chain_nodes[17];
                            int m = 0;
                            chain_nodes[0] = 0;
                            int cur = 0;
                            const int max_drafts = std::min(draft_cap, TT - 1);
                            while (m < max_drafts) {
                                int child = -1;
                                double best_logp = 0.0;
                                for (int i = 1; i < plan.n_nodes; ++i) {
                                    if (int(plan.parent[i]) != cur) continue;
                                    if (child < 0 || plan.node_logp[i] > best_logp) {
                                        child = i;
                                        best_logp = plan.node_logp[i];
                                    }
                                }
                                if (child < 0) break;
                                chain_nodes[m + 1] = child;
                                cur = child;
                                ++m;
                            }
                            std::vector<int> srows(static_cast<size_t>(m + 1));
                            std::vector<uint32_t> stoks(static_cast<size_t>(m + 1));
                            for (int j = 0; j <= m; ++j) {
                                srows[size_t(j)] = chain_nodes[j];
                                stoks[size_t(j)] = plan.node_ids[chain_nodes[j]];
                            }
                            int acc_s = 0;
                            uint32_t final_tok = 0;
                            if (!M.samp_chain_round(samp, srows, stoks, acc_s, final_tok, err))
                                return false;
                            accepted = acc_s;
                            for (int i = 0; i < accepted; ++i) {
                                win.node[i + 1] = chain_nodes[i + 1];
                                cand[i] = stoks[size_t(i + 1)];
                            }
                            win.produced = accepted + 1;
                            cand[accepted] = final_tok;
                        }
                        const int produced = accepted + 1;
                        if (M.opts.spec_debug && rep == 0 && s_rounds < 8) {
                            std::fprintf(
                                stderr,
                                "[tree r%lld T=%d start=%d anchor=%u acc=%d nodes=%d br=%d%s] cand=",
                                (long long)s_rounds, TT, start, anchor, accepted, plan.n_nodes,
                                plan.n_branch, used_suffix ? " suffix" : "");
                            for (int i = 0; i < produced; ++i)
                                std::fprintf(stderr, "%u%s", cand[i],
                                             i == produced - 1 ? "" : ",");
                            std::fprintf(stderr, "\n");
                        }
                        int emit = produced;
                        bool eos_hit = false;
                        for (int i = 0; i < produced; ++i) {
                            if (!ignore_eos && is_eos_token(cand[i])) {
                                emit = i + 1;
                                eos_hit = true;
                                break;
                            }
                        }
                        int state_rows = produced;
                        if (eos_hit && (emit - 1) < accepted) state_rows = emit + 1;
                        win.produced = state_rows;
                        const int room = gen_n - int(gen.size());
                        const int add_n = std::min(emit, room);
                        for (int i = 0; i < add_n; ++i) gen.push_back(cand[i]);
                        if (!samp_greedy) M.samp_update_tokens(samp, cand, add_n);
                        if (M.spec_use_suffix) M.suffix.append_tokens(cand, add_n);

                        // P7C-5A: stash the winning-path rollback (GDN rec+conv
                        // restore, PLE GPU hist restore, QSA KV/indexer commit);
                        // the next round launches it on the side stream right
                        // after its draft graph so it overlaps host tree
                        // build + PLE/embed prepare with no GPU contention.
                        M.rb_pending = true;
                        M.rb_pending_win = win;
                        M.rb_pending_has_cd = M.build_qsa_commit_desc(M.rb_pending_cd, start, win);
                        // Exact CPU PLE state advance to start + state_rows.
                        M.pc.seq_len = int64_t(start) + state_rows;
                        if (state_rows >= 2) {
                            M.pc.last_tokens[0] =
                                int(plan.node_ids[win.node[state_rows - 2]]);
                            M.pc.last_tokens[1] =
                                int(plan.node_ids[win.node[state_rows - 1]]);
                        } else {
                            M.pc.last_tokens[0] = snap_lt1;
                            M.pc.last_tokens[1] = int(plan.node_ids[0]);
                        }
                        // The verify graphs copy p_pos -> qctx.pos_dev at replay
                        // start (prepare_batch_tree_host sets p_pos = start), so
                        // no extra qctx.pos_dev H2D is needed in the tree loop.
                        ENG_CUDA_TRY(cudaEventRecord(M.ev_pr0, M.stream));
                        dflash2_project_taps_to_ring_path_launch(M.df, M.df.tap_buf, win, start,
                                                                 M.stream);
                        dflash2_commit_ctx_launch(M.df, start, state_rows, M.stream);
                        ENG_CUDA_TRY(cudaEventRecord(M.ev_pr1, M.stream));
                        M.cur_pos = int64_t(start) + state_rows;
                        // P5K-2A: no stream sync here. All rollback/commit/
                        // project kernels are stream-ordered ahead of the next
                        // round's draft/verify launches; the next round's sync
                        // completes them and harvests ev_rb/ev_pr timings. Host
                        // embed/suffix work now overlaps these kernels.
                        pending_timing = true;
                        if (M.dyn_enabled)
                            M.dyn_on_decode_round(state_rows, TT, Impl::kDynOnlineMaxSwapsT8,
                                                  win.node, true);

                        ++s_rounds;
                        s_accepted += accepted;
                        if (used_suffix) {
                            ++M.suffix_rounds_used;
                            M.suffix_rounds_accepted += accepted;
                        }
                        M.suffix_gate_observe(used_suffix, accepted);
                        s_produced += add_n;
                        if (accepted < 16) s_hist[size_t(accepted)] += 1;
                        if (TT == 1) ++s_t1_rounds;
                        else if (TT == 2) ++s_t2_rounds;
                        else if (TT == 3) ++s_t3_rounds;
                        else if (TT == 4) ++s_t4_rounds;
                        else if (TT == 8) ++s_t8_rounds;
                        pos = start + state_rows;
                        if (eos_hit) stop = true;
                    }
                    if (pending_timing) {
                        if (M.rb_pending) {
                            ENG_CUDA_TRY(cudaEventRecord(M.ev_work_done, M.stream));
                            M.launch_pending_rollback();
                        }
                        ENG_CUDA_TRY(cudaStreamSynchronize(M.stream));
                        if (M.rollback_stream)
                            ENG_CUDA_TRY(cudaStreamSynchronize(M.rollback_stream));
                        M.rb_side_pending = false;
                        s_rollback_ms += event_ms(M.ev_rb0, M.ev_rb1);
                        s_project_ms += event_ms(M.ev_pr0, M.ev_pr1);
                        pending_timing = false;
                    }
                } else {
                    // ---- P5B-2C linear T=8 verify path (spec_tree=0) ----
                    s_hist.assign(8, 0);
                    std::vector<uint32_t> draft(size_t(dflash2::kDraft));
                while (!stop && int(gen.size()) < gen_n) {
                    const int start = pos;
                    if (int64_t(start) != M.pc.seq_len)
                        throw std::runtime_error("gen spec: PLE pos mismatch at " +
                                                 std::to_string(start) + " vs " +
                                                 std::to_string(M.pc.seq_len));
                    const uint32_t anchor = gen.back();
                    const auto tdr0 = Clock::now();
                    int draft_count = dflash2::kDraft;
                    bool used_suffix = false;
                    if (M.suffix_gate_allow()) {
                        std::vector<uint32_t> sd;
                        int ml = 0;
                        const int smin = M.suffix_effective_min_match();
                        const int n = M.suffix.propose(dflash2::kDraft, smin, sd, ml);
                        if (ml >= smin && n > 0 && M.suffix_use_allowed(ml)) {
                            used_suffix = true;
                            draft_count = std::min(n, dflash2::kDraft);
                            ++s_suffix_rounds;
                            s_suffix_tokens += draft_count;
                            for (int i = 0; i < draft_count; ++i) draft[size_t(i)] = sd[size_t(i)];
                            for (int i = draft_count; i < dflash2::kDraft; ++i)
                                draft[size_t(i)] = draft[size_t(draft_count - 1)];
                        }
                    }
                    if (!used_suffix) {
                        // DFlash2 draft: noise block row0 = anchor embedding, rows 1..7 = mask.
                        embed_decode_row(M.model.embed, int(anchor), M.emb_tmp.data());
                        std::memcpy(M.p_noise_embed, M.emb_tmp.data(), 2048 * sizeof(float));
                        ENG_CUDA_TRY(cudaMemcpyAsync(M.df.noise_embed_dev, M.p_noise_embed,
                                                     size_t(2048) * sizeof(float),
                                                     cudaMemcpyHostToDevice, M.stream));
                        int32_t start_i32 = start;
                        ENG_CUDA_TRY(cudaMemcpyAsync(M.d_draft_start, &start_i32,
                                                     sizeof(int32_t), cudaMemcpyHostToDevice,
                                                     M.stream));
                        ENG_CUDA_TRY(cudaEventRecord(M.ev_dr0, M.stream));
                        if (M.graph_draft) {
                            ENG_CUDA_TRY(cudaGraphLaunch(M.graph_draft, M.stream));
                        } else {
                            dflash2_forward_launch(M.df, start, nullptr, 0, false, M.stream);
                            dflash2_hidden_proj_launch(M.df, dflash2::kDraft, M.stream);
                        }
                        ENG_CUDA_TRY(cudaEventRecord(M.ev_dr1, M.stream));
                        // Fused selector head: reads the target 5-bit lm_head once for all
                        // 7 draft rows (packed xpack fragments) and emits per-row top-16.
                        if (M.graph_sel) {
                            ENG_CUDA_TRY(cudaGraphLaunch(M.graph_sel, M.stream));
                        } else {
                            lm_head_topk16_fused_launch(M.gpu.lm_head, M.df.draft_hidden,
                                                        dflash2::kDraft, M.lhc, M.d_topk_ids,
                                                        M.d_topk_vals, M.stream);
                        }
                        ENG_CUDA_TRY(cudaEventRecord(M.ev_sel1, M.stream));
                        ENG_CUDA_TRY(cudaMemcpyAsync(M.p_topk_ids, M.d_topk_ids,
                                                     size_t(dflash2::kDraft) * dflash2::kTopK *
                                                         sizeof(int32_t),
                                                     cudaMemcpyDeviceToHost, M.stream));
                        ENG_CUDA_TRY(cudaMemcpyAsync(M.p_topk_vals, M.d_topk_vals,
                                                     size_t(dflash2::kDraft) * dflash2::kTopK *
                                                         sizeof(float),
                                                     cudaMemcpyDeviceToHost, M.stream));
                        ENG_CUDA_TRY(cudaMemcpyAsync(M.p_hproj, M.df.h_proj,
                                                     size_t(dflash2::kDraft) * dflash2::kRank *
                                                         sizeof(float),
                                                     cudaMemcpyDeviceToHost, M.stream));
                        if (M.dyn_deferred_pending) M.dyn_launch_deferred();
                        ENG_CUDA_TRY(cudaStreamSynchronize(M.stream));
                        const auto tch0 = Clock::now();
                        dflash2_select_chain_host(M.df, anchor, dflash2::kDraft, M.p_topk_ids,
                                                  M.p_topk_vals, M.p_hproj, draft.data());
                        const double chain_ms = secs_since(tch0) * 1000.0;
                        const double fwd_ms = event_ms(M.ev_dr0, M.ev_dr1);
                        const double sel_gpu_ms = event_ms(M.ev_dr1, M.ev_sel1);
                        s_draft_fwd_ms += fwd_ms;
                        s_selector_gpu_ms += sel_gpu_ms;
                        s_selector_ms += sel_gpu_ms + chain_ms;
                        draft_count = dflash2::kDraft;
                    }
                    s_draft_ms += secs_since(tdr0) * 1000.0;
                    toks8[0] = anchor;
                    for (int i = 0; i < dflash2::kDraft; ++i)
                        toks8[1 + i] = draft[size_t(i)];

                    // Snapshot pre-verify GDN rec/conv + PLE GPU hist (CPU PLE saved below).
                    const int snap_lt0 = M.pc.last_tokens[0];
                    const int snap_lt1 = M.pc.last_tokens[1];
                    ENG_CUDA_TRY(cudaEventRecord(M.ev_snap0, M.stream));
                    gdn_rollback_snapshot_launch(M.gdn_rb, M.stream);
                    ple_gpu_snapshot_hist(M.ple_gpu, M.d_ple_hist_snap, M.stream);
                    ENG_CUDA_TRY(cudaEventRecord(M.ev_snap1, M.stream));

                    const bool use_spec_graph = use_graph && M.graph_t8_spec_lo;
                    const bool pflag = M.opts.profile && rep == 0 && !use_spec_graph;
                    if (pflag) M.prof_reset_unit();
                    if (!M.prepare_batch_host(toks8, 8, start, pflag, err)) {
                        M.cap_taps = false; M.cap_active = false;
                        M.gdn_rb_token_save = nullptr; M.gdn_rb_save_T = 0;
                        return false;
                    }
                    ENG_CUDA_TRY(cudaEventRecord(M.ev_ver0, M.stream));
                    if (use_spec_graph) {
                        if (!M.launch_spec_t8_graph(start, err)) return false;
                    } else {
                        M.cap_taps = true;
                        M.cap_active = true;
                        M.cap_tap_mode = M.opts.tap_mode;
                        M.cap_tap_buf = M.df.tap_buf;
                        M.gdn_rb_token_save = M.gdn_rb.token_save;
                        M.gdn_rb_save_T = M.gdn_rb.max_save_T;
                        bool ok = M.launch_forward_gpu(8, start, -1, pflag, err);
                        if (ok) {
                            if (pflag) M.prof_begin(F_HC);
                            M.head_mix_combine(8);
                            if (pflag) M.prof_end();
                            if (pflag) M.prof_begin(F_LM);
                            lm_head_forward_argmax_launch(M.gpu.lm_head, M.d_mixed, 8, M.lhc, M.lhc.argmax, M.stream);
                            if (pflag) M.prof_end();
                        }
                        M.cap_taps = false;
                        M.cap_active = false;
                        M.gdn_rb_token_save = nullptr;
                        M.gdn_rb_save_T = 0;
                        if (!ok) return false;
                    }
                    ple_gpu_save_nvec(M.ple_gpu, 8, M.d_ple_nvec_save, M.stream);
                    ENG_CUDA_TRY(cudaMemcpyAsync(M.p_argmax, M.lhc.argmax, 8 * sizeof(int32_t),
                                                 cudaMemcpyDeviceToHost, M.stream));
                    ENG_CUDA_TRY(cudaEventRecord(M.ev_ver1, M.stream));
                    ENG_CUDA_TRY(cudaStreamSynchronize(M.stream));
                    if (pflag) {
                        M.prof_finalize_add();
                        ++profiled_steps;
                    }

                    int accepted = 0;
                    uint32_t final_tok = 0;
                    if (samp_greedy) {
                        while (accepted < draft_count &&
                               uint32_t(M.p_argmax[accepted]) == draft[size_t(accepted)])
                            ++accepted;
                        final_tok = uint32_t(M.p_argmax[accepted]);
                    } else {
                        std::vector<int> srows(static_cast<size_t>(draft_count + 1));
                        std::vector<uint32_t> stoks(static_cast<size_t>(draft_count + 1));
                        for (int j = 0; j <= draft_count; ++j) srows[size_t(j)] = j;
                        stoks[0] = anchor;
                        for (int j = 0; j < draft_count; ++j)
                            stoks[size_t(j + 1)] = draft[size_t(j)];
                        if (!M.samp_chain_round(samp, srows, stoks, accepted, final_tok, err))
                            return false;
                    }
                    uint32_t cand[8];
                    for (int i = 0; i < accepted; ++i) cand[i] = draft[size_t(i)];
                    cand[accepted] = final_tok;
                    const int produced = accepted + 1;
                    if (M.opts.spec_debug && rep == 0 && s_rounds < 8) {
                        std::fprintf(stderr, "[spec r%lld start=%d anchor=%u acc=%d] draft=",
                                     (long long)s_rounds, start, anchor, accepted);
                        for (int i = 0; i < 7; ++i)
                            std::fprintf(stderr, "%u%s", draft[size_t(i)], i == 6 ? "" : ",");
                        std::fprintf(stderr, " targ=");
                        for (int i = 0; i < 8; ++i)
                            std::fprintf(stderr, "%d%s", M.p_argmax[i], i == 7 ? "" : ",");
                        if (!used_suffix) {
                            std::fprintf(stderr, " top1=");
                            for (int i = 0; i < 7; ++i)
                                std::fprintf(stderr, "%d%s", M.p_topk_ids[size_t(i) * 16],
                                             i == 6 ? "" : ",");
                        }
                        std::fprintf(stderr, "\n");
                    }
                    int emit = produced;
                    bool eos_hit = false;
                    for (int i = 0; i < produced; ++i) {
                        if (!ignore_eos && is_eos_token(cand[i])) {
                            emit = i + 1;
                            eos_hit = true;
                            break;
                        }
                    }
                    int state_rows = produced;
                    if (eos_hit && (emit - 1) < accepted) state_rows = emit + 1;
                    if (state_rows > 8) state_rows = 8;
                    const int room = gen_n - int(gen.size());
                    const int add_n = std::min(emit, room);
                    for (int i = 0; i < add_n; ++i) gen.push_back(cand[i]);
                    if (!samp_greedy) M.samp_update_tokens(samp, cand, add_n);
                    if (M.spec_use_suffix) M.suffix.append_tokens(cand, add_n);

                    ENG_CUDA_TRY(cudaEventRecord(M.ev_rb0, M.stream));
                    if (state_rows < 8) {
                        gdn_rollback_restore_launch(M.gdn_rb, state_rows, M.stream);
                        ple_gpu_rollback_hist_launch(M.ple_gpu, M.d_ple_hist_snap,
                                                     M.d_ple_nvec_save, state_rows, M.stream);
                    }
                    // Exact CPU PLE state rollback/advance to start+state_rows.
                    M.pc.seq_len = int64_t(start) + state_rows;
                    if (state_rows >= 2) {
                        M.pc.last_tokens[0] = int(toks8[state_rows - 2]);
                        M.pc.last_tokens[1] = int(toks8[state_rows - 1]);
                    } else {
                        M.pc.last_tokens[0] = snap_lt1;
                        M.pc.last_tokens[1] = int(toks8[0]);
                    }
                    M.p_pos[0] = start + state_rows;
                    ENG_CUDA_TRY(cudaMemcpyAsync(M.qctx.pos_dev, M.p_pos, sizeof(int32_t),
                                                 cudaMemcpyHostToDevice, M.stream));
                    ENG_CUDA_TRY(cudaEventRecord(M.ev_rb1, M.stream));

                    ENG_CUDA_TRY(cudaEventRecord(M.ev_pr0, M.stream));
                    dflash2_project_taps_to_ring_launch(M.df, M.df.tap_buf, state_rows, start,
                                                        M.stream);
                    dflash2_commit_ctx_launch(M.df, start, state_rows, M.stream);
                    ENG_CUDA_TRY(cudaEventRecord(M.ev_pr1, M.stream));
                    M.cur_pos = int64_t(start) + state_rows;
                    ENG_CUDA_TRY(cudaStreamSynchronize(M.stream));
                    if (M.dyn_enabled)
                        M.dyn_on_decode_round(state_rows, 8, Impl::kDynOnlineMaxSwapsT8,
                                              nullptr, true);

                    s_snap_ms += event_ms(M.ev_snap0, M.ev_snap1);
                    s_verify_ms += event_ms(M.ev_ver0, M.ev_ver1);
                    s_rollback_ms += event_ms(M.ev_rb0, M.ev_rb1);
                    s_project_ms += event_ms(M.ev_pr0, M.ev_pr1);
                    ++s_rounds;
                    s_accepted += accepted;
                    if (used_suffix) {
                        ++M.suffix_rounds_used;
                        M.suffix_rounds_accepted += accepted;
                    }
                    M.suffix_gate_observe(used_suffix, accepted);
                    s_produced += add_n;
                    if (accepted < 8) s_hist[size_t(accepted)] += 1;
                    ++s_t8_rounds;
                    pos = start + state_rows;
                    if (eos_hit) stop = true;
                }
                }
                if (rep == 0) {
                    out.spec_active = true;
                    out.spec_tree = M.opts.spec_tree;
                    out.spec_tokens = M.opts.spec_tokens;
                    out.spec_adaptive = M.opts.spec_adaptive;
                    out.spec_t1_rounds = s_t1_rounds;
                    out.spec_t2_rounds = s_t2_rounds;
                    out.spec_t3_rounds = s_t3_rounds;
                    out.spec_t4_rounds = s_t4_rounds;
                    out.spec_t8_rounds = s_t8_rounds;
                    out.spec_rounds = s_rounds;
                    out.spec_accepted_drafts = s_accepted;
                    out.spec_produced_tokens = s_produced;
                    out.spec_accept_hist = s_hist;
                    out.spec_tree_rounds = s_tree_rounds;
                    out.spec_tree_branch_rounds = s_tree_branch_rounds;
                    out.spec_tree_nodes_sum = s_tree_nodes_sum;
                    out.spec_tree_branch_sum = s_tree_branch_sum;
                    out.spec_draft_ms = s_draft_ms;
                    out.spec_selector_ms = s_selector_ms;
                    out.spec_draft_fwd_ms = s_draft_fwd_ms;
                    out.spec_selector_gpu_ms = s_selector_gpu_ms;
                    out.spec_snapshot_ms = s_snap_ms;
                    out.spec_verify_ms = s_verify_ms;
                    out.spec_rollback_ms = s_rollback_ms;
                    out.spec_project_ms = s_project_ms;
                    out.spec_suffix_rounds = s_suffix_rounds;
                    out.spec_suffix_tokens = s_suffix_tokens;
                }
                if (rep == 0 && M.opts.spec_debug && M.tree_pipeline) {
                    std::printf(
                        "[evict] T histogram: T1=%lld T2=%lld T3=%lld T4=%lld T8=%lld\n",
                        (long long)s_t1_rounds, (long long)s_t2_rounds,
                        (long long)s_t3_rounds, (long long)s_t4_rounds,
                        (long long)s_t8_rounds);
                    std::fflush(stdout);
                }
            } else if (use_graph) {
                bool stop = !ignore_eos && is_eos_token(tok);
                for (int i = 1; i < gen_n && !stop; ++i) {
                    uint32_t next = 0;
                    if (!M.decode_step_graph(prev, pos, next, err)) return false;
                    if (!samp_greedy) {
                        std::vector<int> srows{0};
                        std::vector<uint32_t> stoks{prev};
                        int acc0 = 0;
                        uint32_t sampled = 0;
                        if (!M.samp_chain_round(samp, srows, stoks, acc0, sampled, err))
                            return false;
                        next = sampled;
                    }
                    if (M.dyn_enabled)
                        M.dyn_on_decode_round(1, 1, Impl::kDynOnlineMaxSwapsT1,
                                              nullptr, true);
                    prev = next;
                    ++pos;
                    gen.push_back(prev);
                    if (!samp_greedy) M.samp_update_tokens(samp, &prev, 1);
                    if (!ignore_eos && is_eos_token(prev)) stop = true;
                }
            } else {
                bool stop = !ignore_eos && is_eos_token(tok);
                for (int i = 1; i < gen_n && !stop; ++i) {
                    const bool pflag = (M.opts.profile && rep == 0);
                    if (!M.forward_layers(&prev, 1, pos, pflag, err)) return false;
                    ++pos;
                    uint32_t next_tok = 0;
                    if (!M.head_last_argmax(0, pflag, next_tok, err)) return false;
                    if (!samp_greedy) {
                        std::vector<int> srows{0};
                        std::vector<uint32_t> stoks{prev};
                        int acc0 = 0;
                        uint32_t sampled = 0;
                        if (!M.samp_chain_round(samp, srows, stoks, acc0, sampled, err))
                            return false;
                        next_tok = sampled;
                    }
                    prev = next_tok;
                    if (M.dyn_enabled)
                        M.dyn_on_decode_round(1, 1, Impl::kDynOnlineMaxSwapsT1,
                                              nullptr, true);
                    if (pflag) {
                        M.prof_finalize_add();
                        ++profiled_steps;
                    }
                    gen.push_back(prev);
                    if (!samp_greedy) M.samp_update_tokens(samp, &prev, 1);
                    if (!ignore_eos && is_eos_token(prev)) stop = true;
                }
            }
            const double decode_wall = secs_since(td0);
            if (rep == 0) {
                out.prefill_layers_s = prefill_layers_s;
                out.ttft_s = ttft_s;
            }
            decode_sum += decode_wall;
            M.sync_moe_stats();
            out.moe = M.moe_stats;
            if (M.dyn_enabled) {
                out.dynamic_enabled = true;
                out.dynamic_swaps_prefill = M.dyn_swaps_prefill;
                out.dynamic_swaps_decode = M.dyn_swaps_decode;
                out.dynamic_committed_tokens = M.dyn_committed_tokens;
                out.dynamic_swap_ms_prefill = M.dyn_swap_ms_prefill;
                out.dynamic_swap_ms_decode = M.dyn_swap_ms_decode;
                out.dynamic_swap_ms = M.dyn_swap_ms_prefill + M.dyn_swap_ms_decode;
                out.dynamic_restore_ms = M.dyn_restore_ms;
                out.dynamic_hot_hit_rate = out.moe.hit_pct();
                const uint64_t dec_routes =
                    out.moe.routes >= M.dyn_prefill_routes ? out.moe.routes - M.dyn_prefill_routes
                                                           : 0;
                const uint64_t dec_hot =
                    out.moe.hot >= M.dyn_prefill_hot ? out.moe.hot - M.dyn_prefill_hot : 0;
                out.dynamic_decode_hot_hit_rate =
                    dec_routes ? 100.0 * double(dec_hot) / double(dec_routes) : 0.0;
                out.dynamic_committed_hot_hit_rate =
                    M.dyn_committed_routes ? 100.0 * double(M.dyn_committed_hot) /
                                                 double(M.dyn_committed_routes)
                                           : 0.0;
            }
            all_gen.push_back(std::move(gen));
            if (rep == 0) M.dump_qsa_probe();
        }
        out.tokens = all_gen[0];
        out.gen_tokens = int(out.tokens.size());
        if (!samp_greedy) {
            out.sampling_ms = samp.ms;
            out.sampling_calls = samp.calls;
        }
        out.decode_s = decode_sum / double(repeats);
        const int decode_steps = out.gen_tokens - 1;
        if (decode_steps > 0) {
            out.decode_ms_per_tok = out.decode_s * 1000.0 / double(decode_steps);
            out.decode_tok_s = double(decode_steps) / out.decode_s;
        }
        out.prefill_tok_s = out.prefill_layers_s > 0 ? double(P) / out.prefill_layers_s : 0.0;
        out.det_2x = true;
        for (int rep = 1; rep < repeats; ++rep) {
            const auto& a = all_gen[0];
            const auto& b = all_gen[rep];
            if (a != b) {
                out.det_2x = false;
                if (out.first_diff_repeat < 0) {
                    out.first_diff_repeat = rep;
                    for (size_t i = 0; i < a.size(); ++i) {
                        if (i >= b.size() || a[i] != b[i]) {
                            out.first_diff_index = int(i);
                            break;
                        }
                    }
                }
            }
        }
        if (M.opts.profile && profiled_steps > 0 && !(M.opts.cuda_graph && M.info.cuda_graph_enabled)) {
            out.profile = M.prof_snapshot(profiled_steps);
            out.profile_valid = true;
        }
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        return false;
    }
}

bool CitrusEngine::run_gen_stream(const std::vector<uint32_t>& prompt, int gen_n,
                                  size_t resume_prefix_len,
                                  const std::vector<size_t>& capture_positions,
                                  const GenStreamCallbacks& cb, GenResult& out,
                                  std::string& err, const SamplingParams& sampling) {
    return run_gen_stream_core(prompt, nullptr, gen_n, resume_prefix_len, capture_positions,
                               cb, out, err, sampling);
}

bool CitrusEngine::run_gen_stream_mm(const std::vector<uint32_t>& prompt,
                                     const MultimodalInput& mm, int gen_n,
                                     size_t resume_prefix_len,
                                     const std::vector<size_t>& capture_positions,
                                     const GenStreamCallbacks& cb, GenResult& out,
                                     std::string& err, const SamplingParams& sampling) {
    return run_gen_stream_core(prompt, &mm, gen_n, resume_prefix_len, capture_positions, cb,
                               out, err, sampling);
}

bool CitrusEngine::run_gen_stream_core(const std::vector<uint32_t>& prompt,
                                       const MultimodalInput* mm, int gen_n,
                                       size_t resume_prefix_len,
                                       const std::vector<size_t>& capture_positions,
                                       const GenStreamCallbacks& cb, GenResult& out,
                                       std::string& err, const SamplingParams& sampling) {
    Impl& M = *impl_;
    try {
        out = GenResult();
        if (prompt.empty()) throw std::runtime_error("gen: empty prompt");
        if (gen_n <= 0) throw std::runtime_error("gen: gen_n must be positive");
        const int P = int(prompt.size());
        M.set_moe_partial_fp16_flag(P);
        if (resume_prefix_len > size_t(P))
            throw std::runtime_error("run_gen_stream: resume_prefix_len exceeds prompt");
        // Text decode uses RoPE offset 0; multimodal decode sets delta after
        // prefill. Always start a request with the exact text-path state.
        M.set_rope_pos_offset(0);
        M.mm_cur = nullptr;
        M.qctx.mrope_pos3 = nullptr;
        int32_t* d_pos3 = nullptr;
        struct MmRunGuard {
            Impl& M;
            int32_t*& dp;
            ~MmRunGuard() {
                M.mm_cur = nullptr;
                M.qctx.mrope_pos3 = nullptr;
                if (dp) {
                    (void)cudaStreamSynchronize(M.stream);
                    cudaFree(dp);
                    dp = nullptr;
                }
            }
        } mm_guard{M, d_pos3};
        int mm_delta = 0;
        if (mm != nullptr) {
            if (mm->token_pos3.size() != prompt.size() * 3)
                throw std::runtime_error("gen_mm: token_pos3 size mismatch");
            for (const MmImageSpan& sp : mm->images) {
                if (sp.token_start < 0 || sp.n_tokens <= 0 ||
                    sp.token_start + sp.n_tokens > P ||
                    sp.embd.size() != size_t(sp.n_tokens) * 2048)
                    throw std::runtime_error("gen_mm: invalid image span");
                for (int k = 0; k < sp.n_tokens; ++k) {
                    if (prompt[size_t(sp.token_start + k)] != 248056u)
                        throw std::runtime_error(
                            "gen_mm: image span does not cover <|image_pad|>");
                }
            }
            std::vector<int32_t> pos3(mm->token_pos3.begin(), mm->token_pos3.end());
            cudaError_t ce = cudaMalloc(&d_pos3, size_t(P) * 3 * sizeof(int32_t));
            if (ce != cudaSuccess) {
                d_pos3 = nullptr;
                throw std::runtime_error(std::string("gen_mm: cudaMalloc pos3: ") +
                                         cudaGetErrorString(ce));
            }
            ce = cudaMemcpy(d_pos3, pos3.data(), size_t(P) * 3 * sizeof(int32_t),
                            cudaMemcpyHostToDevice);
            if (ce != cudaSuccess)
                throw std::runtime_error(std::string("gen_mm: pos3 upload: ") +
                                         cudaGetErrorString(ce));
            M.mm_cur = mm;
            M.qctx.mrope_pos3 = d_pos3;
            mm_delta = mm->next_text_pos - P;
            if (resume_prefix_len > 0) {
                const int L = int(resume_prefix_len);
                const int expected =
                    (L < P) ? mm->token_pos3[size_t(3) * size_t(L)] : mm->next_text_pos;
                if (M.restored_mrope_text_pos >= 0 &&
                    M.restored_mrope_text_pos != expected)
                    throw std::runtime_error(
                        "gen_mm: restored anchor M-RoPE text position mismatch");
            }
        } else if (resume_prefix_len > 0 && M.restored_mrope_text_pos >= 0 &&
                   M.restored_mrope_text_pos != int(resume_prefix_len)) {
            throw std::runtime_error("gen: restored anchor M-RoPE text position mismatch");
        }
        const int chunk = M.opts.prefill_chunk;
        const bool spec = M.spec_enabled;
        const bool mtp = M.use_mtp;
        if (resume_prefix_len > 0 && mtp)
            throw std::runtime_error("run_gen_stream: prefix resume unsupported with MTP");
        out.prompt_tokens = P;
        out.gen_tokens = gen_n;
        out.repeats = 1;
        M.configure_l2_persist(P + gen_n);
        if (spec && !mtp) {
            if (!M.df.loaded)
                throw std::runtime_error("gen: drafter enabled but DFlash2 not loaded");
            if (!M.gdn_rb.initialized)
                throw std::runtime_error("gen: drafter enabled but GDN rollback not initialized");
            M.spec_timing_init();
        }
        if (mtp) {
            if (!M.mtp_gpu.initialized)
                throw std::runtime_error("gen: drafter=mtp but MTP module not initialized");
            if (!M.gdn_rb.initialized)
                throw std::runtime_error("gen: drafter=mtp but GDN rollback not initialized");
            M.spec_timing_init();
        }
        int profiled_steps = 0;
        M.prof_reset_acc();
        M.reset_moe_stats();
        const bool samp_greedy =
            !(sampling.temperature > 0.0) || !std::isfinite(sampling.temperature);
        const bool ignore_eos = sampling.ignore_eos;
        SampRun samp;
        if (!samp_greedy) M.samp_begin_run(samp, sampling, prompt);
        // Stochastic sampling reads lhc.logits; make the fused lm_head
        // argmax kernels materialize full logits in this mode (greedy keeps
        // the zero-logits-traffic Wave 8 fast path).
        lm_head_set_materialize_logits(!samp_greedy, M.stream);
        const bool resumed = resume_prefix_len > 0;
        if (!resumed) M.reset_sequence();
        ENG_CUDA_TRY(cudaStreamSynchronize(M.stream));
        // P0: map the full prompt's KV backing before any prefill chunk (and
        // therefore before any anchor checkpoint capture) runs. Keeps hot-
        // expert evictions out of the post-capture window.
        if (!M.pre_map_kv_for_prefill(P, err)) return false;
        bool cancelled = false;
        const auto cancel_requested = [&]() -> bool {
            return cb.is_cancelled && cb.is_cancelled();
        };
        const auto t0 = Clock::now();
        int last_T = 0;
        if (spec && !mtp) {
            // Rebuild the suffix matcher from the full prompt so a resumed
            // request sees the exact same history as a cold full prefill.
            if (resumed) {
                M.suffix.reset();
                M.suffix_upto = 0;
                M.suffix_rounds_used = 0;
                M.suffix_rounds_accepted = 0;
                M.suffix_acc_ema = 0.0;
                M.dflash_acc_ema = 0.0;
                M.suffix_ema_n = 0;
                M.dflash_ema_n = 0;
                M.rounds_since_suffix = 0;
            }
            M.suffix.append_tokens(prompt);
            if (M.suffix_upto != P) M.suffix_upto = P;
        }
        // Diagnostic prefill chunk profile: --profile non-graph gen_n == 1.
        const bool pf_prof = M.opts.profile && !M.opts.cuda_graph && gen_n == 1;
        int mtp_cidx = 0;
        // Skip capture positions already covered by the restored prefix.
        size_t cap_idx = 0;
        while (cap_idx < capture_positions.size() &&
               capture_positions[cap_idx] <= resume_prefix_len)
            ++cap_idx;
        for (int off = int(resume_prefix_len); off < P;) {
            if (cancel_requested()) {
                cancelled = true;
                break;
            }
            int end = std::min(P, off + chunk);
            if (cap_idx < capture_positions.size()) {
                const size_t cp = capture_positions[cap_idx];
                if (cp > size_t(off) && cp < size_t(end)) end = int(cp);
            }
            int T = end - off;
            {
                const int tail_extra = (off + T >= P && P > 16) ? (gen_n + 32) : 0;
                if (!M.elastic_prefill_clamp(off, T, tail_extra, err)) {
                    if (spec && !mtp) { M.cap_taps = false; M.cap_active = false; }
                    return false;
                }
            }
            end = off + T;
                if (spec && !mtp) {
                    M.cap_taps = true;
                    // P13B: skip tap capture for chunks older than the draft kWindow.
                    M.cap_active = (off + T > std::max(0, P - dflash2::kWindow));
                    M.cap_tap_mode = M.opts.tap_mode;
                    M.cap_tap_buf = M.df.tap_buf;
                }
                if (!M.forward_layers(prompt.data() + off, T, off, pf_prof, err)) {
                    if (spec && !mtp) { M.cap_taps = false; M.cap_active = false; }
                    return false;
                }
                if (cancel_requested()) {
                    cancelled = true;
                    break;
                }
                if (pf_prof) {
                    ENG_CUDA_TRY(cudaStreamSynchronize(M.stream));
                    M.prof_finalize_add();
                    ++profiled_steps;
                }
                if (mtp) {
                    // P5J: MTP keeps its internal chunk <= 128; slice target
                    // chunks > mtp_chunk into <= mtp_chunk MTP prefill cells.
                    // Pair (R_i, emb(t_{i+1})) into MTP KV cells i:
                    //   off==0: cells 0..T-2 at pos 0..T-2
                    //   off>0 : boundary cell off-1 (saved R_last, emb(t_off))
                    //           plus cells off..off+T-2 (R[0..T-2], emb(t_{off+1..}))
                    auto prep_emb_slice = [&](int c0, int count) -> bool {
                        const int slot = mtp_cidx % M.kMtpEmbRing;
                        if (M.mtp_emb_ev_ready[slot]) {
                            ENG_CUDA_TRY(cudaEventSynchronize(M.mtp_emb_ev[slot]));
                            M.mtp_emb_ev_ready[slot] = false;
                        }
                        float* pbuf = M.p_mtp_emb_ring +
                                      size_t(slot) * size_t(M.mtp_chunk) * 2048;
                        for (int r = 0; r < count; ++r) {
                            const uint32_t tk = prompt[size_t(off + 1 + c0 + r)];
                            embed_decode_row(M.model.embed, int(tk),
                                             pbuf + size_t(r) * 2048);
                        }
                        ENG_CUDA_TRY(cudaMemcpyAsync(
                            M.d_mtp_emb, pbuf, size_t(count) * 2048 * sizeof(float),
                            cudaMemcpyHostToDevice, M.stream));
                        ENG_CUDA_TRY(cudaEventRecord(M.mtp_emb_ev[slot], M.stream));
                        M.mtp_emb_ev_ready[slot] = true;
                        return true;
                    };
                    if (off > 0) {
                        // Boundary cell off-1: exact (saved R_{off-1}, emb(t_off)).
                        {
                            const int slot = mtp_cidx % M.kMtpEmbRing;
                            if (M.mtp_emb_ev_ready[slot]) {
                                ENG_CUDA_TRY(cudaEventSynchronize(M.mtp_emb_ev[slot]));
                                M.mtp_emb_ev_ready[slot] = false;
                            }
                            float* pbuf = M.p_mtp_emb_ring +
                                          size_t(slot) * size_t(M.mtp_chunk) * 2048;
                            embed_decode_row(M.model.embed, int(prompt[size_t(off)]), pbuf);
                            ENG_CUDA_TRY(cudaMemcpyAsync(
                                M.d_mtp_emb, pbuf, 2048 * sizeof(float),
                                cudaMemcpyHostToDevice, M.stream));
                            ENG_CUDA_TRY(cudaEventRecord(M.mtp_emb_ev[slot], M.stream));
                            M.mtp_emb_ev_ready[slot] = true;
                            ++mtp_cidx;
                        }
                        mtp_gpu_step_emb(M.mtp_gpu, M.d_mtp_emb, nullptr, nullptr, *M.cold,
                                         M.d_mtp_r_last, off - 1, nullptr, nullptr, nullptr,
                                         M.stream);
                    }
                    const int cells = T - 1;
                    const int base_pos = off;
                    for (int c0 = 0; c0 < cells; c0 += M.mtp_chunk) {
                        const int ms = std::min(M.mtp_chunk, cells - c0);
                        if (!prep_emb_slice(c0, ms)) return false;
                        mtp_gpu_prefill_chunk_emb(M.mtp_gpu, M.d_mtp_emb, *M.cold,
                                                  M.d_mtp_tgt_res + size_t(c0) * 8192, ms,
                                                  base_pos + c0, M.stream);
                        ++mtp_cidx;
                    }
                    ENG_CUDA_TRY(cudaMemcpyAsync(
                        M.d_mtp_r_last, M.d_mtp_tgt_res + size_t(T - 1) * 8192,
                        size_t(8192) * sizeof(float), cudaMemcpyDeviceToDevice, M.stream));
                } else if (spec) {
                    // P13B: only the last kWindow=2048 positions matter for the
                    // DFlash2 K/V ring (see run_gen note above).
                    const int keep_start = std::max(0, P - dflash2::kWindow);
                    const int r_first = ((std::max(0, keep_start - off)) / 16) * 16;
                    if (r_first < T) {
                        if (T > 16) {
                            if (!M.p_res_out || !M.p_res_out_dev) {
                                err = "prefill spec tap buffer not allocated";
                                M.cap_taps = false;
                                M.cap_active = false;
                                return false;
                            }
                            // Phase 8D: all prefill taps live in the mapped-pinned
                            // p_res_out (rows x 10240) and are projected directly.
                            for (int r0 = r_first; r0 < T; r0 += 16) {
                                const int tr = std::min(16, T - r0);
                                dflash2_project_taps_to_ring_launch(
                                    M.df, M.p_res_out_dev + size_t(r0) * 10240, tr, off + r0,
                                    M.stream);
                            }
                        } else {
                            dflash2_project_taps_to_ring_launch(M.df, M.df.tap_buf, T, off,
                                                                M.stream);
                        }
                        dflash2_commit_ctx_launch(M.df, off + r_first, T - r_first, M.stream);
                    }
                }
            last_T = T;
            off = end;
            if (!mtp) ++mtp_cidx;
            if (cap_idx < capture_positions.size() &&
                size_t(off) == capture_positions[cap_idx]) {
                if (cb.on_prefill_checkpoint) {
                    if (!cb.on_prefill_checkpoint(size_t(off))) {
                        if (spec && !mtp) {
                            M.cap_taps = false;
                            M.cap_active = false;
                        }
                        err = "run_gen_stream: prefill checkpoint aborted";
                        return false;
                    }
                }
                ++cap_idx;
            }
        }
        if (spec && !mtp) {
            M.cap_taps = false;
            M.cap_active = false;
        }
        ENG_CUDA_TRY(cudaStreamSynchronize(M.stream));
        if (cancelled || cancel_requested()) {
            out.cancelled = true;
            err = "cancelled";
            return false;
        }
        const double prefill_layers_s = secs_since(t0);
        if (mm != nullptr) {
            // Multimodal prefill complete: generated tokens are text (embedding
            // table rows, no image spans) and use RoPE position slot + delta in
            // all three M-RoPE dimensions. Prefill kernels used the per-slot
            // token_pos3 triples via qctx.mrope_pos3 (MROPE=true).
            M.mm_cur = nullptr;
            M.qctx.mrope_pos3 = nullptr;
            if (d_pos3) {
                ENG_CUDA_TRY(cudaFree(d_pos3));
                d_pos3 = nullptr;
            }
            M.set_rope_pos_offset(mm_delta);
        }
        if (M.opts.profile && !M.opts.cuda_graph) {
            SubProf::global().dump("prefill");
            subprof_reset();
        }
        if (last_T <= 0)
            throw std::runtime_error(
                "run_gen_stream: no prompt tokens prefilled (resume == prompt size)");
        // First generated token from the last prefilled prompt token's residual row.
        uint32_t tok = 0;
        if (!M.head_last_argmax(last_T - 1, false, tok, err)) return false;
        if (!samp_greedy) {
            std::vector<int> srows{0};
            std::vector<uint32_t> stoks{tok};
            int acc0 = 0;
            uint32_t sampled = 0;
            if (!M.samp_chain_round(samp, srows, stoks, acc0, sampled, err)) return false;
            tok = sampled;
            M.samp_update_tokens(samp, &tok, 1);
        }
        const double ttft_s = secs_since(t0);
        if (M.dyn_enabled) M.dyn_on_prefill_done();
        // Decode T=2..16 MMA kernels read the hilo zero sentinel rows from
        // the shared arena; re-zero them once after a large-M prefill.
        if (M.last_forward_prefill) {
            gpu_moe_zero_decode_sentinels(M.moe_ctx, M.stream);
            M.last_forward_prefill = false;
        }
        std::vector<uint32_t> gen;
        gen.reserve(size_t(gen_n));
        bool stream_stopped = false;
        const auto round_flush = [&]() {
            if (cb.on_round_flush) cb.on_round_flush();
        };
        const auto emit_token = [&](uint32_t t) -> bool {
            gen.push_back(t);
            if (cb.on_token && !cb.on_token(t, int(gen.size()) - 1)) {
                stream_stopped = true;
                round_flush();
                return false;
            }
            round_flush();
            return true;
        };
        const auto emit_batch = [&](const uint32_t* c, int n) -> int {
            for (int k = 0; k < n; ++k) {
                gen.push_back(c[k]);
                if (cb.on_token && !cb.on_token(c[k], int(gen.size()) - 1)) {
                    stream_stopped = true;
                    round_flush();
                    return k + 1;
                }
            }
            round_flush();
            return n;
        };
        if (!emit_token(tok)) stream_stopped = true;
        uint32_t prev = tok;
        int pos = P;
        const bool use_graph = M.opts.cuda_graph && M.info.cuda_graph_enabled;
        const auto td0 = Clock::now();
            if (mtp) {
                // ---- Phase 5E-1C native MTP speculative decode ----
                const int K = M.opts.mtp_steps;
                const int TT = K + 1;
                M.mtp_gpu.kv_mtp.seq_len = P - 1;
                int64_t s_rounds = 0, s_acc = 0, s_p1 = 0, s_prod = 0;
                std::vector<uint64_t> s_hist(16, 0);
                double s_draft_ms = 0, s_refresh_ms = 0, s_verify_ms = 0;
                auto event_ms = [](cudaEvent_t a, cudaEvent_t b) {
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, a, b);
                    return double(ms);
                };
                bool stop = (!ignore_eos && is_eos_token(tok)) || stream_stopped;
                while (!stop && int(gen.size()) < gen_n) {
                    if (cancel_requested()) { cancelled = true; stop = true; break; }
                    const int start = pos;
                    if (int64_t(start) != M.pc.seq_len)
                        throw std::runtime_error("gen mtp: PLE pos mismatch at " +
                                                 std::to_string(start) + " vs " +
                                                 std::to_string(M.pc.seq_len));
                    // ---- K draft steps: step 0 uses exact prompt R_last and
                    // cur_tok at MTP cell start-1; step k chains R_mtp. ----
                    const auto td0 = Clock::now();
                    uint32_t draft[3] = {0u, 0u, 0u};
                    for (int k = 0; k < K; ++k) {
                        const uint32_t tk = (k == 0) ? gen.back() : draft[k - 1];
                        embed_decode_row(M.model.embed, int(tk), M.p_mtp_emb_ring);
                        ENG_CUDA_TRY(cudaMemcpyAsync(
                            M.d_mtp_emb, M.p_mtp_emb_ring, 2048 * sizeof(float),
                            cudaMemcpyHostToDevice, M.stream));
                        const float* hin = (k & 1) ? M.d_mtp_r_tmp : M.d_mtp_r_last;
                        float* rout = (k & 1) ? M.d_mtp_r_last : M.d_mtp_r_tmp;
                        mtp_gpu_step_emb(M.mtp_gpu, M.d_mtp_emb, &M.gpu.lm_head, &M.lhc,
                                         *M.cold, hin, start - 1 + k, rout, nullptr,
                                         M.d_mtp_tok_dev, M.stream);
                        ENG_CUDA_TRY(cudaMemcpyAsync(M.p_mtp_tok, M.d_mtp_tok_dev,
                                                     sizeof(uint32_t),
                                                     cudaMemcpyDeviceToHost, M.stream));
                        ENG_CUDA_TRY(cudaStreamSynchronize(M.stream));
                        draft[k] = *M.p_mtp_tok;
                    }
                    s_draft_ms += secs_since(td0) * 1000.0;

                    // ---- linear chain verify [cur_tok, d1..dK] (T=K+1) ----
                    TreePlan plan;
                    uint32_t chain[4];
                    chain[0] = gen.back();
                    for (int k = 0; k < K; ++k) chain[1 + k] = draft[k];
                    build_chain_plan(chain, TT, TT, false, plan);
                    const int snap_lt1 = M.pc.last_tokens[1];
                    ENG_CUDA_TRY(cudaEventRecord(M.ev_ver0, M.stream));
                    ple_gpu_snapshot_hist(M.ple_gpu, M.d_ple_hist_snap, M.stream);
                    if (!M.prepare_batch_tree_host(plan, TT, start, false, err)) return false;
                    const bool use_mtp_graph =
                        use_graph &&
                        ((TT == 2 && M.graph_t2_tree_lo) ||
                         (TT == 3 && M.graph_t3_tree_lo) ||
                         (TT == 4 && M.graph_t4_tree_lo));
                    if (use_mtp_graph) {
                        if (!M.launch_mtp_tree_graph(TT, start, err)) return false;
                    } else {
                        if (!M.launch_forward_gpu_tree(TT, start, -1, false, err))
                            return false;
                        M.head_mix_combine(TT);
                        lm_head_forward_argmax_launch(M.gpu.lm_head, M.d_mixed, TT, M.lhc, M.lhc.argmax, M.stream);
                    }
                    ple_gpu_save_nvec(M.ple_gpu, TT, M.d_ple_nvec_save, M.stream);
                    ENG_CUDA_TRY(cudaMemcpyAsync(M.p_argmax, M.lhc.argmax,
                                                 size_t(TT) * sizeof(int32_t),
                                                 cudaMemcpyDeviceToHost, M.stream));
                    ENG_CUDA_TRY(cudaEventRecord(M.ev_ver1, M.stream));
                    ENG_CUDA_TRY(cudaStreamSynchronize(M.stream));
                    s_verify_ms += event_ms(M.ev_ver0, M.ev_ver1);

                    int acc = 0;
                    uint32_t final_tok = 0;
                    if (samp_greedy) {
                        while (acc < K && uint32_t(M.p_argmax[acc]) == draft[acc]) ++acc;
                        final_tok = uint32_t(M.p_argmax[acc]);
                    } else {
                        std::vector<int> srows(static_cast<size_t>(TT));
                        std::vector<uint32_t> stoks(static_cast<size_t>(TT));
                        for (int j = 0; j < TT; ++j) srows[size_t(j)] = j;
                        stoks[0] = gen.back();
                        for (int j = 0; j < K; ++j) stoks[size_t(j + 1)] = draft[j];
                        if (!M.samp_chain_round(samp, srows, stoks, acc, final_tok, err))
                            return false;
                    }
                    uint32_t cand[4];
                    for (int i = 0; i < acc; ++i) cand[i] = draft[i];
                    cand[acc] = final_tok;
                    const int produced = acc + 1;
                    int emit = produced;
                    bool eos_hit = false;
                    for (int i = 0; i < produced; ++i) {
                        if (!ignore_eos && is_eos_token(cand[i])) {
                            emit = i + 1;
                            eos_hit = true;
                            break;
                        }
                    }
                    int state_rows = produced;
                    if (eos_hit && (emit - 1) < acc) state_rows = emit + 1;
                    if (state_rows > TT) state_rows = TT;
                    const int room = gen_n - int(gen.size());
                    const int add_n = std::min(emit, room);
                    {
                        const int emitted_mtp = emit_batch(cand, add_n);
                        if (!samp_greedy)
                            M.samp_update_tokens(samp, cand, emitted_mtp);
                        if (emitted_mtp < add_n) stop = true;
                    }
                    if (M.opts.spec_debug && s_rounds < 8) {
                        std::fprintf(stderr, "[mtp r%lld start=%d anchor=%u acc=%d] draft=",
                                     (long long)s_rounds, start, chain[0], acc);
                        for (int k = 0; k < K; ++k)
                            std::fprintf(stderr, "%u%s", draft[k], k + 1 == K ? "" : ",");
                        std::fprintf(stderr, " targ=");
                        for (int i = 0; i < TT; ++i)
                            std::fprintf(stderr, "%d%s", M.p_argmax[i],
                                         i + 1 == TT ? "" : ",");
                        std::fprintf(stderr, "\n");
                    }
                    // ---- exact target state rollback/commit for winning chain ----
                    RollbackPath win;
                    win.produced = state_rows;
                    for (int i = 0; i < state_rows; ++i) win.node[i] = i;
                    gdn_rollback_restore_tree_launch(M.gdn_rb, win, M.stream);
                    ple_gpu_rollback_hist_tree_launch(M.ple_gpu, M.d_ple_hist_snap,
                                                      M.d_ple_nvec_save, win, M.stream);
                    {
                        QsaCommitDesc cd;
                        if (M.build_qsa_commit_desc(cd, start, win))
                            qsa_tree_commit_launch(cd, M.stream);
                    }
                    M.pc.seq_len = int64_t(start) + state_rows;
                    if (state_rows >= 2) {
                        M.pc.last_tokens[0] =
                            int(plan.node_ids[win.node[state_rows - 2]]);
                        M.pc.last_tokens[1] =
                            int(plan.node_ids[win.node[state_rows - 1]]);
                    } else {
                        M.pc.last_tokens[0] = snap_lt1;
                        M.pc.last_tokens[1] = int(plan.node_ids[0]);
                    }
                    M.p_pos[0] = start + state_rows;
                    ENG_CUDA_TRY(cudaMemcpyAsync(M.qctx.pos_dev, M.p_pos, sizeof(int32_t),
                                                 cudaMemcpyHostToDevice, M.stream));
                    M.cur_pos = int64_t(start) + state_rows;
                    // ---- refresh exact MTP KV cells [start, start+acc) using
                    // target residual rows R[0..acc-1] + emb(d1..d_acc); cell
                    // start+acc (if any) is written next round step 0. ----
                    ENG_CUDA_TRY(cudaEventRecord(M.ev_rb0, M.stream));
                    if (acc > 0) {
                        for (int j = 0; j < acc; ++j)
                            embed_decode_row(M.model.embed, int(draft[j]),
                                             M.p_mtp_emb_ring + size_t(j) * 2048);
                        ENG_CUDA_TRY(cudaMemcpyAsync(
                            M.d_mtp_emb, M.p_mtp_emb_ring,
                            size_t(acc) * 2048 * sizeof(float), cudaMemcpyHostToDevice,
                            M.stream));
                        for (int j = 0; j < acc; ++j)
                            mtp_gpu_step_emb(M.mtp_gpu, M.d_mtp_emb + size_t(j) * 2048,
                                             nullptr, nullptr, *M.cold,
                                             M.d_mtp_tgt_res + size_t(j) * 8192, start + j,
                                             nullptr, nullptr, nullptr, M.stream);
                    }
                    ENG_CUDA_TRY(cudaMemcpyAsync(
                        M.d_mtp_r_last, M.d_mtp_tgt_res + size_t(acc) * 8192,
                        size_t(8192) * sizeof(float), cudaMemcpyDeviceToDevice, M.stream));
                    M.mtp_gpu.kv_mtp.seq_len = start + acc;
                    ENG_CUDA_TRY(cudaEventRecord(M.ev_rb1, M.stream));
                    ENG_CUDA_TRY(cudaStreamSynchronize(M.stream));
                    s_refresh_ms += event_ms(M.ev_rb0, M.ev_rb1);
                    if (M.dyn_enabled)
                        M.dyn_on_decode_round(state_rows, TT, Impl::kDynOnlineMaxSwapsT8,
                                              win.node);
                    ++s_rounds;
                    s_acc += acc;
                    if (acc >= 1) ++s_p1;
                    s_prod += add_n;
                    if (acc < 16) s_hist[size_t(acc)] += 1;
                    pos = start + state_rows;
                    if (eos_hit) stop = true;
                }
                {
                    out.spec_active = true;
                    out.spec_tree = M.opts.spec_tree;
                    out.spec_tokens = M.opts.spec_tokens;
                    out.spec_adaptive = M.opts.spec_adaptive;
                    out.spec_rounds = s_rounds;
                    out.spec_accepted_drafts = s_acc;
                    out.spec_produced_tokens = s_prod;
                    out.spec_accept_hist = s_hist;
                    out.spec_draft_ms = s_draft_ms;
                    out.spec_verify_ms = s_verify_ms;
                    out.mtp_steps = K;
                    out.mtp_rounds = s_rounds;
                    out.mtp_p1_hits = s_p1;
                    out.mtp_accepted_drafts = s_acc;
                    out.mtp_draft_ms = s_draft_ms;
                    out.mtp_refresh_ms = s_refresh_ms;
                    out.mtp_verify_ms = s_verify_ms;
                }
            } else if (spec) {
                M.suffix.append_tokens(&tok, 1);
                const int TT_nom = M.opts.spec_tokens;
                int64_t s_rounds = 0, s_accepted = 0, s_produced = 0;
                int64_t s_t1_rounds = 0, s_t2_rounds = 0, s_t3_rounds = 0;
                int64_t s_t4_rounds = 0, s_t8_rounds = 0;
                std::vector<uint64_t> s_hist;
                int64_t s_suffix_rounds = 0, s_suffix_tokens = 0;
                int64_t s_tree_rounds = 0, s_tree_branch_rounds = 0;
                int64_t s_tree_nodes_sum = 0, s_tree_branch_sum = 0;
                double s_draft_ms = 0, s_selector_ms = 0, s_snap_ms = 0;
                double s_draft_fwd_ms = 0, s_selector_gpu_ms = 0;
                double s_verify_ms = 0, s_rollback_ms = 0, s_project_ms = 0;
                uint32_t toks8[8];
                auto event_ms = [](cudaEvent_t a, cudaEvent_t b) {
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, a, b);
                    return double(ms);
                };
                bool stop = (!ignore_eos && is_eos_token(tok)) || stream_stopped;
                if (M.tree_pipeline) {
                    // ---- P5B-2D Tree-DFlash2 / suffix-chain verification ----
                    // P5K-2A EVICT: with spec_adaptive=1 every round builds an
                    // up-to-8-node frontier (always Tsel=7) and selects
                    // T in {4,8} that maximizes calibrated expected tokens /
                    // round cost; suffix matches keep the full T=8 chain.
                    // spec_adaptive=0 locks the fixed TT_nom (T=4/8/16) tree
                    // graph (fixed T=4 uses Tsel=3/Tmax=4 to save draft work).
                    s_hist.assign(16, 0);
                    std::vector<uint32_t> sd;
                    const bool evict = M.opts.spec_adaptive != 0;
                    bool pending_timing = false;
                    while (!stop && int(gen.size()) < gen_n) {
                        if (cancel_requested()) { cancelled = true; stop = true; break; }
                        int TT = TT_nom;
                        const int start = pos;
                        if (int64_t(start) != M.pc.seq_len)
                            throw std::runtime_error("gen tree: PLE pos mismatch at " +
                                                     std::to_string(start) + " vs " +
                                                     std::to_string(M.pc.seq_len));
                        const uint32_t anchor = gen.back();
                        const auto tdr0 = Clock::now();
                        bool used_suffix = false;
                        int draft_cap = 0;
                        TreePlan plan;
                        if (M.suffix_gate_allow()) {
                            sd.clear();
                            int ml = 0;
                            // P7C-5A: adaptive EVICT probes up to 15 suffix
                            // continuation tokens; an exact chain of >= 8
                            // drafts dispatches the captured T=16 linear-chain
                            // verify graph (graph_t16_tree_lo/hi). Shorter
                            // chains / non-adaptive modes keep TT_nom.
                            const int want =
                                (evict && M.graph_t16_tree_lo) ? 15 : (TT_nom - 1);
                            const int smin = M.suffix_effective_min_match();
                            const int n = M.suffix.propose(want, smin, sd, ml);
                            if (ml >= smin && n > 0 && M.suffix_use_allowed(ml)) {
                                used_suffix = true;
                                const bool use16 =
                                    evict && n >= 8 && M.graph_t16_tree_lo != nullptr;
                                TT = use16 ? 16 : TT_nom;
                                draft_cap = std::min(n, TT - 1);
                                uint32_t chain[16];
                                chain[0] = anchor;
                                for (int i = 0; i < draft_cap; ++i)
                                    chain[1 + i] = sd[size_t(i)];
                                build_chain_plan(chain, 1 + draft_cap, TT, true, plan);
                                ++s_suffix_rounds;
                                s_suffix_tokens += draft_cap;
                                // No draft forward on suffix rounds: release the
                                // pending rollback now so it overlaps the host
                                // plan copy + PLE/embed prepare below.
                                if (M.rb_pending) {
                                    ENG_CUDA_TRY(cudaEventRecord(M.ev_work_done, M.stream));
                                    M.launch_pending_rollback();
                                }
                            }
                        }
                        if (!used_suffix) {
                            embed_decode_row(M.model.embed, int(anchor), M.emb_tmp.data());
                            std::memcpy(M.p_noise_embed, M.emb_tmp.data(), 2048 * sizeof(float));
                            if (evict && M.graph_draft_sel) {
                                // P7C-5A: combined draft+hidden_proj+selector+
                                // H2D/D2H graph (one launch, one sync).
                                *M.p_draft_start = start;
                                ENG_CUDA_TRY(cudaEventRecord(M.ev_dr0, M.stream));
                                ENG_CUDA_TRY(cudaGraphLaunch(M.graph_draft_sel, M.stream));
                                if (M.rb_pending) {
                                    ENG_CUDA_TRY(cudaEventRecord(M.ev_work_done, M.stream));
                                    M.launch_pending_rollback();
                                }
                                ENG_CUDA_TRY(cudaEventRecord(M.ev_sel1, M.stream));
                                if (M.dyn_deferred_pending) M.dyn_launch_deferred();
                                ENG_CUDA_TRY(cudaStreamSynchronize(M.stream));
                                const auto tbuild0 = Clock::now();
                                TT = M.build_tree_plan(dflash2::kDraft, TT_nom, start, anchor,
                                                       plan);
                                const double build_ms = secs_since(tbuild0) * 1000.0;
                                // Combined graph: ev_dr0..ev_sel1 covers the
                                // entire draft forward + hidden_proj + selector
                                // + folded H2D/D2H transfers.
                                const double fwd_ms = event_ms(M.ev_dr0, M.ev_sel1);
                                s_draft_fwd_ms += fwd_ms;
                                s_selector_ms += build_ms;
                                draft_cap = TT - 1;
                                ++s_tree_rounds;
                                s_tree_nodes_sum += plan.n_nodes;
                                s_tree_branch_sum += plan.n_branch;
                                if (plan.n_branch > 0) ++s_tree_branch_rounds;
                            } else {
                                ENG_CUDA_TRY(cudaMemcpyAsync(
                                    M.df.noise_embed_dev, M.p_noise_embed,
                                    size_t(2048) * sizeof(float), cudaMemcpyHostToDevice,
                                    M.stream));
                                int32_t start_i32 = start;
                                ENG_CUDA_TRY(cudaMemcpyAsync(M.d_draft_start, &start_i32,
                                                             sizeof(int32_t),
                                                             cudaMemcpyHostToDevice,
                                                             M.stream));
                                ENG_CUDA_TRY(cudaEventRecord(M.ev_dr0, M.stream));
                                if (M.graph_draft) {
                                    ENG_CUDA_TRY(cudaGraphLaunch(M.graph_draft, M.stream));
                                } else {
                                    dflash2_forward_launch(M.df, start, nullptr, 0, false,
                                                           M.stream);
                                    dflash2_hidden_proj_launch(M.df, dflash2::kDraft,
                                                               M.stream);
                                }
                                // Tsel selection: fixed T=4 uses Tsel=3/Tmax=4;
                                // EVICT (and fixed T=8/16) always uses Tsel=7.
                                int Tsel = dflash2::kDraft;
                                if (!evict && TT_nom == 4 && M.graph_sel_t3) Tsel = 3;
                                ENG_CUDA_TRY(cudaEventRecord(M.ev_dr1, M.stream));
                                if (Tsel == 3 && M.graph_sel_t3) {
                                    ENG_CUDA_TRY(cudaGraphLaunch(M.graph_sel_t3, M.stream));
                                } else if (M.graph_sel) {
                                    ENG_CUDA_TRY(cudaGraphLaunch(M.graph_sel, M.stream));
                                } else {
                                    lm_head_topk16_fused_launch(
                                        M.gpu.lm_head, M.df.draft_hidden, Tsel, M.lhc,
                                        M.d_topk_ids, M.d_topk_vals, M.stream);
                                }
                                ENG_CUDA_TRY(cudaEventRecord(M.ev_sel1, M.stream));
                                ENG_CUDA_TRY(cudaMemcpyAsync(
                                    M.p_topk_ids, M.d_topk_ids,
                                    size_t(Tsel) * dflash2::kTopK * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, M.stream));
                                ENG_CUDA_TRY(cudaMemcpyAsync(
                                    M.p_topk_vals, M.d_topk_vals,
                                    size_t(Tsel) * dflash2::kTopK * sizeof(float),
                                    cudaMemcpyDeviceToHost, M.stream));
                                ENG_CUDA_TRY(cudaMemcpyAsync(
                                    M.p_hproj, M.df.h_proj,
                                    size_t(Tsel) * dflash2::kRank * sizeof(float),
                                    cudaMemcpyDeviceToHost, M.stream));
                                if (M.rb_pending) {
                                    ENG_CUDA_TRY(cudaEventRecord(M.ev_work_done, M.stream));
                                    M.launch_pending_rollback();
                                }
                                if (M.dyn_deferred_pending) M.dyn_launch_deferred();
                                ENG_CUDA_TRY(cudaStreamSynchronize(M.stream));
                                const auto tbuild0 = Clock::now();
                                if (evict) {
                                    TT = M.build_tree_plan(Tsel, TT_nom, start, anchor, plan);
                                } else {
                                    build_dflash_tree(M.df, anchor, Tsel, TT_nom, M.p_topk_ids,
                                                      M.p_topk_vals, M.p_hproj,
                                                      M.evict_params, plan);
                                    TT = TT_nom;
                                }
                                const double build_ms = secs_since(tbuild0) * 1000.0;
                                const double fwd_ms = event_ms(M.ev_dr0, M.ev_dr1);
                                const double sel_gpu_ms = event_ms(M.ev_dr1, M.ev_sel1);
                                s_draft_fwd_ms += fwd_ms;
                                s_selector_gpu_ms += sel_gpu_ms;
                                s_selector_ms += sel_gpu_ms + build_ms;
                                draft_cap = TT - 1;
                                ++s_tree_rounds;
                                s_tree_nodes_sum += plan.n_nodes;
                                s_tree_branch_sum += plan.n_branch;
                                if (plan.n_branch > 0) ++s_tree_branch_rounds;
                            }
                        }
                        s_draft_ms += secs_since(tdr0) * 1000.0;

                        const int snap_lt1 = M.pc.last_tokens[1];

                        const bool use_tree_graph =
                            use_graph && M.tree_graph_for(TT, start) != nullptr;
                        const bool pflag = M.opts.profile && !use_tree_graph;
                        if (pflag) M.prof_reset_unit();
                        if (!M.prepare_batch_tree_host(plan, TT, start, pflag, err)) {
                            M.cap_taps = false;
                            M.cap_active = false;
                            return false;
                        }
                        // P7C-5A: join the side-stream rollback (overlapped
                        // with tree build + prepare_batch_tree_host above)
                        // before the PLE pre-verify snapshot reads restored
                        // history / overwrites the snapshot buffers.
                        if (M.rb_side_pending) {
                            ENG_CUDA_TRY(cudaStreamWaitEvent(M.stream, M.ev_rb_done, 0));
                            M.rb_side_pending = false;
                        }
                        // PLE pre-verify GPU hist snapshot only (P5B-5: GDN uses
                        // root-commit rollback; no rec/conv snapshot launch).
                        ENG_CUDA_TRY(cudaEventRecord(M.ev_snap0, M.stream));
                        ple_gpu_snapshot_hist(M.ple_gpu, M.d_ple_hist_snap, M.stream);
                        ENG_CUDA_TRY(cudaEventRecord(M.ev_snap1, M.stream));
                        ENG_CUDA_TRY(cudaEventRecord(M.ev_ver0, M.stream));
                        if (use_tree_graph) {
                            if (!M.launch_tree_graph(TT, start, err)) return false;
                        } else {
                            M.cap_taps = true;
                            M.cap_active = true;
                            M.cap_tap_mode = M.opts.tap_mode;
                            M.cap_tap_buf = M.df.tap_buf;
                            bool ok = M.launch_forward_gpu_tree(TT, start, -1, pflag, err);
                            if (ok) {
                                if (pflag) M.prof_begin(F_HC);
                                M.head_mix_combine(TT);
                                if (pflag) M.prof_end();
                                if (pflag) M.prof_begin(F_LM);
                                lm_head_forward_argmax_launch(M.gpu.lm_head, M.d_mixed, TT, M.lhc, M.lhc.argmax, M.stream);
                                if (pflag) M.prof_end();
                            }
                            M.cap_taps = false;
                            M.cap_active = false;
                            if (!ok) return false;
                        }
                        // P5K-2A: the verify CUDA graphs fold ple_gpu_save_nvec
                        // and the argmax D2H copy; eager copies only on the
                        // non-graph fallback path.
                        if (!use_tree_graph) {
                            ple_gpu_save_nvec(M.ple_gpu, TT, M.d_ple_nvec_save, M.stream);
                            ENG_CUDA_TRY(cudaMemcpyAsync(M.p_argmax, M.lhc.argmax,
                                                         size_t(TT) * sizeof(int32_t),
                                                         cudaMemcpyDeviceToHost, M.stream));
                        }
                        ENG_CUDA_TRY(cudaEventRecord(M.ev_ver1, M.stream));
                        ENG_CUDA_TRY(cudaStreamSynchronize(M.stream));
                        if (pflag) {
                            M.prof_finalize_add();
                            ++profiled_steps;
                        }
                        // All GPU work queued since the previous verify sync —
                        // including the prior round's rollback/commit/project —
                        // is complete here, so harvest its event timings now.
                        s_snap_ms += event_ms(M.ev_snap0, M.ev_snap1);
                        s_verify_ms += event_ms(M.ev_ver0, M.ev_ver1);
                        if (pending_timing) {
                            s_rollback_ms += event_ms(M.ev_rb0, M.ev_rb1);
                            s_project_ms += event_ms(M.ev_pr0, M.ev_pr1);
                            pending_timing = false;
                        }

                        // Greedy tree walk: follow the child whose token equals
                        // argmax(logits[cur]) until mismatch/leaf/padding cap.
                        // Stochastic mode follows the draft primary chain
                        // (independent of target p) with exact delta rejection.
                        RollbackPath win;
                        win.produced = 1;
                        win.node[0] = 0;
                        int accepted = 0;
                        uint32_t cand[16];
                        if (samp_greedy) {
                            int cur = 0;
                            while (accepted < draft_cap && accepted < TT - 1) {
                                const uint32_t g = uint32_t(M.p_argmax[cur]);
                                int child = -1;
                                for (int i = 1; i < plan.n_nodes; ++i) {
                                    if (int(plan.parent[i]) == cur && plan.node_ids[i] == g) {
                                        child = i;
                                        break;
                                    }
                                }
                                if (child < 0) break;
                                cur = child;
                                ++accepted;
                                win.node[accepted] = child;
                                win.produced = accepted + 1;
                            }
                            const uint32_t bonus = uint32_t(M.p_argmax[cur]);
                            for (int i = 0; i < accepted; ++i)
                                cand[i] = plan.node_ids[win.node[i + 1]];
                            cand[accepted] = bonus;
                        } else {
                            int chain_nodes[17];
                            int m = 0;
                            chain_nodes[0] = 0;
                            int cur = 0;
                            const int max_drafts = std::min(draft_cap, TT - 1);
                            while (m < max_drafts) {
                                int child = -1;
                                double best_logp = 0.0;
                                for (int i = 1; i < plan.n_nodes; ++i) {
                                    if (int(plan.parent[i]) != cur) continue;
                                    if (child < 0 || plan.node_logp[i] > best_logp) {
                                        child = i;
                                        best_logp = plan.node_logp[i];
                                    }
                                }
                                if (child < 0) break;
                                chain_nodes[m + 1] = child;
                                cur = child;
                                ++m;
                            }
                            std::vector<int> srows(static_cast<size_t>(m + 1));
                            std::vector<uint32_t> stoks(static_cast<size_t>(m + 1));
                            for (int j = 0; j <= m; ++j) {
                                srows[size_t(j)] = chain_nodes[j];
                                stoks[size_t(j)] = plan.node_ids[chain_nodes[j]];
                            }
                            int acc_s = 0;
                            uint32_t final_tok = 0;
                            if (!M.samp_chain_round(samp, srows, stoks, acc_s, final_tok, err))
                                return false;
                            accepted = acc_s;
                            for (int i = 0; i < accepted; ++i) {
                                win.node[i + 1] = chain_nodes[i + 1];
                                cand[i] = stoks[size_t(i + 1)];
                            }
                            win.produced = accepted + 1;
                            cand[accepted] = final_tok;
                        }
                        const int produced = accepted + 1;
                        if (M.opts.spec_debug && s_rounds < 8) {
                            std::fprintf(
                                stderr,
                                "[tree r%lld T=%d start=%d anchor=%u acc=%d nodes=%d br=%d%s] cand=",
                                (long long)s_rounds, TT, start, anchor, accepted, plan.n_nodes,
                                plan.n_branch, used_suffix ? " suffix" : "");
                            for (int i = 0; i < produced; ++i)
                                std::fprintf(stderr, "%u%s", cand[i],
                                             i == produced - 1 ? "" : ",");
                            std::fprintf(stderr, "\n");
                        }
                        int emit = produced;
                        bool eos_hit = false;
                        for (int i = 0; i < produced; ++i) {
                            if (!ignore_eos && is_eos_token(cand[i])) {
                                emit = i + 1;
                                eos_hit = true;
                                break;
                            }
                        }
                        int state_rows = produced;
                        if (eos_hit && (emit - 1) < accepted) state_rows = emit + 1;
                        win.produced = state_rows;
                        const int room = gen_n - int(gen.size());
                        const int add_n = std::min(emit, room);
                        {
                            const int emitted_tree = emit_batch(cand, add_n);
                            if (!samp_greedy)
                                M.samp_update_tokens(samp, cand, emitted_tree);
                            if (M.spec_use_suffix)
                                M.suffix.append_tokens(cand, emitted_tree);
                            if (emitted_tree < add_n) stop = true;
                        }

                        // P7C-5A: stash the winning-path rollback (GDN rec+conv
                        // restore, PLE GPU hist restore, QSA KV/indexer commit);
                        // the next round launches it on the side stream right
                        // after its draft graph so it overlaps host tree
                        // build + PLE/embed prepare with no GPU contention.
                        M.rb_pending = true;
                        M.rb_pending_win = win;
                        M.rb_pending_has_cd = M.build_qsa_commit_desc(M.rb_pending_cd, start, win);
                        // Exact CPU PLE state advance to start + state_rows.
                        M.pc.seq_len = int64_t(start) + state_rows;
                        if (state_rows >= 2) {
                            M.pc.last_tokens[0] =
                                int(plan.node_ids[win.node[state_rows - 2]]);
                            M.pc.last_tokens[1] =
                                int(plan.node_ids[win.node[state_rows - 1]]);
                        } else {
                            M.pc.last_tokens[0] = snap_lt1;
                            M.pc.last_tokens[1] = int(plan.node_ids[0]);
                        }
                        // The verify graphs copy p_pos -> qctx.pos_dev at replay
                        // start (prepare_batch_tree_host sets p_pos = start), so
                        // no extra qctx.pos_dev H2D is needed in the tree loop.
                        ENG_CUDA_TRY(cudaEventRecord(M.ev_pr0, M.stream));
                        dflash2_project_taps_to_ring_path_launch(M.df, M.df.tap_buf, win, start,
                                                                 M.stream);
                        dflash2_commit_ctx_launch(M.df, start, state_rows, M.stream);
                        ENG_CUDA_TRY(cudaEventRecord(M.ev_pr1, M.stream));
                        M.cur_pos = int64_t(start) + state_rows;
                        // P5K-2A: no stream sync here. All rollback/commit/
                        // project kernels are stream-ordered ahead of the next
                        // round's draft/verify launches; the next round's sync
                        // completes them and harvests ev_rb/ev_pr timings. Host
                        // embed/suffix work now overlaps these kernels.
                        pending_timing = true;
                        if (M.dyn_enabled)
                            M.dyn_on_decode_round(state_rows, TT, Impl::kDynOnlineMaxSwapsT8,
                                                  win.node, true);

                        ++s_rounds;
                        s_accepted += accepted;
                        if (used_suffix) {
                            ++M.suffix_rounds_used;
                            M.suffix_rounds_accepted += accepted;
                        }
                        M.suffix_gate_observe(used_suffix, accepted);
                        s_produced += add_n;
                        if (accepted < 16) s_hist[size_t(accepted)] += 1;
                        if (TT == 1) ++s_t1_rounds;
                        else if (TT == 2) ++s_t2_rounds;
                        else if (TT == 3) ++s_t3_rounds;
                        else if (TT == 4) ++s_t4_rounds;
                        else if (TT == 8) ++s_t8_rounds;
                        pos = start + state_rows;
                        if (eos_hit) stop = true;
                    }
                    if (pending_timing) {
                        if (M.rb_pending) {
                            ENG_CUDA_TRY(cudaEventRecord(M.ev_work_done, M.stream));
                            M.launch_pending_rollback();
                        }
                        ENG_CUDA_TRY(cudaStreamSynchronize(M.stream));
                        if (M.rollback_stream)
                            ENG_CUDA_TRY(cudaStreamSynchronize(M.rollback_stream));
                        M.rb_side_pending = false;
                        s_rollback_ms += event_ms(M.ev_rb0, M.ev_rb1);
                        s_project_ms += event_ms(M.ev_pr0, M.ev_pr1);
                        pending_timing = false;
                    }
                } else {
                    // ---- P5B-2C linear T=8 verify path (spec_tree=0) ----
                    s_hist.assign(8, 0);
                    std::vector<uint32_t> draft(size_t(dflash2::kDraft));
                while (!stop && int(gen.size()) < gen_n) {
                    if (cancel_requested()) { cancelled = true; stop = true; break; }
                    const int start = pos;
                    if (int64_t(start) != M.pc.seq_len)
                        throw std::runtime_error("gen spec: PLE pos mismatch at " +
                                                 std::to_string(start) + " vs " +
                                                 std::to_string(M.pc.seq_len));
                    const uint32_t anchor = gen.back();
                    const auto tdr0 = Clock::now();
                    int draft_count = dflash2::kDraft;
                    bool used_suffix = false;
                    if (M.suffix_gate_allow()) {
                        std::vector<uint32_t> sd;
                        int ml = 0;
                        const int smin = M.suffix_effective_min_match();
                        const int n = M.suffix.propose(dflash2::kDraft, smin, sd, ml);
                        if (ml >= smin && n > 0 && M.suffix_use_allowed(ml)) {
                            used_suffix = true;
                            draft_count = std::min(n, dflash2::kDraft);
                            ++s_suffix_rounds;
                            s_suffix_tokens += draft_count;
                            for (int i = 0; i < draft_count; ++i) draft[size_t(i)] = sd[size_t(i)];
                            for (int i = draft_count; i < dflash2::kDraft; ++i)
                                draft[size_t(i)] = draft[size_t(draft_count - 1)];
                        }
                    }
                    if (!used_suffix) {
                        // DFlash2 draft: noise block row0 = anchor embedding, rows 1..7 = mask.
                        embed_decode_row(M.model.embed, int(anchor), M.emb_tmp.data());
                        std::memcpy(M.p_noise_embed, M.emb_tmp.data(), 2048 * sizeof(float));
                        ENG_CUDA_TRY(cudaMemcpyAsync(M.df.noise_embed_dev, M.p_noise_embed,
                                                     size_t(2048) * sizeof(float),
                                                     cudaMemcpyHostToDevice, M.stream));
                        int32_t start_i32 = start;
                        ENG_CUDA_TRY(cudaMemcpyAsync(M.d_draft_start, &start_i32,
                                                     sizeof(int32_t), cudaMemcpyHostToDevice,
                                                     M.stream));
                        ENG_CUDA_TRY(cudaEventRecord(M.ev_dr0, M.stream));
                        if (M.graph_draft) {
                            ENG_CUDA_TRY(cudaGraphLaunch(M.graph_draft, M.stream));
                        } else {
                            dflash2_forward_launch(M.df, start, nullptr, 0, false, M.stream);
                            dflash2_hidden_proj_launch(M.df, dflash2::kDraft, M.stream);
                        }
                        ENG_CUDA_TRY(cudaEventRecord(M.ev_dr1, M.stream));
                        // Fused selector head: reads the target 5-bit lm_head once for all
                        // 7 draft rows (packed xpack fragments) and emits per-row top-16.
                        if (M.graph_sel) {
                            ENG_CUDA_TRY(cudaGraphLaunch(M.graph_sel, M.stream));
                        } else {
                            lm_head_topk16_fused_launch(M.gpu.lm_head, M.df.draft_hidden,
                                                        dflash2::kDraft, M.lhc, M.d_topk_ids,
                                                        M.d_topk_vals, M.stream);
                        }
                        ENG_CUDA_TRY(cudaEventRecord(M.ev_sel1, M.stream));
                        ENG_CUDA_TRY(cudaMemcpyAsync(M.p_topk_ids, M.d_topk_ids,
                                                     size_t(dflash2::kDraft) * dflash2::kTopK *
                                                         sizeof(int32_t),
                                                     cudaMemcpyDeviceToHost, M.stream));
                        ENG_CUDA_TRY(cudaMemcpyAsync(M.p_topk_vals, M.d_topk_vals,
                                                     size_t(dflash2::kDraft) * dflash2::kTopK *
                                                         sizeof(float),
                                                     cudaMemcpyDeviceToHost, M.stream));
                        ENG_CUDA_TRY(cudaMemcpyAsync(M.p_hproj, M.df.h_proj,
                                                     size_t(dflash2::kDraft) * dflash2::kRank *
                                                         sizeof(float),
                                                     cudaMemcpyDeviceToHost, M.stream));
                        if (M.dyn_deferred_pending) M.dyn_launch_deferred();
                        ENG_CUDA_TRY(cudaStreamSynchronize(M.stream));
                        const auto tch0 = Clock::now();
                        dflash2_select_chain_host(M.df, anchor, dflash2::kDraft, M.p_topk_ids,
                                                  M.p_topk_vals, M.p_hproj, draft.data());
                        const double chain_ms = secs_since(tch0) * 1000.0;
                        const double fwd_ms = event_ms(M.ev_dr0, M.ev_dr1);
                        const double sel_gpu_ms = event_ms(M.ev_dr1, M.ev_sel1);
                        s_draft_fwd_ms += fwd_ms;
                        s_selector_gpu_ms += sel_gpu_ms;
                        s_selector_ms += sel_gpu_ms + chain_ms;
                        draft_count = dflash2::kDraft;
                    }
                    s_draft_ms += secs_since(tdr0) * 1000.0;
                    toks8[0] = anchor;
                    for (int i = 0; i < dflash2::kDraft; ++i)
                        toks8[1 + i] = draft[size_t(i)];

                    // Snapshot pre-verify GDN rec/conv + PLE GPU hist (CPU PLE saved below).
                    const int snap_lt0 = M.pc.last_tokens[0];
                    const int snap_lt1 = M.pc.last_tokens[1];
                    ENG_CUDA_TRY(cudaEventRecord(M.ev_snap0, M.stream));
                    gdn_rollback_snapshot_launch(M.gdn_rb, M.stream);
                    ple_gpu_snapshot_hist(M.ple_gpu, M.d_ple_hist_snap, M.stream);
                    ENG_CUDA_TRY(cudaEventRecord(M.ev_snap1, M.stream));

                    const bool use_spec_graph = use_graph && M.graph_t8_spec_lo;
                    const bool pflag = M.opts.profile && !use_spec_graph;
                    if (pflag) M.prof_reset_unit();
                    if (!M.prepare_batch_host(toks8, 8, start, pflag, err)) {
                        M.cap_taps = false; M.cap_active = false;
                        M.gdn_rb_token_save = nullptr; M.gdn_rb_save_T = 0;
                        return false;
                    }
                    ENG_CUDA_TRY(cudaEventRecord(M.ev_ver0, M.stream));
                    if (use_spec_graph) {
                        if (!M.launch_spec_t8_graph(start, err)) return false;
                    } else {
                        M.cap_taps = true;
                        M.cap_active = true;
                        M.cap_tap_mode = M.opts.tap_mode;
                        M.cap_tap_buf = M.df.tap_buf;
                        M.gdn_rb_token_save = M.gdn_rb.token_save;
                        M.gdn_rb_save_T = M.gdn_rb.max_save_T;
                        bool ok = M.launch_forward_gpu(8, start, -1, pflag, err);
                        if (ok) {
                            if (pflag) M.prof_begin(F_HC);
                            M.head_mix_combine(8);
                            if (pflag) M.prof_end();
                            if (pflag) M.prof_begin(F_LM);
                            lm_head_forward_argmax_launch(M.gpu.lm_head, M.d_mixed, 8, M.lhc, M.lhc.argmax, M.stream);
                            if (pflag) M.prof_end();
                        }
                        M.cap_taps = false;
                        M.cap_active = false;
                        M.gdn_rb_token_save = nullptr;
                        M.gdn_rb_save_T = 0;
                        if (!ok) return false;
                    }
                    ple_gpu_save_nvec(M.ple_gpu, 8, M.d_ple_nvec_save, M.stream);
                    ENG_CUDA_TRY(cudaMemcpyAsync(M.p_argmax, M.lhc.argmax, 8 * sizeof(int32_t),
                                                 cudaMemcpyDeviceToHost, M.stream));
                    ENG_CUDA_TRY(cudaEventRecord(M.ev_ver1, M.stream));
                    ENG_CUDA_TRY(cudaStreamSynchronize(M.stream));
                    if (pflag) {
                        M.prof_finalize_add();
                        ++profiled_steps;
                    }

                    int accepted = 0;
                    uint32_t final_tok = 0;
                    if (samp_greedy) {
                        while (accepted < draft_count &&
                               uint32_t(M.p_argmax[accepted]) == draft[size_t(accepted)])
                            ++accepted;
                        final_tok = uint32_t(M.p_argmax[accepted]);
                    } else {
                        std::vector<int> srows(static_cast<size_t>(draft_count + 1));
                        std::vector<uint32_t> stoks(static_cast<size_t>(draft_count + 1));
                        for (int j = 0; j <= draft_count; ++j) srows[size_t(j)] = j;
                        stoks[0] = anchor;
                        for (int j = 0; j < draft_count; ++j)
                            stoks[size_t(j + 1)] = draft[size_t(j)];
                        if (!M.samp_chain_round(samp, srows, stoks, accepted, final_tok, err))
                            return false;
                    }
                    uint32_t cand[8];
                    for (int i = 0; i < accepted; ++i) cand[i] = draft[size_t(i)];
                    cand[accepted] = final_tok;
                    const int produced = accepted + 1;
                    if (M.opts.spec_debug && s_rounds < 8) {
                        std::fprintf(stderr, "[spec r%lld start=%d anchor=%u acc=%d] draft=",
                                     (long long)s_rounds, start, anchor, accepted);
                        for (int i = 0; i < 7; ++i)
                            std::fprintf(stderr, "%u%s", draft[size_t(i)], i == 6 ? "" : ",");
                        std::fprintf(stderr, " targ=");
                        for (int i = 0; i < 8; ++i)
                            std::fprintf(stderr, "%d%s", M.p_argmax[i], i == 7 ? "" : ",");
                        if (!used_suffix) {
                            std::fprintf(stderr, " top1=");
                            for (int i = 0; i < 7; ++i)
                                std::fprintf(stderr, "%d%s", M.p_topk_ids[size_t(i) * 16],
                                             i == 6 ? "" : ",");
                        }
                        std::fprintf(stderr, "\n");
                    }
                    int emit = produced;
                    bool eos_hit = false;
                    for (int i = 0; i < produced; ++i) {
                        if (!ignore_eos && is_eos_token(cand[i])) {
                            emit = i + 1;
                            eos_hit = true;
                            break;
                        }
                    }
                    int state_rows = produced;
                    if (eos_hit && (emit - 1) < accepted) state_rows = emit + 1;
                    if (state_rows > 8) state_rows = 8;
                    const int room = gen_n - int(gen.size());
                    const int add_n = std::min(emit, room);
                    {
                        const int emitted_lin = emit_batch(cand, add_n);
                        if (!samp_greedy)
                            M.samp_update_tokens(samp, cand, emitted_lin);
                        if (M.spec_use_suffix)
                            M.suffix.append_tokens(cand, emitted_lin);
                        if (emitted_lin < add_n) stop = true;
                    }

                    ENG_CUDA_TRY(cudaEventRecord(M.ev_rb0, M.stream));
                    if (state_rows < 8) {
                        gdn_rollback_restore_launch(M.gdn_rb, state_rows, M.stream);
                        ple_gpu_rollback_hist_launch(M.ple_gpu, M.d_ple_hist_snap,
                                                     M.d_ple_nvec_save, state_rows, M.stream);
                    }
                    // Exact CPU PLE state rollback/advance to start+state_rows.
                    M.pc.seq_len = int64_t(start) + state_rows;
                    if (state_rows >= 2) {
                        M.pc.last_tokens[0] = int(toks8[state_rows - 2]);
                        M.pc.last_tokens[1] = int(toks8[state_rows - 1]);
                    } else {
                        M.pc.last_tokens[0] = snap_lt1;
                        M.pc.last_tokens[1] = int(toks8[0]);
                    }
                    M.p_pos[0] = start + state_rows;
                    ENG_CUDA_TRY(cudaMemcpyAsync(M.qctx.pos_dev, M.p_pos, sizeof(int32_t),
                                                 cudaMemcpyHostToDevice, M.stream));
                    ENG_CUDA_TRY(cudaEventRecord(M.ev_rb1, M.stream));

                    ENG_CUDA_TRY(cudaEventRecord(M.ev_pr0, M.stream));
                    dflash2_project_taps_to_ring_launch(M.df, M.df.tap_buf, state_rows, start,
                                                        M.stream);
                    dflash2_commit_ctx_launch(M.df, start, state_rows, M.stream);
                    ENG_CUDA_TRY(cudaEventRecord(M.ev_pr1, M.stream));
                    M.cur_pos = int64_t(start) + state_rows;
                    ENG_CUDA_TRY(cudaStreamSynchronize(M.stream));
                    if (M.dyn_enabled)
                        M.dyn_on_decode_round(state_rows, 8, Impl::kDynOnlineMaxSwapsT8,
                                              nullptr, true);

                    s_snap_ms += event_ms(M.ev_snap0, M.ev_snap1);
                    s_verify_ms += event_ms(M.ev_ver0, M.ev_ver1);
                    s_rollback_ms += event_ms(M.ev_rb0, M.ev_rb1);
                    s_project_ms += event_ms(M.ev_pr0, M.ev_pr1);
                    ++s_rounds;
                    s_accepted += accepted;
                    if (used_suffix) {
                        ++M.suffix_rounds_used;
                        M.suffix_rounds_accepted += accepted;
                    }
                    M.suffix_gate_observe(used_suffix, accepted);
                    s_produced += add_n;
                    if (accepted < 8) s_hist[size_t(accepted)] += 1;
                    ++s_t8_rounds;
                    pos = start + state_rows;
                    if (eos_hit) stop = true;
                }
                }
                {
                    out.spec_active = true;
                    out.spec_tree = M.opts.spec_tree;
                    out.spec_tokens = M.opts.spec_tokens;
                    out.spec_adaptive = M.opts.spec_adaptive;
                    out.spec_t1_rounds = s_t1_rounds;
                    out.spec_t2_rounds = s_t2_rounds;
                    out.spec_t3_rounds = s_t3_rounds;
                    out.spec_t4_rounds = s_t4_rounds;
                    out.spec_t8_rounds = s_t8_rounds;
                    out.spec_rounds = s_rounds;
                    out.spec_accepted_drafts = s_accepted;
                    out.spec_produced_tokens = s_produced;
                    out.spec_accept_hist = s_hist;
                    out.spec_tree_rounds = s_tree_rounds;
                    out.spec_tree_branch_rounds = s_tree_branch_rounds;
                    out.spec_tree_nodes_sum = s_tree_nodes_sum;
                    out.spec_tree_branch_sum = s_tree_branch_sum;
                    out.spec_draft_ms = s_draft_ms;
                    out.spec_selector_ms = s_selector_ms;
                    out.spec_draft_fwd_ms = s_draft_fwd_ms;
                    out.spec_selector_gpu_ms = s_selector_gpu_ms;
                    out.spec_snapshot_ms = s_snap_ms;
                    out.spec_verify_ms = s_verify_ms;
                    out.spec_rollback_ms = s_rollback_ms;
                    out.spec_project_ms = s_project_ms;
                    out.spec_suffix_rounds = s_suffix_rounds;
                    out.spec_suffix_tokens = s_suffix_tokens;
                }
                if (M.opts.spec_debug && M.tree_pipeline) {
                    std::printf(
                        "[evict] T histogram: T1=%lld T2=%lld T3=%lld T4=%lld T8=%lld\n",
                        (long long)s_t1_rounds, (long long)s_t2_rounds,
                        (long long)s_t3_rounds, (long long)s_t4_rounds,
                        (long long)s_t8_rounds);
                    std::fflush(stdout);
                }
            } else if (use_graph) {
                bool stop = (!ignore_eos && is_eos_token(tok)) || stream_stopped;
                for (int i = 1; i < gen_n && !stop; ++i) {
                    if (cancel_requested()) { cancelled = true; stop = true; break; }
                    uint32_t next = 0;
                    if (!M.decode_step_graph(prev, pos, next, err)) return false;
                    if (!samp_greedy) {
                        std::vector<int> srows{0};
                        std::vector<uint32_t> stoks{prev};
                        int acc0 = 0;
                        uint32_t sampled = 0;
                        if (!M.samp_chain_round(samp, srows, stoks, acc0, sampled, err))
                            return false;
                        next = sampled;
                    }
                    if (M.dyn_enabled)
                        M.dyn_on_decode_round(1, 1, Impl::kDynOnlineMaxSwapsT1,
                                              nullptr, true);
                    prev = next;
                    ++pos;
                    if (!samp_greedy) M.samp_update_tokens(samp, &prev, 1);
                    if (!emit_token(prev) || (!ignore_eos && is_eos_token(prev))) stop = true;
                }
            } else {
                bool stop = (!ignore_eos && is_eos_token(tok)) || stream_stopped;
                for (int i = 1; i < gen_n && !stop; ++i) {
                    if (cancel_requested()) { cancelled = true; stop = true; break; }
                    const bool pflag = (M.opts.profile);
                    if (!M.forward_layers(&prev, 1, pos, pflag, err)) return false;
                    ++pos;
                    uint32_t next_tok = 0;
                    if (!M.head_last_argmax(0, pflag, next_tok, err)) return false;
                    if (!samp_greedy) {
                        std::vector<int> srows{0};
                        std::vector<uint32_t> stoks{prev};
                        int acc0 = 0;
                        uint32_t sampled = 0;
                        if (!M.samp_chain_round(samp, srows, stoks, acc0, sampled, err))
                            return false;
                        next_tok = sampled;
                    }
                    prev = next_tok;
                    if (M.dyn_enabled)
                        M.dyn_on_decode_round(1, 1, Impl::kDynOnlineMaxSwapsT1,
                                              nullptr, true);
                    if (pflag) {
                        M.prof_finalize_add();
                        ++profiled_steps;
                    }
                    if (!samp_greedy) M.samp_update_tokens(samp, &prev, 1);
                    if (!emit_token(prev) || (!ignore_eos && is_eos_token(prev))) stop = true;
                }
            }
        if (cancelled) {
            ENG_CUDA_TRY(cudaStreamSynchronize(M.stream));
            if (M.rollback_stream)
                ENG_CUDA_TRY(cudaStreamSynchronize(M.rollback_stream));
            M.rb_pending = false;
            M.rb_side_pending = false;
            out.cancelled = true;
            err = "cancelled";
            return false;
        }
        const double decode_wall = secs_since(td0);
        out.prefill_layers_s = prefill_layers_s;
        out.ttft_s = ttft_s;
        M.sync_moe_stats();
        out.moe = M.moe_stats;
        if (M.dyn_enabled) {
            out.dynamic_enabled = true;
            out.dynamic_swaps_prefill = M.dyn_swaps_prefill;
            out.dynamic_swaps_decode = M.dyn_swaps_decode;
            out.dynamic_committed_tokens = M.dyn_committed_tokens;
            out.dynamic_swap_ms_prefill = M.dyn_swap_ms_prefill;
            out.dynamic_swap_ms_decode = M.dyn_swap_ms_decode;
            out.dynamic_swap_ms = M.dyn_swap_ms_prefill + M.dyn_swap_ms_decode;
            out.dynamic_restore_ms = M.dyn_restore_ms;
            out.dynamic_hot_hit_rate = out.moe.hit_pct();
            const uint64_t dec_routes =
                out.moe.routes >= M.dyn_prefill_routes ? out.moe.routes - M.dyn_prefill_routes
                                                       : 0;
            const uint64_t dec_hot =
                out.moe.hot >= M.dyn_prefill_hot ? out.moe.hot - M.dyn_prefill_hot : 0;
            out.dynamic_decode_hot_hit_rate =
                dec_routes ? 100.0 * double(dec_hot) / double(dec_routes) : 0.0;
            out.dynamic_committed_hot_hit_rate =
                M.dyn_committed_routes ? 100.0 * double(M.dyn_committed_hot) /
                                             double(M.dyn_committed_routes)
                                       : 0.0;
        }
        M.dump_qsa_probe();
        out.tokens = std::move(gen);
        out.gen_tokens = int(out.tokens.size());
        if (!samp_greedy) {
            out.sampling_ms = samp.ms;
            out.sampling_calls = samp.calls;
        }
        out.decode_s = decode_wall;
        const int decode_steps = out.gen_tokens - 1;
        if (decode_steps > 0) {
            out.decode_ms_per_tok = out.decode_s * 1000.0 / double(decode_steps);
            out.decode_tok_s = double(decode_steps) / out.decode_s;
        }
        // Honest prefill throughput: only the delta suffix (P - resume) is
        // actually prefilled on a prefix-anchor hit.
        const int prefill_processed = P - int(resume_prefix_len);
        out.prefill_tok_s = (out.prefill_layers_s > 0 && prefill_processed > 0)
                                ? double(prefill_processed) / out.prefill_layers_s
                                : 0.0;
        out.det_2x = true;
        if (M.opts.profile && profiled_steps > 0 &&
            !(M.opts.cuda_graph && M.info.cuda_graph_enabled)) {
            out.profile = M.prof_snapshot(profiled_steps);
            out.profile_valid = true;
        }
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        return false;
    }
}

bool CitrusEngine::run_gen_mm(const std::vector<uint32_t>& prompt, const MultimodalInput& mm,
                              int gen_n, int repeats, GenResult& out, std::string& err,
                              const SamplingParams& sampling) {
    Impl& M = *impl_;
    try {
        out = GenResult();
        if (prompt.empty()) throw std::runtime_error("gen: empty prompt");
        if (gen_n <= 0) throw std::runtime_error("gen: gen_n must be positive");
        if (repeats < 1) repeats = 1;
        if (mm.token_pos3.size() != prompt.size() * 3)
            throw std::runtime_error("gen_mm: token_pos3 size mismatch");
        for (const MmImageSpan& sp : mm.images) {
            if (sp.token_start < 0 || sp.n_tokens <= 0 ||
                sp.token_start + sp.n_tokens > int(prompt.size()) ||
                sp.embd.size() != size_t(sp.n_tokens) * 2048)
                throw std::runtime_error("gen_mm: invalid image span");
            for (int k = 0; k < sp.n_tokens; ++k) {
                if (prompt[size_t(sp.token_start + k)] != 248056u)
                    throw std::runtime_error("gen_mm: image span does not cover <|image_pad|>");
            }
        }
        const int chunk = M.opts.prefill_chunk;
        const int P = int(prompt.size());
        M.set_moe_partial_fp16_flag(P);
        out.prompt_tokens = P;
        out.gen_tokens = gen_n;
        out.repeats = repeats;
        M.configure_l2_persist(P + gen_n);

        // Prompt token_pos3 triples are indexed by absolute slot during prefill.
        // Decode tokens are text: their uniform M-RoPE triple is
        // (slot + delta, slot + delta, slot + delta) with delta =
        // next_text_pos - P, applied through the same rope_pos_off scalar used
        // by the shared CUDA-graph/DFlash2 decode path (bit-identical math).
        int32_t* d_pos3 = nullptr;
        {
            cudaError_t ce = cudaMalloc(&d_pos3, size_t(P) * 3 * sizeof(int32_t));
            if (ce != cudaSuccess) {
                d_pos3 = nullptr;
                throw std::runtime_error(std::string("gen_mm: cudaMalloc pos3: ") +
                                         cudaGetErrorString(ce));
            }
            ce = cudaMemcpy(d_pos3, mm.token_pos3.data(), size_t(P) * 3 * sizeof(int32_t),
                            cudaMemcpyHostToDevice);
            if (ce != cudaSuccess) {
                cudaFree(d_pos3);
                d_pos3 = nullptr;
                throw std::runtime_error(std::string("gen_mm: pos3 upload: ") +
                                         cudaGetErrorString(ce));
            }
        }
        struct MmCleanup {
            Impl& M;
            int32_t*& d;
            ~MmCleanup() {
                M.mm_cur = nullptr;
                M.qctx.mrope_pos3 = nullptr;
                if (d) {
                    (void)cudaStreamSynchronize(M.stream);
                    cudaFree(d);
                    d = nullptr;
                }
            }
        } cleanup{M, d_pos3};
        const int mm_delta = mm.next_text_pos - P;
        M.set_rope_pos_offset(0);

        const bool samp_greedy =
            !(sampling.temperature > 0.0) || !std::isfinite(sampling.temperature);
        const bool ignore_eos = sampling.ignore_eos;
        SampRun samp;
        if (!samp_greedy) M.samp_begin_run(samp, sampling, prompt);
        // Stochastic sampling reads lhc.logits; make the fused lm_head
        // argmax kernels materialize full logits in this mode (greedy keeps
        // the zero-logits-traffic Wave 8 fast path).
        lm_head_set_materialize_logits(!samp_greedy, M.stream);
        std::vector<std::vector<uint32_t>> all_gen;
        double decode_sum = 0.0;
        M.prof_reset_acc();
        for (int rep = 0; rep < repeats; ++rep) {
            M.reset_moe_stats();
            M.reset_sequence();
            if (!samp_greedy && rep > 0) M.samp_reset_repeat(samp, prompt);
            ENG_CUDA_TRY(cudaStreamSynchronize(M.stream));
            M.mm_cur = &mm;
            M.qctx.mrope_pos3 = d_pos3;
            const auto t0 = Clock::now();
            int last_T = 0;
            for (int off = 0; off < P;) {
                int T = std::min(chunk, P - off);
                const int tail_extra = (off + T >= P && P > 16) ? (gen_n + 32) : 0;
                if (!M.elastic_prefill_clamp(off, T, tail_extra, err)) return false;
                if (!M.forward_layers(prompt.data() + off, T, off, false, err)) return false;
                last_T = T;
                off += T;
            }
            ENG_CUDA_TRY(cudaStreamSynchronize(M.stream));
            // Decode tokens are text with uniform M-RoPE slot + mm_delta.
            M.mm_cur = nullptr;
            M.qctx.mrope_pos3 = nullptr;
            M.set_rope_pos_offset(mm_delta);
            const double prefill_layers_s = secs_since(t0);
            uint32_t tok = 0;
            if (!M.head_last_argmax(last_T - 1, false, tok, err)) return false;
            if (!samp_greedy) {
                std::vector<int> srows{0};
                std::vector<uint32_t> stoks{tok};
                int acc0 = 0;
                uint32_t sampled = 0;
                if (!M.samp_chain_round(samp, srows, stoks, acc0, sampled, err))
                    return false;
                tok = sampled;
                M.samp_update_tokens(samp, &tok, 1);
            }
            const double ttft_s = secs_since(t0);
            if (M.dyn_enabled) M.dyn_on_prefill_done();
            if (M.last_forward_prefill) {
                gpu_moe_zero_decode_sentinels(M.moe_ctx, M.stream);
                M.last_forward_prefill = false;
            }
            std::vector<uint32_t> gen;
            gen.reserve(size_t(gen_n));
            gen.push_back(tok);
            uint32_t prev = tok;
            int pos = P;
            const auto td0 = Clock::now();
            bool stop = !ignore_eos && is_eos_token(tok);
            for (int i = 1; i < gen_n && !stop; ++i) {
                if (!M.forward_layers(&prev, 1, pos, false, err)) return false;
                ++pos;
                uint32_t next_tok = 0;
                if (!M.head_last_argmax(0, false, next_tok, err)) return false;
                if (!samp_greedy) {
                    std::vector<int> srows{0};
                    std::vector<uint32_t> stoks{prev};
                    int acc0 = 0;
                    uint32_t sampled = 0;
                    if (!M.samp_chain_round(samp, srows, stoks, acc0, sampled, err))
                        return false;
                    next_tok = sampled;
                }
                prev = next_tok;
                if (M.dyn_enabled)
                    M.dyn_on_decode_round(1, 1, Impl::kDynOnlineMaxSwapsT1, nullptr, true);
                gen.push_back(prev);
                if (!samp_greedy) M.samp_update_tokens(samp, &prev, 1);
                if (!ignore_eos && is_eos_token(prev)) stop = true;
            }
            const double decode_wall = secs_since(td0);
            if (rep == 0) {
                out.prefill_layers_s = prefill_layers_s;
                out.ttft_s = ttft_s;
            }
            decode_sum += decode_wall;
            M.sync_moe_stats();
            out.moe = M.moe_stats;
            if (M.dyn_enabled) {
                out.dynamic_enabled = true;
                out.dynamic_swaps_prefill = M.dyn_swaps_prefill;
                out.dynamic_swaps_decode = M.dyn_swaps_decode;
                out.dynamic_committed_tokens = M.dyn_committed_tokens;
                out.dynamic_swap_ms_prefill = M.dyn_swap_ms_prefill;
                out.dynamic_swap_ms_decode = M.dyn_swap_ms_decode;
                out.dynamic_swap_ms = M.dyn_swap_ms_prefill + M.dyn_swap_ms_decode;
                out.dynamic_restore_ms = M.dyn_restore_ms;
                out.dynamic_hot_hit_rate = out.moe.hit_pct();
                const uint64_t dec_routes =
                    out.moe.routes >= M.dyn_prefill_routes
                        ? out.moe.routes - M.dyn_prefill_routes
                        : 0;
                const uint64_t dec_hot =
                    out.moe.hot >= M.dyn_prefill_hot ? out.moe.hot - M.dyn_prefill_hot : 0;
                out.dynamic_decode_hot_hit_rate =
                    dec_routes ? 100.0 * double(dec_hot) / double(dec_routes) : 0.0;
                out.dynamic_committed_hot_hit_rate =
                    M.dyn_committed_routes
                        ? 100.0 * double(M.dyn_committed_hot) / double(M.dyn_committed_routes)
                        : 0.0;
            }
            all_gen.push_back(std::move(gen));
            if (rep == 0) M.dump_qsa_probe();
        }
        out.tokens = all_gen[0];
        out.gen_tokens = int(out.tokens.size());
        if (!samp_greedy) {
            out.sampling_ms = samp.ms;
            out.sampling_calls = samp.calls;
        }
        out.decode_s = decode_sum / double(repeats);
        const int decode_steps = out.gen_tokens - 1;
        if (decode_steps > 0) {
            out.decode_ms_per_tok = out.decode_s * 1000.0 / double(decode_steps);
            out.decode_tok_s = double(decode_steps) / out.decode_s;
        }
        out.prefill_tok_s = out.prefill_layers_s > 0 ? double(P) / out.prefill_layers_s : 0.0;
        out.det_2x = true;
        for (int rep = 1; rep < repeats; ++rep) {
            const auto& a = all_gen[0];
            const auto& b = all_gen[rep];
            if (a != b) {
                out.det_2x = false;
                if (out.first_diff_repeat < 0) {
                    out.first_diff_repeat = rep;
                    for (size_t i = 0; i < a.size(); ++i) {
                        if (i >= b.size() || a[i] != b[i]) {
                            out.first_diff_index = int(i);
                            break;
                        }
                    }
                }
            }
        }
        err.clear();
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        return false;
    }
}

bool CitrusEngine::run_bench_t8(const std::vector<uint32_t>& tokens, int context_tokens,
                                int rounds, BenchT8Result& out, std::string& err) {
    Impl& M = *impl_;
    try {
        M.set_rope_pos_offset(0);
        out = BenchT8Result();
        if (tokens.size() < size_t(context_tokens) + 8)
            throw std::runtime_error("bench-t8: tokens file too short");
        if (rounds < 1) rounds = 1;
        const int chunk = M.opts.prefill_chunk;
        const int ctxn = context_tokens;
        M.configure_l2_persist(ctxn);
        M.reset_moe_stats();
        M.reset_sequence();
        lm_head_set_materialize_logits(false, M.stream);
        ENG_CUDA_TRY(cudaStreamSynchronize(M.stream));
        const auto tc0 = Clock::now();
        for (int off = 0; off < ctxn;) {
            int T = std::min(chunk, ctxn - off);
            if (!M.elastic_prefill_clamp(off, T, 0, err)) return false;
            if (!M.forward_layers(tokens.data() + off, T, off, false, err)) return false;
            off += T;
        }
        ENG_CUDA_TRY(cudaStreamSynchronize(M.stream));
        out.context_prefill_s = secs_since(tc0);
        out.context_tokens = ctxn;
        out.rounds = rounds;
        if (M.last_forward_prefill) {
            gpu_moe_zero_decode_sentinels(M.moe_ctx, M.stream);
            M.last_forward_prefill = false;
        }
        M.reset_moe_stats();
        M.prof_reset_acc();
        subprof_reset();
        cudaEvent_t r0, r1;
        ENG_CUDA_TRY(cudaEventCreate(&r0));
        ENG_CUDA_TRY(cudaEventCreate(&r1));
        std::vector<double> rms;
        rms.reserve(size_t(rounds));
        const size_t avail = tokens.size() - size_t(ctxn);
        const bool use_graph = M.opts.cuda_graph && M.info.cuda_graph_enabled && M.graph_t8_lo;
        for (int r = 0; r < rounds; ++r) {
            const int pos = ctxn + r * 8;
            uint32_t toks8[8];
            for (int t = 0; t < 8; ++t)
                toks8[t] = tokens[size_t(ctxn) + ((size_t(r) * 8 + size_t(t)) % avail)];
            const bool pflag = M.opts.profile && !use_graph;
            if (pflag) M.prof_reset_unit();
            ENG_CUDA_TRY(cudaEventRecord(r0, M.stream));
            if (use_graph) {
                if (!M.round_t8_graph(toks8, pos, err)) return false;
            } else {
                if (!M.forward_layers(toks8, 8, pos, pflag, err)) return false;
                if (!M.head_all_argmax(8, pflag, err)) return false;
            }
            ENG_CUDA_TRY(cudaEventRecord(r1, M.stream));
            ENG_CUDA_TRY(cudaStreamSynchronize(M.stream));
            float ms = 0.0f;
            ENG_CUDA_TRY(cudaEventElapsedTime(&ms, r0, r1));
            rms.push_back(double(ms));
            if (pflag) M.prof_finalize_add();
        }
        cudaEventDestroy(r0);
        cudaEventDestroy(r1);
        double sum = 0.0;
        for (double v : rms) sum += v;
        std::vector<double> sorted = rms;
        std::sort(sorted.begin(), sorted.end());
        out.mean_ms = sum / double(rms.size());
        out.min_ms = sorted.front();
        out.p50_ms = sorted[sorted.size() / 2];
        out.max_ms = sorted.back();
        out.ms_per_tok = out.mean_ms / 8.0;
        M.sync_moe_stats();
        out.moe = M.moe_stats;
        if (M.opts.profile && !use_graph) {
            out.profile = M.prof_snapshot(rounds);
            out.profile_valid = true;
        }
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        return false;
    }
}

}  // namespace q4
