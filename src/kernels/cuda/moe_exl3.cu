#include "kernels/cuda/moe_exl3.h"
#include "common/doorbell.h"

#include "common/half.h"
#include "format/qwen4_model.h"
#include "kernels/cuda/exl3_math.cuh"
#include "kernels/cuda/subprof.h"
#include "kernels/cuda/router_topk_dev.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include <algorithm>

namespace q4 {

namespace {

constexpr int kGateTiles = (kMoeHidden / 16) * (kMoeInter / 16);  // 128 * 32 = 4096
constexpr int kWordsPerProjExpert = kGateTiles * kExl3TileWords;  // 131072 uint32
constexpr int kT1GateUpSplits = 8;  // 16 a-tiles per warp
constexpr int kT1DownSplits = 2;    // 16 a-tiles per warp
constexpr int kWarpsPerBlock = 4;
constexpr int kMoeZeroRow = kMoeMaxRoutes;  // 128: zero sentinel row in hilo arrays
constexpr int kMoePrefillMaxRoutes = 5440;  // >= max pass routes (large) and T=512*8
constexpr int kMoeLargeMaxGroups = 1280;    // <= n_hot/32 + 256 active slots
// 2-term (hi,lo) pre-permuted layout: per 16-dim a-block 4 tid groups x
// 4 uint32 words ([hi 2][lo 2] per lane as one 16B uint4); row strides 2048 / 512.
constexpr int kHiLoGateWords = 2048;
constexpr int kHiLoDownWords = 512;

#define Q4_CUDA_TRY(expr)                                                                  \
    do {                                                                                   \
        cudaError_t q4_err__ = (expr);                                                     \
        if (q4_err__ != cudaSuccess) {                                                     \
            throw std::runtime_error(std::string(#expr " failed: ") + cudaGetErrorString(q4_err__)); \
        }                                                                                  \
    } while (0)

}  // namespace

// P5L-4: device-side per-chunk pass plan for M>512 routed MoE (up to
// kMoeLargeMaxPasses disjoint contiguous hot-slot ranges, <= kMoeLargePassRoutes
// routes each). Kept at 8 entries so the bounds stay future-proof.
struct MoePassPlan {
    int32_t n_passes;
    int32_t lo[16];
    int32_t hi[16];
    // W4A: doorbell copy staging metadata (plan -> copy kernel).
    int32_t ring_gen;
    int32_t n_cold_plan;
    int32_t n_tasks_plan;
};

struct GpuMoeWorkspace {
    // T=1 scalar path (f32 rotated activations).
    float* xrot_gate = nullptr;  // [128][2048]
    float* xrot_up = nullptr;
    float* xrot_down = nullptr;  // [128][512]
    // T>1 pre-permuted A-fragment hi/lo arrays; row 128 is the zero sentinel.
    uint32_t* hilo_gate = nullptr;  // [129][2048] uint32
    uint32_t* hilo_up = nullptr;    // [129][2048] uint32
    uint32_t* hilo_down = nullptr;  // [129][512] uint32
    // Per-route interleaved outputs of the fused gate/up MMA (one split).
    float* y_gate_h = nullptr;      // [128][512]
    float* y_up_h = nullptr;
    float* y_down_h = nullptr;      // [128][2048]
    float* pg_splits = nullptr;     // T=1: [128][8][512]
    float* pu_splits = nullptr;
    float* pd_splits = nullptr;     // T=1: [128][2][2048]
    float* partial_dev = nullptr;   // decode [128][2048] indexed by original route id
    // P5J: prefill MoE scratch lives in the engine shared arena (bound via
    // gpu_moe_bind_prefill_scratch); the old always-allocated pf_hilo arrays
    // are removed so chunk<=16 keeps zero prefill-only VRAM.
    uint32_t* pf_proj_hilo = nullptr;  // [(max_routes+1)][2048] u32
    float* pf_y_gate = nullptr;        // [max_routes+1][512] f32 (hilo_down in-place)
    float* pf_y_up = nullptr;          // [max_routes][512] f32
    float* pf_partial = nullptr;       // [max_routes][2048] f32 (aliases proj_hilo)
    int pf_max_routes = 0;
    int* orig_to_rank = nullptr;   // [kColdMaxEntries] hot orig route -> rank, -1 cold
    MoePassPlan* pass_plan = nullptr;  // P5L-4 multi-pass range plan
    // P5L-4 bit-exact large-chunk prefill scratch views (bound from the shared
    // arena by gpu_moe_bind_prefill_scratch; no allocations here).
    uint32_t* lp_proj_hilo = nullptr;  // [(kMoeLargePassRoutes+1)][2048] u32
    float* lp_y_gate = nullptr;        // [(kMoeLargePassRoutes+1)][512] f32
    float* lp_y_up = nullptr;          // [kMoeLargePassRoutes][512] f32
    float* lp_partial = nullptr;       // [kMoeLargeMaxRoutes][1024] f32 (block)
    uint32_t* lp_hilo_down = nullptr;  // [(kMoeLargeMaxRoutes+1)][512] u32 orig-indexed
    int lp_max_routes = 0;
    int lp_max_nall = 0;
    int lp_col_block = 0;
    // P5L-4 bit-exact large-chunk scratch (orig-indexed, phase B): global hot
    // route attributes + down-stage group list over all hot routes.
    int32_t* orig_slot = nullptr;      // [kMoeLargeMaxRoutes] hot slot per orig route
    float* orig_weight = nullptr;      // [kMoeLargeMaxRoutes] router weight per orig route
    int32_t* dn_group_slot = nullptr;  // [kMoeLargeMaxGroups] down-phase group hot slot
    int32_t* dn_group_offset = nullptr;  // [kMoeLargeMaxGroups + 1]
    int32_t* dn_group_routes = nullptr;  // [kMoeLargeMaxRoutes] down group orig ids
    int32_t* n_down_groups = nullptr;  // [1] global down-phase group count
    // W4A device staging for cold doorbell entry arrays (plan -> vector copy).
    int32_t* plan_entry_expert = nullptr;  // [kColdMaxEntries]
    int32_t* plan_entry_token = nullptr;
    int32_t* plan_entry_orig = nullptr;
    uint32_t* plan_entry_wbits = nullptr;
    int32_t* plan_task_off = nullptr;      // [kColdMaxTasks + 1]
    bool overlay_owned = false;        // decode arrays carved from engine arena
    int* route_token = nullptr;
    int* route_slot = nullptr;
    int* route_orig = nullptr;
    float* route_weight = nullptr;
    int* group_slot = nullptr;
    int* group_offset = nullptr;
    int* group_routes = nullptr;
    uint8_t* host_mask = nullptr;
    uint8_t* zero_mask = nullptr;
    int* n_routes = nullptr;
    int* n_groups = nullptr;
    int* n_cold = nullptr;
    int32_t* cold_job_expert = nullptr;
    int32_t* cold_job_token = nullptr;
    int32_t* cold_job_orig = nullptr;
    uint32_t* cold_job_weight_bits = nullptr;
    uint32_t* moe_stats = nullptr;
    uint64_t* expert_freq = nullptr;
    int* prefill_release_cnt = nullptr;  // P5C-2B multi-CTA x_host copy counter
};

namespace {

struct MoeDevPtrs {
    int32_t* route_token;
    int32_t* route_slot;
    int32_t* route_orig;
    float* route_weight;
    int* n_routes;
    int* n_groups;
    int* n_cold;
    int* release_cnt;
    int32_t* group_slot;
    int32_t* group_offset;
    int32_t* group_routes;
    int32_t* cold_job_expert;
    int32_t* cold_job_token;
    int32_t* cold_job_orig;
    uint32_t* cold_job_weight_bits;
    uint8_t* host_mask;
    uint64_t* expert_freq;
    uint32_t* moe_stats;
    int32_t* orig_to_rank;
    int32_t* orig_slot;
    float* orig_weight;
    int32_t* dn_group_slot;
    int32_t* dn_group_offset;
    int32_t* dn_group_routes;
    int32_t* n_down_groups;
    uint32_t* lp_hilo_down;
    int32_t* plan_entry_expert;
    int32_t* plan_entry_token;
    int32_t* plan_entry_orig;
    uint32_t* plan_entry_wbits;
    int32_t* plan_task_off;
};

// System-scope primitives for the mapped-pinned CPU<->GPU doorbell. Explicit
// .global space + .sys scope ensure strong, cache-bypassing accesses that the
// host worker threads' release/acquire atomics can synchronize with.
__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint32_t atomic_add_release_sys_u32(uint32_t* p, uint32_t inc) {
    uint32_t old;
    asm volatile("atom.add.release.sys.global.u32 %0, [%1], %2;"
                 : "=r"(old)
                 : "l"(p), "r"(inc)
                 : "memory");
    return old;
}

// W7B: pack two FP32 values into one IEEE binary16x2 word (RN, low=lo/high=hi).
__device__ __forceinline__ uint32_t xhost_f32x2_to_f16x2(float lo, float hi) {
    uint32_t r;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi));
    return r;
}

// Device-side router bucketizer: hot/cold partitioning, parallel group-route
// emission preserving encounter order, per-route host mask, stats + expert
// frequency, and one chunk per unique hot expert (group list only). When
// n_cold == 0 the kernel exits immediately with zero mapped-pinned PCIe
// traffic and no system fences. Cold doorbell writes + x_host copy are done
// by warp 0 (32 writers / 32 system fences instead of 256).
__device__ __forceinline__ void moe_bucketize_body(
    const float* __restrict__ top_weights, const int16_t* __restrict__ hot_slots,
    const int16_t* __restrict__ cold_slots, const int32_t* __restrict__ top_ids,
    MoeDevPtrs P, int T, int layer, int cold_base,
    ColdDoorbell* __restrict__ doorbell, const float* __restrict__ x_dev, int mode,
    const int* __restrict__ partial_fp16_dev) {
    __shared__ int s_cnt[256];
    __shared__ int s_pos[256];
    __shared__ int s_gcnt[256];
    __shared__ int s_hs[128];
    __shared__ int s_rslot[128];
    __shared__ int s_wsum[8];
    __shared__ int s_woff[8];
    __shared__ int s_wact[8];
    __shared__ int s_ncl;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int w = tid >> 5;
    const int n_all = T * 8;
    // Wave 7B runtime decode policy: when partial_fp16_dev is non-null and
    // reads non-zero (prompt >= 8K EXL3), the CPU workers write IEEE binary16
    // cold partials; the device flag is read at graph replay so one captured
    // graph serves both short and long contexts.
    const int mode_eff =
        mode | ((partial_fp16_dev != nullptr && *partial_fp16_dev != 0)
                    ? kColdModeOutFp16
                    : 0);
    const int mode0 = mode_eff & kColdModeBaseMask;
    const bool xf16 = (mode_eff & kColdModeXhostFp16) != 0;
    // 1) zero shared counters + per-route host mask / frequency.
    s_cnt[tid] = 0;
    __syncthreads();
    if (tid < n_all) {
        const int hs = hot_slots[tid];
        s_hs[tid] = hs;
        P.host_mask[tid] = (hs >= 0) ? uint8_t(0) : uint8_t(1);
        if (layer >= 0 && P.expert_freq && top_ids) {
            const int id = top_ids[tid];
            atomicAdd(reinterpret_cast<unsigned long long*>(
                          &P.expert_freq[size_t(layer) * 256 + size_t(id)]),
                      1ull);
        }
        if (hs >= 0) atomicAdd(&s_cnt[hs], 1);
    }
    __syncthreads();
    // 2) parallel scan over 256 slot counts -> active group list (slot order).
    int c = s_cnt[tid];
    int inc = c;
    int act = (c > 0) ? 1 : 0;
    int ainc = act;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, inc, off);
        const int va = __shfl_up_sync(0xffffffffu, ainc, off);
        if (lane >= off) { inc += v; ainc += va; }
    }
    if (lane == 31) { s_woff[w] = inc; s_wact[w] = ainc; }
    __syncthreads();
    int woff = 0, wact = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int o = s_woff[i];
        const int a = s_wact[i];
        if (i < w) { woff += o; wact += a; }
    }
    int nr_tot = 0, ng_tot = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) { nr_tot += s_woff[i]; ng_tot += s_wact[i]; }
    const int excl_c = woff + inc - c;
    const int excl_a = wact + ainc - act;
    if (c > 0) {
        s_pos[tid] = excl_c;
        s_gcnt[excl_a] = c;
        P.group_slot[excl_a] = tid;
        P.group_offset[excl_a] = excl_c;
    }
    if (tid == 0) {
        P.group_offset[ng_tot] = nr_tot;
        P.n_routes[0] = nr_tot;
        P.n_groups[0] = ng_tot;
        const int n_cl = n_all - nr_tot;
        P.n_cold[0] = n_cl;
        s_ncl = n_cl;
        if (P.moe_stats && layer >= 0) {
            P.moe_stats[size_t(layer) * 3 + 0] += uint32_t(n_all);
            P.moe_stats[size_t(layer) * 3 + 1] += uint32_t(nr_tot);
            P.moe_stats[size_t(layer) * 3 + 2] += uint32_t(n_cl);
        }
    }
    // 3) per-route compaction (hot routes in encounter order + cold job lists).
    const int hot = (tid < n_all && s_hs[tid] >= 0) ? 1 : 0;
    int winc = hot;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, winc, off);
        if (lane >= off) winc += v;
    }
    if (lane == 31) s_wsum[w] = winc;
    __syncthreads();
    if (tid < n_all) {
        int prior = 0;
        for (int ww = 0; ww < w; ++ww) prior += s_wsum[ww];
        const int excl_hot = prior + winc - hot;
        if (hot) {
            const int rank = excl_hot;
            const int hs = s_hs[tid];
            P.route_token[rank] = tid >> 3;
            P.route_slot[rank] = hs;
            P.route_orig[rank] = tid;
            P.route_weight[rank] = top_weights[tid];
            s_rslot[rank] = hs;
        } else {
            const int crank = tid - excl_hot;
            const int cs = cold_slots[tid];
            const int cslot = (cs >= 0) ? (cold_base + cs) : cold_base;
            P.cold_job_expert[crank] = cslot;
            P.cold_job_token[crank] = tid >> 3;
            P.cold_job_orig[crank] = tid;
            P.cold_job_weight_bits[crank] = __float_as_uint(top_weights[tid]);
        }
    }
    __syncthreads();
    // 4) deterministic per-group route ordering (rank within slot, encounter order).
    const int nr = P.n_routes[0];
    if (tid < nr) {
        const int sl = s_rslot[tid];
        int rank = 0;
        for (int r2 = 0; r2 < tid; ++r2) rank += (s_rslot[r2] == sl) ? 1 : 0;
        P.group_routes[s_pos[sl] + rank] = tid;
    }
    __syncthreads();
    // 5) cold doorbell ring: skipped entirely (zero PCIe traffic) when n_cold == 0.
    const int ncl = s_ncl;
    if (ncl <= 0 || doorbell == nullptr) return;
    if (tid < 32) {
        uint32_t gen = 0u;
        if (lane == 0) gen = ld_acquire_sys_u32(&doorbell->ring_seq) + 1u;
        gen = __shfl_sync(0xffffffffu, gen, 0);
        ColdSlot* slot = &doorbell->slots[gen & kColdRingMask];
        unsigned tok_mask = 0u;
        for (int i = lane; i < ncl; i += 32) {
            slot->job_expert[i] = P.cold_job_expert[i];
            slot->job_token[i] = P.cold_job_token[i];
            slot->job_orig[i] = P.cold_job_orig[i];
            slot->job_weight_bits[i] = P.cold_job_weight_bits[i];
            slot->job_phase1_done[i] = 0;
            slot->job_phase2_ready[i] = 0;
            tok_mask |= 1u << (P.cold_job_token[i] & 31);
        }
        if (mode0 == kColdModeFp16) {
            // Phase 7B-2d2: FP16 cold engine executes one entry per task
            // (task arrays), so n_tasks == n_cold matches the wait kernels.
            for (int i = lane; i < ncl; i += 32) {
                slot->entry_expert[i] = P.cold_job_expert[i];
                slot->entry_token[i] = P.cold_job_token[i];
                slot->entry_orig[i] = P.cold_job_orig[i];
                slot->entry_weight_bits[i] = P.cold_job_weight_bits[i];
                slot->task_offset[i] = i;
            }
            if (lane == 0) slot->task_offset[ncl] = ncl;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            tok_mask |= __shfl_xor_sync(0xffffffffu, tok_mask, off);
        for (int tt = 0; tt < T; ++tt) {
            if ((tok_mask >> (tt & 31)) & 1u) {
                const float* src = x_dev + size_t(tt) * kColdHidden;
                if (xf16) {
                    uint16_t* dst16 = reinterpret_cast<uint16_t*>(doorbell->x_host) +
                                      size_t(tt) * kColdHidden;
                    for (int i = lane; i < kColdHidden / 8; i += 32) {
                        const float4 a = *reinterpret_cast<const float4*>(src + size_t(i) * 8);
                        const float4 b =
                            *reinterpret_cast<const float4*>(src + size_t(i) * 8 + 4);
                        uint4 o;
                        o.x = xhost_f32x2_to_f16x2(a.x, a.y);
                        o.y = xhost_f32x2_to_f16x2(a.z, a.w);
                        o.z = xhost_f32x2_to_f16x2(b.x, b.y);
                        o.w = xhost_f32x2_to_f16x2(b.z, b.w);
                        *reinterpret_cast<uint4*>(dst16 + size_t(i) * 8) = o;
                    }
                } else {
                    float* dst = doorbell->x_host + size_t(tt) * kColdHidden;
                    for (int i = lane * 4; i < kColdHidden; i += 32 * 4)
                        *reinterpret_cast<float4*>(dst + i) =
                            *reinterpret_cast<const float4*>(src + i);
                }
            }
        }
        if (lane == 0) {
            slot->n_tasks = (mode0 == kColdModeInt8VnniSplit ||
                             mode0 == kColdModeFp16Split)
                                ? ncl * kColdSplitSubTasks
                                : ncl;
            slot->mode = mode_eff;
            slot->n_entries = ncl;
            slot->next_task = 0;
            slot->done_tasks = 0;
        }
        __threadfence_system();
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        // Release the doorbell generation only after every warp-0 doorbell
        // write (jobs, counters, x_host copy) is globally visible.
        atomic_add_release_sys_u32(&doorbell->ring_seq, 1u);
    }
}

__global__ void __launch_bounds__(256) moe_bucketize_kernel(
    const float* __restrict__ top_weights, const int16_t* __restrict__ hot_slots,
    const int16_t* __restrict__ cold_slots, const int32_t* __restrict__ top_ids,
    MoeDevPtrs P, int T, int layer, int cold_base,
    ColdDoorbell* __restrict__ doorbell, const float* __restrict__ x_dev, int mode) {
    // Non-router bucketize (MTP / non-decode callers) uses the static mode only;
    // passing a literal nullptr folds the runtime partial_fp16 branch away and
    // preserves the original 0-spill codegen.
    moe_bucketize_body(top_weights, hot_slots, cold_slots, top_ids, P, T, layer, cold_base,
                       doorbell, x_dev, mode, nullptr);
}

// P7C-5A: fused decode router top-8 + bucketize in one 256-thread CTA. Warps
// 0..7 compute the per-token top-8 (1 warp/token; T<=16 loops twice), then
// __syncthreads makes the global outputs visible to the unchanged bucketize
// body. Removes one tiny kernel node per MoE layer.
__global__ void __launch_bounds__(256) moe_bucketize_router_kernel(
    const float* __restrict__ gate_out, int gate_stride,
    const int16_t* __restrict__ hot_map, const int16_t* __restrict__ cold_map,
    int32_t* __restrict__ top_ids, float* __restrict__ top_weights,
    int16_t* __restrict__ route_hot_slot, int16_t* __restrict__ route_cold_slot,
    int16_t* __restrict__ route_ids_out, MoeDevPtrs P, int T, int layer, int cold_base,
    ColdDoorbell* __restrict__ doorbell, const float* __restrict__ x_dev, int mode,
    const int* __restrict__ partial_fp16_dev) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int w = tid >> 5;
    for (int t = w; t < T; t += 8)
        router_topk_warp_impl(gate_out, t, gate_stride, hot_map, cold_map, top_ids,
                              top_weights, route_hot_slot, route_cold_slot, route_ids_out,
                              lane);
    __syncthreads();
    moe_bucketize_body(top_weights, route_hot_slot, route_cold_slot, top_ids, P, T, layer,
                       cold_base, doorbell, x_dev, mode, partial_fp16_dev);
}

namespace {
// Tail of fwht128_warp when the caller already applied the first 2-point
// butterfly with an explicit, ptxas-stable rounding sequence.
__device__ __forceinline__ void fwht128_warp_tail(float v[4], int lane) {
    float a, b;
    a = v[0]; b = v[2]; v[0] = a + b; v[2] = a - b;
    a = v[1]; b = v[3]; v[1] = a + b; v[3] = a - b;
#pragma unroll
    for (int s = 0; s < 5; ++s) {
        const int mask = 1 << s;
        const bool hi = (lane & mask) != 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float p = __shfl_xor_sync(0xFFFFFFFFu, v[k], mask);
            v[k] = hi ? (p - v[k]) : (v[k] + p);
        }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) v[k] *= q4cuda::kHadScale;
}

// Product + first 2-point butterfly: FFMA pairing (x*f fused with rn(y*fy)),
// matching the dual rotate kernel's gate projection bit-for-bit.
__device__ __forceinline__ void rot_first_stage_fma(const float4& xv, const float2& f0,
                                                    const float2& f1, float v[4]) {
    const float b = __fmul_rn(xv.y, f0.y);
    const float d = __fmul_rn(xv.w, f1.y);
    v[0] = __fmaf_rn(xv.x, f0.x, b);
    v[1] = __fmaf_rn(xv.x, f0.x, -b);
    v[2] = __fmaf_rn(xv.z, f1.x, d);
    v[3] = __fmaf_rn(xv.z, f1.x, -d);
}

// Product + first 2-point butterfly: both products rounded before the adds
// (no FMA contraction), matching the dual rotate kernel's up projection.
__device__ __forceinline__ void rot_first_stage_mul(const float4& xv, const float2& f0,
                                                    const float2& f1, float v[4]) {
    const float p0 = __fmul_rn(xv.x, f0.x);
    const float p1 = __fmul_rn(xv.y, f0.y);
    const float p2 = __fmul_rn(xv.z, f1.x);
    const float p3 = __fmul_rn(xv.w, f1.y);
    v[0] = __fadd_rn(p0, p1);
    v[1] = __fsub_rn(p0, p1);
    v[2] = __fadd_rn(p2, p3);
    v[3] = __fsub_rn(p2, p3);
}
}  // namespace

// ---------------------------------------------------------------------------
// Input rotation: x * suh then H128 per 128-block.
// T=1 path writes f32 xrot (scalar GEMV); T>1 path writes pre-permuted
// A-fragment hi/lo uint4 directly (skipping unused f32 xrot).
// ---------------------------------------------------------------------------
__global__ void rotate_inputs_f32_kernel(const float* __restrict__ x,
                                         const __half* __restrict__ suh_gate,
                                         const __half* __restrict__ suh_up,
                                         const int* __restrict__ route_slot,
                                         const int* __restrict__ route_token,
                                         const int* __restrict__ n_routes_dev,
                                         float* __restrict__ xrot_gate,
                                         float* __restrict__ xrot_up) {
    const int n_routes = *n_routes_dev;
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int total = n_routes * 16;
    if (warp >= total) return;
    const int r = warp >> 4;
    const int kb = warp & 15;
    const int slot = route_slot[r];
    const int token = route_token[r];
    const int idx0 = kb * 128 + lane * 4;
    const float* xr = x + size_t(token) * 2048;
    const float4 xv = *reinterpret_cast<const float4*>(xr + idx0);
    const uint2 sg_raw = *reinterpret_cast<const uint2*>(suh_gate + slot * 2048 + idx0);
    const uint2 su_raw = *reinterpret_cast<const uint2*>(suh_up + slot * 2048 + idx0);
    const float2 gf0 = __half22float2(*reinterpret_cast<const __half2*>(&sg_raw.x));
    const float2 gf1 = __half22float2(*reinterpret_cast<const __half2*>(&sg_raw.y));
    const float2 uf0 = __half22float2(*reinterpret_cast<const __half2*>(&su_raw.x));
    const float2 uf1 = __half22float2(*reinterpret_cast<const __half2*>(&su_raw.y));
    float vg[4] = {xv.x * gf0.x, xv.y * gf0.y, xv.z * gf1.x, xv.w * gf1.y};
    float vu[4] = {xv.x * uf0.x, xv.y * uf0.y, xv.z * uf1.x, xv.w * uf1.y};
    q4cuda::fwht128_warp(vg, lane);
    q4cuda::fwht128_warp(vu, lane);
    *reinterpret_cast<float4*>(xrot_gate + size_t(r) * 2048 + idx0) =
        make_float4(vg[0], vg[1], vg[2], vg[3]);
    *reinterpret_cast<float4*>(xrot_up + size_t(r) * 2048 + idx0) =
        make_float4(vu[0], vu[1], vu[2], vu[3]);
}

__global__ void __launch_bounds__(128) rotate_inputs_hilo_kernel(
    const float* __restrict__ x, const __half* __restrict__ suh_gate,
    const __half* __restrict__ suh_up, const int* __restrict__ route_slot,
    const int* __restrict__ route_token, const int* __restrict__ n_routes_dev,
    uint32_t* __restrict__ hilo_gate, uint32_t* __restrict__ hilo_up) {
    __shared__ __align__(16) float s_g[4][128];
    __shared__ __align__(16) float s_u[4][128];
    const int n_routes = *n_routes_dev;
    const int wlocal = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int total = n_routes * 16;
    if (warp >= total) return;
    const int r = warp >> 4;
    const int kb = warp & 15;
    const int slot = route_slot[r];
    const int token = route_token[r];
    const int idx0 = kb * 128 + lane * 4;
    const float* xr = x + size_t(token) * 2048;
    const float4 xv = *reinterpret_cast<const float4*>(xr + idx0);
    const uint2 sg_raw = *reinterpret_cast<const uint2*>(suh_gate + slot * 2048 + idx0);
    const uint2 su_raw = *reinterpret_cast<const uint2*>(suh_up + slot * 2048 + idx0);
    const float2 gf0 = __half22float2(*reinterpret_cast<const __half2*>(&sg_raw.x));
    const float2 gf1 = __half22float2(*reinterpret_cast<const __half2*>(&sg_raw.y));
    const float2 uf0 = __half22float2(*reinterpret_cast<const __half2*>(&su_raw.x));
    const float2 uf1 = __half22float2(*reinterpret_cast<const __half2*>(&su_raw.y));
    float vg[4], vu[4];
    rot_first_stage_fma(xv, gf0, gf1, vg);
    rot_first_stage_mul(xv, uf0, uf1, vu);
    fwht128_warp_tail(vg, lane);
    fwht128_warp_tail(vu, lane);
    *reinterpret_cast<float4*>(&s_g[wlocal][lane * 4]) =
        make_float4(vg[0], vg[1], vg[2], vg[3]);
    *reinterpret_cast<float4*>(&s_u[wlocal][lane * 4]) =
        make_float4(vu[0], vu[1], vu[2], vu[3]);
    __syncwarp();
    const int q = lane >> 2;
    const int t = lane & 3;
    const int d0 = q * 16 + 2 * t;
    const float2 pg0 = *reinterpret_cast<const float2*>(&s_g[wlocal][d0]);
    const float2 pg8 = *reinterpret_cast<const float2*>(&s_g[wlocal][d0 + 8]);
    const float2 pu0 = *reinterpret_cast<const float2*>(&s_u[wlocal][d0]);
    const float2 pu8 = *reinterpret_cast<const float2*>(&s_u[wlocal][d0 + 8]);
    uint2 gh, gl, uh, ul;
    q4cuda::pack_hilo2(pg0.x, pg0.y, pg8.x, pg8.y, gh, gl);
    q4cuda::pack_hilo2(pu0.x, pu0.y, pu8.x, pu8.y, uh, ul);
    const size_t wbase = size_t(r) * kHiLoGateWords + size_t(kb) * 128 +
                         size_t(q) * 16 + size_t(t) * 4;
    *reinterpret_cast<uint4*>(hilo_gate + wbase) = make_uint4(gh.x, gh.y, gl.x, gl.y);
    *reinterpret_cast<uint4*>(hilo_up + wbase) = make_uint4(uh.x, uh.y, ul.x, ul.y);
}

// P5J: single-projection rotate (gate or up) writing pre-permuted hi/lo
// A-fragment layout into `hilo_out`; lets the prefill pipeline reuse one
// 32 MiB activation buffer for gate then up (halves peak MoE arena).
// kUp selects the explicit first-stage rounding so it is bit-exact with the
// dual rotate_inputs_hilo_kernel (gate: FFMA pairing, up: separate FMUL+FADD).
template <bool kUp>
__global__ void __launch_bounds__(128) rotate_inputs_hilo_proj_kernel(
    const float* __restrict__ x, const __half* __restrict__ suh,
    const int* __restrict__ route_slot, const int* __restrict__ route_token,
    const int* __restrict__ n_routes_dev, uint32_t* __restrict__ hilo_out) {
    __shared__ __align__(16) float s_v[4][128];
    const int n_routes = *n_routes_dev;
    const int wlocal = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wid0 = blockIdx.x * kWarpsPerBlock + wlocal;
    const int nwarps = gridDim.x * kWarpsPerBlock;
    const int total = n_routes * 16;
    for (int warp = wid0; warp < total; warp += nwarps) {
        const int r = warp >> 4;
        const int kb = warp & 15;
        const int slot = route_slot[r];
        const int token = route_token[r];
        const int idx0 = kb * 128 + lane * 4;
        const float* xr = x + size_t(token) * 2048;
        const float4 xv = *reinterpret_cast<const float4*>(xr + idx0);
        const uint2 s_raw = *reinterpret_cast<const uint2*>(suh + slot * 2048 + idx0);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&s_raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&s_raw.y));
        float v[4];
        if constexpr (kUp) {
            rot_first_stage_mul(xv, f0, f1, v);
        } else {
            rot_first_stage_fma(xv, f0, f1, v);
        }
        fwht128_warp_tail(v, lane);
        *reinterpret_cast<float4*>(&s_v[wlocal][lane * 4]) =
            make_float4(v[0], v[1], v[2], v[3]);
        __syncwarp();
        const int q = lane >> 2;
        const int t = lane & 3;
        const int d0 = q * 16 + 2 * t;
        const float2 p0 = *reinterpret_cast<const float2*>(&s_v[wlocal][d0]);
        const float2 p8 = *reinterpret_cast<const float2*>(&s_v[wlocal][d0 + 8]);
        uint2 ph, pl;
        q4cuda::pack_hilo2(p0.x, p0.y, p8.x, p8.y, ph, pl);
        const size_t wbase = size_t(r) * kHiLoGateWords + size_t(kb) * 128 +
                             size_t(q) * 16 + size_t(t) * 4;
        *reinterpret_cast<uint4*>(hilo_out + wbase) = make_uint4(ph.x, ph.y, pl.x, pl.y);
        __syncwarp();
    }
}

// ---------------------------------------------------------------------------
// T=1 warp-cooperative streaming GEMV: 128-bit cp.async tile staging with a
// 3-buffer ring (prefetch depth 2) and ld.global.cs-equivalent streaming
// (cp.async.cg bypasses L1). 16 a-tiles per warp.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 12) t1_gate_up_gemv_kernel(
    const uint32_t* __restrict__ gate_trellis, const uint32_t* __restrict__ up_trellis,
    const int* __restrict__ route_slot, const int* __restrict__ n_routes_dev,
    const float* __restrict__ xrot_gate, const float* __restrict__ xrot_up,
    float* __restrict__ pg_splits, float* __restrict__ pu_splits) {
    const int n_routes = *n_routes_dev;
    const int wlocal = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wid = blockIdx.x * kWarpsPerBlock + wlocal;
    const int total = n_routes * 32 * kT1GateUpSplits;
    if (wid >= total) return;
    const int r = wid / (32 * kT1GateUpSplits);
    const int rem = wid % (32 * kT1GateUpSplits);
    const int b = rem / kT1GateUpSplits;
    const int split = rem % kT1GateUpSplits;
    const int slot = route_slot[r];
    const int a_begin = split * (128 / kT1GateUpSplits);
    const size_t tile0 = (size_t(slot) * 128 + a_begin) * 32 + b;
    const uint32_t* gbase = gate_trellis + tile0 * kExl3TileWords;
    const uint32_t* ubase = up_trellis + tile0 * kExl3TileWords;
    __shared__ __align__(16) uint32_t s_buf[4][4][64];  // per warp: 4 ring buffers x (32 gate + 32 up)
    auto issue = [&](int k, int buf) {
        if (lane < 16) {
            const bool up = lane >= 8;
            const int l4 = (lane & 7) * 4;
            const uint32_t* src = (up ? ubase : gbase) + size_t(k) * (32 * kExl3TileWords) + l4;
            uint32_t* dst = &s_buf[wlocal][buf][(up ? 32 : 0) + l4];
            uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
            q4cuda::cp_async_cg_16(saddr, src);
        }
        q4cuda::cp_async_commit();
    };
    issue(0, 0);
    issue(1, 1);
    float g_lo = 0.0f, g_hi = 0.0f, u_lo = 0.0f, u_hi = 0.0f;
    const int tid = lane & 3;
    const int c0 = lane >> 2;
    const int row0 = 2 * tid;
    const float* xgb = xrot_gate + size_t(r) * 2048 + a_begin * 16 + row0;
    const float* xub = xrot_up + size_t(r) * 2048 + a_begin * 16 + row0;
#pragma unroll 1
    for (int i = 0; i < 16; ++i) {
        if (i == 15)
            q4cuda::cp_async_wait<0>();
        else
            q4cuda::cp_async_wait<1>();
        __syncwarp();
        const int bcur = i & 3;
        const uint32_t g_cur = s_buf[wlocal][bcur][lane];
        const uint32_t u_cur = s_buf[wlocal][bcur][32 + lane];
        if (i + 2 < 16) issue(i + 2, (i + 2) & 3);
        const float2 xg01 = *reinterpret_cast<const float2*>(xgb);
        const float2 xg89 = *reinterpret_cast<const float2*>(xgb + 8);
        const float2 xu01 = *reinterpret_cast<const float2*>(xub);
        const float2 xu89 = *reinterpret_cast<const float2*>(xub + 8);
        uint32_t gh[4];
        const uint32_t g_prev = __shfl_sync(0xFFFFFFFFu, g_cur, (lane + 31) & 31);
        q4cuda::decode_lane8_h2(g_cur, g_prev, gh);
        q4cuda::accum_h2(g_lo, g_hi, gh, xg01, xg89);
        uint32_t uh[4];
        const uint32_t u_prev = __shfl_sync(0xFFFFFFFFu, u_cur, (lane + 31) & 31);
        q4cuda::decode_lane8_h2(u_cur, u_prev, uh);
        q4cuda::accum_h2(u_lo, u_hi, uh, xu01, xu89);
        xgb += 16;
        xub += 16;
    }
    g_lo += __shfl_xor_sync(0xFFFFFFFFu, g_lo, 1);
    g_lo += __shfl_xor_sync(0xFFFFFFFFu, g_lo, 2);
    g_hi += __shfl_xor_sync(0xFFFFFFFFu, g_hi, 1);
    g_hi += __shfl_xor_sync(0xFFFFFFFFu, g_hi, 2);
    u_lo += __shfl_xor_sync(0xFFFFFFFFu, u_lo, 1);
    u_lo += __shfl_xor_sync(0xFFFFFFFFu, u_lo, 2);
    u_hi += __shfl_xor_sync(0xFFFFFFFFu, u_hi, 1);
    u_hi += __shfl_xor_sync(0xFFFFFFFFu, u_hi, 2);
    if (tid == 0) {
        const int col0 = b * 16 + c0;
        const int col8 = col0 + 8;
        float* pg = pg_splits + (size_t(r) * kT1GateUpSplits + split) * 512;
        float* pu = pu_splits + (size_t(r) * kT1GateUpSplits + split) * 512;
        pg[col0] = g_lo;
        pg[col8] = g_hi;
        pu[col0] = u_lo;
        pu[col8] = u_hi;
    }
}

// P5B-2D: T=1 down GEMV back to the direct streaming ld.global.cs path
// (warp-cooperative 1-word-per-lane tile loads + 1-ahead register prefetch),
// which beat the cp.async ring by 24% (0.756 vs 0.936 ms/tok in P5B-2C).
__global__ void __launch_bounds__(128, 12) t1_down_gemv_kernel(
    const uint32_t* __restrict__ down_trellis, const int* __restrict__ route_slot,
    const int* __restrict__ n_routes_dev, const float* __restrict__ xrot_down,
    float* __restrict__ pd_splits) {
    const int n_routes = *n_routes_dev;
    const int wlocal = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wid = blockIdx.x * kWarpsPerBlock + wlocal;
    const int total = n_routes * 128 * kT1DownSplits;
    if (wid >= total) return;
    const int r = wid / (128 * kT1DownSplits);
    const int rem = wid % (128 * kT1DownSplits);
    const int b = rem / kT1DownSplits;
    const int split = rem % kT1DownSplits;
    const int slot = route_slot[r];
    const int a_begin = split * (32 / kT1DownSplits);
    const size_t tile0 = (size_t(slot) * 32 + a_begin) * 128 + b;
    constexpr int kNA = 32 / kT1DownSplits;
    constexpr ptrdiff_t kAStride = 128 * kExl3TileWords;
    const uint32_t* dptr = down_trellis + tile0 * kExl3TileWords + lane;
    uint32_t cur = q4cuda::ld_global_cs_b32(dptr);
    const uint32_t* nxt_ptr = dptr + kAStride;
    float lo = 0.0f, hi = 0.0f;
    const int tid = lane & 3;
    const int c0 = lane >> 2;
    const int row0 = 2 * tid;
    const float* xd = xrot_down + size_t(r) * 512 + a_begin * 16 + row0;
#pragma unroll 1
    for (int i = 0; i < kNA; ++i) {
        uint32_t next = 0u;
        if (i + 1 < kNA) {
            next = q4cuda::ld_global_cs_b32(nxt_ptr);
            nxt_ptr += kAStride;
        }
        const float2 x01 = *reinterpret_cast<const float2*>(xd);
        const float2 x89 = *reinterpret_cast<const float2*>(xd + 8);
        uint32_t h2[4];
        const uint32_t prev = __shfl_sync(0xFFFFFFFFu, cur, (lane + 31) & 31);
        q4cuda::decode_lane8_h2(cur, prev, h2);
        q4cuda::accum_h2(lo, hi, h2, x01, x89);
        cur = next;
        xd += 16;
    }
    lo += __shfl_xor_sync(0xFFFFFFFFu, lo, 1);
    lo += __shfl_xor_sync(0xFFFFFFFFu, lo, 2);
    hi += __shfl_xor_sync(0xFFFFFFFFu, hi, 1);
    hi += __shfl_xor_sync(0xFFFFFFFFu, hi, 2);
    if (tid == 0) {
        const int col0 = b * 16 + c0;
        const int col8 = col0 + 8;
        float* pd = pd_splits + (size_t(r) * kT1DownSplits + split) * 2048;
        pd[col0] = lo;
        pd[col8] = hi;
    }
}

__global__ void t1_gate_up_epilogue_kernel(const float* __restrict__ pg_splits,
                                           const float* __restrict__ pu_splits,
                                           const __half* __restrict__ svh_gate,
                                           const __half* __restrict__ svh_up,
                                           const __half* __restrict__ suh_down,
                                           const int* __restrict__ route_slot,
                                           const int* __restrict__ n_routes_dev,
                                           float* __restrict__ xrot_down) {
    const int n_routes = *n_routes_dev;
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int total = n_routes * 4;
    if (warp >= total) return;
    const int r = warp >> 2;
    const int ob = warp & 3;
    const int slot = route_slot[r];
    const int col = ob * 128 + lane * 4;
    float4 gsum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 usum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int s = 0; s < kT1GateUpSplits; ++s) {
        const size_t off = (size_t(r) * kT1GateUpSplits + s) * 512 + col;
        const float4 gv = *reinterpret_cast<const float4*>(pg_splits + off);
        const float4 uv = *reinterpret_cast<const float4*>(pu_splits + off);
        gsum.x += gv.x; gsum.y += gv.y; gsum.z += gv.z; gsum.w += gv.w;
        usum.x += uv.x; usum.y += uv.y; usum.z += uv.z; usum.w += uv.w;
    }
    float gv[4] = {gsum.x, gsum.y, gsum.z, gsum.w};
    float uv[4] = {usum.x, usum.y, usum.z, usum.w};
    q4cuda::fwht128_warp(gv, lane);
    q4cuda::fwht128_warp(uv, lane);
    float sg[4], su[4], sd[4];
    q4cuda::load_half4_f4(svh_gate + slot * 512 + col, sg[0], sg[1], sg[2], sg[3]);
    q4cuda::load_half4_f4(svh_up + slot * 512 + col, su[0], su[1], su[2], su[3]);
    q4cuda::load_half4_f4(suh_down + slot * 512 + col, sd[0], sd[1], sd[2], sd[3]);
    float hv[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float g = gv[k] * sg[k];
        const float u = uv[k] * su[k];
        hv[k] = q4cuda::silu_f(g) * u * sd[k];
    }
    q4cuda::fwht128_warp(hv, lane);
    *reinterpret_cast<float4*>(xrot_down + size_t(r) * 512 + col) =
        make_float4(hv[0], hv[1], hv[2], hv[3]);
}

__global__ void t1_down_epilogue_kernel(const float* __restrict__ pd_splits,
                                        const __half* __restrict__ svh_down,
                                        const int* __restrict__ route_slot,
                                        const float* __restrict__ route_weight,
                                        const int* __restrict__ route_orig,
                                        const int* __restrict__ n_routes_dev,
                                        float* __restrict__ partial_dev) {
    const int n_routes = *n_routes_dev;
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int total = n_routes * 16;
    if (warp >= total) return;
    const int r = warp >> 4;
    const int ob = warp & 15;
    const int slot = route_slot[r];
    const float weight = route_weight[r];
    const int orig = route_orig[r];
    const int col = ob * 128 + lane * 4;
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int sp = 0; sp < kT1DownSplits; ++sp) {
        const float4 v = *reinterpret_cast<const float4*>(
            pd_splits + (size_t(r) * kT1DownSplits + sp) * 2048 + col);
        sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
    }
    float yv[4] = {sum.x, sum.y, sum.z, sum.w};
    q4cuda::fwht128_warp(yv, lane);
    float sw[4];
    q4cuda::load_half4_f4(svh_down + slot * 2048 + col, sw[0], sw[1], sw[2], sw[3]);
    *reinterpret_cast<float4*>(partial_dev + size_t(orig) * 2048 + col) =
        make_float4(yv[0] * sw[0] * weight, yv[1] * sw[1] * weight,
                    yv[2] * sw[2] * weight, yv[3] * sw[3] * weight);
}

// ---------------------------------------------------------------------------
// T>1 fused grouped MMA (sm_86 Tensor Core mma.m16n8k16).
//
// Transposed formulation: A = decoded weight tile (M=16 output columns,
// K=16 input rows), B = pre-permuted 2-term hi/lo activation fragments
// (K=16, N=8 token positions), D = 16 outputs x 8 tokens. One decoded tile
// feeds two mma (hi + lo) per token batch, each lane loads its whole B
// fragment with a single 16B uint4 load, and a fresh per-tile f32
// accumulator is added to a scalar f32 tile sum (avoids tensor-core
// accumulator truncation across the 128-tile K reduction).
// Each unique hot expert is read exactly once; groups with r_e > 8 use a
// second token batch (T>8 only).
// ---------------------------------------------------------------------------
template <int NB>
__device__ __forceinline__ void grouped_gate_up_mma_body(
    const uint32_t* __restrict__ gate_trellis, const uint32_t* __restrict__ up_trellis,
    const uint32_t* __restrict__ hilo_gate, const uint32_t* __restrict__ hilo_up,
    const int* __restrict__ group_slot, const int* __restrict__ group_offset,
    const int* __restrict__ group_routes, int g, int b, int lane, int zero_row,
    float* __restrict__ y_gate_h, float* __restrict__ y_up_h) {
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int off = group_offset[g];
    const int re = group_offset[g + 1] - off;
    const int slot = group_slot[g];
    const int in_r0 = (gid < re) ? group_routes[off + gid] : zero_row;
    int in_r8 = zero_row;
    if constexpr (NB == 2) in_r8 = (gid + 8 < re) ? group_routes[off + gid + 8] : zero_row;
    const uint32_t* hg0 = hilo_gate + size_t(in_r0) * kHiLoGateWords + tid * 4;
    const uint32_t* hu0 = hilo_up + size_t(in_r0) * kHiLoGateWords + tid * 4;
    const uint32_t* hg8 = hilo_gate + size_t(in_r8) * kHiLoGateWords + tid * 4;
    const uint32_t* hu8 = hilo_up + size_t(in_r8) * kHiLoGateWords + tid * 4;
    const size_t tile0 = (size_t(slot) * 128) * 32 + b;
    const ptrdiff_t kAstride = 32 * kExl3TileWords;  // 1024 words per a-tile
    // W5A A/B: the 3-stage cp.async staging that replaced this register
    // prefetch was measured only to run on the EXL3 decode path (prefill uses
    // grouped_proj_mma_body) and regressed EXL3 verify rounds; reverted.
    const uint32_t* gptr = gate_trellis + tile0 * kExl3TileWords + lane;
    const uint32_t* uptr = up_trellis + tile0 * kExl3TileWords + lane;
    uint32_t g0 = q4cuda::ld_global_cs_b32(gptr);
    uint32_t g1 = q4cuda::ld_global_cs_b32(gptr + kAstride);
    uint32_t u0 = q4cuda::ld_global_cs_b32(uptr);
    uint32_t u1 = q4cuda::ld_global_cs_b32(uptr + kAstride);
    gptr += 2 * kAstride;
    uptr += 2 * kAstride;
    float cg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float cu[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float cg8[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float cu8[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float zc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
    for (int a = 0; a < 128; ++a) {
        uint32_t g2 = 0u, u2 = 0u;
        if (a + 2 < 128) {
            g2 = q4cuda::ld_global_cs_b32(gptr);
            u2 = q4cuda::ld_global_cs_b32(uptr);
            gptr += kAstride;
            uptr += kAstride;
        }
        const uint4 xg0 = *reinterpret_cast<const uint4*>(hg0);
        const uint4 xu0 = *reinterpret_cast<const uint4*>(hu0);
        uint4 xg8, xu8;
        if constexpr (NB == 2) {
            xg8 = *reinterpret_cast<const uint4*>(hg8);
            xu8 = *reinterpret_cast<const uint4*>(hu8);
        }
        uint32_t wb[4];
        float t[4];
        const uint32_t gprev = __shfl_sync(0xFFFFFFFFu, g0, (lane + 31) & 31);
        q4cuda::decode_lane8_h2(g0, gprev, wb);
        const uint32_t wa_g[4] = {wb[0], wb[2], wb[1], wb[3]};
        q4cuda::mma_m16n8k16_f32(t, wa_g, xg0.x, xg0.y, zc);
        q4cuda::mma_m16n8k16_f32(t, wa_g, xg0.z, xg0.w, t);
        cg[0] += t[0]; cg[1] += t[1]; cg[2] += t[2]; cg[3] += t[3];
        if constexpr (NB == 2) {
            q4cuda::mma_m16n8k16_f32(t, wa_g, xg8.x, xg8.y, zc);
            q4cuda::mma_m16n8k16_f32(t, wa_g, xg8.z, xg8.w, t);
            cg8[0] += t[0]; cg8[1] += t[1]; cg8[2] += t[2]; cg8[3] += t[3];
        }
        const uint32_t uprev = __shfl_sync(0xFFFFFFFFu, u0, (lane + 31) & 31);
        q4cuda::decode_lane8_h2(u0, uprev, wb);
        const uint32_t wa_u[4] = {wb[0], wb[2], wb[1], wb[3]};
        q4cuda::mma_m16n8k16_f32(t, wa_u, xu0.x, xu0.y, zc);
        q4cuda::mma_m16n8k16_f32(t, wa_u, xu0.z, xu0.w, t);
        cu[0] += t[0]; cu[1] += t[1]; cu[2] += t[2]; cu[3] += t[3];
        if constexpr (NB == 2) {
            q4cuda::mma_m16n8k16_f32(t, wa_u, xu8.x, xu8.y, zc);
            q4cuda::mma_m16n8k16_f32(t, wa_u, xu8.z, xu8.w, t);
            cu8[0] += t[0]; cu8[1] += t[1]; cu8[2] += t[2]; cu8[3] += t[3];
        }
        hg0 += 16; hu0 += 16;
        if constexpr (NB == 2) { hg8 += 16; hu8 += 16; }
        g0 = g1; g1 = g2;
        u0 = u1; u1 = u2;
    }
    const int col = 16 * b + gid;
    const int t0 = 2 * tid;
    if (t0 < re) {
        const int r = group_routes[off + t0];
        const size_t base = size_t(r) * 512 + col;
        y_gate_h[base] = cg[0];
        y_gate_h[base + 8] = cg[2];
        y_up_h[base] = cu[0];
        y_up_h[base + 8] = cu[2];
    }
    if (t0 + 1 < re) {
        const int r = group_routes[off + t0 + 1];
        const size_t base = size_t(r) * 512 + col;
        y_gate_h[base] = cg[1];
        y_gate_h[base + 8] = cg[3];
        y_up_h[base] = cu[1];
        y_up_h[base + 8] = cu[3];
    }
    if constexpr (NB == 2) {
        const int t8 = 8 + t0;
        if (t8 < re) {
            const int r = group_routes[off + t8];
            const size_t base = size_t(r) * 512 + col;
            y_gate_h[base] = cg8[0];
            y_gate_h[base + 8] = cg8[2];
            y_up_h[base] = cu8[0];
            y_up_h[base + 8] = cu8[2];
        }
        if (t8 + 1 < re) {
            const int r = group_routes[off + t8 + 1];
            const size_t base = size_t(r) * 512 + col;
            y_gate_h[base] = cg8[1];
            y_gate_h[base + 8] = cg8[3];
            y_up_h[base] = cu8[1];
            y_up_h[base + 8] = cu8[3];
        }
    }
}

template <bool kBig>
__global__ void grouped_gate_up_mma_kernel(
    const uint32_t* __restrict__ gate_trellis, const uint32_t* __restrict__ up_trellis,
    const uint32_t* __restrict__ hilo_gate, const uint32_t* __restrict__ hilo_up,
    const int* __restrict__ group_slot, const int* __restrict__ group_offset,
    const int* __restrict__ group_routes, const int* __restrict__ n_groups_dev,
    float* __restrict__ y_gate_h, float* __restrict__ y_up_h, int zero_row) {
    const int lane = threadIdx.x & 31;
    const int nwarps = gridDim.x * kWarpsPerBlock;
    const int wid = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    const int ng = *n_groups_dev;
    const int total = ng * 32;
    for (int t = wid; t < total; t += nwarps) {
        const int g = t >> 5;
        const int b = t & 31;
        if constexpr (!kBig) {
            grouped_gate_up_mma_body<1>(gate_trellis, up_trellis, hilo_gate, hilo_up,
                                        group_slot, group_offset, group_routes, g, b, lane,
                                        zero_row, y_gate_h, y_up_h);
        } else {
            const int re = group_offset[g + 1] - group_offset[g];
            if (re <= 8)
                grouped_gate_up_mma_body<1>(gate_trellis, up_trellis, hilo_gate, hilo_up,
                                            group_slot, group_offset, group_routes, g, b, lane,
                                            zero_row, y_gate_h, y_up_h);
            else
                grouped_gate_up_mma_body<2>(gate_trellis, up_trellis, hilo_gate, hilo_up,
                                            group_slot, group_offset, group_routes, g, b, lane,
                                            zero_row, y_gate_h, y_up_h);
        }
    }
}

// P5J: single-projection (gate or up) grouped MMA body/kernel. Mirrors the
// fused gate_up body for one projection so prefill can keep only one 32 MiB
// activation buffer resident per pass (numerically identical per tile).
template <int NB>
__device__ __forceinline__ void grouped_proj_mma_body(
    const uint32_t* __restrict__ trellis, const uint32_t* __restrict__ hilo,
    const int* __restrict__ group_slot, const int* __restrict__ group_offset,
    const int* __restrict__ group_routes, int g, int b, int lane, int zero_row,
    float* __restrict__ y_h) {
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int off = group_offset[g];
    const int re = group_offset[g + 1] - off;
    const int slot = group_slot[g];
    if constexpr (NB <= 2) {
        const int in_r0 = (gid < re) ? group_routes[off + gid] : zero_row;
        int in_r8 = zero_row;
        if constexpr (NB == 2) in_r8 = (gid + 8 < re) ? group_routes[off + gid + 8] : zero_row;
        const uint32_t* h0p = hilo + size_t(in_r0) * kHiLoGateWords + tid * 4;
        const uint32_t* h8p = hilo + size_t(in_r8) * kHiLoGateWords + tid * 4;
        const size_t tile0 = (size_t(slot) * 128) * 32 + b;
        const ptrdiff_t kAstride = 32 * kExl3TileWords;
        const uint32_t* wptr = trellis + tile0 * kExl3TileWords + lane;
        uint32_t w0 = q4cuda::ld_global_cs_b32(wptr);
        uint32_t w1 = q4cuda::ld_global_cs_b32(wptr + kAstride);
        wptr += 2 * kAstride;
        float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c8[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const float zc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
        for (int a = 0; a < 128; ++a) {
            uint32_t w2 = 0u;
            if (a + 2 < 128) {
                w2 = q4cuda::ld_global_cs_b32(wptr);
                wptr += kAstride;
            }
            const uint4 x0 = *reinterpret_cast<const uint4*>(h0p);
            uint4 x8;
            if constexpr (NB == 2) x8 = *reinterpret_cast<const uint4*>(h8p);
            uint32_t wb[4];
            float t[4];
            const uint32_t wprev = __shfl_sync(0xFFFFFFFFu, w0, (lane + 31) & 31);
            q4cuda::decode_lane8_h2(w0, wprev, wb);
            const uint32_t wa[4] = {wb[0], wb[2], wb[1], wb[3]};
            q4cuda::mma_m16n8k16_f32(t, wa, x0.x, x0.y, zc);
            q4cuda::mma_m16n8k16_f32(t, wa, x0.z, x0.w, t);
            c0[0] += t[0]; c0[1] += t[1]; c0[2] += t[2]; c0[3] += t[3];
            if constexpr (NB == 2) {
                q4cuda::mma_m16n8k16_f32(t, wa, x8.x, x8.y, zc);
                q4cuda::mma_m16n8k16_f32(t, wa, x8.z, x8.w, t);
                c8[0] += t[0]; c8[1] += t[1]; c8[2] += t[2]; c8[3] += t[3];
            }
            h0p += 16;
            if constexpr (NB == 2) h8p += 16;
            w0 = w1;
            w1 = w2;
        }
        const int col = 16 * b + gid;
        const int t0 = 2 * tid;
        if (t0 < re) {
            const int r = group_routes[off + t0];
            const size_t base = size_t(r) * 512 + col;
            y_h[base] = c0[0];
            y_h[base + 8] = c0[2];
        }
        if (t0 + 1 < re) {
            const int r = group_routes[off + t0 + 1];
            const size_t base = size_t(r) * 512 + col;
            y_h[base] = c0[1];
            y_h[base + 8] = c0[3];
        }
        if constexpr (NB == 2) {
            const int t8 = 8 + t0;
            if (t8 < re) {
                const int r = group_routes[off + t8];
                const size_t base = size_t(r) * 512 + col;
                y_h[base] = c8[0];
                y_h[base + 8] = c8[2];
            }
            if (t8 + 1 < re) {
                const int r = group_routes[off + t8 + 1];
                const size_t base = size_t(r) * 512 + col;
                y_h[base] = c8[1];
                y_h[base + 8] = c8[3];
            }
        }
    } else {
        // P5L-1: NB=3/4 (up to 32 routes/group). Each 8-route token batch has
        // its own 4-float accumulator; per-route MMA order is identical to the
        // NB=1/2 bodies (bit-exact outputs, EXL3 weights decoded once for all
        // 24/32 routes).
        const uint32_t* hp[NB];
        float c[NB][4];
#pragma unroll
        for (int q = 0; q < NB; ++q) {
            const int rq =
                (gid + 8 * q < re) ? group_routes[off + gid + 8 * q] : zero_row;
            hp[q] = hilo + size_t(rq) * kHiLoGateWords + tid * 4;
            c[q][0] = 0.0f; c[q][1] = 0.0f; c[q][2] = 0.0f; c[q][3] = 0.0f;
        }
        const size_t tile0 = (size_t(slot) * 128) * 32 + b;
        const ptrdiff_t kAstride = 32 * kExl3TileWords;
        const uint32_t* wptr = trellis + tile0 * kExl3TileWords + lane;
        uint32_t w0 = q4cuda::ld_global_cs_b32(wptr);
        uint32_t w1 = q4cuda::ld_global_cs_b32(wptr + kAstride);
        wptr += 2 * kAstride;
        const float zc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
        for (int a = 0; a < 128; ++a) {
            uint32_t w2 = 0u;
            if (a + 2 < 128) {
                w2 = q4cuda::ld_global_cs_b32(wptr);
                wptr += kAstride;
            }
            uint32_t wb[4];
            const uint32_t wprev = __shfl_sync(0xFFFFFFFFu, w0, (lane + 31) & 31);
            q4cuda::decode_lane8_h2(w0, wprev, wb);
            const uint32_t wa[4] = {wb[0], wb[2], wb[1], wb[3]};
#pragma unroll
            for (int q = 0; q < NB; ++q) {
                const uint4 xq = *reinterpret_cast<const uint4*>(hp[q]);
                float tq[4];
                q4cuda::mma_m16n8k16_f32(tq, wa, xq.x, xq.y, zc);
                q4cuda::mma_m16n8k16_f32(tq, wa, xq.z, xq.w, tq);
                c[q][0] += tq[0]; c[q][1] += tq[1]; c[q][2] += tq[2]; c[q][3] += tq[3];
                hp[q] += 16;
            }
            w0 = w1;
            w1 = w2;
        }
        const int col = 16 * b + gid;
        const int t0 = 2 * tid;
#pragma unroll
        for (int q = 0; q < NB; ++q) {
            const int ta = 8 * q + t0;
            if (ta < re) {
                const int r = group_routes[off + ta];
                const size_t base = size_t(r) * 512 + col;
                y_h[base] = c[q][0];
                y_h[base + 8] = c[q][2];
            }
            if (ta + 1 < re) {
                const int r = group_routes[off + ta + 1];
                const size_t base = size_t(r) * 512 + col;
                y_h[base] = c[q][1];
                y_h[base + 8] = c[q][3];
            }
        }
    }
}

template <bool kBig>
__global__ void __launch_bounds__(128, 8) grouped_proj_mma_kernel(
    const uint32_t* __restrict__ trellis, const uint32_t* __restrict__ hilo,
    const int* __restrict__ group_slot, const int* __restrict__ group_offset,
    const int* __restrict__ group_routes, const int* __restrict__ n_groups_dev,
    float* __restrict__ y_h, int zero_row) {
    const int lane = threadIdx.x & 31;
    const int nwarps = gridDim.x * kWarpsPerBlock;
    const int wid = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    const int ng = *n_groups_dev;
    const int total = ng * 32;
    for (int t = wid; t < total; t += nwarps) {
        const int g = t >> 5;
        const int b = t & 31;
        if constexpr (!kBig) {
            grouped_proj_mma_body<1>(trellis, hilo, group_slot, group_offset, group_routes,
                                     g, b, lane, zero_row, y_h);
        } else {
            const int re = group_offset[g + 1] - group_offset[g];
            if (re <= 8)
                grouped_proj_mma_body<1>(trellis, hilo, group_slot, group_offset,
                                         group_routes, g, b, lane, zero_row, y_h);
            else if (re <= 16)
                grouped_proj_mma_body<2>(trellis, hilo, group_slot, group_offset,
                                         group_routes, g, b, lane, zero_row, y_h);
            else if (re <= 24)
                grouped_proj_mma_body<3>(trellis, hilo, group_slot, group_offset,
                                         group_routes, g, b, lane, zero_row, y_h);
            else
                grouped_proj_mma_body<4>(trellis, hilo, group_slot, group_offset,
                                         group_routes, g, b, lane, zero_row, y_h);
        }
    }
}

template <int NB>
__device__ __forceinline__ void grouped_down_mma_body(
    const uint32_t* __restrict__ down_trellis, const uint32_t* __restrict__ hilo_down,
    const int* __restrict__ group_slot, const int* __restrict__ group_offset,
    const int* __restrict__ group_routes, int g, int b, int lane, int zero_row,
    float* __restrict__ y_down_h) {
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int off = group_offset[g];
    const int re = group_offset[g + 1] - off;
    const int slot = group_slot[g];
    const size_t tile0 = (size_t(slot) * 32) * 128 + b;
    const ptrdiff_t kAstride = 128 * kExl3TileWords;  // 4096 words per a-tile
    if constexpr (NB <= 2) {
        const int in_r0 = (gid < re) ? group_routes[off + gid] : zero_row;
        int in_r8 = zero_row;
        if constexpr (NB == 2) in_r8 = (gid + 8 < re) ? group_routes[off + gid + 8] : zero_row;
        const uint32_t* hd0 = hilo_down + size_t(in_r0) * kHiLoDownWords + tid * 4;
        const uint32_t* hd8 = hilo_down + size_t(in_r8) * kHiLoDownWords + tid * 4;
        const uint32_t* dptr = down_trellis + tile0 * kExl3TileWords + lane;
        uint32_t d0 = q4cuda::ld_global_cs_b32(dptr);
        uint32_t d1 = q4cuda::ld_global_cs_b32(dptr + kAstride);
        dptr += 2 * kAstride;
        float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c8[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const float zc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
        for (int a = 0; a < 32; ++a) {
            uint32_t d2 = 0u;
            if (a + 2 < 32) {
                d2 = q4cuda::ld_global_cs_b32(dptr);
                dptr += kAstride;
            }
            const uint4 x0 = *reinterpret_cast<const uint4*>(hd0);
            uint4 x8;
            if constexpr (NB == 2) {
                x8 = *reinterpret_cast<const uint4*>(hd8);
            }
            uint32_t wb[4];
            float t[4];
            const uint32_t prev = __shfl_sync(0xFFFFFFFFu, d0, (lane + 31) & 31);
            q4cuda::decode_lane8_h2(d0, prev, wb);
            const uint32_t wa[4] = {wb[0], wb[2], wb[1], wb[3]};
            q4cuda::mma_m16n8k16_f32(t, wa, x0.x, x0.y, zc);
            q4cuda::mma_m16n8k16_f32(t, wa, x0.z, x0.w, t);
            c[0] += t[0]; c[1] += t[1]; c[2] += t[2]; c[3] += t[3];
            if constexpr (NB == 2) {
                q4cuda::mma_m16n8k16_f32(t, wa, x8.x, x8.y, zc);
                q4cuda::mma_m16n8k16_f32(t, wa, x8.z, x8.w, t);
                c8[0] += t[0]; c8[1] += t[1]; c8[2] += t[2]; c8[3] += t[3];
            }
            hd0 += 16;
            if constexpr (NB == 2) hd8 += 16;
            d0 = d1; d1 = d2;
        }
        const int col = 16 * b + gid;
        const int t0 = 2 * tid;
        if (t0 < re) {
            const int r = group_routes[off + t0];
            const size_t base = size_t(r) * 2048 + col;
            y_down_h[base] = c[0];
            y_down_h[base + 8] = c[2];
        }
        if (t0 + 1 < re) {
            const int r = group_routes[off + t0 + 1];
            const size_t base = size_t(r) * 2048 + col;
            y_down_h[base] = c[1];
            y_down_h[base + 8] = c[3];
        }
        if constexpr (NB == 2) {
            const int t8 = 8 + t0;
            if (t8 < re) {
                const int r = group_routes[off + t8];
                const size_t base = size_t(r) * 2048 + col;
                y_down_h[base] = c8[0];
                y_down_h[base + 8] = c8[2];
            }
            if (t8 + 1 < re) {
                const int r = group_routes[off + t8 + 1];
                const size_t base = size_t(r) * 2048 + col;
                y_down_h[base] = c8[1];
                y_down_h[base + 8] = c8[3];
            }
        }
    } else {
        // P5L-1: NB=3/4 (up to 32 routes/group). Each 8-route token batch has
        // its own 4-float accumulator; per-route MMA order is identical to the
        // NB=1/2 bodies (bit-exact outputs, EXL3 weights decoded once for all
        // 24/32 routes).
        const uint32_t* hd[NB];
        float c[NB][4];
#pragma unroll
        for (int q = 0; q < NB; ++q) {
            const int rq =
                (gid + 8 * q < re) ? group_routes[off + gid + 8 * q] : zero_row;
            hd[q] = hilo_down + size_t(rq) * kHiLoDownWords + tid * 4;
            c[q][0] = 0.0f; c[q][1] = 0.0f; c[q][2] = 0.0f; c[q][3] = 0.0f;
        }
        const uint32_t* dptr = down_trellis + tile0 * kExl3TileWords + lane;
        uint32_t d0 = q4cuda::ld_global_cs_b32(dptr);
        uint32_t d1 = q4cuda::ld_global_cs_b32(dptr + kAstride);
        dptr += 2 * kAstride;
        const float zc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
        for (int a = 0; a < 32; ++a) {
            uint32_t d2 = 0u;
            if (a + 2 < 32) {
                d2 = q4cuda::ld_global_cs_b32(dptr);
                dptr += kAstride;
            }
            uint32_t wb[4];
            const uint32_t prev = __shfl_sync(0xFFFFFFFFu, d0, (lane + 31) & 31);
            q4cuda::decode_lane8_h2(d0, prev, wb);
            const uint32_t wa[4] = {wb[0], wb[2], wb[1], wb[3]};
#pragma unroll
            for (int q = 0; q < NB; ++q) {
                const uint4 xq = *reinterpret_cast<const uint4*>(hd[q]);
                float tq[4];
                q4cuda::mma_m16n8k16_f32(tq, wa, xq.x, xq.y, zc);
                q4cuda::mma_m16n8k16_f32(tq, wa, xq.z, xq.w, tq);
                c[q][0] += tq[0]; c[q][1] += tq[1]; c[q][2] += tq[2]; c[q][3] += tq[3];
                hd[q] += 16;
            }
            d0 = d1; d1 = d2;
        }
        const int col = 16 * b + gid;
        const int t0 = 2 * tid;
#pragma unroll
        for (int q = 0; q < NB; ++q) {
            const int ta = 8 * q + t0;
            if (ta < re) {
                const int r = group_routes[off + ta];
                const size_t base = size_t(r) * 2048 + col;
                y_down_h[base] = c[q][0];
                y_down_h[base + 8] = c[q][2];
            }
            if (ta + 1 < re) {
                const int r = group_routes[off + ta + 1];
                const size_t base = size_t(r) * 2048 + col;
                y_down_h[base] = c[q][1];
                y_down_h[base + 8] = c[q][3];
            }
        }
    }
}

template <bool kBig>
__global__ void __launch_bounds__(128, 8) grouped_down_mma_kernel(
    const uint32_t* __restrict__ down_trellis, const uint32_t* __restrict__ hilo_down,
    const int* __restrict__ group_slot, const int* __restrict__ group_offset,
    const int* __restrict__ group_routes, const int* __restrict__ n_groups_dev,
    float* __restrict__ y_down_h, int zero_row) {
    const int lane = threadIdx.x & 31;
    const int nwarps = gridDim.x * kWarpsPerBlock;
    const int wid = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    const int ng = *n_groups_dev;
    const int total = ng * 128;
    for (int t = wid; t < total; t += nwarps) {
        const int g = t >> 7;
        const int b = t & 127;
        if constexpr (!kBig) {
            grouped_down_mma_body<1>(down_trellis, hilo_down, group_slot, group_offset,
                                     group_routes, g, b, lane, zero_row, y_down_h);
        } else {
            const int re = group_offset[g + 1] - group_offset[g];
            if (re <= 8)
                grouped_down_mma_body<1>(down_trellis, hilo_down, group_slot, group_offset,
                                         group_routes, g, b, lane, zero_row, y_down_h);
            else if (re <= 16)
                grouped_down_mma_body<2>(down_trellis, hilo_down, group_slot, group_offset,
                                         group_routes, g, b, lane, zero_row, y_down_h);
            else if (re <= 24)
                grouped_down_mma_body<3>(down_trellis, hilo_down, group_slot, group_offset,
                                         group_routes, g, b, lane, zero_row, y_down_h);
            else
                grouped_down_mma_body<4>(down_trellis, hilo_down, group_slot, group_offset,
                                         group_routes, g, b, lane, zero_row, y_down_h);
        }
    }
}

// P5L-4: column-block variant of the grouped down MMA (phase B). The group
// list is the global orig-indexed hot schedule (`group_routes` entries are
// original route ids into the persistent `hilo_down`), and output rows are
// orig-indexed with stride `row_stride` (kMoeLargeColBlock) covering the
// 16-column output tiles [b_base, b_base + b_count). Per-route arithmetic is
// identical to grouped_down_mma_body (bit-exact partials).
template <int NB>
__device__ __forceinline__ void grouped_down_mma_block_body(
    const uint32_t* __restrict__ down_trellis, const uint32_t* __restrict__ hilo_down,
    const int* __restrict__ group_slot, const int* __restrict__ group_offset,
    const int* __restrict__ group_routes, int g, int b_tile, int b_out, int lane,
    int zero_row, float* __restrict__ y_down_h, int row_stride) {
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int off = group_offset[g];
    const int re = group_offset[g + 1] - off;
    const int slot = group_slot[g];
    const size_t tile0 = (size_t(slot) * 32) * 128 + size_t(b_tile);
    const ptrdiff_t kAstride = 128 * kExl3TileWords;
    if constexpr (NB <= 2) {
        const int in_r0 = (gid < re) ? group_routes[off + gid] : zero_row;
        int in_r8 = zero_row;
        if constexpr (NB == 2) in_r8 = (gid + 8 < re) ? group_routes[off + gid + 8] : zero_row;
        const uint32_t* hd0 = hilo_down + size_t(in_r0) * kHiLoDownWords + tid * 4;
        const uint32_t* hd8 = hilo_down + size_t(in_r8) * kHiLoDownWords + tid * 4;
        const uint32_t* dptr = down_trellis + tile0 * kExl3TileWords + lane;
        uint32_t d0 = q4cuda::ld_global_cs_b32(dptr);
        uint32_t d1 = q4cuda::ld_global_cs_b32(dptr + kAstride);
        dptr += 2 * kAstride;
        float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c8[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const float zc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
        for (int a = 0; a < 32; ++a) {
            uint32_t d2 = 0u;
            if (a + 2 < 32) {
                d2 = q4cuda::ld_global_cs_b32(dptr);
                dptr += kAstride;
            }
            const uint4 x0 = *reinterpret_cast<const uint4*>(hd0);
            uint4 x8;
            if constexpr (NB == 2) {
                x8 = *reinterpret_cast<const uint4*>(hd8);
            }
            uint32_t wb[4];
            float t[4];
            const uint32_t prev = __shfl_sync(0xFFFFFFFFu, d0, (lane + 31) & 31);
            q4cuda::decode_lane8_h2(d0, prev, wb);
            const uint32_t wa[4] = {wb[0], wb[2], wb[1], wb[3]};
            q4cuda::mma_m16n8k16_f32(t, wa, x0.x, x0.y, zc);
            q4cuda::mma_m16n8k16_f32(t, wa, x0.z, x0.w, t);
            c[0] += t[0]; c[1] += t[1]; c[2] += t[2]; c[3] += t[3];
            if constexpr (NB == 2) {
                q4cuda::mma_m16n8k16_f32(t, wa, x8.x, x8.y, zc);
                q4cuda::mma_m16n8k16_f32(t, wa, x8.z, x8.w, t);
                c8[0] += t[0]; c8[1] += t[1]; c8[2] += t[2]; c8[3] += t[3];
            }
            hd0 += 16;
            if constexpr (NB == 2) hd8 += 16;
            d0 = d1; d1 = d2;
        }
        const int col = 16 * b_out + gid;
        const int t0 = 2 * tid;
        if (t0 < re) {
            const int r = group_routes[off + t0];
            const size_t base = size_t(r) * size_t(row_stride) + col;
            y_down_h[base] = c[0];
            y_down_h[base + 8] = c[2];
        }
        if (t0 + 1 < re) {
            const int r = group_routes[off + t0 + 1];
            const size_t base = size_t(r) * size_t(row_stride) + col;
            y_down_h[base] = c[1];
            y_down_h[base + 8] = c[3];
        }
        if constexpr (NB == 2) {
            const int t8 = 8 + t0;
            if (t8 < re) {
                const int r = group_routes[off + t8];
                const size_t base = size_t(r) * size_t(row_stride) + col;
                y_down_h[base] = c8[0];
                y_down_h[base + 8] = c8[2];
            }
            if (t8 + 1 < re) {
                const int r = group_routes[off + t8 + 1];
                const size_t base = size_t(r) * size_t(row_stride) + col;
                y_down_h[base] = c8[1];
                y_down_h[base + 8] = c8[3];
            }
        }
    } else {
        uint32_t hoff[NB];
        float c[NB][4];
#pragma unroll
        for (int q = 0; q < NB; ++q) {
            const int rq =
                (gid + 8 * q < re) ? group_routes[off + gid + 8 * q] : zero_row;
            hoff[q] = uint32_t(rq) * uint32_t(kHiLoDownWords);
            c[q][0] = 0.0f; c[q][1] = 0.0f; c[q][2] = 0.0f; c[q][3] = 0.0f;
        }
        // Keep 32-bit word offsets from one shared base pointer instead of NB
        // 64-bit pointers: same element addresses (hoff = rq*512 + 16*a) with
        // one fewer live vector register at NB=4 (0-byte spill at 64 regs).
        const uint32_t* const hp = hilo_down + tid * 4;
        const uint32_t* dptr = down_trellis + tile0 * kExl3TileWords + lane;
        uint32_t d0 = q4cuda::ld_global_cs_b32(dptr);
        uint32_t d1 = q4cuda::ld_global_cs_b32(dptr + kAstride);
        dptr += 2 * kAstride;
        const float zc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
        for (int a = 0; a < 32; ++a) {
            uint32_t d2 = 0u;
            if (a + 2 < 32) {
                d2 = q4cuda::ld_global_cs_b32(dptr);
                dptr += kAstride;
            }
            uint32_t wb[4];
            const uint32_t prev = __shfl_sync(0xFFFFFFFFu, d0, (lane + 31) & 31);
            q4cuda::decode_lane8_h2(d0, prev, wb);
            const uint32_t wa[4] = {wb[0], wb[2], wb[1], wb[3]};
#pragma unroll
            for (int q = 0; q < NB; ++q) {
                const uint4 xq = *reinterpret_cast<const uint4*>(hp + hoff[q]);
                float tq[4];
                q4cuda::mma_m16n8k16_f32(tq, wa, xq.x, xq.y, zc);
                q4cuda::mma_m16n8k16_f32(tq, wa, xq.z, xq.w, tq);
                c[q][0] += tq[0]; c[q][1] += tq[1]; c[q][2] += tq[2]; c[q][3] += tq[3];
                hoff[q] += 16;
            }
            d0 = d1; d1 = d2;
        }
        const int col = 16 * b_out + gid;
        const int t0 = 2 * tid;
#pragma unroll
        for (int q = 0; q < NB; ++q) {
            const int ta = 8 * q + t0;
            if (ta < re) {
                const int r = group_routes[off + ta];
                const size_t base = size_t(r) * size_t(row_stride) + col;
                y_down_h[base] = c[q][0];
                y_down_h[base + 8] = c[q][2];
            }
            if (ta + 1 < re) {
                const int r = group_routes[off + ta + 1];
                const size_t base = size_t(r) * size_t(row_stride) + col;
                y_down_h[base] = c[q][1];
                y_down_h[base + 8] = c[q][3];
            }
        }
    }
}

__global__ void __launch_bounds__(128, 8) grouped_down_mma_block_kernel(
    const uint32_t* __restrict__ down_trellis, const uint32_t* __restrict__ hilo_down,
    const int* __restrict__ group_slot, const int* __restrict__ group_offset,
    const int* __restrict__ group_routes, const int* __restrict__ n_groups_dev,
    float* __restrict__ y_down_h, int zero_row, int b_base, int b_count,
    int row_stride) {
    const int lane = threadIdx.x & 31;
    const int nwarps = gridDim.x * kWarpsPerBlock;
    const int wid = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    const int ng = *n_groups_dev;
    const int total = ng * b_count;
    for (int t = wid; t < total; t += nwarps) {
        const int g = t / b_count;
        const int bl = t - g * b_count;
        const int b_tile = b_base + bl;
        const int re = group_offset[g + 1] - group_offset[g];
        if (re <= 8)
            grouped_down_mma_block_body<1>(down_trellis, hilo_down, group_slot,
                                           group_offset, group_routes, g, b_tile, bl,
                                           lane, zero_row, y_down_h, row_stride);
        else if (re <= 16)
            grouped_down_mma_block_body<2>(down_trellis, hilo_down, group_slot,
                                           group_offset, group_routes, g, b_tile, bl,
                                           lane, zero_row, y_down_h, row_stride);
        else if (re <= 24)
            grouped_down_mma_block_body<3>(down_trellis, hilo_down, group_slot,
                                           group_offset, group_routes, g, b_tile, bl,
                                           lane, zero_row, y_down_h, row_stride);
        else
            grouped_down_mma_block_body<4>(down_trellis, hilo_down, group_slot,
                                           group_offset, group_routes, g, b_tile, bl,
                                           lane, zero_row, y_down_h, row_stride);
    }
}

// T>1 gate/up epilogue: SwiGLU + scales + FWHT and direct pre-permuted
// hi/lo write for the following down MMA (no unused f32 xrot_down writes).
__global__ void grouped_gate_up_epilogue_hilo_kernel(
    const float* __restrict__ y_gate_h, const float* __restrict__ y_up_h,
    const __half* __restrict__ svh_gate, const __half* __restrict__ svh_up,
    const __half* __restrict__ suh_down, const int* __restrict__ route_slot,
    const int* __restrict__ n_routes_dev, uint32_t* __restrict__ hilo_down) {
    __shared__ __align__(16) float s_h[4][128];
    const int n_routes = *n_routes_dev;
    const int wlocal = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int total = n_routes * 4;
    if (warp >= total) return;
    const int r = warp >> 2;
    const int ob = warp & 3;
    const int slot = route_slot[r];
    const int col = ob * 128 + lane * 4;
    const float4 gv4 = *reinterpret_cast<const float4*>(y_gate_h + size_t(r) * 512 + col);
    const float4 uv4 = *reinterpret_cast<const float4*>(y_up_h + size_t(r) * 512 + col);
    float gv[4] = {gv4.x, gv4.y, gv4.z, gv4.w};
    float uv[4] = {uv4.x, uv4.y, uv4.z, uv4.w};
    q4cuda::fwht128_warp(gv, lane);
    q4cuda::fwht128_warp(uv, lane);
    float sg[4], su[4], sd[4];
    q4cuda::load_half4_f4(svh_gate + slot * 512 + col, sg[0], sg[1], sg[2], sg[3]);
    q4cuda::load_half4_f4(svh_up + slot * 512 + col, su[0], su[1], su[2], su[3]);
    q4cuda::load_half4_f4(suh_down + slot * 512 + col, sd[0], sd[1], sd[2], sd[3]);
    float hv[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float g = gv[k] * sg[k];
        const float u = uv[k] * su[k];
        hv[k] = q4cuda::silu_f(g) * u * sd[k];
    }
    q4cuda::fwht128_warp(hv, lane);
    *reinterpret_cast<float4*>(&s_h[wlocal][lane * 4]) =
        make_float4(hv[0], hv[1], hv[2], hv[3]);
    __syncwarp();
    const int q = lane >> 2;
    const int t = lane & 3;
    const int d0 = q * 16 + 2 * t;
    const float2 p0 = *reinterpret_cast<const float2*>(&s_h[wlocal][d0]);
    const float2 p8 = *reinterpret_cast<const float2*>(&s_h[wlocal][d0 + 8]);
    uint2 oh, ol;
    q4cuda::pack_hilo2(p0.x, p0.y, p8.x, p8.y, oh, ol);
    const size_t wbase = size_t(r) * kHiLoDownWords + size_t(ob) * 128 +
                         size_t(q) * 16 + size_t(t) * 4;
    *reinterpret_cast<uint4*>(hilo_down + wbase) = make_uint4(oh.x, oh.y, ol.x, ol.y);
}

// P5J: in-place prefill variant of the gate/up epilogue. hilo_down aliases
// y_gate (same 2 KB per route row); no __restrict__ on the aliased pointers
// and an explicit warp barrier orders all y_gate loads before the permuted
// hilo_down stores.
__global__ void grouped_gate_up_epilogue_hilo_prefill_kernel(
    const float* y_gate_h, const float* __restrict__ y_up_h,
    const __half* __restrict__ svh_gate, const __half* __restrict__ svh_up,
    const __half* __restrict__ suh_down, const int* __restrict__ route_slot,
    const int* __restrict__ n_routes_dev, uint32_t* hilo_down) {
    __shared__ __align__(16) float s_h[4][128];
    const int n_routes = *n_routes_dev;
    const int wlocal = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int total = n_routes * 4;
    if (warp >= total) return;
    const int r = warp >> 2;
    const int ob = warp & 3;
    const int slot = route_slot[r];
    const int col = ob * 128 + lane * 4;
    const float4 gv4 = *reinterpret_cast<const float4*>(y_gate_h + size_t(r) * 512 + col);
    const float4 uv4 = *reinterpret_cast<const float4*>(y_up_h + size_t(r) * 512 + col);
    float gv[4] = {gv4.x, gv4.y, gv4.z, gv4.w};
    float uv[4] = {uv4.x, uv4.y, uv4.z, uv4.w};
    q4cuda::fwht128_warp(gv, lane);
    q4cuda::fwht128_warp(uv, lane);
    float sg[4], su[4], sd[4];
    q4cuda::load_half4_f4(svh_gate + slot * 512 + col, sg[0], sg[1], sg[2], sg[3]);
    q4cuda::load_half4_f4(svh_up + slot * 512 + col, su[0], su[1], su[2], su[3]);
    q4cuda::load_half4_f4(suh_down + slot * 512 + col, sd[0], sd[1], sd[2], sd[3]);
    float hv[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float g = gv[k] * sg[k];
        const float u = uv[k] * su[k];
        hv[k] = q4cuda::silu_f(g) * u * sd[k];
    }
    q4cuda::fwht128_warp(hv, lane);
    *reinterpret_cast<float4*>(&s_h[wlocal][lane * 4]) =
        make_float4(hv[0], hv[1], hv[2], hv[3]);
    __syncwarp();
    const int q = lane >> 2;
    const int t = lane & 3;
    const int d0 = q * 16 + 2 * t;
    const float2 p0 = *reinterpret_cast<const float2*>(&s_h[wlocal][d0]);
    const float2 p8 = *reinterpret_cast<const float2*>(&s_h[wlocal][d0 + 8]);
    uint2 oh, ol;
    q4cuda::pack_hilo2(p0.x, p0.y, p8.x, p8.y, oh, ol);
    __syncwarp();
    const size_t wbase = size_t(r) * kHiLoDownWords + size_t(ob) * 128 +
                         size_t(q) * 16 + size_t(t) * 4;
    *reinterpret_cast<uint4*>(hilo_down + wbase) = make_uint4(oh.x, oh.y, ol.x, ol.y);
}

// P5L-4: same SwiGLU/scales/FWHT + pre-permuted hilo packing as the in-place
// prefill epilogue, but the destination hilo_down row is the route's ORIGINAL
// route id (`route_orig[rank]`) inside the persistent orig-indexed buffer. The
// arithmetic is identical per route (bit-exact with the single-pass path).
__global__ void grouped_gate_up_epilogue_hilo_prefill_orig_kernel(
    const float* __restrict__ y_gate_h, const float* __restrict__ y_up_h,
    const __half* __restrict__ svh_gate, const __half* __restrict__ svh_up,
    const __half* __restrict__ suh_down, const int* __restrict__ route_slot,
    const int* __restrict__ route_orig, const int* __restrict__ n_routes_dev,
    uint32_t* __restrict__ hilo_down) {
    __shared__ __align__(16) float s_h[4][128];
    const int n_routes = *n_routes_dev;
    const int wlocal = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wid0 = blockIdx.x * kWarpsPerBlock + wlocal;
    const int nwarps = gridDim.x * kWarpsPerBlock;
    const int total = n_routes * 4;
    for (int warp = wid0; warp < total; warp += nwarps) {
        const int r = warp >> 2;
        const int ob = warp & 3;
        const int slot = route_slot[r];
        const int orig = route_orig[r];
        const int col = ob * 128 + lane * 4;
        const float4 gv4 = *reinterpret_cast<const float4*>(y_gate_h + size_t(r) * 512 + col);
        const float4 uv4 = *reinterpret_cast<const float4*>(y_up_h + size_t(r) * 512 + col);
        float gv[4] = {gv4.x, gv4.y, gv4.z, gv4.w};
        float uv[4] = {uv4.x, uv4.y, uv4.z, uv4.w};
        q4cuda::fwht128_warp(gv, lane);
        q4cuda::fwht128_warp(uv, lane);
        float sg[4], su[4], sd[4];
        q4cuda::load_half4_f4(svh_gate + slot * 512 + col, sg[0], sg[1], sg[2], sg[3]);
        q4cuda::load_half4_f4(svh_up + slot * 512 + col, su[0], su[1], su[2], su[3]);
        q4cuda::load_half4_f4(suh_down + slot * 512 + col, sd[0], sd[1], sd[2], sd[3]);
        float hv[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float g = gv[k] * sg[k];
            const float u = uv[k] * su[k];
            hv[k] = q4cuda::silu_f(g) * u * sd[k];
        }
        q4cuda::fwht128_warp(hv, lane);
        *reinterpret_cast<float4*>(&s_h[wlocal][lane * 4]) =
            make_float4(hv[0], hv[1], hv[2], hv[3]);
        __syncwarp();
        const int q = lane >> 2;
        const int t = lane & 3;
        const int d0 = q * 16 + 2 * t;
        const float2 p0 = *reinterpret_cast<const float2*>(&s_h[wlocal][d0]);
        const float2 p8 = *reinterpret_cast<const float2*>(&s_h[wlocal][d0 + 8]);
        uint2 oh, ol;
        q4cuda::pack_hilo2(p0.x, p0.y, p8.x, p8.y, oh, ol);
        const size_t wbase = size_t(orig) * kHiLoDownWords + size_t(ob) * 128 +
                             size_t(q) * 16 + size_t(t) * 4;
        *reinterpret_cast<uint4*>(hilo_down + wbase) = make_uint4(oh.x, oh.y, ol.x, ol.y);
        __syncwarp();
    }
}

__global__ void grouped_down_epilogue_kernel(const float* __restrict__ y_down_h,
                                             const __half* __restrict__ svh_down,
                                             const int* __restrict__ route_slot,
                                             const float* __restrict__ route_weight,
                                             const int* __restrict__ route_orig,
                                             const int* __restrict__ n_routes_dev,
                                             float* __restrict__ partial_dev) {
    const int n_routes = *n_routes_dev;
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int total = n_routes * 16;
    if (warp >= total) return;
    const int r = warp >> 4;
    const int ob = warp & 15;
    const int slot = route_slot[r];
    const float weight = route_weight[r];
    const int orig = route_orig[r];
    const int col = ob * 128 + lane * 4;
    const float4 yv4 = *reinterpret_cast<const float4*>(y_down_h + size_t(r) * 2048 + col);
    float yv[4] = {yv4.x, yv4.y, yv4.z, yv4.w};
    q4cuda::fwht128_warp(yv, lane);
    float sw[4];
    q4cuda::load_half4_f4(svh_down + slot * 2048 + col, sw[0], sw[1], sw[2], sw[3]);
    *reinterpret_cast<float4*>(partial_dev + size_t(orig) * 2048 + col) =
        make_float4(yv[0] * sw[0] * weight, yv[1] * sw[1] * weight,
                    yv[2] * sw[2] * weight, yv[3] * sw[3] * weight);
}

// P5J: in-place rank-indexed down epilogue. `y_partial` holds y_down rows
// indexed by hot route rank and is overwritten in place with the weighted,
// scaled route partial (each warp reads and rewrites its own 16 B float4).
__global__ void grouped_down_epilogue_rank_kernel(float* __restrict__ y_partial,
                                                  const __half* __restrict__ svh_down,
                                                  const int* __restrict__ route_slot,
                                                  const float* __restrict__ route_weight,
                                                  const int* __restrict__ n_routes_dev) {
    const int n_routes = *n_routes_dev;
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int total = n_routes * 16;
    if (warp >= total) return;
    const int r = warp >> 4;
    const int ob = warp & 15;
    const int slot = route_slot[r];
    const float weight = route_weight[r];
    const int col = ob * 128 + lane * 4;
    float* row = y_partial + size_t(r) * 2048 + col;
    const float4 yv4 = *reinterpret_cast<const float4*>(row);
    float yv[4] = {yv4.x, yv4.y, yv4.z, yv4.w};
    q4cuda::fwht128_warp(yv, lane);
    float sw[4];
    q4cuda::load_half4_f4(svh_down + slot * 2048 + col, sw[0], sw[1], sw[2], sw[3]);
    *reinterpret_cast<float4*>(row) =
        make_float4(yv[0] * sw[0] * weight, yv[1] * sw[1] * weight,
                    yv[2] * sw[2] * weight, yv[3] * sw[3] * weight);
}

// P5L-4: orig-indexed, column-block down epilogue (phase B). Mirrors
// grouped_down_epilogue_rank_kernel arithmetic exactly (FWHT128 + per-block
// scale + router weight) on rows [0, n_all) with hot routes only (cold rows
// are skipped: their partials live in mapped host memory). `col_base` is the
// block's offset inside the 2048-wide down output; `row_stride` is the block
// width (kMoeLargeColBlock).
__global__ void grouped_down_epilogue_block_kernel(
    float* __restrict__ partial, const __half* __restrict__ svh_down,
    const int* __restrict__ orig_slot, const float* __restrict__ orig_weight,
    const uint8_t* __restrict__ is_host, int n_all, int col_base, int row_stride) {
    const int lane = threadIdx.x & 31;
    const int wid0 = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    const int nwarps = gridDim.x * kWarpsPerBlock;
    const int chunks = row_stride >> 7;
    const int total = n_all * chunks;
    for (int warp = wid0; warp < total; warp += nwarps) {
        const int orig = warp / chunks;
        if (is_host && is_host[orig]) continue;
        const int ch = warp - orig * chunks;
        const int col_local = ch * 128 + lane * 4;
        const int col = col_base + col_local;
        const int slot = orig_slot[orig];
        const float weight = orig_weight[orig];
        float* row = partial + size_t(orig) * size_t(row_stride) + col_local;
        const float4 yv4 = *reinterpret_cast<const float4*>(row);
        float yv[4] = {yv4.x, yv4.y, yv4.z, yv4.w};
        q4cuda::fwht128_warp(yv, lane);
        float sw[4];
        q4cuda::load_half4_f4(svh_down + size_t(slot) * 2048 + col, sw[0], sw[1], sw[2], sw[3]);
        *reinterpret_cast<float4*>(row) =
            make_float4(yv[0] * sw[0] * weight, yv[1] * sw[1] * weight,
                        yv[2] * sw[2] * weight, yv[3] * sw[3] * weight);
    }
}

// ---------------------------------------------------------------------------
// P1b/P5 diagnostic load-only and decode-only kernels (same grid/access as
// production grouped/T=1 paths) for probe APIs.
// ---------------------------------------------------------------------------
__global__ void t1_gate_up_loadonly_kernel(const uint32_t* __restrict__ gate_trellis,
                                           const uint32_t* __restrict__ up_trellis,
                                           const int* __restrict__ route_slot,
                                           int n_routes,
                                           uint32_t* __restrict__ sink) {
    const int wlocal = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wid = blockIdx.x * kWarpsPerBlock + wlocal;
    const int total = n_routes * 32 * kT1GateUpSplits;
    if (wid >= total) return;
    const int r = wid / (32 * kT1GateUpSplits);
    const int rem = wid % (32 * kT1GateUpSplits);
    const int b = rem / kT1GateUpSplits;
    const int split = rem % kT1GateUpSplits;
    const int slot = route_slot[r];
    const int a_begin = split * (128 / kT1GateUpSplits);
    const int a_end = a_begin + (128 / kT1GateUpSplits);
    const size_t tile0 = (size_t(slot) * 128 + a_begin) * 32 + b;
    const uint32_t* gptr = gate_trellis + tile0 * kExl3TileWords + lane;
    const uint32_t* uptr = up_trellis + tile0 * kExl3TileWords + lane;
    uint32_t g_cur = q4cuda::ld_global_cs_b32(gptr);
    uint32_t u_cur = q4cuda::ld_global_cs_b32(uptr);
    uint32_t acc = g_cur ^ u_cur;
    for (int a = a_begin; a < a_end; ++a) {
        if (a + 1 < a_end) {
            gptr += 32 * kExl3TileWords;
            uptr += 32 * kExl3TileWords;
            const uint32_t gn = q4cuda::ld_global_cs_b32(gptr);
            const uint32_t un = q4cuda::ld_global_cs_b32(uptr);
            acc ^= gn ^ un;
        }
    }
    if (lane == 0) sink[wid] = acc;
}

__global__ void t1_gate_up_decodeonly_kernel(const uint32_t* __restrict__ gate_trellis,
                                             const uint32_t* __restrict__ up_trellis,
                                             const int* __restrict__ route_slot,
                                             int n_routes,
                                             uint32_t* __restrict__ sink) {
    const int wlocal = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wid = blockIdx.x * kWarpsPerBlock + wlocal;
    const int total = n_routes * 32 * kT1GateUpSplits;
    if (wid >= total) return;
    const int r = wid / (32 * kT1GateUpSplits);
    const int rem = wid % (32 * kT1GateUpSplits);
    const int b = rem / kT1GateUpSplits;
    const int split = rem % kT1GateUpSplits;
    const int slot = route_slot[r];
    const int a_begin = split * (128 / kT1GateUpSplits);
    const int a_end = a_begin + (128 / kT1GateUpSplits);
    const size_t tile0 = (size_t(slot) * 128 + a_begin) * 32 + b;
    const uint32_t* gptr = gate_trellis + tile0 * kExl3TileWords + lane;
    const uint32_t* uptr = up_trellis + tile0 * kExl3TileWords + lane;
    uint32_t g_cur = q4cuda::ld_global_cs_b32(gptr);
    uint32_t u_cur = q4cuda::ld_global_cs_b32(uptr);
    float acc = 0.0f;
    for (int a = a_begin; a < a_end; ++a) {
        uint32_t g_next = 0u, u_next = 0u;
        if (a + 1 < a_end) {
            gptr += 32 * kExl3TileWords;
            uptr += 32 * kExl3TileWords;
            g_next = q4cuda::ld_global_cs_b32(gptr);
            u_next = q4cuda::ld_global_cs_b32(uptr);
        }
        uint32_t gh[4], uh[4];
        const uint32_t g_prev = __shfl_sync(0xFFFFFFFFu, g_cur, (lane + 31) & 31);
        q4cuda::decode_lane8_h2(g_cur, g_prev, gh);
#pragma unroll
        for (int k = 0; k < 4; ++k) acc += __half2float(__low2half(*reinterpret_cast<__half2*>(&gh[k])));
        const uint32_t u_prev = __shfl_sync(0xFFFFFFFFu, u_cur, (lane + 31) & 31);
        q4cuda::decode_lane8_h2(u_cur, u_prev, uh);
#pragma unroll
        for (int k = 0; k < 4; ++k) acc += __half2float(__low2half(*reinterpret_cast<__half2*>(&uh[k])));
        g_cur = g_next;
        u_cur = u_next;
    }
    if (lane == 0) {
        uint32_t bits;
        std::memcpy(&bits, &acc, 4);
        sink[wid] = bits;
    }
}

__global__ void t1_down_loadonly_kernel(const uint32_t* __restrict__ down_trellis,
                                        const int* __restrict__ route_slot,
                                        int n_routes,
                                        uint32_t* __restrict__ sink) {
    const int wlocal = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wid = blockIdx.x * kWarpsPerBlock + wlocal;
    const int total = n_routes * 128 * kT1DownSplits;
    if (wid >= total) return;
    const int r = wid / (128 * kT1DownSplits);
    const int rem = wid % (128 * kT1DownSplits);
    const int b = rem / kT1DownSplits;
    const int split = rem % kT1DownSplits;
    const int slot = route_slot[r];
    const int a_begin = split * (32 / kT1DownSplits);
    const int a_end = a_begin + (32 / kT1DownSplits);
    const size_t tile0 = (size_t(slot) * 32 + a_begin) * 128 + b;
    const uint32_t* dptr = down_trellis + tile0 * kExl3TileWords + lane;
    uint32_t cur = q4cuda::ld_global_cs_b32(dptr);
    uint32_t acc = cur;
    for (int a = a_begin; a < a_end; ++a) {
        if (a + 1 < a_end) {
            dptr += 128 * kExl3TileWords;
            const uint32_t next = q4cuda::ld_global_cs_b32(dptr);
            acc ^= next;
        }
    }
    if (lane == 0) sink[wid] = acc;
}

__global__ void t1_down_decodeonly_kernel(const uint32_t* __restrict__ down_trellis,
                                          const int* __restrict__ route_slot,
                                          int n_routes,
                                          uint32_t* __restrict__ sink) {
    const int wlocal = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wid = blockIdx.x * kWarpsPerBlock + wlocal;
    const int total = n_routes * 128 * kT1DownSplits;
    if (wid >= total) return;
    const int r = wid / (128 * kT1DownSplits);
    const int rem = wid % (128 * kT1DownSplits);
    const int b = rem / kT1DownSplits;
    const int split = rem % kT1DownSplits;
    const int slot = route_slot[r];
    const int a_begin = split * (32 / kT1DownSplits);
    const int a_end = a_begin + (32 / kT1DownSplits);
    const size_t tile0 = (size_t(slot) * 32 + a_begin) * 128 + b;
    const uint32_t* dptr = down_trellis + tile0 * kExl3TileWords + lane;
    uint32_t cur = q4cuda::ld_global_cs_b32(dptr);
    float acc = 0.0f;
    for (int a = a_begin; a < a_end; ++a) {
        uint32_t next = 0u;
        if (a + 1 < a_end) {
            dptr += 128 * kExl3TileWords;
            next = q4cuda::ld_global_cs_b32(dptr);
        }
        uint32_t h2[4];
        const uint32_t prev = __shfl_sync(0xFFFFFFFFu, cur, (lane + 31) & 31);
        q4cuda::decode_lane8_h2(cur, prev, h2);
#pragma unroll
        for (int k = 0; k < 4; ++k) acc += __half2float(__low2half(*reinterpret_cast<__half2*>(&h2[k])));
        cur = next;
    }
    if (lane == 0) {
        uint32_t bits;
        std::memcpy(&bits, &acc, 4);
        sink[wid] = bits;
    }
}

__global__ void grouped_gate_up_loadonly_kernel(const uint32_t* __restrict__ gate_trellis,
                                                const uint32_t* __restrict__ up_trellis,
                                                const int* __restrict__ group_slot,
                                                int n_groups,
                                                uint32_t* __restrict__ sink) {
    const int w = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = blockIdx.x;
    if (g >= n_groups) return;
    const int slot = group_slot[g];
    const int b = blockIdx.y * 4 + w;
    const size_t tile0 = (size_t(slot) * 128) * 32 + b;
    const uint32_t* gptr = gate_trellis + tile0 * kExl3TileWords + lane;
    const uint32_t* uptr = up_trellis + tile0 * kExl3TileWords + lane;
    uint32_t g_cur = q4cuda::ld_global_cs_b32(gptr);
    uint32_t u_cur = q4cuda::ld_global_cs_b32(uptr);
    uint32_t acc = g_cur ^ u_cur;
    for (int a = 0; a < 128; ++a) {
        if (a + 1 < 128) {
            gptr += 32 * kExl3TileWords;
            uptr += 32 * kExl3TileWords;
            const uint32_t gn = q4cuda::ld_global_cs_b32(gptr);
            const uint32_t un = q4cuda::ld_global_cs_b32(uptr);
            acc ^= gn ^ un;
        }
    }
    if (lane == 0) sink[size_t(g) * gridDim.y + blockIdx.y] = acc;
}

__global__ void grouped_gate_up_decodeonly_kernel(const uint32_t* __restrict__ gate_trellis,
                                                  const uint32_t* __restrict__ up_trellis,
                                                  const int* __restrict__ group_slot,
                                                  int n_groups,
                                                  uint32_t* __restrict__ sink) {
    const int w = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = blockIdx.x;
    if (g >= n_groups) return;
    const int slot = group_slot[g];
    const int b = blockIdx.y * 4 + w;
    const size_t tile0 = (size_t(slot) * 128) * 32 + b;
    const uint32_t* gptr = gate_trellis + tile0 * kExl3TileWords + lane;
    const uint32_t* uptr = up_trellis + tile0 * kExl3TileWords + lane;
    uint32_t g_cur = q4cuda::ld_global_cs_b32(gptr);
    uint32_t u_cur = q4cuda::ld_global_cs_b32(uptr);
    float acc = 0.0f;
    for (int a = 0; a < 128; ++a) {
        uint32_t g_next = 0u, u_next = 0u;
        if (a + 1 < 128) {
            gptr += 32 * kExl3TileWords;
            uptr += 32 * kExl3TileWords;
            g_next = q4cuda::ld_global_cs_b32(gptr);
            u_next = q4cuda::ld_global_cs_b32(uptr);
        }
        uint32_t gh[4], uh[4];
        const uint32_t g_prev = __shfl_sync(0xFFFFFFFFu, g_cur, (lane + 31) & 31);
        q4cuda::decode_lane8_h2(g_cur, g_prev, gh);
#pragma unroll
        for (int k = 0; k < 4; ++k) acc += __half2float(__low2half(*reinterpret_cast<__half2*>(&gh[k])));
        const uint32_t u_prev = __shfl_sync(0xFFFFFFFFu, u_cur, (lane + 31) & 31);
        q4cuda::decode_lane8_h2(u_cur, u_prev, uh);
#pragma unroll
        for (int k = 0; k < 4; ++k) acc += __half2float(__low2half(*reinterpret_cast<__half2*>(&uh[k])));
        g_cur = g_next;
        u_cur = u_next;
    }
    if (lane == 0) {
        uint32_t bits;
        std::memcpy(&bits, &acc, 4);
        sink[size_t(g) * gridDim.y + blockIdx.y] = bits;
    }
}

__global__ void grouped_down_loadonly_kernel(const uint32_t* __restrict__ down_trellis,
                                             const int* __restrict__ group_slot,
                                             int n_groups,
                                             uint32_t* __restrict__ sink) {
    const int w = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = blockIdx.x;
    if (g >= n_groups) return;
    const int slot = group_slot[g];
    const int b = blockIdx.y * 4 + w;
    const size_t tile0 = (size_t(slot) * 32) * 128 + b;
    const uint32_t* dptr = down_trellis + tile0 * kExl3TileWords + lane;
    uint32_t cur = q4cuda::ld_global_cs_b32(dptr);
    uint32_t acc = cur;
    for (int a = 0; a < 32; ++a) {
        if (a + 1 < 32) {
            dptr += 128 * kExl3TileWords;
            const uint32_t next = q4cuda::ld_global_cs_b32(dptr);
            acc ^= next;
        }
    }
    if (lane == 0) sink[size_t(g) * gridDim.y + blockIdx.y] = acc;
}

__global__ void grouped_down_decodeonly_kernel(const uint32_t* __restrict__ down_trellis,
                                               const int* __restrict__ group_slot,
                                               int n_groups,
                                               uint32_t* __restrict__ sink) {
    const int w = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = blockIdx.x;
    if (g >= n_groups) return;
    const int slot = group_slot[g];
    const int b = blockIdx.y * 4 + w;
    const size_t tile0 = (size_t(slot) * 32) * 128 + b;
    const uint32_t* dptr = down_trellis + tile0 * kExl3TileWords + lane;
    uint32_t cur = q4cuda::ld_global_cs_b32(dptr);
    float acc = 0.0f;
    for (int a = 0; a < 32; ++a) {
        uint32_t next = 0u;
        if (a + 1 < 32) {
            dptr += 128 * kExl3TileWords;
            next = q4cuda::ld_global_cs_b32(dptr);
        }
        uint32_t h2[4];
        const uint32_t prev = __shfl_sync(0xFFFFFFFFu, cur, (lane + 31) & 31);
        q4cuda::decode_lane8_h2(cur, prev, h2);
#pragma unroll
        for (int k = 0; k < 4; ++k) acc += __half2float(__low2half(*reinterpret_cast<__half2*>(&h2[k])));
        cur = next;
    }
    if (lane == 0) {
        uint32_t bits;
        std::memcpy(&bits, &acc, 4);
        sink[size_t(g) * gridDim.y + blockIdx.y] = bits;
    }
}

// ---------------------------------------------------------------------------
// Route combine kernels.
// ---------------------------------------------------------------------------
// W7B: cache-as-volatile 4-half load from mapped host memory -> FP32 float4.
__device__ __forceinline__ float4 ld_global_cv_f16x4_f32(const uint16_t* p) {
    uint2 raw;
    asm volatile("ld.global.cv.v2.u32 {%0,%1}, [%2];"
                 : "=r"(raw.x), "=r"(raw.y)
                 : "l"(p));
    const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__global__ void moe_combine_kernel(const float* __restrict__ partial_dev,
                                   const float* __restrict__ partial_host,
                                   const uint8_t* __restrict__ is_host,
                                   int T, int of16,
                                   float* __restrict__ out) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= 2048) return;
    const int t = blockIdx.y;
    const uint16_t* ph16 = reinterpret_cast<const uint16_t*>(partial_host);
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int r = t * 8 + k;
        if (is_host[r]) {
            if (of16)
                sum += __half2float(__ushort_as_half(ph16[size_t(r) * 4096 + col]));
            else
                sum += partial_host[size_t(r) * 2048 + col];
        } else {
            sum += partial_dev[size_t(r) * 2048 + col];
        }
    }
    out[size_t(t) * 2048 + col] = sum;
}

// P5B-2C split cold wait: one single thread polls the mapped-pinned doorbell
// completion counter on the current generation's ring slot. Skipped entirely
// when n_cold == 0 (zero PCIe traffic). The stream-ordered combine kernel
// below runs only after this kernel retires, giving full GPU visibility with
// 1 PCIe poll instead of 4096.
__global__ void __launch_bounds__(1) moe_wait_cold_kernel(
    ColdDoorbell* __restrict__ doorbell, const int32_t* __restrict__ n_cold_dev,
    int mode) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    if (n_cold_dev == nullptr) return;
    const int n_cold = *n_cold_dev;
    if (n_cold <= 0 || doorbell == nullptr) return;
    // kColdModeFp16 uses one task per cold entry/task-group: n_tasks == n_cold.
    // kColdModeFp16Split expands each entry into kColdSplitSubTasks subtasks.
    const int mode0 = mode & kColdModeBaseMask;
    const uint32_t n_tasks = (mode0 == kColdModeInt8VnniSplit ||
                              mode0 == kColdModeFp16Split)
                                 ? uint32_t(n_cold * kColdSplitSubTasks)
                                 : uint32_t(n_cold);
    const uint32_t seq = ld_acquire_sys_u32(&doorbell->ring_seq);
    const ColdSlot* slot = &doorbell->slots[seq & kColdRingMask];
    while (ld_acquire_sys_u32(&slot->done_tasks) < n_tasks) __nanosleep(64);
    __threadfence_system();
}

// P5B-2C combine + shared-expert add (no doorbell polling): one warp per
// block, 16 blocks/token x T -> 128 blocks at T=8 and 16 at T=1. Cold
// partials are read with volatile/strong .cv vector loads from mapped host.
__global__ void __launch_bounds__(32) moe_combine_add_kernel(
    const float* __restrict__ partial_dev, const float* __restrict__ partial_host,
    const uint8_t* __restrict__ is_host, const float* __restrict__ sh_gated,
    int T, int of16, const int* __restrict__ of16_dev, float* __restrict__ out) {
    if (of16_dev != nullptr) of16 = *of16_dev;
    const int col4 = blockIdx.x * 32 + threadIdx.x;  // 0..511
    const int t = blockIdx.y;
    if (col4 >= 512 || t >= T) return;
    const uint64_t hmask = *reinterpret_cast<const uint64_t*>(is_host + t * 8);
    const size_t c4 = size_t(col4) * 4;
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const size_t off = size_t(t * 8 + k) * 2048 + c4;
        float4 v;
        // is_host[t*8+k] is a byte per route (0=hot GPU partial, 1=cold host
        // partial). Loading 8 bytes as one uint64_t packs route k in byte k,
        // i.e. bits [8k, 8k+7]; test byte k, not bit k.
        if ((hmask >> (8 * k)) & 0xFFull)
            v = of16 ? ld_global_cv_f16x4_f32(
                           reinterpret_cast<const uint16_t*>(partial_host) +
                           size_t(t * 8 + k) * 4096 + c4)
                     : q4cuda::ld_global_cv_v4_f32(partial_host + off);
        else
            v = *reinterpret_cast<const float4*>(partial_dev + off);
        sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
    }
    const float4 shv = *reinterpret_cast<const float4*>(sh_gated + size_t(t) * 2048 + c4);
    const float4 ov = make_float4(sum.x + shv.x, sum.y + shv.y, sum.z + shv.z,
                                  sum.w + shv.w);
    *reinterpret_cast<float4*>(out + size_t(t) * 2048 + c4) = ov;
}

// P5J: prefill combine with rank-indexed hot partials (orig_to_rank maps the
// original route id t*8+k to its compact hot rank; cold routes still read
// partial_host[orig]). Same per-token slot order (k=0..7, then + sh_gated).
__global__ void __launch_bounds__(32) moe_combine_add_map_kernel(
    const float* __restrict__ partial_dev, const float* __restrict__ partial_host,
    const uint8_t* __restrict__ is_host, const int32_t* __restrict__ orig_to_rank,
    const float* __restrict__ sh_gated, int T, int of16, float* __restrict__ out) {
    const int col4 = blockIdx.x * 32 + threadIdx.x;
    const int t = blockIdx.y;
    if (col4 >= 512 || t >= T) return;
    const uint64_t hmask = *reinterpret_cast<const uint64_t*>(is_host + t * 8);
    const size_t c4 = size_t(col4) * 4;
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int orig = t * 8 + k;
        const size_t off = size_t(orig) * 2048 + c4;
        float4 v;
        if ((hmask >> (8 * k)) & 0xFFull) {
            v = of16 ? ld_global_cv_f16x4_f32(
                           reinterpret_cast<const uint16_t*>(partial_host) +
                           size_t(orig) * 4096 + c4)
                     : q4cuda::ld_global_cv_v4_f32(partial_host + off);
        } else {
            const int rank = orig_to_rank[orig];
            v = *reinterpret_cast<const float4*>(partial_dev + size_t(rank) * 2048 + c4);
        }
        sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
    }
    const float4 shv = *reinterpret_cast<const float4*>(sh_gated + size_t(t) * 2048 + c4);
    *reinterpret_cast<float4*>(out + size_t(t) * 2048 + c4) =
        make_float4(sum.x + shv.x, sum.y + shv.y, sum.z + shv.z, sum.w + shv.w);
}

// P5B-2D: T=1 single-launch fused cold wait + combine + shared add (removes
// the extra wait-kernel launch gap on the T=1 decode graph, +0.14 ms/tok in
// P5B-2C). Thread 0 polls the mapped-pinned doorbell once; the single 512
// thread block then sums the 8 route partials for all 512 float4 columns with
// the same route order and cv global loads as moe_combine_add_kernel.
__global__ void __launch_bounds__(512) moe_combine_add_wait_t1_kernel(
    const float* __restrict__ partial_dev, const float* __restrict__ partial_host,
    const uint8_t* __restrict__ is_host, const float* __restrict__ sh_gated,
    ColdDoorbell* __restrict__ doorbell, const int32_t* __restrict__ n_cold_dev, int mode,
    int of16, const int* __restrict__ of16_dev, float* __restrict__ out) {
    if (of16_dev != nullptr) of16 = *of16_dev;
    if (threadIdx.x == 0) {
        const int n_cold = *n_cold_dev;
        if (n_cold > 0 && doorbell != nullptr) {
            // kColdModeFp16 uses one task per cold entry/task-group: n_cold.
            // kColdModeFp16Split expands each entry into kColdSplitSubTasks subtasks.
            const int mode0 = mode & kColdModeBaseMask;
            const uint32_t n_tasks = (mode0 == kColdModeInt8VnniSplit ||
                                      mode0 == kColdModeFp16Split)
                                         ? uint32_t(n_cold * kColdSplitSubTasks)
                                         : uint32_t(n_cold);
            const uint32_t seq = ld_acquire_sys_u32(&doorbell->ring_seq);
            const ColdSlot* slot = &doorbell->slots[seq & kColdRingMask];
            while (ld_acquire_sys_u32(&slot->done_tasks) < n_tasks) __nanosleep(64);
            __threadfence_system();
        }
    }
    __syncthreads();
    const int col4 = threadIdx.x;  // 0..511
    const uint64_t hmask = *reinterpret_cast<const uint64_t*>(is_host);
    const size_t c4 = size_t(col4) * 4;
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const size_t off = size_t(k) * 2048 + c4;
        float4 v;
        if ((hmask >> (8 * k)) & 0xFFull)
            v = of16 ? ld_global_cv_f16x4_f32(
                           reinterpret_cast<const uint16_t*>(partial_host) +
                           size_t(k) * 4096 + c4)
                     : q4cuda::ld_global_cv_v4_f32(partial_host + off);
        else
            v = *reinterpret_cast<const float4*>(partial_dev + off);
        sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
    }
    const float4 shv = *reinterpret_cast<const float4*>(sh_gated + c4);
    *reinterpret_cast<float4*>(out + c4) =
        make_float4(sum.x + shv.x, sum.y + shv.y, sum.z + shv.z, sum.w + shv.w);
}

// ---------------------------------------------------------------------------
// Validation kernels.
// ---------------------------------------------------------------------------
__global__ void test_mul1_codebook_kernel(uint16_t* out_bits) {
    for (uint32_t s = blockIdx.x * blockDim.x + threadIdx.x; s < 65536u;
         s += gridDim.x * blockDim.x) {
        const __half v = q4cuda::mul1_decode_half(s);
        uint16_t bits;
        std::memcpy(&bits, &v, 2);
        out_bits[s] = bits;
    }
}

__global__ void decode_w_hat_kernel(const uint32_t* __restrict__ trellis, int I, int O,
                                    float* __restrict__ what_T) {
    const int TI = I / 16, TO = O / 16;
    const int tile = blockIdx.x;
    if (tile >= TI * TO) return;
    const int lane = threadIdx.x & 31;
    const int a = tile / TO;
    const int b = tile % TO;
    const uint32_t* base = trellis + size_t(tile) * 32;
    const uint32_t cur = base[lane];
    const uint32_t prev = base[(lane + 31) & 31];
    __half h[8];
    q4cuda::decode_lane8_half(cur, prev, h);
    const int r0 = 16 * a + 2 * (lane & 3);
    const int c0 = 16 * b + (lane >> 2);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int r = r0 + (j & 1) + ((j & 2) ? 8 : 0);
        const int c = c0 + ((j & 4) ? 8 : 0);
        what_T[size_t(c) * I + r] = __half2float(h[j]);
    }
}

int div_up(int a, int b) { return (a + b - 1) / b; }

}  // namespace

bool gpu_moe_init(GpuMoeContext& ctx, const Layer0Model& model,
                  const std::vector<int>& expert_ids, cudaStream_t stream,
                  std::string& err) {
    try {
        ctx.w.n_experts = int(expert_ids.size());
        ctx.w.expert_ids = expert_ids;
        const int ne = int(expert_ids.size());
        const size_t tpj = size_t(kWordsPerProjExpert);
        Q4_CUDA_TRY(cudaMalloc(&ctx.w.gate_trellis, size_t(ne) * tpj * sizeof(uint32_t)));
        Q4_CUDA_TRY(cudaMalloc(&ctx.w.up_trellis, size_t(ne) * tpj * sizeof(uint32_t)));
        Q4_CUDA_TRY(cudaMalloc(&ctx.w.down_trellis, size_t(ne) * tpj * sizeof(uint32_t)));
        Q4_CUDA_TRY(cudaMalloc(&ctx.w.gate_suh, size_t(ne) * 2048 * sizeof(__half)));
        Q4_CUDA_TRY(cudaMalloc(&ctx.w.gate_svh, size_t(ne) * 512 * sizeof(__half)));
        Q4_CUDA_TRY(cudaMalloc(&ctx.w.up_suh, size_t(ne) * 2048 * sizeof(__half)));
        Q4_CUDA_TRY(cudaMalloc(&ctx.w.up_svh, size_t(ne) * 512 * sizeof(__half)));
        Q4_CUDA_TRY(cudaMalloc(&ctx.w.down_suh, size_t(ne) * 512 * sizeof(__half)));
        Q4_CUDA_TRY(cudaMalloc(&ctx.w.down_svh, size_t(ne) * 2048 * sizeof(__half)));
        for (int s = 0; s < ne; ++s) {
            const int e = expert_ids[s];
            const auto& ex = model.experts[e];
            auto cp_trellis = [&](const Exl3MatrixHost& m, uint32_t* dst) {
                Q4_CUDA_TRY(cudaMemcpyAsync(reinterpret_cast<uint8_t*>(dst) + size_t(s) * 524288,
                                            reinterpret_cast<const uint8_t*>(m.trellis), 524288,
                                            cudaMemcpyHostToDevice, stream));
            };
            cp_trellis(ex.gate, ctx.w.gate_trellis);
            cp_trellis(ex.up, ctx.w.up_trellis);
            cp_trellis(ex.down, ctx.w.down_trellis);
            Q4_CUDA_TRY(cudaMemcpyAsync(ctx.w.gate_suh + size_t(s) * 2048, ex.gate.suh, 4096,
                                        cudaMemcpyHostToDevice, stream));
            Q4_CUDA_TRY(cudaMemcpyAsync(ctx.w.gate_svh + size_t(s) * 512, ex.gate.svh, 1024,
                                        cudaMemcpyHostToDevice, stream));
            Q4_CUDA_TRY(cudaMemcpyAsync(ctx.w.up_suh + size_t(s) * 2048, ex.up.suh, 4096,
                                        cudaMemcpyHostToDevice, stream));
            Q4_CUDA_TRY(cudaMemcpyAsync(ctx.w.up_svh + size_t(s) * 512, ex.up.svh, 1024,
                                        cudaMemcpyHostToDevice, stream));
            Q4_CUDA_TRY(cudaMemcpyAsync(ctx.w.down_suh + size_t(s) * 512, ex.down.suh, 1024,
                                        cudaMemcpyHostToDevice, stream));
            Q4_CUDA_TRY(cudaMemcpyAsync(ctx.w.down_svh + size_t(s) * 2048, ex.down.svh, 4096,
                                        cudaMemcpyHostToDevice, stream));
        }
        if (!gpu_moe_workspace_init(ctx, stream, err)) return false;
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        return false;
    }
}

bool gpu_moe_workspace_init(GpuMoeContext& ctx, cudaStream_t stream, std::string& err) {
    (void)stream;
    try {
        if (ctx.ws) return true;
        auto* ws = new GpuMoeWorkspace();
        ctx.ws = ws;
        auto alloc = [](auto** p, size_t bytes) {
            Q4_CUDA_TRY(cudaMalloc(p, bytes));
            Q4_CUDA_TRY(cudaMemset(*p, 0, bytes));
        };
        alloc(&ws->xrot_gate, size_t(kMoeMaxRoutes) * 2048 * sizeof(float));
        alloc(&ws->xrot_up, size_t(kMoeMaxRoutes) * 2048 * sizeof(float));
        alloc(&ws->xrot_down, size_t(kMoeMaxRoutes) * 512 * sizeof(float));
        const size_t hr = size_t(kMoeMaxRoutes + 1);
        alloc(&ws->hilo_gate, hr * kHiLoGateWords * sizeof(uint32_t));
        alloc(&ws->hilo_up, hr * kHiLoGateWords * sizeof(uint32_t));
        alloc(&ws->hilo_down, hr * kHiLoDownWords * sizeof(uint32_t));
        alloc(&ws->y_gate_h, size_t(kMoeMaxRoutes) * 512 * sizeof(float));
        alloc(&ws->y_up_h, size_t(kMoeMaxRoutes) * 512 * sizeof(float));
        alloc(&ws->y_down_h, size_t(kMoeMaxRoutes) * 2048 * sizeof(float));
        alloc(&ws->pg_splits, size_t(kMoeMaxRoutes) * kT1GateUpSplits * 512 * sizeof(float));
        alloc(&ws->pu_splits, size_t(kMoeMaxRoutes) * kT1GateUpSplits * 512 * sizeof(float));
        alloc(&ws->pd_splits, (size_t(kMoeMaxRoutes) * kT1DownSplits * 2048 + 512) * sizeof(float));
        // P5J: decode partial_dev is only 128 routes (1 MiB); prefill scratch
        // is bound from the engine shared arena (no prefill-only alloc here).
        alloc(&ws->partial_dev, size_t(kMoeMaxRoutes) * 2048 * sizeof(float));
        alloc(&ws->route_token, size_t(kMoePrefillMaxRoutes) * sizeof(int));
        alloc(&ws->route_slot, size_t(kMoePrefillMaxRoutes) * sizeof(int));
        alloc(&ws->route_orig, size_t(kMoePrefillMaxRoutes) * sizeof(int));
        alloc(&ws->route_weight, size_t(kMoePrefillMaxRoutes) * sizeof(float));
        alloc(&ws->group_slot, size_t(kMoePrefillMaxRoutes) * sizeof(int));
        alloc(&ws->group_offset, size_t(kMoePrefillMaxRoutes + 1) * sizeof(int));
        alloc(&ws->group_routes, size_t(kMoePrefillMaxRoutes) * sizeof(int));
        {
            constexpr size_t kMaskCap =
                kColdMaxEntries > kMoeLargeMaxRoutes ? size_t(kColdMaxEntries)
                                                     : size_t(kMoeLargeMaxRoutes);
            alloc(&ws->host_mask, kMaskCap);
            alloc(&ws->zero_mask, kMaskCap);
        }
        alloc(&ws->n_routes, sizeof(int));
        alloc(&ws->n_groups, sizeof(int));
        alloc(&ws->n_cold, sizeof(int));
        alloc(&ws->cold_job_expert, size_t(kMoePrefillMaxRoutes) * sizeof(int32_t));
        alloc(&ws->cold_job_token, size_t(kMoePrefillMaxRoutes) * sizeof(int32_t));
        alloc(&ws->cold_job_orig, size_t(kMoePrefillMaxRoutes) * sizeof(int32_t));
        alloc(&ws->cold_job_weight_bits, size_t(kMoePrefillMaxRoutes) * sizeof(uint32_t));
        alloc(&ws->moe_stats, size_t(Qwen4Config::kLayers) * 3 * sizeof(uint32_t));
        alloc(&ws->expert_freq, size_t(Qwen4Config::kLayers) * 256 * sizeof(uint64_t));
        alloc(&ws->prefill_release_cnt, sizeof(int));
        {
            constexpr size_t kRankCap =
                kColdMaxEntries > kMoeLargeMaxRoutes ? size_t(kColdMaxEntries)
                                                     : size_t(kMoeLargeMaxRoutes);
            alloc(&ws->orig_to_rank, kRankCap * sizeof(int32_t));
        }
        alloc(&ws->pass_plan, sizeof(MoePassPlan));
        alloc(&ws->orig_slot, size_t(kMoeLargeMaxRoutes) * sizeof(int32_t));
        alloc(&ws->orig_weight, size_t(kMoeLargeMaxRoutes) * sizeof(float));
        alloc(&ws->dn_group_slot, size_t(kMoeLargeMaxGroups) * sizeof(int32_t));
        alloc(&ws->dn_group_offset, size_t(kMoeLargeMaxGroups + 1) * sizeof(int32_t));
        alloc(&ws->dn_group_routes, size_t(kMoeLargeMaxRoutes) * sizeof(int32_t));
        alloc(&ws->n_down_groups, sizeof(int32_t));
        alloc(&ws->plan_entry_expert, size_t(kColdMaxEntries) * sizeof(int32_t));
        alloc(&ws->plan_entry_token, size_t(kColdMaxEntries) * sizeof(int32_t));
        alloc(&ws->plan_entry_orig, size_t(kColdMaxEntries) * sizeof(int32_t));
        alloc(&ws->plan_entry_wbits, size_t(kColdMaxEntries) * sizeof(uint32_t));
        alloc(&ws->plan_task_off, size_t(kColdMaxTasks + 1) * sizeof(int32_t));
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        return false;
    }
}

void gpu_moe_workspace_free(GpuMoeContext& ctx) {
    auto cf = [](auto*& p) {
        if (p) {
            cudaFree(p);
            p = nullptr;
        }
    };
    if (ctx.ws) {
        auto* ws = ctx.ws;
        if (!ws->overlay_owned) {
            cf(ws->xrot_gate); cf(ws->xrot_up); cf(ws->xrot_down);
            cf(ws->hilo_gate); cf(ws->hilo_up); cf(ws->hilo_down);
            cf(ws->y_gate_h); cf(ws->y_up_h); cf(ws->y_down_h);
            cf(ws->pg_splits); cf(ws->pu_splits); cf(ws->pd_splits);
            cf(ws->partial_dev);
        } else {
            ws->xrot_gate = ws->xrot_up = ws->xrot_down = nullptr;
            ws->hilo_gate = ws->hilo_up = ws->hilo_down = nullptr;
            ws->y_gate_h = ws->y_up_h = ws->y_down_h = nullptr;
            ws->pg_splits = ws->pu_splits = ws->pd_splits = nullptr;
            ws->partial_dev = nullptr;
        }
        cf(ws->route_token); cf(ws->route_slot); cf(ws->route_orig); cf(ws->route_weight);
        cf(ws->group_slot); cf(ws->group_offset); cf(ws->group_routes);
        cf(ws->host_mask); cf(ws->zero_mask);
        cf(ws->n_routes); cf(ws->n_groups); cf(ws->n_cold);
        cf(ws->cold_job_expert); cf(ws->cold_job_token); cf(ws->cold_job_orig);
        cf(ws->cold_job_weight_bits);
        cf(ws->moe_stats); cf(ws->expert_freq); cf(ws->prefill_release_cnt);
        cf(ws->orig_to_rank);
        cf(ws->pass_plan);
        cf(ws->orig_slot);
        cf(ws->orig_weight);
        cf(ws->dn_group_slot);
        cf(ws->dn_group_offset);
        cf(ws->dn_group_routes);
        cf(ws->n_down_groups);
        cf(ws->plan_entry_expert);
        cf(ws->plan_entry_token);
        cf(ws->plan_entry_orig);
        cf(ws->plan_entry_wbits);
        cf(ws->plan_task_off);
        delete ws;
        ctx.ws = nullptr;
    }
}

void gpu_moe_free(GpuMoeContext& ctx) {
    auto cf = [](auto*& p) {
        if (p) {
            cudaFree(p);
            p = nullptr;
        }
    };
    cf(ctx.w.gate_trellis); cf(ctx.w.up_trellis); cf(ctx.w.down_trellis);
    cf(ctx.w.gate_suh); cf(ctx.w.gate_svh); cf(ctx.w.up_suh); cf(ctx.w.up_svh);
    cf(ctx.w.down_suh); cf(ctx.w.down_svh);
    if (ctx.ws) {
        auto* ws = ctx.ws;
        if (!ws->overlay_owned) {
            cf(ws->xrot_gate); cf(ws->xrot_up); cf(ws->xrot_down);
            cf(ws->hilo_gate); cf(ws->hilo_up); cf(ws->hilo_down);
            cf(ws->y_gate_h); cf(ws->y_up_h); cf(ws->y_down_h);
            cf(ws->pg_splits); cf(ws->pu_splits); cf(ws->pd_splits);
            cf(ws->partial_dev);
        } else {
            ws->xrot_gate = ws->xrot_up = ws->xrot_down = nullptr;
            ws->hilo_gate = ws->hilo_up = ws->hilo_down = nullptr;
            ws->y_gate_h = ws->y_up_h = ws->y_down_h = nullptr;
            ws->pg_splits = ws->pu_splits = ws->pd_splits = nullptr;
            ws->partial_dev = nullptr;
        }
        cf(ws->route_token); cf(ws->route_slot); cf(ws->route_orig); cf(ws->route_weight);
        cf(ws->group_slot); cf(ws->group_offset); cf(ws->group_routes);
        cf(ws->host_mask); cf(ws->zero_mask);
        cf(ws->n_routes); cf(ws->n_groups); cf(ws->n_cold);
        cf(ws->cold_job_expert); cf(ws->cold_job_token); cf(ws->cold_job_orig);
        cf(ws->cold_job_weight_bits);
        cf(ws->moe_stats); cf(ws->expert_freq); cf(ws->orig_to_rank);
        cf(ws->pass_plan);
        cf(ws->orig_slot);
        cf(ws->orig_weight);
        cf(ws->dn_group_slot);
        cf(ws->dn_group_offset);
        cf(ws->dn_group_routes);
        cf(ws->n_down_groups);
        cf(ws->plan_entry_expert);
        cf(ws->plan_entry_token);
        cf(ws->plan_entry_orig);
        cf(ws->plan_entry_wbits);
        cf(ws->plan_task_off);
        delete ws;
        ctx.ws = nullptr;
    }
}

void gpu_moe_upload_schedule(GpuMoeContext& ctx, const MoeSchedule& s, cudaStream_t stream) {
    auto* ws = ctx.ws;
    const int nr = s.n_routes;
    Q4_CUDA_TRY(cudaMemcpyAsync(ws->route_token, s.route_token.data(), size_t(nr) * sizeof(int),
                                cudaMemcpyHostToDevice, stream));
    Q4_CUDA_TRY(cudaMemcpyAsync(ws->route_slot, s.route_slot.data(), size_t(nr) * sizeof(int),
                                cudaMemcpyHostToDevice, stream));
    Q4_CUDA_TRY(cudaMemcpyAsync(ws->route_orig, s.route_orig_id.data(), size_t(nr) * sizeof(int),
                                cudaMemcpyHostToDevice, stream));
    Q4_CUDA_TRY(cudaMemcpyAsync(ws->route_weight, s.route_weight.data(), size_t(nr) * sizeof(float),
                                cudaMemcpyHostToDevice, stream));
    const int ng = s.grouped ? s.n_groups : 0;
    if (ng > 0) {
        Q4_CUDA_TRY(cudaMemcpyAsync(ws->group_slot, s.group_slot.data(), size_t(ng) * sizeof(int),
                                    cudaMemcpyHostToDevice, stream));
        Q4_CUDA_TRY(cudaMemcpyAsync(ws->group_offset, s.group_offset.data(),
                                    size_t(ng + 1) * sizeof(int), cudaMemcpyHostToDevice, stream));
        Q4_CUDA_TRY(cudaMemcpyAsync(ws->group_routes, s.group_routes.data(), size_t(nr) * sizeof(int),
                                    cudaMemcpyHostToDevice, stream));
    }
    const int n_cold_val = 0;
    Q4_CUDA_TRY(cudaMemcpyAsync(ws->n_routes, &nr, sizeof(int), cudaMemcpyHostToDevice, stream));
    Q4_CUDA_TRY(cudaMemcpyAsync(ws->n_groups, &ng, sizeof(int), cudaMemcpyHostToDevice, stream));
    Q4_CUDA_TRY(cudaMemcpyAsync(ws->n_cold, &n_cold_val, sizeof(int), cudaMemcpyHostToDevice, stream));
}

void gpu_moe_upload_host_mask(GpuMoeContext& ctx, const std::vector<uint8_t>& mask,
                              cudaStream_t stream) {
    Q4_CUDA_TRY(cudaMemcpyAsync(ctx.ws->host_mask, mask.data(), mask.size(),
                                cudaMemcpyHostToDevice, stream));
}

namespace {

template <typename KernelFn>
int resident_block_cap(KernelFn kernel, int& cached) {
    if (cached <= 0) {
        int occ = 0, sms = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kernel, 128, 0);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
        cached = (occ > 0 ? occ : 1) * (sms > 0 ? sms : 1);
    }
    return cached;
}

void launch_grouped_gate_up(const GpuMoeContext& ctx, int T, cudaStream_t stream) {
    auto* ws = ctx.ws;
    if (T <= 8) {
        static int res = 0;
        const int blocks = resident_block_cap(grouped_gate_up_mma_kernel<false>, res);
        grouped_gate_up_mma_kernel<false><<<blocks, 128, 0, stream>>>(
            ctx.w.gate_trellis, ctx.w.up_trellis, ws->hilo_gate, ws->hilo_up,
            ws->group_slot, ws->group_offset, ws->group_routes, ws->n_groups,
            ws->y_gate_h, ws->y_up_h, kMoeZeroRow);
    } else {
        static int res = 0;
        const int blocks = resident_block_cap(grouped_gate_up_mma_kernel<true>, res);
        grouped_gate_up_mma_kernel<true><<<blocks, 128, 0, stream>>>(
            ctx.w.gate_trellis, ctx.w.up_trellis, ws->hilo_gate, ws->hilo_up,
            ws->group_slot, ws->group_offset, ws->group_routes, ws->n_groups,
            ws->y_gate_h, ws->y_up_h, kMoeZeroRow);
    }
}

void launch_grouped_down(const GpuMoeContext& ctx, int T, cudaStream_t stream) {
    auto* ws = ctx.ws;
    if (T <= 8) {
        static int res = 0;
        const int blocks = resident_block_cap(grouped_down_mma_kernel<false>, res);
        grouped_down_mma_kernel<false><<<blocks, 128, 0, stream>>>(
            ctx.w.down_trellis, ws->hilo_down, ws->group_slot, ws->group_offset,
            ws->group_routes, ws->n_groups, ws->y_down_h, kMoeZeroRow);
    } else {
        static int res = 0;
        const int blocks = resident_block_cap(grouped_down_mma_kernel<true>, res);
        grouped_down_mma_kernel<true><<<blocks, 128, 0, stream>>>(
            ctx.w.down_trellis, ws->hilo_down, ws->group_slot, ws->group_offset,
            ws->group_routes, ws->n_groups, ws->y_down_h, kMoeZeroRow);
    }
}

}  // namespace

void gpu_moe_zero_decode_sentinels(GpuMoeContext& ctx, cudaStream_t stream) {
    auto* ws = ctx.ws;
    if (!ws || !ws->hilo_gate || !ws->hilo_up || !ws->hilo_down) return;
    Q4_CUDA_TRY(cudaMemsetAsync(ws->hilo_gate + size_t(kMoeZeroRow) * kHiLoGateWords, 0,
                                size_t(kHiLoGateWords) * sizeof(uint32_t), stream));
    Q4_CUDA_TRY(cudaMemsetAsync(ws->hilo_up + size_t(kMoeZeroRow) * kHiLoGateWords, 0,
                                size_t(kHiLoGateWords) * sizeof(uint32_t), stream));
    Q4_CUDA_TRY(cudaMemsetAsync(ws->hilo_down + size_t(kMoeZeroRow) * kHiLoDownWords, 0,
                                size_t(kHiLoDownWords) * sizeof(uint32_t), stream));
}

void gpu_moe_launch_compute_dev(GpuMoeContext& ctx, const float* x_dev, int T,
                               cudaStream_t stream) {
    auto* ws = ctx.ws;
    const int max_routes = T * 8;
    const int rot_blocks = div_up(max_routes * 16, kWarpsPerBlock);
    subprof_begin("moe.rotate", stream);
    if (T == 1) {
        rotate_inputs_f32_kernel<<<rot_blocks, 128, 0, stream>>>(
            x_dev, ctx.w.gate_suh, ctx.w.up_suh, ws->route_slot, ws->route_token,
            ws->n_routes, ws->xrot_gate, ws->xrot_up);
    } else {
        rotate_inputs_hilo_kernel<<<rot_blocks, 128, 0, stream>>>(
            x_dev, ctx.w.gate_suh, ctx.w.up_suh, ws->route_slot, ws->route_token,
            ws->n_routes, ws->hilo_gate, ws->hilo_up);
    }
    subprof_end("moe.rotate", stream);
    if (T == 1) {
        const int gu_blocks = div_up(max_routes * 32 * kT1GateUpSplits, kWarpsPerBlock);
        subprof_begin("moe.t1_gate_up", stream);
        t1_gate_up_gemv_kernel<<<gu_blocks, 128, 0, stream>>>(
            ctx.w.gate_trellis, ctx.w.up_trellis, ws->route_slot, ws->n_routes,
            ws->xrot_gate, ws->xrot_up, ws->pg_splits, ws->pu_splits);
        subprof_end("moe.t1_gate_up", stream);
        subprof_begin("moe.t1_gu_epi", stream);
        t1_gate_up_epilogue_kernel<<<max_routes, 128, 0, stream>>>(
            ws->pg_splits, ws->pu_splits, ctx.w.gate_svh, ctx.w.up_svh, ctx.w.down_suh,
            ws->route_slot, ws->n_routes, ws->xrot_down);
        subprof_end("moe.t1_gu_epi", stream);
        const int d_blocks = div_up(max_routes * 128 * kT1DownSplits, kWarpsPerBlock);
        subprof_begin("moe.t1_down", stream);
        t1_down_gemv_kernel<<<d_blocks, 128, 0, stream>>>(
            ctx.w.down_trellis, ws->route_slot, ws->n_routes, ws->xrot_down, ws->pd_splits);
        subprof_end("moe.t1_down", stream);
        subprof_begin("moe.t1_down_epi", stream);
        t1_down_epilogue_kernel<<<max_routes * 4, 128, 0, stream>>>(
            ws->pd_splits, ctx.w.down_svh, ws->route_slot, ws->route_weight, ws->route_orig,
            ws->n_routes, ws->partial_dev);
        subprof_end("moe.t1_down_epi", stream);
    } else {
        subprof_begin("moe.gate_up", stream);
        launch_grouped_gate_up(ctx, T, stream);
        subprof_end("moe.gate_up", stream);
        subprof_begin("moe.gate_up_epi", stream);
        grouped_gate_up_epilogue_hilo_kernel<<<max_routes, 128, 0, stream>>>(
            ws->y_gate_h, ws->y_up_h, ctx.w.gate_svh, ctx.w.up_svh, ctx.w.down_suh,
            ws->route_slot, ws->n_routes, ws->hilo_down);
        subprof_end("moe.gate_up_epi", stream);
        subprof_begin("moe.down", stream);
        launch_grouped_down(ctx, T, stream);
        subprof_end("moe.down", stream);
        subprof_begin("moe.down_epi", stream);
        grouped_down_epilogue_kernel<<<max_routes * 4, 128, 0, stream>>>(
            ws->y_down_h, ctx.w.down_svh, ws->route_slot, ws->route_weight, ws->route_orig,
            ws->n_routes, ws->partial_dev);
        subprof_end("moe.down_epi", stream);
    }
}

void gpu_moe_launch_compute(GpuMoeContext& ctx, const MoeSchedule& sched,
                            const float* x_dev, cudaStream_t stream) {
    if (sched.n_routes <= 0) return;
    gpu_moe_launch_compute_dev(ctx, x_dev, sched.T, stream);
}

// Diagnostic probe: one pipeline stage in full / load-only / decode-only.
// stage: 0=rotate, 1=gate_up, 2=gate_up_epilogue, 3=down, 4=down_epilogue.
void gpu_moe_probe_launch(GpuMoeContext& ctx, const MoeSchedule& sched, const float* x_dev,
                          int stage, int variant, cudaStream_t stream) {
    auto* ws = ctx.ws;
    const int nr = sched.n_routes;
    if (nr <= 0) return;
    const int T = sched.T;
    const int max_routes = T * 8;
    uint32_t* sink = reinterpret_cast<uint32_t*>(ws->partial_dev);
    if (stage == 0) {
        const int rot_blocks = div_up(nr * 16, kWarpsPerBlock);
        if (T == 1) {
            rotate_inputs_f32_kernel<<<rot_blocks, 128, 0, stream>>>(
                x_dev, ctx.w.gate_suh, ctx.w.up_suh, ws->route_slot, ws->route_token,
                ws->n_routes, ws->xrot_gate, ws->xrot_up);
        } else {
            rotate_inputs_hilo_kernel<<<rot_blocks, 128, 0, stream>>>(
                x_dev, ctx.w.gate_suh, ctx.w.up_suh, ws->route_slot, ws->route_token,
                ws->n_routes, ws->hilo_gate, ws->hilo_up);
        }
        return;
    }
    if (T == 1) {
        if (stage == 1) {
            if (variant == 0) {
                const int gu_blocks = div_up(nr * 32 * kT1GateUpSplits, kWarpsPerBlock);
                t1_gate_up_gemv_kernel<<<gu_blocks, 128, 0, stream>>>(
                    ctx.w.gate_trellis, ctx.w.up_trellis, ws->route_slot, ws->n_routes,
                    ws->xrot_gate, ws->xrot_up, ws->pg_splits, ws->pu_splits);
            } else if (variant == 1) {
                const int gu_blocks = div_up(nr * 32 * kT1GateUpSplits, kWarpsPerBlock);
                t1_gate_up_loadonly_kernel<<<gu_blocks, 128, 0, stream>>>(
                    ctx.w.gate_trellis, ctx.w.up_trellis, ws->route_slot, nr, sink);
            } else {
                const int gu_blocks = div_up(nr * 32 * kT1GateUpSplits, kWarpsPerBlock);
                t1_gate_up_decodeonly_kernel<<<gu_blocks, 128, 0, stream>>>(
                    ctx.w.gate_trellis, ctx.w.up_trellis, ws->route_slot, nr, sink);
            }
        } else if (stage == 2) {
            t1_gate_up_epilogue_kernel<<<max_routes, 128, 0, stream>>>(
                ws->pg_splits, ws->pu_splits, ctx.w.gate_svh, ctx.w.up_svh, ctx.w.down_suh,
                ws->route_slot, ws->n_routes, ws->xrot_down);
        } else if (stage == 3) {
            if (variant == 0) {
                const int d_blocks = div_up(nr * 128 * kT1DownSplits, kWarpsPerBlock);
                t1_down_gemv_kernel<<<d_blocks, 128, 0, stream>>>(
                    ctx.w.down_trellis, ws->route_slot, ws->n_routes, ws->xrot_down,
                    ws->pd_splits);
            } else if (variant == 1) {
                const int d_blocks = div_up(nr * 128 * kT1DownSplits, kWarpsPerBlock);
                t1_down_loadonly_kernel<<<d_blocks, 128, 0, stream>>>(
                    ctx.w.down_trellis, ws->route_slot, nr, sink);
            } else {
                const int d_blocks = div_up(nr * 128 * kT1DownSplits, kWarpsPerBlock);
                t1_down_decodeonly_kernel<<<d_blocks, 128, 0, stream>>>(
                    ctx.w.down_trellis, ws->route_slot, nr, sink);
            }
        } else if (stage == 4) {
            t1_down_epilogue_kernel<<<max_routes * 4, 128, 0, stream>>>(
                ws->pd_splits, ctx.w.down_svh, ws->route_slot, ws->route_weight, ws->route_orig,
                ws->n_routes, ws->partial_dev);
        }
    } else {
        if (stage == 1) {
            if (variant == 0) {
                launch_grouped_gate_up(ctx, T, stream);
            } else if (variant == 1) {
                grouped_gate_up_loadonly_kernel<<<dim3(sched.n_groups, 8), 128, 0, stream>>>(
                    ctx.w.gate_trellis, ctx.w.up_trellis, ws->group_slot, sched.n_groups, sink);
            } else {
                grouped_gate_up_decodeonly_kernel<<<dim3(sched.n_groups, 8), 128, 0, stream>>>(
                    ctx.w.gate_trellis, ctx.w.up_trellis, ws->group_slot, sched.n_groups, sink);
            }
        } else if (stage == 2) {
            grouped_gate_up_epilogue_hilo_kernel<<<max_routes, 128, 0, stream>>>(
                ws->y_gate_h, ws->y_up_h, ctx.w.gate_svh, ctx.w.up_svh, ctx.w.down_suh,
                ws->route_slot, ws->n_routes, ws->hilo_down);
        } else if (stage == 3) {
            if (variant == 0) {
                launch_grouped_down(ctx, T, stream);
            } else if (variant == 1) {
                grouped_down_loadonly_kernel<<<dim3(sched.n_groups, 32), 128, 0, stream>>>(
                    ctx.w.down_trellis, ws->group_slot, sched.n_groups, sink);
            } else {
                grouped_down_decodeonly_kernel<<<dim3(sched.n_groups, 32), 128, 0, stream>>>(
                    ctx.w.down_trellis, ws->group_slot, sched.n_groups, sink);
            }
        } else if (stage == 4) {
            grouped_down_epilogue_kernel<<<max_routes * 4, 128, 0, stream>>>(
                ws->y_down_h, ctx.w.down_svh, ws->route_slot, ws->route_weight, ws->route_orig,
                ws->n_routes, ws->partial_dev);
        }
    }
}

void gpu_moe_build_schedule_launch(GpuMoeContext& ctx, const float* top_weights,
                                  const int16_t* hot_slots, const int16_t* cold_slots,
                                  const int32_t* top_ids, int T, int layer, int cold_base,
                                  ColdDoorbell* doorbell, const float* x_dev, int mode,
                                  cudaStream_t stream) {
    auto* ws = ctx.ws;
    MoeDevPtrs P{};
    P.route_token = ws->route_token;
    P.route_slot = ws->route_slot;
    P.route_orig = ws->route_orig;
    P.route_weight = ws->route_weight;
    P.n_routes = ws->n_routes;
    P.n_groups = ws->n_groups;
    P.n_cold = ws->n_cold;
    P.group_slot = ws->group_slot;
    P.group_offset = ws->group_offset;
    P.group_routes = ws->group_routes;
    P.cold_job_expert = ws->cold_job_expert;
    P.cold_job_token = ws->cold_job_token;
    P.cold_job_orig = ws->cold_job_orig;
    P.cold_job_weight_bits = ws->cold_job_weight_bits;
    P.host_mask = ws->host_mask;
    P.expert_freq = ws->expert_freq;
    P.moe_stats = ws->moe_stats;
    P.orig_to_rank = ws->orig_to_rank;
    moe_bucketize_kernel<<<1, 256, 0, stream>>>(top_weights, hot_slots, cold_slots, top_ids,
                                                P, T, layer, cold_base, doorbell, x_dev, mode);
}

void gpu_moe_build_schedule_router_launch(
    GpuMoeContext& ctx, const float* gate_out, int gate_stride,
    const int16_t* hot_map, const int16_t* cold_map, float* top_weights,
    int16_t* route_hot_slot, int16_t* route_cold_slot, int32_t* top_ids,
    int16_t* route_ids_out, const float* x_dev, int T, int layer, int cold_base,
    ColdDoorbell* doorbell, int mode, cudaStream_t stream, const int* partial_fp16_dev) {
    auto* ws = ctx.ws;
    MoeDevPtrs P{};
    P.route_token = ws->route_token;
    P.route_slot = ws->route_slot;
    P.route_orig = ws->route_orig;
    P.route_weight = ws->route_weight;
    P.n_routes = ws->n_routes;
    P.n_groups = ws->n_groups;
    P.n_cold = ws->n_cold;
    P.group_slot = ws->group_slot;
    P.group_offset = ws->group_offset;
    P.group_routes = ws->group_routes;
    P.cold_job_expert = ws->cold_job_expert;
    P.cold_job_token = ws->cold_job_token;
    P.cold_job_orig = ws->cold_job_orig;
    P.cold_job_weight_bits = ws->cold_job_weight_bits;
    P.host_mask = ws->host_mask;
    P.expert_freq = ws->expert_freq;
    P.moe_stats = ws->moe_stats;
    P.orig_to_rank = ws->orig_to_rank;
    subprof_begin("moe.bucketize", stream);
    moe_bucketize_router_kernel<<<1, 256, 0, stream>>>(
        gate_out, gate_stride, hot_map, cold_map, top_ids, top_weights, route_hot_slot,
        route_cold_slot, route_ids_out, P, T, layer, cold_base, doorbell, x_dev, mode,
        partial_fp16_dev);
    subprof_end("moe.bucketize", stream);
}

const uint8_t* gpu_moe_host_mask_dev(const GpuMoeContext& ctx) {
    return ctx.ws ? ctx.ws->host_mask : nullptr;
}

GpuMoeColdView gpu_moe_cold_view(GpuMoeContext& ctx) {
    GpuMoeColdView v{};
    if (ctx.ws) {
        v.n_cold = ctx.ws->n_cold;
        v.job_expert = ctx.ws->cold_job_expert;
        v.job_token = ctx.ws->cold_job_token;
        v.job_orig = ctx.ws->cold_job_orig;
        v.job_weight_bits = ctx.ws->cold_job_weight_bits;
    }
    return v;
}

GpuMoeGgufView gpu_moe_gguf_view(GpuMoeContext& ctx) {
    GpuMoeGgufView v{};
    auto* ws = ctx.ws;
    if (!ws) return v;
    v.route_token = ws->route_token;
    v.route_slot = ws->route_slot;
    v.route_orig = ws->route_orig;
    v.route_weight = ws->route_weight;
    v.n_routes = ws->n_routes;
    v.group_slot = ws->group_slot;
    v.group_offset = ws->group_offset;
    v.group_routes = ws->group_routes;
    v.n_groups = ws->n_groups;
    v.orig_to_rank = ws->orig_to_rank;
    v.orig_slot = ws->orig_slot;
    v.orig_weight = ws->orig_weight;
    v.dn_group_slot = ws->dn_group_slot;
    v.dn_group_offset = ws->dn_group_offset;
    v.dn_group_routes = ws->dn_group_routes;
    v.n_down_groups = ws->n_down_groups;
    v.host_mask = ws->host_mask;
    v.y_inter = ws->y_up_h;
    v.pf_y_inter = ws->pf_y_up;
    v.pf_partial = ws->pf_partial;
    v.partial_dev = ws->partial_dev;
    v.lp_y_inter = reinterpret_cast<float*>(ws->lp_hilo_down);
    v.lp_partial = ws->lp_partial;
    return v;
}

void gpu_moe_reset_stats(GpuMoeContext& ctx, cudaStream_t stream) {
    if (!ctx.ws) return;
    Q4_CUDA_TRY(cudaMemsetAsync(ctx.ws->moe_stats, 0,
                                size_t(Qwen4Config::kLayers) * 3 * sizeof(uint32_t), stream));
}

void gpu_moe_reset_freq(GpuMoeContext& ctx, cudaStream_t stream) {
    if (!ctx.ws) return;
    Q4_CUDA_TRY(cudaMemsetAsync(ctx.ws->expert_freq, 0,
                                size_t(Qwen4Config::kLayers) * 256 * sizeof(uint64_t), stream));
}

void gpu_moe_copy_stats(GpuMoeContext& ctx, uint32_t* host_stats, cudaStream_t stream) {
    if (!ctx.ws || !host_stats) return;
    Q4_CUDA_TRY(cudaMemcpyAsync(host_stats, ctx.ws->moe_stats,
                                size_t(Qwen4Config::kLayers) * 3 * sizeof(uint32_t),
                                cudaMemcpyDeviceToHost, stream));
}

void gpu_moe_copy_freq(GpuMoeContext& ctx, uint64_t* host_freq, cudaStream_t stream) {
    if (!ctx.ws || !host_freq) return;
    Q4_CUDA_TRY(cudaMemcpyAsync(host_freq, ctx.ws->expert_freq,
                                size_t(Qwen4Config::kLayers) * 256 * sizeof(uint64_t),
                                cudaMemcpyDeviceToHost, stream));
}

void gpu_moe_combine_launch(const float* partial_dev, const float* partial_host_dev,
                            const uint8_t* is_host_dev, int T, float* out_dev,
                            cudaStream_t stream, int of16) {
    dim3 grid(64, T);
    moe_combine_kernel<<<grid, 32, 0, stream>>>(
        partial_dev, partial_host_dev, is_host_dev, T, of16, out_dev);
}

void gpu_moe_combine_add_wait_launch(const float* partial_dev, const float* partial_host_dev,
                                     const uint8_t* is_host_dev, const float* sh_gated,
                                     const ColdDoorbell* doorbell_dev,
                                     const int32_t* n_cold_dev, int mode, int T,
                                     float* out_dev, cudaStream_t stream, int of16,
                                     const int* of16_dev) {
    dim3 grid(16, T);
    if (T == 1) {
        subprof_begin("moe.combine_add_wait", stream);
        moe_combine_add_wait_t1_kernel<<<1, 512, 0, stream>>>(
            partial_dev, partial_host_dev, is_host_dev, sh_gated,
            const_cast<ColdDoorbell*>(doorbell_dev), n_cold_dev, mode, of16, of16_dev,
            out_dev);
        subprof_end("moe.combine_add_wait", stream);
        return;
    }
    // No cold experts resident (cold_per_layer == 0, GGUF 256/256): the wait
    // kernel is a no-op; skip its launch entirely (removes one graph node per
    // MoE layer).
    if (doorbell_dev != nullptr) {
        subprof_begin("moe.cold_wait", stream);
        moe_wait_cold_kernel<<<1, 1, 0, stream>>>(
            const_cast<ColdDoorbell*>(doorbell_dev), n_cold_dev, mode);
        subprof_end("moe.cold_wait", stream);
    }
    subprof_begin("moe.combine_add", stream);
    moe_combine_add_kernel<<<grid, 32, 0, stream>>>(
        partial_dev, partial_host_dev, is_host_dev, sh_gated, T, of16, of16_dev, out_dev);
    subprof_end("moe.combine_add", stream);
}

float* gpu_moe_partial_dev(GpuMoeContext& ctx) {
    return ctx.ws ? ctx.ws->partial_dev : nullptr;
}

void gpu_moe_launch(GpuMoeContext& ctx, const MoeSchedule& sched,
                    const float* x_dev, float* out_dev,
                    const float* partial_host_dev, const uint8_t* is_host_dev,
                    cudaStream_t stream) {
    auto* ws = ctx.ws;
    const int T = sched.T;
    gpu_moe_launch_compute(ctx, sched, x_dev, stream);
    const uint8_t* mask = is_host_dev ? is_host_dev : ws->zero_mask;
    gpu_moe_combine_launch(ws->partial_dev, partial_host_dev, mask, T, out_dev, stream, 0);
}

int gpu_validate_mul1_codebook(cudaStream_t stream) {
    uint16_t* d_bits = nullptr;
    Q4_CUDA_TRY(cudaMalloc(&d_bits, 65536 * sizeof(uint16_t)));
    test_mul1_codebook_kernel<<<256, 256, 0, stream>>>(d_bits);
    std::vector<uint16_t> h_bits(65536);
    Q4_CUDA_TRY(cudaMemcpyAsync(h_bits.data(), d_bits, 65536 * sizeof(uint16_t),
                                cudaMemcpyDeviceToHost, stream));
    Q4_CUDA_TRY(cudaStreamSynchronize(stream));
    cudaFree(d_bits);
    const auto& lut = mul1_codebook_float();
    int mismatches = 0;
    for (uint32_t s = 0; s < 65536; ++s) {
        uint32_t p = s * 0x83DCD12Du;
        uint32_t b = (p & 255u) + ((p >> 8) & 255u) + ((p >> 16) & 255u) + ((p >> 24) & 255u);
        const uint16_t expected = mul1_half_bits_for_bsum(b);
        if (h_bits[s] != expected) ++mismatches;
    }
    (void)lut;
    return mismatches;
}

void gpu_decode_w_hat(const uint32_t* trellis_dev, int I, int O, float* what_T_dev,
                      cudaStream_t stream) {
    const int tiles = (I / 16) * (O / 16);
    decode_w_hat_kernel<<<tiles, 32, 0, stream>>>(trellis_dev, I, O, what_T_dev);
}

// ===========================================================================
// Phase 5C-2: large-M grouped EXL3 hot MoE + grouped cold job bucketizer
// ===========================================================================
namespace {

__device__ __forceinline__ void moe_fill_group_routes_stable(
    const int* __restrict__ s_rslot, const int* __restrict__ s_hpos, int nr,
    int* __restrict__ s_wfill, int32_t* __restrict__ group_routes, int tid, int lane,
    int warp);

__global__ void __launch_bounds__(256) moe_bucketize_prefill_kernel(
    const float* __restrict__ top_weights, const int16_t* __restrict__ hot_slots,
    const int16_t* __restrict__ cold_slots, const int32_t* __restrict__ top_ids,
    MoeDevPtrs P, int T, int layer, int cold_base,
    ColdDoorbell* __restrict__ doorbell, const float* __restrict__ x_dev, int mode) {
    __shared__ int s_hcnt[256];
    __shared__ int s_ccnt[256];
    __shared__ int s_hpos[256];
    __shared__ int s_hgbase[256];
    __shared__ int s_hgroups[256];
    __shared__ int s_ccpos[256];
    __shared__ int s_ctbase[256];
    __shared__ int s_scan[8];
    __shared__ int s_nr, s_ng, s_nt, s_nc, s_gen;
    __shared__ int s_rslot[kMoePrefillMaxRoutes];
    __shared__ int s_wfill[8 * 256];
    __shared__ int s_ccfill[256];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_all = T * 8;
    s_hcnt[tid] = 0;
    s_ccnt[tid] = 0;
    s_ccfill[tid] = 0;
    __syncthreads();
    for (int r = tid; r < n_all; r += 256) {
        const int hs = hot_slots[r];
        P.host_mask[r] = (hs >= 0) ? uint8_t(0) : uint8_t(1);
        if (P.orig_to_rank) P.orig_to_rank[r] = -1;
        if (layer >= 0 && P.expert_freq && top_ids) {
            const int id = top_ids[r];
            atomicAdd(reinterpret_cast<unsigned long long*>(
                          &P.expert_freq[size_t(layer) * 256 + size_t(id)]),
                      1ull);
        }
        if (hs >= 0) {
            atomicAdd(&s_hcnt[hs], 1);
        } else {
            int cs = cold_slots[r];
            if (cs < 0) cs = 0;
            atomicAdd(&s_ccnt[cs], 1);
        }
    }
    __syncthreads();
    if (tid == 0) {
        int nr = 0, ng = 0, nc = 0, nt = 0;
        for (int s = 0; s < 256; ++s) {
            const int c = s_hcnt[s];
            s_hpos[s] = nr;
            s_hgbase[s] = ng;
            const int ngc = (c + 31) >> 5;
            s_hgroups[s] = ngc;
            nr += c;
            ng += ngc;
        }
        for (int s = 0; s < 256; ++s) {
            const int c = s_ccnt[s];
            s_ccpos[s] = nc;
            const int ntk = (c + 15) >> 4;
            s_ctbase[s] = nt;
            nc += c;
            nt += ntk;
        }
        s_nr = nr;
        s_ng = ng;
        s_nc = nc;
        s_nt = nt;
        P.n_routes[0] = nr;
        P.n_groups[0] = ng;
        P.n_cold[0] = nt;
        if (P.moe_stats && layer >= 0) {
            P.moe_stats[size_t(layer) * 3 + 0] += uint32_t(n_all);
            P.moe_stats[size_t(layer) * 3 + 1] += uint32_t(nr);
            P.moe_stats[size_t(layer) * 3 + 2] += uint32_t(n_all - nr);
        }
        if (doorbell && nt > 0) s_gen = int(ld_acquire_sys_u32(&doorbell->ring_seq) + 1u);
    }
    __syncthreads();
    {
        const int c = s_hcnt[tid];
        if (c > 0) {
            const int gb = s_hgbase[tid];
            const int hb = s_hpos[tid];
            const int ngc = s_hgroups[tid];
            for (int q = 0; q < ngc; ++q) {
                P.group_slot[gb + q] = tid;
                P.group_offset[gb + q] = hb + q * 32;
            }
        }
        if (tid == 0) P.group_offset[s_ng] = s_nr;
    }
    // Hot route compaction in encounter order (ceil(n_all/256) rounds).
    int running = 0;
    const int n_rounds = (n_all + 255) >> 8;
    for (int rnd = 0; rnd < n_rounds; ++rnd) {
        const int r = rnd * 256 + tid;
        const bool valid = r < n_all;
        const int hs = valid ? hot_slots[r] : -1;
        const int hot = (valid && hs >= 0) ? 1 : 0;
        int x = hot;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, x, off);
            if (lane >= off) x += v;
        }
        if (lane == 31) s_scan[warp] = x;
        __syncthreads();
        int wbase = 0, total = 0;
        for (int w = 0; w < 8; ++w) {
            if (w < warp) wbase += s_scan[w];
            total += s_scan[w];
        }
        const int excl = wbase + x - hot;
        if (hot) {
            const int rank = running + excl;
            P.route_token[rank] = r >> 3;
            P.route_slot[rank] = hs;
            P.route_orig[rank] = r;
            P.route_weight[rank] = top_weights[r];
            if (P.orig_to_rank) P.orig_to_rank[r] = rank;
            s_rslot[rank] = hs;
        }
        running += total;
        __syncthreads();
    }
    moe_fill_group_routes_stable(s_rslot, s_hpos, s_nr, s_wfill, P.group_routes, tid,
                                 lane, warp);
    const int nt = s_nt;
    if (doorbell && nt > 0) {
        ColdSlot* slot = &doorbell->slots[s_gen & kColdRingMask];
        const int c = s_ccnt[tid];
        if (c > 0) {
            const int tb = s_ctbase[tid];
            const int eb = s_ccpos[tid];
            const int nts = (c + 15) >> 4;
            for (int q = 0; q < nts; ++q) slot->task_offset[tb + q] = eb + q * 16;
        }
        // Linear cold-entry fill (same as the large-plan kernel): O(n_all)
        // instead of the previous O(256 * n_all) per-slot scan.
        for (int r = tid; r < n_all; r += 256) {
            const int hs = hot_slots[r];
            if (hs >= 0) continue;
            const int cs = cold_slots[r];
            const int cse = (cs >= 0) ? cs : 0;
            const int pos = s_ccpos[cse] + atomicAdd(&s_ccfill[cse], 1);
            slot->entry_expert[pos] = (cs >= 0) ? (cold_base + cse) : cold_base;
            slot->entry_token[pos] = r >> 3;
            slot->entry_orig[pos] = r;
            slot->entry_weight_bits[pos] = __float_as_uint(top_weights[r]);
        }
        __syncthreads();
        if (tid == 0) {
            slot->task_offset[nt] = s_nc;
            slot->n_tasks = nt;
            slot->mode = mode;
            slot->n_entries = s_nc;
            slot->next_task = 0;
            slot->done_tasks = 0;
            if (P.release_cnt) *P.release_cnt = 0;
        }
        // P5C-2B: x_host copy is done by the separate multi-CTA kernel
        // moe_bucketize_prefill_xhost_kernel (cold tokens only, vectorized);
        // this block only orders its mapped-host slot writes before that
        // kernel's last-block ring_seq release.
        __threadfence_system();
        __syncthreads();
        if (tid == 0) __threadfence_system();
    }
}

// W5A: stable O(nr) per-slot route grouping (replaces the O(256*nr) scan).
// Writes every hot route rank into its slot's contiguous group_routes region
// in ascending-rank order (bit-identical layout to the old scan). Each warp
// owns a disjoint contiguous rank range: per-warp histograms provide the
// cross-warp group bases, then __match_any_sync gives each lane its exact
// in-slot offset within the 32-rank step. All work is O(nr) shared ops.
__device__ __forceinline__ void moe_fill_group_routes_stable(
    const int* __restrict__ s_rslot, const int* __restrict__ s_hpos, int nr,
    int* __restrict__ s_wfill, int32_t* __restrict__ group_routes, int tid, int lane,
    int warp) {
    const int per = (nr + 7) >> 3;
    const int wlo = warp * per;
    const int whi = (wlo + per < nr) ? (wlo + per) : nr;
    for (int s = lane; s < 256; s += 32) s_wfill[warp * 256 + s] = 0;
    __syncthreads();
    for (int r = wlo + lane; r < whi; r += 32)
        atomicAdd(&s_wfill[warp * 256 + s_rslot[r]], 1);
    __syncthreads();
    {
        const int s = tid;
        int base = s_hpos[s];
        int total = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const int c = s_wfill[w * 256 + s];
            s_wfill[w * 256 + s] = base + total;
            total += c;
        }
    }
    __syncthreads();
    for (int r0 = wlo; r0 < whi; r0 += 32) {
        const int r = r0 + lane;
        const bool valid = r < whi;
        const int s = valid ? s_rslot[r] : (256 + lane);
        const uint32_t m = __match_any_sync(0xffffffffu, s);
        if (valid) {
            const int pos =
                s_wfill[warp * 256 + s] + __popc(m & ((1u << lane) - 1u));
            group_routes[pos] = r;
        }
        __syncwarp();
        if (valid && lane == (__ffs(m) - 1))
            s_wfill[warp * 256 + s] += __popc(m);
        __syncwarp();
    }
}

// P5L-4: M>512 plan + range-0 bucketizer + global orig-indexed down schedule.
// Computes per-hot-slot route counts for all n_all=T*8 routes, partitions the
// active hot slots into <= kMoeLargeMaxPasses contiguous disjoint ranges with
// summed route count <= kMoeLargePassRoutes, emits range-0 phase-A hot routes
// and groups (rank-indexed), builds the global phase-B down schedule over ALL
// hot routes (orig-indexed group_routes for the orig-indexed hilo_down), fills
// host masks / stats / orig_slot / orig_weight, zeros the persistent
// hilo_down sentinel row, and writes ALL cold job descriptors into the single
// mapped-pinned doorbell slot for one CPU dispatch generation.
__global__ void __launch_bounds__(256) moe_prefill_large_plan_kernel(
    const float* __restrict__ top_weights, const int16_t* __restrict__ hot_slots,
    const int16_t* __restrict__ cold_slots, const int32_t* __restrict__ top_ids,
    MoeDevPtrs P, MoePassPlan* __restrict__ plan, int T, int layer, int cold_base,
    ColdDoorbell* __restrict__ doorbell, uint32_t* __restrict__ hilo_down_all,
    int n_all_cap, int mode, uint32_t* __restrict__ proj_sentinel, int pass_cap) {
    __shared__ int s_hcnt[256];
    __shared__ int s_ccnt[256];
    __shared__ int s_hpos[256];
    __shared__ int s_hgbase[256];
    __shared__ int s_hgroups[256];
    __shared__ int s_ghb[256];
    __shared__ int s_gfill[256];
    __shared__ int s_ccpos[256];
    __shared__ int s_ctbase[256];
    __shared__ int s_ccfill[256];
    __shared__ int s_scan[8];
    __shared__ int s_lo[16], s_hi[16];
    __shared__ int s_nr, s_ng, s_nt, s_nc, s_gen, s_npasses;
    __shared__ int s_rslot[kMoeLargePassRoutes];
    __shared__ int s_wfill[8 * 256];
    __shared__ uint32_t s_freq[256];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_all = T * 8;
    s_hcnt[tid] = 0;
    s_ccnt[tid] = 0;
    s_gfill[tid] = 0;
    s_freq[tid] = 0;
    s_ccfill[tid] = 0;
    __syncthreads();
    for (int r = tid; r < n_all; r += 256) {
        const int hs = hot_slots[r];
        P.host_mask[r] = (hs >= 0) ? uint8_t(0) : uint8_t(1);
        if (layer >= 0 && P.expert_freq && top_ids) {
            const int id = top_ids[r];
            atomicAdd(&s_freq[id], 1u);
        }
        if (hs >= 0) {
            atomicAdd(&s_hcnt[hs], 1);
        } else {
            int cs = cold_slots[r];
            if (cs < 0) cs = 0;
            atomicAdd(&s_ccnt[cs], 1);
        }
    }
    __syncthreads();
    if (layer >= 0 && P.expert_freq && s_freq[tid]) {
        atomicAdd(reinterpret_cast<unsigned long long*>(
                      &P.expert_freq[size_t(layer) * 256 + size_t(tid)]),
                  static_cast<unsigned long long>(s_freq[tid]));
    }
    if (tid == 0) {
        // Greedy contiguous partition over active hot slots
        // (<= kMoeLargePassRoutes routes per pass).
        int p = 0, start = 0, acc = 0;
        for (int s = 0; s < 256; ++s) {
            const int c = s_hcnt[s];
            if (c == 0) continue;
            if (acc > 0 && acc + c > pass_cap) {
                if (p < kMoeLargeMaxPasses) { s_lo[p] = start; s_hi[p] = s; ++p; }
                start = s;
                acc = 0;
            }
            if (acc == 0) start = s;
            acc += c;
        }
        if (acc > 0 && p < kMoeLargeMaxPasses) {
            s_lo[p] = start;
            s_hi[p] = 256;
            ++p;
        }
        s_npasses = p;
        if (plan) {
            plan->n_passes = p;
            for (int q = 0; q < 16; ++q) {
                plan->lo[q] = (q < p) ? s_lo[q] : 0;
                plan->hi[q] = (q < p) ? s_hi[q] : 0;
            }
        }
        int nr_tot = 0;
        for (int s = 0; s < 256; ++s) nr_tot += s_hcnt[s];
        // Phase-A pass-0 stats (rank-indexed within [lo0, hi0)).
        const int lo0 = (p > 0) ? s_lo[0] : 0;
        const int hi0 = (p > 0) ? s_hi[0] : 0;
        int nr = 0, ng = 0;
        for (int s = 0; s < 256; ++s) {
            const int c = (s >= lo0 && s < hi0) ? s_hcnt[s] : 0;
            s_hpos[s] = nr;
            s_hgbase[s] = ng;
            const int ngc = (c + 31) >> 5;
            s_hgroups[s] = ngc;
            nr += c;
            ng += ngc;
        }
        // Phase-B global down schedule stats over ALL hot routes (slot order).
        int gh = 0, gg = 0;
        for (int s = 0; s < 256; ++s) {
            const int c = s_hcnt[s];
            s_ghb[s] = gh;
            const int ngc = (c + 31) >> 5;
            for (int q = 0; q < ngc; ++q) {
                if (P.dn_group_slot) P.dn_group_slot[gg + q] = s;
                if (P.dn_group_offset) P.dn_group_offset[gg + q] = gh + q * 32;
            }
            gh += c;
            gg += ngc;
        }
        if (P.dn_group_offset) P.dn_group_offset[gg] = gh;
        if (P.n_down_groups) P.n_down_groups[0] = gg;
        int nc = 0, nt = 0;
        for (int s = 0; s < 256; ++s) {
            const int c = s_ccnt[s];
            s_ccpos[s] = nc;
            const int ntk = (c + 31) >> 5;
            s_ctbase[s] = nt;
            nc += c;
            nt += ntk;
        }
        s_nr = nr;
        s_ng = ng;
        s_nc = nc;
        s_nt = nt;
        P.n_routes[0] = nr;
        P.n_groups[0] = ng;
        P.n_cold[0] = nt;
        if (P.moe_stats && layer >= 0) {
            P.moe_stats[size_t(layer) * 3 + 0] += uint32_t(n_all);
            P.moe_stats[size_t(layer) * 3 + 1] += uint32_t(nr_tot);
            P.moe_stats[size_t(layer) * 3 + 2] += uint32_t(n_all - nr_tot);
        }
        if (doorbell && nt > 0) s_gen = int(ld_acquire_sys_u32(&doorbell->ring_seq) + 1u);
        if (plan) {
            plan->ring_gen = s_gen;
            plan->n_cold_plan = nc;
            plan->n_tasks_plan = nt;
        }
    }
    __syncthreads();
    // Zero the persistent orig-indexed down sentinel row (row n_all_cap) and
    // the phase-A gate/up hilo sentinel row (once per plan/pass instead of a
    // separate cudaMemset per pass).
    if (hilo_down_all) {
        const size_t zbase = size_t(n_all_cap) * kHiLoDownWords;
        for (int i = tid; i < kHiLoDownWords; i += 256) hilo_down_all[zbase + i] = 0u;
    }
    if (proj_sentinel) {
        for (int i = tid; i < kHiLoGateWords; i += 256) proj_sentinel[i] = 0u;
    }
    {
        const int p = s_npasses;
        const int lo = (p > 0) ? s_lo[0] : 0;
        const int hi = (p > 0) ? s_hi[0] : 0;
        const int c = (tid >= lo && tid < hi) ? s_hcnt[tid] : 0;
        if (c > 0) {
            const int gb = s_hgbase[tid];
            const int hb = s_hpos[tid];
            const int ngc = s_hgroups[tid];
            for (int q = 0; q < ngc; ++q) {
                P.group_slot[gb + q] = tid;
                P.group_offset[gb + q] = hb + q * 32;
            }
        }
        if (tid == 0) P.group_offset[s_ng] = s_nr;
    }
    // Phase-A range-0 route compaction in encounter order (deterministic).
    const int np = s_npasses;
    const int lo0 = (np > 0) ? s_lo[0] : 0;
    const int hi0 = (np > 0) ? s_hi[0] : 0;
    int running = 0;
    const int n_rounds = (n_all + 255) >> 8;
    for (int rnd = 0; rnd < n_rounds; ++rnd) {
        const int r = rnd * 256 + tid;
        const bool valid = r < n_all;
        const int hs = valid ? hot_slots[r] : -1;
        const int hot = (valid && hs >= lo0 && hs < hi0) ? 1 : 0;
        int x = hot;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, x, off);
            if (lane >= off) x += v;
        }
        if (lane == 31) s_scan[warp] = x;
        __syncthreads();
        int wbase = 0, total = 0;
        for (int w = 0; w < 8; ++w) {
            if (w < warp) wbase += s_scan[w];
            total += s_scan[w];
        }
        const int excl = wbase + x - hot;
        if (hot) {
            const int rank = running + excl;
            P.route_token[rank] = r >> 3;
            P.route_slot[rank] = hs;
            P.route_orig[rank] = r;
            P.route_weight[rank] = top_weights[r];
            s_rslot[rank] = hs;
        }
        running += total;
        __syncthreads();
    }
    moe_fill_group_routes_stable(s_rslot, s_hpos, s_nr, s_wfill, P.group_routes, tid,
                                 lane, warp);
    // Phase-B global hot route attributes + orig-indexed group route list.
    for (int r = tid; r < n_all; r += 256) {
        const int hs = hot_slots[r];
        if (hs >= 0) {
            if (P.orig_slot) P.orig_slot[r] = hs;
            if (P.orig_weight) P.orig_weight[r] = top_weights[r];
        }
    }
    for (int rnd = 0; rnd < n_rounds; ++rnd) {
        const int r = rnd * 256 + tid;
        if (r < n_all) {
            const int hs = hot_slots[r];
            if (hs >= 0 && P.dn_group_routes) {
                const int pos = atomicAdd(&s_gfill[hs], 1);
                P.dn_group_routes[s_ghb[hs] + pos] = r;
            }
        }
    }
    // Cold doorbell ring: all cold routes of this layer go into the single
    // mapped-pinned slot; ring_seq is released by the x_host copy kernel.
    const int nt = s_nt;
    if (doorbell && nt > 0) {
        ColdSlot* slot = &doorbell->slots[s_gen & kColdRingMask];
        const int c = s_ccnt[tid];
        if (c > 0) {
            const int tb = s_ctbase[tid];
            const int eb = s_ccpos[tid];
            const int nts = (c + 31) >> 5;
            for (int q = 0; q < nts; ++q) P.plan_task_off[tb + q] = eb + q * 32;
        }
        // W4A: fill cold entries into device staging with all 256 threads;
        // a compact copy kernel then bursts the contiguous arrays to the
        // mapped-pinned doorbell slot (direct scattered GPU stores to mapped
        // host memory cost ~1.5 ms per layer-chunk).
        for (int r = tid; r < n_all; r += 256) {
            const int hs = hot_slots[r];
            if (hs >= 0) continue;
            const int cs = cold_slots[r];
            const int cse = (cs >= 0) ? cs : 0;
            const int pos = s_ccpos[cse] + atomicAdd(&s_ccfill[cse], 1);
            P.plan_entry_expert[pos] = (cs >= 0) ? (cold_base + cse) : cold_base;
            P.plan_entry_token[pos] = r >> 3;
            P.plan_entry_orig[pos] = r;
            P.plan_entry_wbits[pos] = __float_as_uint(top_weights[r]);
        }
        __syncthreads();
        if (tid == 0) {
            P.plan_task_off[nt] = s_nc;
            slot->task_offset[nt] = s_nc;
            slot->n_tasks = nt;
            slot->mode = mode;
            slot->n_entries = s_nc;
            slot->next_task = 0;
            slot->done_tasks = 0;
            if (P.release_cnt) *P.release_cnt = 0;
        }
        __threadfence_system();
        __syncthreads();
        if (tid == 0) __threadfence_system();
    }
}

// P5L-4: pass p>=1 phase-A bucketizer filtered to hot slot range [lo[p], hi[p)).
// Rebuilds rank-indexed route/group arrays for <= kMoeLargePassRoutes routes;
// never touches the doorbell, host masks, global down schedule, or stats.
__global__ void __launch_bounds__(256) moe_prefill_large_pass_kernel(
    const float* __restrict__ top_weights, const int16_t* __restrict__ hot_slots,
    MoeDevPtrs P, const MoePassPlan* __restrict__ plan, int pass, int T,
    uint32_t* __restrict__ proj_sentinel) {
    const int n_all = T * 8;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int npasses = plan ? plan->n_passes : 0;
    if (pass >= npasses) {
        if (tid == 0) {
            P.n_routes[0] = 0;
            P.n_groups[0] = 0;
        }
        return;
    }
    if (proj_sentinel) {
        for (int i = tid; i < kHiLoGateWords; i += 256) proj_sentinel[i] = 0u;
    }
    __syncthreads();
    const int lo = plan->lo[pass];
    const int hi = plan->hi[pass];
    __shared__ int s_hcnt[256];
    __shared__ int s_hpos[256];
    __shared__ int s_hgbase[256];
    __shared__ int s_hgroups[256];
    __shared__ int s_scan[8];
    __shared__ int s_nr, s_ng;
    __shared__ int s_rslot[kMoeLargePassRoutes];
    __shared__ int s_wfill[8 * 256];
    s_hcnt[tid] = 0;
    __syncthreads();
    for (int r = tid; r < n_all; r += 256) {
        const int hs = hot_slots[r];
        if (hs >= lo && hs < hi) atomicAdd(&s_hcnt[hs], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int nr = 0, ng = 0;
        for (int s = 0; s < 256; ++s) {
            const int c = (s >= lo && s < hi) ? s_hcnt[s] : 0;
            s_hpos[s] = nr;
            s_hgbase[s] = ng;
            const int ngc = (c + 31) >> 5;
            s_hgroups[s] = ngc;
            nr += c;
            ng += ngc;
        }
        s_nr = nr;
        s_ng = ng;
        P.n_routes[0] = nr;
        P.n_groups[0] = ng;
    }
    __syncthreads();
    {
        const int c = (tid >= lo && tid < hi) ? s_hcnt[tid] : 0;
        if (c > 0) {
            const int gb = s_hgbase[tid];
            const int hb = s_hpos[tid];
            const int ngc = s_hgroups[tid];
            for (int q = 0; q < ngc; ++q) {
                P.group_slot[gb + q] = tid;
                P.group_offset[gb + q] = hb + q * 32;
            }
        }
        if (tid == 0) P.group_offset[s_ng] = s_nr;
    }
    int running = 0;
    const int n_rounds = (n_all + 255) >> 8;
    for (int rnd = 0; rnd < n_rounds; ++rnd) {
        const int r = rnd * 256 + tid;
        const bool valid = r < n_all;
        const int hs = valid ? hot_slots[r] : -1;
        const int hot = (valid && hs >= lo && hs < hi) ? 1 : 0;
        int x = hot;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, x, off);
            if (lane >= off) x += v;
        }
        if (lane == 31) s_scan[warp] = x;
        __syncthreads();
        int wbase = 0, total = 0;
        for (int w = 0; w < 8; ++w) {
            if (w < warp) wbase += s_scan[w];
            total += s_scan[w];
        }
        const int excl = wbase + x - hot;
        if (hot) {
            const int rank = running + excl;
            P.route_token[rank] = r >> 3;
            P.route_slot[rank] = hs;
            P.route_orig[rank] = r;
            P.route_weight[rank] = top_weights[r];
            s_rslot[rank] = hs;
        }
        running += total;
        __syncthreads();
    }
    moe_fill_group_routes_stable(s_rslot, s_hpos, s_nr, s_wfill, P.group_routes, tid,
                                 lane, warp);
}

// P5L-4: phase-B exact-order combine for one output column block. Reproduces
// moe_combine_add_map_kernel bit-for-bit: sum k=0..7 in original route order
// (cold routes read via volatile .cv loads from mapped host partials, hot
// routes from the orig-indexed column-block partial buffer), then add the
// shared-expert output last. `sh_gated` may alias `out` (read-then-write per
// float4).
__global__ void __launch_bounds__(128) moe_prefill_combine_block_kernel(
    const float* __restrict__ partial_dev_block, const float* __restrict__ partial_host,
    const uint8_t* __restrict__ is_host, const __half* __restrict__ svh_down,
    const int* __restrict__ orig_slot, const float* __restrict__ orig_weight,
    const float* __restrict__ sh_gated, int do_epi, int of16, int T, int col_block, int W,
    float* __restrict__ out) {
    // W4A: fused down epilogue + combine. The separate grouped_down_epilogue_
    // block pass (FWHT128 + weight scale) read+wrote 342 GB over 64K prefill;
    // applying the same per-route transform in registers just before the
    // exact k=0..7 route-order sum eliminates that pass while preserving each
    // route's arithmetic order bit-for-bit (same fwht128_warp lane layout:
    // one warp per 128-column chunk). Cold routes already arrive in final
    // down-output space from the host workers.
    const int lane = threadIdx.x & 31;
    const int col4 = blockIdx.x * 128 + threadIdx.x;
    const int t = blockIdx.y;
    const int w4 = W >> 2;
    if (col4 >= w4 || t >= T) return;
    const size_t c4 = size_t(col4) * 4;
    const size_t col_base = size_t(col_block) * size_t(W);
    const int col = col_block * W + int(c4);
    const uint64_t hmask = *reinterpret_cast<const uint64_t*>(is_host + t * 8);
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int orig = t * 8 + k;
        float4 v;
        if ((hmask >> (8 * k)) & 0xFFull) {
            const size_t off = size_t(orig) * 2048 + col_base + c4;
            v = of16 ? ld_global_cv_f16x4_f32(
                           reinterpret_cast<const uint16_t*>(partial_host) +
                           size_t(orig) * 4096 + col_base + c4)
                     : q4cuda::ld_global_cv_v4_f32(partial_host + off);
        } else if (do_epi) {
            const float4 yv4 = *reinterpret_cast<const float4*>(
                partial_dev_block + size_t(orig) * size_t(W) + c4);
            float yv[4] = {yv4.x, yv4.y, yv4.z, yv4.w};
            q4cuda::fwht128_warp(yv, lane);
            float sw[4];
            q4cuda::load_half4_f4(svh_down + size_t(orig_slot[orig]) * 2048 + size_t(col),
                                  sw[0], sw[1], sw[2], sw[3]);
            const float wgt = orig_weight[orig];
            v = make_float4(yv[0] * sw[0] * wgt, yv[1] * sw[1] * wgt,
                            yv[2] * sw[2] * wgt, yv[3] * sw[3] * wgt);
        } else {
            v = *reinterpret_cast<const float4*>(partial_dev_block +
                                                 size_t(orig) * size_t(W) + c4);
        }
        sum.x += v.x;
        sum.y += v.y;
        sum.z += v.z;
        sum.w += v.w;
    }
    const float4 shv =
        *reinterpret_cast<const float4*>(sh_gated + size_t(t) * 2048 + col_base + c4);
    *reinterpret_cast<float4*>(out + size_t(t) * 2048 + col_base + c4) =
        make_float4(sum.x + shv.x, sum.y + shv.y, sum.z + shv.z, sum.w + shv.w);
}
// W4A: burst-copy the plan kernel's device-staged cold entry arrays into the
// mapped-pinned doorbell slot. Runs between the plan kernel and the x_host
// release kernel; all stores are contiguous per array (coalesced PCIe
// bursts) instead of scattered 4-byte mapped writes from the plan kernel.
__global__ void __launch_bounds__(256) moe_prefill_copy_doorbell_kernel(
    ColdDoorbell* __restrict__ doorbell, const int32_t* __restrict__ p_off,
    const int32_t* __restrict__ p_expert, const int32_t* __restrict__ p_token,
    const int32_t* __restrict__ p_orig, const uint32_t* __restrict__ p_wbits,
    const MoePassPlan* __restrict__ plan) {
    const int tid = threadIdx.x;
    const int nt = plan->n_tasks_plan;
    const int nc = plan->n_cold_plan;
    if (doorbell && nt > 0) {
        ColdSlot* slot = &doorbell->slots[plan->ring_gen & kColdRingMask];
        for (int i = tid; i < nt; i += 256) slot->task_offset[i] = p_off[i];
        for (int i = tid; i < nc; i += 256) {
            slot->entry_expert[i] = p_expert[i];
            slot->entry_token[i] = p_token[i];
            slot->entry_orig[i] = p_orig[i];
            slot->entry_weight_bits[i] = p_wbits[i];
        }
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) __threadfence_system();
}

// P5C-2B: multi-CTA cold-token activation copy (one CTA per token, 128
// threads, float4 vectorized, only tokens with a cold route copied) + last-
// block system release of the doorbell ring_seq after every CTA's copies.
__global__ void __launch_bounds__(128) moe_bucketize_prefill_xhost_kernel(
    ColdDoorbell* __restrict__ doorbell, const float* __restrict__ x_dev,
    const int16_t* __restrict__ hot_slots, const int* __restrict__ n_cold_dev, int T,
    int* __restrict__ release_cnt, int mode) {
    if (!doorbell || !release_cnt) return;
    if (*n_cold_dev <= 0) return;
    const int tid = threadIdx.x;
    const bool xf16 = (mode & kColdModeXhostFp16) != 0;
    for (int t = blockIdx.x; t < T; t += gridDim.x) {
        const int16_t* hs = hot_slots + size_t(t) * 8;
        bool cold = false;
#pragma unroll
        for (int k = 0; k < 8; ++k)
            if (hs[k] < 0) cold = true;
        if (cold) {
            const float* src = x_dev + size_t(t) * kColdHidden;
            if (xf16) {
                uint16_t* dst16 = reinterpret_cast<uint16_t*>(doorbell->x_host) +
                                  size_t(t) * kColdHidden;
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int i = tid + r * 128;
                    const float4 a = *reinterpret_cast<const float4*>(src + size_t(i) * 8);
                    const float4 b = *reinterpret_cast<const float4*>(src + size_t(i) * 8 + 4);
                    uint4 o;
                    o.x = xhost_f32x2_to_f16x2(a.x, a.y);
                    o.y = xhost_f32x2_to_f16x2(a.z, a.w);
                    o.z = xhost_f32x2_to_f16x2(b.x, b.y);
                    o.w = xhost_f32x2_to_f16x2(b.z, b.w);
                    *reinterpret_cast<uint4*>(dst16 + size_t(i) * 8) = o;
                }
            } else {
                float* dst = doorbell->x_host + size_t(t) * kColdHidden;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int i = tid + r * 128;
                    *reinterpret_cast<float4*>(dst + size_t(i) * 4) =
                        *reinterpret_cast<const float4*>(src + size_t(i) * 4);
                }
            }
        }
    }
    __threadfence_system();
    __syncthreads();
    __shared__ int s_last;
    if (tid == 0) {
        __threadfence_system();
        const int prev = atomicAdd(release_cnt, 1);
        s_last = (prev == int(gridDim.x) - 1) ? 1 : 0;
    }
    __syncthreads();
    if (s_last && tid == 0) {
        __threadfence_system();
        atomic_add_release_sys_u32(&doorbell->ring_seq, 1u);
    }
}

}  // namespace

void gpu_moe_build_schedule_prefill_launch(GpuMoeContext& ctx, const float* top_weights,
                                           const int16_t* hot_slots, const int16_t* cold_slots,
                                           const int32_t* top_ids, int T, int layer,
                                           int cold_base, ColdDoorbell* doorbell,
                                           const float* x_dev, cudaStream_t stream,
                                           int cold_mode) {
    auto* ws = ctx.ws;
    MoeDevPtrs P{};
    P.route_token = ws->route_token;
    P.route_slot = ws->route_slot;
    P.route_orig = ws->route_orig;
    P.route_weight = ws->route_weight;
    P.n_routes = ws->n_routes;
    P.n_groups = ws->n_groups;
    P.n_cold = ws->n_cold;
    P.group_slot = ws->group_slot;
    P.group_offset = ws->group_offset;
    P.group_routes = ws->group_routes;
    P.cold_job_expert = ws->cold_job_expert;
    P.cold_job_token = ws->cold_job_token;
    P.cold_job_orig = ws->cold_job_orig;
    P.cold_job_weight_bits = ws->cold_job_weight_bits;
    P.host_mask = ws->host_mask;
    P.expert_freq = ws->expert_freq;
    P.moe_stats = ws->moe_stats;
    P.release_cnt = ws->prefill_release_cnt;
    P.orig_to_rank = ws->orig_to_rank;
    moe_bucketize_prefill_kernel<<<1, 256, 0, stream>>>(
        top_weights, hot_slots, cold_slots, top_ids, P, T, layer, cold_base, doorbell, x_dev,
        cold_mode);
    moe_bucketize_prefill_xhost_kernel<<<(T < 256 ? T : 256), 128, 0, stream>>>(
        doorbell, x_dev, hot_slots, ws->n_cold, T, ws->prefill_release_cnt, cold_mode);
}

static MoeDevPtrs prefill_dev_ptrs(GpuMoeWorkspace* ws) {
    MoeDevPtrs P{};
    P.route_token = ws->route_token;
    P.route_slot = ws->route_slot;
    P.route_orig = ws->route_orig;
    P.route_weight = ws->route_weight;
    P.n_routes = ws->n_routes;
    P.n_groups = ws->n_groups;
    P.n_cold = ws->n_cold;
    P.group_slot = ws->group_slot;
    P.group_offset = ws->group_offset;
    P.group_routes = ws->group_routes;
    P.cold_job_expert = ws->cold_job_expert;
    P.cold_job_token = ws->cold_job_token;
    P.cold_job_orig = ws->cold_job_orig;
    P.cold_job_weight_bits = ws->cold_job_weight_bits;
    P.host_mask = ws->host_mask;
    P.expert_freq = ws->expert_freq;
    P.moe_stats = ws->moe_stats;
    P.release_cnt = ws->prefill_release_cnt;
    P.orig_to_rank = ws->orig_to_rank;
    P.orig_slot = ws->orig_slot;
    P.orig_weight = ws->orig_weight;
    P.dn_group_slot = ws->dn_group_slot;
    P.dn_group_offset = ws->dn_group_offset;
    P.dn_group_routes = ws->dn_group_routes;
    P.n_down_groups = ws->n_down_groups;
    P.lp_hilo_down = ws->lp_hilo_down;
    P.plan_entry_expert = ws->plan_entry_expert;
    P.plan_entry_token = ws->plan_entry_token;
    P.plan_entry_orig = ws->plan_entry_orig;
    P.plan_entry_wbits = ws->plan_entry_wbits;
    P.plan_task_off = ws->plan_task_off;
    return P;
}

void gpu_moe_build_schedule_prefill_plan_launch(GpuMoeContext& ctx,
                                                const float* top_weights,
                                                const int16_t* hot_slots,
                                                const int16_t* cold_slots,
                                                const int32_t* top_ids, int T, int layer,
                                                int cold_base, ColdDoorbell* doorbell,
                                                const float* x_dev, cudaStream_t stream,
                                                int cold_mode) {
    auto* ws = ctx.ws;
    if (!ws || !ws->pass_plan)
        throw std::runtime_error("gpu_moe_build_schedule_prefill_plan_launch: no workspace");
    if (!ws->lp_hilo_down || !ws->dn_group_routes || !ws->orig_slot || !ws->orig_weight)
        throw std::runtime_error("gpu_moe_build_schedule_prefill_plan_launch: large scratch not bound");
    if (T <= 0 || T * 8 > kMoeLargeMaxRoutes)
        throw std::runtime_error("gpu_moe_build_schedule_prefill_plan_launch: T out of range");
    const MoeDevPtrs P = prefill_dev_ptrs(ws);
    const int pass_cap = ws->lp_max_routes > 0 ? ws->lp_max_routes : kMoeLargePassRoutes;
    const int nall_cap = ws->lp_max_nall > 0 ? ws->lp_max_nall : kMoeLargeMaxRoutes;
    moe_prefill_large_plan_kernel<<<1, 256, 0, stream>>>(
        top_weights, hot_slots, cold_slots, top_ids, P, ws->pass_plan, T, layer, cold_base,
        doorbell, ws->lp_hilo_down, nall_cap, cold_mode,
        ws->lp_proj_hilo ? ws->lp_proj_hilo + size_t(pass_cap) * kHiLoGateWords : nullptr,
        pass_cap);
    if (doorbell)
        moe_prefill_copy_doorbell_kernel<<<1, 256, 0, stream>>>(
            doorbell, P.plan_task_off, P.plan_entry_expert, P.plan_entry_token,
            P.plan_entry_orig, P.plan_entry_wbits, ws->pass_plan);
    moe_bucketize_prefill_xhost_kernel<<<(T < 256 ? T : 256), 128, 0, stream>>>(
        doorbell, x_dev, hot_slots, ws->n_cold, T, ws->prefill_release_cnt, cold_mode);
}

void gpu_moe_build_schedule_prefill_pass_launch(GpuMoeContext& ctx,
                                                const float* top_weights,
                                                const int16_t* hot_slots,
                                                const int16_t* cold_slots,
                                                const int32_t* top_ids, int T, int pass,
                                                cudaStream_t stream) {
    auto* ws = ctx.ws;
    if (!ws || !ws->pass_plan)
        throw std::runtime_error("gpu_moe_build_schedule_prefill_pass_launch: no workspace");
    (void)cold_slots;
    (void)top_ids;
    const MoeDevPtrs P = prefill_dev_ptrs(ws);
    const int pass_cap = ws->lp_max_routes > 0 ? ws->lp_max_routes : kMoeLargePassRoutes;
    moe_prefill_large_pass_kernel<<<1, 256, 0, stream>>>(
        top_weights, hot_slots, P, ws->pass_plan, pass, T,
        ws->lp_proj_hilo ? ws->lp_proj_hilo + size_t(pass_cap) * kHiLoGateWords : nullptr);
}

int gpu_moe_prefill_npasses_sync(GpuMoeContext& ctx) {
    auto* ws = ctx.ws;
    if (!ws || !ws->pass_plan) return kMoeLargeMaxPasses;
    MoePassPlan plan{};
    if (cudaMemcpy(&plan, ws->pass_plan, sizeof(MoePassPlan), cudaMemcpyDeviceToHost) !=
        cudaSuccess)
        return kMoeLargeMaxPasses;
    int n = plan.n_passes;
    if (n < 1) n = 1;
    if (n > kMoeLargeMaxPasses) n = kMoeLargeMaxPasses;
    return n;
}

void gpu_moe_launch_prefill_pass_dev(GpuMoeContext& ctx, const float* x_dev, int T,
                                     cudaStream_t stream) {
    auto* ws = ctx.ws;
    if (!ws || !ws->lp_proj_hilo || !ws->lp_y_gate || !ws->lp_y_up || !ws->lp_hilo_down)
        throw std::runtime_error("gpu_moe_launch_prefill_pass_dev: large scratch not bound");
    if (T <= 0 || T * 8 > kMoeLargeMaxRoutes || ws->lp_max_routes <= 0 ||
        ws->lp_max_routes > kMoeLargePassRoutes)
        throw std::runtime_error("gpu_moe_launch_prefill_pass_dev: dims mismatch");
    const int max_routes = ws->lp_max_routes;
    const int pf_zero_row = max_routes;
    // The gate/up projection sentinel row is zeroed inside the plan/pass
    // kernels (same stream order ahead of the rotate/MMA launches).
    const int rot_blocks = (max_routes * 16 + kWarpsPerBlock - 1) / kWarpsPerBlock;
    static int res_rot = 0;
    int rot_grid = resident_block_cap(rotate_inputs_hilo_proj_kernel<false>, res_rot);
    if (rot_grid > rot_blocks) rot_grid = rot_blocks;
    if (rot_grid < 1) rot_grid = 1;
    static int res_proj = 0;
    const int proj_blocks = resident_block_cap(grouped_proj_mma_kernel<true>, res_proj);
    subprof_begin("moe.rotate", stream);
    rotate_inputs_hilo_proj_kernel<false><<<rot_grid, 128, 0, stream>>>(
        x_dev, ctx.w.gate_suh, ws->route_slot, ws->route_token, ws->n_routes,
        ws->lp_proj_hilo);
    subprof_end("moe.rotate", stream);
    subprof_begin("moe.gate_up", stream);
    grouped_proj_mma_kernel<true><<<proj_blocks, 128, 0, stream>>>(
        ctx.w.gate_trellis, ws->lp_proj_hilo, ws->group_slot, ws->group_offset,
        ws->group_routes, ws->n_groups, ws->lp_y_gate, pf_zero_row);
    subprof_end("moe.gate_up", stream);
    subprof_begin("moe.rotate", stream);
    rotate_inputs_hilo_proj_kernel<true><<<rot_grid, 128, 0, stream>>>(
        x_dev, ctx.w.up_suh, ws->route_slot, ws->route_token, ws->n_routes,
        ws->lp_proj_hilo);
    subprof_end("moe.rotate", stream);
    subprof_begin("moe.gate_up", stream);
    grouped_proj_mma_kernel<true><<<proj_blocks, 128, 0, stream>>>(
        ctx.w.up_trellis, ws->lp_proj_hilo, ws->group_slot, ws->group_offset,
        ws->group_routes, ws->n_groups, ws->lp_y_up, pf_zero_row);
    subprof_end("moe.gate_up", stream);
    subprof_begin("moe.gate_up_epi", stream);
    {
        static int res_gepi = 0;
        int gblocks =
            resident_block_cap(grouped_gate_up_epilogue_hilo_prefill_orig_kernel, res_gepi);
        if (gblocks > max_routes) gblocks = max_routes;
        if (gblocks < 1) gblocks = 1;
        grouped_gate_up_epilogue_hilo_prefill_orig_kernel<<<gblocks, 128, 0, stream>>>(
            ws->lp_y_gate, ws->lp_y_up, ctx.w.gate_svh, ctx.w.up_svh, ctx.w.down_suh,
            ws->route_slot, ws->route_orig, ws->n_routes, ws->lp_hilo_down);
    }
    subprof_end("moe.gate_up_epi", stream);
}

void gpu_moe_launch_prefill_down_dev(GpuMoeContext& ctx, int T, int col_block,
                                     cudaStream_t stream) {
    auto* ws = ctx.ws;
    if (!ws || !ws->lp_hilo_down || !ws->lp_partial || !ws->dn_group_routes ||
        !ws->n_down_groups)
        throw std::runtime_error("gpu_moe_launch_prefill_down_dev: large scratch not bound");
    if (col_block < 0 || col_block >= kMoeLargeColBlocks || T <= 0 ||
        T * 8 > kMoeLargeMaxRoutes)
        throw std::runtime_error("gpu_moe_launch_prefill_down_dev: arg out of range");
    const int W = kMoeLargeColBlock;
    const int b_per = 128 / kMoeLargeColBlocks;
    const int b_base = col_block * b_per;
    static int res_down = 0;
    const int down_blocks = resident_block_cap(grouped_down_mma_block_kernel, res_down);
    subprof_begin("moe.down", stream);
    grouped_down_mma_block_kernel<<<down_blocks, 128, 0, stream>>>(
        ctx.w.down_trellis, ws->lp_hilo_down, ws->dn_group_slot, ws->dn_group_offset,
        ws->dn_group_routes, ws->n_down_groups, ws->lp_partial, ws->lp_max_nall, b_base,
        b_per, W);
    subprof_end("moe.down", stream);
}

void gpu_moe_combine_large_block_dev(GpuMoeContext& ctx, const float* partial_host_dev,
                                     const uint8_t* is_host_dev, const float* sh_gated,
                                     int T, int col_block, float* out_dev,
                                     cudaStream_t stream, bool do_epilogue, int of16) {
    auto* ws = ctx.ws;
    if (!ws || !ws->lp_partial)
        throw std::runtime_error("gpu_moe_combine_large_block_dev: large scratch not bound");
    if (col_block < 0 || col_block >= kMoeLargeColBlocks || T <= 0 ||
        T * 8 > kMoeLargeMaxRoutes)
        throw std::runtime_error("gpu_moe_combine_large_block_dev: arg out of range");
    constexpr int W = kMoeLargeColBlock;
    const dim3 grid(((W / 4) + 127) / 128, T);
    subprof_begin("moe.combine_add", stream);
    // Guard: the epilogue multiplies by ctx.w.down_svh (EXL3 only). If no
    // scale table is bound (GGUF / unit-test contexts) skip it rather than
    // dereferencing a null device pointer.
    const int do_epi = (do_epilogue && ctx.w.down_svh != nullptr) ? 1 : 0;
    moe_prefill_combine_block_kernel<<<grid, 128, 0, stream>>>(
        ws->lp_partial, partial_host_dev, is_host_dev, ctx.w.down_svh, ws->orig_slot,
        ws->orig_weight, sh_gated, do_epi, of16, T, col_block, W, out_dev);
    subprof_end("moe.combine_add", stream);
}

void gpu_moe_wait_cold_prefill_dev(GpuMoeContext& ctx, const ColdDoorbell* doorbell_dev,
                                   const int32_t* n_cold_dev, int mode, cudaStream_t stream) {
    auto* ws = ctx.ws;
    if (!ws || !ws->lp_partial)
        throw std::runtime_error("gpu_moe_wait_cold_prefill_dev: scratch not bound");
    if (!doorbell_dev) {
        (void)n_cold_dev;
        return;
    }
    subprof_begin("moe.cold_wait", stream);
    moe_wait_cold_kernel<<<1, 1, 0, stream>>>(
        const_cast<ColdDoorbell*>(doorbell_dev), n_cold_dev, mode);
    subprof_end("moe.cold_wait", stream);
}

void gpu_moe_bind_prefill_scratch(GpuMoeContext& ctx, const MoePrefillScratch& sc) {
    auto* ws = ctx.ws;
    if (!ws) return;
    if (sc.max_routes <= 0 || sc.max_routes > kMoePrefillMaxRoutes)
        throw std::runtime_error("gpu_moe_bind_prefill_scratch: max_routes out of range");
    const bool any_lp = sc.lp_proj_hilo || sc.lp_y_gate || sc.lp_y_up || sc.lp_partial ||
                        sc.lp_hilo_down;
    if (any_lp) {
        if (!sc.lp_proj_hilo || !sc.lp_y_gate || !sc.lp_y_up || !sc.lp_partial ||
            !sc.lp_hilo_down)
            throw std::runtime_error("gpu_moe_bind_prefill_scratch: partial large binding");
        if (sc.lp_max_routes < 1 || sc.lp_max_routes > kMoeLargePassRoutes ||
            sc.lp_max_nall < 1 || sc.lp_max_nall > kMoeLargeMaxRoutes ||
            sc.lp_col_block != kMoeLargeColBlock)
            throw std::runtime_error("gpu_moe_bind_prefill_scratch: large scratch dims mismatch");
    }
    ws->pf_proj_hilo = sc.proj_hilo;
    ws->pf_y_gate = sc.y_gate;
    ws->pf_y_up = sc.y_up;
    ws->pf_partial = sc.partial;
    ws->pf_max_routes = sc.max_routes;
    ws->lp_proj_hilo = sc.lp_proj_hilo;
    ws->lp_y_gate = sc.lp_y_gate;
    ws->lp_y_up = sc.lp_y_up;
    ws->lp_partial = sc.lp_partial;
    ws->lp_hilo_down = sc.lp_hilo_down;
    ws->lp_max_routes = sc.lp_max_routes;
    ws->lp_max_nall = sc.lp_max_nall;
    ws->lp_col_block = sc.lp_col_block;
}

void gpu_moe_combine_add_wait_prefill_launch(GpuMoeContext& ctx,
                                             const float* partial_host_dev,
                                             const uint8_t* is_host_dev, const float* sh_gated,
                                             const ColdDoorbell* doorbell_dev,
                                             const int32_t* n_cold_dev, int mode, int T,
                                             float* out_dev, cudaStream_t stream, int of16) {
    auto* ws = ctx.ws;
    if (!ws || !ws->pf_partial) throw std::runtime_error("prefill scratch not bound");
    if (doorbell_dev) {
        subprof_begin("moe.cold_wait", stream);
        moe_wait_cold_kernel<<<1, 1, 0, stream>>>(
            const_cast<ColdDoorbell*>(doorbell_dev), n_cold_dev, mode);
        subprof_end("moe.cold_wait", stream);
    }
    subprof_begin("moe.combine_add", stream);
    const dim3 grid(16, T);
    moe_combine_add_map_kernel<<<grid, 32, 0, stream>>>(
        ws->pf_partial, partial_host_dev, is_host_dev, ws->orig_to_rank, sh_gated, T, of16,
        out_dev);
    subprof_end("moe.combine_add", stream);
}

// P5J: decode-workspace overlay bytes/rebind for the engine prefill arena.
static size_t moe_align256(size_t v) { return (v + 255ull) & ~255ull; }

uint64_t gpu_moe_overlay_bytes(const GpuMoeContext& ctx) {
    if (!ctx.ws) return 0;
    const auto* ws = ctx.ws;
    (void)ws;
    uint64_t total = 0;
    total += moe_align256(size_t(kMoeMaxRoutes) * 2048 * sizeof(float)) * 2;
    total += moe_align256(size_t(kMoeMaxRoutes) * 512 * sizeof(float));
    total += moe_align256(size_t(kMoeMaxRoutes + 1) * kHiLoGateWords * sizeof(uint32_t)) * 2;
    total += moe_align256(size_t(kMoeMaxRoutes + 1) * kHiLoDownWords * sizeof(uint32_t));
    total += moe_align256(size_t(kMoeMaxRoutes) * 512 * sizeof(float)) * 2;
    total += moe_align256(size_t(kMoeMaxRoutes) * 2048 * sizeof(float));
    total += moe_align256(size_t(kMoeMaxRoutes) * kT1GateUpSplits * 512 * sizeof(float)) * 2;
    total += moe_align256((size_t(kMoeMaxRoutes) * kT1DownSplits * 2048 + 512) * sizeof(float));
    total += moe_align256(size_t(kMoeMaxRoutes) * 2048 * sizeof(float));
    return total;
}

void* gpu_moe_overlay_rebind(GpuMoeContext& ctx, void* base_in) {
    if (!ctx.ws) return base_in;
    auto* ws = ctx.ws;
    if (ws->overlay_owned) return base_in;
    uint8_t* base = reinterpret_cast<uint8_t*>(base_in);
    size_t off = 0;
    auto take = [&](size_t bytes) -> void* {
        off = moe_align256(off);
        void* p = base + off;
        off += bytes;
        return p;
    };
    void* p_xg = take(size_t(kMoeMaxRoutes) * 2048 * sizeof(float));
    void* p_xu = take(size_t(kMoeMaxRoutes) * 2048 * sizeof(float));
    void* p_xd = take(size_t(kMoeMaxRoutes) * 512 * sizeof(float));
    void* p_hg = take(size_t(kMoeMaxRoutes + 1) * kHiLoGateWords * sizeof(uint32_t));
    void* p_hu = take(size_t(kMoeMaxRoutes + 1) * kHiLoGateWords * sizeof(uint32_t));
    void* p_hd = take(size_t(kMoeMaxRoutes + 1) * kHiLoDownWords * sizeof(uint32_t));
    void* p_yg = take(size_t(kMoeMaxRoutes) * 512 * sizeof(float));
    void* p_yu = take(size_t(kMoeMaxRoutes) * 512 * sizeof(float));
    void* p_yd = take(size_t(kMoeMaxRoutes) * 2048 * sizeof(float));
    void* p_pg = take(size_t(kMoeMaxRoutes) * kT1GateUpSplits * 512 * sizeof(float));
    void* p_pu = take(size_t(kMoeMaxRoutes) * kT1GateUpSplits * 512 * sizeof(float));
    void* p_pd = take((size_t(kMoeMaxRoutes) * kT1DownSplits * 2048 + 512) * sizeof(float));
    void* p_part = take(size_t(kMoeMaxRoutes) * 2048 * sizeof(float));
    auto cf = [](auto*& p) {
        if (p) cudaFree(p);
        p = nullptr;
    };
    cf(ws->xrot_gate); cf(ws->xrot_up); cf(ws->xrot_down);
    cf(ws->hilo_gate); cf(ws->hilo_up); cf(ws->hilo_down);
    cf(ws->y_gate_h); cf(ws->y_up_h); cf(ws->y_down_h);
    cf(ws->pg_splits); cf(ws->pu_splits); cf(ws->pd_splits);
    cf(ws->partial_dev);
    ws->xrot_gate = reinterpret_cast<float*>(p_xg);
    ws->xrot_up = reinterpret_cast<float*>(p_xu);
    ws->xrot_down = reinterpret_cast<float*>(p_xd);
    ws->hilo_gate = reinterpret_cast<uint32_t*>(p_hg);
    ws->hilo_up = reinterpret_cast<uint32_t*>(p_hu);
    ws->hilo_down = reinterpret_cast<uint32_t*>(p_hd);
    ws->y_gate_h = reinterpret_cast<float*>(p_yg);
    ws->y_up_h = reinterpret_cast<float*>(p_yu);
    ws->y_down_h = reinterpret_cast<float*>(p_yd);
    ws->pg_splits = reinterpret_cast<float*>(p_pg);
    ws->pu_splits = reinterpret_cast<float*>(p_pu);
    ws->pd_splits = reinterpret_cast<float*>(p_pd);
    ws->partial_dev = reinterpret_cast<float*>(p_part);
    ws->overlay_owned = true;
    return base + moe_align256(off);
}

void gpu_moe_launch_prefill_dev(GpuMoeContext& ctx, const float* x_dev, int T,
                                cudaStream_t stream) {
    auto* ws = ctx.ws;
    if (!ws || !ws->pf_proj_hilo) throw std::runtime_error("prefill scratch not bound");
    // P5L-4: M>512 uses per-pass route counts <= 4096 (pf_max_routes) while
    // splitting the full M tokens across disjoint expert-range passes.
    const int max_routes = std::min(T * 8, ws->pf_max_routes);
    if (max_routes <= 0 || max_routes > ws->pf_max_routes)
        throw std::runtime_error("gpu_moe_launch_prefill_dev: T exceeds prefill scratch");
    const int pf_zero_row = ws->pf_max_routes;
    // Zero sentinel rows in the shared prefill scratch: the hilo padding row
    // for both gate and up MMA passes (pf_proj_hilo) and the aliased
    // hilo_down padding row (pf_y_gate row pf_max_routes).
    Q4_CUDA_TRY(cudaMemsetAsync(ws->pf_proj_hilo + size_t(pf_zero_row) * kHiLoGateWords, 0,
                                size_t(kHiLoGateWords) * sizeof(uint32_t), stream));
    Q4_CUDA_TRY(cudaMemsetAsync(ws->pf_y_gate + size_t(pf_zero_row) * 512, 0,
                                size_t(512) * sizeof(float), stream));
    const int rot_blocks = (max_routes * 16 + kWarpsPerBlock - 1) / kWarpsPerBlock;
    static int res_rot = 0;
    int rot_grid = resident_block_cap(rotate_inputs_hilo_proj_kernel<false>, res_rot);
    if (rot_grid > rot_blocks) rot_grid = rot_blocks;
    if (rot_grid < 1) rot_grid = 1;
    static int res_proj = 0;
    const int proj_blocks = resident_block_cap(grouped_proj_mma_kernel<true>, res_proj);
    // Gate pass: rotate gate into the single proj_hilo buffer, then gate MMA.
    subprof_begin("moe.rotate", stream);
    rotate_inputs_hilo_proj_kernel<false><<<rot_grid, 128, 0, stream>>>(
        x_dev, ctx.w.gate_suh, ws->route_slot, ws->route_token, ws->n_routes,
        ws->pf_proj_hilo);
    subprof_end("moe.rotate", stream);
    subprof_begin("moe.gate_up", stream);
    grouped_proj_mma_kernel<true><<<proj_blocks, 128, 0, stream>>>(
        ctx.w.gate_trellis, ws->pf_proj_hilo, ws->group_slot, ws->group_offset,
        ws->group_routes, ws->n_groups, ws->pf_y_gate, pf_zero_row);
    subprof_end("moe.gate_up", stream);
    // Up pass: reuse the same proj_hilo buffer for the up rotation + MMA.
    subprof_begin("moe.rotate", stream);
    rotate_inputs_hilo_proj_kernel<true><<<rot_grid, 128, 0, stream>>>(
        x_dev, ctx.w.up_suh, ws->route_slot, ws->route_token, ws->n_routes,
        ws->pf_proj_hilo);
    subprof_end("moe.rotate", stream);
    subprof_begin("moe.gate_up", stream);
    grouped_proj_mma_kernel<true><<<proj_blocks, 128, 0, stream>>>(
        ctx.w.up_trellis, ws->pf_proj_hilo, ws->group_slot, ws->group_offset,
        ws->group_routes, ws->n_groups, ws->pf_y_up, pf_zero_row);
    subprof_end("moe.gate_up", stream);
    // SwiGLU + FWHT epilogue in place: hilo_down aliases pf_y_gate.
    subprof_begin("moe.gate_up_epi", stream);
    grouped_gate_up_epilogue_hilo_prefill_kernel<<<max_routes, 128, 0, stream>>>(
        ws->pf_y_gate, ws->pf_y_up, ctx.w.gate_svh, ctx.w.up_svh, ctx.w.down_suh,
        ws->route_slot, ws->n_routes, reinterpret_cast<uint32_t*>(ws->pf_y_gate));
    subprof_end("moe.gate_up_epi", stream);
    // Down MMA writes rank-indexed partials into pf_partial (aliases proj_hilo).
    static int res_down = 0;
    const int down_blocks = resident_block_cap(grouped_down_mma_kernel<true>, res_down);
    subprof_begin("moe.down", stream);
    grouped_down_mma_kernel<true><<<down_blocks, 128, 0, stream>>>(
        ctx.w.down_trellis, reinterpret_cast<const uint32_t*>(ws->pf_y_gate),
        ws->group_slot, ws->group_offset, ws->group_routes, ws->n_groups,
        ws->pf_partial, pf_zero_row);
    subprof_end("moe.down", stream);
    subprof_begin("moe.down_epi", stream);
    grouped_down_epilogue_rank_kernel<<<max_routes * 4, 128, 0, stream>>>(
        ws->pf_partial, ctx.w.down_svh, ws->route_slot, ws->route_weight, ws->n_routes);
    subprof_end("moe.down_epi", stream);
}

}  // namespace q4
