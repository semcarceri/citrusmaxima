// Mistral 5 Nano (NemoChonk 95B-A7B) CUDA backend implementation.
// See experiments/mistral5/GPU_DESIGN.md for the architecture and memory plan.
#include "m5/m5_gpu.h"

#include "m5/m5_cuda_quant.cuh"
#include "m5/m5_fast_kernels.cuh"
#include "m5/m5_fast_head.cuh"
#include "m5/m5_fast_attn.cuh"
#include "m5/m5_fast_kv.cuh"
#include "m5/m5_fast_q4t.cuh"
#include "m5/m5_fast_head_q4t.cuh"
#include "m5/m5_kv_vmm.h"
#include "m5/m5_host_avx512.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <sched.h>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include <math_constants.h>
#include <cuda_fp16.h>

namespace q81 = m5::fast::q81;

namespace m5 {

namespace {

constexpr int kH = 3072;
constexpr int kNG = 24;
constexpr int kKD = 128;
constexpr int kVD = 64;
constexpr int kR = 3;
constexpr int kQDim = kNG * kKD;                  // 3072
constexpr int kKDim = kNG * kR * kKD;             // 9216
constexpr int kVDim = kNG * kR * kVD;             // 4608
constexpr int kGDim = kNG * kVD;                  // 1536
constexpr int kConvCh = kQDim + kKDim + kVDim;    // 16896
constexpr int kQHeads = 16;
constexpr int kHeadDim = 256;
constexpr int kKVDim = 2 * kHeadDim;              // 512
constexpr int kIdxHeads = 4;
constexpr int kIdxDim = 128;
constexpr int kIdxTopK = 2048;
constexpr int kExperts = 512;
constexpr int kTopK = 10;
constexpr int kLatent = 768;
constexpr int kExpertHidden = 4096;
constexpr int kDenseFFN = 12288;
constexpr int kAttnSplits = 8;
constexpr int kAttnPartStride = kHeadDim + 2;     // 256 + (m,l)

static_assert(kGDim == kQDim / 2, "geometry");

#define M5_CUDA_CHECK(expr)                                                              \
    do {                                                                                 \
        cudaError_t m5_err_ = (expr);                                                    \
        if (m5_err_ != cudaSuccess) {                                                    \
            throw std::runtime_error(std::string(#expr " failed: ") +                    \
                                     cudaGetErrorString(m5_err_));                       \
        }                                                                                \
    } while (0)

__device__ __forceinline__ float warp_sum_f(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ double warp_sum_d(double v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

// Block-wide sum of a double; blockDim must be a multiple of 32. Caller must
// not reuse `sh` until after all threads have consumed the return value
// (insert __syncthreads() before a second call in the same kernel).
__device__ __forceinline__ double block_sum_d(double v, double* sh) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_sum_d(v);
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        double t = 0.0;
        const int nw = blockDim.x >> 5;
        for (int w = 0; w < nw; ++w) t += sh[w];
        sh[0] = t;
    }
    __syncthreads();
    return sh[0];
}

// ---------------------------------------------------------------------------
// Basic kernels
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256) bcast_emb_kernel(const float* __restrict__ emb,
                                                        float* __restrict__ streams) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3 * kH) return;
    streams[i] = emb[i % kH];
}

__global__ void __launch_bounds__(256) copy_kernel(const float* __restrict__ src,
                                                   float* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

__global__ void __launch_bounds__(256) add_kernel(const float* __restrict__ a,
                                                  const float* __restrict__ b,
                                                  float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

__global__ void __launch_bounds__(256) clamp_relu2_kernel(float* __restrict__ v, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float c = 16.0f * tanhf(v[i] / 16.0f);
    if (c < 0.0f) c = 0.0f;
    v[i] = c * c;
}

// Batched routed-expert MoE kernels: all top-k experts share one launch.
struct ExpertBatch {
    const uint8_t* up[kTopK];
    const uint8_t* down[kTopK];
    uint64_t up_row_bytes;
    uint64_t down_row_bytes;
    float w[kTopK];
};

template <int TYPE>
__global__ void __launch_bounds__(256) moe_up_batch_kernel(ExpertBatch b,
                                                           const float* __restrict__ x,
                                                           float* __restrict__ y) {
    constexpr int BE = cu::BlockInfo<TYPE>::kElems;
    constexpr int BB = cu::BlockInfo<TYPE>::kBytes;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int k = blockIdx.y;
    const int row = blockIdx.x * 8 + warp;
    if (row >= kExpertHidden) return;
    const uint8_t* wr = b.up[k] + uint64_t(row) * b.up_row_bytes;
    const int nb = kLatent / BE;
    float acc = 0.f;
    for (int blk = 0; blk < nb; ++blk) {
        acc += cu::quant_block_dot<TYPE>(wr + blk * BB, x + blk * BE, lane);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) y[k * kExpertHidden + row] = cu::clamp_relu2_scalar(acc);
}

template <int TYPE>
__global__ void __launch_bounds__(256) moe_down_batch_kernel(ExpertBatch b,
                                                             const float* __restrict__ x,
                                                             float* __restrict__ y) {
    constexpr int BE = cu::BlockInfo<TYPE>::kElems;
    constexpr int BB = cu::BlockInfo<TYPE>::kBytes;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int k = blockIdx.y;
    const int row = blockIdx.x * 8 + warp;
    if (row >= kLatent) return;
    const uint8_t* wr = b.down[k] + uint64_t(row) * b.down_row_bytes;
    const float* xa = x + size_t(k) * kExpertHidden;
    const int nb = kExpertHidden / BE;
    float acc = 0.f;
    for (int blk = 0; blk < nb; ++blk) {
        acc += cu::quant_block_dot<TYPE>(wr + blk * BB, xa + blk * BE, lane);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) y[k * kLatent + row] = b.w[k] * acc;
}

__global__ void __launch_bounds__(256) moe_reduce_kernel(const float* __restrict__ edown,
                                                         float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kLatent) return;
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < kTopK; ++k) s += edown[k * kLatent + i];
    out[i] = s;
}


constexpr int kMaxBatch = 8;
constexpr int kMaxAssign = kMaxBatch * kTopK;  // 80
constexpr int kNllParts = 32;

// Split-row log-sum-exp for NLL scoring: each block handles one vocab slice of
// one batch row; part[(m*S+s)*2 + 0/1] = (local max, sum exp(x-max)).
__global__ void nll_partial_kernel(const float* __restrict__ logits, int V,
                                   double* __restrict__ part) {
    const int m = int(blockIdx.x);
    const int s = int(blockIdx.y);
    const int S = int(gridDim.y);
    const int tid = int(threadIdx.x);
    const int nthr = int(blockDim.x);
    const int64_t start = int64_t(V) * s / S;
    const int64_t end = int64_t(V) * (s + 1) / S;
    const float* row = logits + size_t(m) * size_t(V);
    float mx = -CUDART_INF_F;
    for (int64_t i = start + tid; i < end; i += nthr) mx = fmaxf(mx, row[i]);
    __shared__ float shf[256];
    shf[tid] = mx;
    __syncthreads();
    for (int st = nthr / 2; st > 0; st >>= 1) {
        if (tid < st) shf[tid] = fmaxf(shf[tid], shf[tid + st]);
        __syncthreads();
    }
    mx = shf[0];
    double sm = 0.0;
    for (int64_t i = start + tid; i < end; i += nthr)
        sm += double(expf(row[i] - mx));
    __shared__ double shd[256];
    shd[tid] = sm;
    __syncthreads();
    for (int st = nthr / 2; st > 0; st >>= 1) {
        if (tid < st) shd[tid] += shd[tid + st];
        __syncthreads();
    }
    if (tid == 0) {
        part[(size_t(m) * S + s) * 2] = double(mx);
        part[(size_t(m) * S + s) * 2 + 1] = shd[0];
    }
}

__global__ void nll_merge_kernel(const double* __restrict__ part, int M, int S,
                                 const float* __restrict__ logits, int V,
                                 const int32_t* __restrict__ targets,
                                 double* __restrict__ out) {
    const int m = int(threadIdx.x);
    if (m >= M) return;
    double mx = part[size_t(m) * S * 2];
    for (int s = 1; s < S; ++s) mx = fmax(mx, part[(size_t(m) * S + s) * 2]);
    double sm = 0.0;
    for (int s = 0; s < S; ++s)
        sm += part[(size_t(m) * S + s) * 2 + 1] *
              exp(part[(size_t(m) * S + s) * 2] - mx);
    const double lse = mx + log(sm);
    const double tl = double(logits[size_t(m) * size_t(V) + size_t(targets[m])]);
    out[m] = lse - tl;
}

struct ExpertAssignBatch {
    const uint8_t* up[kMaxAssign];
    const uint8_t* down[kMaxAssign];
    int16_t tok[kMaxAssign];
    float w[kMaxAssign];
    uint64_t up_row_bytes;
    uint64_t down_row_bytes;
    int32_t n;
};

template <int TYPE>
__global__ void __launch_bounds__(256) moe_up_assign_kernel(ExpertAssignBatch b,
                                                            const float* __restrict__ x,
                                                            float* __restrict__ y) {
    constexpr int BE = cu::BlockInfo<TYPE>::kElems;
    constexpr int BB = cu::BlockInfo<TYPE>::kBytes;
    const int a = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 8 + warp;
    if (row >= kExpertHidden) return;
    const uint8_t* wr = b.up[a] + uint64_t(row) * b.up_row_bytes;
    const float* xa = x + size_t(int(b.tok[a])) * kLatent;
    const int nb = kLatent / BE;
    float acc = 0.f;
    for (int blk = 0; blk < nb; ++blk)
        acc += cu::quant_block_dot<TYPE>(wr + blk * BB, xa + blk * BE, lane);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) y[size_t(a) * kExpertHidden + row] = cu::clamp_relu2_scalar(acc);
}

template <int TYPE>
__global__ void __launch_bounds__(256) moe_down_assign_kernel(ExpertAssignBatch b,
                                                              const float* __restrict__ x,
                                                              float* __restrict__ y) {
    constexpr int BE = cu::BlockInfo<TYPE>::kElems;
    constexpr int BB = cu::BlockInfo<TYPE>::kBytes;
    const int a = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 8 + warp;
    if (row >= kLatent) return;
    const uint8_t* wr = b.down[a] + uint64_t(row) * b.down_row_bytes;
    const float* xa = x + size_t(a) * kExpertHidden;
    const int nb = kExpertHidden / BE;
    float acc = 0.f;
    for (int blk = 0; blk < nb; ++blk)
        acc += cu::quant_block_dot<TYPE>(wr + blk * BB, xa + blk * BE, lane);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) y[size_t(a) * kLatent + row] = b.w[a] * acc;
}

// Grouped/deduplicated expert hit kernels: identical experts across tokens
// in a verify batch are loaded/decoded once and dotted against each member
// token. Results are written at the original per-assignment slots so the
// existing reduce/scatter kernels and accumulation order are unchanged.
struct ExpertGroupAssign {
    const uint8_t* up[kMaxAssign];
    const uint8_t* down[kMaxAssign];
    int32_t off[kMaxAssign];
    int32_t cnt[kMaxAssign];
    int16_t mtok[kMaxAssign];
    int16_t ma[kMaxAssign];
    float mw[kMaxAssign];
    uint64_t up_row_bytes;
    uint64_t down_row_bytes;
    int32_t ngroups;
    int32_t nmembers;
};

// Exact grouped GPU hit kernels for verify batches M=2..4. Identical routed
// experts across batch tokens decode their weights once and reuse the exact
// quant_block_dot_pair arithmetic (bit-identical to per-token plain math).
// Members are gathered contiguously per group in xg (member-major).
struct GroupGather {
    const float* src;
    float* dst;
    int16_t tok[kMaxAssign];
    int32_t n;
    int32_t width;
};

__global__ void __launch_bounds__(256) gather_group_rows_kernel(GroupGather g) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= g.n * g.width) return;
    const int m = idx / g.width;
    const int i = idx - m * g.width;
    g.dst[idx] = g.src[size_t(g.tok[m]) * g.width + i];
}

template <int TYPE, int TT>
__device__ __forceinline__ void moe_up_group_exact_body(
    const uint8_t* up, uint64_t up_rb, const float* xg, int off, int64_t r0,
    bool has1, int lane, float* __restrict__ y) {
    constexpr int BE = cu::BlockInfo<TYPE>::kElems;
    constexpr int BB = cu::BlockInfo<TYPE>::kBytes;
    const uint8_t* wr0 = up + uint64_t(r0) * up_rb;
    const uint8_t* wr1 = wr0 + up_rb;
    const int nb = kLatent / BE;
    float a0[TT], a1[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) { a0[t] = 0.f; a1[t] = 0.f; }
    for (int blk = 0; blk < nb; ++blk) {
        float o0[TT], o1[TT];
        cu::quant_block_dot_pair<TYPE, TT>(
            wr0 + blk * BB, wr1 + blk * BB, xg + blk * BE, kLatent, lane, has1, o0, o1);
#pragma unroll
        for (int t = 0; t < TT; ++t) { a0[t] += o0[t]; a1[t] += o1[t]; }
    }
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        float a = a0[t], c = a1[t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            a += __shfl_xor_sync(0xffffffffu, a, o);
            if (has1) c += __shfl_xor_sync(0xffffffffu, c, o);
        }
        if (lane == 0) {
            y[size_t(off + t) * kExpertHidden + r0] = cu::clamp_relu2_scalar(a);
            if (has1)
                y[size_t(off + t) * kExpertHidden + r0 + 1] = cu::clamp_relu2_scalar(c);
        }
    }
}

template <int TYPE>
__global__ void __launch_bounds__(256) moe_up_group_exact_kernel(
    ExpertGroupAssign b, const float* __restrict__ xg, float* __restrict__ y) {
    const int g = blockIdx.y;
    if (g >= b.ngroups) return;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t r0 = (int64_t(blockIdx.x) * 8 + warp) * 2;
    if (r0 >= kExpertHidden) return;
    const bool has1 = r0 + 1 < kExpertHidden;
    const int off = b.off[g], cnt = b.cnt[g];
    const float* xp = xg + size_t(off) * kLatent;
    if (cnt == 1) {
        moe_up_group_exact_body<TYPE, 1>(b.up[g], b.up_row_bytes, xp, off, r0, has1, lane, y);
    } else if (cnt == 2) {
        moe_up_group_exact_body<TYPE, 2>(b.up[g], b.up_row_bytes, xp, off, r0, has1, lane, y);
    } else if (cnt == 3) {
        moe_up_group_exact_body<TYPE, 3>(b.up[g], b.up_row_bytes, xp, off, r0, has1, lane, y);
    } else if (cnt == 4) {
        moe_up_group_exact_body<TYPE, 4>(b.up[g], b.up_row_bytes, xp, off, r0, has1, lane, y);
    }
}

template <int TYPE, int TT>
__device__ __forceinline__ void moe_down_group_exact_body(
    const ExpertGroupAssign& b, int g, const float* xg, int off, int64_t r0,
    bool has1, int lane, float* __restrict__ y) {
    constexpr int BE = cu::BlockInfo<TYPE>::kElems;
    constexpr int BB = cu::BlockInfo<TYPE>::kBytes;
    const uint8_t* wr0 = b.down[g] + uint64_t(r0) * b.down_row_bytes;
    const uint8_t* wr1 = wr0 + b.down_row_bytes;
    const int nb = kExpertHidden / BE;
    float a0[TT], a1[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) { a0[t] = 0.f; a1[t] = 0.f; }
    for (int blk = 0; blk < nb; ++blk) {
        float o0[TT], o1[TT];
        cu::quant_block_dot_pair<TYPE, TT>(
            wr0 + blk * BB, wr1 + blk * BB, xg + blk * BE, kExpertHidden, lane, has1, o0, o1);
#pragma unroll
        for (int t = 0; t < TT; ++t) { a0[t] += o0[t]; a1[t] += o1[t]; }
    }
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        float a = a0[t], c = a1[t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            a += __shfl_xor_sync(0xffffffffu, a, o);
            if (has1) c += __shfl_xor_sync(0xffffffffu, c, o);
        }
        if (lane == 0) {
            const int a_idx = int(b.ma[off + t]);
            const float w = b.mw[off + t];
            y[size_t(a_idx) * kLatent + r0] = w * a;
            if (has1) y[size_t(a_idx) * kLatent + r0 + 1] = w * c;
        }
    }
}

template <int TYPE>
__global__ void __launch_bounds__(256) moe_down_group_exact_kernel(
    ExpertGroupAssign b, const float* __restrict__ xg, float* __restrict__ y) {
    const int g = blockIdx.y;
    if (g >= b.ngroups) return;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t r0 = (int64_t(blockIdx.x) * 8 + warp) * 2;
    if (r0 >= kLatent) return;
    const bool has1 = r0 + 1 < kLatent;
    const int off = b.off[g], cnt = b.cnt[g];
    const float* xp = xg + size_t(off) * kExpertHidden;
    if (cnt == 1) {
        moe_down_group_exact_body<TYPE, 1>(b, g, xp, off, r0, has1, lane, y);
    } else if (cnt == 2) {
        moe_down_group_exact_body<TYPE, 2>(b, g, xp, off, r0, has1, lane, y);
    } else if (cnt == 3) {
        moe_down_group_exact_body<TYPE, 3>(b, g, xp, off, r0, has1, lane, y);
    } else if (cnt == 4) {
        moe_down_group_exact_body<TYPE, 4>(b, g, xp, off, r0, has1, lane, y);
    }
}

__global__ void __launch_bounds__(256) moe_scatter_kernel(const float* __restrict__ edown,
                                                          float* __restrict__ out, int M) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * kLatent) return;
    const int t = idx / kLatent;
    const int i = idx - t * kLatent;
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < kTopK; ++k) s += edown[(t * kTopK + k) * kLatent + i];
    out[idx] = s;
}

struct ReduceHits {
    int16_t tok[kMaxAssign];
    int32_t n;
};

__global__ void __launch_bounds__(256) moe_hits_reduce_kernel(const float* __restrict__ edown,
                                                              ReduceHits rm,
                                                              float* __restrict__ out, int M) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * kLatent) return;
    const int t = idx / kLatent;
    const int i = idx - t * kLatent;
    float s = out[idx];
    for (int a = 0; a < rm.n; ++a) {
        if (int(rm.tok[a]) == t) s += edown[size_t(a) * kLatent + i];
    }
    out[idx] = s;
}

__global__ void __launch_bounds__(512) router_topk_kernel(
    const float* __restrict__ glog, const float* __restrict__ bias,
    int32_t* __restrict__ ids, float* __restrict__ wts, float routed_scale) {
    __shared__ float sval[512];
    __shared__ float sv[16];
    __shared__ int si[16];
    __shared__ int chosen[10];
    const int t = threadIdx.x;
    sval[t] = 1.0f / (1.0f + expf(-glog[t])) + bias[t];
    const int lane = t & 31;
    const int warp = t >> 5;
    for (int k = 0; k < 10; ++k) {
        float bv = sval[t];
        int bi = t;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            sv[warp] = bv;
            si[warp] = bi;
        }
        __syncthreads();
        if (t == 0) {
            float best = sv[0];
            int bidx = si[0];
            for (int w = 1; w < 16; ++w) {
                if (sv[w] > best || (sv[w] == best && si[w] < bidx)) {
                    best = sv[w];
                    bidx = si[w];
                }
            }
            chosen[k] = bidx;
            sval[bidx] = -CUDART_INF_F;
        }
        __syncthreads();
    }
    if (t == 0) {
        float wsum = 0.f;
        float ws[10];
        for (int k = 0; k < 10; ++k) {
            ws[k] = 1.0f / (1.0f + expf(-glog[chosen[k]]));
            wsum += ws[k];
        }
        if (wsum < 6.103515625e-5f) wsum = 6.103515625e-5f;
        for (int k = 0; k < 10; ++k) {
            ids[k] = chosen[k];
            wts[k] = ws[k] / wsum * routed_scale;
        }
    }
}

__global__ void __launch_bounds__(256) scale_kernel(float* __restrict__ x, int n, float s) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= s;
}

__global__ void __launch_bounds__(256) sum_debug_kernel(const float* __restrict__ x, int n,
                                                        double* __restrict__ out) {
    __shared__ double shd[8];
    double s = 0.0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += double(x[i]);
    s = warp_sum_d(s);
    if ((threadIdx.x & 31) == 0) shd[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        double t = 0.0;
        for (int w = 0; w < int(blockDim.x >> 5); ++w) t += shd[w];
        out[0] = t;
    }
}

// wide_read: out = RMSNorm(sum_s read[s]*streams[s], norm_w, eps)
__global__ void __launch_bounds__(256) wide_read_rms_kernel(
    const float* __restrict__ streams, const float* __restrict__ read3,
    const float* __restrict__ norm_w, int H, float eps, float* __restrict__ out) {
    __shared__ float sx[kH];
    __shared__ double shd[8];
    const int tid = threadIdx.x;
    const float r0 = read3[0], r1 = read3[1], r2 = read3[2];
    double ss = 0.0;
    for (int i = tid; i < H; i += 256) {
        float v = r0 * streams[i] + r1 * streams[H + i] + r2 * streams[2 * H + i];
        sx[i] = v;
        ss += double(v) * double(v);
    }
    const double total = block_sum_d(ss, shd);
    const float inv = 1.0f / sqrtf(float(total / double(H)) + eps);
    for (int i = tid; i < H; i += 256) out[i] = sx[i] * inv * norm_w[i];
}

__global__ void __launch_bounds__(256) wide_write_kernel(
    float* __restrict__ streams, const float* __restrict__ mix9,
    const float* __restrict__ write3, const float* __restrict__ update, int H) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H) return;
    const float s0 = streams[i], s1 = streams[H + i], s2 = streams[2 * H + i];
    streams[i] = mix9[0] * s0 + mix9[1] * s1 + mix9[2] * s2 + write3[0] * update[i];
    streams[H + i] = mix9[3] * s0 + mix9[4] * s1 + mix9[5] * s2 + write3[1] * update[i];
    streams[2 * H + i] = mix9[6] * s0 + mix9[7] * s1 + mix9[8] * s2 + write3[2] * update[i];
}

__global__ void __launch_bounds__(256) rmsnorm_kernel(const float* __restrict__ x,
                                                      const float* __restrict__ w, int N,
                                                      float eps, float* __restrict__ y) {
    __shared__ float sx[kH];
    __shared__ double shd[8];
    const int tid = threadIdx.x;
    double ss = 0.0;
    for (int i = tid; i < N; i += 256) {
        const float v = x[i];
        sx[i] = v;
        ss += double(v) * double(v);
    }
    const double total = block_sum_d(ss, shd);
    const float inv = 1.0f / sqrtf(float(total / double(N)) + eps);
    for (int i = tid; i < N; i += 256) y[i] = sx[i] * inv * w[i];
}

__global__ void __launch_bounds__(256) layernorm_kernel(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
    int N, float eps, float* __restrict__ y) {
    __shared__ float sx[kH];
    __shared__ double shd[8];
    const int tid = threadIdx.x;
    double sum = 0.0;
    for (int i = tid; i < N; i += 256) {
        const float v = x[i];
        sx[i] = v;
        sum += double(v);
    }
    const double total = block_sum_d(sum, shd);
    const double mean = total / double(N);
    __syncthreads();
    double var = 0.0;
    for (int i = tid; i < N; i += 256) {
        const double d = double(sx[i]) - mean;
        var += d * d;
    }
    const double vtot = block_sum_d(var, shd);
    const float inv = 1.0f / sqrtf(float(vtot / double(N)) + eps);
    const float meanf = float(mean);
    for (int i = tid; i < N; i += 256) y[i] = (sx[i] - meanf) * inv * w[i] + b[i];
}


__global__ void __launch_bounds__(256) bcast_emb_batch_kernel(
    const float* __restrict__ emb_b, float* __restrict__ streams_b, int M) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * 3 * kH) return;
    const int t = i / (3 * kH);
    const int j = i - t * (3 * kH);
    streams_b[i] = emb_b[t * kH + (j % kH)];
}

__global__ void __launch_bounds__(256) wide_read_rms_batch_kernel(
    const float* __restrict__ streams_b, const float* __restrict__ read3,
    const float* __restrict__ norm_w, int M, int H, float eps,
    float* __restrict__ out_b) {
    const int t = blockIdx.x;
    if (t >= M) return;
    __shared__ float sx[kH];
    __shared__ double shd[8];
    const int tid = threadIdx.x;
    const float* streams = streams_b + size_t(t) * 3 * H;
    float* out = out_b + size_t(t) * H;
    const float r0 = read3[0], r1 = read3[1], r2 = read3[2];
    double ss = 0.0;
    for (int i = tid; i < H; i += 256) {
        const float v = r0 * streams[i] + r1 * streams[H + i] + r2 * streams[2 * H + i];
        sx[i] = v;
        ss += double(v) * double(v);
    }
    const double total = block_sum_d(ss, shd);
    const float inv = 1.0f / sqrtf(float(total / double(H)) + eps);
    for (int i = tid; i < H; i += 256) out[i] = sx[i] * inv * norm_w[i];
}

__global__ void __launch_bounds__(256) wide_write_batch_kernel(
    float* __restrict__ streams_b, const float* __restrict__ mix9,
    const float* __restrict__ write3, const float* __restrict__ update_b, int M, int H) {
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= M * H) return;
    const int t = gid / H;
    const int i = gid - t * H;
    float* streams = streams_b + size_t(t) * 3 * H;
    const float* update = update_b + size_t(t) * H;
    const float s0 = streams[i], s1 = streams[H + i], s2 = streams[2 * H + i];
    streams[i] = mix9[0] * s0 + mix9[1] * s1 + mix9[2] * s2 + write3[0] * update[i];
    streams[H + i] = mix9[3] * s0 + mix9[4] * s1 + mix9[5] * s2 + write3[1] * update[i];
    streams[2 * H + i] = mix9[6] * s0 + mix9[7] * s1 + mix9[8] * s2 + write3[2] * update[i];
}

__global__ void __launch_bounds__(256) rmsnorm_batch_kernel(
    const float* __restrict__ x_b, const float* __restrict__ w, int M, int N, float eps,
    float* __restrict__ y_b) {
    const int t = blockIdx.x;
    if (t >= M) return;
    __shared__ float sx[kH];
    __shared__ double shd[8];
    const int tid = threadIdx.x;
    const float* x = x_b + size_t(t) * N;
    float* y = y_b + size_t(t) * N;
    double ss = 0.0;
    for (int i = tid; i < N; i += 256) {
        const float v = x[i];
        sx[i] = v;
        ss += double(v) * double(v);
    }
    const double total = block_sum_d(ss, shd);
    const float inv = 1.0f / sqrtf(float(total / double(N)) + eps);
    for (int i = tid; i < N; i += 256) y[i] = sx[i] * inv * w[i];
}

__global__ void __launch_bounds__(256) layernorm_batch_kernel(
    const float* __restrict__ x_b, const float* __restrict__ w, const float* __restrict__ b,
    int M, int N, float eps, float* __restrict__ y_b) {
    const int t = blockIdx.x;
    if (t >= M) return;
    __shared__ float sx[kH];
    __shared__ double shd[8];
    const int tid = threadIdx.x;
    const float* x = x_b + size_t(t) * N;
    float* y = y_b + size_t(t) * N;
    double sum = 0.0;
    for (int i = tid; i < N; i += 256) {
        const float v = x[i];
        sx[i] = v;
        sum += double(v);
    }
    const double total = block_sum_d(sum, shd);
    const double mean = total / double(N);
    __syncthreads();
    double var = 0.0;
    for (int i = tid; i < N; i += 256) {
        const double d = double(sx[i]) - mean;
        var += d * d;
    }
    const double vtot = block_sum_d(var, shd);
    const float inv = 1.0f / sqrtf(float(vtot / double(N)) + eps);
    const float meanf = float(mean);
    for (int i = tid; i < N; i += 256) y[i] = (sx[i] - meanf) * inv * w[i] + b[i];
}

__global__ void __launch_bounds__(256) argmax_rows_kernel(const float* __restrict__ logits,
                                                          int V, int32_t* __restrict__ out) {
    const int row = blockIdx.x;
    const float* p = logits + size_t(row) * V;
    float best = -CUDART_INF_F;
    int bidx = 0x7fffffff;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        const float v = p[i];
        if (v > best || (v == best && i < bidx)) {
            best = v;
            bidx = i;
        }
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best, off);
        const int oi = __shfl_xor_sync(0xffffffffu, bidx, off);
        if (ov > best || (ov == best && oi < bidx)) {
            best = ov;
            bidx = oi;
        }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    if (lane == 0) {
        sv[warp] = best;
        si[warp] = bidx;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float b = -CUDART_INF_F;
        int bi = 0x7fffffff;
        for (int w = 0; w < int(blockDim.x >> 5); ++w) {
            if (sv[w] > b || (sv[w] == b && si[w] < bi)) {
                b = sv[w];
                bi = si[w];
            }
        }
        out[row] = bi;
    }
}

constexpr int kArgmaxBlocks = 256;
__global__ void __launch_bounds__(256) argmax_part_kernel(const float* __restrict__ p, int V,
                                                          float* __restrict__ pv,
                                                          int32_t* __restrict__ pi) {
    const int block = blockIdx.x;
    float best = -CUDART_INF_F;
    int bidx = 0x7fffffff;
    for (int i = block * 256 + threadIdx.x; i < V; i += kArgmaxBlocks * 256) {
        const float v = p[i];
        if (v > best || (v == best && i < bidx)) {
            best = v;
            bidx = i;
        }
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best, off);
        const int oi = __shfl_xor_sync(0xffffffffu, bidx, off);
        if (ov > best || (ov == best && oi < bidx)) {
            best = ov;
            bidx = oi;
        }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    if (lane == 0) {
        sv[warp] = best;
        si[warp] = bidx;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float b = -CUDART_INF_F;
        int bi = 0x7fffffff;
        for (int w = 0; w < 8; ++w) {
            if (sv[w] > b || (sv[w] == b && si[w] < bi)) {
                b = sv[w];
                bi = si[w];
            }
        }
        pv[block] = b;
        pi[block] = bi;
    }
}

__global__ void __launch_bounds__(256) argmax_merge_kernel(const float* __restrict__ pv,
                                                           const int32_t* __restrict__ pi,
                                                           int nblk, int32_t* out) {
    float best = -CUDART_INF_F;
    int bidx = 0x7fffffff;
    for (int i = threadIdx.x; i < nblk; i += blockDim.x) {
        const float v = pv[i];
        const int idx = pi[i];
        if (v > best || (v == best && idx < bidx)) {
            best = v;
            bidx = idx;
        }
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best, off);
        const int oi = __shfl_xor_sync(0xffffffffu, bidx, off);
        if (ov > best || (ov == best && oi < bidx)) {
            best = ov;
            bidx = oi;
        }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    if (lane == 0) {
        sv[warp] = best;
        si[warp] = bidx;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float b = -CUDART_INF_F;
        int bi = 0x7fffffff;
        for (int w = 0; w < 8; ++w) {
            if (sv[w] > b || (sv[w] == b && si[w] < bi)) {
                b = sv[w];
                bi = si[w];
            }
        }
        out[0] = bi;
    }
}

// ---------------------------------------------------------------------------
// GDP (gated delta product) kernels
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256) conv_silu_kernel(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ conv_w, float* __restrict__ hist,
    float* __restrict__ mixed) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= kConvCh) return;
    float cur;
    if (ch < kQDim)
        cur = q[ch];
    else if (ch < kQDim + kKDim)
        cur = k[ch - kQDim];
    else
        cur = v[ch - kQDim - kKDim];
    const float* w = conv_w + size_t(ch) * 4;
    const float h0 = hist[ch];
    const float h1 = hist[kConvCh + ch];
    const float h2 = hist[2 * kConvCh + ch];
    const float acc = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * cur;
    mixed[ch] = acc / (1.0f + expf(-acc));
    hist[ch] = h1;
    hist[kConvCh + ch] = h2;
    hist[2 * kConvCh + ch] = cur;
}

// L2 normalize 128-dim segments (q heads then k updates x heads), eps 1e-6.
__global__ void __launch_bounds__(32) l2norm_kernel(float* __restrict__ v, int nseg) {
    const int seg = blockIdx.x;
    if (seg >= nseg) return;
    const int lane = threadIdx.x;
    float* p = v + size_t(seg) * kKD;
    double ss = 0.0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float x = p[lane * 4 + k];
        ss += double(x) * double(x);
    }
    ss = warp_sum_d(ss);
    const float inv = 1.0f / sqrtf(float(ss) + 1e-6f);
#pragma unroll
    for (int k = 0; k < 4; ++k) p[lane * 4 + k] *= inv;
}

__global__ void __launch_bounds__(256) gdn_recur_kernel(
    float* __restrict__ Sbase, const float* __restrict__ mixed,
    const float* __restrict__ gate, const float* __restrict__ alpha,
    const float* __restrict__ beta, const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_dt, const float* __restrict__ norm_w,
    float* __restrict__ orecur, float eps, double* __restrict__ dbg) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float* Sg = Sbase + size_t(h) * (kVD * kKD);
    __shared__ __align__(16) float sS[kVD * kKD];
    __shared__ __align__(16) float sk[kKD];
    __shared__ __align__(16) float sq[kKD];
    __shared__ float so[kVD];
    __shared__ float sdec;
    __shared__ double shd[8];
    if (tid == 0) {
        const float x = alpha[h] + ssm_dt[h];
        const float sp = x > 20.f ? x : (x < -20.f ? expf(x) : log1pf(expf(x)));
        sdec = expf(ssm_a[h] * sp);
    }
    __syncthreads();
    const float dec = sdec;
    for (int i = tid * 4; i < kVD * kKD; i += 256 * 4) {
        float4 s = *reinterpret_cast<const float4*>(Sg + i);
        s.x *= dec;
        s.y *= dec;
        s.z *= dec;
        s.w *= dec;
        *reinterpret_cast<float4*>(sS + i) = s;
    }
    __syncthreads();
    const float* qp = mixed + size_t(h) * kKD;
    const float* kp = mixed + kQDim;
    const float* vp = mixed + kQDim + kKDim;
    for (int u = 0; u < kR; ++u) {
        const float* k = kp + size_t(u * kNG + h) * kKD;
        const float* v = vp + size_t(u * kNG + h) * kVD;
        if (tid < kKD) sk[tid] = k[tid];
        const float bval = beta[size_t(u * kNG + h)];
        const float bt = 1.0f / (1.0f + expf(-bval));
        __syncthreads();
        for (int j = warp; j < kVD; j += 8) {
            float* Sr = sS + size_t(j) * kKD;
            const float4 s0 = *reinterpret_cast<const float4*>(Sr + lane * 4);
            const float4 k0 = *reinterpret_cast<const float4*>(sk + lane * 4);
            float dot = s0.x * k0.x + s0.y * k0.y + s0.z * k0.z + s0.w * k0.w;
            dot = warp_sum_f(dot);
            const float delta = (v[j] - dot) * bt;
            float4 s1;
            s1.x = s0.x + delta * k0.x;
            s1.y = s0.y + delta * k0.y;
            s1.z = s0.z + delta * k0.z;
            s1.w = s0.w + delta * k0.w;
            *reinterpret_cast<float4*>(Sr + lane * 4) = s1;
        }
        __syncthreads();
    }
    if (tid < kKD) sq[tid] = qp[tid];
    __syncthreads();
    double dbg_raw = 0.0, dbg_gated = 0.0;
    for (int j = warp; j < kVD; j += 8) {
        const float* Sr = sS + size_t(j) * kKD;
        const float4 s0 = *reinterpret_cast<const float4*>(Sr + lane * 4);
        const float4 q0 = *reinterpret_cast<const float4*>(sq + lane * 4);
        float dot = s0.x * q0.x + s0.y * q0.y + s0.z * q0.z + s0.w * q0.w;
        dot = warp_sum_f(dot);
        if (lane == 0) {
            const float g = gate[h * kVD + j];
            const float sil = g / (1.0f + expf(-g));
            const float out_scale = 1.0f / sqrtf(float(kKD));
            const float o = dot * out_scale * sil;
            so[j] = o;
            if (dbg) {
                dbg_raw += double(dot);
                dbg_gated += double(o);
            }
        }
    }
    if (dbg && lane == 0) {
        atomicAdd(&dbg[0], dbg_raw);
        atomicAdd(&dbg[1], dbg_gated);
    }
    __syncthreads();
    double ss = (tid < kVD) ? double(so[tid]) * double(so[tid]) : 0.0;
    const double total = block_sum_d(ss, shd);
    const float inv = 1.0f / sqrtf(float(total / double(kVD)) + eps);
    if (tid < kVD) orecur[h * kVD + tid] = so[tid] * inv * norm_w[h * kVD + tid];
    for (int i = tid * 4; i < kVD * kKD; i += 256 * 4) {
        *reinterpret_cast<float4*>(Sg + i) = *reinterpret_cast<const float4*>(sS + i);
    }
}

__global__ void __launch_bounds__(256) gdn_core_kernel(
    float* __restrict__ Sbase, const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const float* __restrict__ conv_w, float* __restrict__ hist,
    const float* __restrict__ gate, const float* __restrict__ alpha,
    const float* __restrict__ beta, const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_dt, const float* __restrict__ norm_w,
    float* __restrict__ orecur, float eps) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ __align__(16) float sS[kVD * kKD];
    __shared__ __align__(16) float sq[kKD];
    __shared__ __align__(16) float skv[kR * kKD];
    __shared__ __align__(16) float svv[kR * kVD];
    __shared__ float so[kVD];
    __shared__ float sdec;
    __shared__ double shd[8];

    // Conv + SiLU + history slide for this head's 704 channels.
    constexpr int kHeadCh = kKD + kR * kKD + kR * kVD;  // 704
    for (int idx = tid; idx < kHeadCh; idx += 256) {
        int gch;
        float cur;
        float* dst;
        if (idx < kKD) {
            gch = h * kKD + idx;
            cur = q[gch];
            dst = &sq[idx];
        } else if (idx < kKD + kR * kKD) {
            const int r = idx - kKD;
            const int u = r / kKD;
            const int d = r - u * kKD;
            const int krow = (u * kNG + h) * kKD + d;
            gch = kQDim + krow;
            cur = k[krow];
            dst = &skv[r];
        } else {
            const int r = idx - kKD - kR * kKD;
            const int u = r / kVD;
            const int d = r - u * kVD;
            const int vrow = (u * kNG + h) * kVD + d;
            gch = kQDim + kKDim + vrow;
            cur = v[vrow];
            dst = &svv[r];
        }
        const float* w = conv_w + size_t(gch) * 4;
        const float h0 = hist[gch];
        const float h1 = hist[kConvCh + gch];
        const float h2 = hist[2 * kConvCh + gch];
        const float acc = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * cur;
        *dst = acc / (1.0f + expf(-acc));
        hist[gch] = h1;
        hist[kConvCh + gch] = h2;
        hist[2 * kConvCh + gch] = cur;
    }
    if (tid == 0) {
        const float x = alpha[h] + ssm_dt[h];
        const float sp = x > 20.f ? x : (x < -20.f ? expf(x) : log1pf(expf(x)));
        sdec = expf(ssm_a[h] * sp);
    }
    __syncthreads();
    // L2 normalize q (warp0) and each k update (warps 1..3), eps 1e-6.
    if (warp < 4) {
        float* base = (warp == 0) ? sq : (skv + (warp - 1) * kKD);
        double ss = 0.0;
        const int d0 = lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float x = base[d0 + i];
            ss += double(x) * double(x);
        }
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
        const float inv = 1.0f / sqrtf(float(ss) + 1e-6f);
#pragma unroll
        for (int i = 0; i < 4; ++i) base[d0 + i] *= inv;
    }
    __syncthreads();
    // Load and decay state into shared.
    float* Sg = Sbase + size_t(h) * (kVD * kKD);
    const float dec = sdec;
    for (int i = tid * 4; i < kVD * kKD; i += 256 * 4) {
        float4 s = *reinterpret_cast<const float4*>(Sg + i);
        s.x *= dec;
        s.y *= dec;
        s.z *= dec;
        s.w *= dec;
        *reinterpret_cast<float4*>(sS + i) = s;
    }
    __syncthreads();
    for (int u = 0; u < kR; ++u) {
        const float* ku = skv + u * kKD;
        const float* vu = svv + u * kVD;
        const float bval = beta[size_t(u * kNG + h)];
        const float bt = 1.0f / (1.0f + expf(-bval));
        for (int j = warp; j < kVD; j += 8) {
            float* Sr = sS + size_t(j) * kKD;
            const float4 s0 = *reinterpret_cast<const float4*>(Sr + lane * 4);
            const float4 k0 = *reinterpret_cast<const float4*>(ku + lane * 4);
            float dot = s0.x * k0.x + s0.y * k0.y + s0.z * k0.z + s0.w * k0.w;
            dot = warp_sum_f(dot);
            const float delta = (vu[j] - dot) * bt;
            float4 s1;
            s1.x = s0.x + delta * k0.x;
            s1.y = s0.y + delta * k0.y;
            s1.z = s0.z + delta * k0.z;
            s1.w = s0.w + delta * k0.w;
            *reinterpret_cast<float4*>(Sr + lane * 4) = s1;
        }
        __syncthreads();
    }
    for (int j = warp; j < kVD; j += 8) {
        const float* Sr = sS + size_t(j) * kKD;
        const float4 s0 = *reinterpret_cast<const float4*>(Sr + lane * 4);
        const float4 q0 = *reinterpret_cast<const float4*>(sq + lane * 4);
        float dot = s0.x * q0.x + s0.y * q0.y + s0.z * q0.z + s0.w * q0.w;
        dot = warp_sum_f(dot);
        if (lane == 0) {
            const float g = gate[h * kVD + j];
            const float sil = g / (1.0f + expf(-g));
            const float out_scale = 1.0f / sqrtf(float(kKD));
            so[j] = dot * out_scale * sil;
        }
    }
    __syncthreads();
    double ss = (tid < kVD) ? double(so[tid]) * double(so[tid]) : 0.0;
    const double total = block_sum_d(ss, shd);
    const float inv = 1.0f / sqrtf(float(total / double(kVD)) + eps);
    if (tid < kVD) orecur[h * kVD + tid] = so[tid] * inv * norm_w[h * kVD + tid];
    for (int i = tid * 4; i < kVD * kKD; i += 256 * 4) {
        *reinterpret_cast<float4*>(Sg + i) = *reinterpret_cast<const float4*>(sS + i);
    }
}

// Batched GDN core: processes M tokens sequentially per head while keeping
// the [kVD,kKD] recurrent state in shared memory (loaded once, decayed per
// token, saved to checkpoints/final state) and fusing conv+SiLU/history,
// L2 norms, Householder updates, gated RMSNorm and optional state/history
// checkpoints for speculative rollback.
__global__ void __launch_bounds__(256) gdn_core_batch_kernel(
    float* __restrict__ Sbase, const float* __restrict__ q_b,
    const float* __restrict__ k_b, const float* __restrict__ v_b,
    const float* __restrict__ conv_w, float* __restrict__ hist,
    const float* __restrict__ gate_b, const float* __restrict__ alpha_b,
    const float* __restrict__ beta_b, const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_dt, const float* __restrict__ norm_w,
    float* __restrict__ orecur_b, int M, float* __restrict__ state_ckpt_base,
    float* __restrict__ hist_ckpt_base, size_t state_stride, size_t hist_stride,
    float eps) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ __align__(16) float sS[kVD * kKD];
    __shared__ __align__(16) float sq[kKD];
    __shared__ __align__(16) float skv[kR * kKD];
    __shared__ __align__(16) float svv[kR * kVD];
    __shared__ float so[kVD];
    __shared__ float sdec;
    __shared__ double shd[8];
    constexpr int kHeadCh = kKD + kR * kKD + kR * kVD;
    float* Sg = Sbase + size_t(h) * (kVD * kKD);
    for (int t = 0; t < M; ++t) {
        const float* q = q_b + size_t(t) * kQDim;
        const float* k = k_b + size_t(t) * kKDim;
        const float* v = v_b + size_t(t) * kVDim;
        const float* gate = gate_b + size_t(t) * kGDim;
        const float* alpha = alpha_b + size_t(t) * kNG;
        const float* beta = beta_b + size_t(t) * kNG * kR;
        float* orecur = orecur_b + size_t(t) * kGDim;
        if (tid == 0) {
            const float x = alpha[h] + ssm_dt[h];
            const float sp = x > 20.f ? x : (x < -20.f ? expf(x) : log1pf(expf(x)));
            sdec = expf(ssm_a[h] * sp);
        }
        for (int idx = tid; idx < kHeadCh; idx += 256) {
            int gch;
            float cur;
            float* dst;
            if (idx < kKD) {
                gch = h * kKD + idx;
                cur = q[gch];
                dst = &sq[idx];
            } else if (idx < kKD + kR * kKD) {
                const int r = idx - kKD;
                const int u = r / kKD;
                const int d = r - u * kKD;
                const int krow = (u * kNG + h) * kKD + d;
                gch = kQDim + krow;
                cur = k[krow];
                dst = &skv[r];
            } else {
                const int r = idx - kKD - kR * kKD;
                const int u = r / kVD;
                const int d = r - u * kVD;
                const int vrow = (u * kNG + h) * kVD + d;
                gch = kQDim + kKDim + vrow;
                cur = v[vrow];
                dst = &svv[r];
            }
            const float* w = conv_w + size_t(gch) * 4;
            const float h0 = hist[gch];
            const float h1 = hist[kConvCh + gch];
            const float h2 = hist[2 * kConvCh + gch];
            const float acc = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * cur;
            *dst = acc / (1.0f + expf(-acc));
            hist[gch] = h1;
            hist[kConvCh + gch] = h2;
            hist[2 * kConvCh + gch] = cur;
            if (hist_ckpt_base && t + 1 < M) {
                float* hc = hist_ckpt_base + size_t(t + 1) * hist_stride;
                hc[gch] = h1;
                hc[kConvCh + gch] = h2;
                hc[2 * kConvCh + gch] = cur;
            }
        }
        __syncthreads();
        if (warp < 4) {
            float* base = (warp == 0) ? sq : (skv + (warp - 1) * kKD);
            double ss = 0.0;
            const int d0 = lane * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float x = base[d0 + i];
                ss += double(x) * double(x);
            }
            for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
            const float inv = 1.0f / sqrtf(float(ss) + 1e-6f);
#pragma unroll
            for (int i = 0; i < 4; ++i) base[d0 + i] *= inv;
        }
        const float dec = sdec;
        if (t == 0) {
            for (int i = tid * 4; i < kVD * kKD; i += 256 * 4) {
                float4 s = *reinterpret_cast<const float4*>(Sg + i);
                s.x *= dec; s.y *= dec; s.z *= dec; s.w *= dec;
                *reinterpret_cast<float4*>(sS + i) = s;
            }
        } else {
            for (int i = tid * 4; i < kVD * kKD; i += 256 * 4) {
                float4 s = *reinterpret_cast<float4*>(sS + i);
                s.x *= dec; s.y *= dec; s.z *= dec; s.w *= dec;
                *reinterpret_cast<float4*>(sS + i) = s;
            }
        }
        __syncthreads();
        for (int u = 0; u < kR; ++u) {
            const float* ku = skv + u * kKD;
            const float* vu = svv + u * kVD;
            const float bval = beta[size_t(u * kNG + h)];
            const float bt = 1.0f / (1.0f + expf(-bval));
            for (int j = warp; j < kVD; j += 8) {
                float* Sr = sS + size_t(j) * kKD;
                const float4 s0 = *reinterpret_cast<const float4*>(Sr + lane * 4);
                const float4 k0 = *reinterpret_cast<const float4*>(ku + lane * 4);
                float dot = s0.x * k0.x + s0.y * k0.y + s0.z * k0.z + s0.w * k0.w;
                dot = warp_sum_f(dot);
                const float delta = (vu[j] - dot) * bt;
                float4 s1;
                s1.x = s0.x + delta * k0.x;
                s1.y = s0.y + delta * k0.y;
                s1.z = s0.z + delta * k0.z;
                s1.w = s0.w + delta * k0.w;
                *reinterpret_cast<float4*>(Sr + lane * 4) = s1;
            }
            __syncthreads();
        }
        for (int j = warp; j < kVD; j += 8) {
            const float* Sr = sS + size_t(j) * kKD;
            const float4 s0 = *reinterpret_cast<const float4*>(Sr + lane * 4);
            const float4 q0 = *reinterpret_cast<const float4*>(sq + lane * 4);
            float dot = s0.x * q0.x + s0.y * q0.y + s0.z * q0.z + s0.w * q0.w;
            dot = warp_sum_f(dot);
            if (lane == 0) {
                const float g = gate[h * kVD + j];
                const float sil = g / (1.0f + expf(-g));
                const float out_scale = 1.0f / sqrtf(float(kKD));
                so[j] = dot * out_scale * sil;
            }
        }
        __syncthreads();
        double ss = (tid < kVD) ? double(so[tid]) * double(so[tid]) : 0.0;
        const double total = block_sum_d(ss, shd);
        const float inv = 1.0f / sqrtf(float(total / double(kVD)) + eps);
        if (tid < kVD) orecur[h * kVD + tid] = so[tid] * inv * norm_w[h * kVD + tid];
        if (state_ckpt_base && t + 1 < M) {
            float* dst = state_ckpt_base + size_t(t + 1) * state_stride +
                         size_t(h) * (kVD * kKD);
            for (int i = tid * 4; i < kVD * kKD; i += 256 * 4)
                *reinterpret_cast<float4*>(dst + i) =
                    *reinterpret_cast<const float4*>(sS + i);
        }
        __syncthreads();
    }
    for (int i = tid * 4; i < kVD * kKD; i += 256 * 4)
        *reinterpret_cast<float4*>(Sg + i) = *reinterpret_cast<const float4*>(sS + i);
}

// ---------------------------------------------------------------------------
// Attention + DSA indexer kernels
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256) kv_append_kernel(float* __restrict__ dst,
                                                        const float* __restrict__ k,
                                                        const float* __restrict__ v) {
    const int d = threadIdx.x;
    if (d >= kHeadDim) return;
    dst[d] = k[d];
    dst[kHeadDim + d] = v[d];
}

__global__ void __launch_bounds__(256) kv_append_half_kernel(__half* __restrict__ dst,
                                                             const float* __restrict__ k,
                                                             const float* __restrict__ v) {
    const int d = threadIdx.x;
    if (d >= kHeadDim) return;
    dst[d] = __float2half_rn(k[d]);
    dst[kHeadDim + d] = __float2half_rn(v[d]);
}

// Track 1B (M5_KV_RAM=1): append the exact FP16 K/V row into the pinned host
// master buffer and (write-through) into the GPU block cache when the token's
// block is currently cached. Arithmetic is identical to kv_append_half_kernel.
__global__ void __launch_bounds__(256) kv_ram_append_half_kernel(
    __half* __restrict__ host_kv_layer, __half* __restrict__ cache,
    const int32_t* __restrict__ blk_tbl, int blk_shift, int blk_mask, int pos,
    const float* __restrict__ k, const float* __restrict__ v) {
    const int d = threadIdx.x;
    if (d >= kHeadDim) return;
    const __half kh = __float2half_rn(k[d]);
    const __half vh = __float2half_rn(v[d]);
    __half* row = host_kv_layer + size_t(pos) * kKVDim;
    row[d] = kh;
    row[kHeadDim + d] = vh;
    const int b = pos >> blk_shift;
    const int slot = blk_tbl[b];
    if (slot >= 0) {
        const int off = pos & blk_mask;
        __half* crow =
            cache + (size_t(slot) * size_t(blk_mask + 1) + size_t(off)) * kKVDim;
        crow[d] = kh;
        crow[kHeadDim + d] = vh;
    }
}

// score[j] = sum_h iw[h] * relu(qi_h . kidx_j)
__global__ void __launch_bounds__(128) idx_score_kernel(
    const float* __restrict__ idx_cache, const float* __restrict__ qi,
    const float* __restrict__ iw, float* __restrict__ scores) {
    const int j = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;  // head 0..3
    const int lane = tid & 31;
    const float* qh = qi + warp * kIdxDim;
    const float* kj = idx_cache + size_t(j) * kIdxDim;
    float acc = 0.f;
    const int d0 = lane * 4;
#pragma unroll
    for (int k = 0; k < 4; ++k) acc = fmaf(qh[d0 + k], kj[d0 + k], acc);
    acc = warp_sum_f(acc);
    __shared__ float sh[kIdxHeads];
    if (lane == 0) sh[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float s = 0.f;
#pragma unroll
        for (int h = 0; h < kIdxHeads; ++h) {
            if (sh[h] > 0.f) s += iw[h] * sh[h];
        }
        scores[j] = s;
    }
}

// Deterministic GPU top-k selection for long-context DSA indexer: mirrors
// host partial_sort ordering (score descending, tie lower token index) by
// radix-selecting the top-k packed (float-key, ~index) 64-bit keys, then
// bitonic-sorting the selected indices ascending (as the host path did).
__device__ __forceinline__ uint64_t idx_score_key(float f, int idx) {
    uint32_t b = __float_as_uint(f);
    if ((b & 0x7fffffffu) == 0) b = 0u;  // treat -0 and +0 as equal
    const uint32_t k = b ^ ((b & 0x80000000u) ? 0xffffffffu : 0x80000000u);
    return (uint64_t(k) << 32) | uint64_t(0xffffffffu - uint32_t(idx));
}

__global__ void __launch_bounds__(256) idx_select_topk_kernel(
    const float* __restrict__ scores, int n, int k, int32_t* __restrict__ out_idx) {
    extern __shared__ int32_t smem[];
    uint32_t* hist = reinterpret_cast<uint32_t*>(smem);  // 256 bins
    int32_t* sh_idx = smem + 256;                         // k ints
    __shared__ uint32_t sel_count;
    __shared__ uint64_t sh_prefix;
    __shared__ uint64_t sh_remaining;
    const int tid = threadIdx.x;
    if (tid == 0) {
        sh_prefix = 0;
        sh_remaining = uint64_t(k);
    }
    __syncthreads();
    for (int shift = 56; shift >= 0; shift -= 8) {
        if (tid < 256) hist[tid] = 0;
        __syncthreads();
        const uint64_t prefix = sh_prefix;
        for (int j = tid; j < n; j += blockDim.x) {
            const uint64_t key = idx_score_key(scores[j], j);
            const bool match =
                (shift == 56) || ((key >> (shift + 8)) == (prefix >> (shift + 8)));
            if (match) {
                const uint32_t byte = uint32_t((key >> shift) & 0xFFu);
                atomicAdd(&hist[byte], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint64_t cum = 0;
            const uint64_t remaining = sh_remaining;
            for (int b = 255; b >= 0; --b) {
                const uint64_t c = hist[b];
                if (cum + c >= remaining) {
                    sh_prefix = prefix | (uint64_t(b) << shift);
                    sh_remaining = remaining - cum;
                    break;
                }
                cum += c;
            }
        }
        __syncthreads();
    }
    const uint64_t cut_key = sh_prefix;
    if (tid == 0) sel_count = 0;
    __syncthreads();
    for (int j = tid; j < n; j += blockDim.x) {
        const uint64_t key = idx_score_key(scores[j], j);
        if (key >= cut_key) {
            const uint32_t pos = atomicAdd(&sel_count, 1u);
            out_idx[pos] = j;
        }
    }
    __syncthreads();
    for (int i = tid; i < k; i += blockDim.x) sh_idx[i] = out_idx[i];
    __syncthreads();
    for (int size = 2; size <= k; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < k; i += blockDim.x) {
                const int ixj = i ^ stride;
                if (ixj > i) {
                    const bool asc = ((i & size) == 0);
                    const int a = sh_idx[i], b = sh_idx[ixj];
                    if ((a > b) == asc) {
                        sh_idx[i] = b;
                        sh_idx[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
    for (int i = tid; i < k; i += blockDim.x) out_idx[i] = sh_idx[i];
}

// Flash-style split-K attention over selected keys (MQA: 1 KV head, 16 q heads).
__global__ void __launch_bounds__(32) attn_split_kernel(
    const float* __restrict__ kv, const int32_t* __restrict__ sel, int nsel,
    const float* __restrict__ q, float* __restrict__ part, int S) {
    const int h = blockIdx.x / S;
    const int s = blockIdx.x % S;
    const int lane = threadIdx.x;
    const int chunk = (nsel + S - 1) / S;
    const int j0 = s * chunk;
    const int j1 = min(nsel, j0 + chunk);
    const int d0 = lane * 8;
    float qv[8];
    const float* qh = q + h * kHeadDim;
#pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = qh[d0 + i];
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.f;
    float m = -1e30f;
    float l = 0.f;
    constexpr float scale = 1.0f / 16.0f;  // 1/sqrt(256)
    for (int jj = j0; jj < j1; ++jj) {
        const int key = sel ? sel[jj] : jj;
        const float* kp = kv + size_t(key) * kKVDim;
        const float4 k0 = *reinterpret_cast<const float4*>(kp + d0);
        const float4 k1 = *reinterpret_cast<const float4*>(kp + d0 + 4);
        float dot = qv[0] * k0.x + qv[1] * k0.y + qv[2] * k0.z + qv[3] * k0.w +
                    qv[4] * k1.x + qv[5] * k1.y + qv[6] * k1.z + qv[7] * k1.w;
        dot = warp_sum_f(dot);
        const float score = dot * scale;
        const float new_m = fmaxf(m, score);
        const float corr = expf(m - new_m);
        const float w = expf(score - new_m);
        l = l * corr + w;
        m = new_m;
        const float* vp = kp + kHeadDim;
        const float4 v0 = *reinterpret_cast<const float4*>(vp + d0);
        const float4 v1 = *reinterpret_cast<const float4*>(vp + d0 + 4);
        acc[0] = acc[0] * corr + w * v0.x;
        acc[1] = acc[1] * corr + w * v0.y;
        acc[2] = acc[2] * corr + w * v0.z;
        acc[3] = acc[3] * corr + w * v0.w;
        acc[4] = acc[4] * corr + w * v1.x;
        acc[5] = acc[5] * corr + w * v1.y;
        acc[6] = acc[6] * corr + w * v1.z;
        acc[7] = acc[7] * corr + w * v1.w;
    }
    float* pout = part + (size_t(h) * S + s) * kAttnPartStride;
#pragma unroll
    for (int i = 0; i < 8; ++i) pout[d0 + i] = acc[i];
    if (lane == 0) {
        pout[kHeadDim] = m;
        pout[kHeadDim + 1] = l;
    }
}

// FP16 KV variant: same online-softmax arithmetic order as attn_split_kernel
// with per-element half->float conversion on load.
__global__ void __launch_bounds__(32) attn_split_kernel_half(
    const __half* __restrict__ kv, const int32_t* __restrict__ sel, int nsel,
    const float* __restrict__ q, float* __restrict__ part, int S) {
    const int h = blockIdx.x / S;
    const int s = blockIdx.x % S;
    const int lane = threadIdx.x;
    const int chunk = (nsel + S - 1) / S;
    const int j0 = s * chunk;
    const int j1 = min(nsel, j0 + chunk);
    const int d0 = lane * 8;
    float qv[8];
    const float* qh = q + h * kHeadDim;
#pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = qh[d0 + i];
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.f;
    float m = -1e30f;
    float l = 0.f;
    constexpr float scale = 1.0f / 16.0f;  // 1/sqrt(256)
    for (int jj = j0; jj < j1; ++jj) {
        const int key = sel ? sel[jj] : jj;
        const __half* kp = kv + size_t(key) * kKVDim;
        const __half2* kh = reinterpret_cast<const __half2*>(kp + d0);
        const float2 k0 = __half22float2(kh[0]);
        const float2 k1 = __half22float2(kh[1]);
        const float2 k2 = __half22float2(kh[2]);
        const float2 k3 = __half22float2(kh[3]);
        float dot = qv[0] * k0.x + qv[1] * k0.y + qv[2] * k1.x + qv[3] * k1.y +
                    qv[4] * k2.x + qv[5] * k2.y + qv[6] * k3.x + qv[7] * k3.y;
        dot = warp_sum_f(dot);
        const float score = dot * scale;
        const float new_m = fmaxf(m, score);
        const float corr = expf(m - new_m);
        const float w = expf(score - new_m);
        l = l * corr + w;
        m = new_m;
        const __half* vp = kp + kHeadDim;
        const __half2* vh = reinterpret_cast<const __half2*>(vp + d0);
        const float2 v0 = __half22float2(vh[0]);
        const float2 v1 = __half22float2(vh[1]);
        const float2 v2 = __half22float2(vh[2]);
        const float2 v3 = __half22float2(vh[3]);
        acc[0] = acc[0] * corr + w * v0.x;
        acc[1] = acc[1] * corr + w * v0.y;
        acc[2] = acc[2] * corr + w * v1.x;
        acc[3] = acc[3] * corr + w * v1.y;
        acc[4] = acc[4] * corr + w * v2.x;
        acc[5] = acc[5] * corr + w * v2.y;
        acc[6] = acc[6] * corr + w * v3.x;
        acc[7] = acc[7] * corr + w * v3.y;
    }
    float* pout = part + (size_t(h) * S + s) * kAttnPartStride;
#pragma unroll
    for (int i = 0; i < 8; ++i) pout[d0 + i] = acc[i];
    if (lane == 0) {
        pout[kHeadDim] = m;
        pout[kHeadDim + 1] = l;
    }
}

// Track 1B (M5_KV_RAM=1): gather selected K/V rows (in selection order) from
// the GPU block cache when resident, else from the zero-copy mapped host KV
// master, into a contiguous VRAM staging buffer. 64 threads x 16 B = one
// 512-half (1 KiB) K/V row per block; massive block-level parallelism hides
// PCIe latency and coalesces system-memory reads. Attention then runs on the
// contiguous staging buffer with the exact existing arithmetic.
__global__ void __launch_bounds__(64) kv_ram_gather_half_kernel(
    const __half* __restrict__ kv_host, const __half* __restrict__ kv_cache,
    const int32_t* __restrict__ blk_tbl, int blk_shift, int blk_mask,
    const int32_t* __restrict__ sel, int nsel, __half* __restrict__ stage) {
    const int j = int(blockIdx.x);
    if (j >= nsel) return;
    const int key = sel ? sel[j] : j;
    const int b = key >> blk_shift;
    const int slot = blk_tbl[b];
    const __half* src;
    if (slot >= 0) {
        const int off = key & blk_mask;
        src = kv_cache +
              (size_t(slot) * size_t(blk_mask + 1) + size_t(off)) * kKVDim;
    } else {
        src = kv_host + size_t(key) * kKVDim;
    }
    const int tid = int(threadIdx.x);
    const float4* s4 = reinterpret_cast<const float4*>(src);
    float4* d4 = reinterpret_cast<float4*>(stage + size_t(j) * kKVDim);
    d4[tid] = s4[tid];
}

// Track 1B (M5_KV_RAM=1): exact same online-softmax arithmetic/order as
// attn_split_kernel_half, but K/V rows are resolved per key through a GPU
// block-cache slot table (cache slot when resident) with a zero-copy mapped
// host-RAM fallback. Both sources hold identical exact FP16 rows.
__global__ void __launch_bounds__(32) attn_split_kernel_half_ram(
    const __half* __restrict__ kv_host, const __half* __restrict__ kv_cache,
    const int32_t* __restrict__ blk_tbl, int blk_shift, int blk_mask,
    const int32_t* __restrict__ sel, int nsel, const float* __restrict__ q,
    float* __restrict__ part, int S) {
    const int h = blockIdx.x / S;
    const int s = blockIdx.x % S;
    const int lane = threadIdx.x;
    const int chunk = (nsel + S - 1) / S;
    const int j0 = s * chunk;
    const int j1 = min(nsel, j0 + chunk);
    const int d0 = lane * 8;
    float qv[8];
    const float* qh = q + h * kHeadDim;
#pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = qh[d0 + i];
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.f;
    float m = -1e30f;
    float l = 0.f;
    constexpr float scale = 1.0f / 16.0f;
    for (int jj = j0; jj < j1; ++jj) {
        const int key = sel ? sel[jj] : jj;
        const int b = key >> blk_shift;
        const int slot = blk_tbl[b];
        const __half* kp;
        if (slot >= 0) {
            const int off = key & blk_mask;
            kp = kv_cache +
                 (size_t(slot) * size_t(blk_mask + 1) + size_t(off)) * kKVDim;
        } else {
            kp = kv_host + size_t(key) * kKVDim;
        }
        const __half2* kh = reinterpret_cast<const __half2*>(kp + d0);
        const float2 k0 = __half22float2(kh[0]);
        const float2 k1 = __half22float2(kh[1]);
        const float2 k2 = __half22float2(kh[2]);
        const float2 k3 = __half22float2(kh[3]);
        float dot = qv[0] * k0.x + qv[1] * k0.y + qv[2] * k1.x + qv[3] * k1.y +
                    qv[4] * k2.x + qv[5] * k2.y + qv[6] * k3.x + qv[7] * k3.y;
        dot = warp_sum_f(dot);
        const float score = dot * scale;
        const float new_m = fmaxf(m, score);
        const float corr = expf(m - new_m);
        const float w = expf(score - new_m);
        l = l * corr + w;
        m = new_m;
        const __half* vp = kp + kHeadDim;
        const __half2* vh = reinterpret_cast<const __half2*>(vp + d0);
        const float2 v0 = __half22float2(vh[0]);
        const float2 v1 = __half22float2(vh[1]);
        const float2 v2 = __half22float2(vh[2]);
        const float2 v3 = __half22float2(vh[3]);
        acc[0] = acc[0] * corr + w * v0.x;
        acc[1] = acc[1] * corr + w * v0.y;
        acc[2] = acc[2] * corr + w * v1.x;
        acc[3] = acc[3] * corr + w * v1.y;
        acc[4] = acc[4] * corr + w * v2.x;
        acc[5] = acc[5] * corr + w * v2.y;
        acc[6] = acc[6] * corr + w * v3.x;
        acc[7] = acc[7] * corr + w * v3.y;
    }
    float* pout = part + (size_t(h) * S + s) * kAttnPartStride;
#pragma unroll
    for (int i = 0; i < 8; ++i) pout[d0 + i] = acc[i];
    if (lane == 0) {
        pout[kHeadDim] = m;
        pout[kHeadDim + 1] = l;
    }
}

__global__ void __launch_bounds__(256) attn_combine_kernel(
    const float* __restrict__ part, int S, float* __restrict__ out) {
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    const float* base = part + size_t(h) * S * kAttnPartStride;
    float mmax = -1e30f;
    for (int s = 0; s < S; ++s) {
        const float m = base[s * kAttnPartStride + kHeadDim];
        if (m > mmax) mmax = m;
    }
    float ltot = 0.f, acc = 0.f;
    for (int s = 0; s < S; ++s) {
        const float w = expf(base[s * kAttnPartStride + kHeadDim] - mmax);
        ltot += w * base[s * kAttnPartStride + kHeadDim + 1];
        acc += w * base[s * kAttnPartStride + d];
    }
    out[h * kHeadDim + d] = acc / ltot;
}

// ---------------------------------------------------------------------------
// Host-side helpers
// ---------------------------------------------------------------------------

void init_quant_tables() {
    static bool inited = false;
    if (inited) return;
    M5_CUDA_CHECK(cudaMemcpyToSymbol(cu::d_iq2xxs_grid, iq2xxs_grid, sizeof(iq2xxs_grid)));
    M5_CUDA_CHECK(cudaMemcpyToSymbol(cu::d_iq2xs_grid, iq2xs_grid, sizeof(iq2xs_grid)));
    M5_CUDA_CHECK(cudaMemcpyToSymbol(cu::d_iq2s_grid, iq2s_grid, sizeof(iq2s_grid)));
    M5_CUDA_CHECK(cudaMemcpyToSymbol(cu::d_iq3xxs_grid, iq3xxs_grid, sizeof(iq3xxs_grid)));
    M5_CUDA_CHECK(cudaMemcpyToSymbol(cu::d_iq3s_grid, iq3s_grid, sizeof(iq3s_grid)));
    M5_CUDA_CHECK(cudaMemcpyToSymbol(cu::d_ksigns_iq2xs, ksigns_iq2xs, sizeof(ksigns_iq2xs)));
    M5_CUDA_CHECK(cudaMemcpyToSymbol(cu::d_kvalues_iq4nl, kvalues_iq4nl, sizeof(kvalues_iq4nl)));
    inited = true;
}

bool debug_flag(const char* name) {
    const char* e = std::getenv("M5_DEBUG");
    if (!e) return false;
    const size_t n = std::strlen(name);
    const char* p = e;
    while (*p) {
        while (*p == ',' || *p == ' ' || *p == '\t') ++p;
        const char* q = p;
        while (*q && *q != ',' && *q != ' ' && *q != '\t') ++q;
        if (size_t(q - p) == n && std::strncmp(p, name, n) == 0) return true;
        p = q;
    }
    return false;
}

// Final specialist exact-FFMA fast kernels (m5_fast_kernels.cuh), enabled by
// default; M5_FAST_KERNELS=0 / M5_FAST_HEAD=0 fall back to the classic kernels.
bool fast_kernels_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("M5_FAST_KERNELS");
        return !(e && std::strcmp(e, "0") == 0);
    }();
    return on;
}

// CitrusMaxima Q4T 4-row field-major 0-byte tiled residual-dp4a path
// (dense + routed MoE + output head).  Default ON; M5_Q4T=0 disables and falls
// back to the exact FFMA / classic kernels.  Async admission paths copy raw
// row-major slots off-stream, so Q4T is disabled for those modes.
bool g_q4t_force_off = false;
bool q4t_enabled() {
    static const bool env_ok = []() {
        if (!fast_kernels_enabled()) return false;
        const char* e = std::getenv("M5_Q4T");
        if (e && (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0)) return false;
        if (std::getenv("M5_ADMIT_MISSES_ASYNC")) return false;
        const char* aa = std::getenv("M5_ADAPTIVE_ADMIT");
        if (aa && std::strcmp(aa, "0") != 0) return false;
        return true;
    }();
    return env_ok && !g_q4t_force_off;
}
bool q4t_skip_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("M5_Q4T_SKIP");
        return e && (std::strcmp(e, "1") == 0 || std::strcmp(e, "on") == 0);
    }();
    return on;
}

bool fast_dense_shape_ok(uint32_t type, int64_t K) {
    if (type == T_F32 || type == T_F16 || type == T_BF16) return (K % 4) == 0;
    return true;
}

// Optional exact packed-codebook dense storage (phase-5 specialist API).
// Default: pack IQ3_S dense matrices only when Q4T is off; with Q4T active the
// 4-row field-major layout is used instead. M5_PACKED_DENSE=0/off disables;
// "all" packs all packable dense types; comma list of iq3s,iq3xxs,iq2s,iq2xxs.
uint32_t packed_dense_mask() {
    static const uint32_t mask = []() -> uint32_t {
        if (!fast_kernels_enabled()) return 0u;
        auto bit = [](uint32_t t) -> uint32_t { return 1u << t; };
        const char* e = std::getenv("M5_PACKED_DENSE");
        if (!e || !*e) return q4t_enabled() ? 0u : bit(T_IQ3_S);
        if (!std::strcmp(e, "0") || !std::strcmp(e, "off") || !std::strcmp(e, "none"))
            return 0u;
        if (!std::strcmp(e, "all") || !std::strcmp(e, "1"))
            return bit(T_IQ3_S) | bit(T_IQ3_XXS) | bit(T_IQ2_S) | bit(T_IQ2_XXS);
        uint32_t m = 0;
        std::string str(e);
        size_t pos = 0;
        while (pos <= str.size()) {
            size_t comma = str.find(',', pos);
            if (comma == std::string::npos) comma = str.size();
            std::string tok = str.substr(pos, comma - pos);
            if (tok == "iq3s") m |= bit(T_IQ3_S);
            else if (tok == "iq3xxs") m |= bit(T_IQ3_XXS);
            else if (tok == "iq2s") m |= bit(T_IQ2_S);
            else if (tok == "iq2xxs") m |= bit(T_IQ2_XXS);
            else if (tok == "iq2xs") m |= bit(T_IQ2_XS);
            if (comma == str.size()) break;
            pos = comma + 1;
        }
        return m;
    }();
    return mask;
}
inline bool dense_type_packed(uint32_t type, int64_t K) {
    if (K % 256 != 0) return false;
    if (type >= 32) return false;
    return (packed_dense_mask() & (1u << type)) != 0;
}

bool fast_head_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("M5_FAST_HEAD");
        return !(e && std::strcmp(e, "0") == 0);
    }();
    return on;
}

// G0 target CUDA graph rollout gate (default OFF; M5_CUDA_GRAPH_G0=1 or
// master M5_CUDA_GRAPH=1/both/g0 enables; M5_CUDA_GRAPH=gd/0 disables G0).
bool m5_cuda_graph_g0_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("M5_CUDA_GRAPH_G0");
        if (e && *e)
            return std::strcmp(e, "0") != 0 && std::strcmp(e, "off") != 0;
        const char* m = std::getenv("M5_CUDA_GRAPH");
        if (!m || !*m) return false;
        if (!std::strcmp(m, "0") || !std::strcmp(m, "off") ||
            !std::strcmp(m, "gd"))
            return false;
        return true;
    }();
    return on;
}

template <bool ACT>
void launch_gemv_raw_act(uint32_t type, const uint8_t* W, int64_t K, int64_t N,
                         uint64_t row_bytes, const float* x, float* y, float alpha,
                         float beta) {
    const bool split = false;  // split-K measured slower in-engine on sm_86
    const int blocks_s = int((N + 1) / 2);  // split4: 2 rows per 256-thread block
    const int blocks = int((N + 7) / 8);
    switch (type) {
        case T_F32:
            if (split)
                cu::dense_gemv_split_kernel<cu::kDenseF32, 4, ACT>
                    <<<blocks_s, 256>>>(W, K, N, row_bytes, x, y, alpha, beta);
            else
                cu::dense_gemv_kernel<cu::kDenseF32, ACT>
                    <<<blocks, 256>>>(W, K, N, row_bytes, x, y, alpha, beta);
            break;
        case T_F16:
            if (split)
                cu::dense_gemv_split_kernel<cu::kDenseF16, 4, ACT>
                    <<<blocks_s, 256>>>(W, K, N, row_bytes, x, y, alpha, beta);
            else
                cu::dense_gemv_kernel<cu::kDenseF16, ACT>
                    <<<blocks, 256>>>(W, K, N, row_bytes, x, y, alpha, beta);
            break;
        case T_BF16:
            if (split)
                cu::dense_gemv_split_kernel<cu::kDenseBF16, 4, ACT>
                    <<<blocks_s, 256>>>(W, K, N, row_bytes, x, y, alpha, beta);
            else
                cu::dense_gemv_kernel<cu::kDenseBF16, ACT>
                    <<<blocks, 256>>>(W, K, N, row_bytes, x, y, alpha, beta);
            break;
        case T_Q8_0:
            if (K % 32) throw std::runtime_error("gemv: K not multiple of 32 for Q8_0");
            if (split)
                cu::quant_gemv_split_kernel<T_Q8_0, 4, ACT>
                    <<<blocks_s, 256>>>(W, K, N, row_bytes, x, y, alpha, beta);
            else
                cu::quant_gemv_kernel<T_Q8_0, ACT>
                    <<<blocks, 256>>>(W, K, N, row_bytes, x, y, alpha, beta);
            break;
        case T_Q4_K:
            if (K % 256) throw std::runtime_error("gemv: K not multiple of 256 for Q4_K");
            if (split)
                cu::quant_gemv_split_kernel<T_Q4_K, 4, ACT>
                    <<<blocks_s, 256>>>(W, K, N, row_bytes, x, y, alpha, beta);
            else
                cu::quant_gemv_kernel<T_Q4_K, ACT>
                    <<<blocks, 256>>>(W, K, N, row_bytes, x, y, alpha, beta);
            break;
        case T_IQ2_XXS:
            if (K % 256) throw std::runtime_error("gemv: K not multiple of 256 for IQ2_XXS");
            if (split)
                cu::quant_gemv_split_kernel<T_IQ2_XXS, 4, ACT>
                    <<<blocks_s, 256>>>(W, K, N, row_bytes, x, y, alpha, beta);
            else
                cu::quant_gemv_kernel<T_IQ2_XXS, ACT>
                    <<<blocks, 256>>>(W, K, N, row_bytes, x, y, alpha, beta);
            break;
        case T_IQ2_XS:
            if (K % 256) throw std::runtime_error("gemv: K not multiple of 256 for IQ2_XS");
            if (split)
                cu::quant_gemv_split_kernel<T_IQ2_XS, 4, ACT>
                    <<<blocks_s, 256>>>(W, K, N, row_bytes, x, y, alpha, beta);
            else
                cu::quant_gemv_kernel<T_IQ2_XS, ACT>
                    <<<blocks, 256>>>(W, K, N, row_bytes, x, y, alpha, beta);
            break;
        case T_IQ2_S:
            if (K % 256) throw std::runtime_error("gemv: K not multiple of 256 for IQ2_S");
            if (split)
                cu::quant_gemv_split_kernel<T_IQ2_S, 4, ACT>
                    <<<blocks_s, 256>>>(W, K, N, row_bytes, x, y, alpha, beta);
            else
                cu::quant_gemv_kernel<T_IQ2_S, ACT>
                    <<<blocks, 256>>>(W, K, N, row_bytes, x, y, alpha, beta);
            break;
        case T_IQ3_XXS:
            if (K % 256) throw std::runtime_error("gemv: K not multiple of 256 for IQ3_XXS");
            if (split)
                cu::quant_gemv_split_kernel<T_IQ3_XXS, 4, ACT>
                    <<<blocks_s, 256>>>(W, K, N, row_bytes, x, y, alpha, beta);
            else
                cu::quant_gemv_kernel<T_IQ3_XXS, ACT>
                    <<<blocks, 256>>>(W, K, N, row_bytes, x, y, alpha, beta);
            break;
        case T_IQ3_S:
            if (K % 256) throw std::runtime_error("gemv: K not multiple of 256 for IQ3_S");
            if (split)
                cu::quant_gemv_split_kernel<T_IQ3_S, 4, ACT>
                    <<<blocks_s, 256>>>(W, K, N, row_bytes, x, y, alpha, beta);
            else
                cu::quant_gemv_kernel<T_IQ3_S, ACT>
                    <<<blocks, 256>>>(W, K, N, row_bytes, x, y, alpha, beta);
            break;
        case T_IQ4_XS:
            if (K % 256) throw std::runtime_error("gemv: K not multiple of 256 for IQ4_XS");
            if (split)
                cu::quant_gemv_split_kernel<T_IQ4_XS, 4, ACT>
                    <<<blocks_s, 256>>>(W, K, N, row_bytes, x, y, alpha, beta);
            else
                cu::quant_gemv_kernel<T_IQ4_XS, ACT>
                    <<<blocks, 256>>>(W, K, N, row_bytes, x, y, alpha, beta);
            break;
        default:
            throw std::runtime_error("gemv: unsupported quant type " + std::to_string(type));
    }
}

void launch_gemv_raw(uint32_t type, const uint8_t* W, int64_t K, int64_t N, uint64_t row_bytes,
                     const float* x, float* y, float alpha = 1.f, float beta = 0.f,
                     bool act = false, cudaStream_t stream = 0) {
    if (fast_kernels_enabled() && fast_dense_shape_ok(type, K)) {
        fast::gemv_raw(type, W, K, N, row_bytes, x, y, alpha, beta, act, stream);
        return;
    }
    if (act)
        launch_gemv_raw_act<true>(type, W, K, N, row_bytes, x, y, alpha, beta);
    else
        launch_gemv_raw_act<false>(type, W, K, N, row_bytes, x, y, alpha, beta);
}

constexpr int kMaxGemvGroup = 6;
struct GemvPiece {
    const uint8_t* W;
    int64_t K;
    int64_t N;
    uint64_t rb;
    float* y;
    uint32_t type;
    const float* x;
    // Optional fused epilogue: v += add_vec[row] (if non-null), then update
    // streams[0..2][row] in-place using mix9/write3 (if streams non-null).
    const float* add_vec;
    float* streams;
    const float* mix9;
    const float* write3;
};
struct GemvGroup {
    GemvPiece m[kMaxGemvGroup];
    int32_t blocks[kMaxGemvGroup];
    int32_t n;
};

__device__ __forceinline__ float gemv_piece_partial(const GemvPiece& d, int64_t row, int lane) {
    const uint8_t* wr = d.W + uint64_t(row) * d.rb;
    const int64_t K = d.K;
    const float* __restrict__ x = d.x;
    switch (d.type) {
        case T_Q8_0: {
            const int64_t nb = K / 32;
            float acc = 0.f;
            for (int64_t b = 0; b < nb; ++b)
                acc += cu::quant_block_dot<T_Q8_0>(wr + b * 34, x + b * 32, lane);
            return acc;
        }
        case T_Q4_K: {
            const int64_t nb = K / 256;
            float acc = 0.f;
            for (int64_t b = 0; b < nb; ++b)
                acc += cu::quant_block_dot<T_Q4_K>(wr + b * 144, x + b * 256, lane);
            return acc;
        }
        case T_IQ2_XXS: {
            const int64_t nb = K / 256;
            float acc = 0.f;
            for (int64_t b = 0; b < nb; ++b)
                acc += cu::quant_block_dot<T_IQ2_XXS>(wr + b * 66, x + b * 256, lane);
            return acc;
        }
        case T_IQ2_XS: {
            const int64_t nb = K / 256;
            float acc = 0.f;
            for (int64_t b = 0; b < nb; ++b)
                acc += cu::quant_block_dot<T_IQ2_XS>(wr + b * 74, x + b * 256, lane);
            return acc;
        }
        case T_IQ2_S: {
            const int64_t nb = K / 256;
            float acc = 0.f;
            for (int64_t b = 0; b < nb; ++b)
                acc += cu::quant_block_dot<T_IQ2_S>(wr + b * 82, x + b * 256, lane);
            return acc;
        }
        case T_IQ3_XXS: {
            const int64_t nb = K / 256;
            float acc = 0.f;
            for (int64_t b = 0; b < nb; ++b)
                acc += cu::quant_block_dot<T_IQ3_XXS>(wr + b * 98, x + b * 256, lane);
            return acc;
        }
        case T_IQ3_S: {
            const int64_t nb = K / 256;
            float acc = 0.f;
            for (int64_t b = 0; b < nb; ++b)
                acc += cu::quant_block_dot<T_IQ3_S>(wr + b * 110, x + b * 256, lane);
            return acc;
        }
        case T_IQ4_XS: {
            const int64_t nb = K / 256;
            float acc = 0.f;
            for (int64_t b = 0; b < nb; ++b)
                acc += cu::quant_block_dot<T_IQ4_XS>(wr + b * 136, x + b * 256, lane);
            return acc;
        }
        case T_BF16: {
            float acc = 0.f;
            for (int64_t i = int64_t(lane) * 4; i < K; i += 128) {
                const uint2 w = *reinterpret_cast<const uint2*>(wr + size_t(i) * 2);
                const float4 xv = *reinterpret_cast<const float4*>(x + i);
                acc = fmaf(__uint_as_float((w.x & 0xffffu) << 16), xv.x, acc);
                acc = fmaf(__uint_as_float(w.x & 0xffff0000u), xv.y, acc);
                acc = fmaf(__uint_as_float((w.y & 0xffffu) << 16), xv.z, acc);
                acc = fmaf(__uint_as_float(w.y & 0xffff0000u), xv.w, acc);
            }
            return acc;
        }
        case T_F32: {
            float acc = 0.f;
            const float* wf = reinterpret_cast<const float*>(wr);
            for (int64_t i = int64_t(lane) * 4; i < K; i += 128) {
                const float4 w = *reinterpret_cast<const float4*>(wf + i);
                const float4 xv = *reinterpret_cast<const float4*>(x + i);
                acc = fmaf(w.x, xv.x, acc);
                acc = fmaf(w.y, xv.y, acc);
                acc = fmaf(w.z, xv.z, acc);
                acc = fmaf(w.w, xv.w, acc);
            }
            return acc;
        }
        default:
            return 0.f;
    }
}

__global__ void __launch_bounds__(256) gemv_group_kernel(GemvGroup g) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    int b = blockIdx.x;
    int mi = 0;
    while (mi < g.n && b >= g.blocks[mi]) {
        b -= g.blocks[mi];
        ++mi;
    }
    if (mi >= g.n) return;
    const GemvPiece& d = g.m[mi];
    const int64_t row = int64_t(b) * 8 + warp;
    if (row >= d.N) return;
    float acc = gemv_piece_partial(d, row, lane);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) {
        if (d.add_vec) acc += d.add_vec[row];
        if (d.y) d.y[row] = acc;
        if (d.streams) {
            const int i = int(row);
            const float s0 = d.streams[i];
            const float s1 = d.streams[kH + i];
            const float s2 = d.streams[2 * kH + i];
            const float* mx = d.mix9;
            const float* wr3 = d.write3;
            d.streams[i] = mx[0] * s0 + mx[1] * s1 + mx[2] * s2 + wr3[0] * acc;
            d.streams[kH + i] = mx[3] * s0 + mx[4] * s1 + mx[5] * s2 + wr3[1] * acc;
            d.streams[2 * kH + i] = mx[6] * s0 + mx[7] * s1 + mx[8] * s2 + wr3[2] * acc;
        }
    }
}

template <int TYPE>
void launch_moe_up_type(const ExpertBatch& b, const float* x, float* y) {
    moe_up_batch_kernel<TYPE>
        <<<dim3(kExpertHidden / 8, kTopK), 256>>>(b, x, y);
}
template <int TYPE>
void launch_moe_down_type(const ExpertBatch& b, const float* x, float* y) {
    moe_down_batch_kernel<TYPE>
        <<<dim3(kLatent / 8, kTopK), 256>>>(b, x, y);
}

void launch_moe_up_batch(uint32_t type, const ExpertBatch& b, const float* x, float* y) {
    switch (type) {
        case T_Q8_0: launch_moe_up_type<T_Q8_0>(b, x, y); break;
        case T_Q4_K: launch_moe_up_type<T_Q4_K>(b, x, y); break;
        case T_IQ2_XXS: launch_moe_up_type<T_IQ2_XXS>(b, x, y); break;
        case T_IQ2_XS: launch_moe_up_type<T_IQ2_XS>(b, x, y); break;
        case T_IQ2_S: launch_moe_up_type<T_IQ2_S>(b, x, y); break;
        case T_IQ3_XXS: launch_moe_up_type<T_IQ3_XXS>(b, x, y); break;
        case T_IQ3_S: launch_moe_up_type<T_IQ3_S>(b, x, y); break;
        case T_IQ4_XS: launch_moe_up_type<T_IQ4_XS>(b, x, y); break;
        default:
            throw std::runtime_error("moe_up_batch: unsupported quant type " +
                                     std::to_string(type));
    }
}
void launch_moe_down_batch(uint32_t type, const ExpertBatch& b, const float* x, float* y) {
    switch (type) {
        case T_Q8_0: launch_moe_down_type<T_Q8_0>(b, x, y); break;
        case T_Q4_K: launch_moe_down_type<T_Q4_K>(b, x, y); break;
        case T_IQ2_XXS: launch_moe_down_type<T_IQ2_XXS>(b, x, y); break;
        case T_IQ2_XS: launch_moe_down_type<T_IQ2_XS>(b, x, y); break;
        case T_IQ2_S: launch_moe_down_type<T_IQ2_S>(b, x, y); break;
        case T_IQ3_XXS: launch_moe_down_type<T_IQ3_XXS>(b, x, y); break;
        case T_IQ3_S: launch_moe_down_type<T_IQ3_S>(b, x, y); break;
        case T_IQ4_XS: launch_moe_down_type<T_IQ4_XS>(b, x, y); break;
        default:
            throw std::runtime_error("moe_down_batch: unsupported quant type " +
                                     std::to_string(type));
    }
}


template <int TYPE, int TT>
void launch_quant_batch_t(const uint8_t* W, int64_t K, int64_t N, uint64_t row_bytes,
                          const float* x, float* y, bool act, const float* add_vec,
                          float* streams_b, const float* mix9, const float* write3,
                          int stream_H, bool two_acc) {
    if constexpr (TT <= 4) {
        const int blocks = int((N + 15) / 16);
        cu::quant_gemv_batch_pair_kernel<TYPE, TT><<<blocks, 256>>>(
            W, K, N, row_bytes, x, y, act, add_vec, streams_b, mix9, write3, stream_H,
            two_acc);
    } else {
        const int blocks = int((N + 7) / 8);
        cu::quant_gemv_batch_kernel<TYPE, TT><<<blocks, 256>>>(
            W, K, N, row_bytes, x, y, act, add_vec, streams_b, mix9, write3, stream_H);
    }
}
template <int DK, int TT>
void launch_dense_batch_t(const uint8_t* W, int64_t K, int64_t N, uint64_t row_bytes,
                          const float* x, float* y, bool act, const float* add_vec,
                          float* streams_b, const float* mix9, const float* write3,
                          int stream_H, bool two_acc) {
    (void)two_acc;
    if constexpr (TT <= 4) {
        const int blocks = int((N + 15) / 16);
        cu::dense_gemv_batch_pair_kernel<DK, TT><<<blocks, 256>>>(
            W, K, N, row_bytes, x, y, act, add_vec, streams_b, mix9, write3, stream_H);
    } else {
        const int blocks = int((N + 7) / 8);
        cu::dense_gemv_batch_kernel<DK, TT><<<blocks, 256>>>(
            W, K, N, row_bytes, x, y, act, add_vec, streams_b, mix9, write3, stream_H);
    }
}

template <int TT>
void launch_gemv_batch_tt(uint32_t type, const uint8_t* W, int64_t K, int64_t N,
                          uint64_t row_bytes, const float* x, float* y, bool act,
                          const float* add_vec, float* streams_b, const float* mix9,
                          const float* write3, int stream_H, bool two_acc) {
    switch (type) {
        case T_F32: launch_dense_batch_t<cu::kDenseF32, TT>(W, K, N, row_bytes, x, y, act, add_vec, streams_b, mix9, write3, stream_H, two_acc); break;
        case T_F16: launch_dense_batch_t<cu::kDenseF16, TT>(W, K, N, row_bytes, x, y, act, add_vec, streams_b, mix9, write3, stream_H, two_acc); break;
        case T_BF16: launch_dense_batch_t<cu::kDenseBF16, TT>(W, K, N, row_bytes, x, y, act, add_vec, streams_b, mix9, write3, stream_H, two_acc); break;
        case T_Q8_0:
            if (K % 32) throw std::runtime_error("gemv_batch: K % 32");
            launch_quant_batch_t<T_Q8_0, TT>(W, K, N, row_bytes, x, y, act, add_vec, streams_b, mix9, write3, stream_H, two_acc);
            break;
        case T_Q4_K:
            if (K % 256) throw std::runtime_error("gemv_batch: K % 256");
            launch_quant_batch_t<T_Q4_K, TT>(W, K, N, row_bytes, x, y, act, add_vec, streams_b, mix9, write3, stream_H, two_acc);
            break;
        case T_IQ2_XXS:
            if (K % 256) throw std::runtime_error("gemv_batch: K % 256");
            launch_quant_batch_t<T_IQ2_XXS, TT>(W, K, N, row_bytes, x, y, act, add_vec, streams_b, mix9, write3, stream_H, two_acc);
            break;
        case T_IQ2_XS:
            if (K % 256) throw std::runtime_error("gemv_batch: K % 256");
            launch_quant_batch_t<T_IQ2_XS, TT>(W, K, N, row_bytes, x, y, act, add_vec, streams_b, mix9, write3, stream_H, two_acc);
            break;
        case T_IQ2_S:
            if (K % 256) throw std::runtime_error("gemv_batch: K % 256");
            launch_quant_batch_t<T_IQ2_S, TT>(W, K, N, row_bytes, x, y, act, add_vec, streams_b, mix9, write3, stream_H, two_acc);
            break;
        case T_IQ3_XXS:
            if (K % 256) throw std::runtime_error("gemv_batch: K % 256");
            launch_quant_batch_t<T_IQ3_XXS, TT>(W, K, N, row_bytes, x, y, act, add_vec, streams_b, mix9, write3, stream_H, two_acc);
            break;
        case T_IQ3_S:
            if (K % 256) throw std::runtime_error("gemv_batch: K % 256");
            launch_quant_batch_t<T_IQ3_S, TT>(W, K, N, row_bytes, x, y, act, add_vec, streams_b, mix9, write3, stream_H, two_acc);
            break;
        case T_IQ4_XS:
            if (K % 256) throw std::runtime_error("gemv_batch: K % 256");
            launch_quant_batch_t<T_IQ4_XS, TT>(W, K, N, row_bytes, x, y, act, add_vec, streams_b, mix9, write3, stream_H, two_acc);
            break;
        default:
            throw std::runtime_error("gemv_batch: unsupported quant type " +
                                     std::to_string(type));
    }
}

// ---- Q4T q8_2 residual dp4a dense GEMV helpers (stream-safe scratch) ----
struct Q4TStreamScratch {
    uint8_t* q8 = nullptr;
    float4* ds = nullptr;
    uint64_t* masks = nullptr;
};
inline Q4TStreamScratch& q4t_scratch(cudaStream_t stream) {
    static Q4TStreamScratch sc[2];
    Q4TStreamScratch& c = sc[stream == nullptr ? 0 : 1];
    if (!c.q8) {
        if (cudaMalloc(reinterpret_cast<void**>(&c.q8), 700000) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&c.ds),
                       size_t(12000) * sizeof(float4)) != cudaSuccess ||
            cudaMalloc(&c.masks, size_t(80) * 16 * sizeof(uint64_t)) != cudaSuccess) {
            c.q8 = nullptr;
            c.ds = nullptr;
            c.masks = nullptr;
            throw std::runtime_error("q4t scratch alloc failed");
        }
    }
    return c;
}

struct Q4TPieceIn {
    const uint8_t* W = nullptr;
    int64_t K = 0, N = 0;
    uint64_t rb = 0;
    float* y = nullptr;
    uint32_t type = 0;
    const float* x = nullptr;
    const float* add_vec = nullptr;
    float* streams = nullptr;
    const float* mix9 = nullptr;
    const float* write3 = nullptr;
    float alpha = 1.f, beta = 0.f;
};

inline void q4t_gemv_all(const Q4TPieceIn* in_pieces, int n, int M, int stream_H,
                         bool act, cudaStream_t stream) {
    if (n <= 0 || M <= 0) return;
    if (n > 8) throw std::runtime_error("q4t_gemv_all: too many pieces");
    Q4TStreamScratch& sc = q4t_scratch(stream);
    const float* x = in_pieces[0].x;
    const int64_t K = in_pieces[0].K;
    for (int off = 0; off < M; off += 4) {
        const int tt = std::min(4, M - off);
        q81::quantize_q8_2(x + off * K, tt, K, sc.q8, sc.ds, false, stream);
        q81::GemvPieceQ4T p[8];
        for (int i = 0; i < n; ++i) {
            const Q4TPieceIn& q = in_pieces[i];
            p[i] = q81::GemvPieceQ4T{};
            p[i].W = q.W; p[i].K = q.K; p[i].N = q.N; p[i].rb = q.rb;
            p[i].y = q.y ? q.y + int64_t(off) * q.N : nullptr;
            p[i].type = q.type; p[i].qx = sc.q8; p[i].dsx = sc.ds;
            p[i].add_vec = q.add_vec ? q.add_vec + int64_t(off) * q.N : nullptr;
            p[i].streams =
                q.streams ? q.streams + int64_t(off) * 3 * stream_H : nullptr;
            p[i].mix9 = q.mix9; p[i].write3 = q.write3;
            p[i].alpha = q.alpha; p[i].beta = q.beta;
        }
        q81::gemv_group_q4t(p, n, tt, stream_H, act, stream);
    }
}

void launch_gemv_batch(uint32_t type, const uint8_t* W, int64_t K, int64_t N,
                       uint64_t row_bytes, const float* x, float* y, int M, bool act = false,
                       const float* add_vec = nullptr, float* streams_b = nullptr,
                       const float* mix9 = nullptr, const float* write3 = nullptr,
                       int stream_H = 0, bool two_acc = false, cudaStream_t stream = 0) {
    if (M <= 0) return;
    if (q4t_enabled() && q81::q4t_supported(type, K, N)) {
        Q4TPieceIn q{};
        q.W = W; q.K = K; q.N = N; q.rb = row_bytes; q.y = y; q.type = type; q.x = x;
        q.add_vec = add_vec; q.streams = streams_b; q.mix9 = mix9; q.write3 = write3;
        q4t_gemv_all(&q, 1, M, stream_H, act, stream);
        return;
    }
    if (fast_kernels_enabled() && fast_dense_shape_ok(type, K)) {
        if (dense_type_packed(type, K)) {
            fast::packed::packed_gemv_batch(type, W, K, N, row_bytes, x, y, M, act,
                                            add_vec, streams_b, mix9, write3, stream_H,
                                            stream);
            return;
        }
        // Fast kernels use the same parity-block kernel for M=1 and verify
        // batches (the single-token streamed stages below use this same path).
        fast::gemv_batch(type, W, K, N, row_bytes, x, y, M, act, add_vec, streams_b,
                         mix9, write3, stream_H, stream);
        return;
    }
    if (M == 1) launch_gemv_batch_tt<1>(type, W, K, N, row_bytes, x, y, act, add_vec, streams_b, mix9, write3, stream_H, two_acc);
    else if (M == 2) launch_gemv_batch_tt<2>(type, W, K, N, row_bytes, x, y, act, add_vec, streams_b, mix9, write3, stream_H, two_acc);
    else if (M == 3) launch_gemv_batch_tt<3>(type, W, K, N, row_bytes, x, y, act, add_vec, streams_b, mix9, write3, stream_H, two_acc);
    else if (M == 4) launch_gemv_batch_tt<4>(type, W, K, N, row_bytes, x, y, act, add_vec, streams_b, mix9, write3, stream_H, two_acc);
    else if (M <= 8) launch_gemv_batch_tt<8>(type, W, K, N, row_bytes, x, y, act, add_vec, streams_b, mix9, write3, stream_H, two_acc);
    else throw std::runtime_error("gemv_batch: batch size > 8 unsupported");
}

// Grouped heterogeneous batched GEMV pieces (2 rows/warp) for M=2..4
// decode/verify: one kernel launch per projection group (GDN q/k/v/gate/
// alpha/beta, attention q/k/v/idx_k, router gate/latent_down).
struct GemvBatchPiece {
    const uint8_t* W;
    int64_t K;
    int64_t N;
    uint64_t rb;
    float* y;
    uint32_t type;
    const float* x;
};
struct GemvBatchGroup {
    GemvBatchPiece m[kMaxGemvGroup];
    int32_t blocks[kMaxGemvGroup];
    int32_t n;
};

template <int TYPE, int TT>
__device__ __forceinline__ void gemv_batch_group_quant(const GemvBatchPiece& d,
                                                       int64_t r0, bool has1, int lane) {
    constexpr int BE = cu::BlockInfo<TYPE>::kElems;
    constexpr int BB = cu::BlockInfo<TYPE>::kBytes;
    constexpr int CH = cu::BlockInfo<TYPE>::kChunk;
    const uint8_t* wr0 = d.W + uint64_t(r0) * d.rb;
    const uint8_t* wr1 = wr0 + d.rb;
    const int64_t nb = d.K / BE;
    float acc0[TT], acc1[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) { acc0[t] = 0.f; acc1[t] = 0.f; }
    for (int64_t b = 0; b < nb; ++b) {
        float o0[TT], o1[TT];
        cu::quant_block_dot_pair<TYPE, TT>(wr0 + b * BB, wr1 + b * BB, d.x + b * BE,
                                           d.K, lane, has1, o0, o1);
#pragma unroll
        for (int t = 0; t < TT; ++t) { acc0[t] += o0[t]; if (has1) acc1[t] += o1[t]; }
    }
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        float a = acc0[t], b = acc1[t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            a += __shfl_xor_sync(0xffffffffu, a, o);
            if (has1) b += __shfl_xor_sync(0xffffffffu, b, o);
        }
        if (lane == 0) {
            d.y[int64_t(t) * d.N + r0] = a;
            if (has1) d.y[int64_t(t) * d.N + r0 + 1] = b;
        }
    }
}

template <int DK, int TT>
__device__ __forceinline__ void gemv_batch_group_dense(const GemvBatchPiece& d,
                                                       int64_t r0, bool has1, int lane) {
    const uint8_t* wr0 = d.W + uint64_t(r0) * d.rb;
    const uint8_t* wr1 = wr0 + d.rb;
    float acc0[TT], acc1[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) { acc0[t] = 0.f; acc1[t] = 0.f; }
    if constexpr (DK == cu::kDenseF32) {
        const float* wf0 = reinterpret_cast<const float*>(wr0);
        const float* wf1 = reinterpret_cast<const float*>(wr1);
        for (int64_t i = int64_t(lane) * 4; i < d.K; i += 128) {
            const float4 w0 = *reinterpret_cast<const float4*>(wf0 + i);
            const float4 w1 = has1 ? *reinterpret_cast<const float4*>(wf1 + i)
                                   : make_float4(0, 0, 0, 0);
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float4 xv = *reinterpret_cast<const float4*>(d.x + int64_t(t) * d.K + i);
                acc0[t] = fmaf(w0.x, xv.x, acc0[t]);
                acc0[t] = fmaf(w0.y, xv.y, acc0[t]);
                acc0[t] = fmaf(w0.z, xv.z, acc0[t]);
                acc0[t] = fmaf(w0.w, xv.w, acc0[t]);
                if (has1) {
                    acc1[t] = fmaf(w1.x, xv.x, acc1[t]);
                    acc1[t] = fmaf(w1.y, xv.y, acc1[t]);
                    acc1[t] = fmaf(w1.z, xv.z, acc1[t]);
                    acc1[t] = fmaf(w1.w, xv.w, acc1[t]);
                }
            }
        }
    } else if constexpr (DK == cu::kDenseBF16) {
        for (int64_t i = int64_t(lane) * 4; i < d.K; i += 128) {
            const uint2 w0 = *reinterpret_cast<const uint2*>(wr0 + size_t(i) * 2);
            const uint2 w1 = has1 ? *reinterpret_cast<const uint2*>(wr1 + size_t(i) * 2)
                                  : make_uint2(0, 0);
            const float a0 = __uint_as_float((w0.x & 0xffffu) << 16);
            const float a1 = __uint_as_float(w0.x & 0xffff0000u);
            const float a2 = __uint_as_float((w0.y & 0xffffu) << 16);
            const float a3 = __uint_as_float(w0.y & 0xffff0000u);
            const float b0 = __uint_as_float((w1.x & 0xffffu) << 16);
            const float b1 = __uint_as_float(w1.x & 0xffff0000u);
            const float b2 = __uint_as_float((w1.y & 0xffffu) << 16);
            const float b3 = __uint_as_float(w1.y & 0xffff0000u);
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float4 xv = *reinterpret_cast<const float4*>(d.x + int64_t(t) * d.K + i);
                acc0[t] = fmaf(a0, xv.x, acc0[t]);
                acc0[t] = fmaf(a1, xv.y, acc0[t]);
                acc0[t] = fmaf(a2, xv.z, acc0[t]);
                acc0[t] = fmaf(a3, xv.w, acc0[t]);
                if (has1) {
                    acc1[t] = fmaf(b0, xv.x, acc1[t]);
                    acc1[t] = fmaf(b1, xv.y, acc1[t]);
                    acc1[t] = fmaf(b2, xv.z, acc1[t]);
                    acc1[t] = fmaf(b3, xv.w, acc1[t]);
                }
            }
        }
    } else {
        for (int64_t i = int64_t(lane) * 4; i < d.K; i += 128) {
            const uint2 w0 = *reinterpret_cast<const uint2*>(wr0 + size_t(i) * 2);
            const uint2 w1 = has1 ? *reinterpret_cast<const uint2*>(wr1 + size_t(i) * 2)
                                  : make_uint2(0, 0);
            const float a0 = __half2float(__ushort_as_half(uint16_t(w0.x & 0xffffu)));
            const float a1 = __half2float(__ushort_as_half(uint16_t(w0.x >> 16)));
            const float a2 = __half2float(__ushort_as_half(uint16_t(w0.y & 0xffffu)));
            const float a3 = __half2float(__ushort_as_half(uint16_t(w0.y >> 16)));
            const float b0 = __half2float(__ushort_as_half(uint16_t(w1.x & 0xffffu)));
            const float b1 = __half2float(__ushort_as_half(uint16_t(w1.x >> 16)));
            const float b2 = __half2float(__ushort_as_half(uint16_t(w1.y & 0xffffu)));
            const float b3 = __half2float(__ushort_as_half(uint16_t(w1.y >> 16)));
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float4 xv = *reinterpret_cast<const float4*>(d.x + int64_t(t) * d.K + i);
                acc0[t] = fmaf(a0, xv.x, acc0[t]);
                acc0[t] = fmaf(a1, xv.y, acc0[t]);
                acc0[t] = fmaf(a2, xv.z, acc0[t]);
                acc0[t] = fmaf(a3, xv.w, acc0[t]);
                if (has1) {
                    acc1[t] = fmaf(b0, xv.x, acc1[t]);
                    acc1[t] = fmaf(b1, xv.y, acc1[t]);
                    acc1[t] = fmaf(b2, xv.z, acc1[t]);
                    acc1[t] = fmaf(b3, xv.w, acc1[t]);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        float a = acc0[t], b = acc1[t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            a += __shfl_xor_sync(0xffffffffu, a, o);
            if (has1) b += __shfl_xor_sync(0xffffffffu, b, o);
        }
        if (lane == 0) {
            d.y[int64_t(t) * d.N + r0] = a;
            if (has1) d.y[int64_t(t) * d.N + r0 + 1] = b;
        }
    }
}

template <int TT>
__global__ void __launch_bounds__(256) gemv_batch_group_kernel(GemvBatchGroup g) {
    int b = blockIdx.x;
    int mi = 0;
    while (mi < g.n && b >= g.blocks[mi]) {
        b -= g.blocks[mi];
        ++mi;
    }
    if (mi >= g.n) return;
    const GemvBatchPiece& d = g.m[mi];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t r0 = (int64_t(b) * 8 + warp) * 2;
    if (r0 >= d.N) return;
    const bool has1 = r0 + 1 < d.N;
    switch (d.type) {
        case T_F32: gemv_batch_group_dense<cu::kDenseF32, TT>(d, r0, has1, lane); return;
        case T_F16: gemv_batch_group_dense<cu::kDenseF16, TT>(d, r0, has1, lane); return;
        case T_BF16: gemv_batch_group_dense<cu::kDenseBF16, TT>(d, r0, has1, lane); return;
        case T_Q8_0: gemv_batch_group_quant<T_Q8_0, TT>(d, r0, has1, lane); return;
        case T_Q4_K: gemv_batch_group_quant<T_Q4_K, TT>(d, r0, has1, lane); return;
        case T_IQ2_XXS: gemv_batch_group_quant<T_IQ2_XXS, TT>(d, r0, has1, lane); return;
        case T_IQ2_XS: gemv_batch_group_quant<T_IQ2_XS, TT>(d, r0, has1, lane); return;
        case T_IQ2_S: gemv_batch_group_quant<T_IQ2_S, TT>(d, r0, has1, lane); return;
        case T_IQ3_XXS: gemv_batch_group_quant<T_IQ3_XXS, TT>(d, r0, has1, lane); return;
        case T_IQ3_S: gemv_batch_group_quant<T_IQ3_S, TT>(d, r0, has1, lane); return;
        case T_IQ4_XS: gemv_batch_group_quant<T_IQ4_XS, TT>(d, r0, has1, lane); return;
        default: return;
    }
}

void launch_gemv_batch_pieces(const GemvBatchPiece* pieces, int n, int M,
                              cudaStream_t stream = 0) {
    if (n <= 0) return;
    if (q4t_enabled()) {
        int qi[8], ni = 0, ex[8], ne = 0;
        const float* x0 = pieces[0].x;
        const int64_t K0 = pieces[0].K;
        for (int i = 0; i < n; ++i) {
            if (q81::q4t_supported(pieces[i].type, pieces[i].K, pieces[i].N) &&
                pieces[i].x == x0 && pieces[i].K == K0)
                qi[ni++] = i;
            else
                ex[ne++] = i;
        }
        if (ni > 0) {
            Q4TPieceIn q[8];
            for (int j = 0; j < ni; ++j) {
                const GemvBatchPiece& b = pieces[qi[j]];
                q[j] = Q4TPieceIn{};
                q[j].W = b.W; q[j].K = b.K; q[j].N = b.N; q[j].rb = b.rb;
                q[j].y = b.y; q[j].type = b.type; q[j].x = b.x;
            }
            q4t_gemv_all(q, ni, M, 0, false, stream);
        }
        if (ne == 0) return;
        if (M == 1) {
            fast::GemvPiece p1[8];
            for (int j = 0; j < ne; ++j) {
                const GemvBatchPiece& b = pieces[ex[j]];
                p1[j] = {};
                p1[j].W = b.W; p1[j].K = b.K; p1[j].N = b.N; p1[j].rb = b.rb;
                p1[j].y = b.y; p1[j].type = b.type; p1[j].x = b.x;
            }
            fast::gemv_group(p1, ne, stream);
        } else {
            fast::GemvBatchPiece unp[8];
            for (int j = 0; j < ne; ++j) {
                const GemvBatchPiece& b = pieces[ex[j]];
                unp[j] = {};
                unp[j].W = b.W; unp[j].K = b.K; unp[j].N = b.N; unp[j].rb = b.rb;
                unp[j].y = b.y; unp[j].type = b.type; unp[j].x = b.x;
            }
            fast::gemv_batch_group(unp, ne, M, stream);
        }
        return;
    }
    bool fast_ok = fast_kernels_enabled();
    if (fast_ok) {
        for (int i = 0; i < n; ++i)
            if (!fast_dense_shape_ok(pieces[i].type, pieces[i].K)) { fast_ok = false; break; }
    }
    if (fast_ok) {
        if (n > kMaxGemvGroup) throw std::runtime_error("gemv_batch_pieces: too many");
        fast::GemvBatchPiece pk[kMaxGemvGroup], unp[kMaxGemvGroup];
        int np = 0, nu = 0;
        for (int i = 0; i < n; ++i) {
            fast::GemvBatchPiece fp{};
            fp.W = pieces[i].W; fp.K = pieces[i].K; fp.N = pieces[i].N;
            fp.rb = pieces[i].rb; fp.y = pieces[i].y; fp.type = pieces[i].type;
            fp.x = pieces[i].x;
            if (dense_type_packed(pieces[i].type, pieces[i].K)) pk[np++] = fp;
            else unp[nu++] = fp;
        }
        if (np > 0) fast::packed::packed_gemv_batch_group(pk, np, M, stream);
        if (nu > 0) fast::gemv_batch_group(unp, nu, M, stream);
        return;
    }
    // Non-fast fallback only runs on the caller's default stream (two-stream
    // routed decode is gated on fast_kernels_enabled()).
    if (M >= 2 && M <= 4) {
        if (n > kMaxGemvGroup) throw std::runtime_error("gemv_batch_pieces: too many");
        GemvBatchGroup g{};
        g.n = n;
        int total = 0;
        for (int i = 0; i < n; ++i) {
            g.m[i] = pieces[i];
            g.blocks[i] = int32_t((pieces[i].N + 15) / 16);
            total += g.blocks[i];
        }
        if (total <= 0) return;
        if (M == 2) gemv_batch_group_kernel<2><<<total, 256, 0, stream>>>(g);
        else if (M == 3) gemv_batch_group_kernel<3><<<total, 256, 0, stream>>>(g);
        else gemv_batch_group_kernel<4><<<total, 256, 0, stream>>>(g);
        return;
    }
    for (int i = 0; i < n; ++i) {
        const auto& p = pieces[i];
        launch_gemv_batch(p.type, p.W, p.K, p.N, p.rb, p.x, p.y, M, false);
    }
}

template <int TYPE>
void launch_moe_up_assign_t(const ExpertAssignBatch& b, int A, const float* x, float* y) {
    moe_up_assign_kernel<TYPE>
        <<<dim3(kExpertHidden / 8, A), 256>>>(b, x, y);
}
template <int TYPE>
void launch_moe_down_assign_t(const ExpertAssignBatch& b, int A, const float* x, float* y) {
    moe_down_assign_kernel<TYPE>
        <<<dim3(kLatent / 8, A), 256>>>(b, x, y);
}

void launch_moe_up_assign(uint32_t type, const ExpertAssignBatch& b, int A, const float* x,
                          float* y) {
    switch (type) {
        case T_Q8_0: launch_moe_up_assign_t<T_Q8_0>(b, A, x, y); break;
        case T_Q4_K: launch_moe_up_assign_t<T_Q4_K>(b, A, x, y); break;
        case T_IQ2_XXS: launch_moe_up_assign_t<T_IQ2_XXS>(b, A, x, y); break;
        case T_IQ2_XS: launch_moe_up_assign_t<T_IQ2_XS>(b, A, x, y); break;
        case T_IQ2_S: launch_moe_up_assign_t<T_IQ2_S>(b, A, x, y); break;
        case T_IQ3_XXS: launch_moe_up_assign_t<T_IQ3_XXS>(b, A, x, y); break;
        case T_IQ3_S: launch_moe_up_assign_t<T_IQ3_S>(b, A, x, y); break;
        case T_IQ4_XS: launch_moe_up_assign_t<T_IQ4_XS>(b, A, x, y); break;
        default:
            throw std::runtime_error("moe_up_assign: unsupported type " + std::to_string(type));
    }
}
void launch_moe_down_assign(uint32_t type, const ExpertAssignBatch& b, int A, const float* x,
                            float* y) {
    switch (type) {
        case T_Q8_0: launch_moe_down_assign_t<T_Q8_0>(b, A, x, y); break;
        case T_Q4_K: launch_moe_down_assign_t<T_Q4_K>(b, A, x, y); break;
        case T_IQ2_XXS: launch_moe_down_assign_t<T_IQ2_XXS>(b, A, x, y); break;
        case T_IQ2_XS: launch_moe_down_assign_t<T_IQ2_XS>(b, A, x, y); break;
        case T_IQ2_S: launch_moe_down_assign_t<T_IQ2_S>(b, A, x, y); break;
        case T_IQ3_XXS: launch_moe_down_assign_t<T_IQ3_XXS>(b, A, x, y); break;
        case T_IQ3_S: launch_moe_down_assign_t<T_IQ3_S>(b, A, x, y); break;
        case T_IQ4_XS: launch_moe_down_assign_t<T_IQ4_XS>(b, A, x, y); break;
        default:
            throw std::runtime_error("moe_down_assign: unsupported type " +
                                     std::to_string(type));
    }
}

template <int TYPE>
void launch_moe_up_group_exact_t(const ExpertGroupAssign& b, const float* xg, float* y) {
    moe_up_group_exact_kernel<TYPE>
        <<<dim3((kExpertHidden + 15) / 16, b.ngroups), 256>>>(b, xg, y);
}
template <int TYPE>
void launch_moe_down_group_exact_t(const ExpertGroupAssign& b, const float* xg, float* y) {
    moe_down_group_exact_kernel<TYPE>
        <<<dim3((kLatent + 15) / 16, b.ngroups), 256>>>(b, xg, y);
}
void launch_moe_up_group_exact(uint32_t type, const ExpertGroupAssign& b, const float* xg,
                               float* y) {
    switch (type) {
        case T_Q8_0: launch_moe_up_group_exact_t<T_Q8_0>(b, xg, y); break;
        case T_Q4_K: launch_moe_up_group_exact_t<T_Q4_K>(b, xg, y); break;
        case T_IQ2_XXS: launch_moe_up_group_exact_t<T_IQ2_XXS>(b, xg, y); break;
        case T_IQ2_XS: launch_moe_up_group_exact_t<T_IQ2_XS>(b, xg, y); break;
        case T_IQ2_S: launch_moe_up_group_exact_t<T_IQ2_S>(b, xg, y); break;
        case T_IQ3_XXS: launch_moe_up_group_exact_t<T_IQ3_XXS>(b, xg, y); break;
        case T_IQ3_S: launch_moe_up_group_exact_t<T_IQ3_S>(b, xg, y); break;
        case T_IQ4_XS: launch_moe_up_group_exact_t<T_IQ4_XS>(b, xg, y); break;
        default:
            throw std::runtime_error("moe_up_group_exact: unsupported type " +
                                     std::to_string(type));
    }
}
void launch_moe_down_group_exact(uint32_t type, const ExpertGroupAssign& b, const float* xg,
                                 float* y) {
    switch (type) {
        case T_Q8_0: launch_moe_down_group_exact_t<T_Q8_0>(b, xg, y); break;
        case T_Q4_K: launch_moe_down_group_exact_t<T_Q4_K>(b, xg, y); break;
        case T_IQ2_XXS: launch_moe_down_group_exact_t<T_IQ2_XXS>(b, xg, y); break;
        case T_IQ2_XS: launch_moe_down_group_exact_t<T_IQ2_XS>(b, xg, y); break;
        case T_IQ2_S: launch_moe_down_group_exact_t<T_IQ2_S>(b, xg, y); break;
        case T_IQ3_XXS: launch_moe_down_group_exact_t<T_IQ3_XXS>(b, xg, y); break;
        case T_IQ3_S: launch_moe_down_group_exact_t<T_IQ3_S>(b, xg, y); break;
        case T_IQ4_XS: launch_moe_down_group_exact_t<T_IQ4_XS>(b, xg, y); break;
        default:
            throw std::runtime_error("moe_down_group_exact: unsupported type " +
                                     std::to_string(type));
    }
}

void launch_gemv_group(const GemvPiece* pieces, int n, cudaStream_t stream = 0) {
    if (n <= 0) return;
    if (n > kMaxGemvGroup) throw std::runtime_error("gemv_group: too many pieces");
    if (q4t_enabled()) {
        int qi[8], ni = 0, ex[8], ne = 0;
        const float* x0 = pieces[0].x;
        const int64_t K0 = pieces[0].K;
        for (int i = 0; i < n; ++i) {
            if (q81::q4t_supported(pieces[i].type, pieces[i].K, pieces[i].N) &&
                pieces[i].x == x0 && pieces[i].K == K0)
                qi[ni++] = i;
            else
                ex[ne++] = i;
        }
        if (ni > 0) {
            Q4TPieceIn q[8];
            for (int j = 0; j < ni; ++j) {
                const GemvPiece& g = pieces[qi[j]];
                q[j] = Q4TPieceIn{};
                q[j].W = g.W; q[j].K = g.K; q[j].N = g.N; q[j].rb = g.rb;
                q[j].y = g.y; q[j].type = g.type; q[j].x = g.x;
                q[j].add_vec = g.add_vec; q[j].streams = g.streams;
                q[j].mix9 = g.mix9; q[j].write3 = g.write3;
            }
            q4t_gemv_all(q, ni, 1, kH, false, stream);
        }
        if (ne == 0) return;
        fast::GemvPiece un[8];
        for (int j = 0; j < ne; ++j) {
            const GemvPiece& g = pieces[ex[j]];
            un[j] = {};
            un[j].W = g.W; un[j].K = g.K; un[j].N = g.N; un[j].rb = g.rb;
            un[j].y = g.y; un[j].type = g.type; un[j].x = g.x;
            un[j].add_vec = g.add_vec; un[j].streams = g.streams;
            un[j].mix9 = g.mix9; un[j].write3 = g.write3;
        }
        fast::gemv_group(un, ne, stream);
        return;
    }
    bool fast_ok = fast_kernels_enabled();
    if (fast_ok) {
        for (int i = 0; i < n; ++i)
            if (!fast_dense_shape_ok(pieces[i].type, pieces[i].K)) { fast_ok = false; break; }
    }
    if (fast_ok) {
        fast::GemvPiece pk[kMaxGemvGroup], unp[kMaxGemvGroup];
        int np = 0, nu = 0;
        for (int i = 0; i < n; ++i) {
            fast::GemvPiece fp{};
            fp.W = pieces[i].W; fp.K = pieces[i].K; fp.N = pieces[i].N;
            fp.rb = pieces[i].rb; fp.y = pieces[i].y; fp.type = pieces[i].type;
            fp.x = pieces[i].x; fp.add_vec = pieces[i].add_vec;
            fp.streams = pieces[i].streams; fp.mix9 = pieces[i].mix9;
            fp.write3 = pieces[i].write3;
            if (dense_type_packed(pieces[i].type, pieces[i].K)) pk[np++] = fp;
            else unp[nu++] = fp;
        }
        if (np > 0) fast::packed::packed_gemv_group(pk, np, stream);
        if (nu > 0) fast::gemv_group(unp, nu, stream);
        return;
    }
    GemvGroup g{};
    g.n = n;
    int total = 0;
    for (int i = 0; i < n; ++i) {
        g.m[i] = pieces[i];
        g.blocks[i] = int32_t((pieces[i].N + 7) / 8);
        total += g.blocks[i];
    }
    if (total <= 0) return;
    gemv_group_kernel<<<total, 256, 0, stream>>>(g);
}

void clamp_relu2_host(float* v, int n) {
    for (int i = 0; i < n; ++i) {
        float c = 16.0f * std::tanh(v[i] / 16.0f);
        if (c < 0.f) c = 0.f;
        v[i] = c * c;
    }
}

struct DevMat {
    uint32_t type = 0;
    const uint8_t* d = nullptr;
    int64_t K = 0;
    int64_t N = 0;
    uint64_t row_bytes = 0;
    uint64_t bytes = 0;
    bool packed = false;
    bool head_soa = false;
};

void launch_gemv_single_streamed(const DevMat& m, const float* x, float* y, bool act,
                                 const float* add_vec, float* streams, const float* mix9,
                                 const float* write3, int stream_H,
                                 cudaStream_t stream = 0) {
    if (fast_kernels_enabled() && fast_dense_shape_ok(m.type, m.K)) {
        if (q4t_enabled() && !m.packed && q81::q4t_supported(m.type, m.K, m.N)) {
            Q4TPieceIn q{};
            q.W = m.d; q.K = m.K; q.N = m.N; q.rb = m.row_bytes; q.y = y; q.type = m.type;
            q.x = x; q.add_vec = add_vec; q.streams = streams; q.mix9 = mix9;
            q.write3 = write3;
            q4t_gemv_all(&q, 1, 1, stream_H, act, stream);
            return;
        }
        if (m.packed) {
            fast::packed::packed_gemv_batch(m.type, m.d, m.K, m.N, m.row_bytes, x, y, 1,
                                            act, add_vec, streams, mix9, write3, stream_H,
                                            stream);
            return;
        }
        fast::gemv_batch(m.type, m.d, m.K, m.N, m.row_bytes, x, y, 1, act, add_vec,
                         streams, mix9, write3, stream_H, stream);
        return;
    }
    GemvPiece p{};
    p.W = m.d; p.K = m.K; p.N = m.N; p.rb = m.row_bytes; p.y = y; p.type = m.type;
    p.x = x; p.add_vec = add_vec; p.streams = streams; p.mix9 = mix9; p.write3 = write3;
    launch_gemv_group(&p, 1, stream);
}

struct GpuMix {
    const float* read = nullptr;
    const float* write = nullptr;
    const float* mix = nullptr;
};

struct GpuGdn {
    DevMat q, k, v, gate, out, alpha, beta;
    const float* ssm_a = nullptr;
    const float* ssm_dt = nullptr;
    const float* conv = nullptr;
    const float* norm = nullptr;
};

struct GpuAttn {
    DevMat q, k, v, out, idx_q_b, idx_k, idx_proj;
    const float* idx_q_norm_w = nullptr;
    const float* idx_q_norm_b = nullptr;
    const float* idx_k_norm_w = nullptr;
    const float* idx_k_norm_b = nullptr;
};

struct GpuDense {
    DevMat up, down;
};

struct GpuMoe {
    DevMat gate_inp, latent_down, latent_up, up_shexp, down_shexp;
    DevMat up_exps, down_exps;
    const float* bias_host = nullptr;
    const float* bias_dev = nullptr;
    const float* pre_exp_norm = nullptr;
    const float* routed_norm = nullptr;
    uint64_t up_expert_bytes = 0;
    uint64_t down_expert_bytes = 0;
};

struct GpuLayer {
    bool is_gdn = false, has_ffn = false, is_moe = false;
    int gdp_idx = -1, attn_idx = -1;
    const float* attn_norm = nullptr;
    const float* ffn_norm = nullptr;
    GpuMix hc_attn, hc_ffn;
    const float* hc_moe_read = nullptr;
    GpuGdn gdn;
    GpuAttn attn;
    GpuDense dense;
    GpuMoe moe;
};

// Deterministic frequency-aware expert cache tables, calibrated offline from
// representative calibration prompts (chat-matched): essay/prose workload prompts,
// merged code+edit workload prompts, and standard pp512, generation 512-1024 tokens.
// - hot: top 3500 (layer,expert) pairs packed as layer*512+expert (desc freq)
// - centroid: top-32 per layer sparse routing histogram packed
//   key=(layer*512+expert) in low 16 bits, normalized count*10000 in high.
static const uint16_t kHot_essay[] = {
  17213,17804,14951,7316,15455,9660,17193,11574,15180,14570,15742,14155,9189,18894,19347,16815,10159,16951,12737,11821,
  7262,17794,7242,19230,17539,17862,16967,17362,6812,12587,15328,14682,10297,18886,11568,11352,16641,14906,7573,18464,
  12669,7935,4688,6548,15199,7427,12878,5574,15570,15356,17633,15494,11418,14435,18475,14984,6476,18517,2114,17850,
  16921,15241,11770,11483,15219,15000,17573,15732,9813,18708,8997,11736,10052,15761,15642,17197,5197,11278,7642,10155,
  9893,8169,17514,16461,15730,15191,11577,7576,7609,15411,12795,11626,7951,18912,7532,15244,14312,12427,12338,9535,
  9468,16487,14936,11609,2853,6431,11907,15793,5441,17470,11735,8768,17186,8931,18590,14648,17781,12616,18842,17870,
  16401,11661,10443,10549,19201,14500,14035,11518,17763,17465,15556,15502,5263,17150,11983,11674,8767,2069,14391,7848,
  16573,12133,10429,6249,16889,16812,12393,6973,7713,5622,17183,6854,2609,10310,7561,18557,13868,17198,13306,9753,
  13207,11607,11285,9557,12988,7743,12253,12245,10110,7153,9449,9161,7112,16735,4879,18952,13271,9705,8172,7428,
  12709,15690,12742,9150,16595,12625,12508,11938,17123,2707,19314,17846,16569,16687,15565,9843,7860,15572,13191,12518,
  7568,17346,15032,8880,6320,16678,16471,11431,10513,6421,10230,4556,15535,14531,11869,9511,5603,17528,15763,13143,
  11545,10704,9656,16505,14615,11610,7410,7018,13824,11909,11317,18810,9613,6274,5418,19086,17359,16793,16629,12868,
  9493,8182,5332,3848,3735,19383,12998,9208,5354,15643,13308,8881,7454,7450,5224,15030,14801,12870,9350,8770,
  8085,7694,5230,17671,17303,17224,12184,11376,14426,13113,10167,8981,8914,19089,18891,18822,18592,18459,11925,8964,
  7980,18480,10565,7835,7570,6334,5571,17435,15337,11765,11559,10130,6482,17493,17086,14213,11999,7577,7531,17525,
  16725,14769,14756,14515,12679,8176,7955,7385,6629,17074,15323,12451,11505,10107,10077,2818,19109,15747,13892,10368,
  8722,5474,19227,19189,19092,17818,16784,15182,14664,10516,9762,9164,6785,5340,3802,18497,14458,14332,12439,12045,
  11850,11825,10028,8920,7335,6360,4713,16473,14829,13098,9908,9464,6701,6424,6381,5530,17700,16962,16730,15272,
  14041,9266,7494,7025,6271,19011,17033,12608,11879,11556,9057,5616,16715,14039,12354,9861,8883,7855,7788,6993,
  3940,14345,12644,12595,10637,10341,9899,9043,7818,7463,18837,17553,17057,16404,15336,14411,12753,9844,9811,9389,
  7921,5460,4760,19114,18666,17244,16450,15814,12842,12594,12530,12250,11895,10399,7390,7388,6644,4889,2857,19400,
  17879,14401,7613,4045,2946,2032,18528,14233,14188,9309,8901,7403,3960,16503,15094,12490,6800,19226,15613,14779,
  12572,12368,12022,8165,7106,6859,16772,14992,10616,10458,9542,9145,9081,8787,8749,7762,3717,19038,17661,17185,
  16946,16720,16706,14090,13112,10257,9969,9534,7923,19251,7433,6761,5413,5003,3771,2990,2541,2352,15813,14526,
  14522,13838,13825,12845,12332,11834,11801,7514,5440,2666,19349,15330,14070,11347,10562,9879,7685,4150,1709,18445,
  16902,13149,11702,10715,10278,10020,9055,7867,6560,4629,4330,2151,1936,18680,17650,15472,15342,12880,11395,9088,
  8045,6974,6295,5046,4217,4089,3692,3669,1876,16589,16567,15573,15078,14283,12653,10711,9977,8992,8106,7354,
  6846,6229,5113,5054,4212,19321,18820,17225,15648,15082,14960,14272,10096,8870,6952,6497,4872,4843,3990,15497,
  15357,14879,14827,14072,11299,10255,9278,9241,8056,6205,5588,1749,19404,16440,15128,15106,14891,14598,14427,13977,
  13289,13263,12604,11751,9964,9522,9384,6900,4842,2908,1913,19287,19172,18961,16562,14881,13237,12246,10273,10148,
  9974,9521,9502,9173,8727,7840,7708,7348,6975,6895,6794,6714,6588,6510,6397,6331,6255,6162,5387,4037,
  3787,3680,3593,15737,14633,12875,11986,10115,9442,9388,9148,7439,6915,6913,6174,5122,4483,3980,19170,17084,
  15015,14131,13915,13153,12754,11989,11897,9291,7697,7481,6267,5608,5007,4639,4431,4415,1823,1636,18878,18862,
  17868,17599,17392,16632,15797,14716,14183,12947,12866,11818,11761,11524,10214,9845,9349,9268,8052,7918,5549,5232,
  4059,3613,1580,19262,17695,16968,16802,16690,16609,16468,16443,15383,15267,14656,13224,12271,12046,10628,10485,10100,
  8009,6428,5404,3707,2884,19047,18438,16882,14775,14106,13869,13228,12212,10679,9878,6940,6304,3926,3595,19218,
  19130,18994,18943,18930,17911,17793,16854,15745,15313,14347,13885,10717,10667,10490,10375,9353,8065,7066,6847,5509,
  5462,5103,4851,3670,2625,2051,17187,16551,15855,15677,14636,14545,13923,13874,12984,12791,12648,12540,11503,10402,
  9990,9924,9887,9743,9558,8999,8067,8001,7982,7970,7945,7820,7217,5023,4789,4292,2276,2095,1903,1892,
  18867,18649,18594,17789,17136,17127,17056,16970,16781,15667,15512,15401,14527,14269,14109,11797,11588,10694,10569,10385,
  9566,9224,9202,9129,8872,7875,7287,6982,6832,4916,4419,4272,3032,2922,1588,18969,17313,16899,15707,15464,
  14161,13986,13930,12884,12548,12247,11943,10729,9281,8712,7269,6433,6382,6160,4375,4353,3877,2723,19401,18904,
  17828,17455,16994,16945,16827,15661,15265,15262,14431,14117,13155,12757,10472,10122,9299,8794,8173,8004,7190,7020,
  6956,6826,6186,4452,4012,19177,19116,18950,18919,18696,16620,15029,14794,14774,14108,13920,13908,13014,12813,12781,
  12172,12049,11862,11508,11422,9823,9218,8774,7383,7345,6752,6579,6478,6311,5458,5446,4996,4922,2571,1573,
  19444,18816,16976,16425,14154,12940,10451,9703,9283,6586,6570,6405,5367,4960,4933,3586,3028,2710,2339,2121,
  19274,19183,17607,17380,16975,16385,14150,12913,12891,12526,12447,10384,10381,10358,10334,10177,9724,9562,7209,6615,
  6408,6261,6165,5567,5272,4442,2115,1960,1954,1952,17453,16717,15478,15211,13883,13052,12574,12370,12360,11894,
  10244,9822,9403,9371,8846,7965,7556,7169,6624,6563,6430,5112,4476,4409,19020,18871,18762,17747,16688,15622,
  14010,12924,12347,12227,12011,11790,10552,10317,10073,9752,9234,9154,9044,8158,7960,7236,7126,6747,6736,5480,
  4689,4082,3978,3850,3793,3715,2876,2608,2399,2376,2005,19260,18872,18821,18778,18726,16906,14708,14676,14547,
  14386,14365,14135,14013,13029,12442,12243,12236,11572,9146,9132,8756,7873,6835,6369,6259,5234,4133,3953,3849,
  3773,3760,2258,2080,19320,19005,17796,17415,17130,16511,14340,13190,13012,12630,11852,10611,10499,10174,9989,9625,
  9458,9192,7768,7766,6866,6680,6169,5457,5248,4961,4762,4746,4565,4262,4193,2626,2556,2226,1843,1727,
  1720,1650,1593,19363,19300,19166,18564,17215,15140,14563,14054,13990,13835,13262,13074,12979,12850,12796,12641,12480,
  12286,11998,11991,11844,11649,10620,10162,10051,9598,9255,9239,7690,7360,6865,6861,6820,6549,5442,4708,4507,
  2440,1972,1629,1616,19364,19048,19030,18701,18532,15480,14525,14402,14385,13967,13949,13851,13032,12422,12391,11539,
  11393,10636,10369,10176,9760,9527,9513,9512,9109,8884,8122,8006,7774,7729,6954,6801,6795,5540,5467,5377,
  5126,5041,4955,4692,4154,3935,3739,3641,2867,2848,2636,2155,1896,19212,18828,17908,17746,17659,16813,16418,
  15844,15523,15324,14469,14275,14088,13909,12606,12554,11911,11840,10618,10615,10469,10445,9829,9707,9621,9604,9422,
  9058,7564,7457,7396,7202,6989,6856,6632,6605,6584,6487,5593,5546,4705,4534,4497,4023,3841,3710,2986,
  2186,1857,19452,19382,19181,19162,19136,18976,18948,18926,18923,18733,17038,16895,16816,16789,15812,15743,15421,15175,
  14875,14315,14301,14132,14043,14001,13942,13268,12992,12601,12299,12153,12068,11817,10738,10687,10668,10172,9436,8941,
  8840,7273,7043,7036,6759,6494,6244,5531,5136,4673,4332,4311,4257,3740,2802,2263,2030,19415,19102,18885,
  18709,18626,17631,17408,17235,15437,15086,14921,13982,13231,13181,13084,12262,12186,12179,12073,11958,11883,10441,10336,
  10199,9896,9782,8877,8151,8112,8066,7612,7333,7170,6773,6696,5330,4425,4328,4320,4297,4238,4002,3937,
  2562,2530,2120,1839,19408,19275,19153,18988,18929,18749,17677,17480,17429,17265,16602,15728,15626,15312,15295,15019,
  14874,14806,14473,14396,13876,12918,12773,12698,12204,12201,11858,11481,10661,10442,10363,9717,9714,9401,8706,7415,
  7149,6976,6669,5256,5209,5004,4927,4862,4849,4779,4682,4645,4591,4573,4473,4365,4030,3690,3009,2653,
  2079,1949,19140,18483,17621,17489,16915,15611,15010,14983,14661,14222,14059,14036,13948,13213,12930,12864,12670,12336,
  11952,11689,11388,10674,10646,10588,10390,10253,9836,9789,9497,9413,8970,8798,8790,8036,7784,7399,7150,7117,
  6618,6578,6305,6170,5570,4982,4848,4741,4488,4403,4381,4356,4035,4029,3840,3774,3762,3721,3035,2914,
  2739,2738,2706,2672,2282,2094,2091,1946,1598,19374,17251,15644,15170,14788,14758,14605,14172,14124,13927,13277,
  13185,12229,11939,11915,11803,11615,11544,11412,10246,10161,9482,9294,8816,7707,6689,6377,6145,5496,5422,5144,
  5035,5018,4820,4798,4421,4239,4228,4044,3859,3729,3697,3642,3017,2548,2538,2250,2085,1973,1912,1895,
  1703,19384,19159,18522,18454,17803,17696,16989,16916,16737,16640,15071,14973,14724,14672,14612,14571,13108,13001,12910,
  12445,12101,11864,11808,10289,10227,10211,10146,10012,9646,9572,9541,9398,9337,9316,9305,9275,9046,8915,8836,
  8807,7745,7744,7058,6782,6657,6628,5086,5081,5022,4925,4838,4767,4697,4666,4295,4232,4011,3918,3767,
  3765,3064,2939,2863,2477,2240,2194,19134,18663,17586,16908,15853,15481,14375,14243,14142,14067,13197,13189,12908,
  12389,12352,12055,12030,11962,11721,11679,11473,11293,10373,10263,10040,9981,9827,9213,7535,6864,6541,6373,6263,
  5586,5575,5160,4828,4808,4501,4432,4298,4285,4128,4111,3876,3858,3801,3063,2821,2770,2572,2348,2343,
  2054,2048,1875,1864,1816,1739,1599,19421,19369,19095,18827,18824,17719,16540,15501,15349,15259,15207,14832,14761,
  14651,14646,14560,14479,14383,13987,13968,13911,13878,13003,12865,12814,12277,12190,12020,11741,11723,11712,11562,10731,
  10608,10240,10015,10006,9814,9772,9741,9245,9172,9135,8942,7773,7696,7070,7007,6858,6786,6436,6375,5551,
  5359,5218,5216,5006,4975,4930,4923,4824,4679,4657,4609,4554,4370,4338,4305,4061,3973,3855,3779,3723,
  3044,2988,2948,2873,2406,1981,1953,1942,1619,19304,18779,17727,17151,17064,16876,16699,15627,15389,15309,14677,
  14270,14239,13984,13278,13214,13167,13069,13017,12926,12458,11929,11753,11478,10483,10476,9460,9295,9265,9124,9093,
  9048,8833,8778,8161,8105,8100,8055,8018,7795,7344,6665,6614,6542,6525,6422,6247,6226,5301,5148,5114,
  5032,4867,4732,4695,4611,4539,4351,4303,4293,4223,4140,3645,3071,2757,2680,2542,2193,2169,2118,2073,
  2045,2041,1732,1706,1615,19315,19078,19003,18900,18851,18633,18486,17873,17412,17125,16956,16926,16879,16655,15660,
  15347,14853,14809,14700,14370,14224,14207,14056,14012,13141,13094,12862,12697,12107,11908,11421,11288,10655,10312,10267,
  10067,10009,9851,9525,9506,9487,9470,8848,8800,8060,8037,7933,7736,7704,7601,7151,7111,7104,6807,6519,
  5620,5459,5410,5329,5294,4998,4990,4978,4947,4812,4634,4552,4455,4267,4144,4120,3622,2969,2959,2860,
  2780,2338,2295,2294,2284,1866,1696,1621,19244,18800,17605,17593,17203,17020,16535,16435,15659,15185,14913,14821,
  14817,14734,14461,14298,14205,13243,12948,12900,12861,12818,12771,12755,12367,11942,11420,10734,10733,10710,10683,10587,
  10133,9892,9692,9648,9163,7911,7889,7722,7607,7503,6877,6775,6734,6388,6202,6191,5130,5079,5056,4730,
  4699,4579,4433,4400,4224,4138,3961,3944,3766,2895,2665,2533,2527,2280,2191,2171,2072,1966,1671,1627,
  1581,1544,19158,19142,18481,17750,17686,17676,17604,17323,16570,15809,15799,15514,15475,15040,14703,14623,14602,14504,
  14395,14212,14206,14187,13205,13075,12856,12504,12317,11953,11781,11443,10584,10563,10430,10366,10362,10055,9799,9514,
  9446,9313,8891,8143,7702,7370,7259,7243,7034,6793,6660,6652,6437,5541,5518,5347,5273,4938,4799,4783,
  4704,4418,4177,4137,4019,3951,3827,3804,3751,3725,2981,2868,2720,2675,2670,2600,2454,2058,2023,1978,
  1977,1926,1831,1815,1646,1638,1600,1541,19414,19037,18797,18752,18541,17516,17418,16913,16674,16635,15103,14971,
  14634,14418,14405,14378,14220,14199,13295,13171,13136,13026,12925,12886,12369,12189,12149,11742,11546,11440,11378,10054,
  9960,9670,9539,9459,9323,8979,8908,8788,8743,8734,7478,6969,6870,6710,6568,6498,5414,5159,4672,4607,
  4340,4201,4200,4118,4079,3906,3640,3019,2927,2903,2737,2717,2649,2476,2403,2394,2245,2190,2098,1792,
  1762,1724,19236,17801,17703,17574,17477,16642,16476,15777,15450,15440,15310,14825,14751,14225,14103,14060,13993,13900,
  13288,13226,13144,13127,12914,12912,12840,12643,12503,12397,12377,12192,12083,11954,11936,11529,10546,10346,10124,9778,
  9617,9455,9375,9197,8937,8896,8150,8079,7849,7666,7661,7643,7373,7225,7129,6984,6903,6224,6214,5526,
  5421,5288,5261,5163,5094,5074,4754,4734,4675,4667,4656,4540,4231,4199,4088,3936,3900,3807,3727,3606,
  2949,2875,2859,2654,2551,2484,2383,2345,2310,2306,2305,1812,1771,19412,19288,19015,18881,18748,18747,17830,
  17770,17578,17353,17252,17104,16822,16695,16668,16596,16522,16424,15692,15591,15554,15165,14728,14622,14582,14389,14163,
  13998,13208,13154,13091,12960,12959,12838,12724,12715,12578,12573,12497,12290,12039,12010,11805,11717,11390,11315,10393,
  10306,10243,10156,10027,9742,9723,9606,9364,9359,9217,9198,8171,8128,7913,7890,7822,7785,7781,7698,7671,
  7364,7001,6745,6690,6646,6530,6366,5323,5284,5065,4952,4841,4693,4598,4465,4398,4385,4251,4215,4069,
  4052,3809,3629,3058,3022,3010,2936,2899,2813,2801,2734,2682,2662,2563,2449,2364,2289,2244,2232,2216,
  2122,2001,1983,1558,19439,19169,19121,19082,18789,18780,18741,18675,18576,17730,17711,17563,17550,17255,17175,16874,
  16510,16499,16498,15695,15536,15373,15332,15160,14564,14321,14257,14197,14159,14125,14062,14024,13972,13963,13122,12950,
  12927,12839,12549,12379,12348,12221,12175,12145,12089,11902,11839,11823,11368,10747,10617,10557,10539,9710,9520,9335,
  9035,8967,8947,8710,7901,7799,7777,7086,7085,6777,6246,6151,5562,5516,5378,5292,5283,5266,5157,4796,
  4795,4787,4764,4661,4587,4376,4326,4175,4165,3901,3822,3769,3747,3741,3732,3713,3057,2806,2783,2766,
  2752,2500,2431,2405,2301,2296,2270,2265,2259,2224,2202,2110,2037,2022,1908,1890,1877,1848,1733,1723,
  1702,1692,1655,1632,19405,18939,18910,18845,18812,18705,18631,17697,17513,17280,17112,17034,16713,16495,15069,15008,
  14573,14548,14034,13992,13254,13194,13063,13033,12899,12511,12103,11994,11993,11918,11867,11812,11756,11664,11456,11300,
  10707,10705,10573,10409,10395,10372,10304,10223,10150,10093,10090,9954,9949,9928,9902,9776,9563,9505,9450,9067,
  8882,8781,8163,8005,7963,7515,7291,7272,7032,6881,6725,6692,6512,6488,6348,6315,5599,5497,5489,5487,
  5276,5037,5024,4819,4751,4722,4561,4526,4460,4302,4275,4197,4108,3921,2892,2856,2828,2804,2622,2611,
  2503,2401,2355,2335,2331,2247,2209,2182,2156,2050,1961,1889,1712,1644,1553,19365,19191,19180,18634,18555,
  18538,17894,17751,17572,17405,17257,17179,17155,16875,16656,15795,15776,15740,15726,15586,15225,14787,14729,14667,14512,
  14448,14422,14388,14338,13866,13087,13070,13064,12812,12657,12642,12434,12235,10590,10554,10449,10252,10164,10111,9866,
  9668,9530,9296,9228,9149,8934,8835,8024,7557,7230,7068,6958,6921,6851,6564,5630,5482,5349,5108,5057,
  5042,5012,4929,4860,4797,4662,4613,4585,4408,4380,4378,4372,4218,4124,3976,3916,3847,3803,3749,3706,
  3050,3038,3033,2951,2850,2838,2776,2751,2746,2724,2716,2692,2629,2617,2591,2561,2485,2470,2452,2436,
  2375,2333,2308,2300,2271,2127,2012,1990,1963,1758,1751,1741,1737,1725,1666,1555,19266,19081,18903,18861,
  18817,18754,18746,17897,17809,17754,17682,17584,17437,17309,17275,17190,17159,17103,16969,16935,16773,15863,15829,15673,
  15453,15438,15387,14848,14822,14815,14707,14420,14258,14073,13969,13904,13101,13099,12831,12822,12751,12596,12416,12362,
  12283,12216,12144,11880,11809,11522,10735,10670,10558,10481,10374,9897,9746,9686,9681,9528,9451,9253,9196,9169,
  9167,8945,8935,8785,8729,8157,8137,8102,8077,7902,7880,7839,7533,7363,7346,7331,7134,7099,7016,6919,
  6871,6818,6805,6774,6664,6622,6556,6206,6177,5629,5408,5353,5344,5333,5296,5215,4983,4980,4972,4957,
  4833,4758,4731,4647,4633,4588,4553,4508,4478,4402,4390,4384,4317,4310,4208,4194,4157,4156,4064,3865,
  3688,3666,3647,3018,3008,2938,2845,2800,2741,2736,2732,2386,2299,2251,2227,2132,2107,2090,2075,2042,
  2031,1974,1943,1887,1885,1865,1784,1750,1701,1681,1669,1665,1578,19450,19429,19416,19242,19239,19034,18998,
  18973,18946,18896,18756,18731,18728,18647,17569,17369,17152,16877,16865,16616,15384,14720,14524,14456,14438,14387,14341,
  14274,14228,14160,14071,14069,14022,13959,13846,13310,13252,13056,13025,12996,12903,12876,12853,12793,12591,12520,12485,
  12420,12392,12270,12129,11930,11822,11514,10606,10598,10522,10460,10421,10340,10238,10200,10069,9856,9795,9315,9194,
  9105,9049,9047,7732,7480,7411,7135,7094,7059,7011,7002,6988,6986,6914,6558,6463,6294,6182,5600,5386,
  5385,5269,5241,5187,5135,5100,5062,4999,4991,4668,4600,4590,4563,4537,4528,4494,4428,4401,4377,4368,
  4331,4270,4261,4211,4017,4008,3956,3925,3731,3703,3046,2962,2941,2918,2695,2658,2634,2603,2599,2560,
  2526,2514,2487,2474,2473,2458,2453,2429,2402,2373,2317,2314,2192,2139,2067,2059,2015,1992,1989,1950,
  1911,1841,1834,1786,1770,1764,1745,1653,1651,1639,1589,1556,1536,19356,19292,19167,19155,19135,19112,19070,
  19052,19023,19001,18936,18860,18516,18509,18491,18470,17655,17612,17538,17413,17375,17351,17083,16872,16780,16753,16630,
  16494,16410,15842,15758,15712,15246,15228,15143,14982,14823,14800,14719,14607,14449,14380,14064,14028,13103,13077,12974,
  12905,12847,12843,12662,12556,12443,12438,12413,12303,12302,12263,11935,11772,11682,11603,11591,11447,11441,10746,10718,
  10413,10285,9943,9837,9676,9651,9597,9590,9435,9346,9025,8851,8786,7932,7920,7684,7617,7444,7311,7063,
  7039,6945,6911,6781,6728,6724,6616,6473,6374,6329,6322,6278,6218,5390,5361,5357,5097,5080,4823,4769,
  4646,4589,4490,4451,4450,4399,4382,4250,4206,4151,4041,4009,4006,3975,3893,3879,3878,3853,3738,3694,
  2987,2925,2869,2864,2862,2793,2789,2731,2652,2635,2606,2580,2490,2457,2437,2404,2366,2320,2292,2277,
  2266,2253,1997,1984,1969,1931,1914,1880,1860,1808,1772,1756,1747,1740,1689,1664,1635,1601,1597,1561,
  19280,19174,19132,19040,19027,18853,18849,18815,18767,18600,18478,17503,17334,16988,16949,16922,16910,16741,16693,16558,
  16543,16391,15788,15711,15683,15319,15304,14922,14896,14690,14657,14647,14597,14572,14553,14437,14432,14419,14295,14237,
  14226,14101,14076,14018,14005,13997,13979,13974,13896,13879,13265,13080,12961,12946,12896,12355,12274,12082,12037,12024,
  11637,11435,10651,10627,10610,10427,10380,10359,10279,10209,10097,10038,9999,9930,9886,9864,9333,9318,9153,9130,
  9086,9075,9061,9033,8940,8906,8875,8861,8812,8728,8185,8048,7895,7699,7412,7145,7124,7042,7021,6992,
  6883,6879,6852,6825,6753,6698,6640,6503,6489,6475,6471,6435,6370,6357,6353,6306,6285,6250,5557,5542,
  5449,5420,5416,5289,5285,5265,5181,5076,5066,5020,4977,4963,4962,4903,4893,4777,4686,4685,4568,4533,
  4532,4530,4499,4484,4430,4389,4327,4309,4308,4282,4277,4276,4190,4164,4160,4117,4043,4003,3913,3910,
  3873,3862,3818,3790,3726,3665,3635,3619,3070,3002,2947,2871,2870,2807,2786,2763,2703,2573,2568,2550,
  2524,2523,2519,2510,2443,2407,2363,2341,2217,2210,2175,2173,2119,2102,1993,1985,1779,1691,1625,1612,
  1606,1594,1583,1546,19434,19353,19178,19069,19021,18992,18977,18880,18876,18597,18593,18542,17158,16941,16911,16878,
  16825,16682,16580,16405,15845,15759,15727,15656,15432,15378,15377,15343,14780,14630,14599,14565,14555,14493,14487,14215,
  14210,14149,14102,14033,13227,13200,13174,13129,12933,12801,12748,12721,12704,12687,12640,12581,12173,12170,12160,11856,
  11831,11830,11806,11795,11782,11472,11411,11399,10736,10676,10585,10560,10487,10478,10185,10018,10002,9947,9933,9744,
  9693,9654,9485,9424,9407,9142,8993,8757,8723,7832,7637,7355,7115,6965,6926,6898,6887,6713,6591,6562,
  6557,6506,6350,6349,5469,5203,4976,4918,4908,4870,4680,4622,4583,4581,4482,4367,4336,4335,4307,4225,
  4220,4110,4105,4092,3979,3946,3939,3933,3837,3806,3675,3661,3649,3643,3634,3602,3042,3020,3004,2961,
  2960,2901,2872,2847,2781,2762,2714,2708,2685,2663,2650,2597,2587,2583,2582,2581,2579,2576,2529,2518,
};
static const uint32_t kCent_essay[] = {
  0x000407f0u,0x000406adu,0x00040790u,0x00040754u,0x000406d5u,0x00040779u,0x00030664u,0x0003071fu,0x0003062cu,0x00030764u,
  0x0003076fu,0x00030634u,0x00030625u,0x000307a0u,0x000307a2u,0x000307a8u,0x000307d5u,0x00020639u,0x00020672u,0x000206b8u,
  0x000206bfu,0x00020733u,0x00020650u,0x0002065du,0x000207b4u,0x00020768u,0x00020741u,0x000207eeu,0x0002072fu,0x0002079du,
  0x0002063eu,0x0002079au,0x000b0842u,0x00080815u,0x00040930u,0x000409edu,0x00040867u,0x00030803u,0x0003082fu,0x000308e4u,
  0x00030849u,0x00030923u,0x00030843u,0x00030948u,0x0003095fu,0x00020820u,0x000208d2u,0x000208b2u,0x000209fcu,0x00020988u,
  0x0002086bu,0x0002088au,0x000208d7u,0x00020848u,0x000209e2u,0x0002081fu,0x0002082bu,0x0002082eu,0x000208eau,0x00020825u,
  0x000208cau,0x000209eau,0x000209f4u,0x00020892u,0x00090b25u,0x00080a31u,0x00070a93u,0x00050b02u,0x00050b29u,0x00040b82u,
  0x00040baeu,0x00040a6au,0x00040b5cu,0x00030b44u,0x00030a41u,0x00030b6au,0x00030bd8u,0x00030aa3u,0x00030a0bu,0x00030a96u,
  0x00030bd4u,0x00030a30u,0x00030b3cu,0x00020a42u,0x00020a4cu,0x00020b20u,0x00020b33u,0x00020baau,0x00020af2u,0x00020a02u,
  0x00020a5du,0x00020bc1u,0x00020a70u,0x00020a92u,0x00020ab2u,0x00020ab3u,0x00060e97u,0x00060f08u,0x00050edau,0x00050f64u,
  0x00040fcdu,0x00040f78u,0x00040e85u,0x00040ebbu,0x00040e55u,0x00040e6cu,0x00040ff9u,0x00040f96u,0x00040e09u,0x00040e60u,
  0x00040ecbu,0x00040fc5u,0x00030f8cu,0x00030e1du,0x00030fdbu,0x00030e7bu,0x00030e0bu,0x00030f56u,0x00030e56u,0x00030f25u,
  0x00030facu,0x00030e02u,0x00030e83u,0x00030ed1u,0x00030f0au,0x00030f8au,0x00030ff2u,0x00020eb0u,0x000611ccu,0x00041036u,
  0x000410eau,0x00041079u,0x00041074u,0x00031183u,0x0003113fu,0x0003114fu,0x000310c4u,0x000310b0u,0x00031143u,0x00031101u,
  0x00031117u,0x00031164u,0x0003115au,0x00031139u,0x0003117cu,0x00021025u,0x00021061u,0x000210a6u,0x000211d5u,0x0002119bu,
  0x0002103au,0x00021191u,0x000211b6u,0x000210a1u,0x000210d7u,0x000210ecu,0x0002108eu,0x000210c9u,0x000210e0u,0x000210e8u,
  0x000c1250u,0x0007130fu,0x00051269u,0x00051298u,0x00051319u,0x0004138bu,0x00041215u,0x000413b6u,0x000413beu,0x000413f9u,
  0x000412ebu,0x00041308u,0x000412eau,0x0003121fu,0x0003138fu,0x000312f3u,0x000313efu,0x000312b5u,0x0003139fu,0x00031334u,
  0x0003133au,0x00031384u,0x00031345u,0x00031360u,0x000313f8u,0x00031251u,0x0002128au,0x0002129au,0x00021361u,0x00021264u,
  0x00021254u,0x0002135bu,0x000b15c6u,0x000a144du,0x00091541u,0x0008148fu,0x000815f6u,0x000615e3u,0x0006152au,0x000614d4u,
  0x000614eau,0x00061468u,0x0006146eu,0x000515c3u,0x00051562u,0x000514dcu,0x0005159au,0x000515f0u,0x00051554u,0x00041525u,
  0x00041540u,0x000415d4u,0x0004150bu,0x00031402u,0x000315e8u,0x00031470u,0x000315adu,0x0003151cu,0x00031556u,0x00031585u,
  0x00031546u,0x00031552u,0x000314f7u,0x00031498u,0x000b1994u,0x000b194cu,0x0009191fu,0x00081869u,0x000618b0u,0x00061915u,
  0x00061882u,0x000518beu,0x00051952u,0x000519e5u,0x000518d8u,0x000518edu,0x00051918u,0x0005187fu,0x000519f4u,0x000419a0u,
  0x00041897u,0x00041855u,0x00041961u,0x0004183du,0x00041812u,0x0004186fu,0x000418bbu,0x000418fdu,0x0004196eu,0x000419bcu,
  0x0003181eu,0x0003187bu,0x0003191cu,0x000318a0u,0x00031810u,0x000318eeu,0x000d1a9cu,0x00081b3du,0x00081ac6u,0x00071bf1u,
  0x00071bc8u,0x00061b6au,0x00051a81u,0x00051a2du,0x00051b71u,0x00051b51u,0x00041a90u,0x00041acbu,0x00041bc2u,0x00041a69u,
  0x00041b3eu,0x00041abeu,0x00041b28u,0x00041af4u,0x00041a3au,0x00041a8au,0x00041aefu,0x00041b3fu,0x00031b01u,0x00031b03u,
  0x00031b1cu,0x00031abfu,0x00031b9au,0x00031ab0u,0x00031b46u,0x00031aaau,0x00031b2cu,0x00031b6cu,0x00141c94u,0x000d1c5eu,
  0x000d1c4au,0x000c1d95u,0x000b1d03u,0x000a1ddau,0x000a1d98u,0x00091db9u,0x00091d6cu,0x00081d89u,0x00071d04u,0x00061d90u,
  0x00061cf2u,0x00061d1au,0x00061d1eu,0x00051d92u,0x00051d6bu,0x00051d99u,0x00051cd9u,0x00051ca7u,0x00051d46u,0x00051d27u,
  0x00051cdcu,0x00051cdeu,0x00041dbdu,0x00041cebu,0x00041d09u,0x00041d5au,0x00041cbau,0x00041cb4u,0x00031d0fu,0x00031d39u,
  0x000c1effu,0x000a1fe9u,0x00091f0fu,0x00081ea8u,0x00081e21u,0x00071e3fu,0x00071fecu,0x00071eb4u,0x00061ff6u,0x00061e0eu,
  0x00061f95u,0x00051f2cu,0x00051e9bu,0x00051f13u,0x00051ff0u,0x00051e6cu,0x00051eafu,0x00051e8au,0x00051ef1u,0x00041fe5u,
  0x00041e52u,0x00041ef3u,0x00041e05u,0x00041ebbu,0x00041f6du,0x00041faau,0x00041f78u,0x00041e1cu,0x00041ea0u,0x00031e11u,
  0x00031eeeu,0x00031f74u,0x001023e5u,0x000b2325u,0x00092240u,0x000922e3u,0x0008223fu,0x000723c9u,0x000723beu,0x000622b0u,
  0x000623f8u,0x000622b1u,0x00062242u,0x000622d2u,0x00062315u,0x00052304u,0x00052212u,0x000523ccu,0x000522d8u,0x00052361u,
  0x000522b3u,0x00052353u,0x000422c5u,0x0004222du,0x00042253u,0x00042379u,0x000423b9u,0x0004235fu,0x00042380u,0x00042320u,
  0x000422a6u,0x00042217u,0x000423d5u,0x000323bcu,0x001225bcu,0x000924fcu,0x0009253fu,0x00072555u,0x000724e9u,0x000725e9u,
  0x00062527u,0x000625b8u,0x0006258du,0x00062515u,0x00062486u,0x000524f8u,0x00052432u,0x000524adu,0x0004245du,0x00042546u,
  0x0004253eu,0x00042419u,0x0004243eu,0x000424a8u,0x00042532u,0x0004251eu,0x00042531u,0x000324acu,0x000324e2u,0x0003244bu,
  0x00032434u,0x00032485u,0x00032489u,0x00032556u,0x00032408u,0x0003255eu,0x000f27afu,0x000b2655u,0x000a2744u,0x000a26a5u,
  0x000a27abu,0x00072619u,0x0007277eu,0x00072673u,0x000627f6u,0x000627b7u,0x00052792u,0x0005275du,0x0005277bu,0x00052622u,
  0x0005272cu,0x000526b4u,0x00052685u,0x000526abu,0x00052653u,0x00052674u,0x000426f1u,0x00042697u,0x00042724u,0x000426f9u,
  0x00042770u,0x000426ecu,0x000426f6u,0x000427a4u,0x00032783u,0x00032675u,0x000327e6u,0x00032774u,0x000c2839u,0x000828cbu,
  0x00082935u,0x000828bdu,0x00082846u,0x00062911u,0x000629d0u,0x00052945u,0x00052880u,0x00052914u,0x00052865u,0x0005298du,
  0x0005289fu,0x000428dau,0x00042978u,0x00042811u,0x00042942u,0x00042826u,0x000429dbu,0x000429d7u,0x0004280fu,0x00042821u,
  0x000328f5u,0x00032984u,0x000329b7u,0x00032887u,0x000328fau,0x000329abu,0x000329ddu,0x000328a2u,0x00032891u,0x00032949u,
  0x00112d36u,0x000c2c58u,0x000c2d30u,0x000b2c9au,0x000b2cdbu,0x000b2dfau,0x000a2dd8u,0x000a2c0eu,0x000a2d39u,0x00092d6au,
  0x00092d59u,0x00092dd7u,0x00082d8du,0x00082cfeu,0x00082d9au,0x00072c15u,0x00072d57u,0x00062ca7u,0x00062d19u,0x00062d5au,
  0x00062c35u,0x00062c70u,0x00052d27u,0x00052df5u,0x00052cf1u,0x00052d24u,0x00042c53u,0x00042db6u,0x00042c83u,0x00042c23u,
  0x00042de7u,0x00032d04u,0x000e2e2du,0x00092e83u,0x00082ecfu,0x00082f65u,0x00072fd5u,0x00072fddu,0x00072ea2u,0x00062e5du,
  0x00062e85u,0x00062f98u,0x00052e95u,0x00052edfu,0x00052e31u,0x00052e4au,0x00052f0du,0x00052e67u,0x00052e77u,0x00052fdau,
  0x00042ef6u,0x00042e19u,0x00042e3au,0x00042fd6u,0x00032ed2u,0x00032e79u,0x00032ed5u,0x00032e2au,0x00032f0eu,0x00032fefu,
  0x00032fb4u,0x00032e15u,0x00032ea7u,0x00032fd7u,0x000e31c1u,0x000c312bu,0x000c317du,0x000931fbu,0x0009308bu,0x00093032u,
  0x00083148u,0x00083069u,0x000731a5u,0x000731c6u,0x000730dcu,0x00073151u,0x000630e6u,0x00053187u,0x000530a3u,0x00053097u,
  0x00053140u,0x00053042u,0x00053133u,0x00053164u,0x000531d1u,0x000530f2u,0x00053132u,0x000430cau,0x00043050u,0x0004311cu,
  0x0004302cu,0x0004316du,0x0004313cu,0x000331d2u,0x000330fcu,0x00033168u,0x000b324eu,0x000733fau,0x00073397u,0x000732bcu,
  0x000733d7u,0x00073387u,0x00063357u,0x00063244u,0x000632c6u,0x000633fcu,0x00063246u,0x00063339u,0x0005332au,0x0005322au,
  0x00043338u,0x0004322du,0x0004335du,0x00043250u,0x000433cfu,0x000433e9u,0x000433b5u,0x0003324bu,0x00033361u,0x00033242u,
  0x00033293u,0x000333a8u,0x000333acu,0x000332b8u,0x00033254u,0x00033363u,0x0003320du,0x000332d6u,0x0010374bu,0x000937e8u,
  0x000836d3u,0x0008362cu,0x00063600u,0x00053785u,0x00053644u,0x000537fcu,0x000536d9u,0x000536d7u,0x0004376cu,0x00043799u,
  0x0004370au,0x00043601u,0x0004360eu,0x000436f6u,0x000437cbu,0x000437c0u,0x000436f8u,0x00043699u,0x0003365bu,0x00033733u,
  0x00033767u,0x0003362du,0x0003371au,0x0003363du,0x00033632u,0x00033663u,0x0003371du,0x000337bdu,0x0003366au,0x000336a2u,
  0x001138eau,0x000c395au,0x000b3863u,0x00093938u,0x000838a4u,0x00083837u,0x000638c3u,0x00063917u,0x000639d1u,0x0006385au,
  0x000538b3u,0x000539a4u,0x000539b1u,0x00053948u,0x0005387au,0x000539edu,0x00053809u,0x0005384bu,0x00043841u,0x000439bbu,
  0x000438bau,0x000438beu,0x000439ebu,0x0004385bu,0x00043906u,0x00033929u,0x0003397cu,0x00033940u,0x000339b7u,0x0003380bu,
  0x000338d1u,0x0003392cu,0x00143a67u,0x00113b4cu,0x000c3be0u,0x000c3a3au,0x000b3b5fu,0x000b3bfcu,0x000b3a88u,0x000b3b89u,
  0x000b3a98u,0x000b3b73u,0x000a3b57u,0x00093b8cu,0x00093a58u,0x00063ab8u,0x00063ab6u,0x00053be9u,0x00053bdbu,0x00053b4eu,
  0x00053ba8u,0x00053be8u,0x00043af6u,0x00043a90u,0x00043be2u,0x00043beeu,0x00043ae6u,0x00043a70u,0x00043aeau,0x00043a1fu,
  0x00043bfdu,0x00043a2bu,0x00043b02u,0x00043b18u,0x00133c5fu,0x00103d7eu,0x000b3cd2u,0x000b3c86u,0x000b3d74u,0x000a3d91u,
  0x000a3d1au,0x000a3d72u,0x00093c33u,0x00093db1u,0x00083c8eu,0x00083cc4u,0x00073d4au,0x00073ccdu,0x00073cd4u,0x00063cafu,
  0x00063d93u,0x00063d1bu,0x00053d83u,0x00053dc6u,0x00043cfdu,0x00043dc5u,0x00043c70u,0x00043cd5u,0x00043d20u,0x00043c89u,
  0x00033d79u,0x00033db5u,0x00033c17u,0x00033d81u,0x00033d3du,0x00033defu,0x000f41afu,0x000c4101u,0x000a404du,0x00094067u,
  0x00084011u,0x000840bdu,0x000841acu,0x000841f9u,0x0007415fu,0x000740d3u,0x000740b9u,0x0007412fu,0x00064057u,0x00064126u,
  0x00064079u,0x000640f5u,0x00064199u,0x00054155u,0x00054190u,0x00054059u,0x0005415au,0x0005414bu,0x00054014u,0x00054042u,
  0x00044077u,0x00044184u,0x00044142u,0x00044150u,0x000440b7u,0x000440cdu,0x00044038u,0x000440b2u,0x0015433du,0x00124329u,
  0x000e4237u,0x000d4247u,0x000d43d2u,0x000b4219u,0x000a432du,0x00094322u,0x000842feu,0x0008431fu,0x0007432eu,0x000742e3u,
  0x000643c2u,0x000643cfu,0x00064348u,0x00064397u,0x000542beu,0x000542b2u,0x00054242u,0x00054289u,0x000542a1u,0x0005435cu,
  0x00044232u,0x00044321u,0x00044206u,0x00044349u,0x000342bcu,0x000343f0u,0x00034248u,0x00034323u,0x0003424au,0x000342a0u,
  0x0014458cu,0x000d4582u,0x000d4483u,0x000d45c6u,0x000b44e1u,0x000b45bau,0x000b44a5u,0x000a446au,0x0009443eu,0x00084575u,
  0x000845ceu,0x00084439u,0x00084563u,0x000745b6u,0x00064478u,0x00064507u,0x0005441bu,0x00054455u,0x00054475u,0x0005459au,
  0x00054524u,0x00054491u,0x000445d7u,0x000444fdu,0x000444f2u,0x000344bfu,0x000345ccu,0x0003451fu,0x00034581u,0x000345f7u,
  0x0003457du,0x0003442fu,0x001049ceu,0x000c49c6u,0x000c4820u,0x000b482bu,0x000b4855u,0x000b4914u,0x000949e0u,0x0009489eu,
  0x0008499au,0x0008487du,0x0006497au,0x0005481bu,0x000548a0u,0x00054986u,0x000549cbu,0x00054830u,0x00054841u,0x00054995u,
  0x000548eau,0x00044860u,0x0004480du,0x000448f8u,0x00044984u,0x000349aeu,0x000349beu,0x00034806u,0x000349f2u,0x000349ffu,
  0x000348a2u,0x000348d9u,0x000349b3u,0x000349d8u,0x000f4b93u,0x000d4b1eu,0x00084b01u,0x00074a08u,0x00074b72u,0x00064a8eu,
  0x00064bb7u,0x00054a91u,0x00054aa5u,0x00054a94u,0x00054af5u,0x00054b1bu,0x00054a43u,0x00054aaau,0x00044bc8u,0x00044b1au,
  0x00044a5eu,0x00044b33u,0x00044b95u,0x00044b79u,0x00044bccu,0x00044a11u,0x00044ae4u,0x00044b57u,0x00034ae2u,0x00034b3eu,
  0x00034a67u,0x00034a32u,0x00034abau,0x00034b12u,0x00034a19u,0x00034bc9u,
};
static const int kHotN_essay = 3500;
static const int kCentN_essay = 896;
static const uint16_t kHot_prose[] = {
  18445,8964,7835,12608,11418,14682,17804,8768,12754,17193,17123,9253,17794,10159,15063,18894,14913,16815,6397,17870,
  14109,7573,16668,6382,11539,12393,16951,15455,5248,12737,8999,15742,12508,9208,11756,17127,18912,12352,11368,19230,
  13868,7679,5323,15863,14531,7427,15411,18592,14906,14734,15494,14951,7153,11785,10172,11751,19347,12795,14155,10310,
  15030,10052,9705,12245,7707,17084,15241,16589,5460,7960,6229,12518,15777,18701,8172,17346,17470,9479,11909,11626,
  14312,8997,8729,9468,11391,6847,4688,13207,11907,19212,10441,7743,10512,2114,15768,15797,16505,15032,17435,10096,
  11395,14690,15572,10155,11481,9548,16793,7532,5209,19183,17573,15191,15173,14435,16443,15512,7617,15347,7020,17514,
  14936,17789,15295,18454,11689,3622,10740,7433,6249,19287,11994,7626,2853,19260,19189,17850,7415,15328,10156,9449,
  11661,8979,12709,11735,7242,5574,16967,9969,18517,9150,17846,15730,11706,16450,9908,7439,7345,8001,7403,14427,
  11723,17862,12878,16968,17362,18886,18837,15219,10230,5230,16717,16707,7694,7066,10549,7935,5301,15732,14648,12101,
  7117,12389,15401,13869,7385,10443,15761,14401,12228,18708,12998,10253,2707,9557,8881,8742,12236,18842,14469,2666,
  17056,15677,12687,8877,7609,9192,7262,4556,19217,16629,6497,8169,18564,8161,7980,19414,15487,12253,12578,16569,
  14269,8165,7860,2069,6214,19095,12669,5622,5012,13271,12507,11983,7848,6974,15776,14973,7713,7383,9357,17453,
  11770,11840,11674,16602,13143,10429,10020,9981,9401,4762,17661,10611,9827,6548,16906,7963,18590,15015,16772,16503,
  15570,10099,18726,17508,16945,15648,15244,11545,11288,5003,18789,17633,16461,7112,3707,19399,17908,17244,17057,17033,
  15199,9535,5136,13191,16401,11895,9677,8100,14515,9604,7270,17746,17183,15324,7613,2609,17384,13824,11610,19226,
  17599,16975,12625,11577,7316,1936,16641,10304,5224,12572,11339,9646,9084,6854,6644,15707,12179,10588,6993,6159,
  3593,19172,8734,6973,6762,2032,14769,13208,12988,16735,10054,9878,9861,9266,8163,7642,6421,11825,11352,8908,
  5549,4879,19227,10513,10173,9893,7576,3771,3692,18943,18867,14859,10273,7287,19177,16860,12644,12204,10167,8931,
  6611,3802,15323,14380,14779,6331,5593,4045,19336,15567,12184,11563,9033,8067,7298,17186,17150,13892,12045,9349,
  8836,6877,4713,19020,18594,17493,11285,9753,9741,9464,17447,16655,15613,6274,19404,16871,13153,6895,5211,2818,
  14636,13129,11518,9844,4843,2946,12831,9656,8816,1573,17106,16424,15502,7428,1636,17528,14213,13214,10375,8770,
  6956,16921,16487,12354,12053,11568,9775,1823,16640,15642,8901,8883,8037,6162,5441,5387,3680,17465,12868,12581,
  10587,6205,3669,19262,19218,14212,10130,19363,17125,14156,11834,9938,7618,6665,4760,18952,14775,14615,11943,10501,
  9511,7739,7134,5046,19393,18891,15000,14070,11902,9829,7036,3940,3619,19086,17224,16678,16570,15078,13113,13098,
  11802,10704,9928,9902,7859,6478,5296,4916,1876,14396,13308,12303,10297,9855,9424,3848,3697,1972,18822,18480,
  17225,16595,13878,12900,12742,11986,10636,10516,3586,17455,16812,15472,14665,12979,12338,12168,10628,9410,7918,6326,
  3613,1913,19419,14879,14188,14010,13306,13136,7991,7789,7410,5359,4525,17607,17408,17197,15357,14154,12587,10569,
  5540,4629,2048,18961,17830,16511,14183,14090,14001,12451,11317,9346,8182,7354,6476,5329,5185,4996,4708,16688,
  15372,14700,14332,14233,13112,12864,10608,10453,10122,7722,6812,6259,5424,5418,4889,17213,14487,12856,10100,9772,
  9265,8981,5216,4377,2990,19038,17368,14391,14187,12250,10715,8065,6558,5509,4375,16573,12601,10490,10077,9109,
  8096,8060,7556,7018,3729,18970,18762,18696,17650,13224,13074,11761,11574,9648,8880,6494,6257,4697,2867,2857,
  2022,18988,17412,17198,16784,16725,14756,14224,12875,12150,9309,6752,6701,5459,4565,3641,19315,17382,15627,15356,
  14385,14347,14131,13012,12870,11962,11609,10487,9613,6431,6408,6377,6320,6304,6244,4409,4267,4177,3850,2675,
  19300,17818,16405,13014,12757,12289,10616,7570,6392,6271,4165,4150,3990,2710,19374,16609,16471,15128,14817,14602,
  12891,12604,7384,6696,4789,3877,2155,18816,18497,14533,12420,9964,7335,4639,4217,3942,3063,2352,1724,18969,
  18821,17539,15211,12981,11801,9566,6940,5332,3741,3710,18950,16582,14473,14301,14041,13949,11869,9534,9226,6859,
  6463,6255,4415,4232,4133,3980,18885,18633,17392,16646,15747,15690,14794,11736,9638,9490,9278,7883,6954,6881,
  1974,17911,17763,17152,13930,13851,11505,10146,10073,7697,7106,6835,6563,6288,3666,2080,19135,13268,12960,12924,
  12679,11991,11862,10374,10317,5054,4828,4292,4238,2908,2734,2440,2054,19402,15528,14039,12227,11998,11537,11473,
  10328,9283,7025,6832,6761,6267,6169,5112,4667,4037,3629,2626,2556,19048,19047,18666,17868,17653,17553,16949,
  14072,13990,13262,13101,9442,9154,8173,7773,7744,6969,6952,5056,4838,4591,4071,4023,2939,2428,1952,1926,
  1784,19166,18930,18649,18483,17897,16875,15265,14543,14161,13835,13032,12277,10655,10583,10548,10336,7953,6201,5616,
  5122,5098,5094,4398,4137,1745,1709,17538,15667,15611,15086,14365,13982,13185,11808,10091,7855,6976,6785,6570,
  6433,5571,5446,5420,5273,4498,2876,2706,2058,1843,1839,19130,17750,16946,15312,14832,14821,14395,12595,12548,
  12243,10451,10390,10278,10267,10255,10006,9864,9804,9281,8158,7833,7450,6366,5422,5272,4990,4442,4433,2608,
  2339,2151,1993,16908,16551,15814,13876,13838,10711,10472,9811,9384,9055,8891,7362,6519,6381,5588,5256,4476,
  4381,4330,4212,2927,2895,2276,1960,19170,18828,17505,14340,14059,12847,12379,12246,12055,11524,9268,9202,8777,
  6913,6680,6369,6349,6261,5458,5377,5135,4365,3735,2404,2055,1912,1650,19239,16994,15027,14034,13017,12748,
  11958,11803,9450,8915,8722,6739,6424,6334,5457,5173,4223,4089,4028,2986,2541,2051,19181,17415,16699,15644,
  15556,14405,13986,13030,13025,12698,12606,11988,11556,11376,10467,10107,9541,9081,8992,7390,6182,6174,5263,4849,
  4767,4695,4552,3975,3840,3774,3714,3675,2736,2037,1589,19201,16596,14875,14801,14584,14386,12996,12927,12918,
  12914,12258,10552,9043,8914,7348,7311,6614,6561,6405,5608,5340,5291,5234,4666,4012,4008,3760,2884,2263,
  1875,19116,19078,18904,18871,18680,17359,16854,16535,15845,15170,14881,14431,14375,14108,14024,13948,12144,11894,11850,
  9813,9789,7923,6713,6498,5086,4796,4668,4473,2922,2401,2345,2338,1954,1629,1588,19140,18929,15535,14874,
  13896,13252,13052,12984,11278,10637,9727,9606,9542,9470,9436,9422,9218,9145,7145,6866,6375,6191,4961,4734,
  4647,4419,4353,4035,2988,1739,19382,18926,18752,18626,16988,16879,15855,15793,14788,14612,14284,13927,13190,12813,
  12653,12530,11483,11295,10679,10385,10250,9047,7396,7021,6815,6782,6542,5328,5197,4998,4693,4673,4559,4272,
  4262,3958,3916,3787,3721,2987,2899,2724,1877,1692,18910,16902,16895,16755,16723,16418,14983,14891,14664,14527,
  14448,14402,13155,12840,12815,12791,12442,12089,11864,10584,9525,9413,9172,8947,8727,7007,6710,6669,6629,6512,
  5546,5103,5037,5023,4963,3978,3922,3767,3643,3042,2571,2530,2186,1892,19444,19092,19037,17677,17036,16690,
  14751,14422,14420,14272,14054,13029,12953,12908,12905,12880,12845,10554,8749,8151,7494,7190,7042,6790,6786,6628,
  6420,5538,5385,5062,5022,4933,4872,4634,4497,4483,4452,4432,4184,4054,4030,3935,3739,3631,2811,2680,
  2625,1814,19236,18862,17711,17525,17215,17187,15337,14921,14012,13879,12992,12049,11897,10458,10289,9930,9522,9257,
  7686,7561,6989,6915,6807,5440,5266,5163,5148,5050,4908,4751,4699,4534,4431,4421,4297,4257,3779,2770,
  2600,2095,2094,1600,19373,18878,18748,17513,17429,17175,16522,16440,15475,15207,13923,13885,13228,13226,13218,13108,
  13066,12974,12930,12925,12616,11830,10189,10177,7685,6861,6774,6666,6373,5567,5344,5041,4705,4328,4208,4059,
  3717,2859,2431,2399,2376,2270,2171,1903,1751,1681,1598,18778,17185,14562,14456,14150,14132,14036,13969,13883,
  13310,12991,12947,12573,12229,11817,10590,10573,10381,9959,9512,8794,7816,7338,6826,6724,6618,6549,6348,5474,
  4962,4862,4420,4340,4285,4228,4193,4128,3809,2751,2723,2005,1942,1920,1857,1837,1822,1689,1625,18491,
  18481,17323,17159,17107,16580,15143,13846,12432,12247,10391,10241,10028,10009,9581,9197,7970,7867,7820,7344,6773,
  6772,6436,6430,5404,5194,5060,4982,4955,4842,4820,4689,4199,3676,3071,3050,3010,2933,2562,2348,2317,
  2296,2282,2254,2250,2244,2226,2190,2001,1749,1712,19306,18532,17627,17313,16877,15336,15050,14992,14814,14729,
  14677,13977,13181,13072,12390,12230,12153,12079,12011,11929,11844,10676,9799,9723,9645,9539,9458,9296,8882,8076,
  7690,6984,6775,6632,6145,5079,5076,4922,4918,4851,4741,4692,4662,4465,4311,4299,4225,4170,4082,3749,
  3690,3032,2925,2860,2591,2534,2453,2356,2216,1799,1653,19251,17916,17696,17086,16816,16706,15309,15225,14576,
  14247,14125,14117,14073,13084,12913,12862,12216,11388,11299,10674,10161,10015,9851,9558,9364,9234,9171,9164,9088,
  8970,8798,7151,6995,6640,6538,6510,5462,5144,5126,5007,4999,4975,4797,4764,4746,4744,4609,4118,4111,
  3939,3847,3595,2580,2408,2173,2079,2064,2056,1983,1860,1792,1702,1556,1553,19167,19050,17671,17670,16915,
  16876,16715,15437,15310,15140,15094,14207,14199,14113,14064,14052,13094,12812,12251,10485,10410,10363,10312,9428,9329,
  8848,8724,8045,7637,7531,7360,7269,7236,7082,7043,6982,6965,6525,5586,5353,4925,4815,4808,4679,4587,
  4425,4338,3926,3725,3630,3591,2894,2806,2783,2653,2373,2240,2067,1536,18475,17361,16962,16889,15781,15498,
  15464,15254,14806,14716,14315,14035,13866,13205,13075,12103,11765,11546,10719,10546,10499,10358,10214,10115,9990,9196,
  8712,8122,8036,8025,7787,7577,7463,7250,6801,5116,5074,4976,4722,4444,4400,4318,4126,3933,3793,3018,
  2902,2873,2846,2757,2737,2542,2306,2280,2203,2187,2031,1949,1880,1841,1805,1575,19364,18937,17781,17770,
  17684,17252,17015,16720,15501,15321,15213,15106,14661,14555,14295,14067,13263,13064,12910,12368,11999,10731,10563,10551,
  10520,10442,10409,10359,9514,9335,9228,8004,7921,7370,6932,6800,6678,6486,6170,5562,5347,5032,4800,4672,
  4602,4418,4403,4351,4295,4164,4092,4077,3918,3738,3715,3656,3645,3064,2780,2739,2708,2576,2386,2364,
  2305,2285,2258,2257,2217,2075,2050,2046,1719,1621,1565,18994,18865,18810,17516,17353,17190,16560,15813,15799,
  15364,15313,15267,14829,14774,14676,14564,14518,13967,13909,13908,12866,12850,12201,12010,11953,11898,11443,10710,10384,
  10133,9714,9446,9135,8066,7839,7729,7702,6941,6919,6900,5630,5354,5330,5276,5157,4980,4581,4389,4376,
  4298,4144,4019,3981,3976,3953,3858,3706,3035,3004,2969,2889,2848,2695,2649,2417,2394,2384,2343,2294,
  2284,2121,1866,1803,1783,1720,1706,1679,1639,1630,1580,19223,18541,18528,17879,17480,17130,16792,16693,16404,
  15565,14623,14553,14474,14454,14383,14192,14152,13998,13974,13295,13189,12941,12377,12263,11911,11883,10618,10205,10093,
  9762,9663,9550,9527,9389,9374,9163,8872,7698,7612,7535,7217,7170,7059,6694,6295,5113,4947,4927,4819,
  4413,4326,4120,3937,3765,3662,3609,2965,2864,2863,2862,2849,2845,2821,2748,2741,2533,2508,2194,2045,
  2023,1984,1874,1696,1671,1597,19433,19429,19405,19314,18793,17768,17659,17334,17151,16649,15812,15272,15161,15029,
  14703,14598,14458,14237,13168,12926,12912,12882,12865,12861,12853,12838,12786,12640,12433,12186,11603,11529,11422,11315,
  10469,10265,10251,10211,10111,9814,9447,9275,9242,9239,9105,7965,7568,7431,7126,6898,6864,6692,6615,6461,
  5453,5061,4841,4779,4656,4628,4622,4607,4588,4583,4540,4512,4487,4382,4322,4293,4284,4114,4110,3914,
  2905,2813,2662,2620,2604,2597,2523,2481,2437,2406,2191,2120,2041,1977,1946,1750,1732,1666,1583,1578,
  1569,1567,1558,17828,17631,17499,17369,16713,15737,15514,15160,15082,14827,14570,14414,14196,14028,13987,13963,13837,
  13131,13127,13009,13003,12822,12797,12630,11989,11831,11637,11513,10694,10663,10615,10470,10341,10263,10257,9932,9896,
  9879,9822,9754,9520,9371,9363,9291,8869,8085,7982,7911,7901,7717,7657,7533,6921,6657,6584,5480,5380,
  5357,5269,4874,4833,4802,4793,4732,4492,4408,4255,4239,3819,3057,3036,2991,2944,2909,2672,2636,2605,
  2582,2419,2354,2290,2277,2269,1994,1593,1548,19120,18570,18465,17695,17687,17251,17250,17112,16926,16822,15870,
  14823,14704,14633,14526,14522,14479,14438,14418,14387,14366,14060,13897,13063,12940,12899,12851,12814,12503,11930,11914,
  11906,11806,11717,11702,10717,10687,10433,10243,10199,9989,9886,9724,9295,9217,8781,8112,7952,7889,7822,7785,
  7530,7388,7259,7154,6934,6579,6565,6541,6471,5615,5487,5065,4867,4824,4799,4554,4369,4356,4320,4314,
  4251,4231,4201,4154,4140,3762,3670,3603,3033,3022,2754,2703,2665,2601,2557,2524,2326,2265,2202,2132,
  2116,2098,2091,1997,1908,1897,1838,1815,1764,1762,1669,1665,1646,1638,1605,1599,1545,19159,19102,18923,
  18797,18522,17803,17801,17578,17203,16737,16642,15445,15103,14971,14761,14657,14634,14211,14169,14124,14018,13993,12969,
  12804,12704,12574,12554,12391,12332,11858,11741,11699,10651,10617,10565,10240,10162,9977,9926,9563,9492,9222,9221,
  9086,8942,8935,8800,8176,7736,7665,7559,7364,7057,6887,6827,6747,6690,6506,6496,6311,6160,5620,5602,
  5551,5531,5530,5526,5496,5183,5181,5006,4977,4893,4611,4563,4417,4411,4250,4176,4156,4103,3956,3904,
  3836,3822,3818,3731,3727,3723,3688,3642,3606,3038,3014,3009,2938,2903,2801,2781,2714,2684,2682,2579,
  2560,2558,2527,2502,2499,2480,2459,2454,2418,2407,2344,2335,2209,2182,2097,1980,1945,1914,1887,1747,
  1738,1727,1726,1660,1627,19320,19109,19003,18849,18745,17586,17554,17550,17477,16802,16543,16430,16425,15010,14984,
  14667,14629,14283,14222,14114,13911,13285,13227,13160,12884,12494,12348,12274,11952,11818,11790,11347,10718,10505,10393,
  10298,10042,9710,9521,9347,9241,9057,8846,8710,7873,7671,7601,7399,7218,7150,7085,7034,7029,6920,6886,
  6852,6459,5603,5410,5244,5232,5081,5039,4923,4801,4795,4704,4675,4652,4589,4579,4573,4510,4455,4449,
  4402,4387,4385,4346,4224,4069,4061,4017,3991,3944,3876,3780,3777,3665,2993,2958,2803,2802,2787,2738,
  2686,2629,2617,2616,2561,2555,2514,2504,2490,2476,2475,2310,2225,2222,2192,2126,2073,2072,2065,2004,
  1985,1973,1760,1632,1612,1574,1563,1541,19365,19286,19244,19158,19134,18860,18820,18817,18800,18646,18631,18464,
  17652,17489,17276,16989,16911,16827,16753,15600,15555,15421,15373,14651,14647,14621,14583,14388,14274,14103,14102,14088,
  14043,13992,13900,13863,13277,13149,13121,13103,12347,12302,11879,10362,10291,9933,9887,9845,9670,9375,9320,9149,
  9025,8945,8844,8716,8075,8056,7457,7363,6883,6871,6820,6591,6489,6488,6354,6329,6224,6148,5629,5506,
  5368,5265,5020,5018,4682,4661,4585,4553,4478,4200,4185,4157,4108,4044,4029,4002,3941,3900,3782,3740,
  3732,3671,3639,3615,3602,3068,2941,2892,2875,2742,2720,2716,2659,2599,2593,2583,2551,2529,2485,2420,
  2253,2193,2169,2143,2115,2077,1879,1831,1790,1786,1667,1655,1546,19412,19391,19331,19304,19169,19132,18881,
  18780,17630,17587,16773,16473,16386,15661,15087,14736,14708,14571,14493,14461,14449,14378,14243,14215,14135,14005,13984,
  13965,13849,13304,13144,13141,13026,12985,12954,12948,12793,12160,12145,12083,12038,12030,11940,11856,11781,11679,11649,
  11514,11439,10580,10575,10541,10476,10445,10444,10148,9897,9702,9693,9668,9664,9598,9530,9505,9451,9316,9153,
  9075,8728,8140,8098,7503,7498,7481,7480,7099,7086,6905,6470,6237,5516,5497,5467,5421,5372,5186,5057,
  5024,4957,4928,4873,4848,4786,4758,4754,4731,4730,4660,4586,4539,4526,4491,4357,4253,4218,4124,4079,
  4025,3936,3909,3906,3897,3827,3790,3773,3720,3070,3058,2878,2834,2760,2670,2595,2544,2484,2458,2429,
  2405,2388,2330,2304,2299,2227,2213,2189,2157,2118,2101,2099,2013,2008,1990,1965,1962,1891,1811,1771,
  1770,1685,19445,19384,19383,19096,18919,18861,18827,18746,18663,17747,17376,17283,17034,16970,16940,16635,16499,15659,
  15481,15378,15330,14666,14545,14258,14239,14228,14205,14096,14069,13904,13298,13278,12959,12859,12497,12370,12286,12271,
  12175,12129,12088,12039,11938,11872,11795,11615,11522,10746,10735,10733,10683,10533,10483,10481,10430,10402,10368,10334,
  10244,10040,9943,9922,9903,9681,9607,9379,9350,9326,9313,9305,9146,9129,8976,8790,8757,7890,7814,7696,
  7661,7514,7444,7373,7266,7181,6926,6795,6744,6736,6638,6604,6477,6285,6165,5557,5349,5284,5207,5067,
  5044,5028,4886,4876,4812,4747,4649,4619,4600,4490,4373,4370,4350,4310,4305,4303,4263,4261,4215,4211,
  4175,4160,4112,4105,4064,3917,3895,3878,3855,3835,3801,3752,3730,3587,2926,2920,2915,2828,2606,2572,
  2568,2563,2538,2470,2457,2369,2314,2275,2261,2245,2232,2142,2076,2030,1968,1931,1896,1619,1592,1579,
  19408,19246,19082,19031,18936,18896,18863,18749,18593,17787,17612,17405,17083,17049,16998,16730,16708,16567,16539,15728,
  15111,14848,14825,14728,14720,14572,14298,14270,14220,13972,13903,13254,13174,13171,13167,13154,13067,12990,12933,12627,
  12362,12073,12065,12046,12020,11908,11880,11822,10749,10709,10596,10389,10090,9960,9924,9868,9832,9744,9717,9692,
  9686,9654,9569,9323,8920,8788,8778,8156,8137,7969,7913,7902,7895,7840,7519,7515,7478,7358,7291,7124,
  7111,7070,7011,7001,6911,6856,6793,6759,6753,6732,6676,6452,6379,5605,5492,5430,5390,4964,4938,4906,
  4866,4823,4791,4787,4783,4749,4645,4597,4595,4590,4575,4561,4446,4439,4401,4399,4339,4308,4129,4117,
  4100,4052,3996,3960,3893,3853,3814,3804,3781,3733,3696,3685,3640,3637,3618,3614,3044,3017,2954,2949,
  2948,2947,2914,2901,2886,2868,2858,2658,2645,2526,2503,2483,2472,2465,2455,2446,2442,2396,2324,2301,
  2259,2221,2184,2139,2043,2019,2018,2012,1964,1961,1929,1915,1890,1873,1852,1830,1816,1812,1806,1804,
  1785,1774,1768,1761,1701,1656,1651,1615,1603,1561,19292,19247,19021,18742,18741,18676,18538,18509,17863,17676,
  17038,16976,16935,16620,16590,16495,15853,15626,15622,15554,15180,14719,14625,14485,14426,14370,14341,14286,14257,14206,
  14179,14056,13942,13874,13235,13213,13204,13111,13087,13069,13065,13013,12916,12886,12876,12818,12801,12781,12755,12397,
  12367,12336,12173,12118,12022,11562,11314,10707,10654,10536,10489,10426,10346,10285,10246,10110,10012,9892,9760,9676,
  9651,9597,9528,9321,9255,9224,9046,8817,8150,8102,7607,7557,7310,7032,6996,6903,6865,6818,6784,6783,
  6745,6586,6562,6453,6437,6368,6266,6190,6168,6149,5628,5493,5338,5221,5208,5085,5009,4978,4935,4910,
  4816,4798,4780,4659,4646,4640,4582,4543,4507,4501,4488,4428,4422,4354,4332,4197,4181,4020,3995,3912,
  3837,3695,3661,3657,3062,3028,3023,3021,2996,2995,2984,2979,2959,2856,2831,2817,2793,2786,2776,2766,
  2674,2669,2663,2654,2553,2532,2513,2500,2487,2486,2409,2402,2380,2347,2331,2311,2308,2278,2262,2247,
  2239,2201,2122,2111,2110,2102,2074,1989,1978,1951,1922,1900,1848,1741,1663,1616,1537,19439,19415,19410,
  19400,19294,19266,19243,19121,19072,19034,18903,18870,18804,18457,18444,17835,17793,17280,17202,16966,16882,16813,15763,
  15745,15643,15482,15453,15332,15175,14822,14805,14787,14630,14622,14607,14582,14504,14450,14344,14225,14106,14101,14099,
  14020,13157,13122,13099,13080,13070,12896,12633,12355,12257,12202,12078,12074,11970,11891,11824,11742,11714,11390,10705,
  10585,10539,10316,10200,10055,9843,9842,9703,9407,9299,9161,9056,9041,8896,8862,8121,8072,8018,7828,7639,
  7336,7333,7235,7149,7105,7002,6914,6851,6757,6717,6698,6688,6633,6568,6557,6374,6336,6308,6284,6151,
  5575,5570,5348,5233,5200,5164,5131,5105,5097,5059,5035,5031,5004,4738,4733,4632,4598,4530,4479,4337,
  4336,4307,4287,4279,4277,4233,4041,4039,4011,3961,3948,3867,3849,3832,3789,3751,3734,3008,2983,2975,
  2972,2961,2896,2872,2869,2861,2838,2804,2759,2746,2733,2652,2586,2547,2528,2519,2448,2432,2422,2398,
  2351,2332,2307,2295,2267,2140,2107,2090,2053,2042,2036,1966,1933,1918,1911,1906,1902,1864,1858,1776,
  1672,1647,1643,1562,19175,19114,19089,19015,18964,18880,18747,18731,18709,18675,18670,18620,18599,18521,18486,17871,
  17730,17700,17686,17563,17471,17117,17074,16916,16852,16851,16494,15839,15682,15673,15440,15384,15281,15024,14752,14706,
  14695,14656,14638,14491,14411,14389,14297,14242,14149,14105,14040,14009,14007,13913,13270,13123,13058,12950,12839,12684,
};
static const uint32_t kCent_prose[] = {
  0x00060790u,0x000607f0u,0x00050625u,0x00050664u,0x0005071fu,0x00040754u,0x000407b4u,0x00040779u,0x000407e6u,0x000306bcu,
  0x000307b6u,0x000306f8u,0x00030786u,0x000307a0u,0x000306adu,0x000306d1u,0x0003072fu,0x00030733u,0x000307c9u,0x000307a8u,
  0x00030672u,0x00030778u,0x00020635u,0x000207f5u,0x00020753u,0x00020634u,0x0002065du,0x000207a2u,0x000206cbu,0x0002069cu,
  0x00020755u,0x00020764u,0x000d0842u,0x00080815u,0x00040800u,0x0003086bu,0x00030930u,0x00030820u,0x00030806u,0x00030988u,
  0x000309fcu,0x0003097cu,0x0003080au,0x00030867u,0x00030923u,0x000308e4u,0x00030807u,0x00030964u,0x00020803u,0x000209edu,
  0x000208d7u,0x00020922u,0x00020929u,0x00020961u,0x0002088au,0x000209e2u,0x0002082eu,0x0002082fu,0x0002087bu,0x000208deu,
  0x00020948u,0x0002095fu,0x0002097fu,0x0002088eu,0x000b0b25u,0x00090a93u,0x00080a6au,0x00060a31u,0x00050b02u,0x00050b82u,
  0x00040baeu,0x00040b29u,0x00040b33u,0x00030a73u,0x00030a96u,0x00030bf7u,0x00030aaeu,0x00030b5cu,0x00030a42u,0x00030b7bu,
  0x00030a92u,0x00030b3cu,0x00030a30u,0x00030b4fu,0x00030b6fu,0x00020baau,0x00020ab0u,0x00020b44u,0x00020b6au,0x00020bacu,
  0x00020aa4u,0x00020b53u,0x00020babu,0x00020a0bu,0x00020be2u,0x00020a41u,0x000b0e26u,0x00070e7bu,0x00060e09u,0x00060e6cu,
  0x00060ebbu,0x00050edau,0x00050fcdu,0x00050e60u,0x00050e55u,0x00040e23u,0x00040f64u,0x00040e71u,0x00040f08u,0x00040e02u,
  0x00040e1du,0x00040e91u,0x00040e39u,0x00030f0au,0x00030f96u,0x00030f25u,0x00030f66u,0x00030e7eu,0x00030e9du,0x00030f8cu,
  0x00030e52u,0x00030e2du,0x00030fc5u,0x00030fb7u,0x00030fe7u,0x00030e97u,0x00020fbcu,0x00020ff9u,0x000811ccu,0x000411adu,
  0x00041119u,0x00041117u,0x000411d5u,0x00031051u,0x000310abu,0x00031139u,0x00031036u,0x00031045u,0x00031079u,0x00031025u,
  0x00031088u,0x0003113fu,0x0003108eu,0x000310c4u,0x000311efu,0x00031029u,0x0003112eu,0x00031192u,0x00031151u,0x0003115au,
  0x00031074u,0x000310eau,0x0003111du,0x0003117cu,0x0003110du,0x0002107fu,0x000211c8u,0x00021179u,0x00021101u,0x00021143u,
  0x000d1250u,0x00071394u,0x0007129au,0x0007138bu,0x0006130fu,0x00051269u,0x000512ebu,0x00041298u,0x000413b6u,0x00041334u,
  0x00041215u,0x00041264u,0x00041384u,0x00041319u,0x00041259u,0x000312b5u,0x0003121fu,0x000312dcu,0x000313beu,0x0003123bu,
  0x000313f8u,0x000312e6u,0x000313c0u,0x000313e6u,0x000313eau,0x0003137eu,0x00021257u,0x0002129fu,0x000212f1u,0x0002123au,
  0x0002123cu,0x000212bcu,0x00141480u,0x001214cbu,0x000f1554u,0x000c1459u,0x000a15c6u,0x0009146eu,0x000914b5u,0x000715f6u,
  0x00061410u,0x00061468u,0x000615adu,0x000515d9u,0x0005145bu,0x0005150bu,0x00051541u,0x000414b0u,0x000414efu,0x000415a4u,
  0x00041441u,0x000414d1u,0x0004152au,0x00041530u,0x00041460u,0x00041585u,0x00041553u,0x000314d4u,0x00031402u,0x000315f0u,
  0x00031499u,0x0003152cu,0x00031546u,0x000315c3u,0x001518fdu,0x001418eeu,0x000f1855u,0x000b1869u,0x00081961u,0x00071846u,
  0x00071994u,0x000619f4u,0x0006180fu,0x00061915u,0x000519d3u,0x000518bbu,0x00051882u,0x00051812u,0x0005183du,0x0004194eu,
  0x000418b6u,0x0004194cu,0x00041873u,0x0004199eu,0x00041871u,0x0004195eu,0x00031864u,0x000318a0u,0x000318b0u,0x000318e9u,
  0x00031908u,0x0003191fu,0x0003187fu,0x000318f8u,0x0003186fu,0x0003193fu,0x00111bf1u,0x000d1abfu,0x000b1b6cu,0x00091b9au,
  0x00091bcdu,0x00071b3eu,0x00071bc8u,0x00061ac6u,0x00061b51u,0x00061a6au,0x00061b3du,0x00051addu,0x00051aefu,0x00051b2cu,
  0x00041a09u,0x00041bdeu,0x00041b7cu,0x00041a9cu,0x00041b6au,0x00041a2du,0x00041a60u,0x00031a28u,0x00031b1cu,0x00031acbu,
  0x00031ae1u,0x00031b2au,0x00031ab3u,0x00031bc2u,0x00031a69u,0x00031ab0u,0x00031b71u,0x00031b28u,0x00151d95u,0x00121dffu,
  0x00111d03u,0x000c1d6cu,0x000b1dc1u,0x000b1d09u,0x000b1dcau,0x000a1cf7u,0x000a1c4au,0x000a1cb1u,0x000a1d0fu,0x000a1cebu,
  0x00091cd9u,0x00081db9u,0x00081c5eu,0x00071cd7u,0x00061c66u,0x00061dbdu,0x00061c94u,0x00061ddau,0x00061d98u,0x00061c77u,
  0x00051c82u,0x00051d04u,0x00041dc2u,0x00041cf2u,0x00041cbau,0x00041d84u,0x00031d92u,0x00031cd8u,0x00031ca7u,0x00031d1au,
  0x001b1e9bu,0x000f1e1bu,0x000f1f18u,0x000e1fecu,0x000d1e3fu,0x000a1f41u,0x00091e0eu,0x00091effu,0x00081fe9u,0x00081f2cu,
  0x00081fe1u,0x00081eb4u,0x00081fe5u,0x00071ea8u,0x00071e21u,0x00071f1bu,0x00061fa4u,0x00061fe3u,0x00051f83u,0x00051f65u,
  0x00041e3bu,0x00041eb3u,0x00041eeeu,0x00041e6du,0x00041f37u,0x00041ff6u,0x00041e2au,0x00041f81u,0x00041f7cu,0x00041fa0u,
  0x00031ecbu,0x00031e11u,0x001e2304u,0x00182240u,0x00132327u,0x001323f8u,0x000d2219u,0x000d2325u,0x000a2313u,0x000a23beu,
  0x00082226u,0x000822b1u,0x000822adu,0x000823e8u,0x0006237cu,0x0006221eu,0x000622ccu,0x000522e3u,0x00052349u,0x00052284u,
  0x00052270u,0x00052242u,0x000522b3u,0x000522c5u,0x00042315u,0x00042395u,0x000422b0u,0x000323c2u,0x000322bbu,0x0003235fu,
  0x00032249u,0x000323f2u,0x00022212u,0x000222d3u,0x00182425u,0x000f25e9u,0x000e2507u,0x000d24fcu,0x000c254cu,0x000a24e9u,
  0x00082555u,0x0007248du,0x000724b9u,0x0006253fu,0x000625cdu,0x00062584u,0x000625aeu,0x00062432u,0x00052485u,0x000524f8u,
  0x000525b8u,0x00042527u,0x000424d0u,0x000424c2u,0x00042482u,0x00042431u,0x000425b0u,0x0004245du,0x0003258du,0x0003255eu,
  0x0003240au,0x0003253eu,0x0003243eu,0x00032512u,0x000325a6u,0x00032443u,0x001727afu,0x001027bcu,0x000f2744u,0x000c2770u,
  0x000c27abu,0x000a27acu,0x000a26f1u,0x000a26b4u,0x000927f6u,0x000726fdu,0x00072724u,0x00072663u,0x00072773u,0x00062685u,
  0x00062696u,0x00062746u,0x000626a5u,0x000627bdu,0x000527b7u,0x0005260du,0x00052619u,0x00052674u,0x0005262fu,0x00052792u,
  0x000426d2u,0x00042665u,0x000426aeu,0x000426c8u,0x0004267fu,0x0004278au,0x0004262cu,0x00042774u,0x000f2846u,0x000d28c9u,
  0x000d2910u,0x000b29f4u,0x00092935u,0x000928cbu,0x0009280du,0x000728bdu,0x00072973u,0x00062840u,0x0006295cu,0x00062911u,
  0x00062821u,0x00052887u,0x0005295bu,0x00042905u,0x000429d0u,0x00042839u,0x00042914u,0x0004298cu,0x00042984u,0x00042949u,
  0x000428d5u,0x00042970u,0x000429dbu,0x000428fau,0x000328f7u,0x00032978u,0x0003284du,0x00032886u,0x00032858u,0x00032860u,
  0x00192c9au,0x00142d13u,0x00132decu,0x00132c68u,0x00102de7u,0x000e2d6au,0x000d2c7fu,0x000c2c83u,0x000c2cd9u,0x000b2da9u,
  0x000a2d8du,0x000a2dd7u,0x000a2dbau,0x000a2dcbu,0x00072dfau,0x00072d9au,0x00072c18u,0x00072d19u,0x00062d5au,0x00062d39u,
  0x00062c4bu,0x00062c58u,0x00052d2bu,0x00052c15u,0x00052cfeu,0x00052d30u,0x00042c35u,0x00042d36u,0x00042df1u,0x00032d59u,
  0x00032dd8u,0x00032cf1u,0x00102e09u,0x000f2fd5u,0x000e2e85u,0x000d2e83u,0x000b2edau,0x00092f45u,0x00092fc4u,0x00082fccu,
  0x00082fddu,0x00072ecfu,0x00072e40u,0x00062e77u,0x00062f93u,0x00062e31u,0x00052facu,0x00052f98u,0x00052f0du,0x00052f15u,
  0x00042e3au,0x00042ea7u,0x00042e7eu,0x00042e1au,0x00042ed2u,0x00042f88u,0x00042fdau,0x00042f76u,0x00032ebau,0x00032e19u,
  0x00032e5du,0x00032e56u,0x00032ed7u,0x00032edeu,0x00193140u,0x001831d2u,0x00143069u,0x001331c1u,0x001330dcu,0x00133040u,
  0x001031fbu,0x000f30e6u,0x000a31a5u,0x00093065u,0x0008318fu,0x00083122u,0x0007317du,0x000730dbu,0x00063151u,0x0006311cu,
  0x00053164u,0x00053042u,0x00053125u,0x0004300fu,0x000431c6u,0x00043032u,0x0004312bu,0x000430a3u,0x00043139u,0x00033001u,
  0x000331d5u,0x0003313cu,0x00033084u,0x00033187u,0x00033104u,0x00033133u,0x000d3397u,0x000a324eu,0x000932c6u,0x000733d7u,
  0x00073357u,0x00063387u,0x000632bcu,0x00063398u,0x00053361u,0x00053349u,0x0005321fu,0x0005339eu,0x00053244u,0x0004332au,
  0x00043339u,0x000433fcu,0x00043264u,0x000432b3u,0x00043350u,0x000433fau,0x00043240u,0x00043338u,0x00043238u,0x00043312u,
  0x000433a8u,0x0004324bu,0x00033246u,0x000332d4u,0x000332d6u,0x0003325bu,0x000332b5u,0x0003327cu,0x0015371du,0x0012362cu,
  0x0010374bu,0x000e37e8u,0x0009362du,0x000837bdu,0x00063600u,0x00053644u,0x00053785u,0x00053784u,0x0004374cu,0x000436f6u,
  0x00043636u,0x000436bau,0x0004376cu,0x0004374au,0x000436b1u,0x0004370au,0x00043767u,0x00043799u,0x000437fcu,0x0004376bu,
  0x00043790u,0x00033733u,0x0003367du,0x000336d9u,0x000337ddu,0x0003361bu,0x0003366au,0x000336d7u,0x000336a6u,0x000336f8u,
  0x0019395au,0x001238c3u,0x0011398eu,0x000c3962u,0x000c3863u,0x000a385bu,0x00093938u,0x00093841u,0x00083885u,0x000638b3u,
  0x000639b1u,0x0005382cu,0x000539bbu,0x0005392cu,0x00043917u,0x000439b7u,0x0004383cu,0x00043949u,0x0004396cu,0x00043897u,
  0x00043837u,0x000439a4u,0x0003380bu,0x00033831u,0x0003390au,0x000339e1u,0x000338c5u,0x00033889u,0x000339cau,0x000338cfu,
  0x0003381du,0x0003383bu,0x00173ad7u,0x00163a41u,0x00113a3au,0x00113a67u,0x000f3ab6u,0x000f3b89u,0x000c3ab8u,0x000c3b45u,
  0x000c3b57u,0x000b3bf3u,0x000b3a58u,0x000b3bbfu,0x000a3be0u,0x00093b73u,0x00073a7du,0x00073aa7u,0x00073b8cu,0x00063b5fu,
  0x00063bdcu,0x00063a0bu,0x00053bdbu,0x00043a98u,0x00043ae6u,0x00043a1fu,0x00043bfdu,0x00033bfcu,0x00033b18u,0x00033b6bu,
  0x00033ba1u,0x00033aeeu,0x00033bd0u,0x00023ab3u,0x00143c5fu,0x00133d7eu,0x00123df7u,0x00113c33u,0x00113c86u,0x000e3da1u,
  0x000c3d98u,0x000c3db5u,0x000c3cd4u,0x000b3c98u,0x000a3d72u,0x00093d74u,0x00093c29u,0x00093d91u,0x00083d3du,0x00083c7fu,
  0x00073da0u,0x00073cd2u,0x00073d20u,0x00063d5bu,0x00053ccfu,0x00053cfdu,0x00053c8eu,0x00053d1au,0x00043c70u,0x00043c0cu,
  0x00033d0bu,0x00033d4au,0x00033d83u,0x00033ca8u,0x00033cfbu,0x00033d33u,0x001641afu,0x0014411cu,0x000f40cdu,0x000c4079u,
  0x000c4199u,0x000b403bu,0x000a4042u,0x00094143u,0x0009414du,0x000840f5u,0x000840b9u,0x000740dau,0x00074184u,0x00074077u,
  0x0007404du,0x00064011u,0x00064101u,0x0006415fu,0x000541dcu,0x0005410fu,0x000541e7u,0x00054028u,0x00054067u,0x00054100u,
  0x000440bau,0x00044126u,0x000440d3u,0x000441acu,0x0004407fu,0x00044130u,0x000440bdu,0x00044155u,0x00184329u,0x001842e3u,
  0x00144237u,0x001342e7u,0x000f42bcu,0x000e43c2u,0x000a4247u,0x000a4248u,0x000943d2u,0x000842a0u,0x0007420au,0x00074231u,
  0x00064289u,0x000642a1u,0x0006435cu,0x0006431fu,0x000643e8u,0x0006424fu,0x000542feu,0x00054322u,0x000542d2u,0x00054219u,
  0x000442e5u,0x00044348u,0x00044349u,0x0004432du,0x0004433du,0x000443d8u,0x0004432eu,0x000343e6u,0x000343f0u,0x00034300u,
  0x0018458cu,0x00184582u,0x001545ceu,0x000e443eu,0x000c441bu,0x000c44a5u,0x000b446au,0x000b457du,0x000b45bau,0x000a45b6u,
  0x000a45c6u,0x0007442du,0x000744fdu,0x00074464u,0x000744e1u,0x000645f4u,0x00064552u,0x000644bfu,0x00054455u,0x00054427u,
  0x00054478u,0x00054439u,0x0004442fu,0x00044400u,0x000444c7u,0x000445a6u,0x000444f2u,0x00044404u,0x0003459au,0x00034483u,
  0x00034563u,0x000345f7u,0x001f480du,0x001749ceu,0x001349e0u,0x001148a0u,0x000e490du,0x000b4816u,0x000a4855u,0x00094995u,
  0x000949c6u,0x00094914u,0x0008499au,0x00084884u,0x0007489eu,0x00074926u,0x00074965u,0x000649b3u,0x000649ffu,0x000548a2u,
  0x000449cbu,0x00044830u,0x00044986u,0x00044908u,0x0004494au,0x00034841u,0x00034980u,0x00034985u,0x000348c9u,0x000349c5u,
  0x000348eau,0x00034833u,0x000348d9u,0x000349f2u,0x00124b1eu,0x00104b93u,0x000d4b0cu,0x000c4aefu,0x000b4b57u,0x000b4b3cu,
  0x000b4af5u,0x00084b11u,0x00084bd6u,0x00074a97u,0x00064bc7u,0x00064b1au,0x00064ae4u,0x00064b1bu,0x00054ae9u,0x00054b88u,
  0x00054a4cu,0x00054bccu,0x00054b12u,0x00054b3eu,0x00044ba3u,0x00044a08u,0x00044bc1u,0x00044a8eu,0x00044bdbu,0x00044a11u,
  0x00044a5eu,0x00044a1au,0x00044a2cu,0x00034b73u,0x00034b64u,0x00034baeu,
};
static const int kHotN_prose = 3500;
static const int kCentN_prose = 896;
static const uint16_t kHot_codeedit[] = {
  16869,15072,16814,16973,15615,15198,17595,16776,18548,17654,17545,16659,7234,16898,14999,15386,15093,15256,17847,16812,
  7543,17416,17330,12183,16999,17634,14312,14539,7378,11645,7622,11438,9839,11773,15510,14364,17752,6601,9144,19205,
  3856,18441,13207,9138,19107,13873,5290,13078,14811,19086,19279,15390,11419,7990,10431,17401,12783,9717,19277,12176,
  14435,8094,8842,9009,11631,9018,6146,15031,17277,10003,14644,10447,16697,17209,17798,17582,17091,12547,7003,12142,
  7876,8096,15836,4688,7047,15235,17867,7187,11521,15838,15473,12584,15176,15610,11555,16972,16911,18932,9904,7280,
  18668,14155,18831,11363,6978,5479,7229,14596,7563,10438,8785,12313,12558,15829,4045,14117,7268,12197,5471,14686,
  11865,4163,17082,6279,18652,16504,16457,5281,7775,6319,16735,7418,4339,8886,3785,12321,15805,15206,17690,7769,
  2114,9745,19445,9756,10065,17547,16524,5046,11451,7619,4362,6734,14723,15542,15709,11370,2853,2069,13249,5282,
  15311,18807,7217,16399,15819,9748,16603,5450,11670,7349,5227,12045,17160,17001,7005,10145,16672,10273,10583,18737,
  13824,17012,17322,6515,15848,10039,12538,10116,16927,9471,14418,15294,18468,5454,7338,10013,13906,10443,16486,11562,
  16421,8124,14233,15552,17542,5109,9089,12571,15039,7488,14905,6335,14273,8188,11606,15804,15739,17300,5345,12385,
  7885,8837,11983,6890,10047,13167,14706,11480,19377,13051,11748,10136,15345,14189,6312,9297,18594,6623,11590,15425,
  9106,18496,12626,11976,10083,15400,9079,7436,18996,18680,14836,9690,12181,6693,16395,7314,15435,4136,18658,11979,
  12366,6968,9570,18906,19254,8016,9667,19372,11782,13959,9212,2707,8084,10104,9274,5437,5532,18497,10385,9888,
  9747,12308,14884,11323,11374,11492,11519,5583,19444,11297,14705,14011,6509,2080,7925,18822,11662,18952,7614,12280,
  8058,9958,7996,17691,18649,6340,9449,1857,12338,12830,6430,13071,8981,12534,14672,8068,16500,17043,9535,14908,
  11504,16401,9602,15631,9023,13115,17337,18917,6992,4760,1895,12878,15770,14585,6408,19378,12528,10303,6769,10449,
  6278,7499,13271,15193,5258,6270,12726,11317,4366,13892,9238,12653,14648,9380,15282,2710,9247,10257,12460,6854,
  5130,10622,7805,12859,17467,13260,9757,5620,9658,1573,10704,5346,7910,2270,5545,14088,15802,7306,13968,7212,
  19023,2609,14970,9609,11378,12760,9805,7247,16496,13097,9233,4016,2032,6481,12550,14642,8880,15553,6741,12967,
  13056,5417,10212,10099,15464,6765,10374,6966,15798,10118,12598,9696,12713,16843,15642,8126,19024,14797,9730,13986,
  12507,13098,12692,9931,8789,16957,15240,15570,7963,12138,6904,10608,9722,9803,16601,14401,14188,14150,7344,4578,
  6386,17288,9195,12417,3945,3802,14875,8796,17183,12706,17135,17070,11869,14962,12829,6421,8905,17862,3891,16568,
  6726,8779,10297,15024,6195,10584,8031,10710,7648,6906,8047,15375,15592,19429,4129,11376,17757,10113,9868,11761,
  10380,4332,18832,11588,3793,17477,7735,12294,7347,9432,13913,14412,6484,12868,12248,14989,9339,15310,8883,5144,
  8729,3771,7024,10453,6680,8877,11329,12466,19177,12206,6513,9147,6697,13911,16471,3669,17030,18973,14633,8911,
  4681,5154,15339,12283,15195,5241,8092,5570,8750,12676,14325,8889,14101,2581,12425,16705,11576,17740,17621,9808,
  14365,9343,13242,5253,4713,19294,13842,2574,12563,10513,7604,12456,15134,18896,14613,9508,12625,18891,15768,11268,
  15856,7709,7975,3791,4653,7221,14650,17871,14963,9243,9413,1950,11973,9305,12941,16825,16939,17756,12666,11518,
  9436,18976,9266,14072,12548,12699,2908,3986,10336,8104,10354,18708,11601,4854,6896,4868,14161,14354,17253,6381,
  18752,6860,12347,12297,18886,17304,7988,19447,6557,10131,12875,7424,2867,5244,9103,11309,15224,5494,9784,14737,
  10084,16780,12325,4629,1762,16389,19408,19374,10198,15858,1823,1913,9030,15852,4486,7485,17294,8978,4792,14213,
  12259,13113,16963,3940,7970,12745,9631,8014,17094,12194,7303,14624,15830,14369,15387,11458,10628,2876,6199,7848,
  4916,2518,9301,12775,2202,1732,10739,7570,14671,11610,16620,5377,10490,18659,3850,6436,7323,7999,15128,13996,
  7215,16867,15040,15285,13068,19111,6261,2783,7701,12994,14639,3755,7541,4660,8091,2818,17840,6570,18448,3715,
  13939,11524,12064,11930,18948,9550,9309,15567,1692,6497,11442,13910,12378,7122,5370,11408,10091,4030,13927,10350,
  4323,6485,19272,4041,6592,8982,5365,7721,12488,6298,2585,18826,17323,6960,10654,11282,7729,14796,15266,13977,
  12631,12306,17166,7956,3781,15244,1977,7434,12600,18650,5332,7195,6780,7049,9794,17610,15733,9056,6291,13074,
  9753,18797,13990,4723,11349,17345,12700,10024,1926,13929,9087,3962,15177,7981,5458,17658,12549,11388,9714,9364,
  9000,3602,17551,14487,1922,7873,6255,13038,4236,7891,7019,14344,1589,15376,7749,17502,4798,1812,12055,11304,
  3680,3613,13155,4912,8136,16527,10611,7362,9539,5566,14751,14016,7391,12516,15403,6403,12743,5499,14991,1972,
  6267,5175,4157,10742,14059,11306,8022,19251,18985,2857,14410,9551,12924,2194,11799,6184,3806,4421,9618,1627,
  5140,10289,18653,2789,17719,17686,2030,17684,9367,11392,14564,4148,3935,10311,7851,6161,13947,10702,12497,10549,
  10040,8950,9168,10730,7261,11494,9651,10130,18900,6565,16876,10179,10317,17299,18528,14692,8036,3848,14094,8109,
  5056,15012,1990,9215,1611,15664,12196,10715,15870,9849,5360,4732,12932,6795,15233,17422,9893,9041,6218,14453,
  9925,13014,14207,3692,13854,8952,9936,9707,16567,7773,6252,14559,2720,16906,9673,9325,9648,7854,14987,7827,
  17363,19012,18619,12479,17415,10153,1983,9099,6594,4290,15116,10066,11270,12167,3885,11468,6974,8997,4622,6866,
  5193,14386,9202,18536,6845,3593,8968,9415,9178,19359,13224,13185,15000,2990,19289,17879,7850,12684,9211,10375,
  11851,7518,10115,17256,13149,13054,12850,16390,4376,19147,2914,4444,10035,1887,17392,11627,2526,17428,10357,3749,
  12570,4852,7294,1696,11952,9302,16645,3842,8798,11387,5610,7693,11499,16827,14243,6191,10616,4427,6888,4185,
  6431,18804,4999,12336,2684,7831,19324,6928,13275,14431,18687,16741,14756,10649,18779,13952,4891,4321,13851,12560,
  1720,6304,5069,13017,2139,12179,9477,12770,6612,12277,12229,10262,4140,12988,10472,1952,6859,4243,14903,12866,
  3721,14971,17850,16914,14350,10182,7618,14309,7295,7255,17029,10487,3980,7059,3697,17241,7310,2338,6344,9294,
  12222,17772,19271,7470,4773,4018,5612,7539,7419,10520,4955,19031,9323,10505,13032,5218,4673,13194,2969,17251,
  2121,7139,6853,3858,16448,6586,10671,2276,15130,9319,14801,8944,9331,6394,17124,12853,10568,9472,8790,9996,
  1572,8738,15367,4808,11986,7820,7147,7799,14592,16831,2895,9637,14774,18931,14636,6670,18828,5235,14566,14172,
  9921,3645,10429,15197,12451,7360,5160,2512,7457,7087,5010,7833,3898,5496,11850,11474,18880,15003,12203,14888,
  4778,2572,6834,17527,9778,7888,13999,5239,19184,12131,4224,18957,11909,2986,7637,7745,4250,18741,12847,17278,
  6180,7863,3990,12501,9405,15352,2155,4476,1947,2048,1703,16699,11959,14163,12984,9223,1588,9814,14787,2892,
  6887,6376,16981,11287,16636,10510,17473,12662,2115,15033,17187,3689,10587,7051,6691,11656,6837,17827,14329,15639,
  3954,10044,13122,14465,1706,11944,17139,18613,17657,10202,11385,15744,3687,4238,12962,19130,10464,14729,14457,9558,
  7117,9735,11951,5478,18618,6657,4442,14247,10229,3767,3976,4961,18615,12513,4908,9514,9582,12243,3623,15096,
  12209,1709,8918,5416,10662,6271,6714,4488,11579,6246,18634,17746,4489,5424,2571,7901,4985,13846,9470,6995,
  9726,3620,3656,8758,1670,12227,4267,2767,19293,19236,4193,7325,10042,18486,10448,6432,13858,18842,4722,11589,
  2523,4300,14053,4176,1618,4943,15324,6478,3918,9464,12168,2884,15353,12644,9598,10208,6979,11875,10396,4654,
  11597,5092,4763,3920,7871,14398,13236,4845,9613,13114,1598,2875,12339,6447,12696,10170,17845,13867,4365,6808,
  4862,10620,6696,4602,6451,12426,14039,15029,12886,3786,17400,14615,13907,1629,7540,5372,2922,18850,6989,10161,
  15302,11928,12276,6296,8086,18795,4766,4449,16615,2948,7794,7029,4137,6171,19037,12691,2745,5156,2118,4388,
  12960,17075,9649,19048,5525,4232,6405,4754,19437,4600,10569,1888,19181,4356,2927,6905,2635,17451,16716,4242,
  18778,14239,18665,10493,2930,4278,7113,8095,3649,4284,6242,14626,12989,6993,4889,12134,4849,1749,4327,11513,
  6520,9081,12776,10370,10260,10185,5098,6563,7698,10214,11275,13157,17450,15456,12182,5211,13108,10271,16456,4457,
  4538,17911,2285,15655,12244,7954,6807,16593,9242,8710,3024,2265,10162,9097,16839,9685,14383,14183,17661,2618,
  2314,4796,5054,13112,8820,1599,4684,4689,2979,15326,5575,12033,2562,6673,12567,1876,16721,11962,2542,9480,
  6369,9356,11608,14496,13015,2418,1830,15481,3741,2182,2008,12285,7426,12891,2050,13145,12262,14955,19280,14654,
  5343,12062,9017,1600,2845,2306,7503,15034,1834,2440,9255,7872,3601,18907,11529,9306,9038,4645,2757,9854,
  10346,17800,9773,7396,10190,5546,4121,9075,12219,12247,19376,9210,2626,4167,7692,12106,15342,12390,5553,13228,
  13257,4493,16935,19108,9119,7491,4887,12037,12916,17439,2666,4378,4440,14301,11929,14300,13130,12155,3595,7157,
  4519,5516,5457,5171,1953,17525,13191,13930,6628,9979,5120,6822,10177,2794,2740,5407,6635,6189,4105,14576,
  6761,1843,17628,10056,6952,12574,17554,7935,14577,13951,4649,6366,3906,4801,6185,10546,13117,9295,14716,11934,
  2527,12618,3701,13025,11864,8721,1784,10701,5214,3926,4666,19436,14121,19052,3710,9186,10038,9927,11991,1964,
  4893,5053,6164,4022,9143,18679,1966,8116,11303,9298,7688,7714,6708,18477,17737,7292,14757,14052,14956,18506,
  15449,11523,14720,9418,2946,7373,13949,12144,6308,11369,4491,14132,6793,19443,3774,11544,3841,7466,18746,7542,
  9505,4954,19358,1593,12188,12050,16684,13162,6917,4297,12159,8915,5113,11820,1781,10049,8912,6620,6409,12178,
  3813,7782,2644,16772,15747,7663,4325,7680,3787,4930,6646,14829,16493,5480,17575,13099,15536,6525,6490,7519,
  7583,8839,14184,7377,2072,10655,2785,9640,4820,4255,2665,13055,7950,11817,8873,1671,11878,2717,15637,1892,
  4425,17362,17248,6549,18919,4231,2485,19432,10402,7257,9250,14283,10008,2079,2375,14139,12185,16975,3760,8763,
  2848,9395,5359,9236,15801,13837,19007,4328,12021,11623,17185,12413,18837,4369,3800,12933,17580,7468,6954,8148,
  18666,4612,8933,10506,16879,15775,2752,1592,7899,4639,5000,13241,12103,8951,4122,19435,13928,2323,12104,3818,
  17352,5340,4397,6541,10744,5469,6913,9344,2282,5342,12635,10234,6465,7317,11895,6390,10226,4771,10259,9010,
  14036,12707,19257,10292,4865,2408,4552,17086,1949,2388,5231,6718,3735,17388,10677,9533,4126,12186,16507,4281,
  4611,19038,18510,6999,5574,4052,2488,4872,19196,9241,13856,13089,17305,16432,2547,4866,6637,3777,2274,9689,
  7116,19303,6757,19166,19047,1623,5506,14174,18509,9668,14612,14523,2091,9723,6433,7798,2325,6375,7753,10080,
  4468,15824,17128,8064,17058,7589,16598,9324,5012,19384,7371,18457,7180,10551,15262,10732,10244,18540,13212,17024,
  2254,9050,12996,7053,7270,2995,7600,15641,4353,14981,2256,12461,9292,1821,9728,14082,12546,6512,6145,12845,
  9458,12669,9929,5256,10060,2263,14454,1591,11813,2510,15265,9510,18696,12930,6228,14423,7898,15410,6903,6322,
  18792,16816,2240,19116,13876,4144,1653,12416,12495,6736,13953,5382,10485,4591,19175,15549,6434,2941,1650,17497,
  11825,2073,11953,8855,18878,3631,2334,7438,18821,6169,18905,18546,19340,15764,3801,10683,7114,12117,9633,8005,
  3863,19262,3878,10117,18671,9152,11505,15418,12228,17639,3816,3040,3759,2330,10150,2356,2005,15694,5167,2466,
  4789,3973,4614,4601,4337,12415,4079,2912,6589,8137,11790,2640,6805,17682,13159,9473,9698,9960,12246,4998,
  4071,18983,8987,1805,6177,12304,4890,18563,11960,4553,8970,4336,18467,14726,14761,1537,4112,16729,4861,2062,
  2928,7118,15732,4988,6647,2124,19276,17295,6939,13954,1965,19124,7574,3836,6459,7792,13897,8035,6825,18817,
  11911,3718,18442,19395,6773,3937,10693,4059,4385,4633,4432,3050,12162,9407,7716,17618,14688,4338,13916,2697,
  9447,10661,19004,6980,9541,10481,15357,12736,4513,3698,6384,2397,1942,2422,4647,11745,8856,13040,10228,7767,
  6178,11760,5513,1943,16662,10531,7084,15806,18764,17722,4460,18780,16732,14676,19000,1946,1631,7416,4478,19062,
  2004,14504,2244,14476,9779,4216,2449,18617,4691,19285,7015,10573,1656,2065,14332,11806,12805,4257,8087,16883,
  7882,3019,3928,6692,12983,14070,2860,11711,13882,13293,19404,14328,12018,13944,4837,17014,4847,12212,17005,5062,
  1819,18460,4053,17561,14127,12784,5572,4037,14804,14475,13107,10499,16707,5474,2311,2101,14696,19334,19198,18920,
  2931,5518,4049,6644,11315,18749,4107,2341,14112,19167,9164,11569,19180,12881,15278,2225,11834,19014,1863,18897,
  3739,1866,15329,11734,4982,2463,15420,14747,4162,9646,6504,4873,16584,9511,14824,13046,7440,17695,7010,11572,
  18864,19286,12993,6994,6666,2724,14627,14285,2258,1562,4184,2431,1724,1633,12124,14113,2815,4431,14931,8928,
  19332,10672,4437,3944,4530,2357,1969,17538,2094,11969,10557,13007,5260,2620,9283,9014,6791,10565,7699,11285,
  2821,11914,12623,4828,3764,12299,9409,8937,7741,9492,4155,10322,16443,13255,4188,19029,8818,11812,11577,2304,
  15337,6884,3684,6919,2662,15714,5426,14603,9442,5207,2250,5230,8828,6953,1580,10302,4389,18434,5004,7490,
  2228,12945,5319,2241,13883,17751,2775,2209,17896,17597,15627,15312,2556,4721,10488,1975,4756,12525,2499,12871,
  8118,9228,14054,8749,3886,16994,14772,17178,5265,15077,14021,18686,4755,2312,10258,13048,10695,9656,14628,15453,
  13215,6167,10009,9783,4738,6350,15020,3734,18898,14097,6244,7855,12287,3773,4858,2395,16638,11889,3828,10253,
  6285,9525,15622,12935,11844,2294,6758,4065,4060,17498,1701,2679,14794,11970,5568,4842,2151,12530,10670,3799,
  4179,4160,16440,5050,14659,2322,9340,5618,13991,8102,10544,15865,9623,2051,1884,2289,14108,10637,10323,14343,
  4535,11691,7801,14413,15656,13217,8731,10164,10577,19155,15575,5390,14657,10638,3009,2045,9686,2014,1704,2156,
  19021,14814,12975,2237,11753,9025,19308,9386,2483,4168,11439,10700,10646,1727,9528,8706,6211,3032,2453,4843,
  2682,14241,12928,9394,12926,10320,17769,17581,9034,8884,18893,1645,9627,7489,5589,13127,9076,9441,9203,10041,
  4164,2855,1808,14396,4266,15308,7216,2951,6165,9185,19164,2737,2399,2332,6452,12073,6214,4969,16435,4835,
  2653,13029,4229,2890,11775,8149,16971,18808,8090,18463,14815,13267,6535,4901,2190,10534,6226,6682,10445,17007,
  1738,19121,4675,3987,1549,10246,2534,3058,11943,4002,4058,3754,9831,7558,4620,12303,7142,8955,3844,15196,
  8138,12582,1839,14131,12918,18627,14677,12872,13153,13279,5544,1583,6462,4987,2352,7429,13919,17234,8135,5272,
  16669,10463,8165,15364,13920,8862,3688,7161,9781,9634,13213,12825,11767,4534,2953,8033,14630,3968,7865,3867,
  5011,11316,4277,2469,19218,19353,19441,14176,3961,12956,18601,2981,10173,9218,1994,11414,19310,5009,3724,9154,
  2406,4198,2177,2012,5484,2582,14041,11945,9222,7111,5030,15175,14363,7329,12169,2859,7647,17818,10726,1787,
  11883,1933,14420,7269,2814,14316,5255,4879,13026,15692,4527,2723,12554,12052,12955,2077,13982,15851,1663,5485,
  18818,15788,13237,9463,7112,9221,2741,2732,16720,9300,14990,8848,2657,12640,8183,2776,17481,2796,1616,7979,
  6505,6545,1771,18541,13197,10243,11735,11915,4984,2989,15323,4279,5076,12636,3868,2629,16678,3766,9744,9734,
  17876,2573,7043,2348,11437,10093,4838,6404,4992,4345,12284,6437,2900,10733,8066,13059,2409,11430,17371,2120,
  1939,1640,12498,4418,16473,1545,14545,10436,6170,15526,2734,5148,3942,3627,11276,7000,3827,13295,3895,19082,
  18432,5060,4177,19426,9742,6236,2329,6751,4860,14160,1860,19036,9822,9159,4506,6194,2714,2538,3042,2576,
  19072,9875,2658,6914,3057,13210,5562,14515,7141,4973,19216,1686,14479,18856,1768,2600,5203,13061,7526,1960,
  1864,17218,2898,7225,2292,9316,2044,16964,14315,7342,4393,2373,2169,18762,6965,2569,13921,6387,2565,17176,
  2145,14133,8853,4933,12630,4560,4087,2476,2021,9148,8082,19139,9389,5061,2802,2221,14634,10279,9134,3929,
  11528,9219,14106,2524,5565,2830,2561,13915,6477,13909,4883,4100,9175,5257,18978,9383,14154,4819,5443,3916,
  10263,11997,12036,6449,5002,1556,5327,5102,2296,7175,9599,2247,4554,3646,19106,4351,1897,3914,5609,7170,
  4317,17811,7672,2394,17723,9125,7151,17607,2192,1973,12422,3028,1906,10199,7877,2792,10363,10719,15014,17775,
  11783,5467,18839,7704,11998,8112,16852,7793,18481,5378,1774,17203,7291,7920,19069,18759,9181,19084,17104,11996,
  3029,9975,8059,19355,16547,19391,9049,12797,9398,18554,7881,4974,9563,18542,12236,2210,16882,9695,17244,11801,
  6174,13136,2894,2343,8980,4917,4439,2730,2902,12350,10356,12120,9278,2819,12992,1751,19252,13189,16404,15502,
  7167,4697,16895,5320,2417,18949,7230,2517,17587,12367,2591,4586,2262,2862,13838,8777,4825,2803,10548,6268,
  6367,4928,5085,12072,4996,14976,1606,13173,12337,19214,18599,2962,4540,4528,9799,2761,2799,15778,1658,18713,
  6429,10422,14825,12154,11903,18953,16690,7904,8870,17904,2692,2307,1655,6241,10089,5034,3023,2654,11772,17140,
  9699,4330,4263,1569,2871,8747,5015,2293,5163,9257,5041,7916,19134,5078,1646,6568,5588,3055,19427,4082,
  9200,2092,19430,15083,10630,18991,9281,13878,9980,6892,5629,6875,1712,18439,7616,7553,3587,2570,9194,2295,
  1669,11872,16588,16717,5557,4921,13205,8993,6986,2245,14954,8123,12454,4441,3651,2355,1582,12680,4521,12192,
  19204,4667,12250,2731,2108,4906,18706,10526,1739,1665,19232,2533,19253,6442,5064,17412,6816,2203,17844,9743,
  11843,3004,2426,14149,2603,9491,2984,17073,5189,5006,3039,2078,4702,4533,2852,12265,6706,5441,4387,9268,
  4574,7479,4306,2046,1722,13262,9445,2987,1689,18738,6372,6987,14553,11582,7023,5601,19292,1930,13290,4068,
  4946,5072,1585,7987,5590,5081,18664,5361,13151,10504,4272,12129,18449,11319,10340,13263,3769,7645,3708,2097,
  10255,2471,12957,2502,7159,14057,10016,1539,5622,3071,1758,17347,12788,11902,1760,4027,16733,10342,7011,5334,
  1764,4705,12624,4384,1578,4505,4013,15680,5330,5184,19110,1903,1565,6238,1693,13080,17758,16698,6510,2168,
  4609,2628,2971,19365,3005,17608,14510,6971,3002,2577,2216,12113,7880,5232,2905,2196,1649,12356,12258,19103,
  10692,9810,15317,12857,2748,2807,18625,5228,3655,14326,4972,16872,17528,4793,4318,4262,2836,4809,14607,5017,
  9198,5540,3763,2142,19136,12840,7013,14651,13833,13168,4664,2838,9903,19034,9670,7144,11741,4634,19170,18491,
  6333,16451,5100,2339,14461,3714,12781,7266,18981,6800,2823,8902,7085,2376,1911,18994,6753,14550,9720,4935,
  2696,9332,2839,10663,10564,6909,4217,2098,19264,13092,15107,12532,12049,9791,2541,2191,6163,4404,10639,3964,
  16536,14199,9552,5223,4497,19420,4402,18569,17429,4704,2998,2436,6488,12836,18758,16495,2185,13956,12368,5070,
  2377,14102,4759,13063,6463,18447,5495,1907,7942,19003,12266,5316,10032,14844,9844,7670,2298,1992,10679,1568,
  14295,2318,12905,5016,4986,2489,4708,17566,9922,3738,13950,9201,8850,13119,10384,4765,2917,2119,8840,9130,
  6730,14558,18593,14863,2057,6814,6796,15007,7744,2766,2364,17891,17489,13146,11905,10395,8976,1612,9026,3901,
  18972,12004,9572,6871,17051,5421,1831,8804,1885,6856,2795,17427,10333,6506,11586,9998,1886,2678,18518,4824,
  2027,12026,8129,4947,4731,2372,2059,2333,8805,12211,1626,3070,19298,2744,2443,6961,1799,17750,19227,10090,
  5141,17083,16765,11908,13269,12695,9329,2913,1792,8892,4199,2386,14667,13165,19169,6744,4186,1765,5181,17611,
  5084,5086,4932,1989,2259,9874,19006,5143,2831,17768,5386,17359,6935,1997,4938,1858,8160,13869,8187,8002,
  5093,5028,4465,7705,4084,14739,12517,9825,11444,7732,4795,4066,5617,17034,11836,2095,13298,10609,7233,10731,
  3870,2076,3662,2487,4025,5410,13903,9384,2858,16520,5186,3809,12946,2703,14144,9580,19350,8935,6879,5381,
  5402,7092,4579,2490,9124,2475,4621,2088,18673,4127,13037,7101,13308,13012,6997,6924,5116,3010,2213,4120,
  5234,3849,2605,10495,18766,14024,8793,8907,6762,11859,11461,7504,2934,2778,2362,2056,5018,13282,17606,1586,
  18568,4482,19138,1601,9171,17572,12462,2049,14551,17413,9439,2762,10312,15094,19361,10133,1544,3831,4132,2939,
  2630,4522,10748,5023,2321,18711,15738,14061,14145,8013,2470,1980,1538,9711,2090,7977,2309,4774,2009,5435,
  4791,1783,11619,6941,4102,19246,4797,4254,3063,2223,1715,17638,13088,2486,2188,2084,6835,19191,13041,10717,
};
static const uint32_t kCent_codeedit[] = {
  0x00050741u,0x00050767u,0x00040625u,0x000407f0u,0x0003079eu,0x000306e2u,0x0003071fu,0x00030779u,0x000306c4u,0x0003069cu,
  0x000307b9u,0x00030786u,0x00030782u,0x00030635u,0x00030714u,0x000307b4u,0x0002065bu,0x000207eeu,0x000207c6u,0x0002064bu,
  0x000207bfu,0x0002075fu,0x000206a0u,0x000206b8u,0x000207a0u,0x00020624u,0x0002079bu,0x000206a7u,0x00020634u,0x000206aau,
  0x000206adu,0x00020686u,0x00080842u,0x00070815u,0x00050820u,0x000408deu,0x000309d6u,0x0003089au,0x00020892u,0x000209deu,
  0x0002085bu,0x00020922u,0x00020849u,0x000208e4u,0x000209d0u,0x0002086bu,0x00020800u,0x00020843u,0x000209dbu,0x00020846u,
  0x000208edu,0x000208d9u,0x0002090au,0x000209eeu,0x00020972u,0x00020886u,0x00020802u,0x00020902u,0x00020988u,0x000209dfu,
  0x00020818u,0x000109b5u,0x0001081fu,0x00010947u,0x00070b25u,0x00050a93u,0x00040a96u,0x00040a31u,0x00030a15u,0x00030a0eu,
  0x00030b5cu,0x00030b33u,0x00030b3cu,0x00030adfu,0x00030b02u,0x00030a19u,0x00030b29u,0x00020ae5u,0x00020aa0u,0x00020baeu,
  0x00020b62u,0x00020a7cu,0x00020b99u,0x00020b4fu,0x00020a0cu,0x00020baau,0x00020b4cu,0x00020a0bu,0x00020acfu,0x00020b44u,
  0x00020b3bu,0x00020b6au,0x00020b84u,0x00020ab9u,0x00020b6fu,0x00020a4bu,0x000c0f10u,0x00080fcdu,0x00080ec9u,0x00040fb0u,
  0x00040f69u,0x00040edau,0x00040f33u,0x00040ed1u,0x00040ebbu,0x00030e55u,0x00030ecfu,0x00030f92u,0x00030f64u,0x00030f0au,
  0x00030eabu,0x00030e83u,0x00030fbeu,0x00030fc9u,0x00030ec5u,0x00030f7au,0x00030e12u,0x00030e60u,0x00030e1du,0x00020edeu,
  0x00020f5fu,0x00020f08u,0x00020e6cu,0x00020f2du,0x00020e09u,0x00020ea5u,0x00020f02u,0x00020e89u,0x00081043u,0x000810f3u,
  0x0007110au,0x00051028u,0x0004110eu,0x000411e2u,0x00041021u,0x000410ecu,0x00031186u,0x000310e3u,0x0003108cu,0x0003103du,
  0x00021145u,0x00021034u,0x000210c2u,0x00021118u,0x0002115cu,0x0002114bu,0x00021059u,0x000210e1u,0x0002102cu,0x00021093u,
  0x00021080u,0x0002109au,0x0002117cu,0x0002108eu,0x0002115au,0x00021188u,0x00021189u,0x000210abu,0x00021061u,0x000210ccu,
  0x00091250u,0x000713b6u,0x000613f5u,0x00051298u,0x00031249u,0x00031269u,0x0003122du,0x000312f6u,0x00031304u,0x00031215u,
  0x000312b8u,0x00031334u,0x00031234u,0x00031273u,0x000312beu,0x00031330u,0x000213c0u,0x0002127cu,0x0002120eu,0x000212f4u,
  0x00021387u,0x0002131bu,0x000213cdu,0x000212a5u,0x0002135bu,0x00021241u,0x000212c8u,0x00021392u,0x000212aau,0x00021361u,
  0x0002132cu,0x00021379u,0x000c14aau,0x00091567u,0x0008155fu,0x000814a1u,0x000714a2u,0x0007154au,0x0007146bu,0x0006154eu,
  0x000614e1u,0x0005153du,0x0005159cu,0x000515cfu,0x0004148au,0x0004140au,0x000415f4u,0x000414e2u,0x000415a9u,0x00041529u,
  0x00041418u,0x00031422u,0x00031479u,0x000315c2u,0x00031485u,0x0003147cu,0x00031576u,0x00031501u,0x000314fau,0x000314f5u,
  0x000314d4u,0x00031552u,0x000315beu,0x0003157bu,0x000c19c9u,0x000a1802u,0x00081887u,0x000818afu,0x00071973u,0x000618bfu,
  0x000618a8u,0x000619dfu,0x0005196du,0x000518c4u,0x0005191eu,0x00051908u,0x00051886u,0x0004187eu,0x00041951u,0x000418f2u,
  0x00041915u,0x00041833u,0x00041954u,0x00031971u,0x000318edu,0x0003199du,0x00031837u,0x00031924u,0x00031875u,0x000319aau,
  0x00031961u,0x00031955u,0x000319c0u,0x0003189au,0x00031893u,0x0003186fu,0x000a1b5bu,0x00091b87u,0x00091b42u,0x00071a4eu,
  0x00071b5du,0x00061aeau,0x00051a25u,0x00051b38u,0x00051b50u,0x00051a71u,0x00041ac6u,0x00041a55u,0x00041a6du,0x00041b36u,
  0x00041af8u,0x00041a46u,0x00041afau,0x00041b70u,0x00041a18u,0x00031a29u,0x00031af0u,0x00031accu,0x00031bd2u,0x00031b30u,
  0x00031a7cu,0x00031b89u,0x00031b6bu,0x00021a8bu,0x00021b3eu,0x00021ad2u,0x00021abdu,0x00021ae8u,0x00111c42u,0x000f1d77u,
  0x000e1cd2u,0x000d1dc6u,0x00091c13u,0x00091c70u,0x00081c3du,0x00081d8bu,0x00081c64u,0x00081cfau,0x00071dc3u,0x00071c31u,
  0x00071cb5u,0x00061caau,0x00061d40u,0x00061d0cu,0x00051c92u,0x00051dbeu,0x00051d4bu,0x00041c8au,0x00041c2cu,0x00041c4fu,
  0x00041cb0u,0x00041de0u,0x00041cb3u,0x00031db4u,0x00031c35u,0x00031d00u,0x00031d3du,0x00031c87u,0x00031d92u,0x00031c9bu,
  0x000b1f36u,0x000b1f9eu,0x000a1ec4u,0x000a1fa0u,0x00081e5fu,0x00081e59u,0x00061fbcu,0x00061ffcu,0x00061ecdu,0x00051f50u,
  0x00051f94u,0x00051ef5u,0x00051f7au,0x00051f3cu,0x00051f84u,0x00041e7du,0x00041ee6u,0x00041fbeu,0x00041f1bu,0x00041f5fu,
  0x00041f6fu,0x00041e37u,0x00031f9cu,0x00031e1du,0x00031f27u,0x00031fa8u,0x00031f34u,0x00031f22u,0x00031f4eu,0x00031ea8u,
  0x00031f3fu,0x00031e15u,0x000c23b8u,0x000c23b2u,0x000b228au,0x000b2331u,0x000a233au,0x00082251u,0x000822b6u,0x00062381u,
  0x00062285u,0x00062392u,0x00062377u,0x000523fcu,0x00052315u,0x0005233fu,0x000422b0u,0x00042255u,0x000423ebu,0x0004225cu,
  0x000422c9u,0x0004224bu,0x000422b3u,0x00042219u,0x000422adu,0x000323bbu,0x000322cfu,0x0003222eu,0x000322b9u,0x0003238fu,
  0x00032346u,0x00032312u,0x00032316u,0x00032360u,0x000b25f5u,0x000724ffu,0x00062451u,0x000625dau,0x00052562u,0x000525c3u,
  0x0005243au,0x000524e9u,0x0005253fu,0x00052582u,0x00042416u,0x000424a4u,0x0004241fu,0x000425bau,0x00042589u,0x00042411u,
  0x000425e0u,0x000425fau,0x000424d8u,0x0004247bu,0x0003247fu,0x00032524u,0x0003241bu,0x000324c5u,0x00032459u,0x000324dcu,
  0x00032432u,0x0003259fu,0x00032455u,0x0003254eu,0x0003245du,0x000325f2u,0x000d266fu,0x000a2713u,0x000926b0u,0x00082611u,
  0x0007261cu,0x00072751u,0x00072614u,0x000727a1u,0x00072737u,0x00072784u,0x0006271du,0x0006273fu,0x00062798u,0x00062763u,
  0x00052778u,0x000526a0u,0x00052613u,0x000526e6u,0x0004261du,0x0004264du,0x000427e4u,0x00042773u,0x00042786u,0x00042602u,
  0x000426cbu,0x0004264bu,0x00042781u,0x0004268cu,0x00032650u,0x00032793u,0x00032638u,0x00032764u,0x000b28bfu,0x000a28cfu,
  0x000828c6u,0x00072821u,0x00072957u,0x000628cbu,0x00052891u,0x0005283fu,0x000528d1u,0x00042811u,0x0004297eu,0x000429d0u,
  0x00042886u,0x00042970u,0x00042839u,0x00042958u,0x000429d6u,0x0004288cu,0x000428d5u,0x00032911u,0x00032860u,0x00032872u,
  0x00032984u,0x000329f3u,0x000328fau,0x0003286eu,0x0003299eu,0x00032973u,0x000329f6u,0x00022831u,0x00022847u,0x000229ceu,
  0x000e2d7du,0x000d2caeu,0x000d2dfdu,0x000b2c9bu,0x000a2d6fu,0x00092d01u,0x00092d23u,0x00092c63u,0x00072cbbu,0x00072c6au,
  0x00072d96u,0x00062d2au,0x00062d56u,0x00062cd8u,0x00062de4u,0x00062d46u,0x00052c3bu,0x00052c6eu,0x00052ce4u,0x00052cffu,
  0x00052c21u,0x00052d8eu,0x00052cf0u,0x00042c35u,0x00042c72u,0x00042c70u,0x00042df1u,0x00042d44u,0x00032c41u,0x00032d38u,
  0x00032c04u,0x00032cfeu,0x000f2f97u,0x000b2f90u,0x000a2f6eu,0x00082fa5u,0x00082e59u,0x00072f0du,0x00062ecfu,0x00062ec8u,
  0x00062f95u,0x00052ecbu,0x00052e06u,0x00052ff8u,0x00042f6au,0x00042e5du,0x00042fd8u,0x00032faeu,0x00032ffbu,0x00032ec5u,
  0x00032fe3u,0x00032fa2u,0x00032f20u,0x00032e9au,0x00032f17u,0x00022e17u,0x00022fa4u,0x00022f87u,0x00022e4bu,0x00022eb0u,
  0x00022f93u,0x00022ff5u,0x00022fc5u,0x00022fbeu,0x000b31efu,0x000a3103u,0x00093128u,0x00083019u,0x0008310eu,0x00083021u,
  0x000730fau,0x0006311bu,0x00063061u,0x00063152u,0x0005304eu,0x00053014u,0x00053032u,0x000530f6u,0x000530f0u,0x000431b6u,
  0x0004316du,0x000430acu,0x000431d8u,0x00043106u,0x00043136u,0x000431a9u,0x000430dbu,0x00043194u,0x00043081u,0x000431a2u,
  0x00043006u,0x000330b2u,0x00033184u,0x00033089u,0x00033113u,0x000330a8u,0x000c3397u,0x000c3316u,0x000733c1u,0x0006336fu,
  0x000632fbu,0x0005321eu,0x0005330fu,0x0005333bu,0x0005324eu,0x000533d7u,0x0004323bu,0x000433ccu,0x00043329u,0x000432a7u,
  0x00043300u,0x0004332au,0x0004321du,0x00043244u,0x000333bau,0x0003328du,0x0003324bu,0x00033339u,0x0003330cu,0x000332c2u,
  0x00033312u,0x000332eeu,0x00033363u,0x0003327cu,0x00023284u,0x000232d6u,0x00023381u,0x000233a8u,0x000e37e8u,0x000c3631u,
  0x0009374bu,0x00083725u,0x00073600u,0x00063652u,0x00063799u,0x000637c1u,0x0006376du,0x00053687u,0x000536bbu,0x00043644u,
  0x00043708u,0x00043690u,0x000436a2u,0x0004376cu,0x00043746u,0x00043659u,0x00033657u,0x000337f5u,0x00033715u,0x00033612u,
  0x000336f8u,0x00033751u,0x00033785u,0x000336acu,0x00033673u,0x00033656u,0x00033667u,0x00033699u,0x000336a6u,0x00033669u,
  0x000e38cbu,0x000d381cu,0x000c39dbu,0x000b3863u,0x000a3934u,0x00083904u,0x0008395eu,0x00073983u,0x00063852u,0x00063972u,
  0x000639f4u,0x00053971u,0x00053950u,0x000538f9u,0x00043938u,0x00043932u,0x000439cdu,0x00043841u,0x0004384cu,0x00033929u,
  0x0003381du,0x00033915u,0x0003393au,0x00033812u,0x00033991u,0x00033920u,0x00033821u,0x0003394fu,0x0003392fu,0x000339ccu,
  0x00033897u,0x00033808u,0x001b3ae0u,0x00153b5eu,0x00113a97u,0x00103af5u,0x00103b98u,0x000a3ab7u,0x00093b83u,0x00093b48u,
  0x00083b66u,0x00073bcfu,0x00063bbeu,0x00063abfu,0x00063a39u,0x00063bf1u,0x00053a24u,0x00053a3cu,0x00053b59u,0x00043bb2u,
  0x00043a7au,0x00043b88u,0x00043a1bu,0x00043a72u,0x00043ab0u,0x00043a8du,0x00043bceu,0x00033bebu,0x00033b5bu,0x00033b1eu,
  0x00033a73u,0x00033b78u,0x00033b18u,0x00033ac0u,0x00183cffu,0x00103c1au,0x000d3c96u,0x000b3c1eu,0x000a3ddcu,0x00093ddeu,
  0x00093c71u,0x00093cfau,0x00083dd5u,0x00083dbdu,0x00073cb6u,0x00073d5du,0x00073dcbu,0x00073de8u,0x00063cc0u,0x00063dbcu,
  0x00063d7bu,0x00063c41u,0x00063c28u,0x00053c4bu,0x00053d0fu,0x00053d9au,0x00043dbau,0x00043cc1u,0x00043c68u,0x00043db6u,
  0x00043d1au,0x00043cd2u,0x00043c0fu,0x00043ce8u,0x00033d98u,0x00033df0u,0x001d41e5u,0x001b41aeu,0x00124188u,0x00114113u,
  0x000f41acu,0x000a4139u,0x00084078u,0x00084049u,0x0008415fu,0x0007408cu,0x0007400fu,0x000740dbu,0x00074120u,0x00064066u,
  0x00064025u,0x0005400bu,0x00054074u,0x00054011u,0x00044070u,0x000441cbu,0x000440d9u,0x000440b8u,0x00034057u,0x00034141u,
  0x000341b9u,0x0003418cu,0x00034005u,0x000340ecu,0x000341e3u,0x0003408fu,0x000241ecu,0x000240b7u,0x0018424du,0x00114202u,
  0x000f43b2u,0x000f4267u,0x000b43f9u,0x000a437du,0x000a4339u,0x000a42c3u,0x0009424cu,0x0009420fu,0x000842bau,0x00074308u,
  0x00074269u,0x00074274u,0x000743aau,0x0007421fu,0x00064394u,0x00054293u,0x000543b9u,0x0004423du,0x00044388u,0x0004431fu,
  0x000442efu,0x000442aeu,0x00034286u,0x0003422bu,0x00034365u,0x00034398u,0x0003438eu,0x00034243u,0x000342c6u,0x000343abu,
  0x001344bbu,0x001244f6u,0x00124489u,0x000f45b7u,0x000f4408u,0x000e44e2u,0x000c4558u,0x000a4586u,0x000a44aeu,0x000945cbu,
  0x0008451au,0x0007448bu,0x00064486u,0x0005451bu,0x0004443bu,0x000445c6u,0x0004455du,0x00044445u,0x0003454cu,0x000344d5u,
  0x000345cfu,0x0003455cu,0x000345b0u,0x000344cau,0x000344fau,0x0003448fu,0x0003445eu,0x00024537u,0x00024516u,0x00024514u,
  0x0002440eu,0x00024407u,0x00124874u,0x000c4809u,0x000949f4u,0x000948ecu,0x0009498fu,0x000848dcu,0x00074977u,0x00074931u,
  0x00064824u,0x000648a2u,0x00064840u,0x000648f8u,0x000548e2u,0x000549dau,0x00054841u,0x00054986u,0x000548d9u,0x000549e5u,
  0x00044990u,0x000349d0u,0x000349cbu,0x00034914u,0x00034940u,0x000349c6u,0x000348e3u,0x00034810u,0x0003498au,0x000348dau,
  0x0003496du,0x000248ddu,0x000249d4u,0x00024860u,0x000c4b05u,0x000c4aa3u,0x000b4a8eu,0x000b4b4fu,0x000b4b4du,0x00084bf5u,
  0x00064bb1u,0x00064a34u,0x00054b36u,0x00054bacu,0x00054bf4u,0x00054a08u,0x00054bb2u,0x00044a4fu,0x00044a50u,0x00044be5u,
  0x00034ae9u,0x00034a1du,0x00034b5eu,0x00034a20u,0x00034bf7u,0x00034bd0u,0x00034baeu,0x00034aa7u,0x00034a04u,0x00034b48u,
  0x00034b33u,0x00034a29u,0x00024a44u,0x00024b9fu,0x00024b59u,0x00024acbu,
};
static const int kHotN_codeedit = 3500;
static const int kCentN_codeedit = 896;
static const uint16_t kHot_general[] = {
  6721,7298,11447,10020,11699,15173,14906,15749,17346,9449,5243,9096,16968,12389,15357,11609,11735,16537,11909,19086,
  5538,7764,12778,14156,3637,11689,10685,6229,9890,7559,7955,11906,7606,12601,6614,14575,9072,10385,15682,17804,
  7345,19189,11350,6264,9004,15776,4762,15191,14690,9265,11665,10742,12405,6349,9465,18497,9816,14910,14117,7744,
  7743,9902,13266,18445,8742,16723,15829,13155,15644,19212,8908,7179,12791,18465,16784,18912,14973,7686,8901,7903,
  10054,17573,16713,18680,8964,16816,11288,18863,9548,19217,15648,13290,13194,17538,9638,14163,13986,12625,11557,9878,
  10252,6794,12549,17857,15613,7972,8072,15000,14972,17846,11994,17746,19433,9811,12150,10302,11821,17123,7390,9832,
  12289,8852,16640,14243,17862,14625,10577,19444,17323,14688,14612,5323,11901,12698,10639,7066,8001,7935,17056,18477,
  6628,6172,17107,11537,10273,16688,9227,14543,14533,7351,11418,12853,10137,14385,9617,16725,15789,14570,18486,7952,
  7755,15027,5349,7091,7531,9029,12850,7242,18592,10421,9078,15254,14035,18894,17296,9874,17036,9660,17309,19023,
  9932,4954,17828,10564,17435,7845,12573,12053,16834,5504,17493,6605,6877,9244,6234,6170,7478,7236,15535,12604,
  16641,12442,9075,16443,16752,5540,10390,11926,5291,9789,12393,12258,13042,10200,9520,11907,12438,8997,9641,8076,
  5173,9741,8817,13167,13911,11782,9150,14401,13951,6542,15199,19159,9488,14892,3586,15069,11527,6186,15143,6237,
  11317,10704,7609,18444,12860,12111,9305,7207,5549,16582,9031,9127,15474,14281,6439,19442,17840,14101,10343,6665,
  12332,10559,6241,5354,19400,13959,12168,8791,19354,18508,17103,13830,18885,17794,12539,12273,9315,7064,18880,15424,
  14087,13860,12467,6564,13218,9171,7354,18747,17621,15144,7139,4399,16529,2752,7025,18846,17687,16497,5630,14381,
  12251,17732,10569,10512,9080,11435,8706,19230,17552,13066,9829,7879,12014,7667,17661,15761,4897,13238,12382,4372,
  15518,5615,19270,7852,16424,8043,14085,12669,12409,11546,9281,5336,4556,3933,10613,9893,7089,4653,1807,18867,
  17870,11332,5276,18925,11539,14931,9463,5593,16625,15642,15430,12207,9219,4756,16709,15487,13009,3991,12416,17112,
  14286,13113,12173,17871,17652,16874,12338,18582,16680,15339,14609,17239,11842,7333,16720,15813,6530,11509,4084,15869,
  2903,12910,7578,13931,10021,6749,5091,11718,3041,2194,12419,17453,15328,11940,4409,17033,16951,13099,8141,7018,
  6783,5498,14424,15086,3981,15812,13192,11702,8184,7396,5027,16945,16899,15032,11456,10310,6713,6470,5628,15160,
  7077,18939,15570,14105,9309,7953,5301,4565,14846,14438,10408,10029,9620,9491,19408,15016,14096,9357,6348,17352,
  7358,5060,16655,13228,13006,11723,10041,5550,4780,4697,19429,19374,15389,14473,14284,12355,7643,6353,19012,16551,
  11721,9060,6792,5462,15797,14983,12045,9538,6558,16937,15539,14854,11299,7705,7545,4771,3028,2823,1880,19231,
  17065,16521,11817,10398,10037,9459,8781,6647,5003,18666,12299,9986,9838,7836,7765,7427,5536,12849,11731,7415,
  5629,16615,14356,12223,12108,7702,6952,6920,14161,6958,17768,16827,12889,9387,5574,5305,1945,18557,17202,16701,
  15801,8972,8724,7835,19082,16982,15455,15071,12266,11895,10144,7403,6838,6541,4077,18701,17279,14736,12608,9663,
  9084,3754,15014,14874,11820,10009,8717,8006,9837,5395,5251,19140,17015,15170,14155,14550,14222,12932,12819,6159,
  3671,2800,1854,18745,17244,14941,10177,3906,17359,14648,10316,7364,12966,12841,12750,12485,10473,8176,6662,6369,
  5467,19384,18585,17402,15611,14610,11680,10392,6757,4389,17050,15732,10184,9516,6761,5189,15274,7466,6728,4118,
  1929,15572,10303,6731,6328,1817,19435,18708,16895,14992,13223,12233,9877,6384,4525,17568,17371,16872,10603,6802,
  4916,1710,17850,11806,9651,7190,6854,6832,3725,19419,16870,7971,6304,3918,1997,18853,16855,12303,10548,10511,
  6865,6378,4201,19367,17650,17150,14414,13270,12671,5102,4410,17257,9855,4004,2475,17265,16629,13838,12776,11524,
  10357,9906,7800,6644,5412,5094,4739,4480,3591,2382,16919,14833,14797,14553,13092,2666,15482,14152,9864,1724,
  1542,18656,17617,16401,11863,11568,10162,10115,9492,5191,3063,2979,14615,12448,10441,9363,8876,4177,1933,1763,
  18718,14602,12275,12197,11328,8151,6898,5286,2783,2573,2189,1737,19382,17127,16875,14750,12704,11661,8883,5481,
  3038,1867,1859,15450,13909,7576,4076,3634,1546,19445,18817,15015,14613,9703,9236,6949,18952,14731,14389,13220,
  13166,12292,9645,3728,17362,13853,12506,7919,7654,7382,4582,19237,17489,9558,6221,5559,5113,4194,2318,12335,
  8881,7072,6932,6407,6158,4812,4217,2270,18926,18671,16821,16580,15275,14719,14109,13905,12471,11904,10352,8933,
  8074,7219,6982,6926,4775,3708,2121,18571,18564,17631,17427,17059,16812,13941,8894,7249,7036,6503,6214,2186,
  17563,15211,14929,14276,11966,9196,7269,7261,2338,1979,19309,18896,17790,17723,15421,14463,14312,10481,9798,9593,
  6886,6872,6444,4758,3771,2671,2628,19304,18591,17140,16547,16471,15863,15742,15448,14704,14054,13913,10656,10580,
  9197,7897,6174,4252,1694,19130,18797,17187,14657,14239,13995,12228,11761,11388,11314,9635,7970,7291,5272,4990,
  4452,1749,19426,17197,15063,14921,14633,13063,12964,12900,10570,6905,6821,3866,3051,2056,1793,19226,19221,17669,
  17213,16727,16646,15583,14848,14847,14361,14019,13917,13310,12998,12988,12757,12213,10430,9827,8137,6752,6368,4478,
  3810,2156,19421,18778,17442,15040,14234,14189,13249,12851,9027,8100,6600,5420,5285,4815,4716,4377,3619,3609,
  2828,2453,2169,19415,18744,15145,15029,14503,13837,13299,12630,11505,10493,9848,9277,8004,7111,4603,4072,3732,
  2782,1879,1651,18814,18799,18789,17904,17105,16704,15528,15440,12838,12464,11653,7262,4147,3674,2634,18954,17775,
  17054,15728,15218,14641,14528,12954,12107,11741,11577,10205,10146,8840,7102,6448,6411,4326,3912,3628,2728,2576,
  19260,18464,17369,16495,15716,13165,12236,11840,11518,8804,5058,4951,4295,4212,3661,3604,19165,19024,17505,17151,
  15135,14153,14150,13030,11830,11392,10347,9677,8704,7717,6895,6197,5203,4907,4353,3910,2833,2534,2529,2503,
  2265,2158,17765,15437,15335,14697,13950,13294,13159,10360,10061,7860,6526,6342,5374,5231,4922,4790,4069,4057,
  3961,3707,2668,17879,17842,17370,15515,14526,14010,12878,12007,9777,8053,8047,7787,6293,5256,4999,4719,4160,
  3975,3861,3603,2406,1965,1809,1536,19329,19003,17743,17380,17210,17159,14435,14099,13064,11756,10031,9978,9549,
  9373,9062,8121,7409,5414,5105,4957,3705,3645,2963,17062,15249,13295,13257,11886,11651,9753,9622,9033,9010,
  7937,7848,5194,4694,4415,3680,2987,2149,1552,17594,17351,15022,14192,14174,13080,12644,9270,7170,6743,4150,
  4108,3685,2853,2538,19294,19186,18842,16473,15095,14852,12205,11880,9994,8849,7243,6536,5037,4744,3656,3020,
  2649,2359,17429,15111,15043,13927,13012,12192,10616,10259,9770,7851,7613,7192,6724,4836,4539,4375,4100,2641,
  1672,18780,17384,16902,15630,15385,12377,9540,7529,4652,4620,2918,2254,2196,1972,1636,18763,18599,17818,17508,
  17224,15560,14241,13119,12991,12446,11563,10148,9514,9478,8809,8743,7030,6419,5035,3762,2941,2136,18726,16543,
  15522,15244,14622,14365,14245,14168,14088,13859,12751,12028,10386,9760,7618,7498,7224,6689,5204,4853,4749,4126,
  3909,3817,2753,2699,2654,2404,2246,2200,2048,1976,1614,16955,14888,13945,12586,11872,11664,11284,9670,8951,
  8913,8821,6463,4318,4220,4196,4151,3769,3717,3689,2750,2468,2005,19365,18784,17793,17382,16566,15550,13141,
  12856,11921,10738,10728,7976,7300,6473,6268,4956,4893,4808,4564,4453,4275,4267,4218,4211,4040,3970,3617,
  2305,2238,1852,1851,1761,19088,17639,17572,17003,16730,16436,16419,15464,15024,14472,14425,14391,14388,14350,13061,
  12088,12041,11883,10708,10192,9952,9509,8181,7514,5160,4408,3849,3761,2615,1896,19034,18510,17553,15596,15402,
  14734,14313,14075,13972,13115,13101,12572,9521,9145,8993,6747,6652,4976,4754,4657,4497,4378,4287,4012,3878,
  3877,3859,2796,2510,2398,2038,19321,17550,15777,11868,11550,10579,7311,6337,5418,5307,5216,4764,4404,4340,
  4206,3057,2806,2760,2612,2600,2513,1899,1735,1663,19247,19239,17534,17477,16910,16769,16416,15701,12875,12125,
  11626,10477,10367,9579,9422,9375,8981,7439,5608,4862,4805,4731,4550,4531,3738,2791,2496,2493,2391,1681,
  18832,16805,14395,14091,13993,12985,12797,10700,10536,10171,10052,9628,9594,7707,7601,7250,5506,5330,5018,4607,
  3940,3010,2463,2435,2308,2205,2110,2085,1877,1777,1756,1739,1723,1629,17802,17470,17333,17080,16606,16596,
  16395,15828,15799,15774,14303,13053,13026,11853,10123,9981,9135,7605,6397,6153,5387,5133,4672,3952,3913,3009,
  2922,2739,2408,2394,2094,1738,1656,17731,17365,16781,14645,14206,12840,12065,11967,11514,10435,10225,9275,8182,
  7698,7310,7266,7126,7043,6340,6307,5442,5213,5076,4442,4301,2393,1700,1537,18904,18470,17806,16689,15660,
  15377,15011,14072,13008,12990,12950,11296,10375,9742,9698,9659,7834,6868,6847,6347,5120,5056,5033,4373,4133,
  4039,3046,2749,2684,2571,2240,2139,1934,1919,1904,1815,1655,19417,18593,15695,15397,15083,15021,14621,12362,
  12242,11384,8131,7294,6565,6201,6162,5361,5339,5001,4692,4490,4368,4367,4349,4172,3006,2884,2595,2436,
  2410,2244,1693,1544,19048,17824,17754,17747,17711,17519,17117,17046,16989,16690,15399,14730,14590,14450,12508,12343,
  9163,7451,6989,6970,5209,4438,4305,3983,3937,3630,2764,2546,2298,1569,19427,19310,18785,18449,17388,16997,
  16548,16512,16450,15803,14897,13181,13058,12969,10578,10138,7756,7279,7010,6744,4906,4553,4419,4400,3948,3942,
  3932,3914,3602,2846,2747,2708,2403,2068,1951,19106,18649,17902,17686,17509,17152,17146,16813,16768,14491,14469,
  13923,13124,13011,12820,12679,12301,12277,11454,10242,9676,9668,9600,9573,9515,9105,8848,8805,7934,7287,6812,
  6692,5552,4595,4411,4333,3958,2990,2929,2835,2770,2537,2518,2491,2430,2309,1932,1604,1589,17839,17684,
  17663,13850,12933,12413,11787,10744,10662,10533,10521,10468,10081,9905,9174,8728,7855,7795,7001,5044,4977,4926,
  4923,4696,4200,4122,3992,3979,3950,3610,3036,2991,2914,2524,2054,1993,1864,1759,1632,1599,19266,17807,
  17588,17455,17436,16755,15697,15621,14569,12637,11977,11803,10540,10312,10279,10090,9576,8875,8806,7968,6914,6712,
  6551,6160,5423,5422,5220,5116,5023,4975,4932,4555,4545,4540,4262,4157,4137,3809,3662,3639,2983,2883,
  2795,2637,2562,2441,2333,2215,2037,1974,1667,1608,19438,19080,19025,18870,18499,17875,17554,15499,14808,14720,
  13914,12867,12046,11861,11844,11391,10101,9930,9625,9445,9324,9296,9279,9139,7703,6988,6263,6205,5208,4826,
  4741,4699,4686,4673,4534,4498,4486,4093,4037,3867,3060,3044,2704,2625,2609,2588,2380,2183,2135,2080,
  2051,1882,19269,19077,18987,17913,17899,17894,17260,17183,17086,16824,16644,15512,15479,15348,14741,14516,14515,14220,
  13040,12483,12323,11793,11758,10240,10040,10002,9406,7933,7357,6998,6698,6392,5519,5192,5061,5041,4953,4843,
  4687,4414,4185,4131,4001,3998,3955,3920,3760,3666,3065,2965,2757,2715,2707,2653,2536,2505,2504,2041,
  1592,17876,17408,17084,16942,16871,16852,16839,14564,14349,14196,13960,13863,13027,12892,12814,12465,12348,12020,11990,
  11745,10748,10436,10321,10106,9799,9778,9664,9036,8935,8833,7468,6793,6681,6561,6548,6494,6255,5510,5121,
  4635,4485,4425,4297,4280,4170,4074,4026,3857,3790,2512,2458,2262,2227,2168,2151,1938,1909,1668,1612,
  19371,18976,18900,17911,17897,17421,17311,16975,16608,15483,15148,14542,14383,14089,12906,12195,12163,10650,10445,10250,
  10233,10173,9527,9374,9081,8127,8071,7493,7129,6725,6584,6464,6256,6244,5393,5049,5030,4787,4746,4734,
  4536,4433,4351,4162,3969,3746,3692,2946,2779,2746,2658,2556,2443,2399,1985,1811,1665,19450,18886,17912,
  17469,17275,15677,15490,14753,14629,14375,13968,13072,12699,12607,11928,11458,10631,10590,10476,10393,9541,9535,9069,
  9066,8872,8163,7815,7680,7374,6848,6717,6370,6331,5277,5065,4841,4820,4675,4639,4614,4573,4487,4393,
  4324,4043,3963,3936,3928,3926,3917,3803,3047,2862,2771,2766,2702,2533,2451,2446,2330,2197,1962,1902,
  1648,19315,19125,19070,18746,17636,15790,15667,15089,14802,14795,14787,14666,13000,12947,12037,11996,11307,10635,10620,
  10572,9442,7824,6775,6545,6431,6285,5627,5533,5151,5040,5038,4804,4802,4750,4713,4526,4332,4329,4213,
  4130,3749,3593,3064,2984,2942,2777,2703,2606,2530,2457,2416,2388,2286,1930,1784,1752,1598,19167,18969,
  18741,17891,17822,17752,17106,16860,15699,15213,13135,12588,12399,12272,12204,11944,11915,11372,10340,10220,9444,9286,
  9214,8940,8874,8836,7774,7567,7363,7344,7159,7101,6806,6433,5062,5012,4880,4783,4574,4412,4253,4025,
  3934,2848,2811,2488,2487,2373,2296,2216,2190,2171,1986,1941,1559,19423,19345,19011,18597,17549,17353,17264,
  16901,16387,16386,15659,15520,15054,14205,14020,13861,12956,12927,12460,12440,12253,11846,11825,10674,10443,9653,9626,
  9552,9389,9256,8947,8723,8057,7890,7503,7258,7151,6694,6297,6246,6182,6169,6151,5112,5045,4767,4670,
  4590,4495,4488,4347,4298,3960,3050,3004,2873,2710,2626,2515,2509,2357,2348,2319,2065,2023,2019,2017,
  1607,1590,1556,19280,19091,18997,17837,17666,17185,16925,16540,15347,15323,14984,14827,14823,14752,14732,14676,14489,
  14200,14112,13973,13896,13196,13150,12804,12078,11860,11481,10617,10541,9805,9365,8976,7428,7052,6917,6599,6488,
  6266,4872,4842,4799,4450,4384,4142,4052,3032,2787,2786,2723,2587,2548,2523,2474,2173,2119,2009,2003,
  2001,1968,1959,1903,1802,1801,1750,1708,1593,1560,19420,19177,18941,18936,18866,17830,17230,16988,16908,16822,
  16487,15853,15627,15353,14913,14841,14721,14442,14400,14103,13047,12963,12813,12754,12683,9868,9693,9569,8157,8089,
  8018,7094,7080,6827,6700,6633,6573,6514,5599,5589,5031,4796,4725,4599,4428,4357,4338,4303,4243,4165,
  3792,3055,2890,2845,2521,2485,2455,2345,2217,2170,2138,2071,2018,2002,1939,1894,1578,19430,18919,18767,
  18590,17162,17108,16589,16505,14928,14810,14431,14363,14215,14171,13869,12832,12391,12184,12018,11948,11943,11939,11477,
  10291,10130,9630,7671,7335,7000,6864,5501,5484,5458,5445,5386,5300,5187,4927,4788,4769,4732,4598,4496,
  3888,3706,3042,2867,2860,2826,2804,2794,2477,2433,2378,2369,2304,2167,2145,2069,2062,2058,1952,1910,
  1857,1540,19114,19027,19000,18755,18480,17883,17851,17525,17218,17200,16602,14815,14778,14748,14662,14630,14519,14377,
  14269,14154,14132,13160,12048,11433,11368,9867,9624,9621,9361,9189,8776,7985,7636,7570,7461,7029,6765,5546,
  5508,5459,5416,5099,4992,4873,4801,4705,4557,4383,4380,4272,3938,3899,3780,3729,3014,2975,2896,2858,
  2801,2789,2692,2672,2616,2614,2525,2514,2486,2341,2332,2284,2252,2148,2142,2082,2008,1946,1768,1709,
  1679,1576,1550,19338,18881,18811,18765,18703,18594,18584,17520,17215,17018,16935,16921,16888,16775,16396,15839,15666,
  15530,14904,14700,14581,14493,14427,14212,14187,13970,13200,13111,12824,12339,12227,12089,11997,10499,10214,9198,8975,
  8719,8175,7504,6912,6829,6710,5378,5329,5028,4982,4918,4860,4849,4768,4628,4624,4507,4477,4476,4473,
  4320,4302,4114,3777,3734,3026,2948,2936,2876,2843,2814,2730,2695,2483,2364,2324,2247,2233,2211,2079,
  2076,2075,1954,1765,1570,19286,19095,19083,19031,19021,18990,18554,17248,17073,16976,16792,15698,15641,15616,15478,
  14824,14556,14251,14131,14065,14012,13195,13182,13084,13052,12939,12839,12650,11914,10419,10395,10268,10188,9971,9486,
  8924,8054,7454,6894,6790,6706,5602,5577,5431,5409,5390,5171,5022,4995,4946,4904,4797,4528,4391,4328,
  4293,4283,4176,4128,3951,3949,3804,3721,3676,2972,2955,2945,2878,2830,2734,2682,2356,2251,2231,2108,
  2096,2073,2064,1994,1917,1816,1706,1697,1683,1619,1565,19447,19103,19060,18761,18696,18509,18447,17633,17251,
  17235,16773,15814,14531,14124,14031,13311,13055,12886,12811,11714,11285,10405,10353,9922,9844,9395,9371,8945,7194,
  7024,6911,6861,6736,6556,6512,6500,6253,5432,5103,5097,4851,4640,4610,4602,4568,4523,4423,4336,4181,
  4140,3819,3715,2838,2675,2454,2419,2329,2263,2088,2007,2000,1892,1838,1803,1649,1594,1548,19404,19251,
  19201,19037,18739,18721,18673,17630,17580,17154,15050,14971,14639,14459,13969,13890,13095,12864,12574,12427,12039,11441,
  11367,10221,9928,9656,9388,9177,9088,7840,7704,7626,7508,7199,7178,7176,6678,6673,5475,5421,5283,5148,
  4701,4604,4587,4583,4462,4395,4379,4330,4144,4059,4051,4042,3897,3846,3787,3640,3019,3000,2989,2900,
  2899,2817,2774,2761,2740,2736,2602,2572,2570,2560,2551,2452,2431,2343,2339,2295,2292,2203,2181,2155,
  2118,2114,2112,2074,2032,2004,1868,1866,1804,1800,1779,1764,1760,19265,19038,18973,18915,17787,17502,17415,
  17350,17044,16892,16642,16610,15870,15565,15507,15415,14763,14725,14708,14661,14387,14238,14070,14062,13997,13925,13888,
  13094,13033,12651,12544,12216,12175,12083,11858,11292,10255,10211,9976,9669,9425,8980,7771,7700,7641,7573,7124,
  7108,6963,6844,6711,6641,6363,6329,6288,6215,5513,5452,5358,5179,5092,5057,5024,4980,4886,4868,4617,
  4558,4521,4475,4439,4292,4245,4244,4205,3767,3657,2954,2939,2813,2807,2662,2601,2498,2422,2072,2036,
  1920,1856,1828,1825,1659,1653,1635,19364,19227,19081,18963,18895,18779,18621,18516,18472,17198,16931,16900,16787,
  15849,15788,15579,15488,15184,14790,14565,14548,14485,14448,14434,14331,13174,12872,12788,12605,12494,12240,11862,11754,
  10683,10513,10507,10368,10348,9759,9682,9398,9384,9301,9242,8832,8820,8065,7923,7708,7339,6921,6690,6309,
  5363,5157,5059,4884,4823,4795,4723,4710,4707,4597,4563,4561,4443,4385,4236,4020,3988,3985,3927,3825,
  3779,3071,3040,3025,3021,2864,2849,2751,2660,2651,2638,2613,2418,2237,2180,2102,2098,2044,1953,19253,
  18663,17620,17607,17307,17004,16877,16405,15586,15292,15036,14758,14444,14347,14342,14217,14210,13952,13308,13254,12866,
  12801,12648,12616,12395,12370,12002,11972,10646,10643,10607,10588,10563,10505,10094,9891,9424,9045,8914,8846,8153,
  7816,7360,7334,7162,7031,6997,6826,6756,6745,6739,6735,6230,5503,5441,5087,5010,4961,4856,4751,4730,
  4668,4448,4421,4402,4255,4086,4030,3980,3884,3855,3756,3669,3615,2997,2960,2868,2859,2775,2659,2657,
  2617,2580,2517,2492,2459,2383,2371,2370,2301,2274,2219,2100,2063,2061,2040,2022,1942,1914,1827,1824,
  1821,1742,1740,1719,1686,1644,1643,19108,19004,18808,18790,18772,18713,17647,17462,17355,16793,16717,15867,15502,
  15429,14831,14825,14517,14311,14256,14134,14059,13075,12925,12783,12219,10718,10575,10560,10176,9557,9421,9251,9164,
  8909,8774,7977,7666,7534,7295,7256,7218,7160,6772,6660,6638,6571,6497,5368,5271,5242,5111,4989,4962,
  4948,4828,4757,4642,4519,4366,4359,4345,4309,4014,3893,3741,3654,3022,2988,2931,2902,2821,2683,2481,
  2476,2449,2445,2164,2120,2089,2015,1992,1958,1876,1845,1814,1703,1639,1574,1555,19424,19343,19287,19146,
  19090,19052,18646,18634,18485,18478,17878,17728,17603,17562,17468,17336,17289,17247,17246,17147,16887,16848,16765,15846,
  15401,15277,14856,14832,14420,14069,14026,14005,13964,13037,12780,12705,12451,12280,12202,12177,11753,10600,10474,10459,
  9933,9566,9553,9528,9252,8815,8759,8183,8138,8048,7866,7826,7715,7672,7297,7285,7118,7033,7032,6951,
  6941,6807,6785,6726,6632,6597,6528,6435,6399,6398,6296,6187,5575,5535,5509,5443,5129,5108,4832,4814,
  4793,4647,4575,4533,4465,4449,4424,4413,4307,4279,4209,4006,3840,3837,3731,3722,3693,3667,3613,3070,
  3066,2999,2928,2925,2911,2840,2810,2731,2680,2670,2597,2565,2543,2396,2387,2303,2260,2250,2209,2175,
  2087,2045,1991,1842,1841,1751,1726,1712,1640,1597,1596,19422,19180,19169,18991,18911,18821,18457,17615,17537,
  16960,16703,16569,16504,15477,15468,14829,14776,14679,14600,14563,14405,14323,14227,14172,14036,14007,13225,12941,12931,
  12771,12745,12658,12595,12554,12143,12060,12003,11910,11648,11628,11389,11376,10731,10565,10181,10059,9995,9718,9326,
  9202,8958,8056,7691,7673,7480,7099,7017,6782,6748,6720,6602,6459,6456,6379,6274,5417,5348,5039,4964,
  4789,4656,4522,4499,4455,4382,4219,4155,4149,4105,4061,4050,4027,3993,3847,3695,3691,3684,3017,3012,
  2969,2923,2832,2741,2679,2472,2469,2450,2405,2352,2331,2306,2221,2115,2053,2006,1936,1889,1718,1702,
  1677,1670,1581,1563,1561,19403,19363,19355,19352,19183,19175,19121,19104,19093,19079,18742,18722,18605,18600,17597,
};
static const uint32_t kCent_general[] = {
  0x0005070fu,0x00040758u,0x00040799u,0x0004073eu,0x00040789u,0x00030719u,0x000306aeu,0x000307cdu,0x00030606u,0x000306bcu,
  0x000306e3u,0x0003078du,0x000306c9u,0x00030743u,0x0003074bu,0x0003060au,0x000307bbu,0x0003069eu,0x000306d5u,0x00030701u,
  0x00020673u,0x00020757u,0x00020600u,0x00020711u,0x000207adu,0x00020610u,0x00020688u,0x00020664u,0x000207b4u,0x0002064eu,
  0x000207b8u,0x000207d5u,0x00050892u,0x000309abu,0x0003094eu,0x0003088du,0x0003090eu,0x000308deu,0x00030849u,0x0003088au,
  0x00030922u,0x00030808u,0x0002086cu,0x00020879u,0x00020995u,0x0002086eu,0x000208d9u,0x000209c7u,0x000209e1u,0x000209e6u,
  0x00020966u,0x00020865u,0x000209eau,0x00020937u,0x00020894u,0x000208ceu,0x00020858u,0x00020800u,0x00020898u,0x000208c6u,
  0x00020964u,0x000209a4u,0x000208beu,0x00020901u,0x00060ac0u,0x00050b57u,0x00050be1u,0x00040bd4u,0x00040b07u,0x00040af0u,
  0x00030a6au,0x00030ba3u,0x00030bf7u,0x00030a0du,0x00030adfu,0x00030bdeu,0x00030a44u,0x00030a6fu,0x00030bebu,0x00020b0cu,
  0x00020adeu,0x00020a4au,0x00020a10u,0x00020aa8u,0x00020b11u,0x00020a6cu,0x00020b93u,0x00020babu,0x00020b25u,0x00020a59u,
  0x00020bccu,0x00020a51u,0x00020b66u,0x00020b7du,0x00020a5eu,0x00020a8bu,0x00140e35u,0x00070e02u,0x00050f5du,0x00050f97u,
  0x00050ff4u,0x00050f8du,0x00040fedu,0x00040eaau,0x00040e57u,0x00040f42u,0x00030e8du,0x00030f4eu,0x00030fa4u,0x00030e07u,
  0x00030e32u,0x00030fecu,0x00030e90u,0x00030e7cu,0x00030ebbu,0x00030f1au,0x00020ee2u,0x00020e19u,0x00020e23u,0x00020e94u,
  0x00020fe8u,0x00020e5au,0x00020e2cu,0x00020f48u,0x00020e14u,0x00020e4du,0x00020f46u,0x00020e7bu,0x0006112fu,0x00061114u,
  0x000511ccu,0x00051139u,0x000411d5u,0x00041125u,0x00041016u,0x000311adu,0x00031069u,0x0003113au,0x00031180u,0x00031051u,
  0x000311e6u,0x00031062u,0x00031079u,0x0003109cu,0x00031164u,0x0002117eu,0x00021119u,0x000211fbu,0x00021033u,0x000210e6u,
  0x00021074u,0x000210c7u,0x00021101u,0x00021040u,0x0002113fu,0x0002100cu,0x00021036u,0x00021004u,0x00021117u,0x000211bbu,
  0x0010129au,0x0009135au,0x00061321u,0x0005122du,0x00051294u,0x000513e3u,0x000513a3u,0x000413c4u,0x00041259u,0x000412acu,
  0x000412a3u,0x0004138bu,0x00031334u,0x000313eeu,0x00031283u,0x000313e6u,0x000313f9u,0x000312ccu,0x000312a7u,0x00031296u,
  0x0003137eu,0x0002126cu,0x000212cfu,0x00021357u,0x000213c2u,0x0002132bu,0x000212b6u,0x0002133au,0x0002126fu,0x00021387u,
  0x0002135du,0x000213f1u,0x0018147bu,0x001515a2u,0x000a14cbu,0x000914e5u,0x00081580u,0x000815a4u,0x000814abu,0x00071435u,
  0x000715adu,0x000614eau,0x000615feu,0x000615efu,0x000514d8u,0x0005149cu,0x000515d9u,0x0005157au,0x000515fcu,0x000414b5u,
  0x000415aeu,0x00041556u,0x000415a0u,0x000415fdu,0x000414b9u,0x000415c6u,0x00041483u,0x00041513u,0x0004155bu,0x00041445u,
  0x00031524u,0x00031447u,0x000314a6u,0x00031569u,0x00141855u,0x001219d6u,0x00101878u,0x000f18cdu,0x000a181cu,0x000a19e4u,
  0x000819cdu,0x0008185au,0x0008181au,0x0007198eu,0x0007182au,0x0007185du,0x00071927u,0x00061861u,0x000619a4u,0x00051982u,
  0x00051946u,0x000418ccu,0x000418d1u,0x0004199eu,0x000419f7u,0x0004198du,0x0004180fu,0x000418e1u,0x000318b8u,0x000318f0u,
  0x000318a0u,0x000318eau,0x000319f4u,0x0003184du,0x0003180eu,0x00031907u,0x001d1a41u,0x000c1a8au,0x000a1b9au,0x00091bb3u,
  0x00081addu,0x00071a09u,0x00061b98u,0x00061be3u,0x00061b71u,0x00051bb1u,0x00051a5du,0x00051a7fu,0x00051b6au,0x00051a39u,
  0x00051ba5u,0x00041a88u,0x00041b08u,0x00041b28u,0x00041b2eu,0x00041ab6u,0x00041a06u,0x00041a65u,0x00041a69u,0x00041a48u,
  0x00031a4bu,0x00031a92u,0x00031ab0u,0x00031ac6u,0x00031ad1u,0x00031af2u,0x00031b25u,0x00031b14u,0x001c1c82u,0x00131d87u,
  0x00131db6u,0x00111cb1u,0x000e1c0bu,0x000b1cdeu,0x00091cb7u,0x00091d6bu,0x00091c4au,0x00081d36u,0x00081c44u,0x00071db9u,
  0x00071c27u,0x00061cbau,0x00061df3u,0x00051ca5u,0x00051d9au,0x00051ce4u,0x00041cbeu,0x00041ddbu,0x00041d79u,0x00041d03u,
  0x00041cf7u,0x00041cebu,0x00041cc4u,0x00041d2au,0x00031c16u,0x00031d98u,0x00031cd6u,0x00031de6u,0x00031c33u,0x00031c51u,
  0x00151e54u,0x00131f13u,0x000f1e3fu,0x000f1e40u,0x000d1e06u,0x000d1edfu,0x000c1f24u,0x000b1f88u,0x000a1effu,0x000a1f41u,
  0x00091e4bu,0x00091f10u,0x00081ea5u,0x00071f8cu,0x00061ec7u,0x00061eacu,0x00061f6bu,0x00051fcdu,0x00051ff8u,0x00041f11u,
  0x00041e19u,0x00041e55u,0x00041e9cu,0x00041e16u,0x00041e9bu,0x00041f46u,0x00041ff0u,0x00031f23u,0x00031e78u,0x00031fd7u,
  0x00031eefu,0x00031f8au,0x00172388u,0x00112370u,0x0010232cu,0x000e2226u,0x000e22ccu,0x000d22c5u,0x000d2304u,0x000b2294u,
  0x00092345u,0x00092376u,0x00082373u,0x00072325u,0x00072271u,0x000723beu,0x00072347u,0x000723a7u,0x00062257u,0x000623d3u,
  0x00062378u,0x00062202u,0x00042364u,0x0004224du,0x00042214u,0x0004230cu,0x0004237cu,0x0004220du,0x000322acu,0x000322b3u,
  0x000322b1u,0x000322e5u,0x000322beu,0x000323ecu,0x001824e9u,0x00102431u,0x000f24f9u,0x000d254cu,0x000c25a6u,0x0009240bu,
  0x00092591u,0x000925bcu,0x0008241cu,0x00082530u,0x000725a9u,0x00072510u,0x00072459u,0x00062463u,0x00052441u,0x000524f7u,
  0x00052403u,0x0004245du,0x00042513u,0x00042594u,0x0004248du,0x00042542u,0x000424f3u,0x000424abu,0x000425bfu,0x0004252cu,
  0x000325b3u,0x00032514u,0x00032493u,0x00032414u,0x000325e7u,0x000325adu,0x001b2724u,0x001426a2u,0x000f2658u,0x000e26aeu,
  0x000d2746u,0x000c2696u,0x000b2653u,0x000b2668u,0x00092799u,0x00092692u,0x000926ccu,0x0008263du,0x000827d8u,0x0007260du,
  0x00062665u,0x000526a5u,0x00052725u,0x0004272du,0x00042739u,0x00042735u,0x0004266eu,0x00042702u,0x000427a0u,0x00042719u,
  0x0004266du,0x000427c1u,0x000427c8u,0x00032695u,0x0003267fu,0x000326b2u,0x00032688u,0x00032783u,0x001429bdu,0x00112891u,
  0x000f29f6u,0x000c280cu,0x000b283eu,0x000a2951u,0x000a298fu,0x000a2821u,0x000928b5u,0x00082944u,0x00082896u,0x000729d0u,
  0x00072867u,0x0006293fu,0x00062910u,0x00062949u,0x00052975u,0x00052846u,0x000428a8u,0x0004289eu,0x0004284cu,0x000428e9u,
  0x00042898u,0x0003283fu,0x0003296bu,0x0003290fu,0x00032934u,0x00032875u,0x000328c9u,0x00032870u,0x000328f1u,0x00032954u,
  0x001c2cb7u,0x001a2db3u,0x00152d59u,0x00152dd7u,0x00142da9u,0x00102c56u,0x00102d91u,0x000d2c18u,0x000c2d25u,0x000a2d11u,
  0x00092c9au,0x00072d07u,0x00072c35u,0x00062cabu,0x00052d1au,0x00052c44u,0x00052d13u,0x00052cf5u,0x00052dc6u,0x00052db6u,
  0x00052cc0u,0x00042dcbu,0x00042dc9u,0x00042c23u,0x00042dd3u,0x00042da0u,0x00032d04u,0x00032d30u,0x00032c40u,0x00032d8du,
  0x00032c32u,0x00032c7cu,0x00152e85u,0x00132e82u,0x000b2edau,0x000b2f76u,0x000b2e2du,0x000a2e7du,0x00082f15u,0x00082e96u,
  0x00082fe2u,0x00082e83u,0x00072e06u,0x00072f4fu,0x00062f88u,0x00062ff1u,0x00062fdbu,0x00062eeeu,0x00052fafu,0x00052f8du,
  0x00052e42u,0x00052ea4u,0x00042f0du,0x00042e29u,0x00042f4cu,0x00042fbfu,0x00042e77u,0x00042feau,0x00042e2cu,0x00032fc9u,
  0x00032e1eu,0x00032e57u,0x00032fa5u,0x00032ff3u,0x00163065u,0x001531eau,0x00133139u,0x000f3075u,0x000e31f7u,0x000c3151u,
  0x000c3105u,0x000b3001u,0x000a319au,0x0008311du,0x0008313cu,0x0008309au,0x00083069u,0x00073096u,0x0006302cu,0x000630fbu,
  0x000630b3u,0x0006305eu,0x00053079u,0x0005317du,0x00053080u,0x00053032u,0x00053083u,0x00043043u,0x0004300bu,0x00043140u,
  0x000430c5u,0x000431ceu,0x0003300fu,0x0003317fu,0x000331e8u,0x000330a0u,0x000e33d2u,0x000e3363u,0x000c33eau,0x000c338au,
  0x00093235u,0x00093232u,0x000832f2u,0x0007336fu,0x0007323cu,0x000633a2u,0x0006330au,0x000633b6u,0x000532d1u,0x00053339u,
  0x0005326eu,0x0005332bu,0x00053388u,0x000432ceu,0x000433acu,0x00043231u,0x00043259u,0x00043213u,0x00043284u,0x00043229u,
  0x000432a6u,0x000333a7u,0x000333d6u,0x00033324u,0x0003336eu,0x000333a4u,0x00033264u,0x000332a4u,0x0015374cu,0x000f3725u,
  0x000c3753u,0x000c36a2u,0x000a37a3u,0x000936d3u,0x00073657u,0x0007367fu,0x000737c9u,0x00073715u,0x00063687u,0x00063606u,
  0x00063624u,0x00063707u,0x00053705u,0x000537ceu,0x0005366bu,0x00043719u,0x00043710u,0x000437ccu,0x00043751u,0x0004374bu,
  0x0004378eu,0x0003360eu,0x00033748u,0x00033655u,0x0003361du,0x00033651u,0x0003371du,0x00033675u,0x000337c4u,0x000337e8u,
  0x001238efu,0x00103962u,0x000a3921u,0x000a3914u,0x000a3960u,0x000938c5u,0x000938cfu,0x00093831u,0x000938eau,0x00073841u,
  0x0006382du,0x00053911u,0x00053858u,0x00043866u,0x000439feu,0x00043889u,0x00043814u,0x00043990u,0x000438d6u,0x00043938u,
  0x00043912u,0x0003384eu,0x000338d9u,0x000339cdu,0x000339f1u,0x00033917u,0x0003390au,0x0003399eu,0x00033915u,0x00033835u,
  0x0003398bu,0x0003397fu,0x001a3b45u,0x00193a3au,0x00153bfdu,0x00103b57u,0x000f3a3eu,0x000e3a7du,0x000b3a7cu,0x000b3a98u,
  0x00093ab3u,0x00093b96u,0x00073b5fu,0x00073a2cu,0x00073addu,0x00073b27u,0x00063b28u,0x00053a53u,0x00053bebu,0x00053be0u,
  0x00053aeeu,0x00053ab8u,0x00053b38u,0x00043aa8u,0x00043a87u,0x00043a06u,0x00043adfu,0x00043a1au,0x00043aa6u,0x00043b42u,
  0x00043a5du,0x00043baau,0x00033a90u,0x00033aa7u,0x00183d85u,0x00113d42u,0x00103da0u,0x000e3dd5u,0x000e3d1cu,0x000d3d20u,
  0x000c3cfdu,0x00093dadu,0x00083cafu,0x00073c72u,0x00063c40u,0x00063d91u,0x00063c9eu,0x00053c46u,0x00053d1au,0x00053c7fu,
  0x00053dc5u,0x00053dfdu,0x00053dc4u,0x00043cd2u,0x00043c1du,0x00043db5u,0x00043cb3u,0x00043db9u,0x00043c5fu,0x00043cfbu,
  0x00043d74u,0x00033cd4u,0x00033c7au,0x00033c5au,0x00033c3du,0x00033c58u,0x00154099u,0x000e4153u,0x000e4190u,0x000d4149u,
  0x000d41b0u,0x000b4100u,0x00094130u,0x00094155u,0x000841c2u,0x00084101u,0x0008403bu,0x00084170u,0x000740c6u,0x00064091u,
  0x00064071u,0x00064028u,0x000540f1u,0x00054145u,0x000541eau,0x00054128u,0x00054150u,0x0004410fu,0x000440a7u,0x00044089u,
  0x000440e7u,0x000441bbu,0x0004413du,0x000341ffu,0x000341e8u,0x000341e6u,0x000341d7u,0x000340f5u,0x001843c2u,0x00164248u,
  0x000b42e3u,0x000a43abu,0x000a42a0u,0x000a42d3u,0x00094390u,0x0009428cu,0x0009439du,0x000642cfu,0x000542d8u,0x00054357u,
  0x00054237u,0x00054289u,0x00054203u,0x00054231u,0x000443c8u,0x00044229u,0x000442a9u,0x00044332u,0x00044256u,0x0004437fu,
  0x00044277u,0x0004435cu,0x000443cfu,0x000443fau,0x0004429au,0x000343dbu,0x000342feu,0x00034369u,0x00034371u,0x00034217u,
  0x0011458cu,0x000d44a5u,0x000c4482u,0x000c45c1u,0x000b45b6u,0x000b4552u,0x000a45c6u,0x000845a4u,0x0008441bu,0x00084455u,
  0x000745b0u,0x00064582u,0x000644d5u,0x00064517u,0x00064544u,0x00064490u,0x000644fdu,0x000545ceu,0x000544f4u,0x000545cfu,
  0x0005442du,0x00044568u,0x000344a0u,0x000345bau,0x000344f2u,0x000344d1u,0x00034451u,0x00034413u,0x000344dfu,0x0003449bu,
  0x0003453bu,0x0003457eu,0x000f4841u,0x000e480du,0x000e4821u,0x000e49e0u,0x000d48f8u,0x000d49afu,0x000a482du,0x00094836u,
  0x000948a0u,0x000949ceu,0x0007480cu,0x0006484cu,0x000649c5u,0x000649c0u,0x0006493bu,0x0006499eu,0x000549b3u,0x000549edu,
  0x00054896u,0x000449fbu,0x000448eau,0x0004487du,0x0004490du,0x00044939u,0x00044899u,0x00034914u,0x000349a5u,0x000348e0u,
  0x0003491eu,0x00034981u,0x000348efu,0x000349eeu,0x00154a8eu,0x00114af5u,0x000e4b0cu,0x000d4b11u,0x000b4be9u,0x000a4bf4u,
  0x00094a4fu,0x00074ad7u,0x00074bf2u,0x00064bc8u,0x00064b9au,0x00064b1eu,0x00064b46u,0x00044bd0u,0x00044baeu,0x00044be5u,
  0x00044a44u,0x00044b1fu,0x00044a8au,0x00044ac4u,0x00044bb8u,0x00034bebu,0x00034bdbu,0x00034ba7u,0x00034bb6u,0x00034bf5u,
  0x00034a08u,0x00034b25u,0x00034b6du,0x00034b68u,0x00034abau,0x00034be2u,
};
static const int kHotN_general = 3500;
static const int kCentN_general = 896;
struct HotDomainTable { const char* name; const uint16_t* hot; int hot_n; const uint32_t* centroid; int centroid_n; };
static const HotDomainTable kHotDomains[] = {
  {"essay", kHot_essay, kHotN_essay, kCent_essay, kCentN_essay},
  {"prose", kHot_prose, kHotN_prose, kCent_prose, kCentN_prose},
  {"codeedit", kHot_codeedit, kHotN_codeedit, kCent_codeedit, kCentN_codeedit},
  {"general", kHot_general, kHotN_general, kCent_general, kCentN_general},
};
static const int kHotDomainCount = int(sizeof(kHotDomains)/sizeof(kHotDomains[0]));

// ---------------------------------------------------------------------------
// G0 target CUDA-graph infrastructure: device step params, pinned service
// mailbox (router/miss doorbell handshake) and dynamic position kernels.
// ---------------------------------------------------------------------------
struct M5StepParams {
    int base_pos;
    int nctx_max;
    int seq;
    int pad;
};

// Per-layer shared mailbox (host service loop serializes layers).
struct M5MoeService {
    float glog[8 * 512];
    float latent[8 * 768];
    int32_t topk_ids[8 * 10];
    float topk_wts[8 * 10];
    int32_t miss_count;
    int32_t miss_e[80];
    int32_t miss_tok[80];
    float miss_w[80];
    int32_t miss_a[80];
    float miss_result[8 * 768];
    int32_t router_seq;
    int32_t topk_done;
    int32_t miss_ready;
    int32_t miss_done;
    int32_t timeout;
    int32_t out_argmax[8];
    float out_hidden[8 * 3072];
    int32_t out_seq;
    int32_t pad[3];
    int64_t prep_cycles;  // optional diagnostic: group-kernel cycles
    int64_t k1_cycles[8];
    int64_t cyc_slots, cyc_build, cyc_fence;
};

struct G0MoeScratch {
    fast::MoeArg up[3];
    fast::MoeArg dn[3];
    int32_t work_ctr[6];
    int32_t hit_n;
    int16_t hit_tok[80];
    int32_t rt_ids[80];
    float rt_wts[80];
};

__global__ void g0_copy_params_kernel(M5StepParams* __restrict__ dst,
                                      const M5StepParams* __restrict__ src) {
    if (threadIdx.x != 0) return;
    dst->base_pos = *reinterpret_cast<const volatile int*>(&src->base_pos);
    dst->nctx_max = *reinterpret_cast<const volatile int*>(&src->nctx_max);
    dst->seq = *reinterpret_cast<const volatile int*>(&src->seq);
    dst->pad = *reinterpret_cast<const volatile int*>(&src->pad);
    __threadfence();
}

// BF16 embedding rows from mapped-pinned host memory -> residual streams.
__global__ void __launch_bounds__(256) g0_emb_map_kernel(
    const uint16_t* __restrict__ emb_bf16, float* __restrict__ streams, int M) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * 3 * kH) return;
    const int t = i / (3 * kH);
    const int j = i - t * (3 * kH);
    const uint32_t bits = uint32_t(emb_bf16[size_t(t) * kH + (j % kH)]) << 16;
    streams[i] = __uint_as_float(bits);
}

__global__ void __launch_bounds__(256) g0_kv_append_kernel(
    float* __restrict__ kv, const M5StepParams* __restrict__ tp, int tok_off,
    const float* __restrict__ k, const float* __restrict__ v) {
    const int d = threadIdx.x;
    if (d >= kHeadDim) return;
    const size_t pos = size_t(tp->base_pos + tok_off);
    float* dst = kv + pos * kKVDim;
    dst[d] = k[d];
    dst[kHeadDim + d] = v[d];
}

__global__ void __launch_bounds__(256) g0_kv_append_half_kernel(
    __half* __restrict__ kv, const M5StepParams* __restrict__ tp, int tok_off,
    const float* __restrict__ k, const float* __restrict__ v) {
    const int d = threadIdx.x;
    if (d >= kHeadDim) return;
    const size_t pos = size_t(tp->base_pos + tok_off);
    __half* dst = kv + pos * kKVDim;
    dst[d] = __float2half_rn(k[d]);
    dst[kHeadDim + d] = __float2half_rn(v[d]);
}

// LayerNorm batch write into the float indexer cache at dynamic positions.
__global__ void __launch_bounds__(256) g0_layernorm_idx_kernel(
    const float* __restrict__ x_b, const float* __restrict__ w,
    const float* __restrict__ b, int M, int N, float eps,
    float* __restrict__ ic_base, const M5StepParams* __restrict__ tp) {
    const int t = blockIdx.x;
    if (t >= M) return;
    __shared__ float sx[kH];
    __shared__ double shd[8];
    const int tid = threadIdx.x;
    const float* x = x_b + size_t(t) * N;
    float* y = ic_base + size_t(tp->base_pos + t) * kIdxDim;
    double sum = 0.0;
    for (int i = tid; i < N; i += 256) {
        const float v = x[i];
        sx[i] = v;
        sum += double(v);
    }
    const double total = block_sum_d(sum, shd);
    const double mean = total / double(N);
    __syncthreads();
    double var = 0.0;
    for (int i = tid; i < N; i += 256) {
        const double d = double(sx[i]) - mean;
        var += d * d;
    }
    const double vtot = block_sum_d(var, shd);
    const float inv = 1.0f / sqrtf(float(vtot / double(N)) + eps);
    const float meanf = float(mean);
    for (int i = tid; i < N; i += 256) y[i] = (sx[i] - meanf) * inv * w[i] + b[i];
}

// Indexer scores (matched to fast::attn::idx_score_batch_kernel<MROWS>).
template <int MROWS>
__global__ void __launch_bounds__(256) g0_idx_score_kernel(
    const float* __restrict__ idx_cache, const float* __restrict__ qi,
    const float* __restrict__ iw, float* __restrict__ scores,
    const M5StepParams* __restrict__ tp) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int wg = blockIdx.x * 8 + warp;
    const int wstride = gridDim.x * 8;
    const int n = tp->base_pos + MROWS;
    if (n <= kIdxTopK) return;
    float4 qv[MROWS][kIdxHeads];
#pragma unroll
    for (int t = 0; t < MROWS; ++t)
#pragma unroll
        for (int h = 0; h < kIdxHeads; ++h)
            qv[t][h] = *reinterpret_cast<const float4*>(
                qi + (int64_t(t) * kIdxHeads + h) * kIdxDim + lane * 4);
    float iwv[MROWS][kIdxHeads];
#pragma unroll
    for (int t = 0; t < MROWS; ++t)
#pragma unroll
        for (int h = 0; h < kIdxHeads; ++h) iwv[t][h] = iw[t * kIdxHeads + h];
    for (int j = wg; j < n; j += wstride) {
        const float4 k4 = *reinterpret_cast<const float4*>(
            idx_cache + size_t(j) * kIdxDim + lane * 4);
#pragma unroll
        for (int t = 0; t < MROWS; ++t) {
            float s[kIdxHeads];
#pragma unroll
            for (int h = 0; h < kIdxHeads; ++h) {
                float a = 0.f;
                a = fmaf(qv[t][h].x, k4.x, a);
                a = fmaf(qv[t][h].y, k4.y, a);
                a = fmaf(qv[t][h].z, k4.z, a);
                a = fmaf(qv[t][h].w, k4.w, a);
                s[h] = warp_sum_f(a);
            }
            if (lane == 0) {
                float sc = 0.f;
#pragma unroll
                for (int h = 0; h < kIdxHeads; ++h)
                    if (s[h] > 0.f) sc += iwv[t][h] * s[h];
                scores[size_t(t) * size_t(n) + j] = sc;
            }
        }
    }
}

__device__ __forceinline__ uint64_t g0_topk_key(float f, int idx) {
    uint32_t b = __float_as_uint(f);
    if ((b & 0x7fffffffu) == 0) b = 0u;
    const uint32_t k = b ^ ((b & 0x80000000u) ? 0xffffffffu : 0x80000000u);
    return (uint64_t(k) << 32) | uint64_t(0xffffffffu - uint32_t(idx));
}

// Short-context single-block-per-row top-k with dynamic base_pos.
__global__ void __launch_bounds__(256) g0_topk_single_m_kernel(
    const float* __restrict__ scores, int k, int32_t* __restrict__ out_b,
    int Mrows, const M5StepParams* __restrict__ tp) {
    extern __shared__ int32_t smem_s[];
    uint32_t* hist = reinterpret_cast<uint32_t*>(smem_s);
    int32_t* sh_idx = smem_s + 256;
    __shared__ uint32_t sel_count;
    __shared__ uint64_t sh_prefix, sh_remaining;
    const int t = blockIdx.x;
    if (t >= Mrows) return;
    const int base = tp->base_pos;
    const int n0 = base + 1;
    const int stride_n = base + Mrows;
    const int n = n0 + t;
    if (n <= k) return;
    const float* sc = scores + size_t(t) * size_t(stride_n);
    int32_t* out = out_b + size_t(t) * size_t(k);
    const int tid = threadIdx.x;
    if (tid == 0) { sh_prefix = 0; sh_remaining = uint64_t(k); }
    __syncthreads();
    for (int shift = 56; shift >= 0; shift -= 8) {
        if (tid < 256) hist[tid] = 0;
        __syncthreads();
        const uint64_t prefix = sh_prefix;
        for (int j = tid; j < n; j += blockDim.x) {
            const uint64_t key = g0_topk_key(sc[j], j);
            const bool match =
                (shift == 56) || ((key >> (shift + 8)) == (prefix >> (shift + 8)));
            if (match) atomicAdd(&hist[uint32_t((key >> shift) & 0xFFu)], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            uint64_t cum = 0;
            const uint64_t remaining = sh_remaining;
            for (int b = 255; b >= 0; --b) {
                const uint64_t c = hist[b];
                if (cum + c >= remaining) {
                    sh_prefix = prefix | (uint64_t(b) << shift);
                    sh_remaining = remaining - cum;
                    break;
                }
                cum += c;
            }
        }
        __syncthreads();
    }
    const uint64_t cut_key = sh_prefix;
    if (tid == 0) sel_count = 0;
    __syncthreads();
    for (int j = tid; j < n; j += blockDim.x) {
        const uint64_t key = g0_topk_key(sc[j], j);
        if (key >= cut_key) {
            const uint32_t pos = atomicAdd(&sel_count, 1u);
            out[pos] = j;
        }
    }
    __syncthreads();
    for (int i = tid; i < k; i += blockDim.x) sh_idx[i] = out[i];
    __syncthreads();
    for (int size = 2; size <= k; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < k; i += blockDim.x) {
                const int ixj = i ^ stride;
                if (ixj > i) {
                    const bool asc = ((i & size) == 0);
                    const int a = sh_idx[i], b = sh_idx[ixj];
                    if ((a > b) == asc) { sh_idx[i] = b; sh_idx[ixj] = a; }
                }
            }
            __syncthreads();
        }
    }
    for (int i = tid; i < k; i += blockDim.x) out[i] = sh_idx[i];
}

// Long-context multi-block exact radix top-k with dynamic base_pos.
__global__ void __launch_bounds__(256) g0_topk_hist_m_dyn_kernel(
    const float* __restrict__ scores, int Mrows, int shift,
    fast::attn::TopkWorkspace* __restrict__ ws, const M5StepParams* __restrict__ tp) {
    const int t = blockIdx.y;
    if (t >= Mrows) return;
    const int base = tp->base_pos;
    const int n = base + 1 + t;
    const int stride_n = base + Mrows;
    __shared__ uint32_t sh[256];
    const int tid = threadIdx.x;
    sh[tid] = 0;
    __syncthreads();
    const uint64_t prefix = ws[t].state[0];
    const float* sc = scores + size_t(t) * size_t(stride_n);
    for (int j = blockIdx.x * 256 + tid; j < n; j += gridDim.x * 256) {
        const uint64_t key = g0_topk_key(sc[j], j);
        const bool match =
            (shift == 56) || ((key >> (shift + 8)) == (prefix >> (shift + 8)));
        if (match) atomicAdd(&sh[uint32_t((key >> shift) & 0xFFu)], 1u);
    }
    __syncthreads();
    if (sh[tid]) atomicAdd(&ws[t].hist[tid], sh[tid]);
}

__global__ void __launch_bounds__(256) g0_topk_compact_m_dyn_kernel(
    const float* __restrict__ scores, int Mrows,
    const fast::attn::TopkWorkspace* __restrict__ ws,
    int32_t* __restrict__ out_b, int k, const M5StepParams* __restrict__ tp) {
    const int t = blockIdx.y;
    if (t >= Mrows) return;
    const int base = tp->base_pos;
    const int n = base + 1 + t;
    const int stride_n = base + Mrows;
    const uint64_t cut = ws[t].state[0];
    const float* sc = scores + size_t(t) * size_t(stride_n);
    int32_t* out = out_b + size_t(t) * size_t(k);
    for (int j = blockIdx.x * 256 + threadIdx.x; j < n; j += gridDim.x * 256) {
        const uint64_t key = g0_topk_key(sc[j], j);
        if (key >= cut) {
            const uint32_t pos = atomicAdd(const_cast<uint32_t*>(&ws[t].count), 1u);
            out[pos] = j;
        }
    }
}

// Attention split kernels with per-token dynamic nctx / selection mode.
__global__ void __launch_bounds__(32) g0_attn_split_dyn_kernel(
    const float* __restrict__ kv, const int32_t* __restrict__ sel,
    const float* __restrict__ q, float* __restrict__ part, int S,
    const M5StepParams* __restrict__ tp, int tok_off) {
    const int h = blockIdx.x / S;
    const int s = blockIdx.x % S;
    const int lane = threadIdx.x;
    const int nctx_t = tp->base_pos + tok_off + 1;
    const bool use_sel = nctx_t > kIdxTopK;
    const int nsel = use_sel ? kIdxTopK : nctx_t;
    const int chunk = (nsel + S - 1) / S;
    const int j0 = s * chunk;
    const int j1 = min(nsel, j0 + chunk);
    const int d0 = lane * 8;
    float qv[8];
    const float* qh = q + h * kHeadDim;
#pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = qh[d0 + i];
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.f;
    float m = -1e30f;
    float l = 0.f;
    constexpr float scale = 1.0f / 16.0f;
    for (int jj = j0; jj < j1; ++jj) {
        const int key = use_sel ? sel[jj] : jj;
        const float* kp = kv + size_t(key) * kKVDim;
        const float* vp = kp + kHeadDim;
        float dot = qv[0] * kp[d0 + 0] + qv[1] * kp[d0 + 1] +
                    qv[2] * kp[d0 + 2] + qv[3] * kp[d0 + 3] +
                    qv[4] * kp[d0 + 4] + qv[5] * kp[d0 + 5] +
                    qv[6] * kp[d0 + 6] + qv[7] * kp[d0 + 7];
        dot = warp_sum_f(dot);
        const float score = dot * scale;
        const float new_m = fmaxf(m, score);
        const float corr = expf(m - new_m);
        const float w = expf(score - new_m);
        l = l * corr + w;
        m = new_m;
        acc[0] = acc[0] * corr + w * vp[d0 + 0];
        acc[1] = acc[1] * corr + w * vp[d0 + 1];
        acc[2] = acc[2] * corr + w * vp[d0 + 2];
        acc[3] = acc[3] * corr + w * vp[d0 + 3];
        acc[4] = acc[4] * corr + w * vp[d0 + 4];
        acc[5] = acc[5] * corr + w * vp[d0 + 5];
        acc[6] = acc[6] * corr + w * vp[d0 + 6];
        acc[7] = acc[7] * corr + w * vp[d0 + 7];
    }
    float* pout = part + (size_t(h) * S + s) * kAttnPartStride;
#pragma unroll
    for (int i = 0; i < 8; ++i) pout[d0 + i] = acc[i];
    if (lane == 0) {
        pout[kHeadDim] = m;
        pout[kHeadDim + 1] = l;
    }
}

__global__ void __launch_bounds__(32) g0_attn_split_half_dyn_kernel(
    const __half* __restrict__ kv, const int32_t* __restrict__ sel,
    const float* __restrict__ q, float* __restrict__ part, int S,
    const M5StepParams* __restrict__ tp, int tok_off) {
    const int h = blockIdx.x / S;
    const int s = blockIdx.x % S;
    const int lane = threadIdx.x;
    const int nctx_t = tp->base_pos + tok_off + 1;
    const bool use_sel = nctx_t > kIdxTopK;
    const int nsel = use_sel ? kIdxTopK : nctx_t;
    const int chunk = (nsel + S - 1) / S;
    const int j0 = s * chunk;
    const int j1 = min(nsel, j0 + chunk);
    const int d0 = lane * 8;
    float qv[8];
    const float* qh = q + h * kHeadDim;
#pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = qh[d0 + i];
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.f;
    float m = -1e30f;
    float l = 0.f;
    constexpr float scale = 1.0f / 16.0f;
    for (int jj = j0; jj < j1; ++jj) {
        const int key = use_sel ? sel[jj] : jj;
        const __half* kp = kv + size_t(key) * kKVDim;
        const __half2* kh = reinterpret_cast<const __half2*>(kp + d0);
        const float2 k0 = __half22float2(kh[0]);
        const float2 k1 = __half22float2(kh[1]);
        const float2 k2 = __half22float2(kh[2]);
        const float2 k3 = __half22float2(kh[3]);
        float dot = qv[0] * k0.x + qv[1] * k0.y + qv[2] * k1.x + qv[3] * k1.y +
                    qv[4] * k2.x + qv[5] * k2.y + qv[6] * k3.x + qv[7] * k3.y;
        dot = warp_sum_f(dot);
        const float score = dot * scale;
        const float new_m = fmaxf(m, score);
        const float corr = expf(m - new_m);
        const float w = expf(score - new_m);
        l = l * corr + w;
        m = new_m;
        const __half* vp = kp + kHeadDim;
        const __half2* vh = reinterpret_cast<const __half2*>(vp + d0);
        const float2 v0 = __half22float2(vh[0]);
        const float2 v1 = __half22float2(vh[1]);
        const float2 v2 = __half22float2(vh[2]);
        const float2 v3 = __half22float2(vh[3]);
        acc[0] = acc[0] * corr + w * v0.x;
        acc[1] = acc[1] * corr + w * v0.y;
        acc[2] = acc[2] * corr + w * v1.x;
        acc[3] = acc[3] * corr + w * v1.y;
        acc[4] = acc[4] * corr + w * v2.x;
        acc[5] = acc[5] * corr + w * v2.y;
        acc[6] = acc[6] * corr + w * v3.x;
        acc[7] = acc[7] * corr + w * v3.y;
    }
    float* pout = part + (size_t(h) * S + s) * kAttnPartStride;
#pragma unroll
    for (int i = 0; i < 8; ++i) pout[d0 + i] = acc[i];
    if (lane == 0) {
        pout[kHeadDim] = m;
        pout[kHeadDim + 1] = l;
    }
}

__global__ void __launch_bounds__(256) g0_publish_out_kernel(
    const float* __restrict__ hidden, const int32_t* __restrict__ argmax,
    M5MoeService* __restrict__ svc, const M5StepParams* __restrict__ tp, int M) {
    const int tid = threadIdx.x;
    const int n = M * kH;
    volatile float* vh = svc->out_hidden;
    volatile int32_t* va = svc->out_argmax;
    for (int i = tid; i < n; i += blockDim.x) vh[i] = hidden[i];
    for (int i = tid; i < M; i += blockDim.x) va[i] = argmax[i];
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        *reinterpret_cast<volatile int*>(&svc->out_seq) = tp->seq;
    }
}

__device__ __forceinline__ bool g0_spin_flag(const volatile int* flag, int tag,
                                             long long limit_cycles) {
    // Low-contention system-memory doorbell poll: the previous loop issues
    // 1024 back-to-back PCIe reads of pinned host memory per ~128 ns sleep,
    // which saturated the PCIe/DRAM path during host CPU-miss compute and
    // cost ~2-5% per verify round. Sleep between every poll instead (wake
    // latency sub-microsecond, negligible vs a layer's GPU work).
    const long long t0 = clock64();
    long long it = 0;
    for (;;) {
        if (*flag == tag) return true;
        ++it;
        __nanosleep(it < 64 ? 64u : 512u);
        if ((it & 0xFF) == 0 && clock64() - t0 > limit_cycles) return false;
    }
}

// Exact glibc 2.39 expf port (double rounding) for bit-identical host router
// top-k selection + sigmoid weights on the GPU.
__device__ __constant__ uint64_t kG0ExpTab[32] = {
    0x3ff0000000000000ull, 0x3fefd9b0d3158574ull, 0x3fefb5586cf9890full,
    0x3fef9301d0125b51ull, 0x3fef72b83c7d517bull, 0x3fef54873168b9aaull,
    0x3fef387a6e756238ull, 0x3fef1e9df51fdee1ull, 0x3fef06fe0a31b715ull,
    0x3feef1a7373aa9cbull, 0x3feedea64c123422ull, 0x3feece086061892dull,
    0x3feebfdad5362a27ull, 0x3feeb42b569d4f82ull, 0x3feeab07dd485429ull,
    0x3feea47eb03a5585ull, 0x3feea09e667f3bcdull, 0x3fee9f75e8ec5f74ull,
    0x3feea11473eb0187ull, 0x3feea589994cce13ull, 0x3feeace5422aa0dbull,
    0x3feeb737b0cdc5e5ull, 0x3feec49182a3f090ull, 0x3feed503b23e255dull,
    0x3feee89f995ad3adull, 0x3feeff76f2fb5e47ull, 0x3fef199bdd85529cull,
    0x3fef3720dcef9069ull, 0x3fef5818dcfba487ull, 0x3fef7c97337b9b5full,
    0x3fefa4afa2a490daull, 0x3fefd0765b6e4540ull,
};
__device__ __forceinline__ float g0_expf_glibc(float x) {
    const double InvLn2N = 0x1.71547652b82fep+5;
    const double SHIFT = 0x1.8p+52;
    const double C0 = 0x1.c6af84b912394p-20;
    const double C1 = 0x1.ebfce50fac4f3p-13;
    const double C2 = 0x1.62e42ff0c52d6p-6;
    const uint32_t ix = __float_as_uint(x);
    const uint32_t abstop = (ix >> 20) & 0x7ffu;
    if (abstop >= (__float_as_uint(88.0f) >> 20)) {
        if (ix == __float_as_uint(-CUDART_INF_F)) return 0.0f;
        if (abstop >= (__float_as_uint(CUDART_INF_F) >> 20)) return x + x;
        if (x > 0x1.62e42ep6f) return CUDART_INF_F;
        if (x < -0x1.9fe368p6f) return 0.0f;
    }
    const double xd = (double)x;
    const double z = __dmul_rn(InvLn2N, xd);
    double kd = __dadd_rn(z, SHIFT);
    const uint64_t ki = __double_as_longlong(kd);
    kd = __dsub_rn(kd, SHIFT);
    const double r = __dsub_rn(z, kd);
    const uint64_t t = kG0ExpTab[ki & 31u] + (ki << 47);
    const double s = __longlong_as_double(t);
    const double zc = __dadd_rn(__dmul_rn(C0, r), C1);
    const double r2 = __dmul_rn(r, r);
    double y = __dadd_rn(__dmul_rn(C2, r), 1.0);
    y = __dadd_rn(__dmul_rn(zc, r2), y);
    y = __dmul_rn(y, s);
    return (float)y;
}
__device__ __forceinline__ float g0_sigmoid_dev(float x) {
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, g0_expf_glibc(-x)));
}

// Device-side MoE prep, split into two graph nodes and parallelized:
//  1) g0_router_topk_kernel: one 512-thread block PER TOKEN ROW (grid=M).
//     Computes the exact glibc-expf sigmoid + top-10 (host-identical tie-break
//     and weights), publishes route ids/weights + latent rows to mapped host
//     memory, and stores terse route arrays in device scratch for node 2.
//  2) g0_moe_group_kernel: 128-thread block compacts hit/miss lists with warp
//     ballots and builds a flat per-assignment MoeArg (cnt=1) in parallel.
//     Grouping was removed on the graph path: duplicated experts across MTP
//     verify rows are few, while the old single-thread group build contended
//     with mixer warps on the same SM and measured ~43 us/layer.
__global__ void __launch_bounds__(512) g0_router_topk_kernel(
    M5MoeService* __restrict__ svc, int il, int M,
    const float* __restrict__ glog, const float* __restrict__ bias,
    const float* __restrict__ latent, float routed_scale,
    G0MoeScratch* __restrict__ sc) {
    (void)il;
    const int t = int(blockIdx.x);
    if (t >= M) return;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float s_sval[512];
    __shared__ float s_ssig[512];
    __shared__ float s_sv[16];
    __shared__ int s_si[16];
    __shared__ int s_chosen[10];
    __shared__ float s_wout[10];
    const float* gl = glog + size_t(t) * kExperts;
    const long long k1_t0 = (tid == 0) ? clock64() : 0;
    const float sig = g0_sigmoid_dev(gl[tid]);
    s_ssig[tid] = sig;
    s_sval[tid] = __fadd_rn(sig, bias[tid]);
    __syncthreads();
    for (int k = 0; k < kTopK; ++k) {
        float bv = s_sval[tid];
        int bi = tid;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_sv[warp] = bv; s_si[warp] = bi; }
        __syncthreads();
        if (tid == 0) {
            float best = s_sv[0];
            int bidx = s_si[0];
            for (int w = 1; w < 16; ++w) {
                if (s_sv[w] > best || (s_sv[w] == best && s_si[w] < bidx)) {
                    best = s_sv[w];
                    bidx = s_si[w];
                }
            }
            s_chosen[k] = bidx;
            s_sval[bidx] = -CUDART_INF_F;
        }
        __syncthreads();
    }
    if (tid == 0) {
        float wsum = 0.f;
        float ws[kTopK];
        for (int k = 0; k < kTopK; ++k) {
            ws[k] = s_ssig[s_chosen[k]];
            wsum += ws[k];
        }
        if (wsum < 6.103515625e-5f) wsum = 6.103515625e-5f;
        for (int k = 0; k < kTopK; ++k)
            s_wout[k] = __fmul_rn(__fdiv_rn(ws[k], wsum), routed_scale);
    }
    __syncthreads();
    if (tid < 32) {
        volatile float* vl = svc->latent + size_t(t) * kLatent;
        const float* ld = latent + size_t(t) * kLatent;
        for (int i = tid; i < kLatent; i += 32) vl[i] = ld[i];
        if (tid < kTopK) {
            const int k = tid;
            const int e = s_chosen[k];
            const float w = s_wout[k];
            *reinterpret_cast<volatile int32_t*>(&svc->topk_ids[t * kTopK + k]) = e;
            *reinterpret_cast<volatile float*>(&svc->topk_wts[t * kTopK + k]) = w;
            sc->rt_ids[t * kTopK + k] = e;
            sc->rt_wts[t * kTopK + k] = w;
        }
        __threadfence_system();
        if (tid == 0) svc->k1_cycles[t] = clock64() - k1_t0;
    }
}

__global__ void __launch_bounds__(128) g0_moe_group_kernel(
    M5MoeService* __restrict__ svc, const M5StepParams* __restrict__ tp, int il,
    int M, const int16_t* __restrict__ d_slot_of, const uint8_t* __restrict__ pool,
    const uint64_t* __restrict__ d_slot_off, uint64_t slot_bytes, uint64_t up_b,
    uint64_t down_b, uint64_t up_rb, uint64_t down_rb,
    G0MoeScratch* __restrict__ sc) {
    (void)slot_bytes;
    const int tid = int(threadIdx.x);
    const long long prep_t0 = (tid == 0) ? clock64() : 0;
    const int tag = (tp->seq << 6) | (il & 63);
    const int A = M * kTopK;
    __shared__ int32_t s_ids[80];
    __shared__ float s_wts[80];
    __shared__ int32_t s_slot[80];
    __shared__ uint8_t* ab_up[80];
    __shared__ uint8_t* ab_down[80];
    __shared__ int16_t ab_tok[80];
    __shared__ float ab_w[80];
    __shared__ int32_t miss_e[80];
    __shared__ int32_t miss_tok[80];
    __shared__ float miss_w[80];
    __shared__ int32_t miss_a[80];
    __shared__ const uint8_t* mu_ptr[80];
    __shared__ int mu_cnt[80];
    __shared__ int gid[80];
    __shared__ int mu_off[80];
    __shared__ int cur[80];
    __shared__ int16_t m_tok[80];
    __shared__ int16_t m_dst[80];
    __shared__ float m_wmem[80];
    __shared__ const uint8_t* md_ptr[80];
    __shared__ int16_t hit_tok[80];
    for (int a = tid; a < A; a += 128) {
        const int e = sc->rt_ids[a];
        s_ids[a] = e;
        s_wts[a] = sc->rt_wts[a];
        s_slot[a] = int32_t(d_slot_of[il * kExperts + e]);
    }
    __syncthreads();
    if (tid != 0) return;
    int nh = 0, nm = 0;
    for (int a = 0; a < A; ++a) {
        const int slot = s_slot[a];
        if (slot >= 0) {
            uint8_t* up_ptr = const_cast<uint8_t*>(pool) + size_t(d_slot_off[slot]);
            ab_up[nh] = up_ptr;
            ab_down[nh] = up_ptr + up_b;
            ab_tok[nh] = int16_t(a / kTopK);
            ab_w[nh] = s_wts[a];
            ++nh;
        } else {
            miss_e[nm] = s_ids[a];
            miss_tok[nm] = a / kTopK;
            miss_w[nm] = s_wts[a];
            miss_a[nm] = a;
            ++nm;
        }
    }
    if (nm > 0) {
        volatile int32_t* ve = svc->miss_e;
        volatile int32_t* vt = svc->miss_tok;
        volatile float* vw = svc->miss_w;
        volatile int32_t* vam = svc->miss_a;
        for (int i = 0; i < nm; ++i) {
            ve[i] = miss_e[i];
            vt[i] = miss_tok[i];
            vw[i] = miss_w[i];
            vam[i] = miss_a[i];
        }
    }
    *reinterpret_cast<volatile int32_t*>(&svc->miss_count) = nm;
    // Build host-identical groups (first-seen order, cap 4 members/group).
    int mu_ng = 0;
    for (int a = 0; a < nh; ++a) {
        int g = -1;
        for (int q = 0; q < mu_ng; ++q)
            if (mu_ptr[q] == ab_up[a] && mu_cnt[q] < 4) { g = q; break; }
        if (g < 0) {
            g = mu_ng++;
            mu_ptr[g] = ab_up[a];
            mu_cnt[g] = 0;
        }
        gid[a] = g;
        ++mu_cnt[g];
    }
    int members = 0;
    for (int g = 0; g < mu_ng; ++g) {
        mu_off[g] = members;
        cur[g] = members;
        members += mu_cnt[g];
    }
    for (int a = 0; a < nh; ++a) {
        const int m = cur[gid[a]]++;
        m_tok[m] = ab_tok[a];
        m_dst[m] = int16_t(a);
        m_wmem[m] = ab_w[a];
    }
    for (int g = 0; g < mu_ng; ++g) md_ptr[g] = ab_down[m_dst[mu_off[g]]];
    for (int a = 0; a < nh; ++a) hit_tok[a] = ab_tok[a];
    for (int side = 0; side < 2; ++side) {
        for (int cc = 0; cc < 3; ++cc) {
            fast::MoeArg* dst = side == 0 ? &sc->up[cc] : &sc->dn[cc];
            const uint8_t* const* ptabs = side == 0 ? mu_ptr : md_ptr;
            dst->K = side == 0 ? kLatent : kExpertHidden;
            dst->N = side == 0 ? kExpertHidden : kLatent;
            dst->rb = side == 0 ? up_rb : down_rb;
            int ng = 0, mem = 0;
            for (int g = 0; g < mu_ng; ++g) {
                const int cnt = mu_cnt[g];
                const bool take = (cc == 0) ? (cnt == 1)
                                            : (cc == 1 ? (cnt == 2) : (cnt >= 3 && cnt <= 4));
                if (!take) continue;
                const int d = ng++;
                dst->ptr[d] = ptabs[g];
                dst->off[d] = mem;
                dst->cnt[d] = cnt;
                for (int i = 0; i < cnt; ++i) {
                    const int src = mu_off[g] + i;
                    dst->tok[mem] = m_tok[src];
                    dst->dst[mem] = m_dst[src];
                    dst->wmem[mem] = m_wmem[src];
                    ++mem;
                }
            }
            dst->ngroups = ng;
        }
    }
    sc->hit_n = nh;
    for (int a = 0; a < nh; ++a) sc->hit_tok[a] = hit_tok[a];
    for (int i = 0; i < 6; ++i) sc->work_ctr[i] = 0;
    __threadfence();
    __threadfence_system();
    const long long prep_t_fence = clock64();
    svc->prep_cycles = prep_t_fence - prep_t0;
    *reinterpret_cast<volatile int*>(&svc->miss_ready) = tag;
}

// Reduce: waits for host miss completion, then out = miss_result + hit sums
// in host-identical order (single block -> only 1 SM busy while spinning).
__global__ void __launch_bounds__(256) g0_moe_reduce_kernel(
    const float* __restrict__ edown, const G0MoeScratch* __restrict__ sc,
    M5MoeService* __restrict__ svc, const M5StepParams* __restrict__ tp, int il,
    int M, float* __restrict__ out) {
    const int tag = (tp->seq << 6) | (il & 63);
    __shared__ int ok;
    if (threadIdx.x == 0) {
        ok = g0_spin_flag(reinterpret_cast<const volatile int*>(&svc->miss_done), tag,
                          40000000000ll)
                 ? 1
                 : 0;
        if (!ok) *reinterpret_cast<volatile int*>(&svc->timeout) = tag;
    }
    __syncthreads();
    if (!ok) return;
    const int hit_n = sc->hit_n;
    const int total = M * kLatent;
    for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
        const int t = idx / kLatent;
        const int i = idx - t * kLatent;
        float s = *reinterpret_cast<const volatile float*>(
            &svc->miss_result[size_t(t) * kLatent + i]);
        for (int a = 0; a < hit_n; ++a) {
            if (int(sc->hit_tok[a]) == t)
                s += edown[size_t(a) * kLatent + i];
        }
        out[idx] = s;
    }
}

// Wave 6B B4a: 4-stage cp.async bulk copy of one contiguous packed expert
// matrix from mapped pinned host memory into a VRAM staging buffer (~10 GB/s
// at 24 blocks vs ~6.4 GB/s for cudaMemcpyAsync on this PCIe link).
constexpr int kHotCpUPT = 4;
constexpr int kHotCpStages = 4;
constexpr int kHotCpChunk = 256 * kHotCpUPT;  // uint4 per stage (16 KiB)
constexpr int kHotCpSmem = kHotCpStages * kHotCpChunk * 16;
__global__ void __launch_bounds__(256) hot_bulk_copy_kernel(
    const uint8_t* __restrict__ s, uint8_t* __restrict__ d, size_t bytes) {
    extern __shared__ __align__(16) uint4 sm_hotb[];
    const size_t n16 = bytes >> 4;
    if (n16 > 0) {
        const int tid = int(threadIdx.x);
        const size_t stride = size_t(gridDim.x) * kHotCpChunk;
        const size_t base = size_t(blockIdx.x) * kHotCpChunk;
        const uint4* s4 = reinterpret_cast<const uint4*>(s);
        uint4* d4 = reinterpret_cast<uint4*>(d);
        auto issue = [&](size_t b, int st) {
            uint4* smst = sm_hotb + size_t(st % kHotCpStages) * kHotCpChunk;
#pragma unroll
            for (int k = 0; k < kHotCpUPT; ++k) {
                const size_t idx = b + size_t(tid) + size_t(k) * 256;
                if (idx < n16) {
                    const unsigned sm =
                        static_cast<unsigned>(__cvta_generic_to_shared(smst + tid + k * 256));
                    const uint4* sp = s4 + idx;
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sm),
                                 "l"(sp));
                }
            }
            asm volatile("cp.async.commit_group;\n");
        };
        if (base < n16) {
#pragma unroll
            for (int st = 0; st < kHotCpStages - 1; ++st) {
                const size_t b = base + size_t(st) * stride;
                if (b < n16) issue(b, st);
            }
            int st = 0;
            for (size_t b = base; b < n16; b += stride, st = (st + 1) % kHotCpStages) {
                const size_t bn = b + size_t(kHotCpStages - 1) * stride;
                if (bn < n16)
                    issue(bn, (st + kHotCpStages - 1) % kHotCpStages);
                else
                    asm volatile("cp.async.commit_group;\n");  // keep the ring count in step
                asm volatile("cp.async.wait_group 2;\n");
                __syncthreads();
                const uint4* smst = sm_hotb + size_t(st) * kHotCpChunk;
#pragma unroll
                for (int k = 0; k < kHotCpUPT; ++k) {
                    const size_t idx = b + size_t(tid) + size_t(k) * 256;
                    if (idx < n16) d4[idx] = smst[tid + k * 256];
                }
                __syncthreads();
            }
            asm volatile("cp.async.wait_group 0;\n");
        }
    }
    if (blockIdx.x == 0) {
        const size_t b16 = bytes & ~size_t(15);
        for (size_t i = b16 + size_t(threadIdx.x); i < bytes; i += blockDim.x)
            d[i] = s[i];
    }
}

}  // namespace

struct M5Gpu::Impl {
    const M5Model* model_ = nullptr;
    M5GpuOptions opts_;
    int max_ctx_ = 0;
    int ng_ = 0, na_ = 0;
    int pos_ = 0;
    bool debug_layers_ = false, debug_l0_ = false, debug_attn_ = false, debug_moe_ = false;
    bool host_miss_ = false, host_avx512_ = false, admit_misses_ = false;
    HostDownSidecar* down_sidecar_ = nullptr;
    HostUpSidecar* up_sidecar_ = nullptr;
    bool skip_cpu_miss_ = false;
    bool kv_fp16_ = false;
    int kv_mode_ = 0;  // 0=fp32, 1=fp16, 2=k8v4rot
    int kv_row_bytes_ = 2048;
    int idx_row_bytes_ = 512;
    int cpu_spill_div_ = 0;
    // Column-tile IQ3_S/IQ3_XXS down projection (0-byte super-tiles in pool).
    bool col_tile_enabled_ = false;
    bool pool_coltile_ = false;
    uint64_t* d_ct_masks_ = nullptr;
    uint16_t* d_ct_cmasks_ = nullptr;
    uint8_t* ct_tmp_dev_ = nullptr;
    // Expert cache pinned staging ring (for async H2D on miss)
    static constexpr int kStageCount = 8;
    uint8_t* stage_tmp_[kStageCount] = {};

    std::vector<void*> allocs_;
    std::vector<GpuLayer> layers_;
    DevMat output_;
    bool output_soa_ = false;
    bool output_q4t_ = false;
    uint8_t* qt_tmp_dev_ = nullptr;
    uint8_t* qt_tmp_promote_dev_ = nullptr;
    const float* output_norm_ = nullptr;
    const float* hc_head_read_ = nullptr;

    // Persistent state
    float* streams_ = nullptr;
    float* streams_pre_ = nullptr;
    float* gdp_state_ = nullptr;
    float* conv_hist_ = nullptr;
    // Phase M5-5: KV-only VMM arenas (target KV + target indexer). Plain mode
    // (max_ctx <= 16384 or M5_KV_VMM=0) keeps the legacy single-slab cudaMalloc
    // byte-for-byte; VMM mode reserves max_ctx VA and lazily maps 2 MiB chunks.
    std::unique_ptr<M5KvVmm> kv_vmm_;
    std::unique_ptr<M5KvVmm> idx_vmm_;
    bool kv_vmm_active_ = false;
    bool kv_written_ = false;
    // ---- Track 1B: host-RAM KV + GPU block cache (M5_KV_RAM=1) ----
    bool kv_ram_ = false;
    uint8_t* kv_host_master_ = nullptr;      // pinned [layer][max_ctx][row]
    uint8_t* kv_host_master_dev_ = nullptr;  // mapped device view
    bool kv_host_master_owned_ = false;
    uint8_t* kv_cache_ = nullptr;            // VRAM KV block cache slab
    int32_t* d_blk_tbl_ = nullptr;           // [na_ * num_blocks_]
    int32_t* h_blk_tbl_ = nullptr;           // pinned host mirror (mapped)
    int kv_block_ = 64;
    int kv_blk_shift_ = 6;
    int kv_blk_mask_ = 63;
    int kv_cache_blocks_ = 0;
    size_t kv_block_bytes_ = 0;
    int num_blocks_ = 0;
    int32_t* h_sel_pin_ = nullptr;           // pinned D2H selected-index buffer
    __half* kv_stage_ = nullptr;             // contiguous gathered KV rows (VRAM)
    bool kv_ram_prefetch_on_ = true;
    std::vector<int32_t> blk_slot_;          // key -> cache slot or -1
    std::vector<int32_t> blk_prev_, blk_next_;  // LRU list over keys
    std::vector<int32_t> slot_blk_;          // cache slot -> key or -1
    std::vector<std::vector<int32_t>> free_lists_;
    std::vector<int32_t> lru_head_, lru_tail_;
    int cache_per_layer_ = 0;
    int blk_key_count_ = 0;
    std::vector<int32_t> kv_tmp_blocks_;
    std::vector<int32_t> kv_tmp_counts_;
    std::vector<uint16_t> blk_seen_;
    std::vector<uint16_t> layer_epoch_;
    bool kv_ram_prefetch_aggr_ = false;
    int kv_ram_seen_window_ = 4;
    uint64_t kv_ram_fetch_ = 0, kv_ram_hit_ = 0, kv_ram_tbl_upload_ = 0;
    uint64_t kv_ram_skip_ = 0;
    bool kv_ram_dirty_all_ = false;

    // Scratch
    float* d_emb_ = nullptr;
    float* x_attn_ = nullptr;
    float* x_ffn_ = nullptr;
    float* update_ = nullptr;
    float* d_q_ = nullptr;
    float* d_k_ = nullptr;
    float* d_v_ = nullptr;
    float* d_gate_ = nullptr;
    float* d_mixed_ = nullptr;
    float* d_orecur_ = nullptr;
    float* d_alpha_ = nullptr;
    float* d_beta_ = nullptr;
    float* d_aq_ = nullptr;
    float* d_ak_ = nullptr;
    float* d_av_ = nullptr;
    float* d_qn_ = nullptr;
    float* d_qi_ = nullptr;
    float* d_kraw_ = nullptr;
    float* d_iw_ = nullptr;
    float* d_attn_out_ = nullptr;
    float* d_attn_part_ = nullptr;
    float* d_scores_ = nullptr;
    float* d_scores_b_ = nullptr;
    int32_t* d_sel_ = nullptr;
    int32_t* d_sel_b_ = nullptr;
    float* d_sc_vec_ = nullptr;
    float* d_eup_ = nullptr;
    float* d_shared_ = nullptr;
    float* d_glog_ = nullptr;
    float* d_latent_in_ = nullptr;
    float* d_latent_acc_ = nullptr;
    float* d_edown_ = nullptr;
    float* d_eup_batch_ = nullptr;
    float* d_routed_ = nullptr;
    float* d_dense_hidden_ = nullptr;
    float* d_hnorm_ = nullptr;
    float* d_logits_ = nullptr;
    double* d_dbg_ = nullptr;

    // Batched-forward scratch (M <= kMaxBatch tokens; layer-by-layer).
    int spec_batch_ = 0;
    float* emb_b_ = nullptr;
    float* streams_b_ = nullptr;
    float* streams_pre_b_ = nullptr;
    float* x_attn_b_ = nullptr;
    float* x_ffn_b_ = nullptr;
    float* update_b_ = nullptr;
    float* gq_b_ = nullptr;
    float* gk_b_ = nullptr;
    float* gv_b_ = nullptr;
    float* ggate_b_ = nullptr;
    float* galpha_b_ = nullptr;
    float* gbeta_b_ = nullptr;
    float* gmixed_b_ = nullptr;
    float* gorecur_b_ = nullptr;
    float* aq_b_ = nullptr;
    float* ak_b_ = nullptr;
    float* av_b_ = nullptr;
    float* qn_b_ = nullptr;
    float* qi_b_ = nullptr;
    float* kraw_b_ = nullptr;
    float* iw_b_ = nullptr;
    float* attn_out_b_ = nullptr;
    float* sc_vec_b_ = nullptr;
    float* shared_hid_b_ = nullptr;
    float* shared_b_ = nullptr;
    float* glog_b_ = nullptr;
    float* latent_in_b_ = nullptr;
    float* latent_acc_b_ = nullptr;
    float* routed_b_ = nullptr;
    float* eup_assign_ = nullptr;
    float* edown_assign_ = nullptr;
    float* dense_hid_b_ = nullptr;
    float* hnorm_b_ = nullptr;
    float* logits_b_ = nullptr;
    int32_t* d_argmax_ = nullptr;
    int32_t* d_nll_tgt_ = nullptr;
    double* d_nll_part_ = nullptr;
    double* d_nll_res_ = nullptr;
    float* gdp_ckpt_ = nullptr;
    float* hist_ckpt_ = nullptr;
    int last_batch_m_ = 0;
    int last_batch_base_ = 0;
    int last_hidden_rows_ = 0;
    bool last_hidden_is_batch_ = false;
    std::vector<int32_t> batch_argmax_;
    std::vector<float> host_emb_b_, host_glog_b_, host_latent_in_b_, host_latent_acc_b_;
    std::vector<float> host_eup_batch_, host_edown_batch_;
    std::vector<int> host_ids_b_;
    std::vector<float> host_wts_b_;
    std::vector<int32_t> host_argmax_b_;

    // Expert cache pinned staging ring (for async H2D on miss)
    uint8_t* stage_buf_[kStageCount] = {};
    cudaEvent_t stage_ev_[kStageCount] = {};
    bool stage_used_[kStageCount] = {};
    int stage_next_ = 0;

    // Host-miss async admission ring (separate copy stream)
    static constexpr int kAdmitStages = 8;
    cudaStream_t copy_stream_ = nullptr;
    uint8_t* admit_buf_[kAdmitStages] = {};
    cudaEvent_t admit_ev_[kAdmitStages] = {};
    int admit_slot_[kAdmitStages] = {-1, -1, -1, -1, -1, -1, -1, -1};
    int admit_next_ = 0;
    std::vector<int> slot_stage_;
    std::vector<uint8_t> slot_ready_;

    // Pipelining buffers: pinned host router transfer + miss accumulation
    float* pin_glog_ = nullptr;
    float* pin_latent_ = nullptr;
    float* pin_miss_ = nullptr;
    int32_t* d_rt_ids_ = nullptr;
    float* d_rt_wts_ = nullptr;
    int32_t* pin_rt_ids_ = nullptr;
    float* pin_rt_wts_ = nullptr;
    cudaEvent_t ev_router_ = nullptr;
    // P3 two-stream routed-MoE overlap: router + expert hits + miss reduce run
    // on moe_stream_ concurrently with the stream-0 mixer. Events enforce the
    // residual-stream read/write ordering and exact deterministic arithmetic.
    bool two_stream_ = true;
    cudaStream_t moe_stream_ = nullptr;
    cudaEvent_t ev_streams_ready_ = nullptr;
    cudaEvent_t ev_router_read_ = nullptr;
    cudaEvent_t ev_routed_ = nullptr;
    int last_argmax_ = 0;

    // ---- G0 target CUDA graphs (M5_CUDA_GRAPH=1) ----
    bool graph_enabled_ = false;
    bool graph_eligible_ = false;
    M5StepParams* h_tp_ = nullptr;
    M5StepParams* d_tp_map_ = nullptr;
    M5StepParams* d_tp_ = nullptr;
    M5MoeService* h_svc_ = nullptr;
    M5MoeService* d_svc_ = nullptr;
    uint16_t* h_emb_bf16_ = nullptr;
    uint16_t* d_emb_bf16_ = nullptr;
    int16_t* d_slot_of_ = nullptr;
    int16_t* h_slot_of_pin_ = nullptr;
    bool slot_table_dirty_ = true;
    G0MoeScratch* d_g0_scratch_ = nullptr;
    cudaStream_t gw_s0_ = nullptr;
    cudaStream_t gw_s1_ = nullptr;
    cudaStream_t svc_stream_ = nullptr;  // G0 host service latent D2H copies
    struct GraphEntry {
        cudaGraphExec_t low = nullptr;
        cudaGraphExec_t mid = nullptr;
        cudaGraphExec_t long_ = nullptr;
    };
    GraphEntry g_tok_;
    GraphEntry g_bat_[9];
    uint32_t g_seq_ = 0;
    bool last_hidden_pinned_ = false;
    static constexpr int kDevqBlocks = 288;
    // Persistent devq grid = resident block capacity on 48 SMs. sm_86:
    // MAXMEM=1 up 40 regs (6 blocks/SM = 288), MAXMEM=1 down 48 regs
    // (5 blocks/SM = 240; LB=6 spills 4-12 B on IQ3_S/IQ3_XXS/IQ2_XXS down),
    // MAXMEM=2 56-62 regs (4 blocks/SM = 192), MAXMEM=4 90-96 regs
    // (2 blocks/SM = 96). Non-multiples of resident capacity cause wave
    // quantization (old 288-grid measured +33% on MAXMEM=2 launches).
    int devq_blocks_override_ = 0;
    int g0_doorbell_mode_ = 1;  // 0=tight pause, 1=adaptive pause+yield, 2=yield heavy

    // Optional per-stage GPU profiler (M5_PROFILE=<pos>)
    bool prof_enabled_ = false;
    int prof_at_ = -1;
    bool prof_active_ = false;
    std::vector<cudaEvent_t> prof_ev_;
    std::vector<const char*> prof_tag_;
    int prof_n_ = 0;
    // M5_PROFILE=lo:hi accumulates stage averages over every forward whose
    // position is in [lo, hi]; prints one PROFILE_SUMMARY line at teardown.
    bool prof_summary_mode_ = false;
    int prof_range_lo_ = -1, prof_range_hi_ = -1;
    long prof_calls_ = 0;
    double prof_sum_gpu_ms_ = 0.0;
    std::map<std::string, double> prof_sum_ms_;
    // Host-side timers (summed over the profiled forward).
    double prof_h_router_wait_ms_ = 0, prof_h_topk_ms_ = 0, prof_h_moe_prep_ms_ = 0,
           prof_h_moe_cpu_ms_ = 0, prof_h_moe_post_ms_ = 0;
    long prof_h_moe_layers_ = 0;

    // Expert cache (Wave 4B Q5B): per-layer quant-aware slot partitions.
    // Each MoE layer owns K contiguous slots with its exact
    // align256(up_expert_bytes + down_expert_bytes) stride, eliminating the
    // global max-stride padding for layers with smaller quant types.
    uint8_t* pool_ = nullptr;
    size_t slot_bytes_ = 0;        // max per-layer slot stride (staging buffers)
    size_t pool_total_bytes_ = 0;  // exact allocated pool bytes
    size_t pool_sum_layer_bytes_ = 0;
    int cache_cap_ = 0;            // sum over MoE layers of layer_slot_cap_
    int n_moe_layers_ = 0;
    std::vector<size_t> layer_slot_bytes_;   // [n_layers] aligned stride (0 non-MoE)
    std::vector<int> layer_hot_need_;        // [n_layers] calibrated per-layer hot demand
    std::vector<int> layer_slot_cap_;        // [n_layers] slots per MoE layer partition
    std::vector<int> layer_slot_base_;       // [n_layers] first global slot index
    std::vector<int> slot_part_layer_;       // [cache_cap_] partition layer per slot
    std::vector<uint64_t> slot_off_;         // [cache_cap_] byte offset per slot
    uint64_t* d_slot_off_ = nullptr;         // device copy for G0 group kernel
    int d_slot_off_cap_ = 0;
    bool prepare_host_miss_ = true;          // last prepare's decode host-miss mode
    size_t max_down_b_ = 0;
    int cache_next_free_ = 0;
    int cache_hot_slots_ = 0;
    uint64_t cache_clock_ = 0;
    uint64_t cache_hits_ = 0, cache_misses_ = 0;
    // Adaptive background admission of recurring misses (host-miss decode).
    struct AdmitTask {
        uint8_t* dst;
        const uint8_t* up;
        const uint8_t* down;
        uint64_t up_b;
        uint64_t down_b;
        int slot;
    };
    bool adaptive_admit_requested_ = false;
    bool adaptive_admit_ = false;
    int admit_threshold_ = 2;
    std::thread adaptive_worker_;
    bool adaptive_worker_started_ = false;
    std::mutex adaptive_mu_;
    std::condition_variable adaptive_cv_;
    std::deque<AdmitTask> adaptive_tasks_;
    std::deque<int> adaptive_done_;
    bool adaptive_stop_ = false;
    uint8_t* adaptive_worker_buf_ = nullptr;
    cudaEvent_t adaptive_hazard_ev_ = nullptr;
    cudaEvent_t adaptive_hazard_moe_ev_ = nullptr;
    int adaptive_device_ = 0;
    std::vector<uint32_t> miss_counts_;
    bool debug_dedup_ = false;
    bool group_hits_ = false; // M5_GROUP_HITS=1: exact grouped GPU hit path (optional)
    bool hot_cache_enabled_ = false;
    bool hot_cache_prepared_ = false;
    int hot_cache_prepared_domain_ = -1;
    int hot_cache_prepared_slots_ = 0;
    int selected_hot_domain_ = -1;
    bool selected_general_blend_ = false;
    std::string route_hist_path_;
    std::vector<uint64_t> route_counts_;
    // Recent-tail route ring: position-addressed [kM5TailWindow][moe_layers *
    // kTopK] uint16 packed (layer << 9) | expert, recording each token's
    // selected routes as it is forwarded. Allows a recent-tail histogram for
    // domain classification independent of the prompt's boilerplate prefix.
    std::vector<uint16_t> tail_ring_;
    std::vector<int> tail_moe_slot_;
    int tail_moe_layers_ = 0;
    int tail_moe_elems_ = 0;
    std::vector<uint64_t> tail_route_counts_;
    // Last-N-token prompt route histogram (blend mode recency term).
    std::vector<uint64_t> recent_route_counts_;
    double selected_hot_cos_ = 0.0;
    uint64_t dedup_total_ = 0, dedup_unique_ = 0;
    uint64_t dedup_miss_total_ = 0, dedup_miss_unique_ = 0;
    std::vector<int> slot_layer_, slot_expert_;
    std::vector<uint64_t> slot_stamp_;
    std::vector<uint8_t> slot_pinned_;
    std::unordered_map<uint64_t, int> slot_map_;
    // Wave 6B B4a: optional mapped-pinned host expert sources (prefill
    // module prepacked layout) for zero-copy Q4T hot-slot reload.
    std::vector<M5HostExpertLayer> host_src_;
    bool host_src_ok_ = false;
    uint8_t* hot_stage_dev_[2] = {nullptr, nullptr};
    size_t hot_stage_cap_ = 0;
    cudaEvent_t hot_copy_ev_[2] = {nullptr, nullptr};
    cudaEvent_t hot_repack_ev_[2] = {nullptr, nullptr};
    int hot_stage_next_ = 0;
    bool hot_fast_copy_ = false;

    // Host scratch
    std::vector<float> host_emb_, host_glog_, host_latent_in_, host_latent_acc_, host_eup_,
        host_edown_, host_scores_;
    std::vector<std::pair<float, int>> host_router_keys_, host_idx_keys_;
    std::vector<int32_t> host_sel_;
    std::vector<int> host_ids_;
    std::vector<float> host_wts_;
    std::vector<double> host_dbg_;

    M5GpuTimings timings_;

    // Per-token routing deltas for a speculative batch; promoted into
    // route_counts_ only for tokens committed by commit_speculative(), so the
    // histogram always matches the committed token sequence (warm prefix
    // route counts == cold full-prefill route counts).
    std::vector<uint32_t> batch_route_delta_;
    bool batch_route_delta_valid_ = false;
    int hot_pin_slots_ = 0;  // 0 = auto (quant-aware dynamic, cache_cap - reserve)

    // ---- Track 1A: tie-preserving online hot-expert promotion ----
    // Tie table: per-layer 512-entry int16 domain rank (1 KB/layer) used as
    // the deterministic tie-break / static prior in hot-set scoring. Router
    // top-k id/weight math is untouched (lower-index tie-break preserved).
    bool promote_enabled_ = false;
    double promote_alpha_ = 2.4;
    double promote_prior_ = 1.0;
    double promote_margin_ = 2.0;
    double promote_turn_margin_ = 0.5;
    int promote_min_hits_ = 4;
    int promote_decode_swaps_ = 2;
    int promote_decode_budget_ = 192;
    int promote_decode_used_ = 0;
    int promote_last_swaps_ = 0;
    int promote_interval_ = 1;
    int promote_min_steps_ = 16;
    int promote_turn_swaps_ = 100;
    double promote_skip_hit_ = 0.80;  // skip swaps when turn hit rate already above
    uint64_t promote_turn_hits0_ = 0, promote_turn_miss0_ = 0;
    bool promote_log_ = false;
    std::vector<uint32_t> promote_hits_;        // [nl*512] counters (persists)
    std::vector<uint32_t> promote_batch_delta_; // [kMaxBatch * nl*512]
    bool promote_batch_delta_valid_ = false;
    std::vector<int16_t> promote_rank_;         // [nl*512] domain rank table
    std::vector<float> promote_prior_tbl_;      // [nl*512] prior(rank) cache
    std::vector<int32_t> promote_slot_of_;      // [nl*512] scratch key->slot
    std::vector<uint8_t> promote_pinned_flag_;  // [nl*512] scratch membership
    bool promote_rank_valid_ = false;
    int promote_tokens_ = 0;   // committed decode tokens this turn
    int promote_fwds_ = 0;     // decode forward calls this turn
    int promote_fwd_since_eval_ = 0;
    long promote_swaps_total_ = 0;
    uint64_t promote_decisions_ = 0;
    // Bounded async promotion copy ring (non-blocking copy_stream_).
    static constexpr int kPromoteBufs = 4;
    uint8_t* promote_buf_[kPromoteBufs] = {};
    cudaEvent_t promote_ev_[kPromoteBufs] = {};
    int promote_buf_slot_[kPromoteBufs] = {-1, -1, -1, -1};
    int promote_buf_layer_[kPromoteBufs] = {-1, -1, -1, -1};
    int promote_buf_expert_[kPromoteBufs] = {-1, -1, -1, -1};
    cudaEvent_t promote_haz_ev_ = nullptr;
    cudaEvent_t promote_haz_moe_ev_ = nullptr;
    bool promote_ring_init_ = false;

    template <typename T>
    T* alloc_dev(size_t count) {
        void* p = nullptr;
        M5_CUDA_CHECK(cudaMalloc(&p, count * sizeof(T)));
        allocs_.push_back(p);
        return reinterpret_cast<T*>(p);
    }
    float* alloc_f32(size_t n) { return alloc_dev<float>(n); }
    int32_t* alloc_i32(size_t n) { return alloc_dev<int32_t>(n); }

    template <typename T>
    T* alloc_mapped_host(size_t n, T** dptr) {
        void* hp = nullptr;
        const size_t bytes = (n * sizeof(T)) < 4 ? 4 : n * sizeof(T);
        M5_CUDA_CHECK(cudaHostAlloc(&hp, bytes, cudaHostAllocMapped));
        void* dp = nullptr;
        M5_CUDA_CHECK(cudaHostGetDevicePointer(&dp, hp, 0));
        *dptr = reinterpret_cast<T*>(dp);
        return reinterpret_cast<T*>(hp);
    }

    // ---- G0 graph helpers ----
    void g0_ensure_slot_table() {
        if (!slot_table_dirty_ || !d_slot_of_ || !h_slot_of_pin_) return;
        const int nl = model_->cfg.n_layers;
        const size_t n = size_t(nl) * kExperts;
        std::fill(h_slot_of_pin_, h_slot_of_pin_ + n, int16_t(-1));
        for (const auto& kv : slot_map_) {
            const int layer = int(kv.first >> 32);
            const int expert = int(uint32_t(kv.first));
            if (layer >= 0 && layer < nl && expert >= 0 && expert < kExperts &&
                kv.second >= 0 && kv.second < 32767)
                h_slot_of_pin_[size_t(layer) * kExperts + expert] = int16_t(kv.second);
        }
        // Async H2D on stream 0; every caller launches the graph on stream 0
        // immediately afterwards, so stream ordering makes the table visible.
        M5_CUDA_CHECK(cudaMemcpyAsync(d_slot_of_, h_slot_of_pin_, n * sizeof(int16_t),
                                      cudaMemcpyHostToDevice, 0));
        slot_table_dirty_ = false;
    }

    template <int MAXMEM>
    bool g0_devq_type(uint32_t type, bool up, const fast::MoeArg* darg, const float* x,
                      float* y, int* ctr, cudaStream_t s) {
        constexpr int kLBup = (MAXMEM == 1) ? 6 : (MAXMEM == 2 ? 4 : 2);
        constexpr int kLBdn = (MAXMEM == 1) ? 5 : (MAXMEM == 2 ? 4 : 2);
        const int gb_up = devq_blocks_override_ > 0
                              ? devq_blocks_override_
                              : ((MAXMEM == 1) ? 288 : (MAXMEM == 2 ? 192 : 96));
        const int gb_dn = devq_blocks_override_ > 0
                              ? devq_blocks_override_
                              : ((MAXMEM == 1) ? 240 : (MAXMEM == 2 ? 192 : 96));
        switch (type) {
            case T_IQ3_S:
                if (up) fast::fast_moe_kernel_devq<T_IQ3_S, true, 2, MAXMEM, kLBup>
                            <<<gb_up, 256, 0, s>>>(darg, x, y, ctr);
                else fast::fast_moe_kernel_devq<T_IQ3_S, false, 2, MAXMEM, kLBdn>
                         <<<gb_dn, 256, 0, s>>>(darg, x, y, ctr);
                return true;
            case T_IQ3_XXS:
                if (up) fast::fast_moe_kernel_devq<T_IQ3_XXS, true, 2, MAXMEM, kLBup>
                            <<<gb_up, 256, 0, s>>>(darg, x, y, ctr);
                else fast::fast_moe_kernel_devq<T_IQ3_XXS, false, 2, MAXMEM, kLBdn>
                         <<<gb_dn, 256, 0, s>>>(darg, x, y, ctr);
                return true;
            case T_IQ2_XS:
                if (up) fast::fast_moe_kernel_devq<T_IQ2_XS, true, 2, MAXMEM, kLBup>
                            <<<gb_up, 256, 0, s>>>(darg, x, y, ctr);
                else fast::fast_moe_kernel_devq<T_IQ2_XS, false, 2, MAXMEM, kLBdn>
                         <<<gb_dn, 256, 0, s>>>(darg, x, y, ctr);
                return true;
            case T_IQ2_S:
                if (up) fast::fast_moe_kernel_devq<T_IQ2_S, true, 2, MAXMEM, kLBup>
                            <<<gb_up, 256, 0, s>>>(darg, x, y, ctr);
                else fast::fast_moe_kernel_devq<T_IQ2_S, false, 2, MAXMEM, kLBdn>
                         <<<gb_dn, 256, 0, s>>>(darg, x, y, ctr);
                return true;
            case T_IQ2_XXS:
                if (up) fast::fast_moe_kernel_devq<T_IQ2_XXS, true, 2, MAXMEM, kLBup>
                            <<<gb_up, 256, 0, s>>>(darg, x, y, ctr);
                else fast::fast_moe_kernel_devq<T_IQ2_XXS, false, 2, MAXMEM, kLBdn>
                         <<<gb_dn, 256, 0, s>>>(darg, x, y, ctr);
                return true;
            default:
                return false;
        }
    }

    bool g0_launch_devq(uint32_t type, bool up, int cls, const fast::MoeArg* darg,
                        const float* x, float* y, int* ctr, cudaStream_t s) {
        if (cls == 0) return g0_devq_type<1>(type, up, darg, x, y, ctr, s);
        if (cls == 1) return g0_devq_type<2>(type, up, darg, x, y, ctr, s);
        return g0_devq_type<4>(type, up, darg, x, y, ctr, s);
    }

    void g0_launch_hits_dev(const GpuMoe& G, int M, const float* x, cudaStream_t s) {
        const int nc = (M <= 1) ? 1 : (M == 2 ? 2 : 3);
        for (int c = 0; c < nc; ++c) {
            if (!g0_launch_devq(G.up_exps.type, true, c, &d_g0_scratch_->up[c], x,
                                eup_assign_, &d_g0_scratch_->work_ctr[c], s))
                throw std::runtime_error("g0: unsupported expert type");
        }
        for (int c = 0; c < nc; ++c) {
            if (!g0_launch_devq(G.down_exps.type, false, c, &d_g0_scratch_->dn[c],
                                eup_assign_, edown_assign_,
                                &d_g0_scratch_->work_ctr[3 + c], s))
                throw std::runtime_error("g0: unsupported expert type");
        }
    }

    void g0_host_wait_flag(const volatile int32_t* flag, int tag, const char* what) {
        const auto t0 = std::chrono::steady_clock::now();
        uint64_t spins = 0;
        const int mode = g0_doorbell_mode_;
        const uint64_t tight_iters = (mode == 1) ? 4096u : (mode == 0 ? ~0ull : 0ull);
        while (*flag != tag) {
            ++spins;
            if (spins <= tight_iters) {
#if defined(__x86_64__) || defined(__i386__)
                asm volatile("pause" ::: "memory");
#endif
            } else if (mode == 2 || (spins & 7u) == 0) {
                // Cooperatively yield the core to runnable AVX-512 worker /
                // sibling threads instead of burning a full core spinning;
                // wake latency stays in the ~microsecond range.
                sched_yield();
            } else {
#if defined(__x86_64__) || defined(__i386__)
                asm volatile("pause" ::: "memory");
#endif
            }
            if ((spins & 0x3FFFFu) == 0) {
                const volatile int32_t* to =
                    reinterpret_cast<const volatile int32_t*>(&h_svc_->timeout);
                if (*to == tag)
                    throw std::runtime_error(std::string("G0 graph timeout in ") + what);
                const double dt = std::chrono::duration<double>(
                                      std::chrono::steady_clock::now() - t0)
                                      .count();
                if (dt > 30.0)
                    throw std::runtime_error(std::string("G0 host wait timeout in ") +
                                             what);
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
    }

    // Host service loop: answers CPU-miss doorbells for all MoE layers in model
    // order while the captured graph executes (router top-k is computed on the
    // GPU inside g0_moe_prep_kernel).  Runs on the main thread, so no poll
    // thread competes with the AVX-512 workers.
    void g0_service_forward(int M, bool batch, bool collect_routes, int seq,
                            const float* d_latent_dev) {
        (void)d_latent_dev;
        M5MoeService* svc = h_svc_;
        const size_t route_dim = layers_.size() * size_t(kExperts);
        const bool dbg = std::getenv("M5_G0_PROF") != nullptr;
        const auto t_srv0 = std::chrono::steady_clock::now();
        double dbg_wait_m = 0, dbg_cpu = 0;
        uint64_t dbg_prep_cycles = 0;
        uint64_t dbg_cyc[4] = {0, 0, 0, 0};
        for (int il = 0; il < model_->cfg.n_layers; ++il) {
            const GpuLayer& L = layers_[size_t(il)];
            if (!L.is_moe) continue;
            const M5Layer& ML = model_->layers[size_t(il)];
            const int tag = int((uint32_t(seq) << 6) | uint32_t(il & 63));
            const auto tmr0 = std::chrono::steady_clock::now();
            g0_host_wait_flag(reinterpret_cast<const volatile int32_t*>(&svc->miss_ready),
                              tag, "miss_ready");
            if (dbg)
                dbg_wait_m += std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - tmr0)
                                  .count();
            // Device router published exact top-k ids, latent rows and miss
            // metadata directly to mapped host memory (coalesced warp writes +
            // system fence before miss_ready); the host reads them in place.
            const int A = M * kTopK;
            if (!batch) {
                if (!route_counts_.empty()) {
                    for (int a = 0; a < A; ++a) {
                        const int e = svc->topk_ids[a];
                        ++route_counts_[size_t(il) * kExperts + size_t(e)];
                    }
                }
                tail_write_row(il, pos_, reinterpret_cast<const int*>(svc->topk_ids));
                promote_add_hits_direct(il, reinterpret_cast<const int*>(svc->topk_ids),
                                        kTopK);
            } else {
                for (int t = 0; t < M; ++t)
                    tail_write_row(
                        il, pos_ + t,
                        reinterpret_cast<const int*>(svc->topk_ids) + size_t(t) * kTopK);
                if (collect_routes) {
                    for (int t = 0; t < M; ++t) {
                        const size_t tok_base =
                            size_t(t) * route_dim + size_t(il) * kExperts;
                        for (int k = 0; k < kTopK; ++k) {
                            const int e = svc->topk_ids[size_t(t) * kTopK + k];
                            ++batch_route_delta_[tok_base + size_t(e)];
                        }
                    }
                }
                if (promote_enabled_ && host_miss_ && !promote_batch_delta_.empty()) {
                    for (int t = 0; t < M; ++t)
                        promote_collect_row(t, il,
                                            reinterpret_cast<const int*>(svc->topk_ids) +
                                                size_t(t) * kTopK,
                                            kTopK);
                }
            }
            const auto tmc0 = std::chrono::steady_clock::now();
            const int nm = svc->miss_count;
            const int nh = A - nm;
            if (nh > 0) cache_hits_ += uint64_t(nh);
            if (nm > 0) cache_misses_ += uint64_t(nm);
            std::fill(svc->miss_result, svc->miss_result + size_t(M) * kLatent, 0.f);
            if (dbg) {
                int64_t k1max = 0;
                for (int t = 0; t < M; ++t)
                    if (svc->k1_cycles[t] > k1max) k1max = svc->k1_cycles[t];
                dbg_prep_cycles += (uint64_t)k1max + (uint64_t)svc->prep_cycles;
                dbg_cyc[0] += (uint64_t)k1max;
                dbg_cyc[1] += 0;
                dbg_cyc[2] += (uint64_t)svc->prep_cycles;
                dbg_cyc[3] += 0;
            }
            if (nm > 0 && !skip_cpu_miss_) {
                const uint8_t* up_ptrs[kMaxAssign];
                const uint8_t* down_ptrs[kMaxAssign];
                const float* job_x[kMaxAssign];
                float job_w[kMaxAssign];
                int job_tok[kMaxAssign];
                int job_eid[kMaxAssign];
                const M5Moe& MH = ML.moe;
                for (int j = 0; j < nm; ++j) {
                    const int e = svc->miss_e[j];
                    const int t = svc->miss_tok[j];
                    up_ptrs[j] =
                        MH.up_exps.data + uint64_t(e) * MH.up_exps.expert_stride();
                    down_ptrs[j] =
                        MH.down_exps.data + uint64_t(e) * MH.down_exps.expert_stride();
                    job_x[j] = svc->latent + size_t(t) * kLatent;
                    job_w[j] = svc->miss_w[j];
                    job_tok[j] = t;
                    job_eid[j] = e;
                }
                const auto tm0 = std::chrono::steady_clock::now();
                if (down_sidecar_ || up_sidecar_) {
                    host_experts_layer_down_repacked(
                        MH.up_exps.type, MH.up_exps.row_bytes, MH.down_exps.type,
                        MH.down_exps.row_bytes, kLatent, kExpertHidden, M, nm, up_ptrs,
                        down_ptrs, job_x, job_w, job_tok, job_eid, ML.index,
                        down_sidecar_, svc->miss_result, host_eup_batch_.data(),
                        host_edown_batch_.data(), 0, up_sidecar_);
                } else {
                    host_experts_layer(
                        MH.up_exps.type, MH.up_exps.row_bytes, MH.down_exps.type,
                        MH.down_exps.row_bytes, kLatent, kExpertHidden, M, nm, up_ptrs,
                        down_ptrs, job_x, job_w, job_tok, svc->miss_result,
                        host_eup_batch_.data(), host_edown_batch_.data());
                }
                timings_.expert_cpu_s +=
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - tm0)
                        .count();
            }
            if (dbg)
                dbg_cpu += std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - tmc0)
                               .count();
            std::atomic_thread_fence(std::memory_order_release);
            *reinterpret_cast<volatile int32_t*>(&svc->miss_done) = tag;
        }
        g0_host_wait_flag(reinterpret_cast<const volatile int32_t*>(&svc->out_seq), int(seq),
                          "out");
        if (dbg) {
            const double tot = std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - t_srv0)
                                   .count();
            const double prep_ms = double(dbg_prep_cycles) / 1.335e6;  // GPU SM clock
            std::fprintf(stderr,
                         "G0_SVC M=%d seq=%d total_ms=%.2f wait_r=0.00 topk=0.00 "
                         "wait_m=%.2f cpu_m=%.2f prep_ms=%.2f [sigtopk=%.2f slots=%.2f "
                         "build=%.2f fence=%.2f]\n",
                         M, seq, tot, dbg_wait_m, dbg_cpu, prep_ms,
                         double(dbg_cyc[0]) / 1.335e6, double(dbg_cyc[1]) / 1.335e6,
                         double(dbg_cyc[2]) / 1.335e6, double(dbg_cyc[3]) / 1.335e6);
        }
    }

    // ---- Graph capture bodies ----
    void g0_capture_token_body(cudaStream_t s0, cudaStream_t s1, int variant,
                               cudaEvent_t ev_ready, cudaEvent_t ev_rr,
                               cudaEvent_t ev_routed) {
        const auto& c = model_->cfg;
        const float eps = c.rms_eps;
        const float neps = c.norm_eps;
        g0_copy_params_kernel<<<1, 32, 0, s0>>>(d_tp_, d_tp_map_);
        g0_emb_map_kernel<<<(3 * kH + 255) / 256, 256, 0, s0>>>(d_emb_bf16_, streams_, 1);
        M5_CUDA_CHECK(cudaEventRecord(ev_ready, s0));
        for (int il = 0; il < c.n_layers; ++il) {
            const GpuLayer& L = layers_[size_t(il)];
            if (L.is_moe) {
                const GpuMoe& G = L.moe;
                M5_CUDA_CHECK(cudaStreamWaitEvent(s1, ev_ready, 0));
                wide_read_rms_kernel<<<1, 256, 0, s1>>>(streams_, L.hc_moe_read,
                                                        G.pre_exp_norm, kH, eps, d_sc_vec_);
                M5_CUDA_CHECK(cudaEventRecord(ev_rr, s1));
                GemvPiece rp[2];
                rp[0] = {G.gate_inp.d, G.gate_inp.K, G.gate_inp.N, G.gate_inp.row_bytes,
                         d_glog_, G.gate_inp.type, d_sc_vec_, nullptr, nullptr, nullptr,
                         nullptr};
                rp[1] = {G.latent_down.d, G.latent_down.K, G.latent_down.N,
                         G.latent_down.row_bytes, d_latent_in_, G.latent_down.type,
                         d_sc_vec_, nullptr, nullptr, nullptr, nullptr};
                launch_gemv_group(rp, 2, s1);
                g0_router_topk_kernel<<<1, 512, 0, s1>>>(
                    d_svc_, il, 1, d_glog_, G.bias_dev, d_latent_in_, c.routed_scale,
                    d_g0_scratch_);
                g0_moe_group_kernel<<<1, 128, 0, s1>>>(
                    d_svc_, d_tp_, il, 1, d_slot_of_, pool_, d_slot_off_,
                    uint64_t(slot_bytes_), uint64_t(G.up_expert_bytes),
                    uint64_t(G.down_expert_bytes), G.up_exps.row_bytes,
                    G.down_exps.row_bytes, d_g0_scratch_);
                g0_launch_hits_dev(G, 1, d_latent_in_, s1);
                g0_moe_reduce_kernel<<<1, 256, 0, s1>>>(edown_assign_, d_g0_scratch_,
                                                        d_svc_, d_tp_, il, 1,
                                                        d_latent_acc_);
                M5_CUDA_CHECK(cudaEventRecord(ev_routed, s1));
                M5_CUDA_CHECK(cudaStreamWaitEvent(s0, ev_rr, 0));
            }
            wide_read_rms_kernel<<<1, 256, 0, s0>>>(streams_, L.hc_attn.read, L.attn_norm,
                                                    kH, eps, x_attn_);
            if (L.is_gdn) {
                const GpuGdn& g = L.gdn;
                GemvPiece gp[6];
                gp[0] = {g.q.d, g.q.K, g.q.N, g.q.row_bytes, d_q_, g.q.type, x_attn_,
                         nullptr, nullptr, nullptr, nullptr};
                gp[1] = {g.k.d, g.k.K, g.k.N, g.k.row_bytes, d_k_, g.k.type, x_attn_,
                         nullptr, nullptr, nullptr, nullptr};
                gp[2] = {g.v.d, g.v.K, g.v.N, g.v.row_bytes, d_v_, g.v.type, x_attn_,
                         nullptr, nullptr, nullptr, nullptr};
                gp[3] = {g.gate.d, g.gate.K, g.gate.N, g.gate.row_bytes, d_gate_,
                         g.gate.type, x_attn_, nullptr, nullptr, nullptr, nullptr};
                gp[4] = {g.alpha.d, g.alpha.K, g.alpha.N, g.alpha.row_bytes, d_alpha_,
                         g.alpha.type, x_attn_, nullptr, nullptr, nullptr, nullptr};
                gp[5] = {g.beta.d, g.beta.K, g.beta.N, g.beta.row_bytes, d_beta_,
                         g.beta.type, x_attn_, nullptr, nullptr, nullptr, nullptr};
                launch_gemv_group(gp, 6, s0);
                float* hist = hist_layer(L.gdp_idx);
                fast::gdn::gdn_core_batch(
                    state_layer(L.gdp_idx), d_q_, d_k_, d_v_, g.conv, hist, d_gate_,
                    d_alpha_, d_beta_, g.ssm_a, g.ssm_dt, g.norm, d_orecur_, 1, nullptr,
                    nullptr, state_floats(), hist_floats(), eps, s0);
                launch_gemv_single_streamed(g.out, d_orecur_, update_, false, nullptr,
                                            streams_, L.hc_attn.mix, L.hc_attn.write, kH,
                                            s0);
            } else {
                const GpuAttn& A = L.attn;
                GemvPiece ap[5];
                int apn = 0;
                ap[apn++] = {A.q.d, A.q.K, A.q.N, A.q.row_bytes, d_aq_, A.q.type,
                             x_attn_, nullptr, nullptr, nullptr, nullptr};
                ap[apn++] = {A.k.d, A.k.K, A.k.N, A.k.row_bytes, d_ak_, A.k.type,
                             x_attn_, nullptr, nullptr, nullptr, nullptr};
                ap[apn++] = {A.v.d, A.v.K, A.v.N, A.v.row_bytes, d_av_, A.v.type,
                             x_attn_, nullptr, nullptr, nullptr, nullptr};
                ap[apn++] = {A.idx_k.d, A.idx_k.K, A.idx_k.N, A.idx_k.row_bytes,
                             d_kraw_, A.idx_k.type, x_attn_, nullptr, nullptr, nullptr,
                             nullptr};
                ap[apn++] = {A.idx_proj.d, A.idx_proj.K, A.idx_proj.N,
                             A.idx_proj.row_bytes, d_iw_, A.idx_proj.type, x_attn_,
                             nullptr, nullptr, nullptr, nullptr};
                launch_gemv_group(ap, apn, s0);
                if (kv_fp16_) {
                    __half* kvh = kv_layer_half(L.attn_idx);
                    g0_kv_append_half_kernel<<<1, 256, 0, s0>>>(kvh, d_tp_, 0, d_ak_,
                                                                d_av_);
                } else {
                    float* kv = kv_layer(L.attn_idx);
                    g0_kv_append_kernel<<<1, 256, 0, s0>>>(kv, d_tp_, 0, d_ak_, d_av_);
                }
                float* ic = idx_layer(L.attn_idx);
                g0_layernorm_idx_kernel<<<1, 256, 0, s0>>>(
                    d_kraw_, A.idx_k_norm_w, A.idx_k_norm_b, 1, kIdxDim, neps, ic,
                    d_tp_);
                if (variant >= 1) {
                    layernorm_kernel<<<1, 256, 0, s0>>>(x_attn_, A.idx_q_norm_w,
                                                        A.idx_q_norm_b, kH, neps, d_qn_);
                    launch_gemv(A.idx_q_b, d_qn_, d_qi_, 1.f, 0.f, false, s0);
                    const float wscale = 1.0f / std::sqrt(float(kIdxDim * kIdxHeads));
                    scale_kernel<<<1, 32, 0, s0>>>(d_iw_, kIdxHeads, wscale);
                    g0_idx_score_kernel<1><<<(variant == 1 ? 128 : 1024), 256, 0, s0>>>(
                        ic, d_qi_, d_iw_, d_scores_, d_tp_);
                    if (variant == 1) {
                        const size_t smem = size_t(256 + kIdxTopK) * sizeof(int32_t);
                        g0_topk_single_m_kernel<<<1, 256, smem, s0>>>(
                            d_scores_, kIdxTopK, d_sel_, 1, d_tp_);
                    } else {
                        fast::attn::TopkWorkspace* ws = fast::attn::topk_ws_batch();
                        fast::attn::topk_init_m_kernel<<<1, 1, 0, s0>>>(ws, kIdxTopK, 1);
                        for (int shift = 56; shift >= 0; shift -= 8) {
                            fast::attn::topk_zero_hist_m_kernel<<<1, 256, 0, s0>>>(ws, 1);
                            g0_topk_hist_m_dyn_kernel<<<dim3(256, 1), 256, 0, s0>>>(
                                d_scores_, 1, shift, ws, d_tp_);
                            fast::attn::topk_choose_m_kernel<<<1, 1, 0, s0>>>(shift, ws, 1);
                        }
                        fast::attn::topk_zero_count_m_kernel<<<1, 1, 0, s0>>>(ws, 1);
                        g0_topk_compact_m_dyn_kernel<<<dim3(256, 1), 256, 0, s0>>>(
                            d_scores_, 1, ws, d_sel_, kIdxTopK, d_tp_);
                        fast::attn::topk_sort_m_kernel<<<1, 256,
                                                         size_t(kIdxTopK) * sizeof(int32_t),
                                                         s0>>>(d_sel_, kIdxTopK, 1);
                    }
                }
                if (kv_fp16_) {
                    const __half* kvh = kv_layer_half(L.attn_idx);
                    g0_attn_split_half_dyn_kernel<<<kQHeads * kAttnSplits, 32, 0, s0>>>(
                        kvh, d_sel_, d_aq_, d_attn_part_, kAttnSplits, d_tp_, 0);
                } else {
                    const float* kv = kv_layer(L.attn_idx);
                    g0_attn_split_dyn_kernel<<<kQHeads * kAttnSplits, 32, 0, s0>>>(
                        kv, d_sel_, d_aq_, d_attn_part_, kAttnSplits, d_tp_, 0);
                }
                attn_combine_kernel<<<kQHeads, 256, 0, s0>>>(d_attn_part_, kAttnSplits,
                                                             d_attn_out_);
                launch_gemv_single_streamed(A.out, d_attn_out_, update_, false, nullptr,
                                            streams_, L.hc_attn.mix, L.hc_attn.write, kH,
                                            s0);
            }
            if (L.has_ffn) {
                wide_read_rms_kernel<<<1, 256, 0, s0>>>(streams_, L.hc_ffn.read,
                                                        L.ffn_norm, kH, eps, x_ffn_);
                if (L.is_moe) {
                    const GpuMoe& G = L.moe;
                    launch_gemv(G.up_shexp, x_ffn_, d_eup_, 1.f, 0.f, true, s0);
                    launch_gemv(G.down_shexp, d_eup_, d_shared_, 1.f, 0.f, false, s0);
                    M5_CUDA_CHECK(cudaStreamWaitEvent(s0, ev_routed, 0));
                    rmsnorm_kernel<<<1, 256, 0, s0>>>(d_latent_acc_, G.routed_norm, kLatent,
                                                      eps, d_latent_acc_);
                    launch_gemv_single_streamed(G.latent_up, d_latent_acc_, update_, false,
                                                d_shared_, streams_, L.hc_ffn.mix,
                                                L.hc_ffn.write, kH, s0);
                } else {
                    const GpuDense& D = L.dense;
                    launch_gemv(D.up, x_ffn_, d_dense_hidden_, 1.f, 0.f, false, s0);
                    clamp_relu2_kernel<<<(kDenseFFN + 255) / 256, 256, 0, s0>>>(
                        d_dense_hidden_, kDenseFFN);
                    launch_gemv_single_streamed(D.down, d_dense_hidden_, update_, false,
                                                nullptr, streams_, L.hc_ffn.mix,
                                                L.hc_ffn.write, kH, s0);
                }
            }
            M5_CUDA_CHECK(cudaEventRecord(ev_ready, s0));
        }
        wide_read_rms_kernel<<<1, 256, 0, s0>>>(streams_, hc_head_read_, output_norm_, kH,
                                                eps, d_hnorm_);
        if (output_soa_)
            fast::head_argmax_soa(output_.d, output_.K, output_.N, d_hnorm_, 1, d_argmax_,
                                  s0);
        else
            fast::head_argmax(output_.type, output_.d, output_.K, output_.N,
                              output_.row_bytes, d_hnorm_, 1, d_argmax_, s0);
        g0_publish_out_kernel<<<1, 256, 0, s0>>>(d_hnorm_, d_argmax_, d_svc_, d_tp_, 1);
    }

    void g0_capture_batch_body(cudaStream_t s0, cudaStream_t s1, int M, int variant,
                               cudaEvent_t ev_ready, cudaEvent_t ev_rr,
                               cudaEvent_t ev_routed) {
        const auto& c = model_->cfg;
        const float eps = c.rms_eps;
        const float neps = c.norm_eps;
        g0_copy_params_kernel<<<1, 32, 0, s0>>>(d_tp_, d_tp_map_);
        const int emb_blocks = (M * 3 * kH + 255) / 256;
        g0_emb_map_kernel<<<emb_blocks, 256, 0, s0>>>(d_emb_bf16_, streams_b_, M);
        M5_CUDA_CHECK(cudaEventRecord(ev_ready, s0));
        for (int il = 0; il < c.n_layers; ++il) {
            const GpuLayer& L = layers_[size_t(il)];
            if (L.is_moe) {
                const GpuMoe& G = L.moe;
                M5_CUDA_CHECK(cudaStreamWaitEvent(s1, ev_ready, 0));
                wide_read_rms_batch_kernel<<<M, 256, 0, s1>>>(
                    streams_b_, L.hc_moe_read, G.pre_exp_norm, M, kH, eps, sc_vec_b_);
                M5_CUDA_CHECK(cudaEventRecord(ev_rr, s1));
                GemvBatchPiece rp[2] = {
                    {G.gate_inp.d, G.gate_inp.K, G.gate_inp.N, G.gate_inp.row_bytes,
                     glog_b_, G.gate_inp.type, sc_vec_b_},
                    {G.latent_down.d, G.latent_down.K, G.latent_down.N,
                     G.latent_down.row_bytes, latent_in_b_, G.latent_down.type,
                     sc_vec_b_},
                };
                launch_gemv_batch_pieces(rp, 2, M, s1);
                g0_router_topk_kernel<<<M, 512, 0, s1>>>(
                    d_svc_, il, M, glog_b_, G.bias_dev, latent_in_b_, c.routed_scale,
                    d_g0_scratch_);
                g0_moe_group_kernel<<<1, 128, 0, s1>>>(
                    d_svc_, d_tp_, il, M, d_slot_of_, pool_, d_slot_off_,
                    uint64_t(slot_bytes_), uint64_t(G.up_expert_bytes),
                    uint64_t(G.down_expert_bytes), G.up_exps.row_bytes,
                    G.down_exps.row_bytes, d_g0_scratch_);
                g0_launch_hits_dev(G, M, latent_in_b_, s1);
                g0_moe_reduce_kernel<<<1, 256, 0, s1>>>(edown_assign_, d_g0_scratch_,
                                                        d_svc_, d_tp_, il, M,
                                                        latent_acc_b_);
                M5_CUDA_CHECK(cudaEventRecord(ev_routed, s1));
                M5_CUDA_CHECK(cudaStreamWaitEvent(s0, ev_rr, 0));
            }
            wide_read_rms_batch_kernel<<<M, 256, 0, s0>>>(
                streams_b_, L.hc_attn.read, L.attn_norm, M, kH, eps, x_attn_b_);
            if (L.is_gdn) {
                const GpuGdn& g = L.gdn;
                GemvBatchPiece gp[6] = {
                    {g.q.d, g.q.K, g.q.N, g.q.row_bytes, gq_b_, g.q.type, x_attn_b_},
                    {g.k.d, g.k.K, g.k.N, g.k.row_bytes, gk_b_, g.k.type, x_attn_b_},
                    {g.v.d, g.v.K, g.v.N, g.v.row_bytes, gv_b_, g.v.type, x_attn_b_},
                    {g.gate.d, g.gate.K, g.gate.N, g.gate.row_bytes, ggate_b_,
                     g.gate.type, x_attn_b_},
                    {g.alpha.d, g.alpha.K, g.alpha.N, g.alpha.row_bytes, galpha_b_,
                     g.alpha.type, x_attn_b_},
                    {g.beta.d, g.beta.K, g.beta.N, g.beta.row_bytes, gbeta_b_,
                     g.beta.type, x_attn_b_},
                };
                launch_gemv_batch_pieces(gp, 6, M, s0);
                const int gi = L.gdp_idx;
                float* hist = hist_layer(gi);
                const int sf = int(state_floats());
                const int hf = int(hist_floats());
                copy_kernel<<<(sf + 255) / 256, 256, 0, s0>>>(state_layer(gi),
                                                              state_ckpt(gi, 0), sf);
                copy_kernel<<<(hf + 255) / 256, 256, 0, s0>>>(hist, hist_ckpt(gi, 0), hf);
                fast::gdn::gdn_core_batch(
                    state_layer(gi), gq_b_, gk_b_, gv_b_, g.conv, hist, ggate_b_,
                    galpha_b_, gbeta_b_, g.ssm_a, g.ssm_dt, g.norm, gorecur_b_, M,
                    state_ckpt(gi, 0), hist_ckpt(gi, 0), state_floats(), hist_floats(),
                    eps, s0);
                launch_gemv_batch(g.out.type, g.out.d, g.out.K, g.out.N, g.out.row_bytes,
                                  gorecur_b_, update_b_, M, false, nullptr, streams_b_,
                                  L.hc_attn.mix, L.hc_attn.write, kH, false, s0);
            } else {
                const GpuAttn& A = L.attn;
                GemvBatchPiece ap[5] = {
                    {A.q.d, A.q.K, A.q.N, A.q.row_bytes, aq_b_, A.q.type, x_attn_b_},
                    {A.k.d, A.k.K, A.k.N, A.k.row_bytes, ak_b_, A.k.type, x_attn_b_},
                    {A.v.d, A.v.K, A.v.N, A.v.row_bytes, av_b_, A.v.type, x_attn_b_},
                    {A.idx_k.d, A.idx_k.K, A.idx_k.N, A.idx_k.row_bytes, kraw_b_,
                     A.idx_k.type, x_attn_b_},
                    {A.idx_proj.d, A.idx_proj.K, A.idx_proj.N, A.idx_proj.row_bytes,
                     iw_b_, A.idx_proj.type, x_attn_b_},
                };
                launch_gemv_batch_pieces(ap, 5, M, s0);
                if (kv_fp16_) {
                    __half* kvh = kv_layer_half(L.attn_idx);
                    for (int t = 0; t < M; ++t)
                        g0_kv_append_half_kernel<<<1, 256, 0, s0>>>(
                            kvh, d_tp_, t, ak_b_ + size_t(t) * kHeadDim,
                            av_b_ + size_t(t) * kHeadDim);
                } else {
                    float* kv = kv_layer(L.attn_idx);
                    for (int t = 0; t < M; ++t)
                        g0_kv_append_kernel<<<1, 256, 0, s0>>>(
                            kv, d_tp_, t, ak_b_ + size_t(t) * kHeadDim,
                            av_b_ + size_t(t) * kHeadDim);
                }
                float* ic = idx_layer(L.attn_idx);
                g0_layernorm_idx_kernel<<<M, 256, 0, s0>>>(
                    kraw_b_, A.idx_k_norm_w, A.idx_k_norm_b, M, kIdxDim, neps, ic,
                    d_tp_);
                if (variant >= 1) {
                    layernorm_batch_kernel<<<M, 256, 0, s0>>>(
                        x_attn_b_, A.idx_q_norm_w, A.idx_q_norm_b, M, kH, neps, qn_b_);
                    launch_gemv_batch(A.idx_q_b.type, A.idx_q_b.d, A.idx_q_b.K,
                                      A.idx_q_b.N, A.idx_q_b.row_bytes, qn_b_, qi_b_, M,
                                      false, nullptr, nullptr, nullptr, nullptr, 0, false,
                                      s0);
                    const float wscale = 1.0f / std::sqrt(float(kIdxDim * kIdxHeads));
                    scale_kernel<<<(M * kIdxHeads + 31) / 32, 32, 0, s0>>>(
                        iw_b_, M * kIdxHeads, wscale);
                    const int nblk = (variant == 1 ? 128 : 1024);
                    if (M == 2)
                        g0_idx_score_kernel<2><<<nblk, 256, 0, s0>>>(ic, qi_b_, iw_b_,
                                                                    d_scores_b_, d_tp_);
                    else if (M == 3)
                        g0_idx_score_kernel<3><<<nblk, 256, 0, s0>>>(ic, qi_b_, iw_b_,
                                                                    d_scores_b_, d_tp_);
                    else
                        g0_idx_score_kernel<4><<<nblk, 256, 0, s0>>>(ic, qi_b_, iw_b_,
                                                                    d_scores_b_, d_tp_);
                    if (variant == 1) {
                        const size_t smem = size_t(256 + kIdxTopK) * sizeof(int32_t);
                        g0_topk_single_m_kernel<<<M, 256, smem, s0>>>(
                            d_scores_b_, kIdxTopK, d_sel_b_, M, d_tp_);
                    } else {
                        fast::attn::TopkWorkspace* ws = fast::attn::topk_ws_batch();
                        fast::attn::topk_init_m_kernel<<<M, 1, 0, s0>>>(ws, kIdxTopK, M);
                        for (int shift = 56; shift >= 0; shift -= 8) {
                            fast::attn::topk_zero_hist_m_kernel<<<M, 256, 0, s0>>>(ws, M);
                            g0_topk_hist_m_dyn_kernel<<<dim3(256, M), 256, 0, s0>>>(
                                d_scores_b_, M, shift, ws, d_tp_);
                            fast::attn::topk_choose_m_kernel<<<M, 1, 0, s0>>>(shift, ws, M);
                        }
                        fast::attn::topk_zero_count_m_kernel<<<M, 1, 0, s0>>>(ws, M);
                        g0_topk_compact_m_dyn_kernel<<<dim3(256, M), 256, 0, s0>>>(
                            d_scores_b_, M, ws, d_sel_b_, kIdxTopK, d_tp_);
                        fast::attn::topk_sort_m_kernel<<<M, 256,
                                                         size_t(kIdxTopK) * sizeof(int32_t),
                                                         s0>>>(d_sel_b_, kIdxTopK, M);
                    }
                }
                for (int t = 0; t < M; ++t) {
                    const int32_t* selp = d_sel_b_ + size_t(t) * kIdxTopK;
                    const float* qp = aq_b_ + size_t(t) * kQHeads * kHeadDim;
                    float* op = attn_out_b_ + size_t(t) * kQHeads * kHeadDim;
                    if (kv_fp16_) {
                        const __half* kvh = kv_layer_half(L.attn_idx);
                        g0_attn_split_half_dyn_kernel<<<kQHeads * kAttnSplits, 32, 0, s0>>>(
                            kvh, selp, qp, d_attn_part_, kAttnSplits, d_tp_, t);
                    } else {
                        const float* kv = kv_layer(L.attn_idx);
                        g0_attn_split_dyn_kernel<<<kQHeads * kAttnSplits, 32, 0, s0>>>(
                            kv, selp, qp, d_attn_part_, kAttnSplits, d_tp_, t);
                    }
                    attn_combine_kernel<<<kQHeads, 256, 0, s0>>>(d_attn_part_, kAttnSplits,
                                                                 op);
                }
                launch_gemv_batch(A.out.type, A.out.d, A.out.K, A.out.N, A.out.row_bytes,
                                  attn_out_b_, update_b_, M, false, nullptr, streams_b_,
                                  L.hc_attn.mix, L.hc_attn.write, kH, false, s0);
            }
            if (L.has_ffn) {
                wide_read_rms_batch_kernel<<<M, 256, 0, s0>>>(
                    streams_b_, L.hc_ffn.read, L.ffn_norm, M, kH, eps, x_ffn_b_);
                if (L.is_moe) {
                    const GpuMoe& G = L.moe;
                    launch_gemv_batch(G.up_shexp.type, G.up_shexp.d, G.up_shexp.K,
                                      G.up_shexp.N, G.up_shexp.row_bytes, x_ffn_b_,
                                      shared_hid_b_, M, true, nullptr, nullptr, nullptr,
                                      nullptr, 0, true, s0);
                    launch_gemv_batch(G.down_shexp.type, G.down_shexp.d, G.down_shexp.K,
                                      G.down_shexp.N, G.down_shexp.row_bytes,
                                      shared_hid_b_, shared_b_, M, false, nullptr, nullptr,
                                      nullptr, nullptr, 0, true, s0);
                    M5_CUDA_CHECK(cudaStreamWaitEvent(s0, ev_routed, 0));
                    rmsnorm_batch_kernel<<<M, 256, 0, s0>>>(
                        latent_acc_b_, G.routed_norm, M, kLatent, eps, latent_acc_b_);
                    launch_gemv_batch(G.latent_up.type, G.latent_up.d, G.latent_up.K,
                                      G.latent_up.N, G.latent_up.row_bytes, latent_acc_b_,
                                      routed_b_, M, false, shared_b_, streams_b_,
                                      L.hc_ffn.mix, L.hc_ffn.write, kH, false, s0);
                } else {
                    const GpuDense& D = L.dense;
                    launch_gemv_batch(D.up.type, D.up.d, D.up.K, D.up.N, D.up.row_bytes,
                                      x_ffn_b_, dense_hid_b_, M, true, nullptr, nullptr,
                                      nullptr, nullptr, 0, true, s0);
                    launch_gemv_batch(D.down.type, D.down.d, D.down.K, D.down.N,
                                      D.down.row_bytes, dense_hid_b_, update_b_, M, false,
                                      nullptr, streams_b_, L.hc_ffn.mix, L.hc_ffn.write,
                                      kH, false, s0);
                }
            }
            M5_CUDA_CHECK(cudaEventRecord(ev_ready, s0));
        }
        wide_read_rms_batch_kernel<<<M, 256, 0, s0>>>(
            streams_b_, hc_head_read_, output_norm_, M, kH, eps, hnorm_b_);
        if (output_soa_)
            fast::head_argmax_soa(output_.d, output_.K, output_.N, hnorm_b_, M, d_argmax_,
                                  s0);
        else
            fast::head_argmax(output_.type, output_.d, output_.K, output_.N,
                              output_.row_bytes, hnorm_b_, M, d_argmax_, s0);
        g0_publish_out_kernel<<<1, 256, 0, s0>>>(hnorm_b_, d_argmax_, d_svc_, d_tp_, M);
    }

    cudaGraphExec_t g0_capture_one(bool token, int M, int variant) {
        cudaEvent_t ev_ready = nullptr, ev_rr = nullptr, ev_routed = nullptr;
        M5_CUDA_CHECK(cudaEventCreateWithFlags(&ev_ready, cudaEventDisableTiming));
        M5_CUDA_CHECK(cudaEventCreateWithFlags(&ev_rr, cudaEventDisableTiming));
        M5_CUDA_CHECK(cudaEventCreateWithFlags(&ev_routed, cudaEventDisableTiming));
        M5_CUDA_CHECK(cudaStreamBeginCapture(gw_s0_, cudaStreamCaptureModeThreadLocal));
        if (token)
            g0_capture_token_body(gw_s0_, gw_s1_, variant, ev_ready, ev_rr, ev_routed);
        else
            g0_capture_batch_body(gw_s0_, gw_s1_, M, variant, ev_ready, ev_rr,
                                  ev_routed);
        cudaGraph_t graph = nullptr;
        M5_CUDA_CHECK(cudaStreamEndCapture(gw_s0_, &graph));
        cudaGraphExec_t exec = nullptr;
        const cudaError_t err = cudaGraphInstantiate(&exec, graph, 0);
        cudaGraphDestroy(graph);
        cudaEventDestroy(ev_ready);
        cudaEventDestroy(ev_rr);
        cudaEventDestroy(ev_routed);
        M5_CUDA_CHECK(err);
        return exec;
    }

    void g0_setup() {
        graph_enabled_ = m5_cuda_graph_g0_enabled();
        if (!graph_enabled_) {
            if (std::getenv("M5_GRAPH_DEBUG")) std::fprintf(stderr, "G0_SETUP disabled\n");
            return;
        }
        graph_eligible_ = !kv_ram_ && host_avx512_ && !admit_misses_ &&
                          !adaptive_admit_requested_ && !skip_cpu_miss_ &&
                          fast_kernels_enabled() && fast_head_enabled() && two_stream_ &&
                          moe_stream_ != nullptr && cache_cap_ > 0 &&
                          cache_cap_ >= kMaxBatch * kTopK && kv_mode_ != 2 &&
                          !col_tile_enabled_ && !q4t_enabled() && !debug_layers_ && !debug_l0_ &&
                          !debug_attn_ && !debug_moe_ && !debug_dedup_ && !prof_enabled_ &&
                          (output_.head_soa || output_.type == T_Q4_K) &&
                          model_->embed.row_bytes == size_t(kH) * 2 &&
                          output_.d != nullptr;
        if (graph_eligible_) {
            for (const auto& L : layers_) {
                if (!L.is_moe) continue;
                const uint32_t ut = L.moe.up_exps.type, dt = L.moe.down_exps.type;
                auto oktype = [](uint32_t t) {
                    return t == T_IQ3_S || t == T_IQ3_XXS || t == T_IQ2_S ||
                           t == T_IQ2_XS || t == T_IQ2_XXS;
                };
                if (!oktype(ut) || !oktype(dt)) graph_eligible_ = false;
            }
        }
        if (std::getenv("M5_GRAPH_DEBUG"))
            std::fprintf(stderr,
                         "G0_SETUP eligible=%d host_miss=%d avx=%d admit=%d fast=%d "
                         "two_stream=%d cache_cap=%d kv_mode=%d col_tile=%d\n",
                         int(graph_eligible_), int(host_miss_), int(host_avx512_),
                         int(admit_misses_ || adaptive_admit_requested_),
                         int(fast_kernels_enabled()), int(two_stream_), cache_cap_,
                         kv_mode_, int(col_tile_enabled_));
        if (!graph_eligible_) return;
        h_tp_ = alloc_mapped_host<M5StepParams>(1, &d_tp_map_);
        std::memset(h_tp_, 0, sizeof(M5StepParams));
        d_tp_ = alloc_dev<M5StepParams>(1);
        h_svc_ = alloc_mapped_host<M5MoeService>(1, &d_svc_);
        std::memset(h_svc_, 0, sizeof(M5MoeService));
        h_emb_bf16_ = alloc_mapped_host<uint16_t>(size_t(kMaxBatch) * kH, &d_emb_bf16_);
        d_slot_of_ = alloc_dev<int16_t>(size_t(model_->cfg.n_layers) * kExperts);
        M5_CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&h_slot_of_pin_),
                                    size_t(model_->cfg.n_layers) * kExperts *
                                        sizeof(int16_t),
                                    cudaHostAllocDefault));
        d_g0_scratch_ = alloc_dev<G0MoeScratch>(1);
        M5_CUDA_CHECK(cudaStreamCreateWithFlags(&gw_s0_, cudaStreamNonBlocking));
        M5_CUDA_CHECK(cudaStreamCreateWithFlags(&gw_s1_, cudaStreamNonBlocking));
        M5_CUDA_CHECK(cudaStreamCreateWithFlags(&svc_stream_, cudaStreamNonBlocking));
        slot_table_dirty_ = true;
    }

    void g0_build_all() {
        if (!graph_eligible_) return;
        // Warm lazy static buffers inside fast kernels before capture.
        (void)fast::attn::topk_ws_batch();
        if (output_soa_)
            fast::head_argmax_soa(output_.d, output_.K, output_.N, d_hnorm_, 4,
                                  d_argmax_, 0);
        else
            fast::head_argmax(output_.type, output_.d, output_.K, output_.N,
                              output_.row_bytes, d_hnorm_, 4, d_argmax_, 0);
        M5_CUDA_CHECK(cudaDeviceSynchronize());
        const auto tcap0 = std::chrono::steady_clock::now();
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        g_tok_.low = g0_capture_one(true, 1, 0);
        g_tok_.mid = g0_capture_one(true, 1, 1);
        g_tok_.long_ = g0_capture_one(true, 1, 2);
        if (spec_batch_ > 0) {
            for (int m = 2; m <= 4; ++m) {
                g_bat_[m].low = g0_capture_one(false, m, 0);
                g_bat_[m].mid = g0_capture_one(false, m, 1);
                g_bat_[m].long_ = g0_capture_one(false, m, 2);
            }
        }
        M5_CUDA_CHECK(cudaDeviceSynchronize());
        if (std::getenv("M5_GRAPH_DEBUG")) {
            size_t free_a = 0, total_a = 0;
            cudaMemGetInfo(&free_a, &total_a);
            const double cap_s = std::chrono::duration<double>(
                                     std::chrono::steady_clock::now() - tcap0)
                                     .count();
            std::fprintf(stderr,
                         "G0_BUILD graphs=%d capture_s=%.3f vram_delta_mib=%.2f\n",
                         spec_batch_ > 0 ? 12 : 3, cap_s,
                         double(free_b - free_a) / (1024.0 * 1024.0));
        }
    }

    bool g0_forward_token(uint32_t token_id, bool need_logits) {
        if (!graph_eligible_ || !host_miss_ || admit_misses_ ||
            adaptive_admit_requested_ || need_logits)
            return false;
        if (pos_ >= max_ctx_) throw std::runtime_error("M5Gpu: context overflow");
        const int nctx = pos_ + 1;
        const int variant = (nctx <= kIdxTopK) ? 0 : (nctx < 32768 ? 1 : 2);
        cudaGraphExec_t ex = variant == 0 ? g_tok_.low
                                          : (variant == 1 ? g_tok_.mid : g_tok_.long_);
        if (!ex) return false;
        if (std::getenv("M5_GRAPH_DEBUG"))
            std::fprintf(stderr, "G0_TOKEN pos=%d variant=%d seq=%u\n", pos_, variant,
                         g_seq_ + 1);
        g0_ensure_slot_table();
        std::memcpy(h_emb_bf16_,
                    model_->embed.data + uint64_t(token_id) * model_->embed.row_bytes,
                    size_t(kH) * 2);
        const uint32_t seq = ++g_seq_;
        h_tp_->base_pos = pos_;
        h_tp_->nctx_max = nctx;
        h_tp_->seq = int(seq & 0x1FFFFFFu);
        h_tp_->pad = 0;
        std::atomic_thread_fence(std::memory_order_release);
        const bool dbg = std::getenv("M5_G0_PROF") != nullptr;
        const auto tg0 = std::chrono::steady_clock::now();
        M5_CUDA_CHECK(cudaGraphLaunch(ex, 0));
        g0_service_forward(1, false, false, h_tp_->seq, d_latent_in_);
        if (dbg)
            std::fprintf(stderr, "G0_TOK pos=%d wall_ms=%.2f\n", pos_,
                         std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - tg0)
                             .count());
        last_argmax_ = h_svc_->out_argmax[0];
        last_hidden_rows_ = 1;
        last_hidden_is_batch_ = false;
        last_hidden_pinned_ = true;
        ++pos_;
        note_committed_tokens(1);
        return true;
    }

    bool g0_forward_batch(const uint32_t* tokens, int M, bool speculative,
                          bool all_logits) {
        if (!graph_eligible_ || !host_miss_ || admit_misses_ ||
            adaptive_admit_requested_ || !speculative || all_logits)
            return false;
        if (M < 2 || M > 4) return false;
        if (!gdp_ckpt_) return false;
        if (pos_ + M > max_ctx_) throw std::runtime_error("M5Gpu: context overflow");
        const int nctx_max = pos_ + M;
        const int variant = (nctx_max <= kIdxTopK) ? 0 : (nctx_max < 32768 ? 1 : 2);
        GraphEntry& ge = g_bat_[M];
        cudaGraphExec_t ex =
            variant == 0 ? ge.low : (variant == 1 ? ge.mid : ge.long_);
        if (!ex) return false;
        if (std::getenv("M5_GRAPH_DEBUG"))
            std::fprintf(stderr, "G0_BATCH M=%d pos=%d variant=%d seq=%u\n", M, pos_,
                         variant, g_seq_ + 1);
        g0_ensure_slot_table();
        for (int t = 0; t < M; ++t) {
            std::memcpy(h_emb_bf16_ + size_t(t) * kH,
                        model_->embed.data +
                            uint64_t(tokens[t]) * model_->embed.row_bytes,
                        size_t(kH) * 2);
        }
        const size_t route_dim = layers_.size() * size_t(kExperts);
        const bool collect_routes = !route_counts_.empty() &&
                                    batch_route_delta_.size() >= size_t(M) * route_dim;
        if (collect_routes)
            std::fill(batch_route_delta_.begin(),
                      batch_route_delta_.begin() + size_t(M) * route_dim, 0u);
        batch_route_delta_valid_ = false;
        const uint32_t seq = ++g_seq_;
        h_tp_->base_pos = pos_;
        h_tp_->nctx_max = nctx_max;
        h_tp_->seq = int(seq & 0x1FFFFFFu);
        h_tp_->pad = 0;
        std::atomic_thread_fence(std::memory_order_release);
        M5_CUDA_CHECK(cudaGraphLaunch(ex, 0));
        g0_service_forward(M, true, collect_routes, h_tp_->seq, latent_in_b_);
        batch_argmax_.assign(h_svc_->out_argmax, h_svc_->out_argmax + M);
        last_batch_m_ = M;
        last_batch_base_ = pos_;
        last_hidden_rows_ = M;
        last_hidden_is_batch_ = true;
        last_hidden_pinned_ = true;
        if (collect_routes) batch_route_delta_valid_ = true;
        if (promote_enabled_ && host_miss_ && !promote_batch_delta_.empty())
            promote_batch_delta_valid_ = true;
        return true;
    }

    const float* upload_floats(const float* src, size_t n) {
        float* d = alloc_f32(n);
        M5_CUDA_CHECK(cudaMemcpy(d, src, n * sizeof(float), cudaMemcpyHostToDevice));
        return d;
    }

    const float* upload_f32(const M5Tensor& t) {
        if (t.type != T_F32) throw std::runtime_error("upload_f32: tensor not F32");
        const size_t n = size_t(t.nbytes / 4);
        float* d = alloc_f32(n);
        M5_CUDA_CHECK(cudaMemcpy(d, t.data, t.nbytes, cudaMemcpyHostToDevice));
        return d;
    }

    DevMat upload_mat(const M5Tensor& t) {
        DevMat m;
        m.type = t.type;
        m.K = t.ne0;
        m.N = t.ne1;
        m.row_bytes = t.row_bytes;
        m.bytes = t.nbytes;
        if (q4t_enabled() && q81::q4t_supported(t.type, t.ne0, t.ne1)) {
            uint8_t* src = nullptr;
            M5_CUDA_CHECK(cudaMalloc(&src, size_t(t.nbytes)));
            M5_CUDA_CHECK(cudaMemcpy(src, t.data, size_t(t.nbytes), cudaMemcpyHostToDevice));
            void* dst = nullptr;
            M5_CUDA_CHECK(cudaMalloc(&dst, size_t(t.nbytes)));
            q81::q4t_repack(t.type, src, reinterpret_cast<uint8_t*>(dst), t.ne0, t.ne1,
                            t.row_bytes, 0);
            M5_CUDA_CHECK(cudaStreamSynchronize(0));
            M5_CUDA_CHECK(cudaGetLastError());
            M5_CUDA_CHECK(cudaFree(src));
            allocs_.push_back(dst);
            m.d = reinterpret_cast<const uint8_t*>(dst);
            return m;
        }
        const uint64_t prb = fast::packed::packable(t.type)
                                 ? uint64_t(fast::packed::packed_row_bytes(t.type, t.ne0))
                                 : 0;
        if (prb > 0 && dense_type_packed(t.type, t.ne0)) {
            const size_t pbytes = size_t(prb) * size_t(t.ne1);
            uint8_t* src = nullptr;
            M5_CUDA_CHECK(cudaMalloc(&src, size_t(t.nbytes)));
            M5_CUDA_CHECK(cudaMemcpy(src, t.data, size_t(t.nbytes), cudaMemcpyHostToDevice));
            void* dst = nullptr;
            M5_CUDA_CHECK(cudaMalloc(&dst, pbytes));
            fast::packed::pack_tensor_async(t.type, src, t.ne0, t.ne1, t.row_bytes,
                                            reinterpret_cast<uint8_t*>(dst), 0);
            M5_CUDA_CHECK(cudaStreamSynchronize(0));
            M5_CUDA_CHECK(cudaGetLastError());
            M5_CUDA_CHECK(cudaFree(src));
            allocs_.push_back(dst);
            m.d = reinterpret_cast<const uint8_t*>(dst);
            m.row_bytes = prb;
            m.bytes = pbytes;
            m.packed = true;
            return m;
        }
        void* p = nullptr;
        M5_CUDA_CHECK(cudaMalloc(&p, t.nbytes));
        allocs_.push_back(p);
        M5_CUDA_CHECK(cudaMemcpy(p, t.data, t.nbytes, cudaMemcpyHostToDevice));
        m.d = reinterpret_cast<const uint8_t*>(p);
        return m;
    }

    static DevMat host_mat(const M5Tensor& t) {
        DevMat m;
        m.type = t.type;
        m.K = t.ne0;
        m.N = t.ne1;
        m.row_bytes = t.row_bytes;
        m.bytes = t.nbytes;
        m.d = nullptr;
        return m;
    }

    void launch_gemv(const DevMat& m, const float* x, float* y, float alpha = 1.f,
                     float beta = 0.f, bool act = false, cudaStream_t stream = 0) {
        if (q4t_enabled() && !m.packed && q81::q4t_supported(m.type, m.K, m.N)) {
            Q4TPieceIn q{};
            q.W = m.d; q.K = m.K; q.N = m.N; q.rb = m.row_bytes; q.y = y; q.type = m.type;
            q.x = x; q.alpha = alpha; q.beta = beta;
            q4t_gemv_all(&q, 1, 1, 0, act, stream);
            return;
        }
        if (m.packed && fast_kernels_enabled()) {
            fast::packed::packed_gemv_raw(m.type, m.d, m.K, m.N, m.row_bytes, x, y,
                                          alpha, beta, act, stream);
            return;
        }
        launch_gemv_raw(m.type, m.d, m.K, m.N, m.row_bytes, x, y, alpha, beta, act,
                        stream);
    }

    void* kv_bytes_layer(int ai) {
        if (kv_vmm_) return kv_vmm_->layer_ptr(ai);
        return nullptr;
    }
    float* kv_layer(int ai) { return reinterpret_cast<float*>(kv_bytes_layer(ai)); }
    __half* kv_layer_half(int ai) { return reinterpret_cast<__half*>(kv_bytes_layer(ai)); }
    uint8_t* kv_layer_k8v4(int ai) {
        return static_cast<uint8_t*>(kv_bytes_layer(ai));
    }
    float* idx_layer(int ai) {
        if (idx_vmm_) return reinterpret_cast<float*>(idx_vmm_->layer_ptr(ai));
        return nullptr;
    }
    uint8_t* idx_layer_q(int ai) {
        if (idx_vmm_) return reinterpret_cast<uint8_t*>(idx_vmm_->layer_ptr(ai));
        return nullptr;
    }
    size_t kv_cache_bytes() const {
        return size_t(na_) * size_t(max_ctx_) * size_t(kv_row_bytes_);
    }
    size_t idx_cache_bytes() const {
        return size_t(na_) * size_t(max_ctx_) * size_t(idx_row_bytes_);
    }
    // Ensure profile/state helpers for host-handoff slicing (host pinned layout
    // stays [layer][max_ctx][row_bytes]).
    size_t kv_host_layer_stride() const { return size_t(max_ctx_) * size_t(kv_row_bytes_); }
    size_t idx_host_layer_stride() const { return size_t(max_ctx_) * size_t(idx_row_bytes_); }
    // Device layer stride (VMM arenas align each layer to a 2 MiB chunk).
    size_t kv_dev_layer_stride() const {
        if (na_ > 1 && kv_vmm_) {
            const uintptr_t a = reinterpret_cast<uintptr_t>(kv_vmm_->layer_ptr(0));
            const uintptr_t b = reinterpret_cast<uintptr_t>(kv_vmm_->layer_ptr(1));
            if (b > a) return size_t(b - a);
        }
        return kv_host_layer_stride();
    }
    size_t idx_dev_layer_stride() const {
        if (na_ > 1 && idx_vmm_) {
            const uintptr_t a = reinterpret_cast<uintptr_t>(idx_vmm_->layer_ptr(0));
            const uintptr_t b = reinterpret_cast<uintptr_t>(idx_vmm_->layer_ptr(1));
            if (b > a) return size_t(b - a);
        }
        return idx_host_layer_stride();
    }
    float* state_layer(int gi) { return gdp_state_ + size_t(gi) * kNG * kVD * kKD; }
    float* hist_layer(int gi) { return conv_hist_ + size_t(gi) * 3 * kConvCh; }
    size_t state_floats() const { return size_t(kNG) * kVD * kKD; }
    size_t hist_floats() const { return size_t(3) * kConvCh; }
    float* state_ckpt(int gi, int slot) {
        return gdp_ckpt_ + (size_t(gi) * (kMaxBatch + 1) + slot) * state_floats();
    }
    float* hist_ckpt(int gi, int slot) {
        return hist_ckpt_ + (size_t(gi) * (kMaxBatch + 1) + slot) * hist_floats();
    }

    void prof_mark(const char* tag) {
        if (prof_active_ && prof_n_ < int(prof_ev_.size())) {
            cudaEventRecord(prof_ev_[size_t(prof_n_)], 0);
            prof_tag_[size_t(prof_n_)] = tag;
            ++prof_n_;
        }
    }

    double dev_sum(const float* d, int n) {
        sum_debug_kernel<<<1, 256>>>(d, n, d_dbg_);
        double v = 0.0;
        M5_CUDA_CHECK(cudaMemcpy(&v, d_dbg_, sizeof(double), cudaMemcpyDeviceToHost));
        return v;
    }

    void print_dbg0(const char* label, const char* rest, double v) {
        std::printf("GPU0 %s %.6f%s\n", label, v, rest);
    }

    int cache_lookup_or_load(int layer, int expert, const GpuLayer& gl, const M5Layer& ml) {
        const uint64_t key = (uint64_t(uint32_t(layer)) << 32) | uint32_t(expert);
        auto it = slot_map_.find(key);
        if (it != slot_map_.end()) {
            const int slot = it->second;
            slot_stamp_[size_t(slot)] = ++cache_clock_;
            ++cache_hits_;
            return slot;
        }
        ++cache_misses_;
        const int s0 = layer_slot_begin(layer);
        const int cap_l = layer_slot_cap(layer);
        if (s0 < 0 || cap_l <= 0)
            throw std::runtime_error("cache_lookup_or_load: no partition for layer");
        const int s1 = s0 + cap_l;
        int slot = -1;
        for (int s = s0; s < s1; ++s) {
            if (!slot_pinned_[size_t(s)] && slot_layer_[size_t(s)] < 0 &&
                slot_stage_[size_t(s)] < 0 && slot_ready_[size_t(s)]) {
                slot = s;
                break;
            }
        }
        if (slot < 0) {
            uint64_t best = ~uint64_t(0);
            for (int s = s0; s < s1; ++s) {
                if (slot_pinned_[size_t(s)]) continue;
                if (slot_stage_[size_t(s)] >= 0 || !slot_ready_[size_t(s)]) continue;
                if (slot_stamp_[size_t(s)] < best) {
                    best = slot_stamp_[size_t(s)];
                    slot = s;
                }
            }
            if (slot < 0)
                throw std::runtime_error("cache_lookup_or_load: no dynamic victim");
            const uint64_t old_key =
                (uint64_t(uint32_t(slot_layer_[size_t(slot)])) << 32) |
                uint32_t(slot_expert_[size_t(slot)]);
            slot_map_.erase(old_key);
        }
        const M5Tensor& up = ml.moe.up_exps;
        const M5Tensor& down = ml.moe.down_exps;
        const uint64_t up_b = gl.moe.up_expert_bytes;
        const uint64_t down_b = gl.moe.down_expert_bytes;
        uint8_t* dst = slot_ptr(slot);
        const int st = stage_next_++ & (kStageCount - 1);
        if (stage_used_[st]) {
            M5_CUDA_CHECK(cudaEventSynchronize(stage_ev_[st]));
        }
        uint8_t* hbuf = stage_buf_[st];
        std::memcpy(hbuf, up.data + uint64_t(expert) * up.expert_stride(), size_t(up_b));
        std::memcpy(hbuf + up_b, down.data + uint64_t(expert) * down.expert_stride(),
                    size_t(down_b));
        slot_h2d_async(layer, st, dst, hbuf, up_b, down_b, 0);
        M5_CUDA_CHECK(cudaEventRecord(stage_ev_[st], 0));
        stage_used_[st] = true;
        slot_map_[key] = slot;
        slot_table_dirty_ = true;
        slot_layer_[size_t(slot)] = layer;
        slot_expert_[size_t(slot)] = expert;
        slot_stamp_[size_t(slot)] = ++cache_clock_;
        slot_stage_[size_t(slot)] = -1;
        slot_ready_[size_t(slot)] = 1;
        return slot;
    }

    // ---- host-miss async admission helpers ----
    int admit_stage_acquire() {
        int st = admit_next_++ & (kAdmitStages - 1);
        if (admit_slot_[st] >= 0) {
            M5_CUDA_CHECK(cudaEventSynchronize(admit_ev_[st]));
            const int s = admit_slot_[st];
            slot_ready_[size_t(s)] = 1;
            slot_stage_[size_t(s)] = -1;
            admit_slot_[st] = -1;
        }
        return st;
    }

    // Find a ready, non-pending LRU victim (not used in current layer) inside
    // the layer's own quant-aware slot partition.
    int cache_alloc_slot(int layer, uint64_t layer_start_clock) {
        const int s0 = layer_slot_begin(layer);
        const int cap_l = layer_slot_cap(layer);
        if (s0 < 0 || cap_l <= 0) return -1;
        const int s1 = s0 + cap_l;
        for (int s = s0; s < s1; ++s) {
            if (!slot_pinned_[size_t(s)] && slot_layer_[size_t(s)] < 0 &&
                slot_stage_[size_t(s)] < 0 && slot_ready_[size_t(s)])
                return s;
        }
        int best = -1;
        uint64_t best_stamp = ~uint64_t(0);
        for (int s = s0; s < s1; ++s) {
            if (slot_pinned_[size_t(s)]) continue;
            if (slot_stage_[size_t(s)] >= 0) continue;
            if (!slot_ready_[size_t(s)]) continue;
            if (slot_stamp_[size_t(s)] >= layer_start_clock) continue;
            if (slot_stamp_[size_t(s)] < best_stamp) {
                best_stamp = slot_stamp_[size_t(s)];
                best = s;
            }
        }
        if (best < 0) {
            // fallback: any ready dynamic slot (should be rare)
            for (int s = s0; s < s1; ++s) {
                if (slot_pinned_[size_t(s)]) continue;
                if (slot_stage_[size_t(s)] < 0 && slot_ready_[size_t(s)] &&
                    slot_stamp_[size_t(s)] < best_stamp) {
                    best_stamp = slot_stamp_[size_t(s)];
                    best = s;
                }
            }
            if (best < 0) throw std::runtime_error("cache_alloc_slot: no victim");
        }
        const uint64_t old_key = (uint64_t(uint32_t(slot_layer_[size_t(best)])) << 32) |
                                 uint32_t(slot_expert_[size_t(best)]);
        slot_map_.erase(old_key);
        return best;
    }

    int cache_try_hit(int layer, int expert) {
        const uint64_t key = (uint64_t(uint32_t(layer)) << 32) | uint32_t(expert);
        auto it = slot_map_.find(key);
        if (it == slot_map_.end()) return -1;
        const int slot = it->second;
        if (!slot_ready_[size_t(slot)]) {
            const int st = slot_stage_[size_t(slot)];
            if (st < 0) return -1;
            const cudaError_t q = cudaEventQuery(admit_ev_[st]);
            if (q == cudaSuccess) {
                slot_ready_[size_t(slot)] = 1;
                slot_stage_[size_t(slot)] = -1;
                admit_slot_[st] = -1;
            } else if (q == cudaErrorNotReady) {
                return -1;
            } else {
                M5_CUDA_CHECK(q);
            }
        }
        slot_stamp_[size_t(slot)] = ++cache_clock_;
        return slot;
    }

    void cache_admit_async(int layer, int expert, const GpuLayer& gl, const M5Layer& ml,
                           uint64_t layer_start_clock) {
        const uint64_t key = (uint64_t(uint32_t(layer)) << 32) | uint32_t(expert);
        if (slot_map_.find(key) != slot_map_.end()) return;  // already resident/pending
        const int slot = cache_alloc_slot(layer, layer_start_clock);
        if (slot < 0) return;
        const int st = admit_stage_acquire();
        const M5Tensor& up = ml.moe.up_exps;
        const M5Tensor& down = ml.moe.down_exps;
        const uint64_t up_b = gl.moe.up_expert_bytes;
        const uint64_t down_b = gl.moe.down_expert_bytes;
        uint8_t* hbuf = admit_buf_[st];
        std::memcpy(hbuf, up.data + uint64_t(expert) * up.expert_stride(), size_t(up_b));
        std::memcpy(hbuf + up_b, down.data + uint64_t(expert) * down.expert_stride(),
                    size_t(down_b));
        uint8_t* dst = slot_ptr(slot);
        M5_CUDA_CHECK(cudaMemcpyAsync(dst, hbuf, size_t(up_b + down_b),
                                      cudaMemcpyHostToDevice, copy_stream_));
        M5_CUDA_CHECK(cudaEventRecord(admit_ev_[st], copy_stream_));
        admit_slot_[st] = slot;
        slot_map_[key] = slot;
        slot_table_dirty_ = true;
        slot_layer_[size_t(slot)] = layer;
        slot_expert_[size_t(slot)] = expert;
        slot_stamp_[size_t(slot)] = ++cache_clock_;
        slot_stage_[size_t(slot)] = st;
        slot_ready_[size_t(slot)] = 0;
    }

    void adaptive_worker_loop() {
        cudaSetDevice(adaptive_device_);
        for (;;) {
            AdmitTask t{};
            {
                std::unique_lock<std::mutex> lk(adaptive_mu_);
                adaptive_cv_.wait(lk, [&] {
                    return adaptive_stop_ || !adaptive_tasks_.empty();
                });
                if (adaptive_stop_) return;
                t = adaptive_tasks_.front();
                adaptive_tasks_.pop_front();
            }
            std::memcpy(adaptive_worker_buf_, t.up, size_t(t.up_b));
            std::memcpy(adaptive_worker_buf_ + t.up_b, t.down, size_t(t.down_b));
            // Ensure prior stream-0 mixer and stream-1 routed-MoE kernels
            // (including reads of the evicted slot) complete before
            // overwriting it on copy_stream_.
            cudaEventRecord(adaptive_hazard_ev_, 0);
            cudaStreamWaitEvent(copy_stream_, adaptive_hazard_ev_, 0);
            if (adaptive_hazard_moe_ev_) {
                cudaEventRecord(adaptive_hazard_moe_ev_, moe_stream_);
                cudaStreamWaitEvent(copy_stream_, adaptive_hazard_moe_ev_, 0);
            }
            cudaMemcpyAsync(t.dst, adaptive_worker_buf_, size_t(t.up_b + t.down_b),
                            cudaMemcpyHostToDevice, copy_stream_);
            cudaStreamSynchronize(copy_stream_);
            {
                std::lock_guard<std::mutex> lk(adaptive_mu_);
                adaptive_done_.push_back(t.slot);
            }
        }
    }

    void start_adaptive_worker() {
        if (adaptive_worker_started_ || !adaptive_admit_requested_ || cache_cap_ <= 0) return;
        M5_CUDA_CHECK(cudaGetDevice(&adaptive_device_));
        M5_CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&adaptive_worker_buf_),
                                     slot_bytes_));
        M5_CUDA_CHECK(cudaEventCreateWithFlags(&adaptive_hazard_ev_,
                                               cudaEventDisableTiming));
        if (moe_stream_)
            M5_CUDA_CHECK(cudaEventCreateWithFlags(&adaptive_hazard_moe_ev_,
                                                   cudaEventDisableTiming));
        adaptive_stop_ = false;
        adaptive_worker_ = std::thread([this] { adaptive_worker_loop(); });
        adaptive_worker_started_ = true;
    }

    void stop_adaptive_worker() {
        if (!adaptive_worker_started_) return;
        {
            std::lock_guard<std::mutex> lk(adaptive_mu_);
            adaptive_stop_ = true;
            adaptive_tasks_.clear();
        }
        adaptive_cv_.notify_all();
        if (adaptive_worker_.joinable()) adaptive_worker_.join();
        adaptive_worker_started_ = false;
        if (adaptive_hazard_ev_) { cudaEventDestroy(adaptive_hazard_ev_); adaptive_hazard_ev_ = nullptr; }
        if (adaptive_hazard_moe_ev_) { cudaEventDestroy(adaptive_hazard_moe_ev_); adaptive_hazard_moe_ev_ = nullptr; }
        if (adaptive_worker_buf_) { cudaFreeHost(adaptive_worker_buf_); adaptive_worker_buf_ = nullptr; }
    }

    void poll_adaptive_admissions() {
        if (!adaptive_worker_started_) return;
        std::deque<int> done;
        {
            std::lock_guard<std::mutex> lk(adaptive_mu_);
            done.swap(adaptive_done_);
        }
        for (int slot : done) {
            if (slot >= 0 && slot < cache_cap_) {
                slot_ready_[size_t(slot)] = 1;
                slot_stage_[size_t(slot)] = -1;
            }
        }
    }

    void maybe_admit_miss(int layer, int expert, const GpuLayer& L, const M5Layer& ML,
                          uint64_t layer_start_clock) {
        if (!adaptive_admit_ || !adaptive_worker_started_ || cache_cap_ <= 0) return;
        const uint64_t key = (uint64_t(uint32_t(layer)) << 32) | uint32_t(expert);
        if (slot_map_.find(key) != slot_map_.end()) return;
        uint32_t& cnt = miss_counts_[size_t(layer) * kExperts + size_t(expert)];
        ++cnt;
        if (cnt < uint32_t(admit_threshold_)) return;
        {
            std::lock_guard<std::mutex> lk(adaptive_mu_);
            if (adaptive_tasks_.size() >= 64) return;
        }
        const int s0 = layer_slot_begin(layer);
        const int cap_l = layer_slot_cap(layer);
        if (s0 < 0 || cap_l <= 0) return;
        const int s1 = s0 + cap_l;
        int slot = -1;
        for (int s = s0; s < s1; ++s) {
            if (!slot_pinned_[size_t(s)] && slot_layer_[size_t(s)] < 0 &&
                slot_stage_[size_t(s)] < 0 && slot_ready_[size_t(s)]) {
                slot = s;
                break;
            }
        }
        if (slot < 0) {
            uint64_t best = ~uint64_t(0);
            for (int s = s0; s < s1; ++s) {
                if (slot_pinned_[size_t(s)]) continue;
                if (slot_stage_[size_t(s)] >= 0) continue;
                if (!slot_ready_[size_t(s)]) continue;
                if (slot_stamp_[size_t(s)] >= layer_start_clock) continue;
                if (slot_stamp_[size_t(s)] < best) {
                    best = slot_stamp_[size_t(s)];
                    slot = s;
                }
            }
            if (slot < 0) return;
            const uint64_t old_key =
                (uint64_t(uint32_t(slot_layer_[size_t(slot)])) << 32) |
                uint32_t(slot_expert_[size_t(slot)]);
            slot_map_.erase(old_key);
        }
        slot_map_[key] = slot;
        slot_table_dirty_ = true;
        slot_layer_[size_t(slot)] = layer;
        slot_expert_[size_t(slot)] = expert;
        slot_stamp_[size_t(slot)] = ++cache_clock_;
        slot_ready_[size_t(slot)] = 0;
        slot_stage_[size_t(slot)] = -2;  // adaptive worker pending
        const M5Tensor& up = ML.moe.up_exps;
        const M5Tensor& down = ML.moe.down_exps;
        AdmitTask t{};
        t.dst = slot_ptr(slot);
        t.up = up.data + uint64_t(expert) * up.expert_stride();
        t.down = down.data + uint64_t(expert) * down.expert_stride();
        t.up_b = L.moe.up_expert_bytes;
        t.down_b = L.moe.down_expert_bytes;
        t.slot = slot;
        {
            std::lock_guard<std::mutex> lk(adaptive_mu_);
            adaptive_tasks_.push_back(t);
        }
        adaptive_cv_.notify_one();
    }

    bool layer_down_coltile(const GpuLayer& L) const {
        return col_tile_enabled_ &&
               (L.moe.down_exps.type == T_IQ3_S || L.moe.down_exps.type == T_IQ3_XXS) &&
               fast::ct::supported(L.moe.down_exps.type, L.moe.down_exps.K,
                                   L.moe.down_exps.N);
    }
    void slot_h2d_async(int layer, int st, uint8_t* dst, const uint8_t* hbuf, uint64_t up_b,
                        uint64_t down_b, cudaStream_t stream) {
        const GpuLayer& L = layers_[size_t(layer)];
        if (q4t_enabled() && qt_tmp_dev_) {
            M5_CUDA_CHECK(cudaMemcpyAsync(dst, hbuf, size_t(up_b + down_b),
                                          cudaMemcpyHostToDevice, stream));
            const DevMat& U = L.moe.up_exps;
            const DevMat& D = L.moe.down_exps;
            q81::q4t_repack_slot(U.type, D.type, dst, qt_tmp_dev_, U.K, U.N, U.row_bytes,
                                 D.K, D.N, D.row_bytes, up_b, down_b, stream);
            return;
        }
        if (!(pool_coltile_ && layer_down_coltile(L))) {
            M5_CUDA_CHECK(cudaMemcpyAsync(dst, hbuf, size_t(up_b + down_b),
                                          cudaMemcpyHostToDevice, stream));
            return;
        }
        const M5Layer& ML = model_->layers[size_t(layer)];
        M5_CUDA_CHECK(cudaMemcpyAsync(dst, hbuf, size_t(up_b), cudaMemcpyHostToDevice, stream));
        M5_CUDA_CHECK(cudaMemcpyAsync(stage_tmp_[st], hbuf + up_b, size_t(down_b),
                                      cudaMemcpyHostToDevice, stream));
        fast::ct::repack_any(L.moe.down_exps.type, stage_tmp_[st], dst + up_b,
                             ML.moe.down_exps.ne0, ML.moe.down_exps.ne1,
                             ML.moe.down_exps.row_bytes, stream);
    }

    bool host_src_for(int layer) const {
        if (!host_src_ok_ || layer < 0 || layer >= int(host_src_.size())) return false;
        const M5HostExpertLayer& s = host_src_[size_t(layer)];
        if (!s.up_dev || !s.dn_dev || layer >= int(layers_.size())) return false;
        const GpuLayer& L = layers_[size_t(layer)];
        return L.is_moe && s.up_bytes == L.moe.up_expert_bytes &&
               s.dn_bytes == L.moe.down_expert_bytes;
    }
    void copy_expert_into_slot(int layer, int expert, int slot) {
        const GpuLayer& L = layers_[size_t(layer)];
        const uint64_t up_b = L.moe.up_expert_bytes;
        const uint64_t down_b = L.moe.down_expert_bytes;
        bool fast = false;
        if (host_src_for(layer) && q4t_enabled()) {
            // Wave 6B B4a: reload from the prefill module's mapped pinned host
            // expert copies (prepacked layout) into the decode Q4T slot
            // layout. With the cp.async staging path the source is bulk-copied
            // to a small VRAM scratch on copy_stream_ (~10 GB/s) and repacked
            // from VRAM on stream 0, overlapping the next slot's bulk copy.
            const M5HostExpertLayer& s = host_src_[size_t(layer)];
            const auto& U = L.moe.up_exps;
            const auto& D = L.moe.down_exps;
            if (fast::q81::q4t_supported(U.type, U.K, U.N) &&
                fast::q81::q4t_supported(D.type, D.K, D.N)) {
                uint8_t* dst = slot_ptr(slot);
                const uint8_t* su = s.up_dev + size_t(expert) * size_t(up_b);
                const uint8_t* sd = s.dn_dev + size_t(expert) * size_t(down_b);
                if (hot_fast_copy_ && hot_stage_dev_[0] &&
                    up_b + down_b <= hot_stage_cap_ && copy_stream_) {
                    static const bool attr_done = []() {
                        (void)cudaFuncSetAttribute(hot_bulk_copy_kernel,
                                                   cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                   kHotCpSmem);
                        cudaGetLastError();
                        return true;
                    }();
                    (void)attr_done;
                    static const int hot_copy_blocks = []() {
                        const char* e = std::getenv("M5PF_HOT_BLOCKS");
                        const int v = e ? std::atoi(e) : 24;
                        return (v >= 1 && v <= 96) ? v : 24;
                    }();
                    const int b = hot_stage_next_++ & 1;
                    uint8_t* stg = hot_stage_dev_[b];
                    if (hot_repack_ev_[b])
                        M5_CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, hot_repack_ev_[b], 0));
                    hot_bulk_copy_kernel<<<hot_copy_blocks, 256, kHotCpSmem, copy_stream_>>>(
                        su, stg, size_t(up_b));
                    hot_bulk_copy_kernel<<<hot_copy_blocks, 256, kHotCpSmem, copy_stream_>>>(
                        sd, stg + size_t(up_b), size_t(down_b));
                    M5_CUDA_CHECK(cudaEventRecord(hot_copy_ev_[b], copy_stream_));
                    M5_CUDA_CHECK(cudaStreamWaitEvent(0, hot_copy_ev_[b], 0));
                    fast::q81::q4t_repack_from_prepacked(U.type, stg, dst, U.K, U.N, 0);
                    fast::q81::q4t_repack_from_prepacked(D.type, stg + size_t(up_b),
                                                         dst + size_t(up_b), D.K, D.N, 0);
                    M5_CUDA_CHECK(cudaEventRecord(hot_repack_ev_[b], 0));
                } else {
                    fast::q81::q4t_repack_from_prepacked(U.type, su, dst, U.K, U.N, 0);
                    fast::q81::q4t_repack_from_prepacked(D.type, sd, dst + size_t(up_b),
                                                         D.K, D.N, 0);
                }
                fast = true;
            }
        }
        if (!fast) {
            const M5Layer& ML = model_->layers[size_t(layer)];
            const M5Tensor& up = ML.moe.up_exps;
            const M5Tensor& down = ML.moe.down_exps;
            const int st = stage_next_++ & (kStageCount - 1);
            if (stage_used_[st]) M5_CUDA_CHECK(cudaEventSynchronize(stage_ev_[st]));
            uint8_t* hbuf = stage_buf_[st];
            std::memcpy(hbuf, up.data + uint64_t(expert) * up.expert_stride(), size_t(up_b));
            std::memcpy(hbuf + up_b, down.data + uint64_t(expert) * down.expert_stride(),
                        size_t(down_b));
            uint8_t* dst = slot_ptr(slot);
            slot_h2d_async(layer, st, dst, hbuf, up_b, down_b, 0);
            M5_CUDA_CHECK(cudaEventRecord(stage_ev_[st], 0));
            stage_used_[st] = true;
        }
        const uint64_t key = (uint64_t(uint32_t(layer)) << 32) | uint32_t(expert);
        slot_map_[key] = slot;
        slot_table_dirty_ = true;
        slot_layer_[size_t(slot)] = layer;
        slot_expert_[size_t(slot)] = expert;
        slot_stamp_[size_t(slot)] = ++cache_clock_;
        slot_stage_[size_t(slot)] = -1;
        slot_ready_[size_t(slot)] = 1;
    }

    void preload_hot_experts(const M5Model* model, int max_slots) {
        (void)model;
        const char* path = std::getenv("M5_HOT_EXPERTS_FILE");
        if (!path || !*path || cache_cap_ <= 0 || max_slots <= 0) return;
        std::ifstream hf(path);
        if (!hf) return;
        std::vector<std::pair<int, int>> list;
        int il = -1, ex = -1;
        std::unordered_map<uint64_t, int> seen;
        while (hf >> il >> ex) {
            if (il < 0 || il >= int(layers_.size()) || ex < 0 || ex >= kExperts) continue;
            if (!layers_[size_t(il)].is_moe) continue;
            const uint64_t key = (uint64_t(uint32_t(il)) << 32) | uint32_t(ex);
            if (seen.find(key) != seen.end()) continue;
            seen[key] = 1;
            list.emplace_back(il, ex);
            if (int(list.size()) >= max_slots) break;
        }
        if (list.empty()) return;
        std::vector<int> next_local(layers_.size(), 0);
        int loaded = 0;
        for (const auto& le : list) {
            const int layer = le.first;
            const int base = layer_slot_begin(layer);
            const int cap_l = layer_slot_cap(layer);
            if (base < 0 || cap_l <= 0) continue;
            int& j = next_local[size_t(layer)];
            if (j >= cap_l) continue;
            const int slot = base + j++;
            copy_expert_into_slot(layer, le.second, slot);
            slot_pinned_[size_t(slot)] = 1;
            ++loaded;
        }
        cache_hot_slots_ = loaded;
        if (opts_.verbose)
            std::printf("hot cache: preloaded %d pinned experts (dynamic slots=%d)\n",
                        cache_hot_slots_, cache_cap_ - cache_hot_slots_);
    }

    void set_route_counts_impl(const uint64_t* counts, size_t n) {
        if (route_counts_.empty()) return;
        if (!counts) {
            std::fill(route_counts_.begin(), route_counts_.end(), 0);
            return;
        }
        const size_t m = std::min(n, route_counts_.size());
        std::copy(counts, counts + m, route_counts_.begin());
        if (m < route_counts_.size())
            std::fill(route_counts_.begin() + m, route_counts_.end(), 0);
    }

    // ---- Phase M5-5: lazy KV mapping + resizable expert pool ----
    void init_slot_meta(int cap) {
        slot_layer_.assign(size_t(cap), -1);
        slot_expert_.assign(size_t(cap), -1);
        slot_stamp_.assign(size_t(cap), 0);
        slot_pinned_.assign(size_t(cap), 0);
        slot_stage_.assign(size_t(cap), -1);
        slot_ready_.assign(size_t(cap), 1);
        slot_map_.clear();
        slot_map_.reserve(size_t(cap) * 2 + 1);
    }

    inline uint8_t* slot_ptr(int slot) { return pool_ + slot_off_[size_t(slot)]; }
    inline const uint8_t* slot_ptr(int slot) const {
        return pool_ + slot_off_[size_t(slot)];
    }
    inline int layer_slot_begin(int layer) const {
        if (layer < 0 || layer >= int(layer_slot_base_.size())) return -1;
        return layer_slot_base_[size_t(layer)];
    }
    inline int layer_slot_cap(int layer) const {
        if (layer < 0 || layer >= int(layer_slot_cap_.size())) return 0;
        return layer_slot_cap_[size_t(layer)];
    }

    // Calibrated per-layer hot demand: max over the four static domain hot
    // lists of how many distinct experts that layer requests. Deterministic.
    void compute_layer_hot_need() {
        const int nl = int(layers_.size());
        layer_hot_need_.assign(size_t(nl), 0);
        for (int d = 0; d < kHotDomainCount; ++d) {
            const auto& dom = kHotDomains[d];
            std::vector<int> cnt(size_t(nl), 0);
            for (int i = 0; i < dom.hot_n; ++i) {
                const uint32_t packed = dom.hot[i];
                const int l = int(packed >> 9);
                const int e = int(packed & 511);
                if (l < 0 || l >= nl || e < 0 || e >= kExperts) continue;
                if (!layers_[size_t(l)].is_moe) continue;
                ++cnt[size_t(l)];
            }
            for (int l = 0; l < nl; ++l)
                if (cnt[size_t(l)] > layer_hot_need_[size_t(l)])
                    layer_hot_need_[size_t(l)] = cnt[size_t(l)];
        }
    }

    // Quant-aware per-layer capacities: each MoE layer gets slots proportional
    // to its calibrated hot-expert demand (max over the four static domain
    // hot lists), clamped to [min_cap, kExperts], then leftover bytes are
    // packed into the smallest-stride layers. Deterministic and identical
    // for plain/MTP processes. Returns an all-zero vector when the budget
    // cannot hold min_cap slots in every MoE layer.
    std::vector<int> compute_layer_caps(size_t budget_bytes, int min_cap) const {
        const int nl = int(layers_.size());
        std::vector<int> caps(size_t(nl), 0);
        int nmoe = 0;
        double need_bytes = 0.0;
        size_t ls_sum = 0;
        for (int l = 0; l < nl; ++l) {
            if (!layers_[size_t(l)].is_moe) continue;
            ++nmoe;
            const size_t ls = layer_slot_bytes_[size_t(l)];
            ls_sum += ls;
            const int nd = layer_hot_need_.size() == size_t(nl)
                               ? layer_hot_need_[size_t(l)]
                               : 64;
            need_bytes += double(nd) * double(ls);
        }
        if (nmoe == 0 || ls_sum == 0) return caps;
        if (budget_bytes < size_t(min_cap) * ls_sum) return caps;
        if (need_bytes <= 0.0) {
            for (int l = 0; l < nl; ++l)
                if (layers_[size_t(l)].is_moe)
                    need_bytes += 64.0 * double(layer_slot_bytes_[size_t(l)]);
        }
        const double scale = double(budget_bytes) / need_bytes;
        size_t used = 0;
        for (int l = 0; l < nl; ++l) {
            if (!layers_[size_t(l)].is_moe) continue;
            const int nd = layer_hot_need_.size() == size_t(nl)
                               ? layer_hot_need_[size_t(l)]
                               : 64;
            int c = int(double(nd) * scale);
            if (c < min_cap) c = min_cap;
            if (c > kExperts) c = kExperts;
            caps[size_t(l)] = c;
            used += size_t(c) * layer_slot_bytes_[size_t(l)];
        }
        // Trim if min-cap bumps pushed the total over budget (only possible
        // under tight shrink targets). Deterministic layer-index order.
        while (used > budget_bytes) {
            bool any = false;
            for (int l = 0; l < nl && used > budget_bytes; ++l) {
                if (!layers_[size_t(l)].is_moe) continue;
                if (caps[size_t(l)] <= min_cap) continue;
                --caps[size_t(l)];
                used -= layer_slot_bytes_[size_t(l)];
                any = true;
            }
            if (!any) break;
        }
        // Greedy leftover packing into smallest-stride layers.
        std::vector<int> order;
        for (int l = 0; l < nl; ++l)
            if (layers_[size_t(l)].is_moe) order.push_back(l);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            const size_t la = layer_slot_bytes_[size_t(a)];
            const size_t lb = layer_slot_bytes_[size_t(b)];
            if (la != lb) return la < lb;
            return a < b;
        });
        bool any = true;
        while (any && used < budget_bytes) {
            any = false;
            for (int l : order) {
                if (caps[size_t(l)] >= kExperts) continue;
                const size_t ls = layer_slot_bytes_[size_t(l)];
                if (used + ls > budget_bytes) continue;
                ++caps[size_t(l)];
                used += ls;
                any = true;
            }
        }
        return caps;
    }

    // Wave 6B B3x: pool reserve target (env M5_PF_KEEP_MB, default 1792 MiB,
    // capped at 1/5 of the pool). Kept identical for layout and server borrow.
    // 1792 MiB holds the top-ranked hot slots (762 S / 792 XXS) outside the
    // borrowed prefill arena; verified 200K arena fits (S 7224 <= 7263 MiB,
    // XXS 6968 <= 7363 MiB with B1x pools).
    static size_t pool_reserve_target_bytes() {
        // Wave 6B: 768 MiB keeps the top-ranked hot slots outside the borrowed
        // prefill arena while freeing arena capacity for a much larger host-
        // expert prefetch buffer at 64K/128K/200K (measured: prefetching all
        // routed host experts per layer during non-expert compute).
        size_t target = size_t(768) << 20;
        if (const char* kb = std::getenv("M5_PF_KEEP_MB")) {
            const int v = std::atoi(kb);
            target = v > 0 ? (size_t(v) << 20) : 0;
        }
        return target;
    }
    static size_t pool_reserve_for(size_t total) {
        if (total == 0) return 0;
        return std::min(pool_reserve_target_bytes(), total / 5);
    }

    // Build per-layer slot partitions from explicit per-layer capacities.
    // Slot byte offsets interleave a reserved high-address region: each
    // layer's first high_cnt slots (the highest-ranked hot experts, filled
    // first by prepare_decode_cache) are placed above
    // pool_total_bytes_ - keep, so a borrowed prefill arena limited to
    // pool_bytes() - pool_reserve_for(pool_total) can never overwrite them.
    void init_pool_layout(const std::vector<int>& caps) {
        const int nl = int(layers_.size());
        layer_slot_base_.assign(size_t(nl), -1);
        layer_slot_cap_.assign(size_t(nl), 0);
        slot_part_layer_.clear();
        slot_off_.clear();
        int nmoe = 0;
        int total = 0;
        size_t total_bytes = 0;
        for (int l = 0; l < nl; ++l) {
            if (!layers_[size_t(l)].is_moe) continue;
            ++nmoe;
            const int c = l < int(caps.size()) ? caps[size_t(l)] : 0;
            layer_slot_cap_[size_t(l)] = c;
            total += c;
            total_bytes += size_t(c) * layer_slot_bytes_[size_t(l)];
        }
        n_moe_layers_ = nmoe;
        cache_cap_ = total;
        pool_total_bytes_ = total_bytes;
        slot_part_layer_.resize(size_t(cache_cap_));
        slot_off_.resize(size_t(cache_cap_));
        const size_t keep = pool_reserve_for(total_bytes);
        std::vector<int> high_cnt(size_t(nl), 0);
        size_t used_high = 0;
        if (keep > 0 && total_bytes > 0) {
            for (int l = 0; l < nl; ++l) {
                if (!layers_[size_t(l)].is_moe) continue;
                const int c = layer_slot_cap_[size_t(l)];
                int h = int(double(c) * double(keep) / double(total_bytes));
                if (h > c) h = c;
                high_cnt[size_t(l)] = h;
                used_high += size_t(h) * layer_slot_bytes_[size_t(l)];
            }
            // Pack remaining high bytes deterministically (largest layers
            // first via layer order round-robin) up to the target.
            bool progress = true;
            while (progress && used_high < keep) {
                progress = false;
                for (int l = 0; l < nl; ++l) {
                    if (!layers_[size_t(l)].is_moe) continue;
                    const size_t ls = layer_slot_bytes_[size_t(l)];
                    if (used_high + ls > keep) continue;
                    if (high_cnt[size_t(l)] >= layer_slot_cap_[size_t(l)]) continue;
                    ++high_cnt[size_t(l)];
                    used_high += ls;
                    progress = true;
                }
            }
        }
        const size_t high_base = total_bytes - used_high;
        size_t low_ptr = 0;
        size_t high_ptr = high_base;
        int sbase = 0;
        for (int l = 0; l < nl; ++l) {
            if (!layers_[size_t(l)].is_moe) continue;
            const size_t ls = layer_slot_bytes_[size_t(l)];
            const int c = layer_slot_cap_[size_t(l)];
            const int hc = high_cnt[size_t(l)];
            layer_slot_base_[size_t(l)] = sbase;
            for (int j = 0; j < c; ++j) {
                slot_part_layer_[size_t(sbase + j)] = l;
                if (j < hc) {
                    slot_off_[size_t(sbase + j)] = high_ptr;
                    high_ptr += ls;
                } else {
                    slot_off_[size_t(sbase + j)] = low_ptr;
                    low_ptr += ls;
                }
            }
            sbase += c;
        }
        init_slot_meta(cache_cap_);
        if (cache_cap_ > 0) {
            if (!d_slot_off_ || d_slot_off_cap_ < cache_cap_) {
                if (d_slot_off_) { cudaFree(d_slot_off_); d_slot_off_ = nullptr; }
                M5_CUDA_CHECK(cudaMalloc(&d_slot_off_, size_t(cache_cap_) * sizeof(uint64_t)));
                d_slot_off_cap_ = cache_cap_;
            }
            M5_CUDA_CHECK(cudaMemcpy(d_slot_off_, slot_off_.data(),
                                     size_t(cache_cap_) * sizeof(uint64_t),
                                     cudaMemcpyHostToDevice));
        }
    }

    // Wave 6B: packed expert VRAM survivors (read-only view of the pool slot
    // table) exposed to the prefill module so already-resident experts are
    // consumed directly from HBM instead of being re-streamed over PCIe.
    int collect_pool_experts(uint64_t min_off,
                             std::vector<std::vector<const uint8_t*>>& up,
                             std::vector<std::vector<const uint8_t*>>& dn) const {
        // Wave 6B: expose decode-pool slots that survive above the borrowed
        // prefill arena (slot_off >= min_off). Pool slots hold the decode Q4T
        // field-major layout (q4t_enabled default); the prefill module
        // rematerializes them into its packed layout on GPU before use. When
        // Q4T is disabled (raw/col-tile slot layout) report no survivors.
        const size_t nl = layers_.size();
        up.assign(nl, {});
        dn.assign(nl, {});
        if (!q4t_enabled() || pool_coltile_) return 0;
        if (!pool_ || cache_cap_ <= 0 || slot_off_.size() != size_t(cache_cap_) ||
            slot_part_layer_.size() != size_t(cache_cap_) ||
            slot_layer_.size() != size_t(cache_cap_) ||
            slot_expert_.size() != size_t(cache_cap_) ||
            slot_ready_.size() != size_t(cache_cap_) ||
            slot_stage_.size() != size_t(cache_cap_))
            return 0;
        for (size_t l = 0; l < nl; ++l) {
            if (!layers_[l].is_moe) continue;
            up[l].assign(kExperts, nullptr);
            dn[l].assign(kExperts, nullptr);
        }
        int n = 0;
        for (int s = 0; s < cache_cap_; ++s) {
            const int sl = slot_layer_[size_t(s)];
            const int se = slot_expert_[size_t(s)];
            if (sl < 0 || se < 0 || se >= kExperts) continue;
            if (sl >= int(nl) || !layers_[size_t(sl)].is_moe) continue;
            if (int(slot_part_layer_[size_t(s)]) != sl) continue;
            if (slot_stage_[size_t(s)] >= 0 || !slot_ready_[size_t(s)]) continue;
            if (slot_off_[size_t(s)] < min_off) continue;
            const GpuLayer& L = layers_[size_t(sl)];
            const uint64_t ub = L.moe.up_expert_bytes;
            const uint64_t db = L.moe.down_expert_bytes;
            if (slot_off_[size_t(s)] + ub + db > pool_total_bytes_) continue;
            up[size_t(sl)][size_t(se)] = pool_ + slot_off_[size_t(s)];
            dn[size_t(sl)][size_t(se)] = pool_ + slot_off_[size_t(s)] + ub;
            ++n;
        }
        return n;
    }
    void clear_pool_meta() {
        pool_ = nullptr;
        cache_cap_ = 0;
        pool_total_bytes_ = 0;
        cache_hot_slots_ = 0;
        cache_next_free_ = 0;
        layer_slot_base_.clear();
        layer_slot_cap_.clear();
        slot_part_layer_.clear();
        slot_off_.clear();
        slot_layer_.clear();
        slot_expert_.clear();
        slot_stamp_.clear();
        slot_pinned_.clear();
        slot_stage_.clear();
        slot_ready_.clear();
        slot_map_.clear();
        hot_cache_prepared_ = false;
        hot_cache_prepared_domain_ = -1;
        hot_cache_prepared_slots_ = 0;
        slot_table_dirty_ = true;
    }

    // Shrink the expert pool by cudaFree + cudaMalloc(new sk*sum) and re-pin
    // the calibrated hot set when a route histogram is already available.
    // Called only when lazy KV growth needs more physical bytes than free VRAM
    // + headroom provides (session high-water growth beyond pool reserve).
    bool shrink_pool_for(size_t deficit, std::string& err, bool reload_hot = true) {
        if (!pool_ || cache_cap_ <= 0 || layer_slot_bytes_.empty() ||
            layer_slot_cap_.empty())
            return false;
        if (deficit == 0) return true;
        if (promote_ring_init_) (void)promote_poll_pending(true);
        const int nmoe = n_moe_layers_;
        if (nmoe <= 0 || pool_sum_layer_bytes_ == 0) return false;
        const size_t avg_slot = pool_sum_layer_bytes_ / size_t(nmoe);
        const size_t margin = avg_slot * 64;  // avoid re-shrinking on next chunk
        const size_t cur_bytes = pool_total_bytes_;
        if (cur_bytes <= deficit) return false;
        const size_t target = cur_bytes > deficit + margin ? cur_bytes - deficit - margin : 0;
        const int kMinPoolK = 81;  // >= kMaxAssign (80) dynamic slots/layer
        const size_t min_bytes = size_t(kMinPoolK) * pool_sum_layer_bytes_;
        const size_t target_bytes = target < min_bytes ? min_bytes : target;
        if (target_bytes >= cur_bytes) return false;
        std::vector<int> caps = compute_layer_caps(target_bytes, kMinPoolK);
        if (caps.empty()) return false;
        size_t new_bytes = 0;
        for (int l = 0; l < int(caps.size()); ++l)
            if (layers_[size_t(l)].is_moe)
                new_bytes += size_t(caps[size_t(l)]) * layer_slot_bytes_[size_t(l)];
        if (new_bytes == 0 || new_bytes >= cur_bytes) return false;
        const int old_cap = cache_cap_;
        cudaError_t ce = cudaDeviceSynchronize();
        if (ce != cudaSuccess) {
            err = std::string("M5Gpu: pool shrink sync failed: ") + cudaGetErrorString(ce);
            return false;
        }
        ce = cudaFree(pool_);
        if (ce != cudaSuccess) {
            err = std::string("M5Gpu: pool shrink cudaFree failed: ") +
                  cudaGetErrorString(ce);
            pool_ = nullptr;
            clear_pool_meta();
            return false;
        }
        clear_pool_meta();
        void* p = nullptr;
        ce = cudaMalloc(&p, new_bytes);
        if (ce != cudaSuccess) {
            cudaGetLastError();
            err = std::string("M5Gpu: pool shrink realloc failed: ") +
                  cudaGetErrorString(ce);
            return false;
        }
        pool_ = reinterpret_cast<uint8_t*>(p);
        init_pool_layout(caps);
        // Reload/re-pin hot experts against the reduced capacity when the
        // prompt route histogram is already populated. prepare_decode_cache()
        // computes the deterministic quant-aware hot budget and selects domain.
        if (reload_hot && hot_cache_enabled_ && !route_counts_.empty()) {
            try {
                prepare_decode_cache(false, prepare_host_miss_);
            } catch (const std::exception& e) {
                err = std::string("M5Gpu: hot cache reload after pool shrink: ") + e.what();
                return false;
            }
        }
        std::fprintf(stderr,
                     "[m5-gpu] expert pool shrunk cap=%d -> %d (Kavg=%.1f, %.1f -> %.1f MiB, "
                     "deficit=%.1f MiB) hot=%d\n",
                     old_cap, cache_cap_, double(cache_cap_) / double(nmoe),
                     double(cur_bytes) / (1024.0 * 1024.0),
                     double(pool_total_bytes_) / (1024.0 * 1024.0),
                     double(deficit) / (1024.0 * 1024.0), cache_hot_slots_);
        std::fflush(stderr);
        return true;
    }

    // Grow physical KV/indexer backing to cover `tokens` rows per layer.
    // If free VRAM is below need + safety, shrink the expert pool cleanly
    // (free/realloc + hot re-pin) until the mapping fits.
    bool ensure_kv_mapped(int tokens, std::string& err, bool reload_hot = true) {
        if (tokens <= 0) return true;
        if (tokens > max_ctx_) {
            err = "M5Gpu: context overflow";
            return false;
        }
        const bool do_kv = !kv_ram_ && kv_vmm_ && kv_vmm_->vmm_active();
        const bool do_idx = idx_vmm_ && idx_vmm_->vmm_active();
        if (!do_kv && !do_idx) return true;
        const bool kv_ok = !do_kv || kv_vmm_->covered_tokens() >= tokens;
        const bool idx_ok = !do_idx || idx_vmm_->covered_tokens() >= tokens;
        if (kv_ok && idx_ok) return true;
        size_t need = 0;
        if (!kv_ok) need += kv_vmm_->bytes_to_map(tokens);
        if (!idx_ok) need += idx_vmm_->bytes_to_map(tokens);
        const size_t safety = size_t(64) << 20;
        for (int attempt = 0; attempt < 16; ++attempt) {
            size_t free_b = 0, total_b = 0;
            cudaError_t ce = cudaMemGetInfo(&free_b, &total_b);
            if (ce != cudaSuccess) {
                cudaGetLastError();
                err = std::string("M5Gpu: cudaMemGetInfo failed: ") +
                      cudaGetErrorString(ce);
                return false;
            }
            if (free_b >= need + safety) break;
            const size_t deficit = need + safety - free_b;
            if (!shrink_pool_for(deficit, err, reload_hot)) {
                if (err.empty())
                    err = "M5Gpu: insufficient free VRAM for KV growth and no "
                          "shrinkable expert pool";
                return false;
            }
        }
        cudaError_t ce = cudaDeviceSynchronize();
        if (ce != cudaSuccess) {
            err = std::string("M5Gpu: pre-map sync failed: ") + cudaGetErrorString(ce);
            return false;
        }
        if (!kv_ok && !kv_vmm_->ensure_tokens(tokens, err)) return false;
        if (!idx_ok && !idx_vmm_->ensure_tokens(tokens, err)) return false;
        return true;
    }

    // ---- Track 1A: tie-preserving online hot-expert promotion ----
    void promote_refresh_rank(int domain_idx) {
        const int nl = model_->cfg.n_layers;
        const size_t pn = size_t(nl) * kExperts;
        promote_rank_.assign(pn, int16_t(4096));
        promote_prior_tbl_.assign(pn, 0.f);
        if (promote_prior_tbl_.size() != pn) promote_prior_tbl_.resize(pn, 0.f);
        promote_rank_valid_ = false;
        if (domain_idx < 0 || domain_idx >= kHotDomainCount) {
            const float p = float(promote_prior_);
            std::fill(promote_prior_tbl_.begin(), promote_prior_tbl_.end(), p);
            return;
        }
        const auto& dom = kHotDomains[domain_idx];
        for (int i = 0; i < dom.hot_n; ++i) {
            const uint32_t packed = dom.hot[i];
            const int l = int(packed >> 9);
            const int e = int(packed & 511);
            if (l < 0 || l >= nl || e < 0 || e >= kExperts) continue;
            if (!layers_[size_t(l)].is_moe) continue;
            const int idx = l * kExperts + e;
            if (promote_rank_[size_t(idx)] == 4096)
                promote_rank_[size_t(idx)] = int16_t(i < 4095 ? i : 4095);
        }
        for (size_t i = 0; i < pn; ++i) {
            const int r = int(promote_rank_[i]);
            promote_prior_tbl_[i] =
                float(promote_prior_ * std::exp(-promote_alpha_ * double(r) / 512.0));
        }
        promote_rank_valid_ = true;
    }

    double promote_prior_for(int l, int e) const {
        const int idx = l * kExperts + e;
        if (promote_rank_valid_ && idx < int(promote_prior_tbl_.size()))
            return double(promote_prior_tbl_[size_t(idx)]);
        return promote_prior_;
    }

    double promote_score_for(int l, int e, uint32_t hits) const {
        return promote_prior_for(l, e) + double(hits);
    }

    struct PromoteEntry {
        double score;
        int32_t rank;
        uint16_t layer;
        uint16_t expert;
        uint32_t hits;
    };

    void promote_sorted_entries(std::vector<PromoteEntry>& v) const {
        v.clear();
        const int nl = model_->cfg.n_layers;
        v.reserve(size_t(nl) * kExperts);
        for (int l = 0; l < nl; ++l) {
            if (!layers_[size_t(l)].is_moe) continue;
            for (int e = 0; e < kExperts; ++e) {
                const int idx = l * kExperts + e;
                const uint32_t h =
                    idx < int(promote_hits_.size()) ? promote_hits_[size_t(idx)] : 0u;
                const int r = promote_rank_valid_ && idx < int(promote_rank_.size())
                                  ? int(promote_rank_[size_t(idx)])
                                  : 4096;
                double prior = promote_prior_;
                if (promote_rank_valid_ && idx < int(promote_prior_tbl_.size()))
                    prior = double(promote_prior_tbl_[size_t(idx)]);
                v.push_back({prior + double(h), r, uint16_t(l), uint16_t(e), h});
            }
        }
        std::sort(v.begin(), v.end(), [](const PromoteEntry& a, const PromoteEntry& b) {
            if (a.score != b.score) return a.score > b.score;
            if (a.rank != b.rank) return a.rank < b.rank;
            if (a.layer != b.layer) return a.layer < b.layer;
            return a.expert < b.expert;
        });
    }

    uint64_t promote_hits_total() const {
        uint64_t s = 0;
        for (uint32_t v : promote_hits_) s += v;
        return s;
    }

    void promote_ensure_ring() {
        if (promote_ring_init_ || slot_bytes_ == 0) return;
        for (int i = 0; i < kPromoteBufs; ++i) {
            if (!promote_buf_[i]) {
                M5_CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&promote_buf_[i]),
                                             slot_bytes_));
            }
            if (!promote_ev_[i]) {
                M5_CUDA_CHECK(cudaEventCreateWithFlags(&promote_ev_[i],
                                                       cudaEventDisableTiming));
            }
            promote_buf_slot_[i] = -1;
        }
        if (!promote_haz_ev_)
            M5_CUDA_CHECK(cudaEventCreateWithFlags(&promote_haz_ev_,
                                                   cudaEventDisableTiming));
        if (moe_stream_ && !promote_haz_moe_ev_)
            M5_CUDA_CHECK(cudaEventCreateWithFlags(&promote_haz_moe_ev_,
                                                   cudaEventDisableTiming));
        promote_ring_init_ = true;
    }

    void promote_finalize_buf(int i) {
        if (promote_buf_slot_[i] < 0) return;
        const int slot = promote_buf_slot_[i];
        const int layer = promote_buf_layer_[i];
        const int expert = promote_buf_expert_[i];
        promote_buf_slot_[i] = -1;
        promote_buf_layer_[i] = -1;
        promote_buf_expert_[i] = -1;
        if (slot < 0 || slot >= cache_cap_) return;
        const uint64_t key = (uint64_t(uint32_t(layer)) << 32) | uint32_t(expert);
        slot_map_[key] = slot;
        slot_layer_[size_t(slot)] = layer;
        slot_expert_[size_t(slot)] = expert;
        slot_stamp_[size_t(slot)] = ++cache_clock_;
        slot_pinned_[size_t(slot)] = 1;
        slot_ready_[size_t(slot)] = 1;
        slot_stage_[size_t(slot)] = -1;
        slot_table_dirty_ = true;
        ++promote_swaps_total_;
    }

    // Returns true when at least one async promotion copy is still pending.
    bool promote_poll_pending(bool wait_all) {
        if (!promote_ring_init_) return false;
        bool pending = false;
        for (int i = 0; i < kPromoteBufs; ++i) {
            if (promote_buf_slot_[i] < 0) continue;
            if (wait_all) {
                M5_CUDA_CHECK(cudaEventSynchronize(promote_ev_[i]));
                promote_finalize_buf(i);
                continue;
            }
            const cudaError_t q = cudaEventQuery(promote_ev_[i]);
            if (q == cudaSuccess) {
                promote_finalize_buf(i);
            } else if (q == cudaErrorNotReady) {
                pending = true;
            } else {
                M5_CUDA_CHECK(q);
            }
        }
        return pending;
    }

    bool promote_issue_swap(int slot, int rl, int re, int nl_, int ne) {
        promote_ensure_ring();
        if (!promote_ring_init_ || !copy_stream_) return false;
        int bi = -1;
        for (int i = 0; i < kPromoteBufs; ++i) {
            if (promote_buf_slot_[i] < 0) { bi = i; break; }
        }
        if (bi < 0) {
            M5_CUDA_CHECK(cudaEventSynchronize(promote_ev_[0]));
            promote_finalize_buf(0);
            bi = 0;
        }
        const M5Layer& ML = model_->layers[size_t(nl_)];
        const GpuLayer& L = layers_[size_t(nl_)];
        const M5Tensor& up = ML.moe.up_exps;
        const M5Tensor& down = ML.moe.down_exps;
        const uint64_t up_b = L.moe.up_expert_bytes;
        const uint64_t down_b = L.moe.down_expert_bytes;
        uint8_t* hbuf = promote_buf_[bi];
        std::memcpy(hbuf, up.data + uint64_t(ne) * up.expert_stride(), size_t(up_b));
        std::memcpy(hbuf + up_b, down.data + uint64_t(ne) * down.expert_stride(),
                    size_t(down_b));
        // Unmap the victim before overwriting: while the copy is in flight
        // neither the old nor the new expert is visible in slot_map_ (device
        // slot table / eager lookups), so both safely fall to CPU-miss.
        const uint64_t old_key = (uint64_t(uint32_t(rl)) << 32) | uint32_t(re);
        slot_map_.erase(old_key);
        slot_layer_[size_t(slot)] = -1;
        slot_expert_[size_t(slot)] = -1;
        slot_ready_[size_t(slot)] = 0;
        slot_stage_[size_t(slot)] = -1;
        slot_pinned_[size_t(slot)] = 1;
        slot_table_dirty_ = true;
        M5_CUDA_CHECK(cudaEventRecord(promote_haz_ev_, 0));
        M5_CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, promote_haz_ev_, 0));
        if (moe_stream_ && promote_haz_moe_ev_) {
            M5_CUDA_CHECK(cudaEventRecord(promote_haz_moe_ev_, moe_stream_));
            M5_CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, promote_haz_moe_ev_, 0));
        }
        uint8_t* dst = slot_ptr(slot);
        M5_CUDA_CHECK(cudaMemcpyAsync(dst, hbuf, size_t(up_b + down_b),
                                      cudaMemcpyHostToDevice, copy_stream_));
        if (q4t_enabled() && qt_tmp_promote_dev_) {
            const GpuLayer& LH = layers_[size_t(nl_)];
            const DevMat& U = LH.moe.up_exps;
            const DevMat& D = LH.moe.down_exps;
            q81::q4t_repack_slot(U.type, D.type, dst, qt_tmp_promote_dev_, U.K, U.N,
                                 U.row_bytes, D.K, D.N, D.row_bytes, up_b, down_b,
                                 copy_stream_);
        }
        M5_CUDA_CHECK(cudaEventRecord(promote_ev_[bi], copy_stream_));
        promote_buf_slot_[bi] = slot;
        promote_buf_layer_[bi] = nl_;
        promote_buf_expert_[bi] = ne;
        return true;
    }

    struct PromoteCand {
        double score;
        int32_t rank;
        uint32_t packed;
        uint32_t hits;
    };
    std::vector<PromoteCand> promote_victims_, promote_adds_;

    double promote_run(int max_swaps, double margin, int min_hits, bool sync,
                       const char* tag) {
        promote_last_swaps_ = 0;
        if (!promote_enabled_ || !host_miss_ || !hot_cache_prepared_ ||
            cache_cap_ <= 0 || promote_hits_.empty() || pool_ == nullptr ||
            pool_coltile_)
            return 0.0;
        // Skip swaps on workloads whose live expert hit rate is already high:
        // the remaining miss savings cannot pay for 2.7 MB/slot CPU copies.
        if (promote_skip_hit_ > 0.0) {
            const uint64_t th = cache_hits_ - promote_turn_hits0_;
            const uint64_t tm = cache_misses_ - promote_turn_miss0_;
            if (th + tm >= 1500 &&
                double(th) / double(th + tm) >= promote_skip_hit_)
                return 0.0;
        }
        const auto t0 = std::chrono::steady_clock::now();
        if (promote_poll_pending(sync)) return 0.0;
        const int nl = model_->cfg.n_layers;
        const size_t pn = size_t(nl) * kExperts;
        if (promote_slot_of_.size() != pn) promote_slot_of_.assign(pn, -1);
        if (promote_pinned_flag_.size() != pn) promote_pinned_flag_.assign(pn, 0);
        std::fill(promote_slot_of_.begin(), promote_slot_of_.end(), -1);
        std::fill(promote_pinned_flag_.begin(), promote_pinned_flag_.end(), uint8_t(0));
        if (max_swaps <= 0) return 0.0;
        // Mark resident pinned experts; victims are searched per layer below
        // (slots are partitioned by layer with layer-specific strides).
        int pinned_n = 0;
        for (int s = 0; s < cache_cap_; ++s) {
            if (!slot_pinned_[size_t(s)] || !slot_ready_[size_t(s)]) continue;
            const int l = slot_layer_[size_t(s)];
            const int e = slot_expert_[size_t(s)];
            if (l < 0 || l >= nl || e < 0 || e >= kExperts) continue;
            promote_slot_of_[size_t(l) * kExperts + size_t(e)] = s;
            promote_pinned_flag_[size_t(l) * kExperts + size_t(e)] = 1;
            ++pinned_n;
        }
        if (pinned_n <= 0) return 0.0;
        std::vector<PromoteCand>& adds = promote_adds_;
        adds.clear();
        adds.reserve(256);
        for (int l = 0; l < nl; ++l) {
            if (!layers_[size_t(l)].is_moe) continue;
            const size_t base = size_t(l) * kExperts;
            for (int e = 0; e < kExperts; ++e) {
                const size_t idx = base + size_t(e);
                if (promote_pinned_flag_[idx]) continue;
                const uint32_t h = promote_hits_[idx];
                if (int(h) < min_hits) continue;
                const int r = promote_rank_valid_ ? int(promote_rank_[idx]) : 4096;
                adds.push_back({promote_score_for(l, e, h), r,
                                (uint32_t(l) << 9) | uint32_t(e), h});
            }
        }
        auto add_cmp = [](const PromoteCand& a, const PromoteCand& b) {
            if (a.score != b.score) return a.score > b.score;
            if (a.rank != b.rank) return a.rank < b.rank;
            return a.packed < b.packed;
        };
        auto victim_cmp = [](const PromoteCand& a, const PromoteCand& b) {
            if (a.score != b.score) return a.score < b.score;
            if (a.rank != b.rank) return a.rank > b.rank;
            return a.packed > b.packed;
        };
        const int k = std::min<int>(max_swaps, int(adds.size()));
        if (int(adds.size()) > k)
            std::partial_sort(adds.begin(), adds.begin() + k, adds.end(), add_cmp);
        else
            std::sort(adds.begin(), adds.end(), add_cmp);
        int swaps = 0;
        promote_last_swaps_ = 0;
        for (int i = 0; i < k && swaps < max_swaps; ++i) {
            const PromoteCand& ad = adds[size_t(i)];
            const int al = int(ad.packed >> 9), ae = int(ad.packed & 511);
            const int s0 = layer_slot_begin(al);
            const int cap_l = layer_slot_cap(al);
            if (s0 < 0 || cap_l <= 0) continue;
            const int s1 = s0 + cap_l;
            int slot = -1;
            PromoteCand vi{};
            for (int s = s0; s < s1; ++s) {
                if (!slot_pinned_[size_t(s)] || !slot_ready_[size_t(s)]) continue;
                const int l = slot_layer_[size_t(s)];
                const int e = slot_expert_[size_t(s)];
                if (l != al || e < 0 || e >= kExperts) continue;
                const uint32_t h = promote_hits_[size_t(l) * kExperts + size_t(e)];
                const int r = promote_rank_valid_
                                  ? int(promote_rank_[size_t(l) * kExperts + size_t(e)])
                                  : 4096;
                const PromoteCand c{promote_score_for(l, e, h), r,
                                    (uint32_t(l) << 9) | uint32_t(e), h};
                if (slot < 0 || victim_cmp(c, vi)) {
                    slot = s;
                    vi = c;
                }
            }
            if (slot < 0) continue;
            if (ad.score < vi.score + margin) continue;
            const int rl = int(vi.packed >> 9), re = int(vi.packed & 511);
            // If the added expert is already dynamically resident in a ready
            // unpinned slot of the same layer, pin it and release the victim
            // with zero DMA.
            const uint64_t add_key = (uint64_t(uint32_t(al)) << 32) | uint32_t(ae);
            auto dm = slot_map_.find(add_key);
            if (dm != slot_map_.end()) {
                const int dslot = dm->second;
                if (dslot >= 0 && dslot < cache_cap_ && slot_ready_[size_t(dslot)] &&
                    !slot_pinned_[size_t(dslot)] &&
                    slot_part_layer_[size_t(dslot)] == al) {
                    slot_pinned_[size_t(dslot)] = 1;
                    slot_map_.erase((uint64_t(uint32_t(rl)) << 32) | uint32_t(re));
                    slot_layer_[size_t(slot)] = -1;
                    slot_expert_[size_t(slot)] = -1;
                    slot_pinned_[size_t(slot)] = 0;
                    slot_ready_[size_t(slot)] = 1;
                    slot_stage_[size_t(slot)] = -1;
                    slot_stamp_[size_t(slot)] = 0;
                    slot_table_dirty_ = true;
                    ++swaps;
                    ++promote_swaps_total_;
                    ++promote_decisions_;
                    continue;
                }
            }
            if (!promote_issue_swap(slot, rl, re, al, ae)) continue;
            ++swaps;
            ++promote_decisions_;
        }
        if (sync) promote_poll_pending(true);
        promote_last_swaps_ = swaps;
        const double sec =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (promote_log_) {
            std::fprintf(stderr,
                         "[m5-promote] %s swaps=%d/%d total=%ld margin=%.2f min_hits=%d "
                         "hits_total=%llu wall_ms=%.1f\n",
                         tag, swaps, max_swaps, promote_swaps_total_, margin, min_hits,
                         (unsigned long long)promote_hits_total(), sec * 1e3);
            std::fflush(stderr);
        }
        return sec;
    }

    void reset_promote_hits_impl() {
        if (promote_ring_init_) (void)promote_poll_pending(true);
        if (!promote_hits_.empty())
            std::fill(promote_hits_.begin(), promote_hits_.end(), 0u);
        promote_batch_delta_valid_ = false;
        promote_tokens_ = 0;
        promote_fwds_ = 0;
        promote_fwd_since_eval_ = 0;
        promote_decode_used_ = 0;
    }

    void promote_add_hits_direct(int il, const int* ids, int n) {
        if (!promote_enabled_ || !host_miss_ || promote_hits_.empty()) return;
        for (int k = 0; k < n; ++k) {
            const int e = ids[k];
            if (e >= 0 && e < kExperts)
                ++promote_hits_[size_t(il) * kExperts + size_t(e)];
        }
    }

    void promote_collect_begin() {
        if (!promote_batch_delta_.empty()) {
            std::fill(promote_batch_delta_.begin(), promote_batch_delta_.end(), 0u);
            promote_batch_delta_valid_ = false;
        }
    }

    void promote_collect_row(int t, int il, const int* ids, int n) {
        if (promote_batch_delta_.empty() || promote_hits_.empty()) return;
        const size_t dsz = promote_hits_.size();
        uint32_t* row =
            promote_batch_delta_.data() + size_t(t) * dsz + size_t(il) * size_t(kExperts);
        for (int k = 0; k < n; ++k) {
            const int e = ids[k];
            if (e >= 0 && e < kExperts) ++row[size_t(e)];
        }
    }

    void promote_apply_batch_rows(int rows) {
        if (!promote_batch_delta_valid_ || promote_batch_delta_.empty() ||
            promote_hits_.empty())
            return;
        const size_t dsz = promote_hits_.size();
        const int lim = std::min(rows, kMaxBatch);
        for (int t = 0; t < lim; ++t) {
            const uint32_t* row = promote_batch_delta_.data() + size_t(t) * dsz;
            for (size_t i = 0; i < dsz; ++i)
                if (row[i]) promote_hits_[i] += row[i];
        }
        promote_batch_delta_valid_ = false;
    }

    void note_committed_tokens(int n) {
        if (!promote_enabled_ || !host_miss_ || n <= 0) return;
        promote_tokens_ += n;
    }

    void maybe_promote_decode() {
        if (!promote_enabled_ || !host_miss_ || !hot_cache_prepared_ ||
            cache_cap_ <= 0 || promote_hits_.empty() || pool_ == nullptr ||
            pool_coltile_)
            return;
        const bool pending = promote_poll_pending(false);
        ++promote_fwds_;
        ++promote_fwd_since_eval_;
        if (pending) return;
        if (promote_fwds_ <= promote_min_steps_) return;
        if (promote_fwd_since_eval_ < promote_interval_) return;
        if (promote_decode_swaps_ <= 0) return;
        promote_fwd_since_eval_ = 0;
        if (promote_decode_used_ >= promote_decode_budget_) return;
        if (promote_skip_hit_ > 0.0) {
            const uint64_t th = cache_hits_ - promote_turn_hits0_;
            const uint64_t tm = cache_misses_ - promote_turn_miss0_;
            if (th + tm >= 1500 &&
                double(th) / double(th + tm) >= promote_skip_hit_)
                return;
        }
        int budget = promote_decode_swaps_;
        const int rem = promote_decode_budget_ - promote_decode_used_;
        if (budget > rem) budget = rem;
        promote_run(budget, promote_margin_, promote_min_hits_, false, "decode");
        promote_decode_used_ += promote_last_swaps_;
    }

    // ---- Track 1B: host-RAM KV + per-layer LRU GPU KV block cache ----
    int kv_ram_key(int il, int b) const { return il * num_blocks_ + b; }

    void kv_ram_lru_remove(int il, int key) {
        const int p = blk_prev_[size_t(key)];
        const int n = blk_next_[size_t(key)];
        if (p >= 0) blk_next_[size_t(p)] = n;
        else lru_head_[size_t(il)] = n;
        if (n >= 0) blk_prev_[size_t(n)] = p;
        else lru_tail_[size_t(il)] = p;
        blk_prev_[size_t(key)] = -1;
        blk_next_[size_t(key)] = -1;
    }

    void kv_ram_lru_push_front(int il, int key) {
        const int h = lru_head_[size_t(il)];
        blk_prev_[size_t(key)] = -1;
        blk_next_[size_t(key)] = h;
        if (h >= 0) blk_prev_[size_t(h)] = key;
        lru_head_[size_t(il)] = key;
        if (lru_tail_[size_t(il)] < 0) lru_tail_[size_t(il)] = key;
    }

    int kv_ram_take_slot(int il) {
        auto& fl = free_lists_[size_t(il)];
        if (!fl.empty()) {
            const int local = fl.back();
            fl.pop_back();
            return il * cache_per_layer_ + local;
        }
        const int vk = lru_tail_[size_t(il)];
        if (vk < 0) return -1;
        kv_ram_lru_remove(il, vk);
        const int vslot = blk_slot_[size_t(vk)];
        blk_slot_[size_t(vk)] = -1;
        h_blk_tbl_[vk] = -1;
        if (vslot >= 0) slot_blk_[size_t(vslot)] = -1;
        return vslot;
    }

    void kv_ram_prefetch_blocks(int il, const std::vector<int32_t>& blocks,
                                const std::vector<int32_t>* counts, int nctx,
                                cudaStream_t stream) {
        if (!kv_ram_) return;
        const uint8_t* layer_host =
            kv_host_master_ + size_t(il) * size_t(max_ctx_) * size_t(kv_row_bytes_);
        // Admission control: if this layer's selected block working set is
        // larger than the per-layer slice of the GPU block cache, caching
        // thrashes (measured 463 blocks/token vs 128 slots -> 0% hits and
        // 118k block copies per 32 tokens). Leave such steps on the zero-copy
        // mapped-host gather path instead of copying evicted blocks.
        if (!kv_ram_prefetch_aggr_ && int(blocks.size()) > cache_per_layer_) {
            ++kv_ram_skip_;
            return;
        }
        uint16_t ep = uint16_t(layer_epoch_[size_t(il)] + 1);
        if (ep == 0) {
            // Epoch wrap: clear this layer's access history.
            const int base = il * num_blocks_;
            for (int b = 0; b < num_blocks_; ++b) blk_seen_[size_t(base + b)] = 0;
            ep = 1;
        }
        layer_epoch_[size_t(il)] = ep;
        bool dirty = false;
        for (size_t bi = 0; bi < blocks.size(); ++bi) {
            const int b = blocks[bi];
            const int tok0 = b << kv_blk_shift_;
            if (b < 0 || b >= num_blocks_ || tok0 >= nctx || tok0 >= max_ctx_) continue;
            const int keyidx = kv_ram_key(il, b);
            int slot = blk_slot_[size_t(keyidx)];
            if (slot >= 0) {
                ++kv_ram_hit_;
                blk_seen_[size_t(keyidx)] = ep;
                kv_ram_lru_remove(il, keyidx);
                kv_ram_lru_push_front(il, keyidx);
                continue;
            }
            const bool prev_seen = blk_seen_[size_t(keyidx)] != 0 &&
                                   uint16_t(ep - blk_seen_[size_t(keyidx)]) <=
                                       uint16_t(kv_ram_seen_window_);
            const int cnt = counts ? (*counts)[bi] : 1;
            blk_seen_[size_t(keyidx)] = ep;
            // Delayed prefetch: a scattered one-off block is left to the
            // kernel's zero-copy mapped-host fallback (avoids copying 64 KB
            // to serve 1-2 selected rows). Only blocks selected again within
            // the window (or repeated within this step) are promoted into the
            // GPU block cache.
            if (!kv_ram_prefetch_aggr_ && !prev_seen && cnt < 2) {
                ++kv_ram_skip_;
                continue;
            }
            slot = kv_ram_take_slot(il);
            if (slot < 0) continue;
            blk_slot_[size_t(keyidx)] = slot;
            slot_blk_[size_t(slot)] = keyidx;
            kv_ram_lru_push_front(il, keyidx);
            h_blk_tbl_[keyidx] = slot;
            const int valid = std::min(kv_block_, max_ctx_ - tok0);
            const size_t bytes = size_t(valid) * size_t(kv_row_bytes_);
            const uint8_t* src = layer_host + size_t(tok0) * size_t(kv_row_bytes_);
            uint8_t* dst = kv_cache_ + size_t(slot) * kv_block_bytes_;
            M5_CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice,
                                          stream));
            ++kv_ram_fetch_;
            dirty = true;
        }
        if (dirty) {
            M5_CUDA_CHECK(cudaMemcpyAsync(
                d_blk_tbl_ + size_t(il) * size_t(num_blocks_),
                h_blk_tbl_ + size_t(il) * size_t(num_blocks_),
                size_t(num_blocks_) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            ++kv_ram_tbl_upload_;
        }
    }

    bool kv_ram_prefetch_viable(int nsel, int nctx) const {
        if (!kv_ram_ || !kv_ram_prefetch_on_ || nsel <= 0 || nctx <= 0) return false;
        if (kv_ram_prefetch_aggr_) return true;
        const int maxb = std::min(nsel, (nctx + kv_block_ - 1) >> kv_blk_shift_);
        return maxb <= cache_per_layer_;
    }

    void kv_ram_prefetch_sel(int il, const int32_t* hsel, int rows, int nsel, int nctx,
                             cudaStream_t stream) {
        if (!kv_ram_ || !hsel || rows <= 0 || nsel <= 0) return;
        if (!kv_ram_prefetch_aggr_ &&
            std::min(nsel * rows, (nctx + kv_block_ - 1) >> kv_blk_shift_) >
                cache_per_layer_) {
            ++kv_ram_skip_;
            return;
        }
        kv_tmp_blocks_.clear();
        kv_tmp_blocks_.reserve(size_t(rows) * size_t(nsel));
        for (int r = 0; r < rows; ++r) {
            const int32_t* s = hsel + size_t(r) * size_t(nsel);
            for (int i = 0; i < nsel; ++i) {
                const int key = s[i];
                if (key < 0 || key >= nctx) continue;
                kv_tmp_blocks_.push_back(key >> kv_blk_shift_);
            }
        }
        if (kv_tmp_blocks_.empty()) return;
        std::sort(kv_tmp_blocks_.begin(), kv_tmp_blocks_.end());
        kv_tmp_counts_.clear();
        kv_tmp_counts_.reserve(kv_tmp_blocks_.size());
        size_t w = 0;
        for (size_t i = 0; i < kv_tmp_blocks_.size();) {
            size_t j = i + 1;
            while (j < kv_tmp_blocks_.size() && kv_tmp_blocks_[j] == kv_tmp_blocks_[i]) ++j;
            kv_tmp_blocks_[w] = kv_tmp_blocks_[i];
            kv_tmp_counts_.push_back(int32_t(j - i));
            ++w;
            i = j;
        }
        kv_tmp_blocks_.resize(w);
        kv_ram_prefetch_blocks(il, kv_tmp_blocks_, &kv_tmp_counts_, nctx, stream);
    }

    void kv_ram_prefetch_contig(int il, int nctx, cudaStream_t stream) {
        if (!kv_ram_ || nctx <= 0) return;
        const int nb = (nctx + kv_block_ - 1) >> kv_blk_shift_;
        kv_tmp_blocks_.clear();
        kv_tmp_blocks_.reserve(size_t(nb));
        for (int b = 0; b < nb && b < num_blocks_; ++b) kv_tmp_blocks_.push_back(b);
        kv_ram_prefetch_blocks(il, kv_tmp_blocks_, nullptr, nctx, stream);
    }

    void kv_ram_invalidate_cache() {
        if (!kv_ram_) return;
        for (auto& v : blk_slot_) v = -1;
        for (auto& v : slot_blk_) v = -1;
        for (auto& v : blk_prev_) v = -1;
        for (auto& v : blk_next_) v = -1;
        for (auto& v : blk_seen_) v = 0;
        for (auto& v : layer_epoch_) v = 0;
        for (int l = 0; l < na_; ++l) {
            lru_head_[size_t(l)] = -1;
            lru_tail_[size_t(l)] = -1;
            auto& fl = free_lists_[size_t(l)];
            fl.clear();
            for (int s = cache_per_layer_ - 1; s >= 0; --s) fl.push_back(s);
        }
        const size_t n = size_t(na_) * size_t(num_blocks_);
        for (size_t i = 0; i < n; ++i) h_blk_tbl_[i] = -1;
        M5_CUDA_CHECK(cudaMemcpy(d_blk_tbl_, h_blk_tbl_, n * sizeof(int32_t),
                                 cudaMemcpyHostToDevice));
    }

    // Record one token's selected routes for MoE layer `il` at absolute token
    // position `pos` into the position-addressed recent-tail ring.
    inline void tail_write_row(int il, int pos, const int* ids) {
        if (tail_moe_slot_.empty() || tail_ring_.empty()) return;
        if (il < 0 || il >= int(tail_moe_slot_.size())) return;
        const int mi = tail_moe_slot_[size_t(il)];
        if (mi < 0) return;
        int slot = pos % kM5TailWindow;
        if (slot < 0) slot += kM5TailWindow;
        uint16_t* dst = tail_ring_.data() + size_t(slot) * size_t(tail_moe_elems_) +
                        size_t(mi) * kTopK;
        for (int k = 0; k < kTopK; ++k) {
            int e = ids[k];
            if (e < 0 || e >= kExperts) e = 0;
            dst[k] = uint16_t((il << 9) | e);
        }
    }

    void get_tail_route_counts_range_impl(int from_pos, int to_pos,
                                          std::vector<uint64_t>& out,
                                          int* tail_tokens) const {
        const size_t rd = layers_.size() * size_t(kExperts);
        out.assign(rd, 0);
        int tokens = 0;
        if (!tail_ring_.empty() && tail_moe_elems_ > 0 && to_pos > 0 &&
            from_pos < to_pos) {
            int lo = std::max(0, from_pos);
            int hi = std::min(to_pos, max_ctx_);
            if (hi - lo > kM5TailWindow) lo = hi - kM5TailWindow;
            if (lo < hi) {
                tokens = hi - lo;
                for (int p = lo; p < hi; ++p) {
                    const int slot = p % kM5TailWindow;
                    const uint16_t* row =
                        tail_ring_.data() + size_t(slot) * size_t(tail_moe_elems_);
                    for (int mi = 0; mi < tail_moe_layers_; ++mi) {
                        const uint16_t* e = row + size_t(mi) * kTopK;
                        for (int k = 0; k < kTopK; ++k) {
                            const uint32_t packed = e[k];
                            const uint32_t layer = packed >> 9;
                            if (layer >= layers_.size()) continue;
                            out[size_t(layer) * kExperts + (packed & 511u)] += 1;
                        }
                    }
                }
            }
        }
        if (tail_tokens) *tail_tokens = tokens;
    }

    void set_tail_route_counts_impl(const uint64_t* counts, size_t n) {
        const size_t rd = layers_.size() * size_t(kExperts);
        if (!counts || n == 0 || n != rd || layers_.empty()) {
            tail_route_counts_.clear();
            return;
        }
        tail_route_counts_.assign(counts, counts + n);
    }

    void set_recent_route_counts_impl(const uint64_t* counts, size_t n) {
        const size_t rd = layers_.size() * size_t(kExperts);
        if (!counts || n == 0 || n != rd || layers_.empty()) {
            recent_route_counts_.clear();
            return;
        }
        recent_route_counts_.assign(counts, counts + n);
    }

    void export_kv_compact_impl(void* h_kv, void* h_idx, int nctx,
                                size_t kv_layer_stride, size_t idx_layer_stride) {
        if (na_ <= 0) return;
        int len = nctx <= 0 ? max_ctx_ : std::min(nctx, max_ctx_);
        if (len <= 0) return;
        std::string err;
        M5_CUDA_CHECK(cudaDeviceSynchronize());
        if (h_kv) {
            if (kv_ram_) {
                const size_t row = size_t(kv_row_bytes_);
                const size_t src_stride = kv_host_layer_stride();
                for (int ai = 0; ai < na_; ++ai)
                    std::memcpy(static_cast<uint8_t*>(h_kv) + size_t(ai) * kv_layer_stride,
                                kv_host_master_ + size_t(ai) * src_stride,
                                size_t(len) * row);
            } else if (!kv_vmm_->copy_out_layers(h_kv, kv_layer_stride, len, err)) {
                throw std::runtime_error(err);
            }
        }
        if (h_idx) {
            if (!idx_vmm_->copy_out_layers(h_idx, idx_layer_stride, len, err))
                throw std::runtime_error(err);
        }
    }

    void import_kv_compact_impl(const void* h_kv, const void* h_idx, int nctx,
                                size_t kv_src_layer_stride,
                                size_t idx_src_layer_stride) {
        if (na_ <= 0) return;
        int len = nctx <= 0 ? max_ctx_ : std::min(nctx, max_ctx_);
        if (len <= 0) return;
        std::string err;
        if (h_kv) {
            if (kv_ram_) {
                const size_t row = size_t(kv_row_bytes_);
                const size_t dst_stride = kv_host_layer_stride();
                for (int ai = 0; ai < na_; ++ai)
                    std::memcpy(kv_host_master_ + size_t(ai) * dst_stride,
                                static_cast<const uint8_t*>(h_kv) +
                                    size_t(ai) * kv_src_layer_stride,
                                size_t(len) * row);
            } else if (!kv_vmm_->copy_in_layers(h_kv, kv_src_layer_stride, len, err)) {
                throw std::runtime_error(err);
            }
        }
        if (h_idx && !idx_vmm_->copy_in_layers(h_idx, idx_src_layer_stride, len, err))
            throw std::runtime_error(err);
        kv_written_ = true;
    }

    double prepare_decode_cache(bool reuse_if_same = false,
                                bool host_miss_decode = true) {
        slot_table_dirty_ = true;
        prepare_host_miss_ = host_miss_decode;
        if (promote_ring_init_) (void)promote_poll_pending(true);
        if (!hot_cache_enabled_ || cache_cap_ <= 0 || route_counts_.empty()) return 0.0;
        if (const char* ph = std::getenv("M5_PROMPT_HIST")) {
            if (*ph) {
                std::ofstream pf(ph);
                for (size_t i = 0; i < route_counts_.size(); ++i)
                    if (route_counts_[i])
                        pf << (i / kExperts) << " " << (i % kExperts) << " "
                           << route_counts_[i] << "\n";

            }
        }
        if (std::getenv("M5_HOT_EXPERTS_FILE")) {
            promote_refresh_rank(kHotDomainCount - 1);
            return 0.0;
        }
        // Domain classification uses the server-provided recent-tail histogram
        // when available (source prompt/request context), falling back to the
        // accumulated full-prompt route_counts_ (CLI and short prompts).
        const size_t route_dim = route_counts_.size();
        const uint64_t* chist = route_counts_.data();
        bool using_tail = false;
        if (tail_route_counts_.size() == route_dim) {
            double tn2 = 0.0;
            for (uint64_t c : tail_route_counts_) tn2 += double(c) * double(c);
            if (tn2 > 0.0) {
                chist = tail_route_counts_.data();
                using_tail = true;
            }
        }
        if (const char* td = std::getenv("M5_TAIL_DUMP")) {
            if (*td) {
                if (tail_route_counts_.size() == route_dim) {
                    std::ofstream f(std::string(td) + ".tail");
                    for (size_t i = 0; i < tail_route_counts_.size(); ++i)
                        if (tail_route_counts_[i])
                            f << (i / kExperts) << " " << (i % kExperts) << " "
                              << tail_route_counts_[i] << "\n";
                }
                if (recent_route_counts_.size() == route_dim) {
                    std::ofstream f(std::string(td) + ".recent");
                    for (size_t i = 0; i < recent_route_counts_.size(); ++i)
                        if (recent_route_counts_[i])
                            f << (i / kExperts) << " " << (i % kExperts) << " "
                              << recent_route_counts_[i] << "\n";
                }
            }
        }
        double norm2 = 0.0;
        for (size_t i = 0; i < route_dim; ++i) norm2 += double(chist[i]) * double(chist[i]);
        int best = -1;
        double best_cos = -1.0;
        double max_cli_cos = 0.0;
        const bool have_hist = norm2 > 0.0;
        if (have_hist) {
            for (int d = 0; d < kHotDomainCount; ++d) {
                const auto& dom = kHotDomains[d];
                double dot = 0.0, cn2 = 0.0;
                for (int i = 0; i < dom.centroid_n; ++i) {
                    const uint32_t v = dom.centroid[i];
                    const uint32_t key = v & 0xffffu;
                    const double cnt = double(v >> 16);
                    dot += double(chist[key]) * cnt;
                    cn2 += cnt * cnt;
                }
                const double cos = (cn2 > 0.0) ? dot / std::sqrt(norm2 * cn2) : 0.0;
                if (cos > best_cos) { best_cos = cos; best = d; }
                if (d < kHotDomainCount - 1 && cos > max_cli_cos) max_cli_cos = cos;
            }
        } else {
            // Imported prompt state (e.g. m5_prefill handoff) has no routing
            // histogram: fall back to the calibrated general-domain hot set.
            best = kHotDomainCount - 1;
            best_cos = 0.0;
        }
        const char* hd_env = std::getenv("M5_HOT_DOMAIN");
        const bool forced_domain = hd_env && *hd_env &&
                                   std::strcmp(hd_env, "none") != 0 &&
                                   std::strcmp(hd_env, "0") != 0;
        if (hd_env) {
            if (std::strcmp(hd_env, "none") == 0 || std::strcmp(hd_env, "0") == 0) return 0.0;
            if (*hd_env) {
                for (int d = 0; d < kHotDomainCount; ++d) {
                    if (std::strcmp(hd_env, kHotDomains[d].name) == 0) {
                        best = d;
                        best_cos = have_hist ? best_cos : 0.0;
                        break;
                    }
                }
            }
        }
        if (best < 0) return 0.0;
        // Low-confidence prompt histogram (e.g. long generic/code QA prompts
        // where domain cosine is weak) must not select a specialised hot set
        // that hurts decode; fall back to the calibrated general-domain set.
        // Threshold default 0.50: keeps essay (0.55), prose (0.60), codeedit
        // (0.51-0.79), agent_short (0.61) while sending agent_long (0.486)
        // to general. Env M5_HOT_CONF_MIN allows calibration A/Bs.
        double conf_min = 0.50;
        if (const char* cm = std::getenv("M5_HOT_CONF_MIN")) {
            const double v = std::atof(cm);
            if (v >= 0.0 && v <= 1.0) conf_min = v;
        }
        if (!forced_domain && have_hist && best != kHotDomainCount - 1 &&
            best_cos < conf_min) {
            if (opts_.verbose)
                std::printf("hot cache: low-confidence %s cos=%.4f < %.4f -> general\n",
                            kHotDomains[best].name, best_cos, conf_min);
            best = kHotDomainCount - 1;
        }
        selected_hot_domain_ = best;
        selected_hot_cos_ = best_cos;
        selected_general_blend_ = false;
        promote_refresh_rank(best);
        // Phase M5-8 general/agentic blend: on the server long-prompt path
        // (recent-tail histogram present) when none of the three static CLI
        // centroids (essay/prose/codeedit) reaches the confidence threshold and
        // the calibrated general set is selected, replace the static list with
        // a blend of all calibrated domain priors (equal-weight rank hedge),
        // the prompt's measured route histogram and the most recent prompt
        // tokens' routing. Short prompts, CLI runs and forced domains keep the
        // exact legacy selection (bit-identical).
        std::vector<double> general_blend_scores;
        std::vector<int32_t> general_blend_order;
        {
            const char* hpol = std::getenv("M5_HOT_POLICY");
            const bool policy_default =
                !hpol || !*hpol || std::strcmp(hpol, "domain_prompt") == 0;
            const bool blend_cond =
                using_tail && !forced_domain && have_hist &&
                best == kHotDomainCount - 1 && max_cli_cos < conf_min &&
                policy_default &&
                route_dim == size_t(model_->cfg.n_layers) * size_t(kExperts);
            if (blend_cond) {
                double w = 1.0;
                if (const char* gb = std::getenv("M5_GENERAL_BLEND")) {
                    const double v = std::atof(gb);
                    if (v >= 0.0 && v <= 1.0) w = v;
                }
                if (w > 0.0) {
                    const int nl = model_->cfg.n_layers;
                    general_blend_scores.assign(route_dim, 0.0);
                    for (int d = 0; d < kHotDomainCount; ++d) {
                        const auto& dom = kHotDomains[d];
                        for (int i = 0; i < dom.hot_n; ++i) {
                            const uint32_t packed = dom.hot[i];
                            const int l = int(packed >> 9);
                            const int e = int(packed & 511);
                            if (l < 0 || l >= nl || e < 0 || e >= kExperts) continue;
                            if (!layers_[size_t(l)].is_moe) continue;
                            const size_t idx = size_t(l) * kExperts + size_t(e);
                            general_blend_scores[idx] +=
                                0.75 * double(dom.hot_n - i) / double(dom.hot_n);
                        }
                    }
                    auto add_rank_term = [&](const uint64_t* cnt, double weight,
                                             bool square) {
                        if (!cnt || weight <= 0.0) return;
                        std::vector<std::pair<uint64_t, int32_t>> ord;
                        ord.reserve(route_dim);
                        for (int l = 0; l < nl; ++l) {
                            if (!layers_[size_t(l)].is_moe) continue;
                            for (int e = 0; e < kExperts; ++e) {
                                const size_t idx =
                                    size_t(l) * kExperts + size_t(e);
                                ord.emplace_back(cnt[idx], int32_t(idx));
                            }
                        }
                        if (ord.empty()) return;
                        std::sort(ord.begin(), ord.end(),
                                  [](const std::pair<uint64_t, int32_t>& a,
                                     const std::pair<uint64_t, int32_t>& b) {
                                      if (a.first != b.first)
                                          return a.first > b.first;
                                      return a.second < b.second;
                                  });
                        const double n = double(ord.size());
                        for (size_t r = 0; r < ord.size(); ++r) {
                            double rk = (n - double(r)) / n;
                            if (square) rk *= rk;
                            general_blend_scores[size_t(ord[r].second)] +=
                                weight * rk;
                        }
                    };
                    add_rank_term(route_counts_.data(), w, false);
                    if (recent_route_counts_.size() == route_dim) {
                        uint64_t rsum = 0;
                        for (uint64_t c : recent_route_counts_) rsum += c;
                        if (rsum > 0)
                            add_rank_term(recent_route_counts_.data(), w, true);
                    }
                    double max_s = 0.0;
                    for (double v : general_blend_scores)
                        if (v > max_s) max_s = v;
                    if (max_s > 0.0) {
                        selected_general_blend_ = true;
                        general_blend_order.reserve(route_dim);
                        for (int l = 0; l < nl; ++l) {
                            if (!layers_[size_t(l)].is_moe) continue;
                            for (int e = 0; e < kExperts; ++e)
                                general_blend_order.push_back(
                                    int32_t(l * kExperts + e));
                        }
                        std::sort(general_blend_order.begin(),
                                  general_blend_order.end(),
                                  [&](int32_t a, int32_t b) {
                                      const double sa =
                                          general_blend_scores[size_t(a)];
                                      const double sb =
                                          general_blend_scores[size_t(b)];
                                      if (sa != sb) return sa > sb;
                                      const int ra =
                                          int(promote_rank_[size_t(a)]);
                                      const int rb =
                                          int(promote_rank_[size_t(b)]);
                                      if (ra != rb) return ra < rb;
                                      return a < b;
                                  });
                        std::fill(promote_rank_.begin(), promote_rank_.end(),
                                  int16_t(4096));
                        std::fill(promote_prior_tbl_.begin(),
                                  promote_prior_tbl_.end(), 0.f);
                        for (size_t r = 0; r < general_blend_order.size(); ++r) {
                            const size_t idx = size_t(general_blend_order[r]);
                            promote_rank_[idx] = int16_t(r < 4095 ? r : 4095);
                            promote_prior_tbl_[idx] =
                                float(promote_prior_ *
                                      (general_blend_scores[idx] / max_s));
                        }
                        promote_rank_valid_ = true;
                        if (opts_.verbose)
                            std::printf(
                                "hot cache: general blend w=%.2f max_cli_cos=%.4f\n",
                                w, max_cli_cos);
                    }
                }
            }
        }
        const auto t0 = std::chrono::steady_clock::now();
        const int reserve = std::min(cache_cap_ / 16, 128);
        int max_slots = cache_cap_ - reserve;
        if (max_slots < 1) max_slots = 1;
        // Per-layer dynamic reserve: host-miss decode keeps a small per-layer
        // LRU pool (server path); direct GPU load decode must keep >= one full
        // batch of dynamic slots per layer (kMaxAssign) so same-call loads can
        // never evict each other. Hot capacity is each layer's own quant-aware
        // capacity minus its reserve.
        const int nmoe = n_moe_layers_;
        if (nmoe <= 0) return 0.0;
        auto hot_cap_for = [&](int l) -> int {
            const int cap_l = layer_slot_cap(l);
            if (cap_l <= 0) return 0;
            const int dyn_l =
                host_miss_decode
                    ? std::min(cap_l, std::max(2, cap_l / 32))
                    : std::min(cap_l, std::min(std::max(0, cap_l - 1), kMaxAssign));
            return std::max(0, cap_l - dyn_l);
        };
        int feasible = 0;
        for (int l = 0; l < int(layers_.size()); ++l)
            if (layers_[size_t(l)].is_moe) feasible += hot_cap_for(l);
        if (feasible <= 0) return 0.0;
        // Auto (hot_pin_slots_ == 0): dynamic scale with cache_cap - reserve,
        // quantized to a 64-slot grid; explicit positive budgets keep legacy
        // capped semantics. Both clamped to the per-layer reserve ceiling.
        int budget = hot_pin_slots_;
        if (budget <= 0) {
            max_slots = (max_slots / 64) * 64;
            if (max_slots < 1) max_slots = 1;
            budget = max_slots;
        } else if (budget > max_slots) {
            max_slots = (max_slots / 64) * 64;
            if (max_slots < 1) max_slots = 1;
            budget = max_slots;
        }
        if (budget > feasible) budget = feasible;
        if (const char* mp = std::getenv("M5_HOT_PIN_SLOTS")) {
            const int v = std::atoi(mp);
            if (v >= 0 && v < budget) budget = v;
        }
        if (budget <= 0) return 0.0;
        max_slots = budget;
        const auto& dom = kHotDomains[best];
        auto valid_packed = [&](uint32_t packed) {
            const int layer = int(packed >> 9);
            return layer >= 0 && layer < int(layers_.size()) &&
                   layers_[size_t(layer)].is_moe;
        };
        const char* hp_env = std::getenv("M5_HOT_POLICY");
        const char* hp = hp_env ? hp_env : (have_hist ? "domain_prompt" : "domain");
        const bool prompt_policy = std::strcmp(hp, "prompt") == 0 ||
                                   std::strcmp(hp, "prompt_domain") == 0 ||
                                   std::strcmp(hp, "domain_prompt") == 0 ||
                                   std::strcmp(hp, "hybrid") == 0;
        {
            int prompt_slots = 0;
            if (const char* ps = std::getenv("M5_HOT_PROMPT_SLOTS")) {
                prompt_slots = std::atoi(ps);
                if (prompt_slots < 0) prompt_slots = 0;
            }
            const bool prompt_depends =
                prompt_policy &&
                (std::strcmp(hp, "domain_prompt") == 0 ? (prompt_slots > 0) : true);
            if (reuse_if_same && hot_cache_prepared_ &&
                best == hot_cache_prepared_domain_ &&
                max_slots == hot_cache_prepared_slots_ && !prompt_depends) {
                if (opts_.verbose)
                    std::printf("hot cache: reuse pinned set domain=%s slots=%d\n",
                                kHotDomains[best].name, max_slots);
                return 0.0;
            }
        }
        M5_CUDA_CHECK(cudaDeviceSynchronize());
        (void)reserve;
        // Build a full ranked candidate list (all MoE experts) by policy, then
        // assign deterministic per-layer hot quotas (see below).
        const size_t route_dim_ = route_counts_.size();
        std::vector<uint32_t> cand;
        cand.reserve(size_t(nmoe) * kExperts);
        std::vector<uint8_t> seen(route_dim_, 0);
        auto take = [&](uint32_t packed) {
            if (!valid_packed(packed)) return;
            const int l = int(packed >> 9);
            const int e = int(packed & 511);
            const size_t idx = size_t(l) * kExperts + size_t(e);
            if (seen[idx]) return;
            seen[idx] = 1;
            cand.push_back(packed);
        };
        if (prompt_policy && have_hist) {
            const int n_layers_ = int(route_counts_.size() / kExperts);
            std::vector<std::pair<uint64_t, uint32_t>> pr;
            pr.reserve(4096);
            for (int l = 0; l < n_layers_; ++l) {
                for (int e = 0; e < kExperts; ++e) {
                    const uint64_t c = route_counts_[size_t(l) * kExperts + size_t(e)];
                    if (c) pr.emplace_back(c, (uint32_t(l) << 9) | uint32_t(e));
                }
            }
            std::sort(pr.begin(), pr.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            if (std::strcmp(hp, "domain_prompt") == 0) {
                int prompt_slots = 0;
                if (const char* ps = std::getenv("M5_HOT_PROMPT_SLOTS")) {
                    prompt_slots = std::atoi(ps);
                    if (prompt_slots < 0) prompt_slots = 0;
                    if (prompt_slots > max_slots) prompt_slots = max_slots;
                }
                const int domain_budget = std::max(0, max_slots - prompt_slots);
                for (int i = 0; i < dom.hot_n && i < domain_budget; ++i)
                    take(dom.hot[i]);
                if (prompt_slots > 0)
                    for (const auto& kv : pr) take(kv.second);
                for (int i = domain_budget; i < dom.hot_n; ++i) take(dom.hot[i]);
            } else if (std::strcmp(hp, "prompt_domain") == 0) {
                for (const auto& kv : pr) take(kv.second);
                for (int i = 0; i < dom.hot_n; ++i) take(dom.hot[i]);
            } else if (std::strcmp(hp, "hybrid") == 0) {
                double avg = 0.0;
                if (!pr.empty()) {
                    for (const auto& kv : pr) avg += double(kv.first);
                    avg /= double(pr.size());
                }
                double alpha = 1.0;
                if (const char* ae = std::getenv("M5_HOT_ALPHA")) alpha = std::atof(ae);
                std::unordered_map<uint32_t, int> drank;
                drank.reserve(size_t(dom.hot_n) * 2);
                for (int i = 0; i < dom.hot_n; ++i) drank[dom.hot[i]] = i;
                std::unordered_map<uint32_t, uint64_t> pcnt;
                pcnt.reserve(pr.size() * 2);
                for (const auto& kv : pr) pcnt[kv.second] = kv.first;
                std::vector<std::pair<double, uint32_t>> scored;
                scored.reserve(pr.size() + size_t(dom.hot_n));
                for (const auto& kv : pr) scored.emplace_back(double(kv.first), kv.second);
                for (int i = 0; i < dom.hot_n; ++i) {
                    const uint32_t packed = dom.hot[i];
                    if (pcnt.find(packed) != pcnt.end()) continue;
                    const double prior = alpha * avg *
                        (1.0 - double(i) / double(std::max(1, dom.hot_n)));
                    scored.emplace_back(std::max(prior, 1e-9), packed);
                }
                for (const auto& kv : pr) {
                    auto it = drank.find(kv.second);
                    if (it == drank.end()) continue;
                    const double prior = alpha * avg *
                        (1.0 - double(it->second) / double(std::max(1, dom.hot_n)));
                    for (auto& sc : scored)
                        if (sc.second == kv.second) { sc.first += prior; break; }
                }
                std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
                    if (a.first != b.first) return a.first > b.first;
                    return a.second < b.second;
                });
                for (const auto& kv : scored) take(kv.second);
            } else {  // prompt
                for (const auto& kv : pr) take(kv.second);
                for (int i = 0; i < dom.hot_n; ++i) take(dom.hot[i]);
            }
        } else {
            for (int i = 0; i < dom.hot_n; ++i) take(dom.hot[i]);
        }
        // Phase M5-8: general/agentic blend ordering (measured recent-tail
        // histogram + general prior) replaces the static general list.
        if (selected_general_blend_ && !general_blend_order.empty()) {
            cand.clear();
            std::fill(seen.begin(), seen.end(), uint8_t(0));
            for (int32_t idx : general_blend_order) {
                const uint32_t packed =
                    (uint32_t(int(idx) / kExperts) << 9) |
                    uint32_t(int(idx) % kExperts);
                take(packed);
            }
        }
        // Online promotion: when committed decode hits exist from earlier
        // turns of the session, pick the hot set by (static rank prior +
        // live hit counts) instead of the raw static list. With zero hits the
        // static ordering is reproduced exactly.
        if (promote_enabled_ && promote_hits_total() > 0) {
            std::vector<PromoteEntry> entries;
            promote_sorted_entries(entries);
            cand.clear();
            std::fill(seen.begin(), seen.end(), uint8_t(0));
            for (const auto& e : entries)
                take((uint32_t(e.layer) << 9) | uint32_t(e.expert));
        }
        // Append the deterministic rank-prior ordering to cover every MoE
        // expert (quant-aware per-layer quotas need candidates for layers that
        // are underrepresented in the static/prompt lists). Wave 4B: rank the
        // remaining experts by a cross-domain calibrated prior (max over all
        // four hot lists, weighted toward the selected domain) rather than the
        // near-zero tie that fell back to raw (layer, expert-id) order.
        if (cand.size() < size_t(nmoe) * kExperts) {
            std::vector<float> cross(route_dim_, 0.f);
            for (int d = 0; d < kHotDomainCount; ++d) {
                const auto& dd = kHotDomains[d];
                const float wsel = (d == best) ? 1.0f : 0.5f;
                for (int i = 0; i < dd.hot_n; ++i) {
                    const uint32_t packed = dd.hot[i];
                    const int l = int(packed >> 9);
                    const int e = int(packed & 511);
                    if (l < 0 || l >= int(layers_.size()) || e < 0 || e >= kExperts)
                        continue;
                    if (!layers_[size_t(l)].is_moe) continue;
                    const size_t idx = size_t(l) * kExperts + size_t(e);
                    const float s =
                        wsel * float(std::exp(-promote_alpha_ * double(i) / 512.0));
                    if (s > cross[idx]) cross[idx] = s;
                }
            }
            std::vector<std::pair<float, uint32_t>> rem;
            rem.reserve(size_t(nmoe) * kExperts - cand.size());
            for (int l = 0; l < int(layers_.size()); ++l) {
                if (!layers_[size_t(l)].is_moe) continue;
                for (int e = 0; e < kExperts; ++e) {
                    const size_t idx = size_t(l) * kExperts + size_t(e);
                    if (seen[idx]) continue;
                    rem.emplace_back(cross[idx], (uint32_t(l) << 9) | uint32_t(e));
                }
            }
            std::sort(rem.begin(), rem.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            for (const auto& kv : rem) take(kv.second);
        }
        // Deterministic per-layer hot quotas: distribute the budget across MoE
        // layers proportional to their calibrated hot demand, clamped to each
        // layer's own hot capacity (capacity minus dynamic reserve). Any
        // remainder is filled deterministically round-robin.
        std::vector<int> quota(layers_.size(), 0);
        {
            std::vector<int> cap_hot(layers_.size(), 0);
            for (int l = 0; l < int(layers_.size()); ++l)
                if (layers_[size_t(l)].is_moe)
                    cap_hot[size_t(l)] = hot_cap_for(l);
            double need_sum = 0.0;
            for (int l = 0; l < int(layers_.size()); ++l) {
                if (!layers_[size_t(l)].is_moe) continue;
                const int nd = layer_hot_need_.size() == layers_.size()
                                   ? std::max(1, layer_hot_need_[size_t(l)])
                                   : 64;
                need_sum += double(nd);
            }
            if (need_sum <= 0.0) need_sum = double(nmoe);
            int assigned = 0;
            for (int l = 0; l < int(layers_.size()); ++l) {
                if (!layers_[size_t(l)].is_moe) continue;
                const int nd = layer_hot_need_.size() == layers_.size()
                                   ? std::max(1, layer_hot_need_[size_t(l)])
                                   : 64;
                int q = int(double(budget) * double(nd) / need_sum);
                if (q > cap_hot[size_t(l)]) q = cap_hot[size_t(l)];
                if (q < 0) q = 0;
                quota[size_t(l)] = q;
                assigned += q;
            }
            int deficit = budget - assigned;
            while (deficit > 0) {
                bool any = false;
                for (int l = 0; l < int(layers_.size()) && deficit > 0; ++l) {
                    if (!layers_[size_t(l)].is_moe) continue;
                    if (quota[size_t(l)] >= cap_hot[size_t(l)]) continue;
                    ++quota[size_t(l)];
                    --deficit;
                    any = true;
                }
                if (!any) break;
            }
        }
        std::vector<uint32_t> hot_keys;
        hot_keys.reserve(size_t(budget));
        {
            // Wave 6B: optional resident-first fill. When enabled, experts
            // already resident in valid decode-pool slots (e.g. survivors of
            // the prefill borrow) are kept within each layer's quota before
            // ranking picks non-resident experts, reducing end-of-prefill H2D
            // reload bytes while preserving the total hot budget.
            static const bool resident_first = []() {
                const char* e = std::getenv("M5PF_HOT_RESIDENT_FIRST");
                return e && std::atoi(e) != 0;
            }();
            std::vector<uint8_t> res_flag;
            if (resident_first) {
                res_flag.assign(size_t(layers_.size()) * kExperts, 0);
                for (int s = 0; s < cache_cap_; ++s) {
                    const int sl = slot_layer_[size_t(s)];
                    const int se = slot_expert_[size_t(s)];
                    if (sl < 0 || se < 0 || se >= kExperts) continue;
                    if (sl >= int(layers_.size())) continue;
                    if (slot_part_layer_[size_t(s)] != sl) continue;
                    if (!slot_ready_[size_t(s)] || slot_stage_[size_t(s)] >= 0) continue;
                    res_flag[size_t(sl) * kExperts + size_t(se)] = 1;
                }
            }
            std::vector<int> layer_used(layers_.size(), 0);
            if (resident_first) {
                for (uint32_t packed : cand) {
                    const int layer = int(packed >> 9);
                    if (layer < 0 || layer >= int(layers_.size())) continue;
                    if (!res_flag[size_t(packed)]) continue;
                    if (layer_used[size_t(layer)] >= quota[size_t(layer)]) continue;
                    ++layer_used[size_t(layer)];
                    hot_keys.push_back(packed);
                    if (int(hot_keys.size()) >= budget) break;
                }
            }
            for (uint32_t packed : cand) {
                const int layer = int(packed >> 9);
                if (layer < 0 || layer >= int(layers_.size())) continue;
                if (resident_first && res_flag[size_t(packed)]) continue;
                if (layer_used[size_t(layer)] >= quota[size_t(layer)]) continue;
                ++layer_used[size_t(layer)];
                hot_keys.push_back(packed);
                if (int(hot_keys.size()) >= budget) break;
            }
        }
        if (const char* hd = std::getenv("M5_HOT_DUMP")) {
            if (*hd) {
                std::ofstream hf(hd);
                for (uint32_t pk : hot_keys)
                    hf << (pk >> 9) << " " << (pk & 511) << "\n";
            }
        }
        // Reuse matching experts already resident from prompt prefill; only
        // copy the missing hot experts from host memory. Slots are assigned
        // from the expert's own layer partition (quant-aware stride).
        std::unordered_map<uint32_t, int> key_index;
        key_index.reserve(hot_keys.size() * 2 + 1);
        for (int i = 0; i < int(hot_keys.size()); ++i) key_index[hot_keys[size_t(i)]] = i;
        std::vector<int> reuse_slot(hot_keys.size(), -1);
        std::vector<uint8_t> used_slot(size_t(cache_cap_), 0);
        int reused = 0;
        for (int s = 0; s < cache_cap_; ++s) {
            if (slot_layer_[size_t(s)] < 0 || slot_expert_[size_t(s)] < 0) continue;
            const int sl = slot_layer_[size_t(s)];
            if (slot_part_layer_[size_t(s)] != sl) continue;
            const uint32_t packed =
                (uint32_t(sl) << 9) | uint32_t(slot_expert_[size_t(s)]);
            auto it = key_index.find(packed);
            if (it != key_index.end() && slot_ready_[size_t(s)] &&
                reuse_slot[size_t(it->second)] < 0) {
                reuse_slot[size_t(it->second)] = s;
                used_slot[size_t(s)] = 1;
                ++reused;
            }
        }
        for (int i = 0; i < kStageCount; ++i) stage_used_[i] = false;
        stage_next_ = 0;
        slot_map_.clear();
        cache_next_free_ = 0;
        cache_hot_slots_ = 0;
        cache_clock_ = 0;
        std::fill(slot_layer_.begin(), slot_layer_.end(), -1);
        std::fill(slot_expert_.begin(), slot_expert_.end(), -1);
        std::fill(slot_stamp_.begin(), slot_stamp_.end(), 0);
        std::fill(slot_stage_.begin(), slot_stage_.end(), -1);
        std::fill(slot_ready_.begin(), slot_ready_.end(), 1);
        std::fill(slot_pinned_.begin(), slot_pinned_.end(), 0);
        std::vector<int> next_local(layers_.size(), 0);
        int loaded = 0;
        for (int i = 0; i < int(hot_keys.size()); ++i) {
            const uint32_t packed = hot_keys[size_t(i)];
            const int layer = int(packed >> 9);
            const int expert = int(packed & 511);
            int slot = reuse_slot[size_t(i)];
            if (slot >= 0) {
                const uint64_t key = (uint64_t(uint32_t(layer)) << 32) | uint32_t(expert);
                slot_map_[key] = slot;
                slot_table_dirty_ = true;
                slot_layer_[size_t(slot)] = layer;
                slot_expert_[size_t(slot)] = expert;
                slot_stamp_[size_t(slot)] = ++cache_clock_;
                slot_stage_[size_t(slot)] = -1;
                slot_ready_[size_t(slot)] = 1;
                slot_pinned_[size_t(slot)] = 1;
                ++loaded;
            } else {
                const int base = layer_slot_begin(layer);
                const int cap_l = layer_slot_cap(layer);
                if (base < 0) continue;
                int& j = next_local[size_t(layer)];
                while (j < cap_l && used_slot[size_t(base + j)]) ++j;
                if (j >= cap_l) continue;
                slot = base + j;
                used_slot[size_t(slot)] = 1;
                ++j;
                copy_expert_into_slot(layer, expert, slot);
                slot_pinned_[size_t(slot)] = 1;
                ++loaded;
            }
        }
        M5_CUDA_CHECK(cudaDeviceSynchronize());
        // Convert every populated pool slot's down matrix to the 0-byte
        // column-tile layout once (slots not in the hot map are free victims
        // and get repacked on future loads via slot_h2d_async).
        if (col_tile_enabled_ && !pool_coltile_ && ct_tmp_dev_) {
            for (int slot = 0; slot < cache_cap_; ++slot) {
                const int layer = slot_layer_[size_t(slot)];
                if (layer < 0) continue;
                const GpuLayer& L = layers_[size_t(layer)];
                if (!layer_down_coltile(L)) continue;
                const M5Layer& ML = model_->layers[size_t(layer)];
                uint8_t* dst = slot_ptr(slot);
                const uint64_t up_b = L.moe.up_expert_bytes;
                const uint64_t down_b = L.moe.down_expert_bytes;
                M5_CUDA_CHECK(cudaMemcpyAsync(ct_tmp_dev_, dst + up_b, size_t(down_b),
                                              cudaMemcpyDeviceToDevice, 0));
                fast::ct::repack_any(L.moe.down_exps.type, ct_tmp_dev_, dst + up_b,
                                     ML.moe.down_exps.ne0, ML.moe.down_exps.ne1,
                                     ML.moe.down_exps.row_bytes, 0);
            }
            M5_CUDA_CHECK(cudaDeviceSynchronize());
            pool_coltile_ = true;
        }
        cache_hot_slots_ = loaded;
        cache_next_free_ = cache_cap_;
        hot_cache_prepared_ = true;
        hot_cache_prepared_domain_ = best;
        hot_cache_prepared_slots_ = max_slots;
        if (std::getenv("M5_ROUTE_HIST_DECODE"))
            std::fill(route_counts_.begin(), route_counts_.end(), 0);
        const double sec =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (std::getenv("M5_TIMING")) {
            std::fprintf(stderr,
                         "[m5-gpu] hot-prep domain=%s slots=%d reused=%d loaded=%d "
                         "cap=%d sec=%.3f\n",
                         dom.name, loaded, reused, loaded - reused, cache_cap_, sec);
            std::fflush(stderr);
        }
        if (opts_.verbose)
            std::printf("hot cache: selected=%s cos=%.4f preloaded=%d reused=%d dynamic_slots=%d prep_s=%.3f\n",
                        dom.name, best_cos, loaded, reused, cache_cap_ - loaded, sec);
        return sec;
    }

    void moe_run_host_miss(int il, const M5Layer& ML, const GpuLayer& L, int M,
                           const int* ids, const float* wts, const float* host_x,
                           const float* d_latent_in, float* d_latent_acc,
                           cudaStream_t stream = 0) {
        using hclock = std::chrono::steady_clock;
        const auto t_moe0 = hclock::now();
        if (prof_active_) ++prof_h_moe_layers_;
        const GpuMoe& G = L.moe;
        const M5Moe& MH = ML.moe;
        ExpertAssignBatch ab{};
        ab.up_row_bytes = G.up_exps.row_bytes;
        ab.down_row_bytes = G.down_exps.row_bytes;
        ReduceHits rm{};
        const uint64_t up_b = G.up_expert_bytes;
        int A = 0;
        int hit_e[kMaxAssign];
        int miss_idx[kMaxAssign];
        int nmiss = 0;
        poll_adaptive_admissions();
        adaptive_admit_ = adaptive_admit_requested_ && host_miss_ && adaptive_worker_started_;
        const uint64_t layer_start_clock = cache_clock_;
        for (int t = 0; t < M; ++t) {
            for (int k = 0; k < kTopK; ++k) {
                const int a_in = t * kTopK + k;
                const int e = ids[a_in];
                const int slot = cache_try_hit(il, e);
                const uint64_t hkey = (uint64_t(uint32_t(il)) << 32) | uint32_t(e);
                const bool spill = (slot >= 0) && cpu_spill_div_ > 0 &&
                                   (((hkey * 0x9E3779B97F4A7C15ull) >> 32) %
                                    uint64_t(cpu_spill_div_) == 0);
                if (slot >= 0 && !spill) {
                    ++cache_hits_;
                    uint8_t* up_ptr = slot_ptr(slot);
                    ab.up[A] = up_ptr;
                    ab.down[A] = up_ptr + up_b;
                    ab.tok[A] = int16_t(t);
                    ab.w[A] = wts[a_in];
                    rm.tok[A] = int16_t(t);
                    hit_e[A] = e;
                    ++A;
                } else {
                    ++cache_misses_;
                    miss_idx[nmiss++] = a_in;
                }
            }
        }
        rm.n = A;
        ab.n = A;
        // Group identical experts across batch tokens for GPU hits. Members
        // are packed contiguously per group (off[g], cnt[g]).
        ExpertGroupAssign gb{};
        gb.up_row_bytes = G.up_exps.row_bytes;
        gb.down_row_bytes = G.down_exps.row_bytes;
        int hit_group[kMaxAssign];
        for (int a = 0; a < A; ++a) {
            int g = -1;
            for (int q = 0; q < gb.ngroups; ++q) {
                if (gb.up[q] == ab.up[a]) { g = q; break; }
            }
            if (g < 0) {
                g = gb.ngroups++;
                gb.up[g] = ab.up[a];
                gb.down[g] = ab.down[a];
                gb.cnt[g] = 0;
            }
            hit_group[a] = g;
            gb.cnt[g] += 1;
        }
        int cur_off[kMaxAssign];
        int running = 0;
        for (int g = 0; g < gb.ngroups; ++g) {
            gb.off[g] = running;
            cur_off[g] = running;
            running += gb.cnt[g];
        }
        gb.nmembers = running;
        for (int a = 0; a < A; ++a) {
            const int g = hit_group[a];
            const int mi = cur_off[g]++;
            gb.mtok[mi] = ab.tok[a];
            gb.ma[mi] = int16_t(a);
            gb.mw[mi] = ab.w[a];
        }
        (void)hit_e;
        // Launch GPU hit work first so CPU miss compute / DMA overlap it.
        if (A > 0) {
            if (fast_kernels_enabled()) {
                if (q4t_enabled()) {
                    Q4TStreamScratch& sc = q4t_scratch(stream);
                    q81::Q4TMoeScratch qs{};
                    qs.qx_up = sc.q8; qs.ds_up = sc.ds;
                    qs.qx_eup = sc.q8; qs.ds_eup = sc.ds; qs.masks = sc.masks;
                    q81::moe_hits_q4t(G.up_exps.type, G.down_exps.type,
                                      G.up_exps.row_bytes, G.down_exps.row_bytes,
                                      kLatent, kExpertHidden, ab.up, ab.down, ab.tok,
                                      ab.w, A, M, d_latent_in, eup_assign_, edown_assign_,
                                      qs, q4t_skip_enabled(), stream);
                } else {
                    fast::moe_hits(G.up_exps.type, G.down_exps.type, G.up_exps.row_bytes,
                                   G.down_exps.row_bytes, kLatent, kExpertHidden, ab.up,
                                   ab.down, ab.tok, ab.w, A, M, d_latent_in, eup_assign_,
                                   edown_assign_, 0, 0, stream, pool_coltile_, d_ct_masks_,
                                   d_ct_cmasks_);
                }
            } else if (group_hits_ && M >= 2 && M <= 4 && gb.ngroups < A) {
                GroupGather gg{};
                gg.src = d_latent_in;
                gg.dst = edown_assign_;
                gg.n = gb.nmembers;
                gg.width = kLatent;
                for (int m = 0; m < gb.nmembers; ++m) gg.tok[m] = gb.mtok[m];
                const int total = gb.nmembers * kLatent;
                gather_group_rows_kernel<<<(total + 255) / 256, 256>>>(gg);
                launch_moe_up_group_exact(G.up_exps.type, gb, edown_assign_, eup_assign_);
                launch_moe_down_group_exact(G.down_exps.type, gb, eup_assign_, edown_assign_);
            } else {
                launch_moe_up_assign(G.up_exps.type, ab, A, d_latent_in, eup_assign_);
                launch_moe_down_assign(G.down_exps.type, ab, A, eup_assign_, edown_assign_);
            }
        }
        prof_mark("hit_launch");
        const auto t_moe_prep_end = hclock::now();
        if (prof_active_)
            prof_h_moe_prep_ms_ +=
                std::chrono::duration<double, std::milli>(t_moe_prep_end - t_moe0).count();
        std::fill(pin_miss_, pin_miss_ + size_t(M) * kLatent, 0.f);
        const uint8_t* up_ptrs[kMaxAssign];
        const uint8_t* down_ptrs[kMaxAssign];
        const float* job_x[kMaxAssign];
        float job_w[kMaxAssign];
        int job_tok[kMaxAssign];
        int job_eid[kMaxAssign];
        int nj = 0;
        for (int mi = 0; mi < nmiss; ++mi) {
            const int a_in = miss_idx[mi];
            const int t = a_in / kTopK;
            const int e = ids[a_in];
            // Admit to GPU cache asynchronously (if enabled); CPU computes this
            // token while the copy runs on copy_stream_.
            if (admit_misses_) cache_admit_async(il, e, L, ML, layer_start_clock);
            up_ptrs[nj] = MH.up_exps.data + uint64_t(e) * MH.up_exps.expert_stride();
            down_ptrs[nj] = MH.down_exps.data + uint64_t(e) * MH.down_exps.expert_stride();
            job_x[nj] = host_x + size_t(t) * kLatent;
            job_w[nj] = wts[a_in];
            job_tok[nj] = t;
            job_eid[nj] = e;
            ++nj;
        }
        if (adaptive_admit_) {
            for (int mi = 0; mi < nmiss; ++mi)
                maybe_admit_miss(il, ids[miss_idx[mi]], L, ML, layer_start_clock);
        }
        if (debug_dedup_ && M > 1) {
            const int Ntot = M * kTopK;
            dedup_total_ += uint64_t(Ntot);
            int uniq = 0;
            for (int a = 0; a < Ntot; ++a) {
                bool dup = false;
                for (int b = 0; b < a; ++b)
                    if (ids[b] == ids[a]) { dup = true; break; }
                if (!dup) ++uniq;
            }
            dedup_unique_ += uint64_t(uniq);
            dedup_miss_total_ += uint64_t(nmiss);
            int um = 0;
            for (int a = 0; a < nmiss; ++a) {
                const int ea = ids[miss_idx[a]];
                bool dup = false;
                for (int b = 0; b < a; ++b)
                    if (ids[miss_idx[b]] == ea) { dup = true; break; }
                if (!dup) ++um;
            }
            dedup_miss_unique_ += uint64_t(um);
        }
        if (nj > 0 && !skip_cpu_miss_) {
            const auto tm0 = std::chrono::steady_clock::now();
            if (down_sidecar_ || up_sidecar_) {
                host_experts_layer_down_repacked(
                    MH.up_exps.type, MH.up_exps.row_bytes, MH.down_exps.type,
                    MH.down_exps.row_bytes, kLatent, kExpertHidden, M, nj, up_ptrs,
                    down_ptrs, job_x, job_w, job_tok, job_eid, ML.index, down_sidecar_,
                    pin_miss_, host_eup_batch_.data(), host_edown_batch_.data(), 0,
                    up_sidecar_);
            } else {
                host_experts_layer(MH.up_exps.type, MH.up_exps.row_bytes, MH.down_exps.type,
                                   MH.down_exps.row_bytes, kLatent, kExpertHidden, M, nj,
                                   up_ptrs, down_ptrs, job_x, job_w, job_tok, pin_miss_,
                                   host_eup_batch_.data(), host_edown_batch_.data());
            }
            const double cpu_dt =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - tm0).count();
            timings_.expert_cpu_s += cpu_dt;
            if (prof_active_) prof_h_moe_cpu_ms_ += cpu_dt * 1e3;
        }
        prof_mark("cpu_done");
        const auto t_moe_post0 = hclock::now();
        M5_CUDA_CHECK(cudaMemcpyAsync(d_latent_acc, pin_miss_, size_t(M) * kLatent * 4,
                                      cudaMemcpyHostToDevice, stream));
        if (A > 0) {
            moe_hits_reduce_kernel<<<(M * kLatent + 255) / 256, 256, 0, stream>>>(
                edown_assign_, rm, d_latent_acc, M);
        }
        if (prof_active_)
            prof_h_moe_post_ms_ +=
                std::chrono::duration<double, std::milli>(hclock::now() - t_moe_post0).count();
        (void)t_moe_prep_end;
    }

    bool init(const M5Model* model, const M5GpuOptions& opts, std::string& err) {
        try {
            const bool dbg_time = std::getenv("M5_TIMING") != nullptr;
            using htclock = std::chrono::steady_clock;
            const auto ht_all0 = htclock::now();
            auto ht_now = []() { return htclock::now(); };
            auto ht_sec = [](htclock::time_point a, htclock::time_point b) {
                return std::chrono::duration<double>(b - a).count();
            };
            double ht_dense = 0, ht_kv = 0, ht_scratch = 0, ht_pool = 0, ht_tail = 0;
            model_ = model;
            opts_ = opts;
            g_q4t_force_off = opts.admit_misses;
            max_ctx_ = opts.max_ctx;
            if (max_ctx_ <= 0) throw std::runtime_error("max_ctx must be > 0");
            host_avx512_ = host_avx512_available();
            host_miss_ = opts.host_miss && host_avx512_;
            admit_misses_ = opts.admit_misses;
            if (!opts.host_down_sidecar.empty()) {
                char herr[512] = {};
                const auto st0 = std::chrono::steady_clock::now();
                down_sidecar_ = host_down_sidecar_open(opts.host_down_sidecar.c_str(), 1,
                                                       herr, sizeof herr);
                if (!down_sidecar_)
                    throw std::runtime_error(std::string("host-down sidecar open failed: ") +
                                             (herr[0] ? herr : "unknown error"));
                const HostDownSidecarHeader* dh = host_down_sidecar_header(down_sidecar_);
                const uint64_t expect_record =
                    uint64_t(138) * uint64_t(kLatent) * uint64_t(kExpertHidden / 256);
                if (!dh || dh->K != kLatent || dh->N != kExpertHidden ||
                    dh->num_experts != uint32_t(kExperts) ||
                    dh->num_layers < uint32_t(model_->cfg.n_layers) ||
                    dh->record_bytes != expect_record) {
                    host_down_sidecar_close(down_sidecar_);
                    down_sidecar_ = nullptr;
                    throw std::runtime_error("host-down sidecar geometry mismatch");
                }
                bool sidecar_prefault = true;
                if (const char* pf = std::getenv("M5_SIDECAR_PREFAULT"))
                    sidecar_prefault = std::atoi(pf) != 0;
                int sidecar_present = 0;
                uint64_t sidecar_pages = 0;
                volatile uint8_t pf_sink = 0;
                for (int il = 0; il < model_->cfg.n_layers; ++il) {
                    const M5Layer& ML = model_->layers[size_t(il)];
                    if (!ML.is_moe) continue;
                    for (int e = 0; e < kExperts; ++e) {
                        const uint8_t* pk = host_down_sidecar_lookup(
                            down_sidecar_, il, e, ML.moe.down_exps.type, kLatent,
                            kExpertHidden);
                        if (!pk) continue;
                        ++sidecar_present;
                        if (sidecar_prefault) {
                            for (uint64_t off = 0; off < dh->record_bytes; off += 4096) {
                                pf_sink ^= pk[off];
                                ++sidecar_pages;
                            }
                        }
                    }
                }
                (void)pf_sink;
                const double open_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                              st0).count();
                if (opts.verbose)
                    std::printf("host-down sidecar: path=%s records=%d total_mb=%.1f "
                                "record_b=%.0f open_ms=%.2f prefault=%d pages=%llu\n",
                                opts.host_down_sidecar.c_str(), sidecar_present,
                                double(dh->total_bytes) / (1024.0 * 1024.0),
                                double(dh->record_bytes), open_ms, int(sidecar_prefault),
                                (unsigned long long)sidecar_pages);
            }
            {
                std::string up_path = opts.host_up_sidecar;
                bool up_disabled = false;
                if (const char* ev = std::getenv("M5_UP_SIDECAR")) {
                    if (std::strcmp(ev, "0") == 0 || std::strcmp(ev, "off") == 0) {
                        up_path.clear();
                        up_disabled = true;
                    } else if (std::strcmp(ev, "1") == 0 || std::strcmp(ev, "on") == 0 ||
                               std::strcmp(ev, "auto") == 0) {
                        up_path = "auto";
                    } else if (*ev) {
                        up_path = ev;
                    }
                }
                // Opt-in via --host-up-sidecar / M5_UP_SIDECAR=<path> (or "1"
                // to auto-detect a sibling .up_sidecar.bin next to the down
                // sidecar).  Measured engine A/B: packed-up is bit-exact but
                // its +21.8% row bytes make the CPU miss path slower, so it
                // stays off by default.
                if (up_path == "auto" && !up_disabled && !opts.host_down_sidecar.empty()) {
                    std::string d = opts.host_down_sidecar;
                    const size_t p = d.rfind(".down_sidecar.bin");
                    if (p != std::string::npos) {
                        std::string cand = d.substr(0, p) + ".up_sidecar.bin";
                        std::ifstream tf(cand);
                        if (tf.good()) up_path = cand;
                    }
                }
                if (!up_path.empty()) {
                    const auto u0 = std::chrono::steady_clock::now();
                    HostUpSidecar* us = host_up_sidecar_open(up_path.c_str(), 1);
                    const HostUpSidecarHeader* uh = us ? host_up_sidecar_header(us) : nullptr;
                    if (us && (!uh || uh->K != kLatent || uh->N != kExpertHidden ||
                               uh->num_experts != uint32_t(kExperts))) {
                        host_up_sidecar_close(us);
                        us = nullptr;
                    }
                    if (us) {
                        up_sidecar_ = us;
                        bool up_prefault = true;
                        if (const char* pf = std::getenv("M5_SIDECAR_PREFAULT"))
                            up_prefault = std::atoi(pf) != 0;
                        const size_t rec_b = size_t(kExpertHidden / 256) * size_t(kLatent) *
                                             size_t(kHostUpChunkBytes);
                        int present = 0;
                        uint64_t pages = 0;
                        volatile uint8_t pf_sink = 0;
                        for (int il = 0; il < model_->cfg.n_layers; ++il) {
                            const M5Layer& ML = model_->layers[size_t(il)];
                            if (!ML.is_moe) continue;
                            for (int e = 0; e < kExperts; ++e) {
                                const uint8_t* pk = host_up_sidecar_lookup(
                                    up_sidecar_, il, e, ML.moe.up_exps.type, kLatent,
                                    kExpertHidden);
                                if (!pk) continue;
                                ++present;
                                if (up_prefault) {
                                    for (size_t off = 0; off < rec_b; off += 4096) {
                                        pf_sink ^= pk[off];
                                        ++pages;
                                    }
                                }
                            }
                        }
                        (void)pf_sink;
                        const double open_ms = std::chrono::duration<double, std::milli>(
                                                   std::chrono::steady_clock::now() - u0)
                                                   .count();
                        if (opts.verbose)
                            std::printf("host-up sidecar: path=%s records=%d total_mb=%.1f "
                                        "record_b=%zu open_ms=%.2f prefault=%d pages=%llu\n",
                                        up_path.c_str(), present,
                                        double(uh->total_bytes) / (1024.0 * 1024.0), rec_b,
                                        open_ms, int(up_prefault),
                                        (unsigned long long)pages);
                    } else if (opts.verbose) {
                        std::printf("host-up sidecar: open/geometry failed for %s\n",
                                    up_path.c_str());
                    }
                }
            }
            skip_cpu_miss_ = std::getenv("M5_SKIP_CPU_MISS") != nullptr;
            {
                const char* e = std::getenv("M5_CPU_SPILL_DIV");
                if (e) cpu_spill_div_ = std::atoi(e);
            }
            debug_layers_ = debug_flag("layers") || std::getenv("M5_DEBUG_LAYERS") != nullptr;
            debug_l0_ = debug_flag("gdn0") || std::getenv("M5_DEBUG_L0") != nullptr;
            debug_attn_ = debug_flag("attn");
            debug_moe_ = debug_flag("moe");
            debug_dedup_ = std::getenv("M5_DEBUG_DEDUP") != nullptr;
            if (const char* gh = std::getenv("M5_GROUP_HITS")) group_hits_ = std::atoi(gh) != 0;
            hot_cache_enabled_ = opts.hot_cache;
            if (const char* hc = std::getenv("M5_HOT_CACHE")) {
                if (std::strcmp(hc, "0") == 0) hot_cache_enabled_ = false;
            }
            hot_pin_slots_ = opts.hot_pin_slots;
            if (const char* rh = std::getenv("M5_ROUTE_HIST")) route_hist_path_ = rh;
            if (hot_cache_enabled_ || !route_hist_path_.empty()) {
                route_counts_.assign(size_t(model->cfg.n_layers) * kExperts, 0);
                batch_route_delta_.assign(size_t(kMaxBatch) * size_t(model->cfg.n_layers) *
                                              kExperts,
                                          0);
            }
            {
                tail_moe_slot_.assign(size_t(model->cfg.n_layers), -1);
                tail_moe_layers_ = 0;
                for (int il = 0; il < model->cfg.n_layers; ++il)
                    if (model->layers[size_t(il)].is_moe)
                        tail_moe_slot_[size_t(il)] = tail_moe_layers_++;
                tail_moe_elems_ = tail_moe_layers_ * kTopK;
                if (tail_moe_elems_ > 0)
                    tail_ring_.assign(size_t(kM5TailWindow) * size_t(tail_moe_elems_), 0);
                tail_route_counts_.clear();
                recent_route_counts_.clear();
                selected_hot_cos_ = 0.0;
                selected_general_blend_ = false;
            }
            {
                // Track 1A: tie-preserving online hot-expert promotion.
                // Default is decided by paired capped A/B (see docs); env
                // M5_PROMOTE=0|1 overrides (also 0/off, 1/on).
                bool on = true;  // paired A/B winner (session +4.2% edit, session +6.9%)
                if (const char* pe = std::getenv("M5_PROMOTE")) {
                    if (std::strcmp(pe, "0") == 0 || std::strcmp(pe, "off") == 0)
                        on = false;
                    else if (std::strcmp(pe, "1") == 0 || std::strcmp(pe, "on") == 0)
                        on = true;
                    else if (*pe)
                        on = std::atoi(pe) != 0;
                }
                promote_enabled_ = on && hot_cache_enabled_;
                if (const char* e = std::getenv("M5_PROMOTE_ALPHA"))
                    promote_alpha_ = std::atof(e);
                if (const char* e = std::getenv("M5_PROMOTE_PRIOR"))
                    promote_prior_ = std::atof(e);
                if (const char* e = std::getenv("M5_PROMOTE_MARGIN"))
                    promote_margin_ = std::atof(e);
                if (const char* e = std::getenv("M5_PROMOTE_TURN_MARGIN"))
                    promote_turn_margin_ = std::atof(e);
                if (const char* e = std::getenv("M5_PROMOTE_MIN_HITS"))
                    promote_min_hits_ = std::max(1, std::atoi(e));
                if (const char* e = std::getenv("M5_PROMOTE_DECODE_SWAPS"))
                    promote_decode_swaps_ = std::max(0, std::atoi(e));
                if (const char* e = std::getenv("M5_PROMOTE_DECODE_BUDGET"))
                    promote_decode_budget_ = std::max(0, std::atoi(e));
                if (const char* e = std::getenv("M5_PROMOTE_INTERVAL"))
                    promote_interval_ = std::max(1, std::atoi(e));
                if (const char* e = std::getenv("M5_PROMOTE_MIN_STEPS"))
                    promote_min_steps_ = std::max(0, std::atoi(e));
                if (const char* e = std::getenv("M5_PROMOTE_TURN_SWAPS"))
                    promote_turn_swaps_ = std::max(0, std::atoi(e));
                if (const char* e = std::getenv("M5_PROMOTE_SKIP_HIT"))
                    promote_skip_hit_ = std::atof(e);
                promote_log_ = std::getenv("M5_PROMOTE_LOG") != nullptr;
                if (promote_enabled_) {
                    const size_t pn = size_t(model->cfg.n_layers) * kExperts;
                    promote_hits_.assign(pn, 0);
                    promote_rank_.assign(pn, int16_t(4096));
                    promote_prior_tbl_.assign(pn, 0.f);
                    promote_slot_of_.assign(pn, -1);
                    promote_pinned_flag_.assign(pn, 0);
                    promote_batch_delta_.assign(
                        size_t(kMaxBatch) * size_t(model->cfg.n_layers) * kExperts, 0);
                    promote_rank_valid_ = false;
                } else {
                    promote_hits_.clear();
                    promote_batch_delta_.clear();
                }
            }
            {
                const char* aa = std::getenv("M5_ADAPTIVE_ADMIT");
                adaptive_admit_requested_ = aa && std::strcmp(aa, "0") != 0;
                if (const char* th = std::getenv("M5_ADMIT_THRESH")) {
                    int v = std::atoi(th);
                    if (v >= 1) admit_threshold_ = v;
                }
                if (adaptive_admit_requested_)
                    miss_counts_.assign(size_t(model->cfg.n_layers) * kExperts, 0);
            }
            init_quant_tables();
            const auto ht_t_dense0 = ht_now();
            const auto& c = model->cfg;
            layers_.resize(size_t(c.n_layers));
            for (int il = 0; il < c.n_layers; ++il) {
                const M5Layer& ML = model->layers[size_t(il)];
                GpuLayer& L = layers_[size_t(il)];
                L.is_gdn = ML.is_gdn;
                L.has_ffn = ML.has_ffn;
                L.is_moe = ML.is_moe;
                L.attn_norm = upload_f32(ML.attn_norm);
                L.hc_attn.read = upload_floats(ML.hc_attn.read, 3);
                L.hc_attn.write = upload_floats(ML.hc_attn.write, 3);
                L.hc_attn.mix = upload_floats(ML.hc_attn.mixf, 9);
                if (ML.has_ffn) {
                    L.ffn_norm = upload_f32(ML.ffn_norm);
                    L.hc_ffn.read = upload_floats(ML.hc_ffn.read, 3);
                    L.hc_ffn.write = upload_floats(ML.hc_ffn.write, 3);
                    L.hc_ffn.mix = upload_floats(ML.hc_ffn.mixf, 9);
                }
                if (ML.is_gdn) {
                    L.gdp_idx = ng_++;
                    const M5Gdn& g = ML.gdn;
                    L.gdn.q = upload_mat(g.q);
                    L.gdn.k = upload_mat(g.k);
                    L.gdn.v = upload_mat(g.v);
                    L.gdn.gate = upload_mat(g.gate);
                    L.gdn.out = upload_mat(g.out);
                    L.gdn.alpha = upload_mat(g.alpha);
                    L.gdn.beta = upload_mat(g.beta);
                    L.gdn.ssm_a = upload_f32(g.ssm_a);
                    L.gdn.ssm_dt = upload_f32(g.ssm_dt);
                    L.gdn.conv = upload_f32(g.conv);
                    L.gdn.norm = upload_f32(g.norm);
                } else {
                    L.attn_idx = na_++;
                    const M5Attn& A = ML.attn;
                    L.attn.q = upload_mat(A.q);
                    L.attn.k = upload_mat(A.k);
                    L.attn.v = upload_mat(A.v);
                    L.attn.out = upload_mat(A.out);
                    L.attn.idx_q_norm_w = upload_f32(A.idx_q_norm_w);
                    L.attn.idx_q_norm_b = upload_f32(A.idx_q_norm_b);
                    L.attn.idx_k_norm_w = upload_f32(A.idx_k_norm_w);
                    L.attn.idx_k_norm_b = upload_f32(A.idx_k_norm_b);
                    L.attn.idx_q_b = upload_mat(A.idx_q_b);
                    L.attn.idx_k = upload_mat(A.idx_k);
                    L.attn.idx_proj = upload_mat(A.idx_proj);
                }
                if (ML.is_moe) {
                    L.hc_moe_read = upload_f32(ML.hc_moe_read);
                    const M5Moe& M = ML.moe;
                    L.moe.gate_inp = upload_mat(M.gate_inp);
                    L.moe.latent_down = upload_mat(M.latent_down);
                    L.moe.latent_up = upload_mat(M.latent_up);
                    L.moe.up_shexp = upload_mat(M.up_shexp);
                    L.moe.down_shexp = upload_mat(M.down_shexp);
                    L.moe.bias_host = reinterpret_cast<const float*>(M.bias.data);
                    L.moe.bias_dev = upload_f32(M.bias);
                    L.moe.pre_exp_norm = upload_f32(M.pre_exp_norm);
                    L.moe.routed_norm = upload_f32(M.routed_norm);
                    L.moe.up_exps = host_mat(M.up_exps);
                    L.moe.down_exps = host_mat(M.down_exps);
                    L.moe.up_expert_bytes = M.up_exps.expert_stride();
                    L.moe.down_expert_bytes = M.down_exps.expert_stride();
                } else if (ML.has_ffn) {
                    L.dense.up = upload_mat(ML.dense.up);
                    L.dense.down = upload_mat(ML.dense.down);
                }
            }
            {
                const char* hs = std::getenv("M5_HEAD_SOA");
                // Opt-in: SoA head needs R>=2 token reuse to win; at M=1
                // (plain decode / MTP fallbacks) it is ~0.75% slower than the
                // row kernel, so default remains the final22 row head.
                const bool head_soa_on =
                    hs && (std::strcmp(hs, "1") == 0 || std::strcmp(hs, "on") == 0);
                const bool head_q4t_on =
                    !head_soa_on && q4t_enabled() && model->output.type == T_Q4_K &&
                    q81::q4t_supported(model->output.type, model->output.ne0,
                                       model->output.ne1);
                if (head_q4t_on) {
                    const int64_t K = model->output.ne0, N = model->output.ne1;
                    void* tmp = nullptr;
                    M5_CUDA_CHECK(cudaMalloc(&tmp, size_t(model->output.nbytes)));
                    M5_CUDA_CHECK(cudaMemcpy(tmp, model->output.data,
                                             size_t(model->output.nbytes),
                                             cudaMemcpyHostToDevice));
                    uint8_t* buf = alloc_dev<uint8_t>(size_t(model->output.nbytes));
                    q81::q4t_repack(model->output.type,
                                    reinterpret_cast<const uint8_t*>(tmp), buf, K, N,
                                    model->output.row_bytes, 0);
                    M5_CUDA_CHECK(cudaStreamSynchronize(0));
                    M5_CUDA_CHECK(cudaGetLastError());
                    M5_CUDA_CHECK(cudaFree(tmp));
                    output_.type = model->output.type;
                    output_.d = buf;
                    output_.K = K;
                    output_.N = N;
                    output_.row_bytes = model->output.row_bytes;
                    output_.bytes = size_t(model->output.nbytes);
                    output_q4t_ = true;
                } else if (head_soa_on && model->output.type == T_Q4_K &&
                    fast_kernels_enabled() && (model->output.ne0 % 256) == 0 &&
                    model->output.ne0 > 0 && model->output.ne1 > 0) {
                    const int64_t K = model->output.ne0, N = model->output.ne1;
                    void* tmp = nullptr;
                    M5_CUDA_CHECK(cudaMalloc(&tmp, size_t(model->output.nbytes)));
                    M5_CUDA_CHECK(cudaMemcpy(tmp, model->output.data,
                                             size_t(model->output.nbytes),
                                             cudaMemcpyHostToDevice));
                    const int64_t rt = (N + fast::kHeadTileRows - 1) / fast::kHeadTileRows;
                    const size_t soa_bytes =
                        size_t(rt) * size_t(fast::kHeadTileRows) * size_t(K / 256) * 144;
                    uint8_t* soa = alloc_dev<uint8_t>(soa_bytes);
                    fast::head_soa_repack(reinterpret_cast<const uint8_t*>(tmp), K, N,
                                          model->output.row_bytes, soa, 0);
                    M5_CUDA_CHECK(cudaStreamSynchronize(0));
                    M5_CUDA_CHECK(cudaGetLastError());
                    M5_CUDA_CHECK(cudaFree(tmp));
                    output_.type = T_Q4_K;
                    output_.d = soa;
                    output_.K = K;
                    output_.N = N;
                    output_.row_bytes = uint64_t(K / 256) * 144;
                    output_.bytes = soa_bytes;
                    output_.head_soa = true;
                    output_soa_ = true;
                } else {
                    output_ = upload_mat(model->output);
                }
            }
            output_norm_ = upload_f32(model->output_norm);
            hc_head_read_ = upload_f32(model->hc_head_read);
            {
                const auto t1 = ht_now();
                ht_dense = ht_sec(ht_t_dense0, t1);
            }

            // Persistent state.
            const auto ht_t_kv0 = ht_now();
            kv_mode_ = opts.kv_mode ? opts.kv_mode : (opts.kv_fp16 ? 1 : 0);
            if (kv_mode_ < 0 || kv_mode_ > 2)
                throw std::runtime_error("M5Gpu: invalid kv_mode");
            if (kv_mode_ == 2 && !fast_kernels_enabled())
                throw std::runtime_error("M5Gpu: kv-mode k8v4rot requires fast kernels");
            kv_fp16_ = (kv_mode_ == 1);
            kv_row_bytes_ = (kv_mode_ == 0) ? 2048 : ((kv_mode_ == 1) ? 1024 : 416);
            idx_row_bytes_ = (kv_mode_ == 2) ? 136 : 512;
            gdp_state_ = alloc_f32(size_t(ng_) * kNG * kVD * kKD);
            conv_hist_ = alloc_f32(size_t(ng_) * 3 * kConvCh);
            kv_written_ = false;
            kv_ram_ = false;
            if (const char* e = std::getenv("M5_KV_RAM")) {
                if (std::strcmp(e, "1") == 0 || std::strcmp(e, "on") == 0) kv_ram_ = true;
            }
            if (kv_ram_ && (kv_mode_ != 1 || na_ <= 0)) {
                std::fprintf(stderr,
                             "[m5-gpu] M5_KV_RAM requires kv_mode=fp16 with attention "
                             "layers; disabled\n");
                kv_ram_ = false;
            }
            if (na_ > 0) {
                // k8v4rot also supports the lazy VMM arena: its 416/136-byte
                // rows map 4x/3.8x fewer physical bytes than fp16 KV, which
                // preserves the short-context expert pool and recovers ~600
                // hot slots at 200K.
                bool use_vmm = max_ctx_ > 16384;
                if (const char* ev = std::getenv("M5_KV_VMM")) {
                    if (std::strcmp(ev, "0") == 0 || std::strcmp(ev, "off") == 0)
                        use_vmm = false;
                    else if (std::strcmp(ev, "1") == 0 || std::strcmp(ev, "on") == 0)
                        use_vmm = true;
                }
                int init_tokens = opts.initial_kv_tokens < 0
                                      ? max_ctx_
                                      : std::min(max_ctx_, std::max(0, opts.initial_kv_tokens));
                std::string verr;
                if (kv_ram_) {
                    // Track 1B: host pinned (mapped) KV master + GPU block cache.
                    int blk = 64;
                    if (const char* e = std::getenv("M5_KV_RAM_BLOCK")) {
                        const int v = std::atoi(e);
                        if (v >= 16 && v <= 512) blk = v;
                    }
                    int p2 = 16, sh = 4;
                    while ((p2 << 1) <= blk) { p2 <<= 1; ++sh; }
                    kv_block_ = p2;
                    kv_blk_shift_ = sh;
                    kv_blk_mask_ = p2 - 1;
                    num_blocks_ = (max_ctx_ + kv_block_ - 1) / kv_block_;
                    kv_block_bytes_ = size_t(kv_block_) * size_t(kv_row_bytes_);
                    int cache_mb = 64;
                    if (const char* e = std::getenv("M5_KV_RAM_CACHE_MB")) {
                        const int v = std::atoi(e);
                        if (v >= 8 && v <= 4096) cache_mb = v;
                    }
                    kv_cache_blocks_ =
                        int((size_t(cache_mb) << 20) / kv_block_bytes_);
                    cache_per_layer_ = kv_cache_blocks_ / na_;
                    if (cache_per_layer_ < 1) cache_per_layer_ = 1;
                    kv_cache_blocks_ = cache_per_layer_ * na_;
                    const size_t layer_bytes = size_t(max_ctx_) * size_t(kv_row_bytes_);
                    if (opts.kv_ram_host && opts.kv_ram_host_dev &&
                        opts.kv_ram_host_layer_bytes >= layer_bytes) {
                        kv_host_master_ = static_cast<uint8_t*>(opts.kv_ram_host);
                        kv_host_master_dev_ = static_cast<uint8_t*>(opts.kv_ram_host_dev);
                        kv_host_master_owned_ = false;
                    } else {
                        void* hp = nullptr;
                        M5_CUDA_CHECK(cudaHostAlloc(&hp, size_t(na_) * layer_bytes,
                                                    cudaHostAllocMapped));
                        void* dp = nullptr;
                        M5_CUDA_CHECK(cudaHostGetDevicePointer(&dp, hp, 0));
                        kv_host_master_ = static_cast<uint8_t*>(hp);
                        kv_host_master_dev_ = static_cast<uint8_t*>(dp);
                        kv_host_master_owned_ = true;
                    }
                    void* cp = nullptr;
                    M5_CUDA_CHECK(
                        cudaMalloc(&cp, size_t(kv_cache_blocks_) * kv_block_bytes_));
                    allocs_.push_back(cp);
                    kv_cache_ = reinterpret_cast<uint8_t*>(cp);
                    d_blk_tbl_ = alloc_dev<int32_t>(size_t(na_) * size_t(num_blocks_));
                    M5_CUDA_CHECK(cudaHostAlloc(
                        reinterpret_cast<void**>(&h_blk_tbl_),
                        size_t(na_) * size_t(num_blocks_) * sizeof(int32_t),
                        cudaHostAllocDefault));
                    for (int i = 0; i < na_ * num_blocks_; ++i) h_blk_tbl_[i] = -1;
                    M5_CUDA_CHECK(cudaMemcpy(d_blk_tbl_, h_blk_tbl_,
                                             size_t(na_) * size_t(num_blocks_) *
                                                 sizeof(int32_t),
                                             cudaMemcpyHostToDevice));
                    blk_slot_.assign(size_t(na_) * size_t(num_blocks_), -1);
                    blk_prev_.assign(size_t(na_) * size_t(num_blocks_), -1);
                    blk_next_.assign(size_t(na_) * size_t(num_blocks_), -1);
                    blk_seen_.assign(size_t(na_) * size_t(num_blocks_), 0);
                    layer_epoch_.assign(size_t(na_), 0);
                    if (const char* e = std::getenv("M5_KV_RAM_PREFETCH")) {
                        if (!std::strcmp(e, "0") || !std::strcmp(e, "off"))
                            kv_ram_prefetch_on_ = false;
                        else if (!std::strcmp(e, "aggressive") || !std::strcmp(e, "1"))
                            kv_ram_prefetch_aggr_ = true;
                    }
                    if (const char* e = std::getenv("M5_KV_RAM_SEEN_WINDOW")) {
                        const int v = std::atoi(e);
                        if (v >= 1 && v <= 64) kv_ram_seen_window_ = v;
                    }
                    slot_blk_.assign(size_t(kv_cache_blocks_), -1);
                    free_lists_.assign(size_t(na_), {});
                    for (int l = 0; l < na_; ++l) {
                        free_lists_[size_t(l)].reserve(size_t(cache_per_layer_));
                        for (int s = cache_per_layer_ - 1; s >= 0; --s)
                            free_lists_[size_t(l)].push_back(s);
                    }
                    lru_head_.assign(size_t(na_), -1);
                    lru_tail_.assign(size_t(na_), -1);
                    M5_CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&h_sel_pin_),
                                                size_t(kMaxBatch) * kIdxTopK *
                                                    sizeof(int32_t),
                                                cudaHostAllocDefault));
                    kv_stage_ = reinterpret_cast<__half*>(
                        alloc_dev<uint8_t>(size_t(kIdxTopK) * size_t(kv_row_bytes_)));
                    kv_vmm_.reset();
                    idx_vmm_.reset(new M5KvVmm());
                    if (!idx_vmm_->init(max_ctx_, na_, size_t(idx_row_bytes_), use_vmm,
                                        init_tokens, verr))
                        throw std::runtime_error(verr);
                    kv_vmm_active_ = false;
                    if (opts.verbose)
                        std::fprintf(stderr,
                                     "[m5-gpu] M5_KV_RAM=1: host KV %zu MiB pinned, GPU "
                                     "cache %d blocks x %d tok = %.1f MiB (block=%d)\n",
                                     (size_t(na_) * layer_bytes) >> 20, kv_cache_blocks_,
                                     kv_block_, double(kv_cache_blocks_) * kv_block_bytes_ /
                                                    (1024.0 * 1024.0),
                                     kv_block_);
                } else {
                    kv_vmm_.reset(new M5KvVmm());
                    if (!kv_vmm_->init(max_ctx_, na_, size_t(kv_row_bytes_), use_vmm,
                                       init_tokens, verr))
                        throw std::runtime_error(verr);
                    idx_vmm_.reset(new M5KvVmm());
                    if (!idx_vmm_->init(max_ctx_, na_, size_t(idx_row_bytes_), use_vmm,
                                        init_tokens, verr))
                        throw std::runtime_error(verr);
                    kv_vmm_active_ = use_vmm;
                    if (!use_vmm) {
                        // Legacy single-slab path: preserve the historic explicit
                        // zero of the full KV/indexer cache at init.
                        if (!kv_vmm_->zero_mapped(verr) || !idx_vmm_->zero_mapped(verr))
                            throw std::runtime_error(verr);
                    }
                }
            }
            ht_kv = ht_sec(ht_t_kv0, ht_now());

            // Scratch.
            const auto ht_t_scr0 = ht_now();
            streams_ = alloc_f32(size_t(3) * kH);
            streams_pre_ = alloc_f32(size_t(3) * kH);
            d_emb_ = alloc_f32(kH);
            x_attn_ = alloc_f32(kH);
            x_ffn_ = alloc_f32(kH);
            update_ = alloc_f32(kH);
            d_q_ = alloc_f32(kQDim);
            d_k_ = alloc_f32(kKDim);
            d_v_ = alloc_f32(kVDim);
            d_gate_ = alloc_f32(kGDim);
            d_mixed_ = alloc_f32(kConvCh);
            d_orecur_ = alloc_f32(kGDim);
            d_alpha_ = alloc_f32(kNG);
            d_beta_ = alloc_f32(kNG * kR);
            d_aq_ = alloc_f32(kQHeads * kHeadDim);
            d_ak_ = alloc_f32(kHeadDim);
            d_av_ = alloc_f32(kHeadDim);
            d_qn_ = alloc_f32(kH);
            d_qi_ = alloc_f32(kIdxHeads * kIdxDim);
            d_kraw_ = alloc_f32(kIdxDim);
            d_iw_ = alloc_f32(kIdxHeads);
            d_attn_out_ = alloc_f32(kQHeads * kHeadDim);
            d_attn_part_ = alloc_f32(
                size_t(kQHeads) * size_t(kvrot::kAttnSplitsMax) * kAttnPartStride);
            d_scores_ = alloc_f32(size_t(max_ctx_));
            d_scores_b_ = alloc_f32(size_t(kMaxBatch) * size_t(max_ctx_));
            d_sel_ = alloc_i32(kIdxTopK);
            d_sel_b_ = alloc_i32(size_t(kMaxBatch) * kIdxTopK);
            d_sc_vec_ = alloc_f32(kH);
            d_eup_ = alloc_f32(kExpertHidden);
            d_shared_ = alloc_f32(kH);
            d_glog_ = alloc_f32(kExperts);
            d_latent_in_ = alloc_f32(kLatent);
            d_latent_acc_ = alloc_f32(kLatent);
            d_edown_ = alloc_f32(size_t(kTopK) * kLatent);
            d_eup_batch_ = alloc_f32(size_t(kTopK) * kExpertHidden);
            d_routed_ = alloc_f32(kH);
            d_dense_hidden_ = alloc_f32(kDenseFFN);
            d_hnorm_ = alloc_f32(kH);
            d_logits_ = alloc_f32(size_t(c.vocab));
            d_dbg_ = alloc_dev<double>(3);

            M5_CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&pin_glog_),
                                         sizeof(float) * kMaxBatch * kExperts));
            M5_CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&pin_latent_),
                                         sizeof(float) * kMaxBatch * kLatent));
            M5_CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&pin_miss_),
                                         sizeof(float) * kMaxBatch * kLatent));
            d_rt_ids_ = alloc_i32(kTopK);
            d_rt_wts_ = alloc_f32(kTopK);
            M5_CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&pin_rt_ids_),
                                         sizeof(int32_t) * kTopK));
            M5_CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&pin_rt_wts_),
                                         sizeof(float) * kTopK));
            M5_CUDA_CHECK(cudaEventCreateWithFlags(&ev_router_, cudaEventDisableTiming));
            two_stream_ = true;
            if (const char* ts = std::getenv("M5_TWO_STREAM"))
                two_stream_ = std::atoi(ts) != 0;
            if (two_stream_) {
                M5_CUDA_CHECK(cudaStreamCreateWithFlags(&moe_stream_,
                                                        cudaStreamNonBlocking));
                M5_CUDA_CHECK(cudaEventCreateWithFlags(&ev_streams_ready_,
                                                       cudaEventDisableTiming));
                M5_CUDA_CHECK(cudaEventCreateWithFlags(&ev_router_read_,
                                                       cudaEventDisableTiming));
                M5_CUDA_CHECK(cudaEventCreateWithFlags(&ev_routed_,
                                                       cudaEventDisableTiming));
            }
            if (const char* e = std::getenv("M5_DEVQ_BLOCKS")) {
                const int v = std::atoi(e);
                if (v >= 48 && v <= 4096) devq_blocks_override_ = v;
            }
            if (const char* e = std::getenv("M5_G0_DOORBELL")) {
                if (!std::strcmp(e, "0") || !std::strcmp(e, "tight"))
                    g0_doorbell_mode_ = 0;
                else if (!std::strcmp(e, "2") || !std::strcmp(e, "yield"))
                    g0_doorbell_mode_ = 2;
                else
                    g0_doorbell_mode_ = 1;
            }
            {
                const char* pe = std::getenv("M5_PROFILE");
                if (pe && *pe) {
                    prof_enabled_ = true;
                    const char* colon = std::strchr(pe, ':');
                    if (colon) {
                        prof_summary_mode_ = true;
                        prof_range_lo_ = std::atoi(pe);
                        prof_range_hi_ = std::atoi(colon + 1);
                    } else {
                        prof_at_ = std::atoi(pe);
                    }
                    prof_ev_.resize(1024);
                    for (auto& ev : prof_ev_)
                        M5_CUDA_CHECK(cudaEventCreate(&ev));
                    prof_tag_.resize(1024);
                }
            }

            // Batched-forward scratch.
            spec_batch_ = opts.spec_batch;
            emb_b_ = alloc_f32(size_t(kMaxBatch) * kH);
            streams_b_ = alloc_f32(size_t(kMaxBatch) * 3 * kH);
            streams_pre_b_ = alloc_f32(size_t(kMaxBatch) * 3 * kH);
            x_attn_b_ = alloc_f32(size_t(kMaxBatch) * kH);
            x_ffn_b_ = alloc_f32(size_t(kMaxBatch) * kH);
            update_b_ = alloc_f32(size_t(kMaxBatch) * kH);
            gq_b_ = alloc_f32(size_t(kMaxBatch) * kQDim);
            gk_b_ = alloc_f32(size_t(kMaxBatch) * kKDim);
            gv_b_ = alloc_f32(size_t(kMaxBatch) * kVDim);
            ggate_b_ = alloc_f32(size_t(kMaxBatch) * kGDim);
            galpha_b_ = alloc_f32(size_t(kMaxBatch) * kNG);
            gbeta_b_ = alloc_f32(size_t(kMaxBatch) * kNG * kR);
            gmixed_b_ = alloc_f32(size_t(kMaxBatch) * kConvCh);
            gorecur_b_ = alloc_f32(size_t(kMaxBatch) * kGDim);
            aq_b_ = alloc_f32(size_t(kMaxBatch) * kQHeads * kHeadDim);
            ak_b_ = alloc_f32(size_t(kMaxBatch) * kHeadDim);
            av_b_ = alloc_f32(size_t(kMaxBatch) * kHeadDim);
            qn_b_ = alloc_f32(size_t(kMaxBatch) * kH);
            qi_b_ = alloc_f32(size_t(kMaxBatch) * kIdxHeads * kIdxDim);
            kraw_b_ = alloc_f32(size_t(kMaxBatch) * kIdxDim);
            iw_b_ = alloc_f32(size_t(kMaxBatch) * kIdxHeads);
            attn_out_b_ = alloc_f32(size_t(kMaxBatch) * kQHeads * kHeadDim);
            sc_vec_b_ = alloc_f32(size_t(kMaxBatch) * kH);
            shared_hid_b_ = alloc_f32(size_t(kMaxBatch) * kExpertHidden);
            shared_b_ = alloc_f32(size_t(kMaxBatch) * kH);
            glog_b_ = alloc_f32(size_t(kMaxBatch) * kExperts);
            latent_in_b_ = alloc_f32(size_t(kMaxBatch) * kLatent);
            latent_acc_b_ = alloc_f32(size_t(kMaxBatch) * kLatent);
            routed_b_ = alloc_f32(size_t(kMaxBatch) * kH);
            eup_assign_ = alloc_f32(size_t(kMaxAssign) * kExpertHidden);
            edown_assign_ = alloc_f32(size_t(kMaxAssign) * kLatent);
            dense_hid_b_ = alloc_f32(size_t(kMaxBatch) * kDenseFFN);
            hnorm_b_ = alloc_f32(size_t(kMaxBatch) * kH);
            logits_b_ = alloc_f32(size_t(kMaxBatch) * size_t(c.vocab));
            d_argmax_ = alloc_i32(kMaxBatch);
            if (spec_batch_ > 0) {
                gdp_ckpt_ = alloc_f32(size_t(ng_) * (kMaxBatch + 1) * kNG * kVD * kKD);
                hist_ckpt_ = alloc_f32(size_t(ng_) * (kMaxBatch + 1) * 3 * kConvCh);
            }
            ht_scratch = ht_sec(ht_t_scr0, ht_now());

            // Expert cache (per-layer quant-aware partitions).
            const auto ht_t_pool0 = ht_now();
            size_t max_slot = 0;
            int total_experts = 0;
            layer_slot_bytes_.assign(layers_.size(), 0);
            pool_sum_layer_bytes_ = 0;
            {
                int nmoe_local = 0;
                for (int il = 0; il < int(layers_.size()); ++il) {
                    const auto& L = layers_[size_t(il)];
                    if (!L.is_moe) continue;
                    const size_t s = size_t(L.moe.up_expert_bytes + L.moe.down_expert_bytes);
                    layer_slot_bytes_[size_t(il)] = (s + 255) & ~size_t(255);
                    pool_sum_layer_bytes_ += layer_slot_bytes_[size_t(il)];
                    ++nmoe_local;
                    if (s > max_slot) max_slot = s;
                    if (size_t(L.moe.down_expert_bytes) > max_down_b_)
                        max_down_b_ = size_t(L.moe.down_expert_bytes);
                    total_experts += kExperts;
                }
                n_moe_layers_ = nmoe_local;
                compute_layer_hot_need();
            }
            {
                // Opt-in for now: the 0-byte column-tile kernel is exact
                // (maxd ~6-7e-7 selftest; greedy token parity verified) but
                // paired A/B showed a net verify slowdown vs the row kernel
                // (see docs/M5_WAVE2_DECODE.md); enable with M5_COLTILE=1.
                const char* ce = std::getenv("M5_COLTILE");
                col_tile_enabled_ = fast_kernels_enabled() && ce &&
                                    (std::strcmp(ce, "1") == 0 ||
                                     std::strcmp(ce, "on") == 0) &&
                                    !q4t_enabled();
                // Async admission paths copy raw row-major tensors; keep the
                // pool row-major when those non-default modes are enabled.
                if (adaptive_admit_requested_ || admit_misses_) col_tile_enabled_ = false;
                if (col_tile_enabled_ && max_down_b_ > 0) {
                    d_ct_masks_ = alloc_dev<uint64_t>(size_t(kMaxAssign) * 16);
                    d_ct_cmasks_ = alloc_dev<uint16_t>(size_t(kMaxAssign) * 16 * 64);
                    ct_tmp_dev_ = alloc_dev<uint8_t>(max_down_b_);
                } else {
                    col_tile_enabled_ = false;
                }
                if (q4t_enabled() && max_slot > 0) {
                    qt_tmp_dev_ = alloc_dev<uint8_t>(max_slot);
                    qt_tmp_promote_dev_ = alloc_dev<uint8_t>(max_slot);
                }
            }
            slot_bytes_ = (max_slot + 255) & ~size_t(255);
            if (!opts.moe_cpu_only && opts.expert_cache_gb > 0.0 && slot_bytes_ > 0 &&
                pool_sum_layer_bytes_ > 0 && n_moe_layers_ > 0) {
                size_t free_b = 0, total_b = 0;
                M5_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
                // Wave 6B B1x: 1040 MiB reserve keeps the initial pool within
                // the measured 200K-context VRAM footprint (~9055.5 MiB S,
                // 9154.6 MiB XXS) so the lazy KV VMM growth never triggers a
                // pool shrink (which costs ~1.1 s cudaFree+cudaMalloc+PTe
                // rebuild and wipes hot-slot metadata) across 1K..200K.
                size_t reserve = size_t(1040) << 20;
                if (const char* rv = std::getenv("M5_POOL_RESERVE_MB")) {
                    const int mb = std::atoi(rv);
                    if (mb >= 0) reserve = size_t(mb) << 20;
                }
                const size_t avail = free_b > reserve ? free_b - reserve : 0;
                const size_t want = size_t(opts.expert_cache_gb * 1e9);
                const size_t use = std::min(want, avail);
                // Per-layer quant-aware capacities proportional to calibrated
                // hot demand. Requires at least kTopK slots per MoE layer.
                std::vector<int> caps = compute_layer_caps(use, kTopK);
                size_t pool_bytes = 0;
                for (int l = 0; l < int(caps.size()); ++l)
                    if (layers_[size_t(l)].is_moe)
                        pool_bytes += size_t(caps[size_t(l)]) *
                                      layer_slot_bytes_[size_t(l)];
                if (pool_bytes > 0 && pool_bytes <= use) {
                    void* p = nullptr;
                    const cudaError_t e = cudaMalloc(&p, pool_bytes);
                    if (e == cudaSuccess) {
                        pool_ = reinterpret_cast<uint8_t*>(p);
                        init_pool_layout(caps);
                        cache_next_free_ = cache_cap_;
                    } else {
                        cudaGetLastError();
                        pool_ = nullptr;
                        clear_pool_meta();
                        if (opts.verbose)
                            std::printf("gpu: expert cache cudaMalloc(%zu MB) failed, CPU-only\n",
                                        pool_bytes >> 20);
                    }
                }
            }
            if (cache_cap_ <= 0) clear_pool_meta();
            if (cache_cap_ > 0) {
                for (int i = 0; i < kStageCount; ++i) {
                    M5_CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&stage_buf_[i]),
                                                 slot_bytes_));
                    M5_CUDA_CHECK(cudaEventCreateWithFlags(&stage_ev_[i],
                                                           cudaEventDisableTiming));
                    stage_used_[i] = false;
                    if (col_tile_enabled_ && max_down_b_ > 0)
                        stage_tmp_[i] = alloc_dev<uint8_t>(max_down_b_);
                }
                M5_CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream_,
                                                        cudaStreamNonBlocking));
                start_adaptive_worker();
                for (int i = 0; i < kAdmitStages; ++i) {
                    M5_CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&admit_buf_[i]),
                                                 slot_bytes_));
                    M5_CUDA_CHECK(cudaEventCreateWithFlags(&admit_ev_[i],
                                                           cudaEventDisableTiming));
                    admit_slot_[i] = -1;
                }
            }
            if (cache_cap_ > 0) {
                const int reserve = std::min(cache_cap_ / 16, 128);
                preload_hot_experts(model, cache_cap_ - reserve);
            } else {
                promote_enabled_ = false;
                promote_hits_.clear();
                promote_batch_delta_.clear();
            }
            if (promote_enabled_ && cache_cap_ > 0) promote_ensure_ring();
            M5_CUDA_CHECK(cudaMemset(gdp_state_, 0, size_t(ng_) * kNG * kVD * kKD * 4));
            M5_CUDA_CHECK(cudaMemset(conv_hist_, 0, size_t(ng_) * 3 * kConvCh * 4));
            M5_CUDA_CHECK(cudaDeviceSynchronize());
            ht_pool = ht_sec(ht_t_pool0, ht_now());
            const auto ht_t_tail0 = ht_now();

            host_emb_.resize(kH);
            host_glog_.resize(kExperts);
            host_latent_in_.resize(kLatent);
            host_latent_acc_.resize(kLatent);
            host_eup_.resize(kExpertHidden);
            host_edown_.resize(kLatent);
            host_scores_.resize(size_t(max_ctx_));
            host_router_keys_.resize(kExperts);
            host_idx_keys_.resize(size_t(max_ctx_));
            host_sel_.resize(kIdxTopK);
            host_ids_.resize(kTopK);
            host_wts_.resize(kTopK);
            host_dbg_.resize(3);
            host_emb_b_.resize(size_t(kMaxBatch) * kH);
            host_glog_b_.resize(size_t(kMaxBatch) * kExperts);
            host_latent_in_b_.resize(size_t(kMaxBatch) * kLatent);
            host_latent_acc_b_.resize(size_t(kMaxBatch) * kLatent);
            host_eup_batch_.resize(size_t(kMaxAssign) * kExpertHidden);
            host_edown_batch_.resize(size_t(kMaxAssign) * kLatent);
            host_ids_b_.resize(size_t(kMaxBatch) * kTopK);
            host_wts_b_.resize(size_t(kMaxBatch) * kTopK);
            host_argmax_b_.resize(kMaxBatch);
            batch_argmax_.clear();
            last_batch_m_ = 0;
            last_hidden_rows_ = 0;
            last_hidden_is_batch_ = false;
            last_hidden_pinned_ = false;
            pos_ = 0;
            g0_setup();
            if (graph_eligible_) g0_build_all();
            ht_tail = ht_sec(ht_t_tail0, ht_now());
            if (dbg_time) {
                std::fprintf(
                    stderr,
                    "[m5-gpu] init timing dense=%.3f kv=%.3f scratch=%.3f pool=%.3f "
                    "tail=%.3f total=%.3f cache_cap=%d slot_mb=%.3f kv_mode=%d\n",
                    ht_dense, ht_kv, ht_scratch, ht_pool, ht_tail,
                    ht_sec(ht_all0, ht_now()), cache_cap_,
                    double(slot_bytes_) / (1024.0 * 1024.0), kv_mode_);
                std::fflush(stderr);
            }
            return true;
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }

    ~Impl() {
        stop_adaptive_worker();
        for (int b = 0; b < 2; ++b) {
            if (hot_stage_dev_[b]) { cudaFree(hot_stage_dev_[b]); hot_stage_dev_[b] = nullptr; }
            if (hot_copy_ev_[b]) { cudaEventDestroy(hot_copy_ev_[b]); hot_copy_ev_[b] = nullptr; }
            if (hot_repack_ev_[b]) { cudaEventDestroy(hot_repack_ev_[b]); hot_repack_ev_[b] = nullptr; }
        }
        hot_stage_cap_ = 0;
        if (promote_ring_init_) {
            (void)promote_poll_pending(true);
            for (int i = 0; i < kPromoteBufs; ++i) {
                if (promote_ev_[i]) { cudaEventDestroy(promote_ev_[i]); promote_ev_[i] = nullptr; }
                if (promote_buf_[i]) { cudaFreeHost(promote_buf_[i]); promote_buf_[i] = nullptr; }
            }
            if (promote_haz_ev_) { cudaEventDestroy(promote_haz_ev_); promote_haz_ev_ = nullptr; }
            if (promote_haz_moe_ev_) {
                cudaEventDestroy(promote_haz_moe_ev_);
                promote_haz_moe_ev_ = nullptr;
            }
            promote_ring_init_ = false;
        }
        if (down_sidecar_) { host_down_sidecar_close(down_sidecar_); down_sidecar_ = nullptr; }
        if (up_sidecar_) { host_up_sidecar_close(up_sidecar_); up_sidecar_ = nullptr; }
        if (!route_hist_path_.empty()) {
            std::ofstream rf(route_hist_path_);
            for (size_t i = 0; i < route_counts_.size(); ++i)
                if (route_counts_[i])
                    rf << (i / kExperts) << " " << (i % kExperts) << " " << route_counts_[i] << "\n";
        }
        if (debug_dedup_) {
            std::fprintf(stderr,
                         "DEDUP assign=%llu unique=%llu (%.3f) miss=%llu unique_miss=%llu (%.3f)\n",
                         (unsigned long long)dedup_total_, (unsigned long long)dedup_unique_,
                         dedup_total_ ? double(dedup_unique_) / double(dedup_total_) : 0.0,
                         (unsigned long long)dedup_miss_total_,
                         (unsigned long long)dedup_miss_unique_,
                         dedup_miss_total_ ? double(dedup_miss_unique_) / double(dedup_miss_total_) : 0.0);
        }
        if (prof_summary_mode_ && prof_calls_ > 0) {
            const double inv = 1.0 / double(prof_calls_);
            std::printf("PROFILE_SUMMARY calls=%ld gpu_ms=%.3f", prof_calls_,
                        prof_sum_gpu_ms_ * inv);
            for (const auto& kv : prof_sum_ms_)
                std::printf(" %s=%.3f", kv.first.c_str(), kv.second * inv);
            std::printf("\n");
            std::fflush(stdout);
        }
        for (int i = 0; i < kStageCount; ++i) {
            if (stage_ev_[i]) cudaEventDestroy(stage_ev_[i]);
            if (stage_buf_[i]) cudaFreeHost(stage_buf_[i]);
            if (stage_tmp_[i]) cudaFree(stage_tmp_[i]);
        }
        for (int i = 0; i < kAdmitStages; ++i) {
            if (admit_ev_[i]) cudaEventDestroy(admit_ev_[i]);
            if (admit_buf_[i]) cudaFreeHost(admit_buf_[i]);
        }
        auto destroy_ge = [](GraphEntry& ge) {
            if (ge.low) cudaGraphExecDestroy(ge.low);
            if (ge.mid) cudaGraphExecDestroy(ge.mid);
            if (ge.long_) cudaGraphExecDestroy(ge.long_);
            ge = GraphEntry{};
        };
        destroy_ge(g_tok_);
        for (int i = 0; i < 9; ++i) destroy_ge(g_bat_[i]);
        if (gw_s0_) { cudaStreamDestroy(gw_s0_); gw_s0_ = nullptr; }
        if (gw_s1_) { cudaStreamDestroy(gw_s1_); gw_s1_ = nullptr; }
        if (svc_stream_) { cudaStreamDestroy(svc_stream_); svc_stream_ = nullptr; }
        if (h_tp_) { cudaFreeHost(h_tp_); h_tp_ = nullptr; }
        if (h_svc_) { cudaFreeHost(h_svc_); h_svc_ = nullptr; }
        if (h_emb_bf16_) { cudaFreeHost(h_emb_bf16_); h_emb_bf16_ = nullptr; }
        if (h_slot_of_pin_) { cudaFreeHost(h_slot_of_pin_); h_slot_of_pin_ = nullptr; }
        if (copy_stream_) cudaStreamDestroy(copy_stream_);
        if (ev_router_) cudaEventDestroy(ev_router_);
        if (ev_streams_ready_) { cudaEventDestroy(ev_streams_ready_); ev_streams_ready_ = nullptr; }
        if (ev_router_read_) { cudaEventDestroy(ev_router_read_); ev_router_read_ = nullptr; }
        if (ev_routed_) { cudaEventDestroy(ev_routed_); ev_routed_ = nullptr; }
        if (moe_stream_) { cudaStreamDestroy(moe_stream_); moe_stream_ = nullptr; }
        if (pin_glog_) cudaFreeHost(pin_glog_);
        if (pin_latent_) cudaFreeHost(pin_latent_);
        if (pin_miss_) cudaFreeHost(pin_miss_);
        if (pin_rt_ids_) cudaFreeHost(pin_rt_ids_);
        if (pin_rt_wts_) cudaFreeHost(pin_rt_wts_);
        for (auto ev : prof_ev_) cudaEventDestroy(ev);
        for (void* p : allocs_) {
            if (p) cudaFree(p);
        }
        allocs_.clear();
        if (d_slot_off_) { cudaFree(d_slot_off_); d_slot_off_ = nullptr; }
        if (pool_) { cudaFree(pool_); pool_ = nullptr; }
        (void)cudaDeviceSynchronize();
        if (kv_host_master_owned_ && kv_host_master_) {
            cudaFreeHost(kv_host_master_);
            kv_host_master_ = nullptr;
            kv_host_master_dev_ = nullptr;
        }
        if (h_blk_tbl_) { cudaFreeHost(h_blk_tbl_); h_blk_tbl_ = nullptr; }
        if (h_sel_pin_) { cudaFreeHost(h_sel_pin_); h_sel_pin_ = nullptr; }
        kv_vmm_.reset();
        idx_vmm_.reset();
    }

    void reset(bool skip_kv_zero = false) {
        slot_table_dirty_ = true;
        M5_CUDA_CHECK(cudaMemset(streams_, 0, size_t(3) * kH * 4));
        M5_CUDA_CHECK(cudaMemset(streams_pre_, 0, size_t(3) * kH * 4));
        M5_CUDA_CHECK(cudaMemset(gdp_state_, 0, size_t(ng_) * kNG * kVD * kKD * 4));
        M5_CUDA_CHECK(cudaMemset(conv_hist_, 0, size_t(ng_) * 3 * kConvCh * 4));
        if (na_ > 0 && kv_written_ && !skip_kv_zero) {
            std::string e;
            bool ok = true;
            if (!kv_ram_ && kv_vmm_) ok = kv_vmm_->zero_mapped(e);
            if (ok && idx_vmm_) ok = idx_vmm_->zero_mapped(e);
            if (!ok) throw std::runtime_error(e);
        }
        kv_written_ = false;
        last_hidden_rows_ = 0;
        last_hidden_is_batch_ = false;
        last_hidden_pinned_ = false;
        if (!route_counts_.empty()) std::fill(route_counts_.begin(), route_counts_.end(), 0);
        tail_route_counts_.clear();
        recent_route_counts_.clear();
        selected_general_blend_ = false;
        batch_route_delta_valid_ = false;
        // Online promotion: committed-token hit counters persist across turn
        // resets (session adaptation); per-turn cadence restarts.
        promote_batch_delta_valid_ = false;
        promote_tokens_ = 0;
        promote_fwds_ = 0;
        promote_fwd_since_eval_ = 0;
        promote_decode_used_ = 0;
        promote_turn_hits0_ = cache_hits_;
        promote_turn_miss0_ = cache_misses_;
        pos_ = 0;
    }

    void import_state_from_device(const float* d_gdp, const float* d_conv,
                                  const void* d_kv, const float* d_idx, int pos) {
        if (pos < 0 || pos > max_ctx_)
            throw std::runtime_error("M5Gpu: import_state position out of range");
        if (kv_mode_ == 2)
            throw std::runtime_error("M5Gpu: import_state_from_device unsupported for k8v4rot");
        const size_t gdp_bytes = size_t(ng_) * kNG * kVD * kKD * 4;
        const size_t conv_bytes = size_t(ng_) * 3 * kConvCh * 4;
        if (d_gdp)
            M5_CUDA_CHECK(cudaMemcpy(gdp_state_, d_gdp, gdp_bytes,
                                     cudaMemcpyDeviceToDevice));
        else
            M5_CUDA_CHECK(cudaMemset(gdp_state_, 0, gdp_bytes));
        if (d_conv)
            M5_CUDA_CHECK(cudaMemcpy(conv_hist_, d_conv, conv_bytes,
                                     cudaMemcpyDeviceToDevice));
        else
            M5_CUDA_CHECK(cudaMemset(conv_hist_, 0, conv_bytes));
        if (na_ > 0) {
            std::string kerr;
            if (!ensure_kv_mapped(pos, kerr)) throw std::runtime_error(kerr);
            // Device source uses the legacy [layer][max_ctx][row] layout; copy
            // only the valid pos rows per layer.
            if (kv_ram_) {
                const size_t row = size_t(kv_row_bytes_);
                const size_t stride = kv_host_layer_stride();
                for (int ai = 0; ai < na_; ++ai) {
                    uint8_t* dst = kv_host_master_ + size_t(ai) * stride;
                    if (d_kv) {
                        M5_CUDA_CHECK(cudaMemcpyAsync(
                            dst, static_cast<const uint8_t*>(d_kv) + size_t(ai) * stride,
                            size_t(pos) * row, cudaMemcpyDeviceToHost, 0));
                    } else {
                        M5_CUDA_CHECK(cudaMemsetAsync(dst, 0, size_t(pos) * row, 0));
                    }
                }
                kv_ram_invalidate_cache();
            } else if (d_kv) {
                const size_t row = size_t(kv_row_bytes_);
                const size_t stride = kv_host_layer_stride();
                for (int ai = 0; ai < na_; ++ai) {
                    M5_CUDA_CHECK(cudaMemcpyAsync(
                        kv_bytes_layer(ai),
                        static_cast<const uint8_t*>(d_kv) + size_t(ai) * stride,
                        size_t(pos) * row, cudaMemcpyDeviceToDevice, 0));
                }
            } else if (!kv_vmm_->zero_mapped(kerr)) {
                throw std::runtime_error(kerr);
            }
            if (d_idx) {
                const size_t stride = idx_host_layer_stride();
                for (int ai = 0; ai < na_; ++ai) {
                    M5_CUDA_CHECK(cudaMemcpyAsync(
                        idx_layer_q(ai),
                        reinterpret_cast<const uint8_t*>(d_idx) +
                            size_t(ai) * stride,
                        size_t(pos) * size_t(idx_row_bytes_), cudaMemcpyDeviceToDevice,
                        0));
                }
            } else if (!idx_vmm_->zero_mapped(kerr)) {
                throw std::runtime_error(kerr);
            }
            M5_CUDA_CHECK(cudaStreamSynchronize(0));
            kv_written_ = true;
        }
        pos_ = pos;
        last_hidden_rows_ = 0;
        last_hidden_is_batch_ = false;
        last_hidden_pinned_ = false;
        last_batch_m_ = 0;
    }

    void import_state_from_host(const void* h_gdp, const void* h_conv, const void* h_kv,
                                const void* h_idx, int pos) {
        if (pos < 0 || pos > max_ctx_)
            throw std::runtime_error("M5Gpu: import_state position out of range");
        const size_t gdp_bytes = size_t(ng_) * kNG * kVD * kKD * 4;
        const size_t conv_bytes = size_t(ng_) * 3 * kConvCh * 4;
        if (h_gdp)
            M5_CUDA_CHECK(cudaMemcpy(gdp_state_, h_gdp, gdp_bytes,
                                     cudaMemcpyHostToDevice));
        else
            M5_CUDA_CHECK(cudaMemset(gdp_state_, 0, gdp_bytes));
        if (h_conv)
            M5_CUDA_CHECK(cudaMemcpy(conv_hist_, h_conv, conv_bytes,
                                     cudaMemcpyHostToDevice));
        else
            M5_CUDA_CHECK(cudaMemset(conv_hist_, 0, conv_bytes));
        std::string kerr;
        if (na_ > 0 && !ensure_kv_mapped(pos, kerr)) throw std::runtime_error(kerr);
        if (kv_mode_ == 2) {
            // Host source is fp16 KV + fp32 idx; convert directly into the
            // K8V4/Q8_0 device arenas (works for both plain slabs and VMM).
            if (h_kv && pos > 0) {
                uint8_t* kv_base = static_cast<uint8_t*>(kv_vmm_->layer_ptr(0));
                uint8_t* idx_base = static_cast<uint8_t*>(idx_vmm_->layer_ptr(0));
                const __half* src_kv = reinterpret_cast<const __half*>(h_kv);
                const float* src_idx = reinterpret_cast<const float*>(h_idx);
                dim3 grid;
                grid.x = unsigned(pos);
                grid.y = unsigned(na_);
                kvrot::state_convert_k8v4_kernel<<<grid, 64>>>(
                    src_kv, src_idx, kv_base, idx_base, pos,
                    size_t(max_ctx_) * 512, kv_dev_layer_stride(),
                    size_t(max_ctx_) * 128, idx_dev_layer_stride());
                M5_CUDA_CHECK(cudaGetLastError());
            } else if (na_ > 0) {
                if (!kv_vmm_->zero_mapped(kerr)) throw std::runtime_error(kerr);
                if (!idx_vmm_->zero_mapped(kerr)) throw std::runtime_error(kerr);
            }
            kv_written_ = true;
        } else if (na_ > 0) {
            if (kv_ram_) {
                const size_t row = size_t(kv_row_bytes_);
                const size_t stride = kv_host_layer_stride();
                if (h_kv) {
                    if (static_cast<const void*>(kv_host_master_) != h_kv) {
                        for (int ai = 0; ai < na_; ++ai) {
                            std::memcpy(kv_host_master_ + size_t(ai) * stride,
                                        static_cast<const uint8_t*>(h_kv) +
                                            size_t(ai) * stride,
                                        size_t(pos) * row);
                        }
                    }
                } else if (pos > 0) {
                    for (int ai = 0; ai < na_; ++ai)
                        std::memset(kv_host_master_ + size_t(ai) * stride, 0,
                                    size_t(pos) * row);
                }
                kv_ram_invalidate_cache();
            } else if (h_kv) {
                if (!kv_vmm_->copy_in_layers(h_kv, kv_host_layer_stride(), pos, kerr))
                    throw std::runtime_error(kerr);
            } else if (!kv_vmm_->zero_mapped(kerr)) {
                throw std::runtime_error(kerr);
            }
            if (h_idx) {
                if (!idx_vmm_->copy_in_layers(h_idx, idx_host_layer_stride(), pos, kerr))
                    throw std::runtime_error(kerr);
            } else if (!idx_vmm_->zero_mapped(kerr)) {
                throw std::runtime_error(kerr);
            }
            kv_written_ = true;
        }
        pos_ = pos;
        last_hidden_rows_ = 0;
        last_hidden_is_batch_ = false;
        last_hidden_pinned_ = false;
        last_batch_m_ = 0;
    }

    void import_state_from_host_active(const void* h_gdp, const void* h_conv,
                                       const void* h_kv, const void* h_idx, int pos) {
        if (pos < 0 || pos > max_ctx_)
            throw std::runtime_error("M5Gpu: import_state position out of range");
        const size_t gdp_bytes = size_t(ng_) * kNG * kVD * kKD * 4;
        const size_t conv_bytes = size_t(ng_) * 3 * kConvCh * 4;
        if (h_gdp)
            M5_CUDA_CHECK(cudaMemcpy(gdp_state_, h_gdp, gdp_bytes,
                                     cudaMemcpyHostToDevice));
        else
            M5_CUDA_CHECK(cudaMemset(gdp_state_, 0, gdp_bytes));
        if (h_conv)
            M5_CUDA_CHECK(cudaMemcpy(conv_hist_, h_conv, conv_bytes,
                                     cudaMemcpyHostToDevice));
        else
            M5_CUDA_CHECK(cudaMemset(conv_hist_, 0, conv_bytes));
        std::string kerr;
        if (na_ > 0 && !ensure_kv_mapped(pos, kerr)) throw std::runtime_error(kerr);
        if (na_ > 0) {
            if (h_kv) {
                if (!kv_vmm_->copy_in_layers(h_kv, kv_host_layer_stride(), pos, kerr))
                    throw std::runtime_error(kerr);
            } else if (!kv_vmm_->zero_mapped(kerr)) {
                throw std::runtime_error(kerr);
            }
            if (h_idx) {
                if (!idx_vmm_->copy_in_layers(h_idx, idx_host_layer_stride(), pos, kerr))
                    throw std::runtime_error(kerr);
            } else if (!idx_vmm_->zero_mapped(kerr)) {
                throw std::runtime_error(kerr);
            }
            kv_written_ = true;
        }
        pos_ = pos;
        last_hidden_rows_ = 0;
        last_hidden_is_batch_ = false;
        last_hidden_pinned_ = false;
        last_batch_m_ = 0;
    }

    void import_state_from_prefill_device(const float* d_gdp, const float* d_conv,
                                          const void* d_kv, size_t kv_stride,
                                          const float* d_idx, size_t idx_stride,
                                          int pos) {
        if (pos < 0 || pos > max_ctx_)
            throw std::runtime_error("M5Gpu: import_state position out of range");
        const size_t gdp_bytes = size_t(ng_) * kNG * kVD * kKD * 4;
        const size_t conv_bytes = size_t(ng_) * 3 * kConvCh * 4;
        if (d_gdp)
            M5_CUDA_CHECK(cudaMemcpyAsync(gdp_state_, d_gdp, gdp_bytes,
                                          cudaMemcpyDeviceToDevice, 0));
        else
            M5_CUDA_CHECK(cudaMemsetAsync(gdp_state_, 0, gdp_bytes, 0));
        if (d_conv)
            M5_CUDA_CHECK(cudaMemcpyAsync(conv_hist_, d_conv, conv_bytes,
                                          cudaMemcpyDeviceToDevice, 0));
        else
            M5_CUDA_CHECK(cudaMemsetAsync(conv_hist_, 0, conv_bytes, 0));
        std::string kerr;
        // Wave 5B B1: caller (server) runs prepare_decode_cache() right after
        // the borrowed prefill arena is released, so a pool shrink here must
        // not perform a redundant full hot-expert H2D reload (counted inside
        // state_copy_s and overwritten by the following invalidate/reload).
        if (na_ > 0 && !ensure_kv_mapped(pos, kerr, /*reload_hot=*/false))
            throw std::runtime_error(kerr);
        if (na_ > 0) {
            if (kv_mode_ == 2) {
                if (!kv_vmm_->ensure_tokens(pos, kerr)) throw std::runtime_error(kerr);
                if (!idx_vmm_->ensure_tokens(pos, kerr)) throw std::runtime_error(kerr);
                uint8_t* kv_base = static_cast<uint8_t*>(kv_vmm_->layer_ptr(0));
                uint8_t* idx_base = static_cast<uint8_t*>(idx_vmm_->layer_ptr(0));
                if (d_kv) {
                    dim3 grid{unsigned(pos), unsigned(na_)};
                    kvrot::state_convert_k8v4_kernel<<<grid, 64>>>(
                        reinterpret_cast<const __half*>(d_kv),
                        reinterpret_cast<const float*>(d_idx), kv_base, idx_base, pos,
                        kv_stride / sizeof(__half), kv_dev_layer_stride(),
                        idx_stride / sizeof(float), idx_dev_layer_stride());
                    M5_CUDA_CHECK(cudaGetLastError());
                } else {
                    if (!kv_vmm_->zero_mapped(kerr)) throw std::runtime_error(kerr);
                    if (!idx_vmm_->zero_mapped(kerr)) throw std::runtime_error(kerr);
                }
            } else {
                const size_t row = size_t(kv_row_bytes_);
                if (d_kv) {
                    for (int ai = 0; ai < na_; ++ai) {
                        M5_CUDA_CHECK(cudaMemcpyAsync(
                            kv_vmm_->layer_ptr(ai),
                            static_cast<const uint8_t*>(d_kv) +
                                size_t(ai) * kv_stride,
                            size_t(pos) * row, cudaMemcpyDeviceToDevice, 0));
                    }
                } else if (!kv_vmm_->zero_mapped(kerr)) {
                    throw std::runtime_error(kerr);
                }
                if (d_idx) {
                    for (int ai = 0; ai < na_; ++ai) {
                        M5_CUDA_CHECK(cudaMemcpyAsync(
                            idx_vmm_->layer_ptr(ai),
                            reinterpret_cast<const uint8_t*>(d_idx) +
                                size_t(ai) * idx_stride,
                            size_t(pos) * size_t(idx_row_bytes_),
                            cudaMemcpyDeviceToDevice, 0));
                    }
                } else if (!idx_vmm_->zero_mapped(kerr)) {
                    throw std::runtime_error(kerr);
                }
            }
            M5_CUDA_CHECK(cudaStreamSynchronize(0));
            kv_written_ = true;
        }
        pos_ = pos;
        last_hidden_rows_ = 0;
        last_hidden_is_batch_ = false;
        last_hidden_pinned_ = false;
        last_batch_m_ = 0;
    }

    // B4: invalidate every pool slot overlapping [pool_base, pool_base+bytes)
    // after an external borrower (M5Prefill arena) has overwritten it. Other
    // slots keep their metadata/data and are reused by prepare_decode_cache.
    void unpin_pool() {
        if (slot_pinned_.size() != size_t(cache_cap_)) return;
        std::fill(slot_pinned_.begin(), slot_pinned_.end(), 0);
        hot_cache_prepared_ = false;
    }

    void invalidate_pool_prefix(size_t bytes) {
        if (!pool_ || cache_cap_ <= 0 || slot_off_.size() != size_t(cache_cap_)) return;
        if (slot_layer_.size() != size_t(cache_cap_)) return;
        size_t slots = 0;
        for (size_t s = 0; s < size_t(cache_cap_); ++s) {
            if (slot_off_[s] >= bytes) continue;
            ++slots;
            const int layer = slot_layer_[s];
            const int expert = slot_expert_[s];
            if (layer >= 0 && expert >= 0) {
                const uint64_t key = (uint64_t(uint32_t(layer)) << 32) |
                                     uint32_t(expert);
                auto it = slot_map_.find(key);
                if (it != slot_map_.end() && it->second == int(s)) slot_map_.erase(it);
            }
            slot_layer_[s] = -1;
            slot_expert_[s] = -1;
            slot_stamp_[s] = 0;
            slot_pinned_[s] = 0;
            slot_stage_[s] = -1;
            slot_ready_[s] = 0;
        }
        if (std::getenv("M5_TIMING")) {
            std::fprintf(stderr, "[m5-gpu] pool borrow invalidated %zu/%d slots (%.1f MiB)\n",
                         slots, cache_cap_, double(bytes) / (1024.0 * 1024.0));
            std::fflush(stderr);
        }
        hot_cache_prepared_ = false;
        slot_table_dirty_ = true;
    }

    // Loan the low prefix of the expert pool as transient scratch for the
    // vision encoder when free VRAM cannot satisfy its cudaMalloc scratch.
    // Mirrors the prefill borrow contract: the high-address reserve holding
    // pinned hot slots is never included, all slots overlapping [0, bytes) are
    // invalidated (their data is about to be overwritten), and the next
    // prepare_decode_cache() reloads the hot slots that were invalidated while
    // reusing every other resident slot unchanged.
    uint8_t* loan_pool_scratch(size_t bytes, std::string& err) {
        err.clear();
        if (!pool_ || cache_cap_ <= 0 || slot_off_.size() != size_t(cache_cap_)) {
            err = "no expert pool";
            return nullptr;
        }
        if (adaptive_worker_started_) {
            err = "adaptive admit worker active";
            return nullptr;
        }
        const size_t keep = pool_reserve_for(pool_total_bytes_);
        const size_t limit = pool_total_bytes_ > keep ? pool_total_bytes_ - keep : 0;
        if (bytes == 0 || bytes > limit) {
            err = "scratch loan " + std::to_string(bytes) +
                  " exceeds borrowable pool " + std::to_string(limit);
            return nullptr;
        }
        if (promote_ring_init_) (void)promote_poll_pending(true);
        const cudaError_t ce = cudaDeviceSynchronize();
        if (ce != cudaSuccess) {
            (void)cudaGetLastError();
            err = std::string("scratch loan sync: ") + cudaGetErrorString(ce);
            return nullptr;
        }
        invalidate_pool_prefix(bytes);
        std::fprintf(stderr,
                     "[m5-gpu] pool scratch loan %.1f MiB (borrowable %.1f MiB; "
                     "prefix invalidated, hot reload deferred)\n",
                     double(bytes) / (1024.0 * 1024.0),
                     double(limit) / (1024.0 * 1024.0));
        std::fflush(stderr);
        return pool_;
    }

    void get_hidden_rows(std::vector<float>& rows) const {
        if (last_hidden_rows_ <= 0) {
            rows.clear();
            return;
        }
        rows.resize(size_t(last_hidden_rows_) * size_t(kH));
        if (last_hidden_pinned_ && h_svc_) {
            std::memcpy(rows.data(), h_svc_->out_hidden, rows.size() * sizeof(float));
            return;
        }
        const float* src = last_hidden_is_batch_ ? hnorm_b_ : d_hnorm_;
        M5_CUDA_CHECK(cudaMemcpy(rows.data(), src, rows.size() * sizeof(float),
                                 cudaMemcpyDeviceToHost));
    }

    void wide_read(const GpuMix& mix, const float* streams, const float* norm_w,
                   float* out) {
        wide_read_rms_kernel<<<1, 256>>>(streams, mix.read, norm_w, kH, model_->cfg.rms_eps,
                                         out);
    }

    void forward_token(uint32_t token_id, std::vector<float>& logits, bool need_logits,
                       const float* embed_row_f32 = nullptr) {
        using clock = std::chrono::steady_clock;
        const auto t_all0 = clock::now();
        const auto& c = model_->cfg;
        if (pos_ >= max_ctx_) throw std::runtime_error("M5Gpu: context overflow");
        {
            std::string kerr;
            if (!ensure_kv_mapped(pos_ + 1, kerr)) throw std::runtime_error(kerr);
        }
        maybe_promote_decode();
        if (!embed_row_f32 && g0_forward_token(token_id, need_logits)) {
            timings_.total_s += std::chrono::duration<double>(clock::now() - t_all0).count();
            return;
        }
        last_hidden_pinned_ = false;
        prof_active_ = prof_enabled_ &&
                       (prof_summary_mode_
                            ? (pos_ >= prof_range_lo_ && pos_ <= prof_range_hi_)
                            : (pos_ == prof_at_));
        prof_n_ = 0;
        prof_h_router_wait_ms_ = prof_h_topk_ms_ = prof_h_moe_prep_ms_ = 0;
        prof_h_moe_cpu_ms_ = prof_h_moe_post_ms_ = 0;
        prof_h_moe_layers_ = 0;
        auto mark = [&](const char* tag) { prof_mark(tag); };
        mark("start");

        // Embedding row (BF16 token_embd or projected F32 multimodal row) ->
        // broadcast into 3 residual streams.
        if (embed_row_f32) {
            std::memcpy(host_emb_.data(), embed_row_f32, size_t(kH) * sizeof(float));
        } else {
            const uint8_t* erow =
                model_->embed.data + uint64_t(token_id) * model_->embed.row_bytes;
            for (int i = 0; i < kH; ++i)
                host_emb_[size_t(i)] = bf16_to_f32(ld_u16(erow + 2 * i));
        }
        M5_CUDA_CHECK(cudaMemcpy(d_emb_, host_emb_.data(), kH * 4, cudaMemcpyHostToDevice));
        bcast_emb_kernel<<<(3 * kH + 255) / 256, 256>>>(d_emb_, streams_);
        if (moe_stream_) M5_CUDA_CHECK(cudaEventRecord(ev_streams_ready_, 0));
        mark("embed");

        const int nctx = pos_ + 1;
        const float eps = c.rms_eps;
        const float neps = c.norm_eps;

        for (int il = 0; il < c.n_layers; ++il) {
            const M5Layer& ML = model_->layers[size_t(il)];
            const GpuLayer& L = layers_[size_t(il)];
            const bool dbg0 = debug_l0_ && il == 0;
            const bool pipelined_moe = host_miss_ && L.is_moe && cache_cap_ >= kTopK &&
                                       !debug_layers_ && !debug_l0_ && !debug_attn_ &&
                                       !debug_moe_;
            const bool async_routed = pipelined_moe && two_stream_ && moe_stream_ &&
                                      fast_kernels_enabled();
            const cudaStream_t rstream = async_routed ? moe_stream_ : 0;
            if (L.is_moe && !pipelined_moe) {
                copy_kernel<<<(3 * kH + 255) / 256, 256>>>(streams_, streams_pre_, 3 * kH);
            }
            if (pipelined_moe) {
                const GpuMoe& G = L.moe;
                if (async_routed)
                    M5_CUDA_CHECK(cudaStreamWaitEvent(moe_stream_, ev_streams_ready_, 0));
                wide_read_rms_kernel<<<1, 256, 0, rstream>>>(streams_, L.hc_moe_read,
                                                             G.pre_exp_norm, kH, eps,
                                                             d_sc_vec_);
                if (async_routed)
                    M5_CUDA_CHECK(cudaEventRecord(ev_router_read_, moe_stream_));
                GemvPiece rp[2];
                rp[0] = {G.gate_inp.d, G.gate_inp.K, G.gate_inp.N, G.gate_inp.row_bytes,
                         d_glog_, G.gate_inp.type, d_sc_vec_, nullptr, nullptr, nullptr,
                         nullptr};
                rp[1] = {G.latent_down.d, G.latent_down.K, G.latent_down.N,
                         G.latent_down.row_bytes, d_latent_in_, G.latent_down.type,
                         d_sc_vec_, nullptr, nullptr, nullptr, nullptr};
                launch_gemv_group(rp, 2, rstream);
                M5_CUDA_CHECK(cudaMemcpyAsync(pin_glog_, d_glog_, kExperts * 4,
                                              cudaMemcpyDeviceToHost, rstream));
                M5_CUDA_CHECK(cudaMemcpyAsync(pin_latent_, d_latent_in_, kLatent * 4,
                                              cudaMemcpyDeviceToHost, rstream));
                M5_CUDA_CHECK(cudaEventRecord(ev_router_, rstream));
            }
            mark("router");
            if (async_routed)
                M5_CUDA_CHECK(cudaStreamWaitEvent(0, ev_router_read_, 0));
            wide_read(L.hc_attn, streams_, L.attn_norm, x_attn_);
            mark("rd_attn");
            if (dbg0) {
                std::printf("GPU_DBG_GDN0 layer=%d attn_norm_sum=%.6f\n", il,
                            dev_sum(x_attn_, kH));
            }
            const auto t_mix0 = clock::now();
            if (L.is_gdn) {
                const GpuGdn& g = L.gdn;
                {
                    GemvPiece gp[6];
                    gp[0] = {g.q.d, g.q.K, g.q.N, g.q.row_bytes, d_q_, g.q.type, x_attn_,
                             nullptr, nullptr, nullptr, nullptr};
                    gp[1] = {g.k.d, g.k.K, g.k.N, g.k.row_bytes, d_k_, g.k.type, x_attn_,
                             nullptr, nullptr, nullptr, nullptr};
                    gp[2] = {g.v.d, g.v.K, g.v.N, g.v.row_bytes, d_v_, g.v.type, x_attn_,
                             nullptr, nullptr, nullptr, nullptr};
                    gp[3] = {g.gate.d, g.gate.K, g.gate.N, g.gate.row_bytes, d_gate_,
                             g.gate.type, x_attn_, nullptr, nullptr, nullptr, nullptr};
                    gp[4] = {g.alpha.d, g.alpha.K, g.alpha.N, g.alpha.row_bytes, d_alpha_,
                             g.alpha.type, x_attn_, nullptr, nullptr, nullptr, nullptr};
                    gp[5] = {g.beta.d, g.beta.K, g.beta.N, g.beta.row_bytes, d_beta_,
                             g.beta.type, x_attn_, nullptr, nullptr, nullptr, nullptr};
                    launch_gemv_group(gp, 6);
                }
                mark("gdn_gemv");
                double sq = 0, sk = 0, sv = 0, sg = 0;
                if (dbg0) {
                    sq = dev_sum(d_q_, kQDim);
                    sk = dev_sum(d_k_, kKDim);
                    sv = dev_sum(d_v_, kVDim);
                    sg = dev_sum(d_gate_, kGDim);
                    std::printf("GPU_DBG_GDN0 layer=%d q_sum=%.6f k_sum=%.6f v_sum=%.6f gate_sum=%.6f\n",
                                il, sq, sk, sv, sg);
                }
                float* hist = hist_layer(L.gdp_idx);
                if (dbg0) {
                    conv_silu_kernel<<<(kConvCh + 255) / 256, 256>>>(d_q_, d_k_, d_v_, g.conv,
                                                                     hist, d_mixed_);
                    std::printf("GPU_DBG_GDN0 layer=%d conv_in_sum=%.6f mixed_sum=%.6f\n", il,
                                sq + sk + sv, dev_sum(d_mixed_, kConvCh));
                    l2norm_kernel<<<(kQDim / kKD + kKDim / kKD), 32>>>(
                        d_mixed_, kQDim / kKD + kKDim / kKD);
                    M5_CUDA_CHECK(cudaMemset(d_dbg_, 0, 2 * sizeof(double)));
                    gdn_recur_kernel<<<kNG, 256>>>(state_layer(L.gdp_idx), d_mixed_, d_gate_,
                                                   d_alpha_, d_beta_, g.ssm_a, g.ssm_dt,
                                                   g.norm, d_orecur_, eps, d_dbg_);
                    M5_CUDA_CHECK(cudaMemcpy(host_dbg_.data(), d_dbg_, 2 * sizeof(double),
                                             cudaMemcpyDeviceToHost));
                    const double weighted = dev_sum(d_orecur_, kGDim);
                    const double raw = host_dbg_[0], gated = host_dbg_[1];
                    std::printf("GPU_DBG_GDN0 layer=%d raw_unscaled=%.6f raw_scaled=%.6f "
                                "gated_sum=%.6f weighted_sum=%.6f\n",
                                il, raw, raw / std::sqrt(double(kKD)), gated, weighted);
                } else {
                    if (fast_kernels_enabled())
                        fast::gdn::gdn_core_batch(
                            state_layer(L.gdp_idx), d_q_, d_k_, d_v_, g.conv, hist,
                            d_gate_, d_alpha_, d_beta_, g.ssm_a, g.ssm_dt, g.norm,
                            d_orecur_, 1, nullptr, nullptr, state_floats(),
                            hist_floats(), eps);
                    else
                        gdn_core_kernel<<<kNG, 256>>>(
                            state_layer(L.gdp_idx), d_q_, d_k_, d_v_, g.conv, hist,
                            d_gate_, d_alpha_, d_beta_, g.ssm_a, g.ssm_dt, g.norm,
                            d_orecur_, eps);
                }
                mark("gdn_recur");
                launch_gemv_single_streamed(g.out, d_orecur_, update_, false, nullptr,
                                            streams_, L.hc_attn.mix, L.hc_attn.write, kH);
                mark("gdn_out");
                if (dbg0) {
                    std::printf("GPU_DBG_GDN0 layer=%d update_sum=%.6f\n", il,
                                dev_sum(update_, kH));
                }
                mark("gdn_write");
                if (dbg0) {
                    std::printf("GPU_DBG_GDN0 layer=%d after_attn_write_sum=%.6f\n", il,
                                dev_sum(streams_, 3 * kH));
                }
            } else {
                const GpuAttn& A = L.attn;
                {
                    GemvPiece ap[5];
                    int apn = 0;
                    ap[apn++] = {A.q.d, A.q.K, A.q.N, A.q.row_bytes, d_aq_, A.q.type,
                                 x_attn_, nullptr, nullptr, nullptr, nullptr};
                    ap[apn++] = {A.k.d, A.k.K, A.k.N, A.k.row_bytes, d_ak_, A.k.type,
                                 x_attn_, nullptr, nullptr, nullptr, nullptr};
                    ap[apn++] = {A.v.d, A.v.K, A.v.N, A.v.row_bytes, d_av_, A.v.type,
                                 x_attn_, nullptr, nullptr, nullptr, nullptr};
                    ap[apn++] = {A.idx_k.d, A.idx_k.K, A.idx_k.N, A.idx_k.row_bytes,
                                 d_kraw_, A.idx_k.type, x_attn_, nullptr, nullptr, nullptr,
                                 nullptr};
                    if (nctx > kIdxTopK) {
                        ap[apn++] = {A.idx_proj.d, A.idx_proj.K, A.idx_proj.N,
                                     A.idx_proj.row_bytes, d_iw_, A.idx_proj.type,
                                     x_attn_, nullptr, nullptr, nullptr, nullptr};
                    }
                    launch_gemv_group(ap, apn);
                }
                double dbg_q = 0, dbg_k = 0, dbg_v = 0;
                if (debug_attn_) {
                    dbg_q = dev_sum(d_aq_, kQHeads * kHeadDim);
                    dbg_k = dev_sum(d_ak_, kHeadDim);
                    dbg_v = dev_sum(d_av_, kHeadDim);
                }
                const bool k8v4 = (kv_mode_ == 2);
                float* kv = (kv_mode_ == 0) ? kv_layer(L.attn_idx) : nullptr;
                __half* kvh = (kv_mode_ == 1) ? kv_layer_half(L.attn_idx) : nullptr;
                uint8_t* kvq = k8v4 ? kv_layer_k8v4(L.attn_idx) : nullptr;
                const size_t kv_ram_layer_bytes =
                    size_t(max_ctx_) * size_t(kv_row_bytes_);
                if (k8v4)
                    kvrot::kv_append_k8v4_kernel<<<1, 64>>>(kvq, pos_, d_ak_, d_av_);
                else if (kv_ram_) {
                    __half* hl = reinterpret_cast<__half*>(
                        kv_host_master_dev_ + size_t(L.attn_idx) * kv_ram_layer_bytes);
                    int32_t* tbl =
                        d_blk_tbl_ + size_t(L.attn_idx) * size_t(num_blocks_);
                    kv_ram_append_half_kernel<<<1, 256>>>(
                        hl, reinterpret_cast<__half*>(kv_cache_), tbl, kv_blk_shift_,
                        kv_blk_mask_, pos_, d_ak_, d_av_);
                } else if (kv_fp16_)
                    kv_append_half_kernel<<<1, 256>>>(kvh + size_t(pos_) * kKVDim, d_ak_,
                                                      d_av_);
                else
                    kv_append_kernel<<<1, 256>>>(kv + size_t(pos_) * kKVDim, d_ak_, d_av_);
                // DSA indexer: k norm/cache is always needed for future contexts;
                // q/scores are only used when nctx > top_k.
                float* ic = k8v4 ? nullptr : idx_layer(L.attn_idx);
                if (k8v4) {
                    kvrot::layernorm_q8_kernel<<<1, 128>>>(
                        d_kraw_, A.idx_k_norm_w, A.idx_k_norm_b, 1, kIdxDim, neps,
                        idx_layer_q(L.attn_idx) + size_t(pos_) * kvrot::kIdxRow,
                        kvrot::kIdxRow, kIdxDim);
                } else {
                    layernorm_kernel<<<1, 256>>>(d_kraw_, A.idx_k_norm_w, A.idx_k_norm_b,
                                                 kIdxDim, neps, ic + size_t(pos_) * kIdxDim);
                }
                int nsel = nctx;
                const int32_t* sel_ptr = nullptr;
                if (nctx > kIdxTopK) {
                    layernorm_kernel<<<1, 256>>>(x_attn_, A.idx_q_norm_w, A.idx_q_norm_b, kH,
                                                 neps, d_qn_);
                    launch_gemv(A.idx_q_b, d_qn_, d_qi_);
                    const float wscale = 1.0f / std::sqrt(float(kIdxDim * kIdxHeads));
                    scale_kernel<<<1, 32>>>(d_iw_, kIdxHeads, wscale);
                    if (fast_kernels_enabled()) {
                        if (k8v4)
                            kvrot::idx_score_q8_fast(idx_layer_q(L.attn_idx), d_qi_, d_iw_,
                                                     d_scores_, nctx, 1, nctx);
                        else
                            fast::attn::idx_score_fast(ic, d_qi_, d_iw_, d_scores_, nctx);
                        if (nctx >= 32768) {
                            fast::attn::idx_select_topk_fast(d_scores_, nctx, kIdxTopK,
                                                             d_sel_);
                        } else {
                            const size_t smem = size_t(256 + kIdxTopK) * sizeof(int32_t);
                            idx_select_topk_kernel<<<1, 256, smem>>>(d_scores_, nctx,
                                                                     kIdxTopK, d_sel_);
                        }
                    } else {
                        idx_score_kernel<<<nctx, 128>>>(ic, d_qi_, d_iw_, d_scores_);
                        const size_t smem = size_t(256 + kIdxTopK) * sizeof(int32_t);
                        idx_select_topk_kernel<<<1, 256, smem>>>(d_scores_, nctx, kIdxTopK,
                                                                 d_sel_);
                    }
                    sel_ptr = d_sel_;
                    nsel = kIdxTopK;
                }
                mark("attn_pre");
                if (k8v4) {
                    const int S = kvrot::attn_splits_k8v4(nsel);
                    kvrot::fwht_rows(d_aq_, kQHeads);
                    kvrot::attn_split_k8v4_kernel<<<kQHeads * S, 32>>>(
                        kvq, sel_ptr, nsel, d_aq_, d_attn_part_, S);
                    attn_combine_kernel<<<kQHeads, 256>>>(d_attn_part_, S, d_attn_out_);
                    kvrot::fwht_rows(d_attn_out_, kQHeads);
                } else if (kv_fp16_) {
                    if (kv_ram_) {
                        const __half* hl_dev = reinterpret_cast<const __half*>(
                            kv_host_master_dev_ + size_t(L.attn_idx) * kv_ram_layer_bytes);
                        const int32_t* tbl =
                            d_blk_tbl_ + size_t(L.attn_idx) * size_t(num_blocks_);
                        if (kv_ram_prefetch_on_) {
                            if (sel_ptr) {
                                if (kv_ram_prefetch_viable(nsel, nctx)) {
                                    M5_CUDA_CHECK(cudaMemcpyAsync(
                                        h_sel_pin_, d_sel_, size_t(nsel) * 4,
                                        cudaMemcpyDeviceToHost, 0));
                                    M5_CUDA_CHECK(cudaStreamSynchronize(0));
                                    kv_ram_prefetch_sel(L.attn_idx, h_sel_pin_, 1, nsel,
                                                        nctx, 0);
                                }
                            } else {
                                kv_ram_prefetch_contig(L.attn_idx, nctx, 0);
                            }
                        }
                        kv_ram_gather_half_kernel<<<nsel, 64, 0, 0>>>(
                            hl_dev, reinterpret_cast<const __half*>(kv_cache_), tbl,
                            kv_blk_shift_, kv_blk_mask_, sel_ptr, nsel, kv_stage_);
                        attn_split_kernel_half<<<kQHeads * kAttnSplits, 32>>>(
                            kv_stage_, nullptr, nsel, d_aq_, d_attn_part_, kAttnSplits);
                    } else {
                        attn_split_kernel_half<<<kQHeads * kAttnSplits, 32>>>(
                            kvh, sel_ptr, nsel, d_aq_, d_attn_part_, kAttnSplits);
                    }
                    attn_combine_kernel<<<kQHeads, 256>>>(d_attn_part_, kAttnSplits,
                                                          d_attn_out_);
                } else {
                    attn_split_kernel<<<kQHeads * kAttnSplits, 32>>>(
                        kv, sel_ptr, nsel, d_aq_, d_attn_part_, kAttnSplits);
                    attn_combine_kernel<<<kQHeads, 256>>>(d_attn_part_, kAttnSplits,
                                                          d_attn_out_);
                }
                mark("attn_core");
                launch_gemv_single_streamed(A.out, d_attn_out_, update_, false, nullptr,
                                            streams_, L.hc_attn.mix, L.hc_attn.write, kH);
                if (debug_attn_) {
                    std::printf("GPU_DBG_ATTN layer=%d pos=%d n_ctx=%d sel=%d q_sum=%.6f "
                                "k_sum=%.6f v_sum=%.6f update_sum=%.6f\n",
                                il, pos_, nctx, nsel, dbg_q, dbg_k, dbg_v,
                                dev_sum(update_, kH));
                }
                mark("attn_out");
            }
            mark("mixer");
            timings_.mixer_s += std::chrono::duration<double>(clock::now() - t_mix0).count();

            if (L.has_ffn) {
                const auto t_ffn0 = clock::now();
                wide_read(L.hc_ffn, streams_, L.ffn_norm, x_ffn_);
                mark("ffn_read");
                if (dbg0) {
                    std::printf("GPU_DBG_GDN0 layer=%d ffn_norm_sum=%.6f\n", il,
                                dev_sum(x_ffn_, kH));
                }
                if (L.is_moe) {
                    const GpuMoe& G = L.moe;
                    if (!pipelined_moe) {
                        wide_read_rms_kernel<<<1, 256>>>(streams_pre_, L.hc_moe_read,
                                                         G.pre_exp_norm, kH, eps, d_sc_vec_);
                        // Shared expert (up GEMV with fused clamp_relu2).
                        launch_gemv(G.up_shexp, x_ffn_, d_eup_, 1.f, 0.f, true);
                        launch_gemv(G.down_shexp, d_eup_, d_shared_);
                        // Router + latent down.
                        {
                            GemvPiece rp[2];
                            rp[0] = {G.gate_inp.d, G.gate_inp.K, G.gate_inp.N,
                                     G.gate_inp.row_bytes, d_glog_, G.gate_inp.type,
                                     d_sc_vec_, nullptr, nullptr, nullptr, nullptr};
                            rp[1] = {G.latent_down.d, G.latent_down.K, G.latent_down.N,
                                     G.latent_down.row_bytes, d_latent_in_,
                                     G.latent_down.type, d_sc_vec_, nullptr, nullptr,
                                     nullptr, nullptr};
                            launch_gemv_group(rp, 2);
                        }
                        M5_CUDA_CHECK(cudaMemcpy(host_glog_.data(), d_glog_, kExperts * 4,
                                                 cudaMemcpyDeviceToHost));
                        M5_CUDA_CHECK(cudaMemcpy(host_latent_in_.data(), d_latent_in_,
                                                 kLatent * 4, cudaMemcpyDeviceToHost));
                    } else {
                        // Shared expert kernels queue behind mixer; router event is
                        // already in flight.
                        launch_gemv(G.up_shexp, x_ffn_, d_eup_, 1.f, 0.f, true);
                        launch_gemv(G.down_shexp, d_eup_, d_shared_);
                        const auto trs = clock::now();
                        M5_CUDA_CHECK(cudaEventSynchronize(ev_router_));
                        std::memcpy(host_glog_.data(), pin_glog_, kExperts * 4);
                        std::memcpy(host_latent_in_.data(), pin_latent_, kLatent * 4);
                        if (prof_active_)
                            prof_h_router_wait_ms_ +=
                                std::chrono::duration<double, std::milli>(clock::now() - trs).count();
                    }
                    mark("ffn_pre");
                    const auto ttk = clock::now();
                    {
                        const float* bias = G.bias_host;
                        auto& rk = host_router_keys_;
                        for (int e = 0; e < kExperts; ++e) {
                            const float sig = 1.0f / (1.0f + std::exp(-host_glog_[size_t(e)]));
                            rk[size_t(e)] = {sig + bias[e], e};
                        }
                        auto cmp = [](const std::pair<float, int>& a,
                                      const std::pair<float, int>& b) {
                            if (a.first != b.first) return a.first > b.first;
                            return a.second < b.second;
                        };
                        std::partial_sort(rk.begin(), rk.begin() + kTopK, rk.end(), cmp);
                        float wsum = 0.f;
                        for (int k = 0; k < kTopK; ++k) {
                            const int e = rk[size_t(k)].second;
                            host_ids_[size_t(k)] = e;
                            const float w = 1.0f / (1.0f + std::exp(-host_glog_[size_t(e)]));
                            host_wts_[size_t(k)] = w;
                            wsum += w;
                        }
                        if (wsum < 6.103515625e-5f) wsum = 6.103515625e-5f;
                        for (int k = 0; k < kTopK; ++k)
                            host_wts_[size_t(k)] = host_wts_[size_t(k)] / wsum * c.routed_scale;
                        if (!route_counts_.empty()) {
                            for (int k = 0; k < kTopK; ++k)
                                ++route_counts_[size_t(il) * kExperts + host_ids_[size_t(k)]];
                        }
                        tail_write_row(il, pos_, host_ids_.data());
                        promote_add_hits_direct(il, host_ids_.data(), kTopK);
                    }
                    if (prof_active_)
                        prof_h_topk_ms_ +=
                            std::chrono::duration<double, std::milli>(clock::now() - ttk).count();
                    if (debug_moe_) {
                        std::printf("GPU_DBG_MOE layer=%d pos=%d ids=", il, pos_);
                        for (int k = 0; k < kTopK; ++k)
                            std::printf("%s%d", k ? "," : "", host_ids_[size_t(k)]);
                        std::printf(" w=");
                        for (int k = 0; k < kTopK; ++k)
                            std::printf("%s%.5f", k ? "," : "", host_wts_[size_t(k)]);
                        std::printf("\n");
                    }

                    const auto t_eg0 = clock::now();
                    const uint64_t up_b = G.up_expert_bytes;
                    if (host_miss_ && cache_cap_ >= kTopK) {
                        moe_run_host_miss(il, ML, L, 1, host_ids_.data(), host_wts_.data(),
                                          pin_latent_, d_latent_in_, d_latent_acc_,
                                          rstream);
                    } else if (cache_cap_ >= kTopK) {
                        ExpertBatch batch{};
                        batch.up_row_bytes = G.up_exps.row_bytes;
                        batch.down_row_bytes = G.down_exps.row_bytes;
                        for (int k = 0; k < kTopK; ++k) {
                            const int e = host_ids_[size_t(k)];
                            const int slot = cache_lookup_or_load(il, e, L, ML);
                            uint8_t* up_ptr = slot_ptr(slot);
                            batch.up[k] = up_ptr;
                            batch.down[k] = up_ptr + up_b;
                            batch.w[k] = host_wts_[size_t(k)];
                        }
                        if (q4t_enabled()) {
                            const uint8_t* upq[kTopK];
                            const uint8_t* dnq[kTopK];
                            int16_t tokq[kTopK];
                            float wq[kTopK];
                            for (int k = 0; k < kTopK; ++k) {
                                upq[k] = batch.up[k];
                                dnq[k] = batch.down[k];
                                tokq[k] = 0;
                                wq[k] = batch.w[k];
                            }
                            Q4TStreamScratch& sc = q4t_scratch(0);
                            q81::Q4TMoeScratch qs{};
                            qs.qx_up = sc.q8; qs.ds_up = sc.ds;
                            qs.qx_eup = sc.q8; qs.ds_eup = sc.ds; qs.masks = sc.masks;
                            q81::moe_hits_q4t(G.up_exps.type, G.down_exps.type,
                                              G.up_exps.row_bytes, G.down_exps.row_bytes,
                                              kLatent, kExpertHidden, upq, dnq, tokq, wq,
                                              kTopK, 1, d_latent_in_, d_eup_batch_,
                                              d_edown_, qs, q4t_skip_enabled(), 0);
                        } else {
                            launch_moe_up_batch(G.up_exps.type, batch, d_latent_in_, d_eup_batch_);
                            launch_moe_down_batch(G.down_exps.type, batch, d_eup_batch_, d_edown_);
                        }
                        moe_reduce_kernel<<<(kLatent + 255) / 256, 256>>>(d_edown_,
                                                                          d_latent_acc_);
                    } else {
                        // Host CPU fallback (OpenMP matvec_ref on mmap'd experts).
                        std::fill(host_latent_acc_.begin(), host_latent_acc_.end(), 0.f);
                        for (int k = 0; k < kTopK; ++k) {
                            const int e = host_ids_[size_t(k)];
                            const auto tm0 = clock::now();
                            matvec_ref(ML.moe.up_exps.type,
                                       ML.moe.up_exps.data +
                                           uint64_t(e) * ML.moe.up_exps.expert_stride(),
                                       kLatent, kExpertHidden, host_latent_in_.data(),
                                       host_eup_.data());
                            clamp_relu2_host(host_eup_.data(), kExpertHidden);
                            matvec_ref(ML.moe.down_exps.type,
                                       ML.moe.down_exps.data +
                                           uint64_t(e) * ML.moe.down_exps.expert_stride(),
                                       kExpertHidden, kLatent, host_eup_.data(),
                                       host_edown_.data());
                            const float w = host_wts_[size_t(k)];
                            for (int i = 0; i < kLatent; ++i)
                                host_latent_acc_[size_t(i)] += w * host_edown_[size_t(i)];
                            timings_.expert_cpu_s +=
                                std::chrono::duration<double>(clock::now() - tm0).count();
                        }
                        M5_CUDA_CHECK(cudaMemcpy(d_latent_acc_, host_latent_acc_.data(),
                                                 kLatent * 4, cudaMemcpyHostToDevice));
                    }
                    timings_.expert_gpu_s +=
                        std::chrono::duration<double>(clock::now() - t_eg0).count();
                    mark("experts");
                    if (async_routed) {
                        M5_CUDA_CHECK(cudaEventRecord(ev_routed_, moe_stream_));
                        M5_CUDA_CHECK(cudaStreamWaitEvent(0, ev_routed_, 0));
                    }
                    rmsnorm_kernel<<<1, 256>>>(d_latent_acc_, G.routed_norm, kLatent, eps,
                                               d_latent_acc_);
                    launch_gemv_single_streamed(G.latent_up, d_latent_acc_, update_, false,
                                                d_shared_, streams_, L.hc_ffn.mix,
                                                L.hc_ffn.write, kH);
                    mark("routed");
                } else {
                    const GpuDense& D = L.dense;
                    launch_gemv(D.up, x_ffn_, d_dense_hidden_);
                    double up_sum = 0, act_sum = 0;
                    if (dbg0) {
                        up_sum = dev_sum(d_dense_hidden_, kDenseFFN);
                        std::printf("GPU_DBG_GDN0 layer=%d dense_up_sum=%.6f\n", il, up_sum);
                    }
                    clamp_relu2_kernel<<<(kDenseFFN + 255) / 256, 256>>>(d_dense_hidden_,
                                                                         kDenseFFN);
                    if (dbg0) {
                        act_sum = dev_sum(d_dense_hidden_, kDenseFFN);
                        std::printf("GPU_DBG_GDN0 layer=%d dense_act_sum=%.6f\n", il, act_sum);
                    }
                    if (dbg0) {
                        launch_gemv(D.down, d_dense_hidden_, update_);
                        std::printf("GPU_DBG_GDN0 layer=%d dense_down_sum=%.6f\n", il,
                                    dev_sum(update_, kH));
                    } else {
                        launch_gemv_single_streamed(D.down, d_dense_hidden_, update_, false,
                                                    nullptr, streams_, L.hc_ffn.mix,
                                                    L.hc_ffn.write, kH);
                    }
                }
                if (!dbg0) {
                    // hc_ffn wide_write fused into the down/latent_up GEMV above.
                } else {
                    wide_write_kernel<<<(kH + 255) / 256, 256>>>(
                        streams_, L.hc_ffn.mix, L.hc_ffn.write, update_, kH);
                }
                mark("wide_write");
                if (dbg0) {
                    std::printf("GPU_DBG_GDN0 layer=%d l_out_sum=%.6f\n", il,
                                dev_sum(streams_, 3 * kH));
                }
                timings_.ffn_s += std::chrono::duration<double>(clock::now() - t_ffn0).count();
            }
            if (debug_layers_) {
                std::printf("GPU_DBG_LAYER layer=%d kind=%s ffn=%s streams_sum=%.6f\n", il,
                            L.is_gdn ? "gdn" : "attn",
                            L.has_ffn ? (L.is_moe ? "moe" : "dense") : "none",
                            dev_sum(streams_, 3 * kH));
            }
            if (moe_stream_) M5_CUDA_CHECK(cudaEventRecord(ev_streams_ready_, 0));
        }

        // Final readout + output head.
        {
            const auto t0 = clock::now();
            wide_read_rms_kernel<<<1, 256>>>(streams_, hc_head_read_, output_norm_, kH, eps,
                                             d_hnorm_);
            last_hidden_rows_ = 1;
            last_hidden_is_batch_ = false;
            if (output_q4t_) {
                Q4TStreamScratch& sc = q4t_scratch(0);
                if (need_logits) {
                    q81::q4k_soa_logits_q4t(output_.d, output_.K, output_.N, d_hnorm_, 1,
                                             d_logits_, sc.q8, sc.ds, 0);
                    mark("head");
                    logits.resize(size_t(c.vocab));
                    M5_CUDA_CHECK(cudaMemcpy(logits.data(), d_logits_,
                                             size_t(c.vocab) * 4, cudaMemcpyDeviceToHost));
                } else {
                    q81::head_argmax_q4t(output_.d, output_.K, output_.N, d_hnorm_, 1,
                                          sc.q8, sc.ds, d_argmax_, 0);
                    mark("head");
                    M5_CUDA_CHECK(cudaMemcpy(&last_argmax_, d_argmax_, 4,
                                             cudaMemcpyDeviceToHost));
                }
            } else if (output_soa_ && need_logits) {
                fast::q4k_soa_logits(output_.d, output_.K, output_.N, d_hnorm_, 1, d_logits_);
                mark("head");
                logits.resize(size_t(c.vocab));
                M5_CUDA_CHECK(cudaMemcpy(logits.data(), d_logits_, size_t(c.vocab) * 4,
                                         cudaMemcpyDeviceToHost));
            } else if (!need_logits && fast_kernels_enabled() && fast_head_enabled() &&
                       (output_.head_soa || output_.type == T_Q4_K)) {
                if (output_.head_soa)
                    fast::head_argmax_soa(output_.d, output_.K, output_.N, d_hnorm_, 1,
                                          d_argmax_);
                else
                    fast::head_argmax(output_.type, output_.d, output_.K, output_.N,
                                      output_.row_bytes, d_hnorm_, 1, d_argmax_);
                mark("head");
                M5_CUDA_CHECK(cudaMemcpy(&last_argmax_, d_argmax_, 4, cudaMemcpyDeviceToHost));
            } else if (output_soa_) {
                fast::q4k_soa_logits(output_.d, output_.K, output_.N, d_hnorm_, 1, d_logits_);
                mark("head");
                argmax_part_kernel<<<kArgmaxBlocks, 256>>>(d_logits_, c.vocab, d_scores_,
                                                           d_sel_);
                argmax_merge_kernel<<<1, 256>>>(d_scores_, d_sel_, kArgmaxBlocks,
                                                d_argmax_);
                M5_CUDA_CHECK(cudaMemcpy(&last_argmax_, d_argmax_, 4,
                                         cudaMemcpyDeviceToHost));
            } else {
                launch_gemv(output_, d_hnorm_, d_logits_);
                mark("head");
                if (need_logits) {
                    logits.resize(size_t(c.vocab));
                    M5_CUDA_CHECK(cudaMemcpy(logits.data(), d_logits_, size_t(c.vocab) * 4,
                                             cudaMemcpyDeviceToHost));
                } else {
                    argmax_part_kernel<<<kArgmaxBlocks, 256>>>(d_logits_, c.vocab, d_scores_,
                                                               d_sel_);
                    argmax_merge_kernel<<<1, 256>>>(d_scores_, d_sel_, kArgmaxBlocks,
                                                    d_argmax_);
                    M5_CUDA_CHECK(cudaMemcpy(&last_argmax_, d_argmax_, 4,
                                             cudaMemcpyDeviceToHost));
                }
            }
            mark("end");
            if (prof_active_ && prof_n_ > 1) {
                cudaDeviceSynchronize();
                std::map<std::string, double> sums;
                double total_gpu = 0;
                for (int i = 1; i < prof_n_; ++i) {
                    float ms = 0;
                    cudaEventElapsedTime(&ms, prof_ev_[size_t(i - 1)], prof_ev_[size_t(i)]);
                    sums[prof_tag_[size_t(i)]] += ms;
                    total_gpu += ms;
                }
                const double h_extra[5] = {prof_h_router_wait_ms_, prof_h_topk_ms_,
                                           prof_h_moe_prep_ms_, prof_h_moe_cpu_ms_,
                                           prof_h_moe_post_ms_};
                const char* h_names[5] = {"H_router_wait", "H_topk", "H_moe_prep",
                                          "H_moe_cpu", "H_moe_post"};
                if (prof_summary_mode_) {
                    ++prof_calls_;
                    prof_sum_gpu_ms_ += total_gpu;
                    for (const auto& kv : sums) prof_sum_ms_[kv.first] += kv.second;
                    for (int hi = 0; hi < 5; ++hi) prof_sum_ms_[h_names[hi]] += h_extra[hi];
                    prof_sum_ms_["H_moe_layers"] += double(prof_h_moe_layers_);
                } else {
                    std::printf("PROFILE pos=%d gpu_total_ms=%.3f", pos_, total_gpu);
                    for (const auto& kv : sums)
                        std::printf(" %s=%.3f", kv.first.c_str(), kv.second);
                    for (int hi = 0; hi < 5; ++hi)
                        std::printf(" %s=%.3f", h_names[hi], h_extra[hi]);
                    std::printf(" H_moe_layers=%ld", prof_h_moe_layers_);
                    std::printf("\n");
                }
            }
            timings_.head_s += std::chrono::duration<double>(clock::now() - t0).count();
        }
        ++pos_;
        note_committed_tokens(1);
        timings_.total_s += std::chrono::duration<double>(clock::now() - t_all0).count();
        M5_CUDA_CHECK(cudaGetLastError());
    }

    // Multi-token layer-by-layer forward (1..kMaxBatch tokens).
    void forward_batch(const uint32_t* tokens, int M, std::vector<float>* last_logits,
                       bool speculative, std::vector<float>* all_logits = nullptr,
                       const std::vector<M5MmSpan>* mm_spans = nullptr) {
        using clock = std::chrono::steady_clock;
        const auto t_all0 = clock::now();
        const auto& c = model_->cfg;
        if (M < 1 || M > kMaxBatch)
            throw std::runtime_error("M5Gpu: batch size must be 1..8");
        if (pos_ + M > max_ctx_) throw std::runtime_error("M5Gpu: context overflow");
        if (speculative && !gdp_ckpt_)
            throw std::runtime_error("M5Gpu: speculative batch needs spec_batch option");
        {
            std::string kerr;
            if (!ensure_kv_mapped(pos_ + M, kerr)) throw std::runtime_error(kerr);
        }
        const bool promote_collect =
            promote_enabled_ && host_miss_ && !promote_batch_delta_.empty();
        if (promote_collect) promote_collect_begin();
        maybe_promote_decode();
        const bool has_mm = mm_spans != nullptr && !mm_spans->empty();
        if (!has_mm && g0_forward_batch(tokens, M, speculative, all_logits != nullptr)) {
            timings_.total_s += std::chrono::duration<double>(clock::now() - t_all0).count();
            return;
        }
        last_hidden_pinned_ = false;
        const int base_pos = pos_;
        const size_t route_dim = layers_.size() * size_t(kExperts);
        batch_route_delta_valid_ = false;
        const bool collect_routes = !route_counts_.empty() &&
                                    batch_route_delta_.size() >=
                                        size_t(M) * route_dim;
        if (collect_routes)
            std::fill(batch_route_delta_.begin(),
                      batch_route_delta_.begin() + size_t(M) * route_dim, 0u);
        const float eps = c.rms_eps;
        const float neps = c.norm_eps;
        const int M3H = M * 3 * kH;
        prof_active_ = prof_enabled_ &&
                       (prof_summary_mode_
                            ? (base_pos >= prof_range_lo_ && base_pos <= prof_range_hi_)
                            : (base_pos == prof_at_));
        prof_n_ = 0;
        prof_h_router_wait_ms_ = prof_h_topk_ms_ = prof_h_moe_prep_ms_ = 0;
        prof_h_moe_cpu_ms_ = prof_h_moe_post_ms_ = 0;
        prof_h_moe_layers_ = 0;
        auto mark = [&](const char* tag) { prof_mark(tag); };
        mark("start");
        const double prof_cpu_expert_start = timings_.expert_cpu_s;

        // Embedding for all tokens (token_embd, or projected vision row when
        // the token position falls inside an M5MmSpan).
        if (!has_mm) {
            for (int t = 0; t < M; ++t) {
                const uint8_t* erow =
                    model_->embed.data + uint64_t(tokens[t]) * model_->embed.row_bytes;
                float* dst = host_emb_b_.data() + size_t(t) * kH;
                for (int i = 0; i < kH; ++i) dst[i] = bf16_to_f32(ld_u16(erow + 2 * i));
            }
        } else {
            for (int t = 0; t < M; ++t) {
                float* dst = host_emb_b_.data() + size_t(t) * kH;
                const float* mrow = nullptr;
                for (const auto& sp : *mm_spans) {
                    if (t >= sp.start && t < sp.start + sp.count) {
                        mrow = sp.rows + size_t(t - sp.start) * kH;
                        break;
                    }
                }
                if (mrow) {
                    std::memcpy(dst, mrow, size_t(kH) * sizeof(float));
                } else {
                    const uint8_t* erow =
                        model_->embed.data + uint64_t(tokens[t]) * model_->embed.row_bytes;
                    for (int i = 0; i < kH; ++i) dst[i] = bf16_to_f32(ld_u16(erow + 2 * i));
                }
            }
        }
        M5_CUDA_CHECK(cudaMemcpy(emb_b_, host_emb_b_.data(), size_t(M) * kH * 4,
                                 cudaMemcpyHostToDevice));
        bcast_emb_batch_kernel<<<(M3H + 255) / 256, 256>>>(emb_b_, streams_b_, M);
        if (moe_stream_) M5_CUDA_CHECK(cudaEventRecord(ev_streams_ready_, 0));
        mark("embed");

        for (int il = 0; il < c.n_layers; ++il) {
            const M5Layer& ML = model_->layers[size_t(il)];
            const GpuLayer& L = layers_[size_t(il)];
            const bool pipelined_moe = host_miss_ && L.is_moe && cache_cap_ >= M * kTopK &&
                                       !debug_layers_ && !debug_l0_ && !debug_attn_ &&
                                       !debug_moe_;
            const bool async_routed = pipelined_moe && two_stream_ && moe_stream_ &&
                                      fast_kernels_enabled();
            const cudaStream_t rstream = async_routed ? moe_stream_ : 0;
            if (L.is_moe && !pipelined_moe) {
                copy_kernel<<<(M3H + 255) / 256, 256>>>(streams_b_, streams_pre_b_, M3H);
            }
            if (pipelined_moe) {
                const GpuMoe& G = L.moe;
                if (async_routed)
                    M5_CUDA_CHECK(cudaStreamWaitEvent(moe_stream_, ev_streams_ready_, 0));
                wide_read_rms_batch_kernel<<<M, 256, 0, rstream>>>(
                    streams_b_, L.hc_moe_read, G.pre_exp_norm, M, kH, eps, sc_vec_b_);
                if (async_routed)
                    M5_CUDA_CHECK(cudaEventRecord(ev_router_read_, moe_stream_));
                {
                    GemvBatchPiece rp[2] = {
                        {G.gate_inp.d, G.gate_inp.K, G.gate_inp.N, G.gate_inp.row_bytes,
                         glog_b_, G.gate_inp.type, sc_vec_b_},
                        {G.latent_down.d, G.latent_down.K, G.latent_down.N,
                         G.latent_down.row_bytes, latent_in_b_, G.latent_down.type,
                         sc_vec_b_},
                    };
                    launch_gemv_batch_pieces(rp, 2, M, rstream);
                }
                M5_CUDA_CHECK(cudaMemcpyAsync(pin_glog_, glog_b_,
                                              size_t(M) * kExperts * 4,
                                              cudaMemcpyDeviceToHost, rstream));
                M5_CUDA_CHECK(cudaMemcpyAsync(pin_latent_, latent_in_b_,
                                              size_t(M) * kLatent * 4,
                                              cudaMemcpyDeviceToHost, rstream));
                M5_CUDA_CHECK(cudaEventRecord(ev_router_, rstream));
            }
            mark("router");
            if (async_routed)
                M5_CUDA_CHECK(cudaStreamWaitEvent(0, ev_router_read_, 0));
            wide_read_rms_batch_kernel<<<M, 256>>>(streams_b_, L.hc_attn.read, L.attn_norm, M,
                                                   kH, eps, x_attn_b_);
            mark("rd_attn");
            if (L.is_gdn) {
                const GpuGdn& g = L.gdn;
                {
                    GemvBatchPiece gp[6] = {
                        {g.q.d, g.q.K, g.q.N, g.q.row_bytes, gq_b_, g.q.type, x_attn_b_},
                        {g.k.d, g.k.K, g.k.N, g.k.row_bytes, gk_b_, g.k.type, x_attn_b_},
                        {g.v.d, g.v.K, g.v.N, g.v.row_bytes, gv_b_, g.v.type, x_attn_b_},
                        {g.gate.d, g.gate.K, g.gate.N, g.gate.row_bytes, ggate_b_,
                         g.gate.type, x_attn_b_},
                        {g.alpha.d, g.alpha.K, g.alpha.N, g.alpha.row_bytes, galpha_b_,
                         g.alpha.type, x_attn_b_},
                        {g.beta.d, g.beta.K, g.beta.N, g.beta.row_bytes, gbeta_b_,
                         g.beta.type, x_attn_b_},
                    };
                    launch_gemv_batch_pieces(gp, 6, M);
                }
                mark("gdn_gemv");
                const int gi = L.gdp_idx;
                float* hist = hist_layer(gi);
                if (speculative) {
                    M5_CUDA_CHECK(cudaMemcpyAsync(state_ckpt(gi, 0), state_layer(gi),
                                                  state_floats() * 4,
                                                  cudaMemcpyDeviceToDevice));
                    M5_CUDA_CHECK(cudaMemcpyAsync(hist_ckpt(gi, 0), hist, hist_floats() * 4,
                                                  cudaMemcpyDeviceToDevice));
                }
                if (fast_kernels_enabled()) {
                    fast::gdn::gdn_core_batch(
                        state_layer(gi), gq_b_, gk_b_, gv_b_, g.conv, hist, ggate_b_,
                        galpha_b_, gbeta_b_, g.ssm_a, g.ssm_dt, g.norm, gorecur_b_, M,
                        speculative ? state_ckpt(gi, 0) : nullptr,
                        speculative ? hist_ckpt(gi, 0) : nullptr, state_floats(),
                        hist_floats(), eps);
                } else {
                    gdn_core_batch_kernel<<<kNG, 256>>>(
                        state_layer(gi), gq_b_, gk_b_, gv_b_, g.conv, hist, ggate_b_,
                        galpha_b_, gbeta_b_, g.ssm_a, g.ssm_dt, g.norm, gorecur_b_, M,
                        speculative ? state_ckpt(gi, 0) : nullptr,
                        speculative ? hist_ckpt(gi, 0) : nullptr, state_floats(),
                        hist_floats(), eps);
                }
                mark("gdn_core");
                launch_gemv_batch(g.out.type, g.out.d, g.out.K, g.out.N, g.out.row_bytes,
                                  gorecur_b_, update_b_, M, false, nullptr, streams_b_,
                                  L.hc_attn.mix, L.hc_attn.write, kH);
                mark("gdn_out");
            } else {
                const GpuAttn& A = L.attn;
                const bool need_idx = (base_pos + M > kIdxTopK);
                {
                    GemvBatchPiece ap[5];
                    int apn = 0;
                    ap[apn++] = {A.q.d, A.q.K, A.q.N, A.q.row_bytes, aq_b_, A.q.type,
                                 x_attn_b_};
                    ap[apn++] = {A.k.d, A.k.K, A.k.N, A.k.row_bytes, ak_b_, A.k.type,
                                 x_attn_b_};
                    ap[apn++] = {A.v.d, A.v.K, A.v.N, A.v.row_bytes, av_b_, A.v.type,
                                 x_attn_b_};
                    ap[apn++] = {A.idx_k.d, A.idx_k.K, A.idx_k.N, A.idx_k.row_bytes,
                                 kraw_b_, A.idx_k.type, x_attn_b_};
                    if (need_idx)
                        ap[apn++] = {A.idx_proj.d, A.idx_proj.K, A.idx_proj.N,
                                     A.idx_proj.row_bytes, iw_b_, A.idx_proj.type,
                                     x_attn_b_};
                    launch_gemv_batch_pieces(ap, apn, M);
                }
                mark("attn_gemv");
                const bool k8v4 = (kv_mode_ == 2);
                float* kv = (kv_mode_ == 0) ? kv_layer(L.attn_idx) : nullptr;
                __half* kvh = (kv_mode_ == 1) ? kv_layer_half(L.attn_idx) : nullptr;
                uint8_t* kvq = k8v4 ? kv_layer_k8v4(L.attn_idx) : nullptr;
                const size_t kv_ram_layer_bytes =
                    size_t(max_ctx_) * size_t(kv_row_bytes_);
                if (k8v4) {
                    kvrot::kv_append_k8v4_kernel<<<M, 64>>>(kvq, base_pos, ak_b_, av_b_);
                } else if (kv_ram_) {
                    __half* hl = reinterpret_cast<__half*>(
                        kv_host_master_dev_ + size_t(L.attn_idx) * kv_ram_layer_bytes);
                    int32_t* tbl =
                        d_blk_tbl_ + size_t(L.attn_idx) * size_t(num_blocks_);
                    for (int t = 0; t < M; ++t) {
                        kv_ram_append_half_kernel<<<1, 256>>>(
                            hl, reinterpret_cast<__half*>(kv_cache_), tbl, kv_blk_shift_,
                            kv_blk_mask_, base_pos + t, ak_b_ + size_t(t) * kHeadDim,
                            av_b_ + size_t(t) * kHeadDim);
                    }
                } else {
                    for (int t = 0; t < M; ++t) {
                        if (kv_fp16_)
                            kv_append_half_kernel<<<1, 256>>>(
                                kvh + size_t(base_pos + t) * kKVDim,
                                ak_b_ + size_t(t) * kHeadDim,
                                av_b_ + size_t(t) * kHeadDim);
                        else
                            kv_append_kernel<<<1, 256>>>(
                                kv + size_t(base_pos + t) * kKVDim,
                                ak_b_ + size_t(t) * kHeadDim,
                                av_b_ + size_t(t) * kHeadDim);
                    }
                }
                float* ic = k8v4 ? nullptr : idx_layer(L.attn_idx);
                if (k8v4) {
                    kvrot::layernorm_q8_kernel<<<M, 128>>>(
                        kraw_b_, A.idx_k_norm_w, A.idx_k_norm_b, M, kIdxDim, neps,
                        idx_layer_q(L.attn_idx) + size_t(base_pos) * kvrot::kIdxRow,
                        kvrot::kIdxRow, kIdxDim);
                } else {
                    layernorm_batch_kernel<<<M, 256>>>(
                        kraw_b_, A.idx_k_norm_w, A.idx_k_norm_b, M, kIdxDim, neps,
                        ic + size_t(base_pos) * kIdxDim);
                }
                if (need_idx) {
                    layernorm_batch_kernel<<<M, 256>>>(x_attn_b_, A.idx_q_norm_w,
                                                       A.idx_q_norm_b, M, kH, neps, qn_b_);
                    launch_gemv_batch(A.idx_q_b.type, A.idx_q_b.d, A.idx_q_b.K,
                                      A.idx_q_b.N, A.idx_q_b.row_bytes, qn_b_, qi_b_, M);
                    const float wscale = 1.0f / std::sqrt(float(kIdxDim * kIdxHeads));
                    scale_kernel<<<(M * kIdxHeads + 31) / 32, 32>>>(iw_b_, M * kIdxHeads,
                                                                    wscale);
                }
                const bool fast_attn = fast_kernels_enabled();
                const int nctx_max = base_pos + M;
                const bool batch_idx = fast_attn && M >= 2 && M <= 8 && need_idx;
                if (batch_idx) {
                    if (k8v4)
                        kvrot::idx_score_q8_fast(idx_layer_q(L.attn_idx), qi_b_, iw_b_,
                                                d_scores_b_, nctx_max, M, nctx_max);
                    else
                        fast::attn::idx_score_batch_fast(ic, qi_b_, iw_b_, d_scores_b_,
                                                         nctx_max, M, nctx_max);
                }
                // Batched multi-row DSA top-k selection across M verify tokens
                // (all rows need indexing; per-row n_t = base_pos+1+t).
                const bool batch_topk =
                    batch_idx && (base_pos + 1 > kIdxTopK);
                if (batch_topk) {
                    fast::attn::idx_select_topk_batch_fast(
                        d_scores_b_, base_pos + 1, M, kIdxTopK, nctx_max, d_sel_b_);
                }
                if (kv_ram_ && batch_topk &&
                    kv_ram_prefetch_viable(M * kIdxTopK, nctx_max)) {
                    M5_CUDA_CHECK(cudaMemcpyAsync(h_sel_pin_, d_sel_b_,
                                                  size_t(M) * size_t(kIdxTopK) * 4,
                                                  cudaMemcpyDeviceToHost, 0));
                    M5_CUDA_CHECK(cudaStreamSynchronize(0));
                    kv_ram_prefetch_sel(L.attn_idx, h_sel_pin_, M, kIdxTopK, nctx_max, 0);
                }
                if (k8v4) kvrot::fwht_rows(aq_b_, M * kQHeads);
                for (int t = 0; t < M; ++t) {
                    const int nctx_t = base_pos + t + 1;
                    const int32_t* sel_ptr = nullptr;
                    int nsel = nctx_t;
                    if (nctx_t > kIdxTopK) {
                        if (batch_topk) {
                            sel_ptr = d_sel_b_ + size_t(t) * kIdxTopK;
                            nsel = kIdxTopK;
                        } else {
                            float* sc = d_scores_;
                            if (batch_idx) sc = d_scores_b_ + size_t(t) * size_t(nctx_max);
                            else if (fast_attn && k8v4)
                                kvrot::idx_score_q8_fast(
                                    idx_layer_q(L.attn_idx),
                                    qi_b_ + size_t(t) * kIdxHeads * kIdxDim,
                                    iw_b_ + size_t(t) * kIdxHeads, d_scores_, nctx_t, 1,
                                    nctx_t);
                            else if (fast_attn)
                                fast::attn::idx_score_fast(
                                    ic, qi_b_ + size_t(t) * kIdxHeads * kIdxDim,
                                    iw_b_ + size_t(t) * kIdxHeads, d_scores_, nctx_t);
                            else
                                idx_score_kernel<<<nctx_t, 128>>>(
                                    ic, qi_b_ + size_t(t) * kIdxHeads * kIdxDim,
                                    iw_b_ + size_t(t) * kIdxHeads, d_scores_);
                            if (fast_attn && nctx_t >= 32768) {
                                fast::attn::idx_select_topk_fast(sc, nctx_t, kIdxTopK,
                                                                 d_sel_);
                            } else {
                                const size_t smem = size_t(256 + kIdxTopK) * sizeof(int32_t);
                                idx_select_topk_kernel<<<1, 256, smem>>>(sc, nctx_t,
                                                                         kIdxTopK, d_sel_);
                            }
                            sel_ptr = d_sel_;
                            nsel = kIdxTopK;
                        }
                    }
                    const int k8v4_splits = k8v4 ? kvrot::attn_splits_k8v4(nsel)
                                                 : kAttnSplits;
                    if (k8v4) {
                        kvrot::attn_split_k8v4_kernel<<<kQHeads * k8v4_splits, 32>>>(
                            kvq, sel_ptr, nsel,
                            aq_b_ + size_t(t) * kQHeads * kHeadDim, d_attn_part_,
                            k8v4_splits);
                    } else if (kv_fp16_) {
                        if (kv_ram_) {
                            const __half* hl_dev = reinterpret_cast<const __half*>(
                                kv_host_master_dev_ +
                                size_t(L.attn_idx) * kv_ram_layer_bytes);
                            const int32_t* tbl =
                                d_blk_tbl_ + size_t(L.attn_idx) * size_t(num_blocks_);
                            if (!batch_topk && kv_ram_prefetch_on_) {
                                if (sel_ptr) {
                                    if (kv_ram_prefetch_viable(nsel, nctx_t)) {
                                        M5_CUDA_CHECK(cudaMemcpyAsync(
                                            h_sel_pin_, d_sel_, size_t(nsel) * 4,
                                            cudaMemcpyDeviceToHost, 0));
                                        M5_CUDA_CHECK(cudaStreamSynchronize(0));
                                        kv_ram_prefetch_sel(L.attn_idx, h_sel_pin_, 1,
                                                            nsel, nctx_t, 0);
                                    }
                                } else {
                                    kv_ram_prefetch_contig(L.attn_idx, nctx_t, 0);
                                }
                            }
                            kv_ram_gather_half_kernel<<<nsel, 64, 0, 0>>>(
                                hl_dev, reinterpret_cast<const __half*>(kv_cache_), tbl,
                                kv_blk_shift_, kv_blk_mask_, sel_ptr, nsel, kv_stage_);
                            attn_split_kernel_half<<<kQHeads * kAttnSplits, 32>>>(
                                kv_stage_, nullptr, nsel,
                                aq_b_ + size_t(t) * kQHeads * kHeadDim, d_attn_part_,
                                kAttnSplits);
                        } else {
                            attn_split_kernel_half<<<kQHeads * kAttnSplits, 32>>>(
                                kvh, sel_ptr, nsel,
                                aq_b_ + size_t(t) * kQHeads * kHeadDim, d_attn_part_,
                                kAttnSplits);
                        }
                    } else {
                        attn_split_kernel<<<kQHeads * kAttnSplits, 32>>>(
                            kv, sel_ptr, nsel,
                            aq_b_ + size_t(t) * kQHeads * kHeadDim, d_attn_part_,
                            kAttnSplits);
                    }
                    attn_combine_kernel<<<kQHeads, 256>>>(
                        d_attn_part_, k8v4_splits,
                        attn_out_b_ + size_t(t) * kQHeads * kHeadDim);
                }
                if (k8v4) kvrot::fwht_rows(attn_out_b_, M * kQHeads);
                mark("attn_core");
                launch_gemv_batch(A.out.type, A.out.d, A.out.K, A.out.N, A.out.row_bytes,
                                  attn_out_b_, update_b_, M, false, nullptr, streams_b_,
                                  L.hc_attn.mix, L.hc_attn.write, kH);
                mark("attn_out");
            }
            mark("mixer");

            if (L.has_ffn) {
                wide_read_rms_batch_kernel<<<M, 256>>>(streams_b_, L.hc_ffn.read, L.ffn_norm,
                                                       M, kH, eps, x_ffn_b_);
                mark("ffn_read");
                if (L.is_moe) {
                    const GpuMoe& G = L.moe;
                    if (!pipelined_moe) {
                        wide_read_rms_batch_kernel<<<M, 256>>>(
                            streams_pre_b_, L.hc_moe_read, G.pre_exp_norm, M, kH, eps,
                            sc_vec_b_);
                        launch_gemv_batch(G.up_shexp.type, G.up_shexp.d, G.up_shexp.K,
                                          G.up_shexp.N, G.up_shexp.row_bytes, x_ffn_b_,
                                          shared_hid_b_, M, true, nullptr, nullptr, nullptr,
                                          nullptr, 0, true);
                        launch_gemv_batch(G.down_shexp.type, G.down_shexp.d, G.down_shexp.K,
                                          G.down_shexp.N, G.down_shexp.row_bytes,
                                          shared_hid_b_, shared_b_, M, false, nullptr, nullptr,
                                          nullptr, nullptr, 0, true);
                        {
                            GemvBatchPiece rp[2] = {
                                {G.gate_inp.d, G.gate_inp.K, G.gate_inp.N,
                                 G.gate_inp.row_bytes, glog_b_, G.gate_inp.type, sc_vec_b_},
                                {G.latent_down.d, G.latent_down.K, G.latent_down.N,
                                 G.latent_down.row_bytes, latent_in_b_, G.latent_down.type,
                                 sc_vec_b_},
                            };
                            launch_gemv_batch_pieces(rp, 2, M);
                        }
                        M5_CUDA_CHECK(cudaMemcpy(host_glog_b_.data(), glog_b_,
                                                 size_t(M) * kExperts * 4,
                                                 cudaMemcpyDeviceToHost));
                        M5_CUDA_CHECK(cudaMemcpy(host_latent_in_b_.data(), latent_in_b_,
                                                 size_t(M) * kLatent * 4,
                                                 cudaMemcpyDeviceToHost));
                    } else {
                        launch_gemv_batch(G.up_shexp.type, G.up_shexp.d, G.up_shexp.K,
                                          G.up_shexp.N, G.up_shexp.row_bytes, x_ffn_b_,
                                          shared_hid_b_, M, true, nullptr, nullptr, nullptr,
                                          nullptr, 0, true);
                        launch_gemv_batch(G.down_shexp.type, G.down_shexp.d, G.down_shexp.K,
                                          G.down_shexp.N, G.down_shexp.row_bytes,
                                          shared_hid_b_, shared_b_, M, false, nullptr, nullptr,
                                          nullptr, nullptr, 0, true);
                        const auto trs = clock::now();
                        M5_CUDA_CHECK(cudaEventSynchronize(ev_router_));
                        std::memcpy(host_glog_b_.data(), pin_glog_,
                                    size_t(M) * kExperts * 4);
                        std::memcpy(host_latent_in_b_.data(), pin_latent_,
                                    size_t(M) * kLatent * 4);
                        if (prof_active_)
                            prof_h_router_wait_ms_ +=
                                std::chrono::duration<double, std::milli>(clock::now() - trs).count();
                    }
                    mark("ffn_pre");
                    const auto ttkb = clock::now();
                    const float* bias = G.bias_host;
                    auto cmp = [](const std::pair<float, int>& a,
                                  const std::pair<float, int>& b) {
                        if (a.first != b.first) return a.first > b.first;
                        return a.second < b.second;
                    };
                    for (int t = 0; t < M; ++t) {
                        const float* gl = host_glog_b_.data() + size_t(t) * kExperts;
                        auto& rk = host_router_keys_;
                        for (int e = 0; e < kExperts; ++e) {
                            const float sig = 1.0f / (1.0f + std::exp(-gl[e]));
                            rk[size_t(e)] = {sig + bias[e], e};
                        }
                        std::partial_sort(rk.begin(), rk.begin() + kTopK, rk.end(), cmp);
                        float wsum = 0.f;
                        for (int k = 0; k < kTopK; ++k) {
                            const int e = rk[size_t(k)].second;
                            host_ids_b_[size_t(t) * kTopK + k] = e;
                            const float w = 1.0f / (1.0f + std::exp(-gl[e]));
                            host_wts_b_[size_t(t) * kTopK + k] = w;
                            wsum += w;
                        }
                        if (wsum < 6.103515625e-5f) wsum = 6.103515625e-5f;
                        for (int k = 0; k < kTopK; ++k)
                            host_wts_b_[size_t(t) * kTopK + k] =
                                host_wts_b_[size_t(t) * kTopK + k] / wsum * c.routed_scale;
                        if (collect_routes) {
                            const size_t tok_base =
                                size_t(t) * route_dim + size_t(il) * kExperts;
                            for (int k = 0; k < kTopK; ++k)
                                ++batch_route_delta_[tok_base +
                                                     size_t(host_ids_b_[size_t(t) * kTopK +
                                                                        k])];
                        }
                        tail_write_row(il, base_pos + t,
                                       host_ids_b_.data() + size_t(t) * kTopK);
                        if (promote_collect)
                            promote_collect_row(t, il,
                                                host_ids_b_.data() + size_t(t) * kTopK,
                                                kTopK);
                    }
                    if (prof_active_)
                        prof_h_topk_ms_ +=
                            std::chrono::duration<double, std::milli>(clock::now() - ttkb).count();
                    if (host_miss_ && cache_cap_ >= M * kTopK) {
                        moe_run_host_miss(il, ML, L, M, host_ids_b_.data(),
                                          host_wts_b_.data(), pin_latent_, latent_in_b_,
                                          latent_acc_b_, rstream);
                    } else if (cache_cap_ >= M * kTopK) {
                        ExpertAssignBatch ab{};
                        ab.up_row_bytes = G.up_exps.row_bytes;
                        ab.down_row_bytes = G.down_exps.row_bytes;
                        const int A = M * kTopK;
                        ab.n = A;
                        const uint64_t up_b = G.up_expert_bytes;
                        for (int t = 0; t < M; ++t) {
                            for (int k = 0; k < kTopK; ++k) {
                                const int a = t * kTopK + k;
                                const int e = host_ids_b_[size_t(a)];
                                const int slot = cache_lookup_or_load(il, e, L, ML);
                                uint8_t* up_ptr = slot_ptr(slot);
                                ab.up[a] = up_ptr;
                                ab.down[a] = up_ptr + up_b;
                                ab.tok[a] = int16_t(t);
                                ab.w[a] = host_wts_b_[size_t(a)];
                            }
                        }
                        if (fast_kernels_enabled()) {
                            if (q4t_enabled()) {
                                Q4TStreamScratch& sc = q4t_scratch(0);
                                q81::Q4TMoeScratch qs{};
                                qs.qx_up = sc.q8; qs.ds_up = sc.ds;
                                qs.qx_eup = sc.q8; qs.ds_eup = sc.ds; qs.masks = sc.masks;
                                q81::moe_hits_q4t(G.up_exps.type, G.down_exps.type,
                                                  G.up_exps.row_bytes,
                                                  G.down_exps.row_bytes, kLatent,
                                                  kExpertHidden, ab.up, ab.down, ab.tok,
                                                  ab.w, A, M, latent_in_b_, eup_assign_,
                                                  edown_assign_, qs, q4t_skip_enabled(), 0);
                            } else {
                                fast::moe_hits(G.up_exps.type, G.down_exps.type,
                                               G.up_exps.row_bytes, G.down_exps.row_bytes,
                                               kLatent, kExpertHidden, ab.up, ab.down,
                                               ab.tok, ab.w, A, M, latent_in_b_,
                                               eup_assign_, edown_assign_, 0, 0, 0,
                                               pool_coltile_, d_ct_masks_, d_ct_cmasks_);
                            }
                        } else {
                            launch_moe_up_assign(G.up_exps.type, ab, A, latent_in_b_,
                                                 eup_assign_);
                            launch_moe_down_assign(G.down_exps.type, ab, A, eup_assign_,
                                                   edown_assign_);
                        }
                        moe_scatter_kernel<<<(M * kLatent + 255) / 256, 256>>>(
                            edown_assign_, latent_acc_b_, M);
                    } else {
                        std::fill(host_latent_acc_b_.begin(),
                                  host_latent_acc_b_.begin() + size_t(M) * kLatent, 0.f);
                        for (int t = 0; t < M; ++t) {
                            for (int k = 0; k < kTopK; ++k) {
                                const int a = t * kTopK + k;
                                const int e = host_ids_b_[size_t(a)];
                                matvec_ref(ML.moe.up_exps.type,
                                           ML.moe.up_exps.data +
                                               uint64_t(e) * ML.moe.up_exps.expert_stride(),
                                           kLatent, kExpertHidden,
                                           host_latent_in_b_.data() + size_t(t) * kLatent,
                                           host_eup_.data());
                                clamp_relu2_host(host_eup_.data(), kExpertHidden);
                                matvec_ref(ML.moe.down_exps.type,
                                           ML.moe.down_exps.data +
                                               uint64_t(e) * ML.moe.down_exps.expert_stride(),
                                           kExpertHidden, kLatent, host_eup_.data(),
                                           host_edown_.data());
                                const float w = host_wts_b_[size_t(a)];
                                float* acc = host_latent_acc_b_.data() + size_t(t) * kLatent;
                                for (int i = 0; i < kLatent; ++i) acc[i] += w * host_edown_[i];
                            }
                        }
                        M5_CUDA_CHECK(cudaMemcpy(latent_acc_b_, host_latent_acc_b_.data(),
                                                 size_t(M) * kLatent * 4,
                                                 cudaMemcpyHostToDevice));
                    }
                    mark("experts");
                    if (async_routed) {
                        M5_CUDA_CHECK(cudaEventRecord(ev_routed_, moe_stream_));
                        M5_CUDA_CHECK(cudaStreamWaitEvent(0, ev_routed_, 0));
                    }
                    rmsnorm_batch_kernel<<<M, 256>>>(latent_acc_b_, G.routed_norm, M, kLatent,
                                                     eps, latent_acc_b_);
                    launch_gemv_batch(G.latent_up.type, G.latent_up.d, G.latent_up.K,
                                      G.latent_up.N, G.latent_up.row_bytes, latent_acc_b_,
                                      routed_b_, M, false, shared_b_, streams_b_,
                                      L.hc_ffn.mix, L.hc_ffn.write, kH);
                    mark("routed");
                } else {
                    const GpuDense& D = L.dense;
                    launch_gemv_batch(D.up.type, D.up.d, D.up.K, D.up.N, D.up.row_bytes,
                                      x_ffn_b_, dense_hid_b_, M, true, nullptr, nullptr,
                                      nullptr, nullptr, 0, true);
                    launch_gemv_batch(D.down.type, D.down.d, D.down.K, D.down.N,
                                      D.down.row_bytes, dense_hid_b_, update_b_, M, false,
                                      nullptr, streams_b_, L.hc_ffn.mix, L.hc_ffn.write, kH);
                    mark("dense_ffn");
                }
                mark("wide_write");
            }
            if (moe_stream_) M5_CUDA_CHECK(cudaEventRecord(ev_streams_ready_, 0));
        }

        // Final readout + output head for all M tokens.
        const auto t_head0 = clock::now();
        wide_read_rms_batch_kernel<<<M, 256>>>(streams_b_, hc_head_read_, output_norm_, M, kH,
                                               eps, hnorm_b_);
        last_hidden_rows_ = M;
        last_hidden_is_batch_ = true;
        if (speculative && !all_logits &&
            (output_q4t_ ? true
                         : (fast_kernels_enabled() && fast_head_enabled() &&
                            (output_.head_soa || output_.type == T_Q4_K)))) {
            if (output_q4t_) {
                Q4TStreamScratch& sc = q4t_scratch(0);
                q81::head_argmax_q4t(output_.d, output_.K, output_.N, hnorm_b_, M, sc.q8,
                                     sc.ds, d_argmax_, 0);
            } else if (output_.head_soa)
                fast::head_argmax_soa(output_.d, output_.K, output_.N, hnorm_b_, M,
                                      d_argmax_);
            else
                fast::head_argmax(output_.type, output_.d, output_.K, output_.N,
                                  output_.row_bytes, hnorm_b_, M, d_argmax_);
            mark("head");
            last_batch_m_ = M;
            last_batch_base_ = base_pos;
            M5_CUDA_CHECK(cudaMemcpy(host_argmax_b_.data(), d_argmax_, size_t(M) * 4,
                                     cudaMemcpyDeviceToHost));
            batch_argmax_.assign(host_argmax_b_.begin(), host_argmax_b_.begin() + M);
            if (collect_routes) batch_route_delta_valid_ = true;
            if (promote_collect) promote_batch_delta_valid_ = true;
        } else {
            if (output_q4t_) {
                Q4TStreamScratch& sc = q4t_scratch(0);
                q81::q4k_soa_logits_q4t(output_.d, output_.K, output_.N, hnorm_b_, M,
                                         logits_b_, sc.q8, sc.ds, 0);
            } else if (output_.head_soa)
                fast::q4k_soa_logits(output_.d, output_.K, output_.N, hnorm_b_, M, logits_b_);
            else
                launch_gemv_batch(output_.type, output_.d, output_.K, output_.N,
                                  output_.row_bytes, hnorm_b_, logits_b_, M, false, nullptr,
                                  nullptr, nullptr, nullptr, 0, true);
            mark("head");
            last_batch_m_ = M;
            last_batch_base_ = base_pos;
            if (all_logits) {
                all_logits->resize(size_t(M) * size_t(c.vocab));
                M5_CUDA_CHECK(cudaMemcpy(all_logits->data(), logits_b_,
                                         size_t(M) * size_t(c.vocab) * sizeof(float),
                                         cudaMemcpyDeviceToHost));
            }
            if (speculative) {
                argmax_rows_kernel<<<M, 256>>>(logits_b_, c.vocab, d_argmax_);
                M5_CUDA_CHECK(cudaMemcpy(host_argmax_b_.data(), d_argmax_, size_t(M) * 4,
                                         cudaMemcpyDeviceToHost));
                batch_argmax_.assign(host_argmax_b_.begin(), host_argmax_b_.begin() + M);
            } else {
                if (last_logits) {
                    last_logits->resize(size_t(c.vocab));
                    M5_CUDA_CHECK(cudaMemcpy(last_logits->data(),
                                             logits_b_ + size_t(M - 1) * size_t(c.vocab),
                                             size_t(c.vocab) * 4, cudaMemcpyDeviceToHost));
                }
                pos_ = base_pos + M;
                if (collect_routes) {
                    for (int t = 0; t < M; ++t) {
                        const uint32_t* d =
                            batch_route_delta_.data() + size_t(t) * route_dim;
                        for (size_t i = 0; i < route_dim; ++i)
                            if (d[i]) route_counts_[i] += uint64_t(d[i]);
                    }
                }
                if (promote_collect) {
                    promote_batch_delta_valid_ = true;
                    promote_apply_batch_rows(M);
                }
                note_committed_tokens(M);
            }
            if (speculative && collect_routes) batch_route_delta_valid_ = true;
            if (speculative && promote_collect) promote_batch_delta_valid_ = true;
        }
        mark("end");
        const double wall_ms =
            std::chrono::duration<double>(clock::now() - t_all0).count() * 1e3;
        if (prof_active_ && prof_n_ > 1) {
            cudaDeviceSynchronize();
            std::map<std::string, double> sums;
            double total_gpu = 0;
            for (int i = 1; i < prof_n_; ++i) {
                float ms = 0;
                cudaEventElapsedTime(&ms, prof_ev_[size_t(i - 1)], prof_ev_[size_t(i)]);
                sums[prof_tag_[size_t(i)]] += ms;
                total_gpu += ms;
            }
            const double h_extra[5] = {prof_h_router_wait_ms_, prof_h_topk_ms_,
                                       prof_h_moe_prep_ms_, prof_h_moe_cpu_ms_,
                                       prof_h_moe_post_ms_};
            const char* h_names[5] = {"H_router_wait", "H_topk", "H_moe_prep",
                                      "H_moe_cpu", "H_moe_post"};
            if (prof_summary_mode_) {
                ++prof_calls_;
                prof_sum_gpu_ms_ += total_gpu;
                for (const auto& kv : sums) prof_sum_ms_[kv.first] += kv.second;
                for (int hi = 0; hi < 5; ++hi) prof_sum_ms_[h_names[hi]] += h_extra[hi];
                prof_sum_ms_["H_moe_layers"] += double(prof_h_moe_layers_);
                prof_sum_ms_["host_expert_wall"] +=
                    (timings_.expert_cpu_s - prof_cpu_expert_start) * 1e3;
            } else {
                std::printf("PROFILE_BATCH base_pos=%d M=%d wall_ms=%.3f host_expert_ms=%.3f "
                            "gpu_total_ms=%.3f",
                            base_pos, M, wall_ms,
                            (timings_.expert_cpu_s - prof_cpu_expert_start) * 1e3, total_gpu);
                for (const auto& kv : sums)
                    std::printf(" %s=%.3f", kv.first.c_str(), kv.second);
                for (int hi = 0; hi < 5; ++hi)
                    std::printf(" %s=%.3f", h_names[hi], h_extra[hi]);
                std::printf(" H_moe_layers=%ld", prof_h_moe_layers_);
                std::printf("\n");
                std::fflush(stdout);
            }
        }
        timings_.head_s += std::chrono::duration<double>(clock::now() - t_head0).count();
        timings_.total_s += std::chrono::duration<double>(clock::now() - t_all0).count();
        M5_CUDA_CHECK(cudaGetLastError());
    }

    void score_hidden_nll(const float* hidden_rows, int n_rows, const uint32_t* targets,
                          double* nll_out) {
        if (n_rows <= 0) return;
        if (!d_nll_tgt_) {
            d_nll_tgt_ = alloc_i32(kMaxBatch);
            d_nll_part_ = alloc_dev<double>(size_t(kMaxBatch) * kNllParts * 2);
            d_nll_res_ = alloc_dev<double>(kMaxBatch);
        }
        const int V = model_->cfg.vocab;
        for (int off = 0; off < n_rows; off += kMaxBatch) {
            const int m = std::min(kMaxBatch, n_rows - off);
            M5_CUDA_CHECK(cudaMemcpy(hnorm_b_, hidden_rows + size_t(off) * kH,
                                     size_t(m) * kH * 4, cudaMemcpyHostToDevice));
            M5_CUDA_CHECK(cudaMemcpy(d_nll_tgt_, targets + off, size_t(m) * 4,
                                     cudaMemcpyHostToDevice));
            if (output_q4t_) {
                Q4TStreamScratch& sc = q4t_scratch(0);
                q81::q4k_soa_logits_q4t(output_.d, output_.K, output_.N, hnorm_b_, m,
                                         logits_b_, sc.q8, sc.ds, 0);
            } else if (output_.head_soa)
                fast::q4k_soa_logits(output_.d, output_.K, output_.N, hnorm_b_, m, logits_b_);
            else
                launch_gemv_batch(output_.type, output_.d, output_.K, output_.N,
                                  output_.row_bytes, hnorm_b_, logits_b_, m, false, nullptr,
                                  nullptr, nullptr, nullptr, 0, true);
            dim3 grid(m, kNllParts);
            nll_partial_kernel<<<grid, 256>>>(logits_b_, V, d_nll_part_);
            nll_merge_kernel<<<1, 32>>>(d_nll_part_, m, kNllParts, logits_b_, V,
                                        d_nll_tgt_, d_nll_res_);
            M5_CUDA_CHECK(cudaMemcpy(nll_out + off, d_nll_res_, size_t(m) * sizeof(double),
                                     cudaMemcpyDeviceToHost));
        }
        M5_CUDA_CHECK(cudaGetLastError());
    }

    void commit_speculative(int accepted) {
        if (last_batch_m_ <= 0) return;
        if (accepted < 0) accepted = 0;
        if (accepted > last_batch_m_) accepted = last_batch_m_;
        if (accepted < last_batch_m_) {
            if (!gdp_ckpt_) throw std::runtime_error("commit_speculative: no checkpoints");
            for (int gi = 0; gi < ng_; ++gi) {
                M5_CUDA_CHECK(cudaMemcpyAsync(state_layer(gi), state_ckpt(gi, accepted),
                                              state_floats() * 4,
                                              cudaMemcpyDeviceToDevice));
                M5_CUDA_CHECK(cudaMemcpyAsync(hist_layer(gi), hist_ckpt(gi, accepted),
                                              hist_floats() * 4,
                                              cudaMemcpyDeviceToDevice));
            }
        }
        if (!route_counts_.empty() && batch_route_delta_valid_) {
            const size_t route_dim = route_counts_.size();
            if (accepted > 0 &&
                batch_route_delta_.size() >= size_t(accepted) * route_dim) {
                for (int t = 0; t < accepted; ++t) {
                    const uint32_t* d =
                        batch_route_delta_.data() + size_t(t) * route_dim;
                    for (size_t i = 0; i < route_dim; ++i)
                        if (d[i]) route_counts_[i] += uint64_t(d[i]);
                }
            }
            batch_route_delta_valid_ = false;
        }
        promote_apply_batch_rows(accepted);
        note_committed_tokens(accepted);
        pos_ = last_batch_base_ + accepted;
        last_batch_m_ = 0;
    }
};

M5Gpu::M5Gpu() : impl_(new Impl) {}
M5Gpu::~M5Gpu() = default;

bool M5Gpu::init(const M5Model* model, const M5GpuOptions& opts, std::string& err) {
    return impl_->init(model, opts, err);
}
void M5Gpu::reset(bool skip_kv_zero) { impl_->reset(skip_kv_zero); }
void M5Gpu::get_promote_hits(std::vector<uint32_t>& out) const {
    if (impl_->promote_hits_.empty()) out.clear();
    else out = impl_->promote_hits_;
}
void M5Gpu::set_promote_hits(const std::vector<uint32_t>& hits) {
    if (!impl_->promote_hits_.empty() && hits.size() == impl_->promote_hits_.size())
        impl_->promote_hits_ = hits;
}
void M5Gpu::reset_promote_hits() { impl_->reset_promote_hits_impl(); }
double M5Gpu::promote_end_turn() {
    if (!impl_->promote_enabled_) return 0.0;
    return impl_->promote_run(impl_->promote_turn_swaps_, impl_->promote_turn_margin_, 1,
                              true, "turn");
}
long M5Gpu::promote_swaps() const { return impl_->promote_swaps_total_; }
bool M5Gpu::promote_enabled() const { return impl_->promote_enabled_; }
void M5Gpu::forward_token(uint32_t token_id, std::vector<float>& logits, bool need_logits,
                          const float* embed_row_f32) {
    impl_->forward_token(token_id, logits, need_logits, embed_row_f32);
}
void M5Gpu::forward_batch(const std::vector<uint32_t>& tokens,
                          std::vector<float>* last_logits, bool speculative,
                          const std::vector<M5MmSpan>& mm_spans) {
    impl_->forward_batch(tokens.data(), int(tokens.size()), last_logits, speculative,
                         nullptr, mm_spans.empty() ? nullptr : &mm_spans);
}
void M5Gpu::forward_batch_rows(const std::vector<uint32_t>& tokens, bool speculative,
                               std::vector<float>& all_logits,
                               const std::vector<M5MmSpan>& mm_spans) {
    impl_->forward_batch(tokens.data(), int(tokens.size()), nullptr, speculative,
                         &all_logits, mm_spans.empty() ? nullptr : &mm_spans);
}
size_t M5Gpu::gdp_state_bytes() const {
    return size_t(impl_->ng_) * kNG * kVD * kKD * sizeof(float);
}
size_t M5Gpu::conv_state_bytes() const {
    return size_t(impl_->ng_) * 3 * kConvCh * sizeof(float);
}
size_t M5Gpu::kv_state_bytes() const {
    return size_t(impl_->na_) * size_t(impl_->max_ctx_) * size_t(impl_->kv_row_bytes_);
}
size_t M5Gpu::idx_state_bytes() const {
    return size_t(impl_->na_) * size_t(impl_->max_ctx_) * size_t(impl_->idx_row_bytes_);
}
void M5Gpu::export_full_state(void* h_gdp, void* h_conv, void* h_kv, void* h_idx,
                              int nctx) {
    if (h_gdp)
        M5_CUDA_CHECK(cudaMemcpy(h_gdp, impl_->gdp_state_, gdp_state_bytes(),
                                 cudaMemcpyDeviceToHost));
    if (h_conv)
        M5_CUDA_CHECK(cudaMemcpy(h_conv, impl_->conv_hist_, conv_state_bytes(),
                                 cudaMemcpyDeviceToHost));
    int len = nctx <= 0 ? impl_->max_ctx_ : std::min(nctx, impl_->max_ctx_);
    if (impl_->na_ <= 0 || len <= 0) return;
    std::string err;
    if (h_kv) {
        if (impl_->kv_ram_) {
            // Host master is authoritative; GPU mapped writes must be complete.
            M5_CUDA_CHECK(cudaDeviceSynchronize());
            if (static_cast<const void*>(impl_->kv_host_master_) != h_kv) {
                const size_t row = size_t(impl_->kv_row_bytes_);
                const size_t stride = impl_->kv_host_layer_stride();
                for (int ai = 0; ai < impl_->na_; ++ai) {
                    std::memcpy(static_cast<uint8_t*>(h_kv) + size_t(ai) * stride,
                                impl_->kv_host_master_ + size_t(ai) * stride,
                                size_t(len) * row);
                }
            }
        } else if (!impl_->kv_vmm_->copy_out_layers(h_kv, impl_->kv_host_layer_stride(),
                                                    len, err)) {
            throw std::runtime_error(err);
        }
    }
    if (h_idx) {
        if (!impl_->idx_vmm_->copy_out_layers(h_idx, impl_->idx_host_layer_stride(),
                                             len, err))
            throw std::runtime_error(err);
    }
}
void M5Gpu::export_recurrent_state(void* h_gdp, void* h_conv) const {
    if (h_gdp)
        M5_CUDA_CHECK(cudaMemcpy(h_gdp, impl_->gdp_state_, gdp_state_bytes(),
                                 cudaMemcpyDeviceToHost));
    if (h_conv)
        M5_CUDA_CHECK(cudaMemcpy(h_conv, impl_->conv_hist_, conv_state_bytes(),
                                 cudaMemcpyDeviceToHost));
}
void M5Gpu::import_recurrent_state(const void* h_gdp, const void* h_conv, int pos) {
    if (pos < 0 || pos > impl_->max_ctx_)
        throw std::runtime_error("M5Gpu: import_recurrent_state position out of range");
    if (h_gdp)
        M5_CUDA_CHECK(cudaMemcpy(impl_->gdp_state_, h_gdp, gdp_state_bytes(),
                                 cudaMemcpyHostToDevice));
    else
        M5_CUDA_CHECK(cudaMemset(impl_->gdp_state_, 0, gdp_state_bytes()));
    if (h_conv)
        M5_CUDA_CHECK(cudaMemcpy(impl_->conv_hist_, h_conv, conv_state_bytes(),
                                 cudaMemcpyHostToDevice));
    else
        M5_CUDA_CHECK(cudaMemset(impl_->conv_hist_, 0, conv_state_bytes()));
    impl_->pos_ = pos;
    impl_->last_hidden_rows_ = 0;
    impl_->last_hidden_is_batch_ = false;
    impl_->last_batch_m_ = 0;
}
void M5Gpu::get_route_counts(std::vector<uint64_t>& out) const {
    out = impl_->route_counts_;
}
void M5Gpu::get_tail_route_counts_range(int from_pos, int to_pos,
                                        std::vector<uint64_t>& out,
                                        int* tail_tokens) const {
    impl_->get_tail_route_counts_range_impl(from_pos, to_pos, out, tail_tokens);
}
void M5Gpu::set_tail_route_counts(const uint64_t* counts, size_t n) {
    impl_->set_tail_route_counts_impl(counts, n);
}
void M5Gpu::set_recent_route_counts(const uint64_t* counts, size_t n) {
    impl_->set_recent_route_counts_impl(counts, n);
}
int M5Gpu::cache_cap() const { return impl_->cache_cap_; }
double M5Gpu::mean_layer_slot_bytes() const {
    double sum = 0.0;
    int n = 0;
    for (size_t l = 0; l < impl_->layers_.size(); ++l) {
        if (!impl_->layers_[l].is_moe) continue;
        if (l >= impl_->layer_slot_bytes_.size()) continue;
        sum += double(impl_->layer_slot_bytes_[l]);
        ++n;
    }
    return n > 0 ? sum / double(n) : 0.0;
}
int M5Gpu::hot_slots() const { return impl_->cache_hot_slots_; }
int M5Gpu::selected_hot_domain() const { return impl_->selected_hot_domain_; }
double M5Gpu::selected_hot_cos() const { return impl_->selected_hot_cos_; }
const char* M5Gpu::selected_hot_domain_name() const {
    const int d = impl_->selected_hot_domain_;
    if (d >= 0 && d < kHotDomainCount) return kHotDomains[d].name;
    return "none";
}
double M5Gpu::cache_hit_rate() const {
    const uint64_t acc = impl_->cache_hits_ + impl_->cache_misses_;
    return acc ? double(impl_->cache_hits_) / double(acc) : 0.0;
}
size_t M5Gpu::expert_cache_bytes() const {
    return impl_->pool_total_bytes_;
}
int M5Gpu::total_experts() const {
    int moe_layers = 0;
    for (const auto& L : impl_->layers_)
        if (L.is_moe) ++moe_layers;
    return moe_layers * kExperts;
}
bool M5Gpu::selected_general_blend() const {
    return impl_->selected_general_blend_;
}
int M5Gpu::n_attn_layers() const { return impl_->na_; }
int M5Gpu::kv_row_bytes() const { return impl_->kv_row_bytes_; }
int M5Gpu::idx_row_bytes() const { return impl_->idx_row_bytes_; }
void M5Gpu::export_kv_compact(void* h_kv, void* h_idx, int nctx,
                              size_t kv_layer_stride, size_t idx_layer_stride) {
    impl_->export_kv_compact_impl(h_kv, h_idx, nctx, kv_layer_stride, idx_layer_stride);
}
void M5Gpu::import_kv_compact(const void* h_kv, const void* h_idx, int nctx,
                              size_t kv_src_layer_stride,
                              size_t idx_src_layer_stride) {
    impl_->import_kv_compact_impl(h_kv, h_idx, nctx, kv_src_layer_stride,
                                  idx_src_layer_stride);
}
const std::vector<int32_t>& M5Gpu::batch_argmax() const { return impl_->batch_argmax_; }
int M5Gpu::last_argmax() const { return impl_->last_argmax_; }
void M5Gpu::commit_speculative(int accepted) { impl_->commit_speculative(accepted); }
void M5Gpu::set_host_miss(bool on) {
    const bool nv = on && impl_->host_avx512_;
    if (nv && !impl_->host_miss_) {
        impl_->promote_tokens_ = 0;
        impl_->promote_fwds_ = 0;
        impl_->promote_fwd_since_eval_ = 0;
        impl_->promote_decode_used_ = 0;
        impl_->promote_batch_delta_valid_ = false;
        impl_->promote_turn_hits0_ = impl_->cache_hits_;
        impl_->promote_turn_miss0_ = impl_->cache_misses_;
    }
    impl_->host_miss_ = nv;
}
void M5Gpu::set_admit_misses(bool on) { impl_->admit_misses_ = on; }
int M5Gpu::position() const { return impl_->pos_; }
void M5Gpu::set_position(int p) { impl_->pos_ = p; }
const M5GpuTimings& M5Gpu::timings() const { return impl_->timings_; }
void M5Gpu::reset_timings() { impl_->timings_ = M5GpuTimings{}; }
int M5Gpu::last_hidden_rows() const { return impl_->last_hidden_rows_; }
bool M5Gpu::kv_is_fp16() const { return impl_->kv_fp16_; }
int M5Gpu::kv_mode() const { return impl_->kv_mode_; }
void M5Gpu::get_hidden(std::vector<float>& rows) const { impl_->get_hidden_rows(rows); }
double M5Gpu::prepare_decode_cache(bool reuse_if_same, bool host_miss_decode) {
    return impl_->prepare_decode_cache(reuse_if_same, host_miss_decode);
}
void M5Gpu::set_route_counts(const uint64_t* counts, size_t n) {
    impl_->set_route_counts_impl(counts, n);
}
void M5Gpu::score_hidden_nll(const float* hidden_rows, int n_rows,
                             const uint32_t* targets, double* nll_out) {
    impl_->score_hidden_nll(hidden_rows, n_rows, targets, nll_out);
}
void M5Gpu::import_state_from_device(const float* d_gdp_state, const float* d_conv_hist,
                                     const void* d_kv_cache, const float* d_idx_cache,
                                     int pos) {
    impl_->import_state_from_device(d_gdp_state, d_conv_hist, d_kv_cache, d_idx_cache, pos);
}
void M5Gpu::import_state_from_host(const void* h_gdp_state, const void* h_conv_hist,
                                   const void* h_kv_cache, const void* h_idx_cache, int pos) {
    impl_->import_state_from_host(h_gdp_state, h_conv_hist, h_kv_cache, h_idx_cache, pos);
}
void M5Gpu::import_state_from_host_active(const void* h_gdp_state,
                                          const void* h_conv_hist,
                                          const void* h_kv_cache,
                                          const void* h_idx_cache, int pos) {
    impl_->import_state_from_host_active(h_gdp_state, h_conv_hist, h_kv_cache, h_idx_cache,
                                         pos);
}
void M5Gpu::import_state_from_prefill_device(const float* d_gdp_state,
                                             const float* d_conv_hist,
                                             const void* d_kv_fp16_layer0,
                                             size_t kv_layer_stride_bytes,
                                             const float* d_idx_fp32_layer0,
                                             size_t idx_layer_stride_bytes, int pos) {
    impl_->import_state_from_prefill_device(d_gdp_state, d_conv_hist, d_kv_fp16_layer0,
                                            kv_layer_stride_bytes, d_idx_fp32_layer0,
                                            idx_layer_stride_bytes, pos);
}
uint8_t* M5Gpu::pool_data() const { return impl_->pool_; }
size_t M5Gpu::pool_bytes() const {
    return (impl_->pool_ && impl_->cache_cap_ > 0) ? impl_->pool_total_bytes_ : 0;
}
size_t M5Gpu::pool_reserve_bytes() const {
    return Impl::pool_reserve_for(impl_->pool_total_bytes_);
}
void M5Gpu::invalidate_pool_prefix(size_t bytes) { impl_->invalidate_pool_prefix(bytes); }
int M5Gpu::collect_pool_experts(uint64_t min_off,
                                std::vector<std::vector<const uint8_t*>>& up,
                                std::vector<std::vector<const uint8_t*>>& dn) const {
    return impl_->collect_pool_experts(min_off, up, dn);
}
void M5Gpu::set_host_expert_src(const std::vector<M5HostExpertLayer>& src) {
    Impl& I = *impl_;
    I.host_src_ = src;
    I.host_src_ok_ = !src.empty();
    const char* fc = std::getenv("M5_HOT_FAST_COPY");
    I.hot_fast_copy_ = !(fc && (std::strcmp(fc, "0") == 0 || std::strcmp(fc, "off") == 0));
    if (I.host_src_ok_ && I.hot_fast_copy_) {
        size_t need = I.slot_bytes_;
        for (const auto& L : I.layers_)
            if (L.is_moe)
                need = std::max(need, size_t(L.moe.up_expert_bytes + L.moe.down_expert_bytes));
        need = (need + 255) & ~size_t(255);
        if (need > 0 && need > I.hot_stage_cap_) {
            for (int b = 0; b < 2; ++b) {
                if (I.hot_stage_dev_[b]) { cudaFree(I.hot_stage_dev_[b]); I.hot_stage_dev_[b] = nullptr; }
                void* p = nullptr;
                if (cudaMalloc(&p, need) == cudaSuccess)
                    I.hot_stage_dev_[b] = reinterpret_cast<uint8_t*>(p);
                else
                    cudaGetLastError();
                if (!I.hot_copy_ev_[b])
                    cudaEventCreateWithFlags(&I.hot_copy_ev_[b], cudaEventDisableTiming);
                if (!I.hot_repack_ev_[b])
                    cudaEventCreateWithFlags(&I.hot_repack_ev_[b], cudaEventDisableTiming);
            }
            I.hot_stage_cap_ = (I.hot_stage_dev_[0] && I.hot_stage_dev_[1]) ? need : 0;
        }
    }
}
uint8_t* M5Gpu::loan_pool_scratch(size_t bytes, std::string& err) {
    return impl_->loan_pool_scratch(bytes, err);
}
void M5Gpu::unpin_pool() { impl_->unpin_pool(); }
void M5Gpu::ensure_state_capacity(int tokens, bool reload_hot) {
    std::string err;
    if (!impl_->ensure_kv_mapped(tokens, err, reload_hot) && !err.empty())
        throw std::runtime_error(err);
}
std::string M5Gpu::stats() const {
    char buf[256];
    const unsigned long long acc = impl_->cache_hits_ + impl_->cache_misses_;
    const size_t eff_slot = impl_->cache_cap_ > 0
                                ? impl_->pool_total_bytes_ / size_t(impl_->cache_cap_)
                                : 0;
    std::snprintf(buf, sizeof(buf),
                  "cache_slots=%d hot_slots=%d slot_bytes=%zu cache_mb=%.1f hits=%llu misses=%llu hit_rate=%.4f promote=%d promote_swaps=%ld kv_ram=%d kv_fetch=%llu kv_hit=%llu",
                  impl_->cache_cap_, impl_->cache_hot_slots_, eff_slot,
                  double(impl_->pool_total_bytes_) / 1e6,
                  (unsigned long long)impl_->cache_hits_,
                  (unsigned long long)impl_->cache_misses_,
                  acc ? double(impl_->cache_hits_) / double(acc) : 0.0,
                  int(impl_->promote_enabled_), impl_->promote_swaps_total_,
                  int(impl_->kv_ram_),
                  (unsigned long long)impl_->kv_ram_fetch_,
                  (unsigned long long)impl_->kv_ram_hit_);
    return std::string(buf);
}

// ---------------------------------------------------------------------------
// Component self-tests
// ---------------------------------------------------------------------------

namespace {

struct SelftestResult {
    int failures = 0;
    std::string text;
    char buf[512];
    void line(const char* fmt, ...) {
        va_list ap;
        va_start(ap, fmt);
        std::vsnprintf(buf, sizeof(buf), fmt, ap);
        va_end(ap);
        text += buf;
        text += "\n";
    }
};

std::vector<float> make_test_vec(int n, float seed) {
    std::vector<float> v(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        v[size_t(i)] = std::sin(double(i) * 0.137 + double(seed)) * 0.7f +
                       std::cos(double(i) * 0.319 - double(seed)) * 0.3f;
    }
    return v;
}

int selftest_dequant(const M5Model& model, SelftestResult& R) {
    const uint32_t types[] = {T_Q8_0, T_Q4_K, T_IQ2_XXS, T_IQ2_XS, T_IQ2_S,
                              T_IQ3_XXS, T_IQ3_S, T_IQ4_XS};
    int fails = 0;
    for (uint32_t t : types) {
        const q4::GgufTensorRef* found = nullptr;
        for (const auto& r : model.file.tensors()) {
            if (r.type == t && r.row_bytes > 0 && r.ne1() >= 1) {
                found = &r;
                break;
            }
        }
        if (!found) {
            R.line("dequant type %u: SKIP (no tensor)", t);
            continue;
        }
        const int be = type_block_elems(t);
        const int bb = type_block_bytes(t);
        int64_t K = std::min<int64_t>(found->ne0(), 1024);
        K = (K / be) * be;
        if (K <= 0) {
            R.line("dequant type %u: SKIP (K small)", t);
            continue;
        }
        const int64_t row = std::min<int64_t>(found->ne1() - 1, 1);
        const uint8_t* src_host = found->data + uint64_t(row) * found->row_bytes;
        const size_t nbytes = size_t(K / be) * size_t(bb);
        std::vector<float> ref(static_cast<size_t>(K));
        dequant_row(t, src_host, K, ref.data());
        uint8_t* d_src = nullptr;
        float* d_dst = nullptr;
        M5_CUDA_CHECK(cudaMalloc(&d_src, nbytes));
        M5_CUDA_CHECK(cudaMalloc(&d_dst, size_t(K) * 4));
        M5_CUDA_CHECK(cudaMemcpy(d_src, src_host, nbytes, cudaMemcpyHostToDevice));
        const int nblocks = int(K / be);
        switch (t) {
            case T_Q8_0: cu::quant_dequant_kernel<T_Q8_0><<<nblocks, 32>>>(d_src, d_dst); break;
            case T_Q4_K: cu::quant_dequant_kernel<T_Q4_K><<<nblocks, 32>>>(d_src, d_dst); break;
            case T_IQ2_XXS: cu::quant_dequant_kernel<T_IQ2_XXS><<<nblocks, 32>>>(d_src, d_dst); break;
            case T_IQ2_XS: cu::quant_dequant_kernel<T_IQ2_XS><<<nblocks, 32>>>(d_src, d_dst); break;
            case T_IQ2_S: cu::quant_dequant_kernel<T_IQ2_S><<<nblocks, 32>>>(d_src, d_dst); break;
            case T_IQ3_XXS: cu::quant_dequant_kernel<T_IQ3_XXS><<<nblocks, 32>>>(d_src, d_dst); break;
            case T_IQ3_S: cu::quant_dequant_kernel<T_IQ3_S><<<nblocks, 32>>>(d_src, d_dst); break;
            case T_IQ4_XS: cu::quant_dequant_kernel<T_IQ4_XS><<<nblocks, 32>>>(d_src, d_dst); break;
            default: break;
        }
        std::vector<float> got(static_cast<size_t>(K));
        M5_CUDA_CHECK(cudaMemcpy(got.data(), d_dst, size_t(K) * 4, cudaMemcpyDeviceToHost));
        M5_CUDA_CHECK(cudaGetLastError());
        double maxabs = 0.0, maxref = 0.0, maxrel = 0.0;
        for (int64_t i = 0; i < K; ++i) {
            const double d = std::fabs(double(got[size_t(i)]) - double(ref[size_t(i)]));
            maxabs = std::max(maxabs, d);
            maxref = std::max(maxref, std::fabs(double(ref[size_t(i)])));
            maxrel = std::max(maxrel, d / std::max(1e-6, std::fabs(double(ref[size_t(i)]))));
        }
        const bool ok = maxabs <= 1e-6 * std::max(1.0, maxref) + 1e-8;
        if (!ok) ++fails;
        R.line("dequant type=%2u (%s) K=%lld row=%lld %s max_abs=%.3e max_rel=%.3e max_ref=%.3e",
               t, found->name.c_str(), (long long)K, (long long)row, ok ? "OK" : "FAIL",
               maxabs, maxrel, maxref);
        cudaFree(d_src);
        cudaFree(d_dst);
    }
    return fails;
}

int selftest_gemv(const M5Model& model, SelftestResult& R) {
    int fails = 0;
    std::map<std::tuple<uint32_t, int64_t, int64_t>, const q4::GgufTensorRef*> combos;
    for (const auto& r : model.file.tensors()) {
        if (r.name == "token_embd.weight") continue;
        if (r.dims.size() < 2) continue;
        if (r.ne0() <= 0 || r.ne1() <= 0) continue;
        const auto key = std::make_tuple(r.type, r.ne0(), r.ne1());
        if (combos.find(key) == combos.end()) combos[key] = &r;
    }
    int ntested = 0;
    for (const auto& kv : combos) {
        const uint32_t type = std::get<0>(kv.first);
        const int64_t K = std::get<1>(kv.first);
        const int64_t N = std::get<2>(kv.first);
        const q4::GgufTensorRef& r = *kv.second;
        try {
            std::vector<float> x = make_test_vec(int(K), 0.41f + float(ntested) * 0.07f);
            const int nrows = int(std::min<int64_t>(N, 8));
            std::vector<int64_t> rows(static_cast<size_t>(nrows));
            for (int i = 0; i < nrows; ++i) rows[size_t(i)] = (int64_t(i) * (N - 1)) / std::max(1, nrows - 1);
            std::vector<uint8_t> w_host(static_cast<size_t>(nrows) * static_cast<size_t>(r.row_bytes));
            std::vector<const uint8_t*> row_ptrs(static_cast<size_t>(nrows));
            for (int i = 0; i < nrows; ++i) {
                const uint8_t* src = r.data + uint64_t(rows[size_t(i)]) * r.row_bytes;
                row_ptrs[size_t(i)] = src;
                std::memcpy(w_host.data() + size_t(i) * size_t(r.row_bytes), src,
                            size_t(r.row_bytes));
            }
            uint8_t* d_w = nullptr;
            float *d_x = nullptr, *d_y = nullptr;
            M5_CUDA_CHECK(cudaMalloc(&d_w, w_host.size()));
            M5_CUDA_CHECK(cudaMalloc(&d_x, size_t(K) * 4));
            M5_CUDA_CHECK(cudaMalloc(&d_y, size_t(nrows) * 4));
            M5_CUDA_CHECK(cudaMemcpy(d_w, w_host.data(), w_host.size(), cudaMemcpyHostToDevice));
            M5_CUDA_CHECK(cudaMemcpy(d_x, x.data(), size_t(K) * 4, cudaMemcpyHostToDevice));
            launch_gemv_raw(type, d_w, K, nrows, r.row_bytes, d_x, d_y);
            std::vector<float> ygot(static_cast<size_t>(nrows));
            M5_CUDA_CHECK(cudaMemcpy(ygot.data(), d_y, size_t(nrows) * 4,
                                     cudaMemcpyDeviceToHost));
            M5_CUDA_CHECK(cudaGetLastError());
            double maxabs = 0.0, maxrel = 0.0, maxref = 0.0;
            for (int i = 0; i < nrows; ++i) {
                float yref = 0.f;
                matvec_ref(type, row_ptrs[size_t(i)], K, 1, x.data(), &yref);
                const double d = std::fabs(double(ygot[size_t(i)]) - double(yref));
                maxabs = std::max(maxabs, d);
                maxref = std::max(maxref, std::fabs(double(yref)));
                maxrel = std::max(maxrel, d / std::max(1e-4, std::fabs(double(yref))));
            }
            const bool ok = maxabs <= 2e-4 * std::max(1.0, maxref) + 2e-5;
            if (!ok) ++fails;
            R.line("gemv type=%2u K=%5lld N=%6lld (%-32s) rows=%d %s max_abs=%.3e max_rel=%.3e",
                   type, (long long)K, (long long)N, r.name.c_str(), nrows,
                   ok ? "OK" : "FAIL", maxabs, maxrel);
            cudaFree(d_w);
            cudaFree(d_x);
            cudaFree(d_y);
            ++ntested;
        } catch (const std::exception& e) {
            ++fails;
            R.line("gemv type=%2u K=%lld N=%lld (%s) FAIL exception: %s", type, (long long)K,
                   (long long)N, r.name.c_str(), e.what());
        }
    }
    return fails;
}

int selftest_norms(const M5Model& model, SelftestResult& R) {
    int fails = 0;
    const int H = kH;
    const float eps = model.cfg.rms_eps;
    const float neps = model.cfg.norm_eps;
    // wide_read + rms
    std::vector<float> streams(static_cast<size_t>(3 * H)), read3 = {0.8f, -0.35f, 0.55f};
    for (int s = 0; s < 3; ++s) {
        std::vector<float> tmp = make_test_vec(H, 0.11f * float(s + 1));
        std::memcpy(streams.data() + size_t(s * H), tmp.data(), size_t(H) * 4);
    }
    std::vector<float> nw = make_test_vec(H, 0.73f);
    for (auto& v : nw) v = 0.5f + 0.5f * std::fabs(v);
    std::vector<float> ref(static_cast<size_t>(H));
    double ss = 0.0;
    for (int i = 0; i < H; ++i) {
        float v = read3[0] * streams[size_t(i)] + read3[1] * streams[size_t(H + i)] +
                  read3[2] * streams[size_t(2 * H + i)];
        ref[size_t(i)] = v;
        ss += double(v) * double(v);
    }
    const float inv = 1.0f / std::sqrt(float(ss / H) + eps);
    for (int i = 0; i < H; ++i) ref[size_t(i)] = ref[size_t(i)] * inv * nw[size_t(i)];
    float *d_streams = nullptr, *d_read = nullptr, *d_nw = nullptr, *d_out = nullptr;
    M5_CUDA_CHECK(cudaMalloc(&d_streams, size_t(3 * H) * 4));
    M5_CUDA_CHECK(cudaMalloc(&d_read, 12));
    M5_CUDA_CHECK(cudaMalloc(&d_nw, size_t(H) * 4));
    M5_CUDA_CHECK(cudaMalloc(&d_out, size_t(H) * 4));
    M5_CUDA_CHECK(cudaMemcpy(d_streams, streams.data(), size_t(3 * H) * 4, cudaMemcpyHostToDevice));
    M5_CUDA_CHECK(cudaMemcpy(d_read, read3.data(), 12, cudaMemcpyHostToDevice));
    M5_CUDA_CHECK(cudaMemcpy(d_nw, nw.data(), size_t(H) * 4, cudaMemcpyHostToDevice));
    wide_read_rms_kernel<<<1, 256>>>(d_streams, d_read, d_nw, H, eps, d_out);
    std::vector<float> got(static_cast<size_t>(3 * H));
    M5_CUDA_CHECK(cudaMemcpy(got.data(), d_out, size_t(H) * 4, cudaMemcpyDeviceToHost));
    M5_CUDA_CHECK(cudaGetLastError());
    double maxabs = 0.0, maxref = 0.0;
    for (int i = 0; i < H; ++i) {
        maxabs = std::max(maxabs, std::fabs(double(got[size_t(i)]) - double(ref[size_t(i)])));
        maxref = std::max(maxref, std::fabs(double(ref[size_t(i)])));
    }
    bool ok = maxabs <= 2e-5 * std::max(1.0, maxref);
    if (!ok) ++fails;
    R.line("wide_read_rms H=%d %s max_abs=%.3e max_ref=%.3e", H, ok ? "OK" : "FAIL", maxabs,
           maxref);

    // wide_write
    std::vector<float> mix9(9), write3 = {0.6f, 0.3f, -0.2f};
    for (int i = 0; i < 9; ++i) mix9[size_t(i)] = std::sin(double(i) * 1.7) * 0.4f;
    std::vector<float> update = make_test_vec(H, 0.99f);
    std::vector<float> out_ref = streams;
    for (int s = 0; s < 3; ++s) {
        for (int i = 0; i < H; ++i) {
            float v = 0.f;
            for (int j = 0; j < 3; ++j) v += mix9[size_t(s * 3 + j)] * streams[size_t(j * H + i)];
            v += write3[size_t(s)] * update[size_t(i)];
            out_ref[size_t(s * H + i)] = v;
        }
    }
    float *d_mix = nullptr, *d_wr = nullptr, *d_up = nullptr;
    M5_CUDA_CHECK(cudaMalloc(&d_mix, 36));
    M5_CUDA_CHECK(cudaMalloc(&d_wr, 12));
    M5_CUDA_CHECK(cudaMalloc(&d_up, size_t(H) * 4));
    M5_CUDA_CHECK(cudaMemcpy(d_mix, mix9.data(), 36, cudaMemcpyHostToDevice));
    M5_CUDA_CHECK(cudaMemcpy(d_wr, write3.data(), 12, cudaMemcpyHostToDevice));
    M5_CUDA_CHECK(cudaMemcpy(d_up, update.data(), size_t(H) * 4, cudaMemcpyHostToDevice));
    M5_CUDA_CHECK(cudaMemcpy(d_streams, streams.data(), size_t(3 * H) * 4, cudaMemcpyHostToDevice));
    wide_write_kernel<<<(H + 255) / 256, 256>>>(d_streams, d_mix, d_wr, d_up, H);
    M5_CUDA_CHECK(cudaMemcpy(got.data(), d_streams, size_t(3 * H) * 4, cudaMemcpyDeviceToHost));
    M5_CUDA_CHECK(cudaGetLastError());
    maxabs = 0.0;
    maxref = 0.0;
    for (int i = 0; i < 3 * H; ++i) {
        maxabs = std::max(maxabs, std::fabs(double(got[size_t(i)]) - double(out_ref[size_t(i)])));
        maxref = std::max(maxref, std::fabs(double(out_ref[size_t(i)])));
    }
    ok = maxabs <= 1e-6 * std::max(1.0, maxref) + 1e-6;
    if (!ok) ++fails;
    R.line("wide_write H=%d %s max_abs=%.3e max_ref=%.3e", H, ok ? "OK" : "FAIL", maxabs,
           maxref);

    // layernorm N=3072
    std::vector<float> x = make_test_vec(H, 0.31f);
    std::vector<float> bias = make_test_vec(H, 0.57f);
    double sum = 0.0;
    for (float v : x) sum += double(v);
    const double mean = sum / H;
    double var = 0.0;
    for (float v : x) {
        const double d = double(v) - mean;
        var += d * d;
    }
    var /= H;
    const float linv = 1.0f / std::sqrt(float(var) + neps);
    std::vector<float> lnref(static_cast<size_t>(H));
    for (int i = 0; i < H; ++i)
        lnref[size_t(i)] = (x[size_t(i)] - float(mean)) * linv * nw[size_t(i)] + bias[size_t(i)];
    float *d_x = nullptr, *d_b = nullptr;
    M5_CUDA_CHECK(cudaMalloc(&d_x, size_t(H) * 4));
    M5_CUDA_CHECK(cudaMalloc(&d_b, size_t(H) * 4));
    M5_CUDA_CHECK(cudaMemcpy(d_x, x.data(), size_t(H) * 4, cudaMemcpyHostToDevice));
    M5_CUDA_CHECK(cudaMemcpy(d_b, bias.data(), size_t(H) * 4, cudaMemcpyHostToDevice));
    layernorm_kernel<<<1, 256>>>(d_x, d_nw, d_b, H, neps, d_out);
    M5_CUDA_CHECK(cudaMemcpy(got.data(), d_out, size_t(H) * 4, cudaMemcpyDeviceToHost));
    M5_CUDA_CHECK(cudaGetLastError());
    maxabs = 0.0;
    maxref = 0.0;
    for (int i = 0; i < H; ++i) {
        maxabs = std::max(maxabs, std::fabs(double(got[size_t(i)]) - double(lnref[size_t(i)])));
        maxref = std::max(maxref, std::fabs(double(lnref[size_t(i)])));
    }
    ok = maxabs <= 2e-5 * std::max(1.0, maxref);
    if (!ok) ++fails;
    R.line("layernorm N=%d %s max_abs=%.3e max_ref=%.3e", H, ok ? "OK" : "FAIL", maxabs,
           maxref);

    // rmsnorm N=768
    const int N = 768;
    std::vector<float> x2 = make_test_vec(N, 0.67f);
    std::vector<float> w2 = make_test_vec(N, 0.17f);
    double ss2 = 0.0;
    for (float v : x2) ss2 += double(v) * double(v);
    const float inv2 = 1.0f / std::sqrt(float(ss2 / N) + eps);
    std::vector<float> rref(static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) rref[size_t(i)] = x2[size_t(i)] * inv2 * w2[size_t(i)];
    M5_CUDA_CHECK(cudaMemcpy(d_x, x2.data(), size_t(N) * 4, cudaMemcpyHostToDevice));
    M5_CUDA_CHECK(cudaMemcpy(d_nw, w2.data(), size_t(N) * 4, cudaMemcpyHostToDevice));
    rmsnorm_kernel<<<1, 256>>>(d_x, d_nw, N, eps, d_out);
    M5_CUDA_CHECK(cudaMemcpy(got.data(), d_out, size_t(N) * 4, cudaMemcpyDeviceToHost));
    M5_CUDA_CHECK(cudaGetLastError());
    maxabs = 0.0;
    maxref = 0.0;
    for (int i = 0; i < N; ++i) {
        maxabs = std::max(maxabs, std::fabs(double(got[size_t(i)]) - double(rref[size_t(i)])));
        maxref = std::max(maxref, std::fabs(double(rref[size_t(i)])));
    }
    ok = maxabs <= 2e-5 * std::max(1.0, maxref);
    if (!ok) ++fails;
    R.line("rmsnorm N=%d %s max_abs=%.3e max_ref=%.3e", N, ok ? "OK" : "FAIL", maxabs, maxref);

    cudaFree(d_streams);
    cudaFree(d_read);
    cudaFree(d_nw);
    cudaFree(d_out);
    cudaFree(d_mix);
    cudaFree(d_wr);
    cudaFree(d_up);
    cudaFree(d_b);
    cudaFree(d_x);
    return fails;
}


float sigmoid_host(float x) { return 1.0f / (1.0f + std::exp(-x)); }
float silu_host(float x) { return x / (1.0f + std::exp(-x)); }

void cpu_gdn_step(const std::vector<float>& S_in, const std::vector<float>& mixed,
                  const std::vector<float>& gate, const std::vector<float>& alpha,
                  const std::vector<float>& beta, const std::vector<float>& ssm_a,
                  const std::vector<float>& ssm_dt, const std::vector<float>& norm_w,
                  float eps, std::vector<float>& S_out, std::vector<float>& orecur) {
    S_out = S_in;
    orecur.assign(size_t(kNG * kVD), 0.f);
    const float out_scale = 1.0f / std::sqrt(float(kKD));
    for (int h = 0; h < kNG; ++h) {
        float* S = S_out.data() + size_t(h) * kVD * kKD;
        const float x = alpha[size_t(h)] + ssm_dt[size_t(h)];
        const float sp = x > 20.f ? x : (x < -20.f ? std::exp(x) : std::log1p(std::exp(x)));
        const float dec = std::exp(ssm_a[size_t(h)] * sp);
        for (int i = 0; i < kVD * kKD; ++i) S[i] *= dec;
        for (int u = 0; u < kR; ++u) {
            const float* k = mixed.data() + kQDim + size_t(u * kNG + h) * kKD;
            const float* v = mixed.data() + kQDim + kKDim + size_t(u * kNG + h) * kVD;
            const float bt = sigmoid_host(beta[size_t(u * kNG + h)]);
            for (int j = 0; j < kVD; ++j) {
                float* Sr = S + size_t(j) * kKD;
                float dot = 0.f;
                for (int d = 0; d < kKD; ++d) dot += Sr[d] * k[d];
                const float delta = (v[j] - dot) * bt;
                for (int d = 0; d < kKD; ++d) Sr[d] += delta * k[d];
            }
        }
        const float* q = mixed.data() + size_t(h) * kKD;
        float* o = orecur.data() + size_t(h) * kVD;
        for (int j = 0; j < kVD; ++j) {
            const float* Sr = S + size_t(j) * kKD;
            float dot = 0.f;
            for (int d = 0; d < kKD; ++d) dot += Sr[d] * q[d];
            o[j] = dot * out_scale * silu_host(gate[size_t(h * kVD + j)]);
        }
        double ss = 0.0;
        for (int j = 0; j < kVD; ++j) ss += double(o[j]) * o[j];
        const float inv = 1.0f / std::sqrt(float(ss / kVD) + eps);
        const float* nw = norm_w.data() + size_t(h) * kVD;
        for (int j = 0; j < kVD; ++j) o[j] = o[j] * inv * nw[j];
    }
}

int selftest_gdn(const M5Model& model, SelftestResult& R) {
    int fails = 0;
    const float eps = model.cfg.rms_eps;
    std::vector<float> S0 = make_test_vec(kNG * kVD * kKD, 0.23f);
    for (auto& v : S0) v *= 0.05f;
    std::vector<float> mixed = make_test_vec(kConvCh, 0.57f);
    for (auto& v : mixed) v *= 0.5f;
    std::vector<float> gate = make_test_vec(kGDim, 0.37f);
    std::vector<float> alpha = make_test_vec(kNG, 0.71f);
    std::vector<float> beta = make_test_vec(kNG * kR, 0.83f);
    std::vector<float> ssm_a(kNG), ssm_dt(kNG), norm_w(kGDim);
    for (int h = 0; h < kNG; ++h) {
        ssm_a[size_t(h)] = -0.25f - 0.01f * float(h);
        ssm_dt[size_t(h)] = 0.4f * std::sin(float(h) * 0.7f);
    }
    for (int i = 0; i < kGDim; ++i) norm_w[size_t(i)] = 0.5f + 0.5f * std::fabs(std::sin(float(i) * 0.13f));
    std::vector<float> S_ref, o_ref;
    cpu_gdn_step(S0, mixed, gate, alpha, beta, ssm_a, ssm_dt, norm_w, eps, S_ref, o_ref);

    const size_t ns = size_t(kNG) * kVD * kKD;
    float *d_S = nullptr, *d_mixed = nullptr, *d_gate = nullptr, *d_alpha = nullptr,
          *d_beta = nullptr, *d_a = nullptr, *d_dt = nullptr, *d_nw = nullptr,
          *d_out = nullptr;
    M5_CUDA_CHECK(cudaMalloc(&d_S, ns * 4));
    M5_CUDA_CHECK(cudaMalloc(&d_mixed, size_t(kConvCh) * 4));
    M5_CUDA_CHECK(cudaMalloc(&d_gate, size_t(kGDim) * 4));
    M5_CUDA_CHECK(cudaMalloc(&d_alpha, size_t(kNG) * 4));
    M5_CUDA_CHECK(cudaMalloc(&d_beta, size_t(kNG * kR) * 4));
    M5_CUDA_CHECK(cudaMalloc(&d_a, size_t(kNG) * 4));
    M5_CUDA_CHECK(cudaMalloc(&d_dt, size_t(kNG) * 4));
    M5_CUDA_CHECK(cudaMalloc(&d_nw, size_t(kGDim) * 4));
    M5_CUDA_CHECK(cudaMalloc(&d_out, size_t(kGDim) * 4));
    M5_CUDA_CHECK(cudaMemcpy(d_S, S0.data(), ns * 4, cudaMemcpyHostToDevice));
    M5_CUDA_CHECK(cudaMemcpy(d_mixed, mixed.data(), size_t(kConvCh) * 4, cudaMemcpyHostToDevice));
    M5_CUDA_CHECK(cudaMemcpy(d_gate, gate.data(), size_t(kGDim) * 4, cudaMemcpyHostToDevice));
    M5_CUDA_CHECK(cudaMemcpy(d_alpha, alpha.data(), size_t(kNG) * 4, cudaMemcpyHostToDevice));
    M5_CUDA_CHECK(cudaMemcpy(d_beta, beta.data(), size_t(kNG * kR) * 4, cudaMemcpyHostToDevice));
    M5_CUDA_CHECK(cudaMemcpy(d_a, ssm_a.data(), size_t(kNG) * 4, cudaMemcpyHostToDevice));
    M5_CUDA_CHECK(cudaMemcpy(d_dt, ssm_dt.data(), size_t(kNG) * 4, cudaMemcpyHostToDevice));
    M5_CUDA_CHECK(cudaMemcpy(d_nw, norm_w.data(), size_t(kGDim) * 4, cudaMemcpyHostToDevice));
    gdn_recur_kernel<<<kNG, 256>>>(d_S, d_mixed, d_gate, d_alpha, d_beta, d_a, d_dt, d_nw,
                                   d_out, eps, nullptr);
    std::vector<float> S_got(ns), o_got(static_cast<size_t>(kGDim));
    M5_CUDA_CHECK(cudaMemcpy(S_got.data(), d_S, ns * 4, cudaMemcpyDeviceToHost));
    M5_CUDA_CHECK(cudaMemcpy(o_got.data(), d_out, size_t(kGDim) * 4, cudaMemcpyDeviceToHost));
    M5_CUDA_CHECK(cudaGetLastError());
    double maxo = 0.0, refo = 0.0, maxs = 0.0, refs = 0.0;
    for (int i = 0; i < kGDim; ++i) {
        maxo = std::max(maxo, std::fabs(double(o_got[size_t(i)]) - double(o_ref[size_t(i)])));
        refo = std::max(refo, std::fabs(double(o_ref[size_t(i)])));
    }
    for (size_t i = 0; i < ns; ++i) {
        maxs = std::max(maxs, std::fabs(double(S_got[i]) - double(S_ref[i])));
        refs = std::max(refs, std::fabs(double(S_ref[i])));
    }
    bool ok = maxo <= 2e-5 * std::max(1.0, refo) + 2e-6 && maxs <= 5e-5 * std::max(1.0, refs) + 2e-6;
    if (!ok) ++fails;
    R.line("gdn_step %s orecur_max_abs=%.3e (ref %.3e) state_max_abs=%.3e (ref %.3e)",
           ok ? "OK" : "FAIL", maxo, refo, maxs, refs);
    cudaFree(d_S);
    cudaFree(d_mixed);
    cudaFree(d_gate);
    cudaFree(d_alpha);
    cudaFree(d_beta);
    cudaFree(d_a);
    cudaFree(d_dt);
    cudaFree(d_nw);
    cudaFree(d_out);
    return fails;
}

int selftest_attention(const M5Model& model, SelftestResult& R) {
    (void)model;
    int fails = 0;
    const int nctx = 37;
    std::vector<float> kv(static_cast<size_t>(nctx) * kKVDim);
    for (int j = 0; j < nctx; ++j)
        for (int d = 0; d < kKVDim; ++d)
            kv[size_t(j * kKVDim + d)] =
                std::sin(double(j * 7 + d) * 0.091) * 0.8f + std::cos(double(d) * 0.17) * 0.2f;
    std::vector<float> q = make_test_vec(kQHeads * kHeadDim, 0.43f);
    std::vector<int32_t> sel_full(static_cast<size_t>(nctx));
    std::iota(sel_full.begin(), sel_full.end(), 0);
    std::vector<int32_t> sel_sub;
    for (int j = 0; j < nctx; j += 2) sel_sub.push_back(j);
    sel_sub.push_back(nctx - 1);

    auto run_case = [&](const std::vector<int32_t>& sel, bool use_sel, const char* name) {
        const int nsel = int(sel.size());
        std::vector<float> ref(static_cast<size_t>(kQHeads * kHeadDim), 0.f);
        const float scale = 1.0f / 16.0f;
        for (int h = 0; h < kQHeads; ++h) {
            const float* qh = q.data() + size_t(h) * kHeadDim;
            std::vector<float> sc(static_cast<size_t>(nsel));
            float mx = -1e30f;
            for (int si = 0; si < nsel; ++si) {
                const int key = sel[size_t(si)];
                const float* kj = kv.data() + size_t(key) * kKVDim;
                float d = 0.f;
                for (int t = 0; t < kHeadDim; ++t) d += qh[t] * kj[t];
                d *= scale;
                sc[size_t(si)] = d;
                mx = std::max(mx, d);
            }
            float sum = 0.f;
            for (int si = 0; si < nsel; ++si) {
                sc[size_t(si)] = std::exp(sc[size_t(si)] - mx);
                sum += sc[size_t(si)];
            }
            const float inv = 1.0f / sum;
            float* oh = ref.data() + size_t(h) * kHeadDim;
            for (int si = 0; si < nsel; ++si) {
                const float w = sc[size_t(si)] * inv;
                const float* vj = kv.data() + size_t(sel[size_t(si)]) * kKVDim + kHeadDim;
                for (int t = 0; t < kHeadDim; ++t) oh[t] += w * vj[t];
            }
        }
        float *d_kv = nullptr, *d_q = nullptr, *d_out = nullptr, *d_part = nullptr;
        int32_t* d_sel = nullptr;
        M5_CUDA_CHECK(cudaMalloc(&d_kv, kv.size() * 4));
        M5_CUDA_CHECK(cudaMalloc(&d_q, q.size() * 4));
        M5_CUDA_CHECK(cudaMalloc(&d_out, size_t(kQHeads * kHeadDim) * 4));
        M5_CUDA_CHECK(cudaMalloc(&d_part, size_t(kQHeads) * kAttnSplits * kAttnPartStride * 4));
        M5_CUDA_CHECK(cudaMalloc(&d_sel, sel.size() * 4));
        M5_CUDA_CHECK(cudaMemcpy(d_kv, kv.data(), kv.size() * 4, cudaMemcpyHostToDevice));
        M5_CUDA_CHECK(cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
        M5_CUDA_CHECK(cudaMemcpy(d_sel, sel.data(), sel.size() * 4, cudaMemcpyHostToDevice));
        attn_split_kernel<<<kQHeads * kAttnSplits, 32>>>(d_kv, use_sel ? d_sel : nullptr, nsel,
                                                         d_q, d_part, kAttnSplits);
        attn_combine_kernel<<<kQHeads, 256>>>(d_part, kAttnSplits, d_out);
        std::vector<float> got(static_cast<size_t>(kQHeads * kHeadDim));
        M5_CUDA_CHECK(cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost));
        M5_CUDA_CHECK(cudaGetLastError());
        double maxabs = 0.0, maxref = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            maxabs = std::max(maxabs, std::fabs(double(got[i]) - double(ref[i])));
            maxref = std::max(maxref, std::fabs(double(ref[i])));
        }
        const bool ok = maxabs <= 2e-5 * std::max(1.0, maxref);
        if (!ok) ++fails;
        R.line("attention %s nsel=%d %s max_abs=%.3e max_ref=%.3e", name, nsel,
               ok ? "OK" : "FAIL", maxabs, maxref);
        cudaFree(d_kv);
        cudaFree(d_q);
        cudaFree(d_out);
        cudaFree(d_part);
        cudaFree(d_sel);
    };
    run_case(sel_full, false, "all-keys");
    run_case(sel_sub, true, "selected");

    // FP16 KV kernel: compare against CPU reference using the same half-rounded
    // KV values (conversion itself is exact for the reference path).
    {
        const int nsel = int(sel_sub.size());
        std::vector<__half> kvh(kv.size());
        std::vector<float> kvf(kv.size());
        for (size_t i = 0; i < kv.size(); ++i) {
            kvh[i] = __float2half_rn(kv[i]);
            kvf[i] = __half2float(kvh[i]);
        }
        std::vector<float> ref(size_t(kQHeads * kHeadDim), 0.f);
        const float scale = 1.0f / 16.0f;
        for (int h = 0; h < kQHeads; ++h) {
            const float* qh = q.data() + size_t(h) * kHeadDim;
            std::vector<float> sc(static_cast<size_t>(nsel));
            float mx = -1e30f;
            for (int si = 0; si < nsel; ++si) {
                const int key = sel_sub[size_t(si)];
                const float* kj = kvf.data() + size_t(key) * kKVDim;
                float d = 0.f;
                for (int t = 0; t < kHeadDim; ++t) d += qh[t] * kj[t];
                d *= scale;
                sc[size_t(si)] = d;
                mx = std::max(mx, d);
            }
            float sum = 0.f;
            for (int si = 0; si < nsel; ++si) {
                sc[size_t(si)] = std::exp(sc[size_t(si)] - mx);
                sum += sc[size_t(si)];
            }
            const float inv = 1.0f / sum;
            float* oh = ref.data() + size_t(h) * kHeadDim;
            for (int si = 0; si < nsel; ++si) {
                const float w = sc[size_t(si)] * inv;
                const float* vj = kvf.data() + size_t(sel_sub[size_t(si)]) * kKVDim + kHeadDim;
                for (int t = 0; t < kHeadDim; ++t) oh[t] += w * vj[t];
            }
        }
        __half *d_kvh = nullptr, *d_sel = nullptr;
        float *d_q = nullptr, *d_out = nullptr, *d_part = nullptr;
        int32_t* d_seli = nullptr;
        M5_CUDA_CHECK(cudaMalloc(&d_kvh, kvh.size() * sizeof(__half)));
        M5_CUDA_CHECK(cudaMalloc(&d_q, q.size() * 4));
        M5_CUDA_CHECK(cudaMalloc(&d_out, size_t(kQHeads * kHeadDim) * 4));
        M5_CUDA_CHECK(cudaMalloc(&d_part, size_t(kQHeads) * kAttnSplits * kAttnPartStride * 4));
        M5_CUDA_CHECK(cudaMalloc(&d_seli, sel_sub.size() * 4));
        (void)d_sel;
        M5_CUDA_CHECK(cudaMemcpy(d_kvh, kvh.data(), kvh.size() * sizeof(__half),
                                 cudaMemcpyHostToDevice));
        M5_CUDA_CHECK(cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
        M5_CUDA_CHECK(cudaMemcpy(d_seli, sel_sub.data(), sel_sub.size() * 4,
                                 cudaMemcpyHostToDevice));
        attn_split_kernel_half<<<kQHeads * kAttnSplits, 32>>>(
            d_kvh, d_seli, nsel, d_q, d_part, kAttnSplits);
        attn_combine_kernel<<<kQHeads, 256>>>(d_part, kAttnSplits, d_out);
        std::vector<float> got(static_cast<size_t>(kQHeads * kHeadDim));
        M5_CUDA_CHECK(cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost));
        M5_CUDA_CHECK(cudaGetLastError());
        double maxabs = 0.0, maxref = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            maxabs = std::max(maxabs, std::fabs(double(got[i]) - double(ref[i])));
            maxref = std::max(maxref, std::fabs(double(ref[i])));
        }
        const bool ok = maxabs <= 2e-5 * std::max(1.0, maxref);
        if (!ok) ++fails;
        R.line("attention fp16-kv selected nsel=%d %s max_abs=%.3e max_ref=%.3e", nsel,
               ok ? "OK" : "FAIL", maxabs, maxref);
        cudaFree(d_kvh);
        cudaFree(d_q);
        cudaFree(d_out);
        cudaFree(d_part);
        cudaFree(d_seli);
    }

    // Indexer score kernel vs CPU formula.
    std::vector<float> qi = make_test_vec(kIdxHeads * kIdxDim, 0.27f);
    std::vector<float> iw = make_test_vec(kIdxHeads, 0.91f);
    std::vector<float> scores_ref(static_cast<size_t>(nctx));
    for (int j = 0; j < nctx; ++j) {
        const float* kj = kv.data() + size_t(j) * kKVDim;
        float s = 0.f;
        for (int h = 0; h < kIdxHeads; ++h) {
            const float* qh = qi.data() + size_t(h) * kIdxDim;
            float d = 0.f;
            for (int t = 0; t < kIdxDim; ++t) d += qh[t] * kj[t];
            if (d > 0.f) s += iw[size_t(h)] * d;
        }
        scores_ref[size_t(j)] = s;
    }
    int32_t* d_dummy = nullptr;
    float *d_ic = nullptr, *d_qi = nullptr, *d_iw = nullptr, *d_sc = nullptr;
    M5_CUDA_CHECK(cudaMalloc(&d_ic, size_t(nctx) * kIdxDim * 4));
    M5_CUDA_CHECK(cudaMalloc(&d_qi, size_t(kIdxHeads * kIdxDim) * 4));
    M5_CUDA_CHECK(cudaMalloc(&d_iw, size_t(kIdxHeads) * 4));
    M5_CUDA_CHECK(cudaMalloc(&d_sc, size_t(nctx) * 4));
    std::vector<float> ic(static_cast<size_t>(nctx) * kIdxDim);
    for (int j = 0; j < nctx; ++j)
        for (int d = 0; d < kIdxDim; ++d) ic[size_t(j * kIdxDim + d)] = kv[size_t(j * kKVDim + d)];
    M5_CUDA_CHECK(cudaMemcpy(d_ic, ic.data(), ic.size() * 4, cudaMemcpyHostToDevice));
    M5_CUDA_CHECK(cudaMemcpy(d_qi, qi.data(), qi.size() * 4, cudaMemcpyHostToDevice));
    M5_CUDA_CHECK(cudaMemcpy(d_iw, iw.data(), iw.size() * 4, cudaMemcpyHostToDevice));
    idx_score_kernel<<<nctx, 128>>>(d_ic, d_qi, d_iw, d_sc);
    std::vector<float> scores_got(static_cast<size_t>(nctx));
    M5_CUDA_CHECK(cudaMemcpy(scores_got.data(), d_sc, scores_got.size() * 4,
                             cudaMemcpyDeviceToHost));
    M5_CUDA_CHECK(cudaGetLastError());
    double maxabs = 0.0, maxref = 0.0;
    for (int j = 0; j < nctx; ++j) {
        maxabs = std::max(maxabs,
                          std::fabs(double(scores_got[size_t(j)]) - double(scores_ref[size_t(j)])));
        maxref = std::max(maxref, std::fabs(double(scores_ref[size_t(j)])));
    }
    bool ok = maxabs <= 2e-5 * std::max(1.0, maxref);
    if (!ok) ++fails;
    R.line("indexer_score n=%d %s max_abs=%.3e max_ref=%.3e", nctx, ok ? "OK" : "FAIL", maxabs,
           maxref);
    cudaFree(d_ic);
    cudaFree(d_qi);
    cudaFree(d_iw);
    cudaFree(d_sc);
    (void)d_dummy;

    // GPU top-k selection vs host partial_sort ordering (score desc, tie index asc).
    {
        const int nsel_n = 2105;
        const int ksel = kIdxTopK;
        std::vector<float> scv(static_cast<size_t>(nsel_n));
        for (int j = 0; j < nsel_n; ++j)
            scv[size_t(j)] = float((j * 37) % 53) - 26.5f;
        std::vector<std::pair<float, int>> keys(static_cast<size_t>(nsel_n));
        for (int j = 0; j < nsel_n; ++j) keys[size_t(j)] = {scv[size_t(j)], j};
        auto cmp = [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        };
        std::partial_sort(keys.begin(), keys.begin() + ksel, keys.end(), cmp);
        std::vector<int32_t> ref_sel(static_cast<size_t>(ksel));
        for (int i = 0; i < ksel; ++i) ref_sel[size_t(i)] = keys[size_t(i)].second;
        std::sort(ref_sel.begin(), ref_sel.end());
        float* d_s = nullptr;
        int32_t* d_o = nullptr;
        M5_CUDA_CHECK(cudaMalloc(&d_s, size_t(nsel_n) * 4));
        M5_CUDA_CHECK(cudaMalloc(&d_o, size_t(ksel) * 4));
        M5_CUDA_CHECK(cudaMemcpy(d_s, scv.data(), size_t(nsel_n) * 4,
                                 cudaMemcpyHostToDevice));
        const size_t smem = size_t(256 + ksel) * sizeof(int32_t);
        idx_select_topk_kernel<<<1, 256, smem>>>(d_s, nsel_n, ksel, d_o);
        std::vector<int32_t> got_sel(static_cast<size_t>(ksel));
        M5_CUDA_CHECK(cudaMemcpy(got_sel.data(), d_o, size_t(ksel) * 4,
                                 cudaMemcpyDeviceToHost));
        M5_CUDA_CHECK(cudaGetLastError());
        const bool ok_sel = got_sel == ref_sel;
        if (!ok_sel) ++fails;
        R.line("indexer_select n=%d k=%d %s exact=%d", nsel_n, ksel,
               ok_sel ? "OK" : "FAIL", int(ok_sel));
        cudaFree(d_s);
        cudaFree(d_o);
    }
    return fails;
}

int selftest_ops(const M5Model& model, SelftestResult& R) {
    (void)model;
    int fails = 0;
    // clamp_relu2
    const int N = 4096;
    std::vector<float> v = make_test_vec(N, 0.19f);
    for (auto& x : v) x *= 8.f;
    std::vector<float> ref = v;
    clamp_relu2_host(ref.data(), N);
    float* d_v = nullptr;
    M5_CUDA_CHECK(cudaMalloc(&d_v, size_t(N) * 4));
    M5_CUDA_CHECK(cudaMemcpy(d_v, v.data(), size_t(N) * 4, cudaMemcpyHostToDevice));
    clamp_relu2_kernel<<<(N + 255) / 256, 256>>>(d_v, N);
    std::vector<float> got(static_cast<size_t>(kConvCh));
    M5_CUDA_CHECK(cudaMemcpy(got.data(), d_v, size_t(N) * 4, cudaMemcpyDeviceToHost));
    M5_CUDA_CHECK(cudaGetLastError());
    double maxabs = 0.0, maxref = 0.0;
    for (int i = 0; i < N; ++i) {
        maxabs = std::max(maxabs, std::fabs(double(got[size_t(i)]) - double(ref[size_t(i)])));
        maxref = std::max(maxref, std::fabs(double(ref[size_t(i)])));
    }
    bool ok = maxabs <= 2e-5 * std::max(1.0, maxref);
    if (!ok) ++fails;
    R.line("clamp_relu2 N=%d %s max_abs=%.3e max_ref=%.3e", N, ok ? "OK" : "FAIL", maxabs, maxref);
    cudaFree(d_v);

    // l2norm
    const int nseg = 96;
    std::vector<float> vec = make_test_vec(nseg * kKD, 0.61f);
    std::vector<float> lref = vec;
    for (int s = 0; s < nseg; ++s) {
        float* p = lref.data() + size_t(s) * kKD;
        double ss = 0.0;
        for (int d = 0; d < kKD; ++d) ss += double(p[d]) * p[d];
        const float inv = 1.0f / std::sqrt(float(ss) + 1e-6f);
        for (int d = 0; d < kKD; ++d) p[d] *= inv;
    }
    float* d_vec = nullptr;
    M5_CUDA_CHECK(cudaMalloc(&d_vec, vec.size() * 4));
    M5_CUDA_CHECK(cudaMemcpy(d_vec, vec.data(), vec.size() * 4, cudaMemcpyHostToDevice));
    l2norm_kernel<<<nseg, 32>>>(d_vec, nseg);
    M5_CUDA_CHECK(cudaMemcpy(got.data(), d_vec, vec.size() * 4, cudaMemcpyDeviceToHost));
    M5_CUDA_CHECK(cudaGetLastError());
    maxabs = 0.0;
    maxref = 0.0;
    for (size_t i = 0; i < vec.size(); ++i) {
        maxabs = std::max(maxabs, std::fabs(double(got[i]) - double(lref[i])));
        maxref = std::max(maxref, std::fabs(double(lref[i])));
    }
    ok = maxabs <= 2e-5 * std::max(1.0, maxref) + 1e-7;
    if (!ok) ++fails;
    R.line("l2norm segs=%d %s max_abs=%.3e max_ref=%.3e", nseg, ok ? "OK" : "FAIL", maxabs, maxref);
    cudaFree(d_vec);

    // conv_silu + history slide
    const size_t C = kConvCh;
    std::vector<float> qv = make_test_vec(kQDim, 0.11f);
    std::vector<float> kvv = make_test_vec(kKDim, 0.21f);
    std::vector<float> vvv = make_test_vec(kVDim, 0.31f);
    std::vector<float> cw(static_cast<size_t>(kConvCh) * 4);
    for (size_t i = 0; i < cw.size(); ++i) cw[i] = std::sin(double(i) * 0.7) * 0.4f;
    std::vector<float> hist(static_cast<size_t>(3 * kConvCh));
    for (size_t i = 0; i < hist.size(); ++i) hist[i] = std::cos(double(i) * 0.3) * 0.5f;
    std::vector<float> mixed_ref(static_cast<size_t>(C)), hist_ref = hist;
    for (size_t ch = 0; ch < C; ++ch) {
        float cur;
        if (int(ch) < kQDim) cur = qv[ch];
        else if (int(ch) < kQDim + kKDim) cur = kvv[ch - kQDim];
        else cur = vvv[ch - kQDim - kKDim];
        const float* w = cw.data() + ch * 4;
        const float acc = w[0] * hist[ch] + w[1] * hist[C + ch] + w[2] * hist[2 * C + ch] +
                          w[3] * cur;
        mixed_ref[ch] = acc / (1.0f + std::exp(-acc));
        hist_ref[ch] = hist[C + ch];
        hist_ref[C + ch] = hist[2 * C + ch];
        hist_ref[2 * C + ch] = cur;
    }
    float *d_qv = nullptr, *d_k2 = nullptr, *d_v2 = nullptr, *d_cw = nullptr, *d_hist = nullptr,
          *d_mixed = nullptr;
    M5_CUDA_CHECK(cudaMalloc(&d_qv, qv.size() * 4));
    M5_CUDA_CHECK(cudaMalloc(&d_k2, kvv.size() * 4));
    M5_CUDA_CHECK(cudaMalloc(&d_v2, vvv.size() * 4));
    M5_CUDA_CHECK(cudaMalloc(&d_cw, cw.size() * 4));
    M5_CUDA_CHECK(cudaMalloc(&d_hist, hist.size() * 4));
    M5_CUDA_CHECK(cudaMalloc(&d_mixed, size_t(C) * 4));
    M5_CUDA_CHECK(cudaMemcpy(d_qv, qv.data(), qv.size() * 4, cudaMemcpyHostToDevice));
    M5_CUDA_CHECK(cudaMemcpy(d_k2, kvv.data(), kvv.size() * 4, cudaMemcpyHostToDevice));
    M5_CUDA_CHECK(cudaMemcpy(d_v2, vvv.data(), vvv.size() * 4, cudaMemcpyHostToDevice));
    M5_CUDA_CHECK(cudaMemcpy(d_cw, cw.data(), cw.size() * 4, cudaMemcpyHostToDevice));
    M5_CUDA_CHECK(cudaMemcpy(d_hist, hist.data(), hist.size() * 4, cudaMemcpyHostToDevice));
    conv_silu_kernel<<<(int(C) + 255) / 256, 256>>>(d_qv, d_k2, d_v2, d_cw, d_hist, d_mixed);
    std::vector<float> mixed_got(static_cast<size_t>(C)), hist_got(static_cast<size_t>(3 * C));
    M5_CUDA_CHECK(cudaMemcpy(mixed_got.data(), d_mixed, size_t(C) * 4, cudaMemcpyDeviceToHost));
    M5_CUDA_CHECK(cudaMemcpy(hist_got.data(), d_hist, size_t(3 * C) * 4, cudaMemcpyDeviceToHost));
    M5_CUDA_CHECK(cudaGetLastError());
    maxabs = 0.0;
    maxref = 0.0;
    for (size_t i = 0; i < C; ++i) {
        maxabs = std::max(maxabs, std::fabs(double(mixed_got[i]) - double(mixed_ref[i])));
        maxref = std::max(maxref, std::fabs(double(mixed_ref[i])));
    }
    double hmax = 0.0, href = 0.0;
    for (size_t i = 0; i < hist.size(); ++i) {
        hmax = std::max(hmax, std::fabs(double(hist_got[i]) - double(hist_ref[i])));
        href = std::max(href, std::fabs(double(hist_ref[i])));
    }
    ok = maxabs <= 2e-5 * std::max(1.0, maxref) && hmax == 0.0;
    if (!ok) ++fails;
    R.line("conv_silu C=%zu %s mixed_max_abs=%.3e hist_max_abs=%.3e", C, ok ? "OK" : "FAIL",
           maxabs, hmax);
    cudaFree(d_qv);
    cudaFree(d_k2);
    cudaFree(d_v2);
    cudaFree(d_cw);
    cudaFree(d_hist);
    cudaFree(d_mixed);
    return fails;
}


int selftest_moe_batch(const M5Model& model, SelftestResult& R) {
    int fails = 0;
    int tested = 0;
    for (const auto& ML : model.layers) {
        if (!ML.is_moe) continue;
        if (tested >= 2) break;
        ++tested;
        const M5Moe& M = ML.moe;
        std::vector<float> x = make_test_vec(kLatent, 0.77f + 0.11f * float(tested));
        std::vector<int> ids(kTopK);
        for (int k = 0; k < kTopK; ++k) ids[size_t(k)] = (k * 37 + tested * 11) % kExperts;
        std::vector<float> w(kTopK);
        float wsum = 0.f;
        for (int k = 0; k < kTopK; ++k) {
            w[size_t(k)] = 0.1f + 0.05f * std::sin(float(k * 3 + tested) * 0.7f);
            wsum += w[size_t(k)];
        }
        for (int k = 0; k < kTopK; ++k) w[size_t(k)] = w[size_t(k)] / wsum * 3.16f;

        const uint64_t up_b = M.up_exps.expert_stride();
        const uint64_t down_b = M.down_exps.expert_stride();
        std::vector<float> acc_ref(kLatent, 0.f), eup(kExpertHidden), edown(kLatent);
        for (int k = 0; k < kTopK; ++k) {
            matvec_ref(M.up_exps.type, M.up_exps.data + uint64_t(ids[size_t(k)]) * up_b,
                       kLatent, kExpertHidden, x.data(), eup.data());
            clamp_relu2_host(eup.data(), kExpertHidden);
            matvec_ref(M.down_exps.type, M.down_exps.data + uint64_t(ids[size_t(k)]) * down_b,
                       kExpertHidden, kLatent, eup.data(), edown.data());
            for (int i = 0; i < kLatent; ++i)
                acc_ref[size_t(i)] += w[size_t(k)] * edown[size_t(i)];
        }
        uint8_t *d_up = nullptr, *d_down = nullptr;
        float *d_x = nullptr, *d_eb = nullptr, *d_ed = nullptr, *d_acc = nullptr;
        M5_CUDA_CHECK(cudaMalloc(&d_up, size_t(kTopK) * up_b));
        M5_CUDA_CHECK(cudaMalloc(&d_down, size_t(kTopK) * down_b));
        M5_CUDA_CHECK(cudaMalloc(&d_x, kLatent * 4));
        M5_CUDA_CHECK(cudaMalloc(&d_eb, size_t(kTopK) * kExpertHidden * 4));
        M5_CUDA_CHECK(cudaMalloc(&d_ed, size_t(kTopK) * kLatent * 4));
        M5_CUDA_CHECK(cudaMalloc(&d_acc, kLatent * 4));
        ExpertBatch b{};
        b.up_row_bytes = M.up_exps.row_bytes;
        b.down_row_bytes = M.down_exps.row_bytes;
        for (int k = 0; k < kTopK; ++k) {
            M5_CUDA_CHECK(cudaMemcpy(d_up + size_t(k) * up_b,
                                     M.up_exps.data + uint64_t(ids[size_t(k)]) * up_b, up_b,
                                     cudaMemcpyHostToDevice));
            M5_CUDA_CHECK(cudaMemcpy(d_down + size_t(k) * down_b,
                                     M.down_exps.data + uint64_t(ids[size_t(k)]) * down_b,
                                     down_b, cudaMemcpyHostToDevice));
            b.up[k] = d_up + size_t(k) * up_b;
            b.down[k] = d_down + size_t(k) * down_b;
            b.w[k] = w[size_t(k)];
        }
        M5_CUDA_CHECK(cudaMemcpy(d_x, x.data(), kLatent * 4, cudaMemcpyHostToDevice));
        launch_moe_up_batch(M.up_exps.type, b, d_x, d_eb);
        launch_moe_down_batch(M.down_exps.type, b, d_eb, d_ed);
        moe_reduce_kernel<<<(kLatent + 255) / 256, 256>>>(d_ed, d_acc);
        std::vector<float> got(kLatent);
        M5_CUDA_CHECK(cudaMemcpy(got.data(), d_acc, kLatent * 4, cudaMemcpyDeviceToHost));
        M5_CUDA_CHECK(cudaGetLastError());
        double maxabs = 0.0, maxref = 0.0;
        for (int i = 0; i < kLatent; ++i) {
            maxabs = std::max(maxabs,
                              std::fabs(double(got[size_t(i)]) - double(acc_ref[size_t(i)])));
            maxref = std::max(maxref, std::fabs(double(acc_ref[size_t(i)])));
        }
        const bool ok = maxabs <= 5e-5 * std::max(1.0, maxref) + 2e-5;
        if (!ok) ++fails;
        R.line("moe_batch layer=%d up_type=%u down_type=%u %s max_abs=%.3e max_ref=%.3e",
               ML.index, M.up_exps.type, M.down_exps.type, ok ? "OK" : "FAIL", maxabs, maxref);
        cudaFree(d_up);
        cudaFree(d_down);
        cudaFree(d_x);
        cudaFree(d_eb);
        cudaFree(d_ed);
        cudaFree(d_acc);
    }
    return fails;
}


int selftest_host_avx512(const M5Model& model, SelftestResult& R) {
    if (!host_avx512_available()) {
        R.line("host_avx512: SKIP (CPU lacks AVX-512)");
        return 0;
    }
    int fails = 0;
    bool seen_up[32] = {false}, seen_dn[32] = {};
    int ntested = 0;
    for (const auto& ML : model.layers) {
        if (!ML.is_moe) continue;
        const M5Moe& M = ML.moe;
        for (int which = 0; which < 2; ++which) {
            const M5Tensor& T = which == 0 ? M.up_exps : M.down_exps;
            const uint32_t t = T.type;
            if (t >= 32) continue;
            if (which == 0 ? seen_up[t] : seen_dn[t]) continue;
            (which == 0 ? seen_up : seen_dn)[t] = true;
            const int64_t K = T.ne0, N = T.ne1;
            const int nrows = 8;
            std::vector<uint8_t> w_host(static_cast<size_t>(nrows) * T.row_bytes);
            std::vector<const uint8_t*> row_ptrs(static_cast<size_t>(nrows));
            for (int i = 0; i < nrows; ++i) {
                const int64_t r = (int64_t(i) * (N - 1)) / (nrows - 1);
                const uint8_t* src = T.data + uint64_t(r) * T.row_bytes;
                row_ptrs[size_t(i)] = src;
                std::memcpy(w_host.data() + size_t(i) * T.row_bytes, src, T.row_bytes);
            }
            std::vector<float> x = make_test_vec(int(K), 0.33f + 0.07f * ntested);
            std::vector<float> y_ref(static_cast<size_t>(nrows)), y_got(static_cast<size_t>(nrows));
            for (int i = 0; i < nrows; ++i)
                matvec_ref(t, row_ptrs[size_t(i)], K, 1, x.data(), &y_ref[size_t(i)]);
            host_matvec_avx512(t, w_host.data(), T.row_bytes, K, nrows, x.data(),
                               y_got.data(), 1.f, false);
            double maxabs = 0, maxref = 0, maxrel = 0;
            for (int i = 0; i < nrows; ++i) {
                const double d = std::fabs(double(y_got[size_t(i)]) - double(y_ref[size_t(i)]));
                maxabs = std::max(maxabs, d);
                maxref = std::max(maxref, std::fabs(double(y_ref[size_t(i)])));
                maxrel = std::max(maxrel, d / std::max(1e-4, std::fabs(double(y_ref[size_t(i)]))));
            }
            const bool ok = maxabs <= 2e-4 * std::max(1.0, maxref) + 2e-5;
            if (!ok) ++fails;
            R.line("host_avx512 %s type=%u K=%lld N=%lld %s max_abs=%.3e max_rel=%.3e",
                   which == 0 ? "up" : "down", t, (long long)K, (long long)N,
                   ok ? "OK" : "FAIL", maxabs, maxrel);
            ++ntested;
        }
    }
    return fails;
}

// Head Q4_K SoA tile kernel bit-exactness vs the row-major fast head GEMV.
int selftest_head_soa(const M5Model& model, SelftestResult& R) {
    if (model.output.type != T_Q4_K) {
        R.line("head_soa: SKIP (output not Q4_K)");
        return 0;
    }
    const int64_t K = model.output.ne0, N = model.output.ne1;
    if ((K & 255) != 0) return 0;
    const uint64_t rb = model.output.row_bytes;
    const size_t nbytes = size_t(model.output.nbytes);
    const size_t rt = size_t((N + 63) / 64);
    const size_t soa_bytes = rt * 64 * size_t(K / 256) * 144;
    uint8_t *d_row = nullptr, *d_soa = nullptr;
    M5_CUDA_CHECK(cudaMalloc(&d_row, nbytes));
    M5_CUDA_CHECK(cudaMalloc(&d_soa, soa_bytes));
    M5_CUDA_CHECK(cudaMemcpy(d_row, model.output.data, nbytes, cudaMemcpyHostToDevice));
    fast::head_soa_repack(d_row, K, N, rb, d_soa, 0);
    M5_CUDA_CHECK(cudaDeviceSynchronize());
    int fails = 0;
    for (int M : {1, 3}) {
        std::vector<float> hx(size_t(M) * size_t(K));
        for (int t = 0; t < M; ++t)
            for (int64_t i = 0; i < K; ++i)
                hx[size_t(t) * size_t(K) + size_t(i)] =
                    std::sin(0.011f * float(i) + 0.7f * float(t)) * 1.7f;
        float *d_x = nullptr, *d_y1 = nullptr, *d_y2 = nullptr;
        M5_CUDA_CHECK(cudaMalloc(&d_x, hx.size() * 4));
        M5_CUDA_CHECK(cudaMalloc(&d_y1, size_t(M) * size_t(N) * 4));
        M5_CUDA_CHECK(cudaMalloc(&d_y2, size_t(M) * size_t(N) * 4));
        M5_CUDA_CHECK(cudaMemcpy(d_x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        fast::gemv_batch(T_Q4_K, d_row, K, N, rb, d_x, d_y1, M, false, nullptr, nullptr,
                         nullptr, nullptr, 0, 0);
        fast::q4k_soa_logits(d_soa, K, N, d_x, M, d_y2, 0);
        std::vector<float> y1(size_t(M) * size_t(N)), y2(y1.size());
        M5_CUDA_CHECK(cudaMemcpy(y1.data(), d_y1, y1.size() * 4, cudaMemcpyDeviceToHost));
        M5_CUDA_CHECK(cudaMemcpy(y2.data(), d_y2, y2.size() * 4, cudaMemcpyDeviceToHost));
        M5_CUDA_CHECK(cudaGetLastError());
        double maxd = 0.0, maxv = 0.0;
        for (size_t i = 0; i < y1.size(); ++i) {
            maxd = std::max(maxd, std::fabs(double(y1[i]) - double(y2[i])));
            maxv = std::max(maxv, std::fabs(double(y1[i])));
        }
        const bool ok = (maxd == 0.0);
        if (!ok) ++fails;
        R.line("head_soa M=%d %s max_abs=%.3e max_ref=%.3e", M, ok ? "OK" : "FAIL",
               maxd, maxv);
        cudaFree(d_x);
        cudaFree(d_y1);
        cudaFree(d_y2);
    }
    cudaFree(d_row);
    cudaFree(d_soa);
    return fails;
}

// Column-tile IQ3_S / IQ3_XXS down kernel vs row-major fast MoE down kernel.
int selftest_coltile(const M5Model& model, SelftestResult& R) {
    int fails = 0;
    bool seen_s = false, seen_xxs = false;
    for (const auto& ML : model.layers) {
        if (!ML.is_moe) continue;
        const M5Moe& M = ML.moe;
        const uint32_t type = M.down_exps.type;
        if (type != T_IQ3_S && type != T_IQ3_XXS) continue;
        if (type == T_IQ3_S && seen_s) continue;
        if (type == T_IQ3_XXS && seen_xxs) continue;
        if (!fast::ct::supported(type, M.down_exps.ne0, M.down_exps.ne1)) {
            R.line("coltile layer=%d type=%u SKIP (unsupported K/N)", ML.index, type);
            continue;
        }
        if (type == T_IQ3_S) seen_s = true;
        else seen_xxs = true;
        const int64_t K = M.down_exps.ne0, N = M.down_exps.ne1;
        const uint64_t rb = M.down_exps.row_bytes;
        const size_t down_b = size_t(M.down_exps.expert_stride());
        const int expert = 7;
        uint8_t *d_src = nullptr, *d_ct = nullptr;
        float *d_x = nullptr, *d_y1 = nullptr, *d_y2 = nullptr;
        uint64_t* d_masks = nullptr;
        uint16_t* d_cmasks = nullptr;
        M5_CUDA_CHECK(cudaMalloc(&d_src, down_b));
        M5_CUDA_CHECK(cudaMalloc(&d_ct, down_b));
        M5_CUDA_CHECK(cudaMalloc(&d_x, size_t(2) * size_t(K) * 4));
        M5_CUDA_CHECK(cudaMalloc(&d_y1, size_t(2) * size_t(N) * 4));
        M5_CUDA_CHECK(cudaMalloc(&d_y2, size_t(2) * size_t(N) * 4));
        M5_CUDA_CHECK(cudaMalloc(&d_masks, 80 * 16 * sizeof(uint64_t)));
        M5_CUDA_CHECK(cudaMalloc(&d_cmasks, 80 * 16 * 64 * sizeof(uint16_t)));
        M5_CUDA_CHECK(cudaMemcpy(
            d_src, M.down_exps.data + size_t(expert) * down_b, down_b,
            cudaMemcpyHostToDevice));
        fast::ct::repack_any(type, d_src, d_ct, K, N, rb, 0);
        std::vector<float> hx(size_t(2) * size_t(K), 0.f);
        int nz = 0;
        for (int t = 0; t < 2; ++t) {
            for (int64_t k = 0; k < K; ++k) {
                uint32_t h = uint32_t(k) * 2654435761u ^ uint32_t(t + 1) * 40503u;
                if (((h >> 13) % 100) < 14) {
                    float v = (float(int((h >> 5) & 255)) - 128.f) * 0.05f;
                    hx[size_t(t) * size_t(K) + size_t(k)] = v;
                    ++nz;
                }
            }
        }
        M5_CUDA_CHECK(cudaMemcpy(d_x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        fast::MoeArg mr{};
        mr.ngroups = 1;
        mr.K = K;
        mr.N = N;
        mr.rb = rb;
        mr.ptr[0] = d_src;
        mr.off[0] = 0;
        mr.cnt[0] = 2;
        mr.tok[0] = 0;
        mr.tok[1] = 1;
        mr.dst[0] = 0;
        mr.dst[1] = 1;
        mr.wmem[0] = 0.5f;
        mr.wmem[1] = 0.75f;
        fast::dispatch_moe<false, 2, 2>(type, mr, d_x, d_y1, 0);
        fast::MoeArg mct = mr;
        mct.ptr[0] = d_ct;
        fast::ct::moe_down_hits(type, mct, d_x, d_y2, d_masks, d_cmasks, 0);
        M5_CUDA_CHECK(cudaDeviceSynchronize());
        M5_CUDA_CHECK(cudaGetLastError());
        std::vector<float> y1(size_t(2) * size_t(N)), y2(y1.size());
        M5_CUDA_CHECK(cudaMemcpy(y1.data(), d_y1, y1.size() * 4, cudaMemcpyDeviceToHost));
        M5_CUDA_CHECK(cudaMemcpy(y2.data(), d_y2, y2.size() * 4, cudaMemcpyDeviceToHost));
        double maxd = 0.0, maxv = 0.0;
        for (size_t i = 0; i < y1.size(); ++i) {
            maxd = std::max(maxd, std::fabs(double(y1[i]) - double(y2[i])));
            maxv = std::max(maxv, std::fabs(double(y1[i])));
        }
        const bool ok = maxd <= 1e-4 * std::max(1.0, maxv) + 1e-5;
        if (!ok) ++fails;
        R.line("coltile layer=%d down_type=%u nz=%d %s max_abs=%.3e max_ref=%.3e",
               ML.index, type, nz, ok ? "OK" : "FAIL", maxd, maxv);
        cudaFree(d_src);
        cudaFree(d_ct);
        cudaFree(d_x);
        cudaFree(d_y1);
        cudaFree(d_y2);
        cudaFree(d_masks);
        cudaFree(d_cmasks);
    }
    return fails;
}

}  // namespace

int m5_gpu_selftest(const M5Model& model, std::string& report) {
    SelftestResult R;
    try {
        init_quant_tables();
        R.failures += selftest_dequant(model, R);
        R.failures += selftest_gemv(model, R);
        R.failures += selftest_norms(model, R);
        R.failures += selftest_ops(model, R);
        R.failures += selftest_gdn(model, R);
        R.failures += selftest_attention(model, R);
        R.failures += selftest_moe_batch(model, R);
        R.failures += selftest_coltile(model, R);
        R.failures += selftest_head_soa(model, R);
        R.failures += selftest_host_avx512(model, R);
        R.line("selftest: %s (%d failures)", R.failures == 0 ? "PASS" : "FAIL", R.failures);
    } catch (const std::exception& e) {
        R.line("selftest exception: %s", e.what());
        ++R.failures;
    }
    report = R.text;
    return R.failures;
}

}  // namespace m5
