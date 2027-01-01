// Fast exact attention / DSA indexer kernels for M5 (stream 0).
// - idx_score_fast: one warp per key, reads idx_cache once for all 4 heads
//   (bit-exact to idx_score_kernel); batch variant shares key read across M.
// - idx_select_topk_fast: multi-block exact deterministic radix top-k
//   (same packed (float,~idx) key ordering as idx_select_topk_kernel) +
//   in-place ascending bitonic sort; n>k.
// - attn_split_half_fast: fp16 KV gather online-softmax exact copy of
//   attn_split_kernel_half with branchless-order-preserving single expf per
//   key (expf(0)=1 exact -> bit-identical) and coalesced half2 loads.
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <stdexcept>

namespace m5 { namespace fast { namespace attn {

constexpr int kHeadDim = 256;
constexpr int kKVDim = 512;
constexpr int kQHeads = 16;
constexpr int kAttnPartStride = kHeadDim + 2;
constexpr int kIdxHeads = 4;
constexpr int kIdxDim = 128;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

template <int M>
__global__ void __launch_bounds__(256) idx_score_batch_kernel(
    const float* __restrict__ idx_cache, const float* __restrict__ qi,
    const float* __restrict__ iw, float* __restrict__ scores, int n, int stride_n) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int wg = blockIdx.x * 8 + warp;
    const int wstride = gridDim.x * 8;
    float4 qv[M][kIdxHeads];
#pragma unroll
    for (int t = 0; t < M; ++t)
#pragma unroll
        for (int h = 0; h < kIdxHeads; ++h)
            qv[t][h] = *reinterpret_cast<const float4*>(
                qi + (int64_t(t) * kIdxHeads + h) * kIdxDim + lane * 4);
    float iwv[M][kIdxHeads];
#pragma unroll
    for (int t = 0; t < M; ++t)
#pragma unroll
        for (int h = 0; h < kIdxHeads; ++h) iwv[t][h] = iw[t * kIdxHeads + h];
    for (int j = wg; j < n; j += wstride) {
        const float4 k4 = *reinterpret_cast<const float4*>(idx_cache + size_t(j) * kIdxDim + lane * 4);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            float s[kIdxHeads];
#pragma unroll
            for (int h = 0; h < kIdxHeads; ++h) {
                float a = 0.f;
                a = fmaf(qv[t][h].x, k4.x, a);
                a = fmaf(qv[t][h].y, k4.y, a);
                a = fmaf(qv[t][h].z, k4.z, a);
                a = fmaf(qv[t][h].w, k4.w, a);
                s[h] = warp_sum(a);
            }
            if (lane == 0) {
                float sc = 0.f;
#pragma unroll
                for (int h = 0; h < kIdxHeads; ++h)
                    if (s[h] > 0.f) sc += iwv[t][h] * s[h];
                scores[size_t(t) * stride_n + j] = sc;
            }
        }
    }
}

inline void idx_score_batch_fast(const float* idx_cache, const float* qi,
                                 const float* iw, float* scores, int n, int M,
                                 int stride_n = 0, cudaStream_t stream = 0) {
    if (M <= 0 || n <= 0) return;
    if (stride_n <= 0) stride_n = n;
    int blocks = (n + 7) / 8;
    if (blocks > 2048) blocks = 2048;
    if (M == 1) idx_score_batch_kernel<1><<<blocks, 256, 0, stream>>>(idx_cache, qi, iw, scores, n, stride_n);
    else if (M == 2) idx_score_batch_kernel<2><<<blocks, 256, 0, stream>>>(idx_cache, qi, iw, scores, n, stride_n);
    else if (M == 3) idx_score_batch_kernel<3><<<blocks, 256, 0, stream>>>(idx_cache, qi, iw, scores, n, stride_n);
    else if (M == 4) idx_score_batch_kernel<4><<<blocks, 256, 0, stream>>>(idx_cache, qi, iw, scores, n, stride_n);
    else if (M <= 8) {
        // Rows 5..8 are processed as two M=4 launches (buffers are padded to
        // kMaxBatch rows), avoiding a register-spilling M>4 template.
        idx_score_batch_kernel<4><<<blocks, 256, 0, stream>>>(idx_cache, qi, iw, scores, n, stride_n);
        idx_score_batch_kernel<4><<<blocks, 256, 0, stream>>>(
            idx_cache, qi + int64_t(4) * kIdxHeads * kIdxDim, iw + 4 * kIdxHeads,
            scores + size_t(4) * size_t(stride_n), n, stride_n);
    } else {
        throw std::runtime_error("idx_score_batch_fast: M>8");
    }
}
inline void idx_score_fast(const float* idx_cache, const float* qi, const float* iw,
                           float* scores, int n, cudaStream_t stream = 0) {
    idx_score_batch_fast(idx_cache, qi, iw, scores, n, 1, n, stream);
}

// ---------------- deterministic exact top-k ----------------
__device__ __forceinline__ uint64_t idx_key(float f, int idx) {
    uint32_t b = __float_as_uint(f);
    if ((b & 0x7fffffffu) == 0) b = 0u;
    const uint32_t k = b ^ ((b & 0x80000000u) ? 0xffffffffu : 0x80000000u);
    return (uint64_t(k) << 32) | uint64_t(0xffffffffu - uint32_t(idx));
}
struct TopkWorkspace {
    uint32_t hist[256];
    uint64_t state[2];
    uint32_t count;
    uint32_t done;       // fused-pass block arrival counter
    uint32_t sort_done;  // fused compact/sort block arrival counter
    uint32_t pad;
};
inline TopkWorkspace* topk_ws() {
    static TopkWorkspace* p = nullptr;
    if (!p) {
        cudaError_t e = cudaMalloc(&p, sizeof(TopkWorkspace));
        if (e == cudaSuccess) e = cudaMemset(p, 0, sizeof(TopkWorkspace));
        if (e != cudaSuccess) { p = nullptr; throw std::runtime_error("topk ws alloc"); }
    }
    return p;
}
__global__ void topk_init_kernel(TopkWorkspace* ws, uint64_t k) {
    if (threadIdx.x == 0) { ws->state[0] = 0; ws->state[1] = k; ws->count = 0; }
}
__global__ void __launch_bounds__(256) topk_hist_kernel(
    const float* __restrict__ scores, int n, int shift, TopkWorkspace* ws) {
    __shared__ uint32_t sh[256];
    const int tid = threadIdx.x;
    sh[tid] = 0;
    __syncthreads();
    const uint64_t prefix = ws->state[0];
    for (int j = blockIdx.x * 256 + tid; j < n; j += gridDim.x * 256) {
        const uint64_t key = idx_key(scores[j], j);
        const bool match = (shift == 56) || ((key >> (shift + 8)) == (prefix >> (shift + 8)));
        if (match) atomicAdd(&sh[uint32_t((key >> shift) & 0xFFu)], 1u);
    }
    __syncthreads();
    if (sh[tid]) atomicAdd(&ws->hist[tid], sh[tid]);
}
__global__ void topk_choose_kernel(int shift, TopkWorkspace* ws) {
    if (threadIdx.x != 0) return;
    const uint64_t prefix = ws->state[0];
    const uint64_t remaining = ws->state[1];
    uint64_t cum = 0;
    for (int b = 255; b >= 0; --b) {
        const uint64_t c = ws->hist[b];
        if (cum + c >= remaining) {
            ws->state[0] = prefix | (uint64_t(b) << shift);
            ws->state[1] = remaining - cum;
            break;
        }
        cum += c;
    }
}
__global__ void __launch_bounds__(256) topk_compact_kernel(
    const float* __restrict__ scores, int n, TopkWorkspace* ws, int32_t* out_idx) {
    const uint64_t cut = ws->state[0];
    for (int j = blockIdx.x * 256 + threadIdx.x; j < n; j += gridDim.x * 256) {
        const uint64_t key = idx_key(scores[j], j);
        if (key >= cut) {
            const uint32_t pos = atomicAdd(&ws->count, 1u);
            out_idx[pos] = j;
        }
    }
}
__global__ void __launch_bounds__(256) topk_sort_kernel(int32_t* out_idx, int k) {
    extern __shared__ int32_t si[];
    const int tid = threadIdx.x;
    for (int i = tid; i < k; i += 256) si[i] = out_idx[i];
    __syncthreads();
    for (int size = 2; size <= k; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < k; i += 256) {
                const int ixj = i ^ stride;
                if (ixj > i) {
                    const bool asc = ((i & size) == 0);
                    const int a = si[i], b = si[ixj];
                    if ((a > b) == asc) { si[i] = b; si[ixj] = a; }
                }
            }
            __syncthreads();
        }
    }
    for (int i = tid; i < k; i += 256) out_idx[i] = si[i];
}
__global__ void __launch_bounds__(256) topk_single_kernel(
    const float* __restrict__ scores, int n, int k, int32_t* __restrict__ out_idx) {
    extern __shared__ int32_t smem_s[];
    uint32_t* hist = reinterpret_cast<uint32_t*>(smem_s);
    int32_t* sh_idx = smem_s + 256;
    __shared__ uint32_t sel_count;
    __shared__ uint64_t sh_prefix, sh_remaining;
    const int tid = threadIdx.x;
    if (tid == 0) { sh_prefix = 0; sh_remaining = uint64_t(k); }
    __syncthreads();
    for (int shift = 56; shift >= 0; shift -= 8) {
        if (tid < 256) hist[tid] = 0;
        __syncthreads();
        const uint64_t prefix = sh_prefix;
        for (int j = tid; j < n; j += blockDim.x) {
            const uint64_t key = idx_key(scores[j], j);
            const bool match = (shift == 56) || ((key >> (shift + 8)) == (prefix >> (shift + 8)));
            if (match) atomicAdd(&hist[uint32_t((key >> shift) & 0xFFu)], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            uint64_t cum = 0; const uint64_t remaining = sh_remaining;
            for (int b = 255; b >= 0; --b) {
                const uint64_t c = hist[b];
                if (cum + c >= remaining) { sh_prefix = prefix | (uint64_t(b) << shift); sh_remaining = remaining - cum; break; }
                cum += c;
            }
        }
        __syncthreads();
    }
    const uint64_t cut_key = sh_prefix;
    if (tid == 0) sel_count = 0;
    __syncthreads();
    for (int j = tid; j < n; j += blockDim.x) {
        uint64_t key = idx_key(scores[j], j);
        if (key >= cut_key) { uint32_t pos = atomicAdd(&sel_count, 1u); out_idx[pos] = j; }
    }
    __syncthreads();
    for (int i = tid; i < k; i += blockDim.x) sh_idx[i] = out_idx[i];
    __syncthreads();
    for (int size = 2; size <= k; size <<= 1)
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
    for (int i = tid; i < k; i += blockDim.x) out_idx[i] = sh_idx[i];
}
// ---------------------------------------------------------------------------
// Batched deterministic top-k across M verify rows (row t has n = n0 + t
// valid score entries at stride_n; keys >= n are ignored). Same packed
// (float-key, ~index) ordering and ascending index output as single-row.
// ---------------------------------------------------------------------------
inline TopkWorkspace* topk_ws_batch() {
    static TopkWorkspace* p = nullptr;
    if (!p) {
        cudaError_t e = cudaMalloc(&p, 8 * sizeof(TopkWorkspace));
        if (e == cudaSuccess) e = cudaMemset(p, 0, 8 * sizeof(TopkWorkspace));
        if (e != cudaSuccess) {
            p = nullptr;
            throw std::runtime_error("topk batch ws alloc");
        }
    }
    return p;
}
__global__ void topk_init_m_kernel(TopkWorkspace* ws, uint64_t k, int M) {
    const int t = blockIdx.x;
    if (t >= M || threadIdx.x != 0) return;
    ws[t].state[0] = 0;
    ws[t].state[1] = k;
    ws[t].count = 0;
}
__global__ void topk_zero_hist_m_kernel(TopkWorkspace* ws, int M) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    if (t >= M || tid >= 256) return;
    ws[t].hist[tid] = 0;
}
__global__ void topk_zero_count_m_kernel(TopkWorkspace* ws, int M) {
    const int t = blockIdx.x;
    if (t >= M || threadIdx.x != 0) return;
    ws[t].count = 0;
}
__global__ void __launch_bounds__(256) topk_hist_m_kernel(
    const float* __restrict__ scores, int n0, int stride_n, int shift,
    TopkWorkspace* ws, int M) {
    const int t = blockIdx.y;
    if (t >= M) return;
    const int n = n0 + t;
    __shared__ uint32_t sh[256];
    const int tid = threadIdx.x;
    sh[tid] = 0;
    __syncthreads();
    const uint64_t prefix = ws[t].state[0];
    const float* sc = scores + size_t(t) * size_t(stride_n);
    for (int j = blockIdx.x * 256 + tid; j < n; j += gridDim.x * 256) {
        const uint64_t key = idx_key(sc[j], j);
        const bool match = (shift == 56) || ((key >> (shift + 8)) == (prefix >> (shift + 8)));
        if (match) atomicAdd(&sh[uint32_t((key >> shift) & 0xFFu)], 1u);
    }
    __syncthreads();
    if (sh[tid]) atomicAdd(&ws[t].hist[tid], sh[tid]);
}
__global__ void topk_choose_m_kernel(int shift, TopkWorkspace* ws, int M) {
    const int t = blockIdx.x;
    if (t >= M || threadIdx.x != 0) return;
    const uint64_t prefix = ws[t].state[0];
    const uint64_t remaining = ws[t].state[1];
    uint64_t cum = 0;
    for (int b = 255; b >= 0; --b) {
        const uint64_t c = ws[t].hist[b];
        if (cum + c >= remaining) {
            ws[t].state[0] = prefix | (uint64_t(b) << shift);
            ws[t].state[1] = remaining - cum;
            break;
        }
        cum += c;
    }
}
__global__ void __launch_bounds__(256) topk_compact_m_kernel(
    const float* __restrict__ scores, int n0, int stride_n, TopkWorkspace* ws,
    int32_t* __restrict__ out_b, int k, int M) {
    const int t = blockIdx.y;
    if (t >= M) return;
    const int n = n0 + t;
    const uint64_t cut = ws[t].state[0];
    const float* sc = scores + size_t(t) * size_t(stride_n);
    int32_t* out = out_b + size_t(t) * size_t(k);
    for (int j = blockIdx.x * 256 + threadIdx.x; j < n; j += gridDim.x * 256) {
        const uint64_t key = idx_key(sc[j], j);
        if (key >= cut) {
            const uint32_t pos = atomicAdd(&ws[t].count, 1u);
            out[pos] = j;
        }
    }
}
__global__ void __launch_bounds__(256) topk_sort_m_kernel(int32_t* __restrict__ out_b,
                                                          int k, int M) {
    extern __shared__ int32_t si[];
    const int t = blockIdx.x;
    if (t >= M) return;
    int32_t* out = out_b + size_t(t) * size_t(k);
    const int tid = threadIdx.x;
    for (int i = tid; i < k; i += 256) si[i] = out[i];
    __syncthreads();
    for (int size = 2; size <= k; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < k; i += 256) {
                const int ixj = i ^ stride;
                if (ixj > i) {
                    const bool asc = ((i & size) == 0);
                    const int a = si[i], b = si[ixj];
                    if ((a > b) == asc) { si[i] = b; si[ixj] = a; }
                }
            }
            __syncthreads();
        }
    }
    for (int i = tid; i < k; i += 256) out[i] = si[i];
}
__global__ void __launch_bounds__(256) topk_single_m_kernel(
    const float* __restrict__ scores, int n0, int k, int stride_n,
    int32_t* __restrict__ out_b, int M) {
    extern __shared__ int32_t smem_s[];
    uint32_t* hist = reinterpret_cast<uint32_t*>(smem_s);
    int32_t* sh_idx = smem_s + 256;
    __shared__ uint32_t sel_count;
    __shared__ uint64_t sh_prefix, sh_remaining;
    const int t = blockIdx.x;
    if (t >= M) return;
    const int n = n0 + t;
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
            const uint64_t key = idx_key(sc[j], j);
            const bool match = (shift == 56) || ((key >> (shift + 8)) == (prefix >> (shift + 8)));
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
        const uint64_t key = idx_key(sc[j], j);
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
// ---------------------------------------------------------------------------
// Fused radix top-k for long contexts (n >= 32768): one launch per radix byte
// (8 total) instead of three (zero+hist+choose), plus one fused compact+sort
// launch (instead of compact then sort): 9 launches per row instead of 28.
// Exact same packed-key ordering and ascending-index output as the multi-
// launch path, so d_sel_ is bit-identical.
//
// Workspace invariants maintained across kernels/calls: hist[] is zero before
// the shift=56 pass and zero after every pass; done/sort_done are zero outside
// the arrival window; count is zero after compact/sort. The workspace is
// cudaMemset(0) at allocation.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) topk_init_fused_m_kernel(TopkWorkspace* ws,
                                                                int M) {
    const int t = int(blockIdx.x);
    if (t >= M) return;
    const int tid = int(threadIdx.x);
    ws[t].hist[tid] = 0;
    if (tid == 0) {
        ws[t].count = 0;
        ws[t].done = 0;
        ws[t].sort_done = 0;
        ws[t].state[0] = 0;
        ws[t].state[1] = 0;
    }
}

template <bool FIRST>
__global__ void __launch_bounds__(256) topk_pass_fused_m_kernel(
    const float* __restrict__ scores, int n0, int stride_n, int shift, uint64_t k,
    TopkWorkspace* ws, int M) {
    const int t = blockIdx.y;
    if (t >= M) return;
    const int tid = int(threadIdx.x);
    const int n = n0 + t;
    __shared__ uint32_t sh[256];
    __shared__ uint32_t sh_last;
    sh[tid] = 0;
    __syncthreads();
    uint64_t prefix = 0;
    uint64_t remaining = k;
    if (!FIRST) {
        prefix = ws[t].state[0];
        remaining = ws[t].state[1];
    }
    const float* sc = scores + size_t(t) * size_t(stride_n);
    const int gstride = int(gridDim.x) * 256;
    for (int j = int(blockIdx.x) * 256 + tid; j < n; j += gstride) {
        const uint64_t key = idx_key(sc[j], j);
        if (FIRST) {
            atomicAdd(&sh[uint32_t((key >> shift) & 0xFFu)], 1u);
        } else if ((key >> (shift + 8)) == (prefix >> (shift + 8))) {
            atomicAdd(&sh[uint32_t((key >> shift) & 0xFFu)], 1u);
        }
    }
    __syncthreads();
    if (sh[tid]) atomicAdd(&ws[t].hist[tid], sh[tid]);
    __threadfence();
    if (tid == 0) {
        const uint32_t ticket = atomicAdd(&ws[t].done, 1u);
        sh_last = (ticket == gridDim.x - 1u) ? 1u : 0u;
    }
    __syncthreads();
    if (sh_last) {
        __threadfence();
        if (tid == 0) {
            uint64_t cum = 0;
            uint64_t rem = remaining;
            for (int b = 255; b >= 0; --b) {
                const uint64_t c = ws[t].hist[b];
                if (cum + c >= rem) {
                    ws[t].state[0] = prefix | (uint64_t(b) << shift);
                    ws[t].state[1] = rem - cum;
                    break;
                }
                cum += c;
            }
            ws[t].done = 0;
        }
        __syncthreads();
        ws[t].hist[tid] = 0;
        __threadfence();
    }
}

__global__ void __launch_bounds__(256) topk_compact_sort_m_kernel(
    const float* __restrict__ scores, int n0, int stride_n, TopkWorkspace* ws,
    int32_t* __restrict__ out_b, int k, int M) {
    const int t = blockIdx.y;
    if (t >= M) return;
    const int tid = int(threadIdx.x);
    const int n = n0 + t;
    const uint64_t cut = ws[t].state[0];
    const float* sc = scores + size_t(t) * size_t(stride_n);
    int32_t* out = out_b + size_t(t) * size_t(k);
    __shared__ uint32_t sh_last;
    const int gstride = int(gridDim.x) * 256;
    for (int j = int(blockIdx.x) * 256 + tid; j < n; j += gstride) {
        const uint64_t key = idx_key(sc[j], j);
        if (key >= cut) {
            const uint32_t pos = atomicAdd(&ws[t].count, 1u);
            out[pos] = j;
        }
    }
    __threadfence();
    if (tid == 0) {
        const uint32_t ticket = atomicAdd(&ws[t].sort_done, 1u);
        sh_last = (ticket == gridDim.x - 1u) ? 1u : 0u;
    }
    __syncthreads();
    if (sh_last) {
        __threadfence();
        extern __shared__ int32_t si[];
        for (int i = tid; i < k; i += 256) si[i] = out[i];
        __syncthreads();
        for (int size = 2; size <= k; size <<= 1) {
            for (int stride = size >> 1; stride > 0; stride >>= 1) {
                for (int i = tid; i < k; i += 256) {
                    const int ixj = i ^ stride;
                    if (ixj > i) {
                        const bool asc = ((i & size) == 0);
                        const int a = si[i], b = si[ixj];
                        if ((a > b) == asc) { si[i] = b; si[ixj] = a; }
                    }
                }
                __syncthreads();
            }
        }
        for (int i = tid; i < k; i += 256) out[i] = si[i];
        __syncthreads();
        if (tid == 0) {
            ws[t].count = 0;
            ws[t].sort_done = 0;
        }
    }
}

inline void idx_select_topk_batch_fast(const float* scores, int n0, int M, int k,
                                       int stride_n, int32_t* out_b,
                                       cudaStream_t stream = 0) {
    if (M <= 0 || k <= 0 || n0 <= 0) return;
    if (stride_n <= 0) stride_n = n0 + M - 1;
    const int nmax = n0 + M - 1;
    if (nmax < 32768) {
        const size_t sm = size_t(256 + k) * sizeof(int32_t);
        topk_single_m_kernel<<<M, 256, sm, stream>>>(scores, n0, k, stride_n, out_b, M);
        return;
    }
    TopkWorkspace* ws = topk_ws_batch();
    int blocks = (nmax + 255) / 256;
    if (blocks > 256) blocks = 256;
    dim3 g(blocks, M);
    // Self-contained workspace reset (safe even if a legacy kernel path left
    // hist/count/done from a prior capture/eager fallback).
    topk_init_fused_m_kernel<<<M, 256, 0, stream>>>(ws, M);
    topk_pass_fused_m_kernel<true><<<g, 256, 0, stream>>>(scores, n0, stride_n, 56,
                                                         uint64_t(k), ws, M);
    for (int shift = 48; shift >= 0; shift -= 8)
        topk_pass_fused_m_kernel<false><<<g, 256, 0, stream>>>(
            scores, n0, stride_n, shift, uint64_t(k), ws, M);
    topk_compact_sort_m_kernel<<<dim3(blocks, M), 256, size_t(k) * sizeof(int32_t),
                                 stream>>>(scores, n0, stride_n, ws, out_b, k, M);
}

inline void idx_select_topk_fast(const float* scores, int n, int k, int32_t* out_idx,
                                 cudaStream_t stream = 0) {
    if (n <= 0 || k <= 0) return;
    if (n <= k) { // identity selection sorted ascending
        // fill 0..n-1 (engine only calls for n>k)
        cudaMemsetAsync(out_idx, 0, 0, stream);
        throw std::runtime_error("idx_select_topk_fast requires n > k");
    }
    if (n < 32768) {
        const size_t sm = size_t(256 + k) * sizeof(int32_t);
        topk_single_kernel<<<1, 256, sm, stream>>>(scores, n, k, out_idx);
        return;
    }
    idx_select_topk_batch_fast(scores, n, 1, k, n, out_idx, stream);
}

// ---------------- fp16 KV attention ----------------
__global__ void __launch_bounds__(32) attn_split_half_fast_kernel(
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
    constexpr float scale = 1.0f / 16.0f;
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
        dot = warp_sum(dot);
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
inline void attn_split_half_fast(const __half* kv, const int32_t* sel, int nsel,
                                 const float* q, float* part, int S, cudaStream_t stream = 0) {
    attn_split_half_fast_kernel<<<kQHeads * S, 32, 0, stream>>>(kv, sel, nsel, q, part, S);
}
__global__ void __launch_bounds__(256) attn_combine_fast_kernel(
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
inline void attn_combine_fast(const float* part, int S, float* out, cudaStream_t stream = 0) {
    attn_combine_fast_kernel<<<kQHeads, 256, 0, stream>>>(part, S, out);
}

} } }  // namespace m5::fast::attn
