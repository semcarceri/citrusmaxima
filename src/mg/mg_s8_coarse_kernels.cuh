#pragma once
// M5 speed pack — blocked s8 activation / weight producers for the coarse-group
// W8A8 INT8 Tensor-Core prefill path (mg::s8c), namespace mg::s8c.
//
// Layouts match mg_tc_s8_coarse_gemm.cuh with BN = 256 fixed for every scale
// group GN in {1, 4, 8} (G = 64, 256, 512 elements):
//   W_s8[ceil(O/128)][K/64][128][64]      int8
//   S_w [ceil(O/128)][K/(64*GN)][128]     float
//   X_s8[ceil(T/256)][K/64][256][64]      int8
//   S_x [ceil(T/256)][K/(64*GN)][256]     float
//
// Each thread owns 8 contiguous elements (one 64-element BK block = 8 adjacent
// lanes; G=256 = full warp = 4 BK blocks; G=512 = 2 warps = 8 BK blocks). Group
// absmax uses warp shuffles; GN=8 combines warp pairs through a tiny shared
// array + barrier (all threads reach the barrier uniformly, including partial
// tail iterations). The quantization arithmetic (symmetric amax/127, round to
// nearest, clamp +-127; scale = amax/127) and the float expressions feeding it
// (centered RMSNorm / attn*gate sigmoid / SwiGLU) match the M2A-Turbo probe
// (verified: WikiText-2 PPL 6.9860 fp16 / 6.9929 k8v4rot, teacher-forced
// 63/63 for G=64).
#include "mg/mg_config.h"
#include "mg/mg_quant.cuh"

#include <cuda_runtime.h>
#include <cstdint>

namespace mg {
namespace s8c {

__device__ __forceinline__ float warp_sum_f8(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Warp-local max reduction within each 8*GN-lane group for GN=1 (8 lanes) and
// GN=4 (32 lanes); for GN=8 this reduces the full warp (partial group) and the
// kernels combine the two warps of the group via shared memory.
template <int GN>
__device__ __forceinline__ float group_amax_warp(float amax) {
    static_assert(GN == 1 || GN == 4 || GN == 8, "GN must be 1, 4 or 8");
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    if constexpr (GN >= 4) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
    }
    return amax;
}

// Quantize v[8] with scale amax/127 and pack to 8 int8 bytes (LE).
__device__ __forceinline__ uint2 quant8_pack(const float v[8], float amax) {
    const float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
    uint32_t lo = 0, hi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int q = __float2int_rn(v[j] * inv);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        lo |= (uint32_t(q) & 0xFFu) << (8 * j);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int q = __float2int_rn(v[4 + j] * inv);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        hi |= (uint32_t(q) & 0xFFu) << (8 * j);
    }
    return make_uint2(lo, hi);
}

// One-shot raw GGUF -> blocked s8 weight quantizer. Grid = (ceil((K/8)/256), O)
// (O <= 65535; largest model projection O = 19968); 256 threads, one warp
// handles 32 consecutive 8-element chunks (256 contiguous elements of a row).
// Requires K % (64*GN) == 0 (all model K are multiples of 512).
template <int QT, int GN>
__global__ void __launch_bounds__(256) dequant_to_s8_blk_kernel(
    const uint8_t* __restrict__ src, int8_t* __restrict__ Ws8, float* __restrict__ Sw,
    int O, int K) {
    static_assert(GN == 1 || GN == 4 || GN == 8, "GN must be 1, 4 or 8");
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nchunk_row = K >> 3;
    const int row = int(blockIdx.y);
    const int c = int(blockIdx.x) * 256 + tid;
    const bool valid = c < nchunk_row;
    float v[8];
    float amax = 0.f;
    if (valid) {
        const int64_t elem = int64_t(row) * int64_t(K) + int64_t(c) * 8;
        cu::decode8_at<QT>(src, elem, v);
#pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(v[j]));
    }
    amax = group_amax_warp<GN>(amax);
    if constexpr (GN == 8) {
        __shared__ float smax8[8];
        if (lane == 0) smax8[warp] = amax;
        __syncthreads();
        const int w0 = warp & ~1;
        amax = fmaxf(smax8[w0], smax8[w0 | 1]);
    }
    if (!valid) return;
    const int nbk = K >> 6;
    const int nkg = nbk / GN;
    const int ot = row >> 7;
    const int r = row & 127;
    const int kb = c >> 3;
    const int off = ((ot * nbk + kb) * 128 + r) * 64 + (c & 7) * 8;
    const uint2 pk = quant8_pack(v, amax);
    *reinterpret_cast<uint2*>(Ws8 + off) = pk;
    if ((tid & (8 * GN - 1)) == 0) {
        const int kg = kb / GN;
        Sw[(ot * nkg + kg) * 128 + r] = amax / 127.f;
    }
}

// Store one 8-element chunk at token t, chunk index c (0..K/8-1) into the
// blocked X_s8/S_x layout (BN = 256) using a caller-computed group amax; the
// first thread of each 8*GN-thread group writes S_x.
template <int GN>
__device__ __forceinline__ void store_x8_scaled(int8_t* Xs8, float* Sx, int t, int c,
                                                const float v[8], float amax, int tid,
                                                int nbk, int nkg) {
    const int mt = t >> 8;
    const int r = t & 255;
    const int kb = c >> 3;  // 64-element group index
    const int off = ((mt * nbk + kb) * 256 + r) * 64 + (c & 7) * 8;
    const uint2 pk = quant8_pack(v, amax);
    *reinterpret_cast<uint2*>(Xs8 + off) = pk;
    if ((tid & (8 * GN - 1)) == 0) {
        const int kg = kb / GN;
        Sx[(mt * nkg + kg) * 256 + r] = amax / 127.f;
    }
}

// Centered RMSNorm (direct stored w) -> blocked s8. 1 CTA per token, K=kHidden.
template <int GN>
__global__ void __launch_bounds__(256) centered_rmsnorm_blk_s8_kernel(
    const float* __restrict__ x, const float* __restrict__ w, int8_t* __restrict__ Xs8,
    float* __restrict__ Sx, int T, float eps) {
    static_assert(GN == 1 || GN == 4 || GN == 8, "GN must be 1, 4 or 8");
    __shared__ float swarp[8];
    const int t = int(blockIdx.x);
    if (t >= T) return;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int kNChunks = kHidden / 8;  // 832
    constexpr int nbk = kHidden / 64;      // 104
    constexpr int nkg = nbk / GN;
    const float* xr = x + size_t(t) * kHidden;
    float4 a0[4], a1[4];
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = tid + i * 256;
        if (c < kNChunks) {
            const float4 u = *reinterpret_cast<const float4*>(xr + c * 8);
            const float4 v = *reinterpret_cast<const float4*>(xr + c * 8 + 4);
            a0[i] = u;
            a1[i] = v;
            sum += u.x * u.x + u.y * u.y + u.z * u.z + u.w * u.w;
            sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        } else {
            a0[i] = a1[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
    sum = warp_sum_f8(sum);
    if (lane == 0) swarp[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float total = (lane < 8) ? swarp[lane] : 0.f;
        total = warp_sum_f8(total);
        if (lane == 0) swarp[0] = total;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(swarp[0] / float(kHidden) + eps);
    if constexpr (GN == 8) {
        __shared__ float smax8[2][8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = tid + i * 256;
            const bool valid = c < kNChunks;
            float v[8];
            if (valid) {
                const float4 w0 = *reinterpret_cast<const float4*>(w + c * 8);
                const float4 w1 = *reinterpret_cast<const float4*>(w + c * 8 + 4);
                v[0] = a0[i].x * inv * w0.x;
                v[1] = a0[i].y * inv * w0.y;
                v[2] = a0[i].z * inv * w0.z;
                v[3] = a0[i].w * inv * w0.w;
                v[4] = a1[i].x * inv * w1.x;
                v[5] = a1[i].y * inv * w1.y;
                v[6] = a1[i].z * inv * w1.z;
                v[7] = a1[i].w * inv * w1.w;
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) v[j] = 0.f;
            }
            float amax = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(v[j]));
            amax = group_amax_warp<GN>(amax);
            if (lane == 0) smax8[i & 1][warp] = amax;
            __syncthreads();
            const int w0i = warp & ~1;
            const float gmax = fmaxf(smax8[i & 1][w0i], smax8[i & 1][w0i | 1]);
            if (valid) store_x8_scaled<GN>(Xs8, Sx, t, c, v, gmax, tid, nbk, nkg);
        }
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = tid + i * 256;
            const bool valid = c < kNChunks;
            float v[8];
            if (valid) {
                const float4 w0 = *reinterpret_cast<const float4*>(w + c * 8);
                const float4 w1 = *reinterpret_cast<const float4*>(w + c * 8 + 4);
                v[0] = a0[i].x * inv * w0.x;
                v[1] = a0[i].y * inv * w0.y;
                v[2] = a0[i].z * inv * w0.z;
                v[3] = a0[i].w * inv * w0.w;
                v[4] = a1[i].x * inv * w1.x;
                v[5] = a1[i].y * inv * w1.y;
                v[6] = a1[i].z * inv * w1.z;
                v[7] = a1[i].w * inv * w1.w;
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) v[j] = 0.f;
            }
            float amax = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(v[j]));
            amax = group_amax_warp<GN>(amax);
            if (valid) store_x8_scaled<GN>(Xs8, Sx, t, c, v, amax, tid, nbk, nkg);
        }
    }
}

// attn_out * sigmoid(gate) -> blocked s8. 1 CTA per token, K = kQDim.
template <int GN>
__global__ void __launch_bounds__(256) attn_gate_sigmoid_blk_s8_kernel(
    const float* __restrict__ attn, const float* __restrict__ gate,
    int8_t* __restrict__ Xs8, float* __restrict__ Sx, int T, int K) {
    static_assert(GN == 1 || GN == 4 || GN == 8, "GN must be 1, 4 or 8");
    const int t = int(blockIdx.x);
    if (t >= T) return;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float smax8[2][8];
    const float* ap = attn + size_t(t) * size_t(K);
    const float* gp = gate + size_t(t) * size_t(K);
    const int nbk = K >> 6;
    const int nkg = nbk / GN;
    const int nchunks = K >> 3;
    const int niter = (nchunks + 255) / 256;
    for (int it = 0; it < niter; ++it) {
        const int c = it * 256 + tid;
        const bool valid = c < nchunks;
        float v[8];
        float amax = 0.f;
        if (valid) {
            const int j = c * 8;
            const float4 a0 = *reinterpret_cast<const float4*>(ap + j);
            const float4 a1 = *reinterpret_cast<const float4*>(ap + j + 4);
            const float4 g0 = *reinterpret_cast<const float4*>(gp + j);
            const float4 g1 = *reinterpret_cast<const float4*>(gp + j + 4);
            v[0] = a0.x / (1.0f + expf(-g0.x));
            v[1] = a0.y / (1.0f + expf(-g0.y));
            v[2] = a0.z / (1.0f + expf(-g0.z));
            v[3] = a0.w / (1.0f + expf(-g0.w));
            v[4] = a1.x / (1.0f + expf(-g1.x));
            v[5] = a1.y / (1.0f + expf(-g1.y));
            v[6] = a1.z / (1.0f + expf(-g1.z));
            v[7] = a1.w / (1.0f + expf(-g1.w));
#pragma unroll
            for (int jj = 0; jj < 8; ++jj) amax = fmaxf(amax, fabsf(v[jj]));
        }
        amax = group_amax_warp<GN>(amax);
        if constexpr (GN == 8) {
            if (lane == 0) smax8[it & 1][warp] = amax;
            __syncthreads();
            const int w0 = warp & ~1;
            amax = fmaxf(smax8[it & 1][w0], smax8[it & 1][w0 | 1]);
        }
        if (valid) store_x8_scaled<GN>(Xs8, Sx, t, c, v, amax, tid, nbk, nkg);
    }
}

// SwiGLU(gate, up) -> blocked s8. 1 CTA per token, K = kFfn.
template <int GN>
__global__ void __launch_bounds__(256) swiglu_blk_s8_kernel(
    const float* __restrict__ g, const float* __restrict__ u, int8_t* __restrict__ Xs8,
    float* __restrict__ Sx, int T, int K) {
    static_assert(GN == 1 || GN == 4 || GN == 8, "GN must be 1, 4 or 8");
    const int t = int(blockIdx.x);
    if (t >= T) return;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float smax8[2][8];
    const float* gp = g + size_t(t) * size_t(K);
    const float* up = u + size_t(t) * size_t(K);
    const int nbk = K >> 6;
    const int nkg = nbk / GN;
    const int nchunks = K >> 3;
    const int niter = (nchunks + 255) / 256;
    for (int it = 0; it < niter; ++it) {
        const int c = it * 256 + tid;
        const bool valid = c < nchunks;
        float v[8];
        float amax = 0.f;
        if (valid) {
            const int j = c * 8;
            const float4 g0 = *reinterpret_cast<const float4*>(gp + j);
            const float4 g1 = *reinterpret_cast<const float4*>(gp + j + 4);
            const float4 u0 = *reinterpret_cast<const float4*>(up + j);
            const float4 u1 = *reinterpret_cast<const float4*>(up + j + 4);
            v[0] = (g0.x / (1.0f + expf(-g0.x))) * u0.x;
            v[1] = (g0.y / (1.0f + expf(-g0.y))) * u0.y;
            v[2] = (g0.z / (1.0f + expf(-g0.z))) * u0.z;
            v[3] = (g0.w / (1.0f + expf(-g0.w))) * u0.w;
            v[4] = (g1.x / (1.0f + expf(-g1.x))) * u1.x;
            v[5] = (g1.y / (1.0f + expf(-g1.y))) * u1.y;
            v[6] = (g1.z / (1.0f + expf(-g1.z))) * u1.z;
            v[7] = (g1.w / (1.0f + expf(-g1.w))) * u1.w;
#pragma unroll
            for (int jj = 0; jj < 8; ++jj) amax = fmaxf(amax, fabsf(v[jj]));
        }
        amax = group_amax_warp<GN>(amax);
        if constexpr (GN == 8) {
            if (lane == 0) smax8[it & 1][warp] = amax;
            __syncthreads();
            const int w0 = warp & ~1;
            amax = fmaxf(smax8[it & 1][w0], smax8[it & 1][w0 | 1]);
        }
        if (valid) store_x8_scaled<GN>(Xs8, Sx, t, c, v, amax, tid, nbk, nkg);
    }
}

// ---------------------------------------------------------------------------
// Drop-in launch helpers (names/signatures match the M2A-Turbo probe wiring).
// ---------------------------------------------------------------------------
template <int QT, int GN>
inline void launch_dequant_s8_qt(const uint8_t* src, int8_t* Ws8, float* Sw, int O, int K,
                                 cudaStream_t stream) {
    const int nchunks_row = K >> 3;
    const dim3 grid(unsigned((nchunks_row + 255) / 256), unsigned(O));
    dequant_to_s8_blk_kernel<QT, GN><<<grid, 256, 0, stream>>>(src, Ws8, Sw, O, K);
}

template <int GN>
inline void launch_dequant_s8_gn(uint32_t type, const uint8_t* src, int8_t* Ws8,
                                 float* Sw, int O, int K, cudaStream_t stream) {
    switch (type) {
        case T_F32: launch_dequant_s8_qt<T_F32, GN>(src, Ws8, Sw, O, K, stream); break;
        case T_F16: launch_dequant_s8_qt<T_F16, GN>(src, Ws8, Sw, O, K, stream); break;
        case T_BF16: launch_dequant_s8_qt<T_BF16, GN>(src, Ws8, Sw, O, K, stream); break;
        case T_Q8_0: launch_dequant_s8_qt<T_Q8_0, GN>(src, Ws8, Sw, O, K, stream); break;
        case T_Q2_0: launch_dequant_s8_qt<T_Q2_0, GN>(src, Ws8, Sw, O, K, stream); break;
        case T_Q2_K: launch_dequant_s8_qt<T_Q2_K, GN>(src, Ws8, Sw, O, K, stream); break;
        case T_Q3_K: launch_dequant_s8_qt<T_Q3_K, GN>(src, Ws8, Sw, O, K, stream); break;
        case T_Q4_K: launch_dequant_s8_qt<T_Q4_K, GN>(src, Ws8, Sw, O, K, stream); break;
        case T_IQ2_XXS:
            launch_dequant_s8_qt<T_IQ2_XXS, GN>(src, Ws8, Sw, O, K, stream);
            break;
        case T_IQ2_XS:
            launch_dequant_s8_qt<T_IQ2_XS, GN>(src, Ws8, Sw, O, K, stream);
            break;
        case T_IQ3_XXS:
            launch_dequant_s8_qt<T_IQ3_XXS, GN>(src, Ws8, Sw, O, K, stream);
            break;
        case T_IQ1_S:
            launch_dequant_s8_qt<T_IQ1_S, GN>(src, Ws8, Sw, O, K, stream);
            break;
        case T_IQ3_S:
            launch_dequant_s8_qt<T_IQ3_S, GN>(src, Ws8, Sw, O, K, stream);
            break;
        case T_IQ2_S:
            launch_dequant_s8_qt<T_IQ2_S, GN>(src, Ws8, Sw, O, K, stream);
            break;
        case T_IQ4_XS:
            launch_dequant_s8_qt<T_IQ4_XS, GN>(src, Ws8, Sw, O, K, stream);
            break;
        case T_IQ1_M:
            launch_dequant_s8_qt<T_IQ1_M, GN>(src, Ws8, Sw, O, K, stream);
            break;
        default: break;
    }
}

inline void launch_dequant_s8_blk(uint32_t type, const uint8_t* src, int8_t* Ws8,
                                  float* Sw, int O, int K, int group,
                                  cudaStream_t stream) {
    if (group == 64)
        launch_dequant_s8_gn<1>(type, src, Ws8, Sw, O, K, stream);
    else if (group == 256)
        launch_dequant_s8_gn<4>(type, src, Ws8, Sw, O, K, stream);
    else if (group == 512)
        launch_dequant_s8_gn<8>(type, src, Ws8, Sw, O, K, stream);
}

inline void launch_attn_norm_s8(int group, const float* x, const float* w, int8_t* Xs8,
                                float* Sx, int T, cudaStream_t stream) {
    if (group == 64)
        centered_rmsnorm_blk_s8_kernel<1><<<T, 256, 0, stream>>>(x, w, Xs8, Sx, T,
                                                                 kEpsPre);
    else if (group == 256)
        centered_rmsnorm_blk_s8_kernel<4><<<T, 256, 0, stream>>>(x, w, Xs8, Sx, T,
                                                                 kEpsPre);
    else if (group == 512)
        centered_rmsnorm_blk_s8_kernel<8><<<T, 256, 0, stream>>>(x, w, Xs8, Sx, T,
                                                                 kEpsPre);
}

inline void launch_attn_gate_s8(int group, const float* attn, const float* gate,
                                int8_t* Xs8, float* Sx, int T, int K,
                                cudaStream_t stream) {
    if (group == 64)
        attn_gate_sigmoid_blk_s8_kernel<1><<<T, 256, 0, stream>>>(attn, gate, Xs8, Sx, T,
                                                                 K);
    else if (group == 256)
        attn_gate_sigmoid_blk_s8_kernel<4><<<T, 256, 0, stream>>>(attn, gate, Xs8, Sx, T,
                                                                 K);
    else if (group == 512)
        attn_gate_sigmoid_blk_s8_kernel<8><<<T, 256, 0, stream>>>(attn, gate, Xs8, Sx, T,
                                                                 K);
}

inline void launch_swiglu_s8(int group, const float* g, const float* u, int8_t* Xs8,
                             float* Sx, int T, int K, cudaStream_t stream) {
    if (group == 64)
        swiglu_blk_s8_kernel<1><<<T, 256, 0, stream>>>(g, u, Xs8, Sx, T, K);
    else if (group == 256)
        swiglu_blk_s8_kernel<4><<<T, 256, 0, stream>>>(g, u, Xs8, Sx, T, K);
    else if (group == 512)
        swiglu_blk_s8_kernel<8><<<T, 256, 0, stream>>>(g, u, Xs8, Sx, T, K);
}

}  // namespace s8c
}  // namespace mg
