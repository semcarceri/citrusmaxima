#pragma once
// Muse Glimmer 1.5 CUDA kernels: exact GGUF dequant (to f32/f16), norms,
// QK-norm/RoPE, sigmoid gate, SwiGLU, quantized GEMV (M=1), GQA attention
// (prefill split=1 / decode split-K), k8v4rot KV quantize/expand, lm_head
// epilogue softcap/argmax.
#include "mg/mg_config.h"
#include "mg/mg_quant.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <math_constants.h>

namespace mg {
namespace cu {

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ void unpack8_half_u4(const uint4& raw, float* v) {
    const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
    const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
    v[0] = p0.x; v[1] = p0.y;
    v[2] = p1.x; v[3] = p1.y;
    v[4] = p2.x; v[5] = p2.y;
    v[6] = p3.x; v[7] = p3.y;
}
__device__ __forceinline__ uint4 pack8_half_u4(const float* v) {
    uint4 o;
    const __half2 h0 = __floats2half2_rn(v[0], v[1]);
    const __half2 h1 = __floats2half2_rn(v[2], v[3]);
    const __half2 h2 = __floats2half2_rn(v[4], v[5]);
    const __half2 h3 = __floats2half2_rn(v[6], v[7]);
    o.x = *reinterpret_cast<const uint32_t*>(&h0);
    o.y = *reinterpret_cast<const uint32_t*>(&h1);
    o.z = *reinterpret_cast<const uint32_t*>(&h2);
    o.w = *reinterpret_cast<const uint32_t*>(&h3);
    return o;
}

__device__ __forceinline__ float warp_sum_f(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// ---------------------------------------------------------------------------
// dequantization
// ---------------------------------------------------------------------------
template <int QT>
__global__ void __launch_bounds__(256) dequant_to_f32_kernel(const uint8_t* __restrict__ src,
                                                             int64_t nelems,
                                                             float* __restrict__ dst) {
    const int64_t chunk = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t elem = chunk * 8;
    if (elem >= nelems) return;
    float v[8];
    decode8_at<QT>(src, elem, v);
#pragma unroll
    for (int k = 0; k < 8; ++k) dst[elem + k] = v[k];
}

template <int QT>
__global__ void __launch_bounds__(256) dequant_to_f16_kernel(const uint8_t* __restrict__ src,
                                                             int64_t nelems,
                                                             __half* __restrict__ dst) {
    const int64_t chunk = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t elem = chunk * 8;
    if (elem >= nelems) return;
    float v[8];
    decode8_at<QT>(src, elem, v);
    const uint4 packed = pack8_half_u4(v);
    *reinterpret_cast<uint4*>(dst + elem) = packed;
}

// ---------------------------------------------------------------------------
// M2A blocked-layout producers (prefill TC GEMM path).
// Layouts: Wblk[ceil(O/128)][K/32][128][32] half, Xblk[ceil(T/256)][K/32][256][32]
// half. Each 16-byte store is 8 contiguous elements inside one 32-element k
// block; K is a multiple of 32 for all model matrices.
// ---------------------------------------------------------------------------
template <int QT>
__global__ void __launch_bounds__(256) dequant_to_f16_blocked_kernel(
    const uint8_t* __restrict__ src, __half* __restrict__ dst, int O, int K) {
    const int row = int(blockIdx.y);
    if (row >= O) return;
    const int col = (int(blockIdx.x) * 256 + int(threadIdx.x)) * 8;
    if (col >= K) return;
    const int64_t elem = int64_t(row) * int64_t(K) + int64_t(col);
    float v[8];
    decode8_at<QT>(src, elem, v);
    const uint4 packed = pack8_half_u4(v);
    const int nbk = K >> 5;
    const size_t ot = size_t(row >> 7);
    const size_t r = size_t(row & 127);
    const size_t off = ((ot * size_t(nbk) + size_t(col >> 5)) * 128 + r) * 32 +
                       size_t(col & 31);
    *reinterpret_cast<uint4*>(dst + off) = packed;
}

// Centered RMSNorm (direct stored w) -> blocked fp16 [ceil(T/256)][K/32][256][32].
// Single read of x (register-cached 8-float chunks; K = kHidden = 6656).
__global__ void __launch_bounds__(256) centered_rmsnorm_blk_kernel(
    const float* __restrict__ x, const float* __restrict__ w, __half* __restrict__ out,
    int T, int K, float eps) {
    __shared__ float swarp[8];
    const int t = int(blockIdx.x);
    if (t >= T) return;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* xr = x + size_t(t) * kHidden;
    constexpr int kNChunks = kHidden / 8;  // 832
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
        }
    }
    sum = warp_sum_f(sum);
    if (lane == 0) swarp[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float total = (lane < 8) ? swarp[lane] : 0.f;
        total = warp_sum_f(total);
        if (lane == 0) swarp[0] = total;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(swarp[0] / float(kHidden) + eps);
    const int nbk = kHidden >> 5;
    const size_t mt = size_t(t >> 8);
    const size_t r = size_t(t & 255);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = tid + i * 256;
        if (c < kNChunks) {
            const float4 w0 = *reinterpret_cast<const float4*>(w + c * 8);
            const float4 w1 = *reinterpret_cast<const float4*>(w + c * 8 + 4);
            float v[8];
            v[0] = a0[i].x * inv * w0.x;
            v[1] = a0[i].y * inv * w0.y;
            v[2] = a0[i].z * inv * w0.z;
            v[3] = a0[i].w * inv * w0.w;
            v[4] = a1[i].x * inv * w1.x;
            v[5] = a1[i].y * inv * w1.y;
            v[6] = a1[i].z * inv * w1.z;
            v[7] = a1[i].w * inv * w1.w;
            const uint4 pk = pack8_half_u4(v);
            const int col = c * 8;
            const size_t off = ((mt * size_t(nbk) + size_t(col >> 5)) * 256 + r) * 32 +
                               size_t(col & 31);
            *reinterpret_cast<uint4*>(out + off) = pk;
        }
    }
}

// Final direct-weight RMSNorm -> optional row-major f32 + blocked fp16
// (single read of x, register-cached 8-float chunks; K = kHidden = 6656).
__global__ void __launch_bounds__(256) final_norm_blk_kernel(
    const float* __restrict__ x, const float* __restrict__ w, int T, int K, float eps,
    float* __restrict__ out_f32, __half* __restrict__ out_f16) {
    __shared__ float swarp[8];
    const int t = int(blockIdx.x);
    if (t >= T) return;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* xr = x + size_t(t) * kHidden;
    constexpr int kNChunks = kHidden / 8;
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
        }
    }
    sum = warp_sum_f(sum);
    if (lane == 0) swarp[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float total = (lane < 8) ? swarp[lane] : 0.f;
        total = warp_sum_f(total);
        if (lane == 0) swarp[0] = total;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(swarp[0] / float(kHidden) + eps);
    const int nbk = kHidden >> 5;
    const size_t mt = size_t(t >> 8);
    const size_t r = size_t(t & 255);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = tid + i * 256;
        if (c < kNChunks) {
            const float4 w0 = *reinterpret_cast<const float4*>(w + c * 8);
            const float4 w1 = *reinterpret_cast<const float4*>(w + c * 8 + 4);
            float v[8];
            v[0] = a0[i].x * inv * w0.x;
            v[1] = a0[i].y * inv * w0.y;
            v[2] = a0[i].z * inv * w0.z;
            v[3] = a0[i].w * inv * w0.w;
            v[4] = a1[i].x * inv * w1.x;
            v[5] = a1[i].y * inv * w1.y;
            v[6] = a1[i].z * inv * w1.z;
            v[7] = a1[i].w * inv * w1.w;
            if (out_f32) {
                *reinterpret_cast<float4*>(out_f32 + size_t(t) * size_t(kHidden) + c * 8) =
                    make_float4(v[0], v[1], v[2], v[3]);
                *reinterpret_cast<float4*>(out_f32 + size_t(t) * size_t(kHidden) + c * 8 +
                                           4) = make_float4(v[4], v[5], v[6], v[7]);
            }
            if (out_f16) {
                const uint4 pk = pack8_half_u4(v);
                const int col = c * 8;
                const size_t off =
                    ((mt * size_t(nbk) + size_t(col >> 5)) * 256 + r) * 32 + size_t(col & 31);
                *reinterpret_cast<uint4*>(out_f16 + off) = pk;
            }
        }
    }
}

// attn_out * sigmoid(gate) -> blocked fp16 [ceil(T/256)][K/32][256][32].
__global__ void __launch_bounds__(256) attn_gate_sigmoid_blk_kernel(
    const float* __restrict__ attn, const float* __restrict__ gate,
    __half* __restrict__ out, int T, int K) {
    const int t = int(blockIdx.x);
    if (t >= T) return;
    const int tid = int(threadIdx.x);
    const float* ap = attn + size_t(t) * size_t(K);
    const float* gp = gate + size_t(t) * size_t(K);
    const int nbk = K >> 5;
    const size_t mt = size_t(t >> 8);
    const size_t r = size_t(t & 255);
    for (int j = tid * 8; j < K; j += 2048) {
        const float4 a0 = *reinterpret_cast<const float4*>(ap + j);
        const float4 a1 = *reinterpret_cast<const float4*>(ap + j + 4);
        const float4 g0 = *reinterpret_cast<const float4*>(gp + j);
        const float4 g1 = *reinterpret_cast<const float4*>(gp + j + 4);
        float v[8];
        v[0] = a0.x / (1.0f + expf(-g0.x));
        v[1] = a0.y / (1.0f + expf(-g0.y));
        v[2] = a0.z / (1.0f + expf(-g0.z));
        v[3] = a0.w / (1.0f + expf(-g0.w));
        v[4] = a1.x / (1.0f + expf(-g1.x));
        v[5] = a1.y / (1.0f + expf(-g1.y));
        v[6] = a1.z / (1.0f + expf(-g1.z));
        v[7] = a1.w / (1.0f + expf(-g1.w));
        const uint4 pk = pack8_half_u4(v);
        const size_t off = ((mt * size_t(nbk) + size_t(j >> 5)) * 256 + r) * 32 +
                           size_t(j & 31);
        *reinterpret_cast<uint4*>(out + off) = pk;
    }
}

// SwiGLU(gate, up) -> blocked fp16 [ceil(T/256)][K/32][256][32].
__global__ void __launch_bounds__(256) swiglu_blk_kernel(
    const float* __restrict__ g, const float* __restrict__ u, __half* __restrict__ out,
    int T, int K) {
    const int t = int(blockIdx.x);
    if (t >= T) return;
    const int tid = int(threadIdx.x);
    const float* gp = g + size_t(t) * size_t(K);
    const float* up = u + size_t(t) * size_t(K);
    const int nbk = K >> 5;
    const size_t mt = size_t(t >> 8);
    const size_t r = size_t(t & 255);
    for (int j = tid * 8; j < K; j += 2048) {
        const float4 g0 = *reinterpret_cast<const float4*>(gp + j);
        const float4 g1 = *reinterpret_cast<const float4*>(gp + j + 4);
        const float4 u0 = *reinterpret_cast<const float4*>(up + j);
        const float4 u1 = *reinterpret_cast<const float4*>(up + j + 4);
        float v[8];
        v[0] = (g0.x / (1.0f + expf(-g0.x))) * u0.x;
        v[1] = (g0.y / (1.0f + expf(-g0.y))) * u0.y;
        v[2] = (g0.z / (1.0f + expf(-g0.z))) * u0.z;
        v[3] = (g0.w / (1.0f + expf(-g0.w))) * u0.w;
        v[4] = (g1.x / (1.0f + expf(-g1.x))) * u1.x;
        v[5] = (g1.y / (1.0f + expf(-g1.y))) * u1.y;
        v[6] = (g1.z / (1.0f + expf(-g1.z))) * u1.z;
        v[7] = (g1.w / (1.0f + expf(-g1.w))) * u1.w;
        const uint4 pk = pack8_half_u4(v);
        const size_t off = ((mt * size_t(nbk) + size_t(j >> 5)) * 256 + r) * 32 +
                           size_t(j & 31);
        *reinterpret_cast<uint4*>(out + off) = pk;
    }
}

// Repack rows [row0, row0+M) of a blocked fp16 matrix (256-row tiles) into a
// compact blocked fp16 matrix starting at row 0 (used by head_ppl_rows when
// the PPL target slice does not start on a 256-row tile boundary).
__global__ void __launch_bounds__(256) blocked_repack_kernel(
    const __half* __restrict__ src_blk, int row0, __half* __restrict__ dst_blk, int M,
    int K) {
    const int r = int(blockIdx.y);
    if (r >= M) return;
    const int col = (int(blockIdx.x) * 256 + int(threadIdx.x)) * 8;
    if (col >= K) return;
    const int nbk = K >> 5;
    const int srow = row0 + r;
    const size_t smt = size_t(srow >> 8);
    const size_t sr = size_t(srow & 255);
    const size_t soff = ((smt * size_t(nbk) + size_t(col >> 5)) * 256 + sr) * 32 +
                        size_t(col & 31);
    const size_t dmt = size_t(r >> 8);
    const size_t dr = size_t(r & 255);
    const size_t doff = ((dmt * size_t(nbk) + size_t(col >> 5)) * 256 + dr) * 32 +
                        size_t(col & 31);
    *reinterpret_cast<uint4*>(dst_blk + doff) =
        *reinterpret_cast<const uint4*>(src_blk + soff);
}

// ---------------------------------------------------------------------------
// norms
// ---------------------------------------------------------------------------
// Centered RMSNorm: out = x * inv_rms * w   (GGUF-stored w already includes +1;
// the converter's norm_shift baked the HF (1+w) into the stored weights).
template <bool OUT_F16>
__global__ void __launch_bounds__(256) centered_rmsnorm_kernel(
    const float* __restrict__ x, const float* __restrict__ w, void* __restrict__ out,
    int T, int H, float eps) {
    __shared__ float swarp[8];
    const int t = int(blockIdx.x);
    if (t >= T) return;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* xr = x + size_t(t) * H;
    float sum = 0.f;
    for (int j = tid; j < H; j += 256) {
        const float v = xr[j];
        sum += v * v;
    }
    sum = warp_sum_f(sum);
    if (lane == 0) swarp[warp] = sum;
    __syncthreads();
    float total = 0.f;
    if (warp == 0) {
        total = (lane < 8) ? swarp[lane] : 0.f;
        total = warp_sum_f(total);
        if (lane == 0) swarp[0] = total;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(swarp[0] / float(H) + eps);
    if constexpr (OUT_F16) {
        __half* dst = reinterpret_cast<__half*>(out) + size_t(t) * H;
        for (int j = tid; j < H; j += 256) {
            dst[j] = __float2half_rn(xr[j] * inv * w[j]);
        }
    } else {
        float* dst = reinterpret_cast<float*>(out) + size_t(t) * H;
        for (int j = tid; j < H; j += 256) {
            dst[j] = xr[j] * inv * w[j];
        }
    }
}

// Final direct-weight RMSNorm: out = x * inv_rms * w  (NO +1 on w).
__global__ void __launch_bounds__(256) final_norm_kernel(
    const float* __restrict__ x, const float* __restrict__ w, int T, int H, float eps,
    float* __restrict__ out_f32, __half* __restrict__ out_f16) {
    __shared__ float swarp[8];
    const int t = int(blockIdx.x);
    if (t >= T) return;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* xr = x + size_t(t) * H;
    float sum = 0.f;
    for (int j = tid; j < H; j += 256) {
        const float v = xr[j];
        sum += v * v;
    }
    sum = warp_sum_f(sum);
    if (lane == 0) swarp[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float total = (lane < 8) ? swarp[lane] : 0.f;
        total = warp_sum_f(total);
        if (lane == 0) swarp[0] = total;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(swarp[0] / float(H) + eps);
    for (int j = tid; j < H; j += 256) {
        const float v = xr[j] * inv * w[j];
        if (out_f32) out_f32[size_t(t) * H + j] = v;
        if (out_f16) out_f16[size_t(t) * H + j] = __float2half_rn(v);
    }
}

// x += rmsnorm_noweight(branch, eps) * w  (direct stored GGUF weight, no +1).
// Register-cached single read of `branch`: K = kHidden (6656 = 832 8-float
// chunks = 3.25 x 256 threads -> 4 cached chunks/thread).
__global__ void __launch_bounds__(256) post_norm_add_kernel(
    const float* __restrict__ branch, const float* __restrict__ w,
    float* __restrict__ x, int T, int H, float eps) {
    __shared__ float swarp[8];
    const int t = int(blockIdx.x);
    if (t >= T) return;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* br = branch + size_t(t) * kHidden;
    float* xr = x + size_t(t) * kHidden;
    constexpr int kNChunks = kHidden / 8;  // 832
    float4 a0[4], a1[4];
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = tid + i * 256;
        if (c < kNChunks) {
            const float4 u = *reinterpret_cast<const float4*>(br + c * 8);
            const float4 v = *reinterpret_cast<const float4*>(br + c * 8 + 4);
            a0[i] = u;
            a1[i] = v;
            sum += u.x * u.x + u.y * u.y + u.z * u.z + u.w * u.w;
            sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }
    sum = warp_sum_f(sum);
    if (lane == 0) swarp[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float total = (lane < 8) ? swarp[lane] : 0.f;
        total = warp_sum_f(total);
        if (lane == 0) swarp[0] = total;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(swarp[0] / float(kHidden) + eps);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = tid + i * 256;
        if (c < kNChunks) {
            const float4 w0 = *reinterpret_cast<const float4*>(w + c * 8);
            const float4 w1 = *reinterpret_cast<const float4*>(w + c * 8 + 4);
            const float4 x0 = *reinterpret_cast<const float4*>(xr + c * 8);
            const float4 x1 = *reinterpret_cast<const float4*>(xr + c * 8 + 4);
            float4 o0, o1;
            o0.x = x0.x + a0[i].x * inv * w0.x;
            o0.y = x0.y + a0[i].y * inv * w0.y;
            o0.z = x0.z + a0[i].z * inv * w0.z;
            o0.w = x0.w + a0[i].w * inv * w0.w;
            o1.x = x1.x + a1[i].x * inv * w1.x;
            o1.y = x1.y + a1[i].y * inv * w1.y;
            o1.z = x1.z + a1[i].z * inv * w1.z;
            o1.w = x1.w + a1[i].w * inv * w1.w;
            *reinterpret_cast<float4*>(xr + c * 8) = o0;
            *reinterpret_cast<float4*>(xr + c * 8 + 4) = o1;
        }
    }
}

// Fused QK RMSNorm (direct stored scale weight) + optional adjacent-pair RoPE
// on prefill: one pass per head (bit-identical arithmetic to qk_rmsnorm +
// rope_kernel, halving memory traffic and launch count).
template <bool DO_ROPE>
__global__ void __launch_bounds__(256) qk_rmsnorm_rope_kernel(
    float* __restrict__ x, const float* __restrict__ w, int T, int nheads, int p0,
    const float* __restrict__ cos_tab, const float* __restrict__ sin_tab, float eps) {
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int64_t hid = int64_t(blockIdx.x) * 8 + warp;
    const int64_t total = int64_t(T) * nheads;
    if (hid >= total) return;
    float* p = x + hid * 128;
    const int d0 = lane * 4;
    float4 v = *reinterpret_cast<const float4*>(p + d0);
    float sum = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    sum = warp_sum_f(sum);
    const float inv = 1.0f / sqrtf(sum / 128.0f + eps);
    const float4 wv = *reinterpret_cast<const float4*>(w + d0);
    v.x = v.x * inv * wv.x;
    v.y = v.y * inv * wv.y;
    v.z = v.z * inv * wv.z;
    v.w = v.w * inv * wv.w;
    if constexpr (DO_ROPE) {
        const int t = int(hid / nheads);
        const int pos = p0 + t;
        const float* cs = cos_tab + size_t(pos) * 64 + 2 * lane;
        const float* sn = sin_tab + size_t(pos) * 64 + 2 * lane;
        const float c0 = cs[0], s0 = sn[0], c1 = cs[1], s1 = sn[1];
        const float ax = v.x * c0 - v.y * s0;
        const float ay = v.y * c0 + v.x * s0;
        const float az = v.z * c1 - v.w * s1;
        const float aw = v.w * c1 + v.z * s1;
        v.x = ax;
        v.y = ay;
        v.z = az;
        v.w = aw;
    }
    *reinterpret_cast<float4*>(p + d0) = v;
}

// ---------------------------------------------------------------------------
// QK RMSNorm (per head, weightless + direct scale weight), RoPE, KV pack
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) qk_rmsnorm_kernel(
    float* __restrict__ x, const float* __restrict__ w, int64_t nheads, float eps) {
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int64_t hid = int64_t(blockIdx.x) * 8 + warp;
    if (hid >= nheads) return;
    float* p = x + hid * 128;
    const int d0 = lane * 4;
    float4 v = *reinterpret_cast<const float4*>(p + d0);
    float sum = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    sum = warp_sum_f(sum);
    const float inv = 1.0f / sqrtf(sum / 128.0f + eps);
    const float4 wv = *reinterpret_cast<const float4*>(w + d0);
    v.x = v.x * inv * wv.x;
    v.y = v.y * inv * wv.y;
    v.z = v.z * inv * wv.z;
    v.w = v.w * inv * wv.w;
    *reinterpret_cast<float4*>(p + d0) = v;
}

// Adjacent-pair RoPE on heads [T * nheads][128] (GGUF NORM interleaved layout,
// verified 63/63 teacher-forced top-1: pairs (2j, 2j+1) rotate with frequency
// theta^(-2j/128), NOT NeoX half-split).
__global__ void __launch_bounds__(256) rope_kernel(
    float* __restrict__ x, int T, int nheads, int p0,
    const float* __restrict__ cos_tab, const float* __restrict__ sin_tab) {
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int64_t hid = int64_t(blockIdx.x) * 8 + warp;
    const int64_t total = int64_t(T) * nheads;
    if (hid >= total) return;
    const int t = int(hid / nheads);
    const int pos = p0 + t;
    float* p = x + hid * 128;
    const float* cs = cos_tab + size_t(pos) * 64;
    const float* sn = sin_tab + size_t(pos) * 64;
    // GGUF Muse Glimmer Q/K weights are unpermuted to ggml NORM (interleaved)
    // layout by the converter, so rotate adjacent pairs (2j, 2j+1) with
    // frequency index j (equivalently HF rotate_half in the permuted basis).
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int j = lane + k * 32;
        const float c = cs[j];
        const float s = sn[j];
        const float a = p[2 * j];
        const float b = p[2 * j + 1];
        p[2 * j] = a * c - b * s;
        p[2 * j + 1] = b * c + a * s;
    }
}

// k: [T,256] F32, v: [T,256] F32 -> cur_kv [T][2][256] fp16 (K 128 + V 128).
__global__ void __launch_bounds__(256) pack_kv_kernel(
    const float* __restrict__ k, const float* __restrict__ v, __half* __restrict__ cur_kv,
    int T) {
    const int t = int(blockIdx.x);
    if (t >= T) return;
    const int tid = int(threadIdx.x);
    const int h = tid >> 7;
    const int d = tid & 127;
    const int64_t src = size_t(t) * 256 + size_t(h) * 128 + d;
    const int64_t dst = (size_t(t) * 2 + h) * 256;
    cur_kv[dst + d] = __float2half_rn(k[src]);
    cur_kv[dst + 128 + d] = __float2half_rn(v[src]);
}

// Copy cur_kv [T][2][256] into a cache [2][stride_rows][256] (ring or linear).
__global__ void __launch_bounds__(256) kv_append_fp16_kernel(
    const __half* __restrict__ cur_kv, __half* __restrict__ cache, int cache_stride,
    int T, int p0, int ring_size) {
    const int t = int(blockIdx.x);
    if (t >= T) return;
    const int tid = int(threadIdx.x);
    const int h = tid >> 7;
    const int d = tid & 127;
    const int pos = p0 + t;
    int slot = pos;
    if (ring_size > 0) slot = pos & (ring_size - 1);
    __half* dst = cache + (size_t(h) * cache_stride + size_t(slot)) * 256;
    const __half* src = cur_kv + (size_t(t) * 2 + h) * 256;
    dst[d] = src[d];
    dst[128 + d] = src[128 + d];
}

// ---------------------------------------------------------------------------
// elementwise gates
// ---------------------------------------------------------------------------
template <bool OUT_F16>
__global__ void __launch_bounds__(256) attn_gate_sigmoid_kernel(
    const float* __restrict__ attn, const float* __restrict__ gate, void* __restrict__ out,
    int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = 1.0f / (1.0f + expf(-gate[i]));
    const float v = attn[i] * g;
    if constexpr (OUT_F16) {
        reinterpret_cast<__half*>(out)[i] = __float2half_rn(v);
    } else {
        reinterpret_cast<float*>(out)[i] = v;
    }
}

template <bool OUT_F16>
__global__ void __launch_bounds__(256) swiglu_kernel(const float* __restrict__ g,
                                                     const float* __restrict__ u,
                                                     void* __restrict__ out, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gv = g[i];
    const float v = (gv / (1.0f + expf(-gv))) * u[i];
    if constexpr (OUT_F16) {
        reinterpret_cast<__half*>(out)[i] = __float2half_rn(v);
    } else {
        reinterpret_cast<float*>(out)[i] = v;
    }
}

// ---------------------------------------------------------------------------
// Quantized GEMV (M=1): one warp per output row.
// ---------------------------------------------------------------------------
template <int QT>
__global__ void __launch_bounds__(256) gemv_kernel(const uint8_t* __restrict__ W, int64_t N,
                                                   int64_t K, const float* __restrict__ x,
                                                   float* __restrict__ y) {
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int64_t row = int64_t(blockIdx.x) * 8 + warp;
    if (row >= N) return;
    const int64_t rb = (K / int64_t(type_block_elems(QT))) * int64_t(type_block_bytes(QT));
    const uint8_t* wr = W + row * rb;
    float acc = 0.f;
    for (int64_t k0 = 0; k0 < K; k0 += 256) {
        const int64_t elem = k0 + lane * 8;
        if (elem >= K) break;
        float wv[8];
        decode8_at<QT>(wr, elem, wv);
        const float4 x0 = *reinterpret_cast<const float4*>(x + elem);
        const float4 x1 = *reinterpret_cast<const float4*>(x + elem + 4);
        acc = fmaf(wv[0], x0.x, acc);
        acc = fmaf(wv[1], x0.y, acc);
        acc = fmaf(wv[2], x0.z, acc);
        acc = fmaf(wv[3], x0.w, acc);
        acc = fmaf(wv[4], x1.x, acc);
        acc = fmaf(wv[5], x1.y, acc);
        acc = fmaf(wv[6], x1.z, acc);
        acc = fmaf(wv[7], x1.w, acc);
    }
    acc = warp_sum_f(acc);
    if (lane == 0) y[row] = acc;
}

// ---------------------------------------------------------------------------
// Attention (GQA 16:1, head_dim=128, FP32 softmax, fused KV tile loading).
// ---------------------------------------------------------------------------
template <bool SWA, int SPLIT>
__global__ void __launch_bounds__(256) attn_kernel(
    const float* __restrict__ q,          // [T][32][128]
    const uint16_t* __restrict__ cache,   // [2][cache_stride][256] fp16
    int cache_stride,
    const uint16_t* __restrict__ cur_kv,  // SWA only: [T][2][256] fp16
    int T, int p0,
    float* __restrict__ out,              // SPLIT==1: [T][32][128]
    float* __restrict__ partial,          // SPLIT>1: [32][S][130]
    int S) {
    __shared__ __align__(16) uint16_t skv[16 * 256];
    const int tid = int(threadIdx.x);
    int bx = int(blockIdx.x);
    int split = 0;
    if constexpr (SPLIT > 1) {
        split = bx % S;
        bx /= S;
    }
    const int hkv = bx & 1;
    const int tq = bx >> 1;
    const int hg = tid >> 4;
    const int sub = tid & 15;
    const int d0 = sub * 8;
    const int qhead = hkv * 16 + hg;
    const float* qp = q + (size_t(tq) * 32 + qhead) * 128 + d0;
    const float4 q0 = *reinterpret_cast<const float4*>(qp);
    const float4 q1 = *reinterpret_cast<const float4*>(qp + 4);
    float qv[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    const int p = p0 + tq;
    int kstart = 0;
    if constexpr (SWA) {
        kstart = p - (kSwaWindow - 1);
        if (kstart < 0) kstart = 0;
    }
    const int kend = p + 1;  // exclusive
    int ks = kstart, ke = kend;
    if constexpr (SPLIT > 1) {
        const int total = kend - kstart;
        const int chunk = (total + S - 1) / S;
        ks = kstart + split * chunk;
        ke = ks + chunk;
        if (ke > kend) ke = kend;
        if (ks > kend) ks = ke = kend;
    }
    float m = -CUDART_INF_F;
    float l = 0.f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int warp_lane = tid & 31;
    const int src_lane = warp_lane & ~15;
    for (int ts = ks; ts < ke; ts += 16) {
        const int cnt = (ke - ts < 16) ? (ke - ts) : 16;
        const int lrow = tid >> 4;
        const int lpart = tid & 15;
        if (lrow < cnt) {
            const int kpos = ts + lrow;
            const uint16_t* rp;
            if constexpr (SWA) {
                if (kpos < p0) {
                    const int slot = kpos & (kSwaWindow - 1);
                    rp = cache + (size_t(hkv) * cache_stride + size_t(slot)) * 256;
                } else {
                    const int tt = kpos - p0;
                    rp = cur_kv + (size_t(tt * 2 + hkv)) * 256;
                }
            } else {
                rp = cache + (size_t(hkv) * cache_stride + size_t(kpos)) * 256;
            }
            const uint16_t* src = rp + lpart * 16;
            uint4 v0 = *reinterpret_cast<const uint4*>(src);
            uint4 v1 = *reinterpret_cast<const uint4*>(src + 8);
            uint16_t* dst = skv + lrow * 256 + lpart * 16;
            *reinterpret_cast<uint4*>(dst) = v0;
            *reinterpret_cast<uint4*>(dst + 8) = v1;
        }
        __syncthreads();
        for (int j = 0; j < cnt; ++j) {
            const uint16_t* krow = skv + j * 256;
            float kf[8];
            unpack8_half_u4(*reinterpret_cast<const uint4*>(krow + d0), kf);
            float dot = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) dot = fmaf(qv[k], kf[k], dot);
            dot += __shfl_xor_sync(0xffffffffu, dot, 1);
            dot += __shfl_xor_sync(0xffffffffu, dot, 2);
            dot += __shfl_xor_sync(0xffffffffu, dot, 4);
            dot += __shfl_xor_sync(0xffffffffu, dot, 8);
            const float score = dot * kAttnScale;
            float corr = 0.f, w = 0.f;
            if (sub == 0) {
                const float mn = fmaxf(m, score);
                corr = expf(m - mn);
                w = expf(score - mn);
                l = l * corr + w;
                m = mn;
            }
            corr = __shfl_sync(0xffffffffu, corr, src_lane);
            w = __shfl_sync(0xffffffffu, w, src_lane);
            float vf[8];
            unpack8_half_u4(*reinterpret_cast<const uint4*>(krow + 128 + d0), vf);
#pragma unroll
            for (int k = 0; k < 8; ++k) acc[k] = fmaf(w, vf[k], acc[k] * corr);
        }
        __syncthreads();
    }
    if constexpr (SPLIT == 1) {
        float lv = (sub == 0) ? l : 0.f;
        lv = __shfl_sync(0xffffffffu, lv, src_lane);
        const float inv = (lv > 0.f) ? (1.f / lv) : 0.f;
        float* dst = out + (size_t(tq) * 32 + qhead) * 128 + d0;
#pragma unroll
        for (int k = 0; k < 8; ++k) dst[k] = acc[k] * inv;
    } else {
        float* pd = partial + (size_t(qhead) * S + split) * 130;
#pragma unroll
        for (int k = 0; k < 8; ++k) pd[d0 + k] = acc[k];
        if (sub == 0) {
            pd[128] = m;
            pd[129] = l;
        }
    }
}

__global__ void __launch_bounds__(128) attn_combine_kernel(
    const float* __restrict__ partial, int S, float* __restrict__ out) {
    const int h = int(blockIdx.x);
    const int d = int(threadIdx.x);
    float gmax = -CUDART_INF_F;
    for (int s = 0; s < S; ++s) {
        const float* pd = partial + (size_t(h) * S + s) * 130;
        const float l = pd[129];
        if (l > 0.f) gmax = fmaxf(gmax, pd[128]);
    }
    float suml = 0.f, sumacc = 0.f;
    for (int s = 0; s < S; ++s) {
        const float* pd = partial + (size_t(h) * S + s) * 130;
        const float l = pd[129];
        if (l > 0.f) {
            const float e = expf(pd[128] - gmax);
            suml += l * e;
            sumacc += pd[d] * e;
        }
    }
    out[h * 128 + d] = (suml > 0.f) ? (sumacc / suml) : 0.f;
}

// ---------------------------------------------------------------------------
// k8v4rot KV storage (FWHT-256 rotated int8 K + 4-bit V; 416 B/row)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void fwht256_warp(float v[8], int lane) {
#pragma unroll
    for (int s = 1; s < 8; s <<= 1) {
#pragma unroll
        for (int base = 0; base < 8; base += 2 * s) {
#pragma unroll
            for (int j = 0; j < s; ++j) {
                const float a = v[base + j], b = v[base + j + s];
                v[base + j] = a + b;
                v[base + j + s] = a - b;
            }
        }
    }
#pragma unroll
    for (int bit = 1; bit < 32; bit <<= 1) {
        const bool hi = (lane & bit) != 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float other = __shfl_xor_sync(0xffffffffu, v[j], bit);
            v[j] = hi ? (other - v[j]) : (v[j] + other);
        }
    }
    const float inv = 1.0f / 16.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] *= inv;
}

__global__ void __launch_bounds__(64) k8v4_quantize_kernel(
    const __half* __restrict__ cur_kv, uint8_t* __restrict__ k8_cache, int T, int p0) {
    const int t = int(blockIdx.x);
    if (t >= T) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int h = (lane >= 16) ? 1 : 0;
    const int dim = (lane & 15) * 8;
    const int src_off = (warp == 0) ? 0 : 128;
    const __half* src = cur_kv + (size_t(t) * 2 + h) * 256 + src_off + dim;
    float x[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) x[j] = __half2float(src[j]);
    fwht256_warp(x, lane);
    uint8_t* row = k8_cache + size_t(p0 + t) * 416;
    float amax = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(x[j]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    if (warp == 0) {
        const float scale = amax / 127.0f;
        const float inv = (amax > 0.f) ? (127.0f / amax) : 0.f;
        if ((lane & 3) == 0) {
            *reinterpret_cast<uint16_t*>(row + 2 * (lane >> 2)) =
                __half_as_ushort(__float2half_rn(scale));
        }
        int8_t* codes = reinterpret_cast<int8_t*>(row + 16 + lane * 8);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int q = __float2int_rn(x[j] * inv);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            codes[j] = int8_t(q);
        }
    } else {
        const float scale = amax / 7.0f;
        const float inv = (amax > 0.f) ? (7.0f / amax) : 0.f;
        if ((lane & 3) == 0) {
            *reinterpret_cast<uint16_t*>(row + 272 + 2 * (lane >> 2)) =
                __half_as_ushort(__float2half_rn(scale));
        }
        uint8_t* nib = row + 288 + lane * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int q0 = __float2int_rn(x[2 * j] * inv);
            int q1 = __float2int_rn(x[2 * j + 1] * inv);
            if (q0 > 7) q0 = 7;
            if (q0 < -8) q0 = -8;
            if (q1 > 7) q1 = 7;
            if (q1 < -8) q1 = -8;
            nib[j] = uint8_t((q0 + 8) | ((q1 + 8) << 4));
        }
    }
}

// Expand k8v4rot rows [0, nrows) to natural fp16 cache [2][stride_rows][256]
// (K 128 + V 128 per kv head); inverse FWHT restores the natural basis.
__global__ void __launch_bounds__(64) k8v4_expand_kernel(
    const uint8_t* __restrict__ k8_cache, int nrows, __half* __restrict__ temp_cache,
    int stride_rows) {
    const int pos = int(blockIdx.x);
    if (pos >= nrows) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const uint8_t* row = k8_cache + size_t(pos) * 416;
    float x[8];
    if (warp == 0) {
        const float scale =
            __half2float(*reinterpret_cast<const __half*>(row + 2 * (lane >> 2)));
        const int8_t* codes = reinterpret_cast<const int8_t*>(row + 16 + lane * 8);
#pragma unroll
        for (int j = 0; j < 8; ++j) x[j] = scale * float(codes[j]);
    } else {
        const float scale =
            __half2float(*reinterpret_cast<const __half*>(row + 272 + 2 * (lane >> 2)));
        const uint32_t nw = *reinterpret_cast<const uint32_t*>(row + 288 + lane * 4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int lo = int((nw >> (8 * j)) & 0xfu) - 8;
            const int hi = int((nw >> (8 * j + 4)) & 0xfu) - 8;
            x[2 * j] = scale * float(lo);
            x[2 * j + 1] = scale * float(hi);
        }
    }
    fwht256_warp(x, lane);
    const int voff = (warp == 0) ? 0 : 128;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int idx = lane * 8 + j;
        const int h = (idx >= 128) ? 1 : 0;
        const int dim = idx & 127;
        __half* dst = temp_cache + (size_t(h) * stride_rows + size_t(pos)) * 256 +
                      voff + dim;
        *dst = __float2half_rn(x[j]);
    }
}

// ---------------------------------------------------------------------------
// lm_head epilogue: softcap + argmax + block row stats
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) softcap_inplace_kernel(float* __restrict__ x,
                                                              int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float z = x[i] * (kLogitScale / kLogitSoftcap);
    x[i] = kLogitSoftcap * tanhf(z);
}

__global__ void __launch_bounds__(256) softcap_write_kernel(
    const float* __restrict__ src, int M, int rows, float* __restrict__ dst,
    int64_t dst_stride, int col0) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = int64_t(M) * rows;
    if (i >= total) return;
    const int m = int(i / rows);
    const int o = int(i - int64_t(m) * rows);
    const float z = src[i] * (kLogitScale / kLogitSoftcap);
    dst[int64_t(m) * dst_stride + col0 + o] = kLogitSoftcap * tanhf(z);
}

__global__ void __launch_bounds__(256) block_row_stats_kernel(
    const float* __restrict__ logits, int rows, int col0, const int32_t* __restrict__ targets,
    int M, float* __restrict__ out_max, float* __restrict__ out_sum,
    float* __restrict__ out_tgt) {
    __shared__ float sw[8];
    const int m = int(blockIdx.x);
    if (m >= M) return;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* row = logits + size_t(m) * rows;
    float bmx = -CUDART_INF_F;
    for (int j = tid; j < rows; j += 256) bmx = fmaxf(bmx, row[j]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) bmx = fmaxf(bmx, __shfl_xor_sync(0xffffffffu, bmx, o));
    if (lane == 0) sw[warp] = bmx;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sw[lane] : -CUDART_INF_F;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (lane == 0) sw[0] = v;
    }
    __syncthreads();
    const float gmax = sw[0];
    float s = 0.f;
    for (int j = tid; j < rows; j += 256) s += expf(row[j] - gmax);
    s = warp_sum_f(s);
    if (lane == 0) sw[warp] = s;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sw[lane] : 0.f;
        v = warp_sum_f(v);
        if (lane == 0) sw[0] = v;
    }
    __syncthreads();
    if (tid == 0) {
        out_max[m] = gmax;
        out_sum[m] = sw[0];
        const int tgt = targets[m];
        out_tgt[m] = (tgt >= col0 && tgt < col0 + rows) ? row[tgt - col0] : 0.f;
    }
}

__global__ void __launch_bounds__(1024) argmax_kernel(const float* __restrict__ x, int n,
                                                      int* __restrict__ out_idx,
                                                      float* __restrict__ out_val) {
    __shared__ float sv[32];
    __shared__ int si[32];
    const int tid = int(threadIdx.x);
    float best = -CUDART_INF_F;
    int bi = 0;
    for (int i = tid; i < n; i += 1024) {
        const float v = x[i];
        if (v > best || (v == best && i < bi)) {
            best = v;
            bi = i;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > best || (ov == best && oi < bi)) {
            best = ov;
            bi = oi;
        }
    }
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) {
        sv[warp] = best;
        si[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        float b = (lane < 32) ? sv[lane] : -CUDART_INF_F;
        int idx = (lane < 32) ? si[lane] : 0;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, b, o);
            const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
            if (ov > b || (ov == b && oi < idx)) {
                b = ov;
                idx = oi;
            }
        }
        if (lane == 0) {
            *out_idx = idx;
            *out_val = b;
        }
    }
}

}  // namespace cu
}  // namespace mg
