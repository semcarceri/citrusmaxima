#pragma once
// M2B fused decode/verify ops (graph-safe: positions read from device scalar):
//  - fused QK RMSNorm + RoPE + V pack (one kernel per token-block)
//  - 512-thread centered RMSNorm -> q8_1 and postnorm+nextnorm -> q8_1
//  - multi-block K-parallel gate*sigmoid -> q8_1 and SwiGLU -> q8_1
//  - kv_append / k8v4_quantize reading p0 from a device int
#include "mg/mg_fast_decode.cuh"
#include "mg/mg_kernels.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace mg {
namespace fd {

// ---------------------------------------------------------------------------
// Fused per-token QK RMSNorm (+ roped) + K/V pack into cur_kv.
// Grid = T blocks. Block = 256 threads (8 warps).
//  - warps handle the 32 Q heads (4 per warp)
//  - warps 0/1 handle the 2 K heads and write k into cur_kv
//  - warps 2/3 handle the 2 V heads and write v into cur_kv
// Arithmetic is bit-identical to qk_rmsnorm + rope + pack_kv.
// ---------------------------------------------------------------------------
template <bool DO_ROPE>
__global__ void __launch_bounds__(256) qk_norm_rope_pack_kernel(
    float* __restrict__ q, float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm, int T,
    const int* __restrict__ pos_dev, const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab, __half* __restrict__ cur_kv) {
    const int t = int(blockIdx.x);
    if (t >= T) return;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int d0 = lane * 4;
    const int pos = DO_ROPE ? (*pos_dev + t) : 0;
    const float* cs = DO_ROPE ? (cos_tab + size_t(pos) * 64 + 2 * lane) : nullptr;
    const float* sn = DO_ROPE ? (sin_tab + size_t(pos) * 64 + 2 * lane) : nullptr;
    // Q heads: 32 heads across 8 warps.
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int h = warp + it * 8;
        float* p = q + (size_t(t) * 32 + h) * 128;
        float4 vv = *reinterpret_cast<const float4*>(p + d0);
        float sum = vv.x * vv.x + vv.y * vv.y + vv.z * vv.z + vv.w * vv.w;
        sum = warp_sum_f(sum);
        const float inv = 1.0f / sqrtf(sum / 128.0f + kEpsPre);
        const float4 wv = *reinterpret_cast<const float4*>(q_norm + d0);
        vv.x = vv.x * inv * wv.x;
        vv.y = vv.y * inv * wv.y;
        vv.z = vv.z * inv * wv.z;
        vv.w = vv.w * inv * wv.w;
        if constexpr (DO_ROPE) {
            const float c0 = cs[0], s0 = sn[0], c1 = cs[1], s1 = sn[1];
            const float ax = vv.x * c0 - vv.y * s0;
            const float ay = vv.y * c0 + vv.x * s0;
            const float az = vv.z * c1 - vv.w * s1;
            const float aw = vv.w * c1 + vv.z * s1;
            vv.x = ax;
            vv.y = ay;
            vv.z = az;
            vv.w = aw;
        }
        *reinterpret_cast<float4*>(p + d0) = vv;
    }
    // K heads (warps 0,1) -> cur_kv[t][h][0..127]
    if (warp < 2) {
        const int h = warp;
        float* p = k + (size_t(t) * 2 + h) * 128;
        float4 vv = *reinterpret_cast<const float4*>(p + d0);
        float sum = vv.x * vv.x + vv.y * vv.y + vv.z * vv.z + vv.w * vv.w;
        sum = warp_sum_f(sum);
        const float inv = 1.0f / sqrtf(sum / 128.0f + kEpsPre);
        const float4 wv = *reinterpret_cast<const float4*>(k_norm + d0);
        vv.x = vv.x * inv * wv.x;
        vv.y = vv.y * inv * wv.y;
        vv.z = vv.z * inv * wv.z;
        vv.w = vv.w * inv * wv.w;
        if constexpr (DO_ROPE) {
            const float c0 = cs[0], s0 = sn[0], c1 = cs[1], s1 = sn[1];
            const float ax = vv.x * c0 - vv.y * s0;
            const float ay = vv.y * c0 + vv.x * s0;
            const float az = vv.z * c1 - vv.w * s1;
            const float aw = vv.w * c1 + vv.z * s1;
            vv.x = ax;
            vv.y = ay;
            vv.z = az;
            vv.w = aw;
        }
        *reinterpret_cast<float4*>(p + d0) = vv;
        __half* dst = cur_kv + (size_t(t) * 2 + h) * 256;
        dst[d0 + 0] = __float2half_rn(vv.x);
        dst[d0 + 1] = __float2half_rn(vv.y);
        dst[d0 + 2] = __float2half_rn(vv.z);
        dst[d0 + 3] = __float2half_rn(vv.w);
    } else if (warp < 4) {
        const int h = warp - 2;
        const float* src = v + (size_t(t) * 2 + h) * 128;
        const float4 vv = *reinterpret_cast<const float4*>(src + d0);
        __half* dst = cur_kv + (size_t(t) * 2 + h) * 256 + 128;
        dst[d0 + 0] = __float2half_rn(vv.x);
        dst[d0 + 1] = __float2half_rn(vv.y);
        dst[d0 + 2] = __float2half_rn(vv.z);
        dst[d0 + 3] = __float2half_rn(vv.w);
    }
}

inline cudaError_t launch_qk_norm_rope_pack(bool do_rope, float* q, float* k, const float* v,
                                            const float* q_norm, const float* k_norm, int T,
                                            const int* pos_dev, const float* cos_tab,
                                            const float* sin_tab, __half* cur_kv,
                                            cudaStream_t stream) {
    if (T <= 0) return cudaSuccess;
    if (do_rope)
        qk_norm_rope_pack_kernel<true><<<T, 256, 0, stream>>>(q, k, v, q_norm, k_norm, T,
                                                             pos_dev, cos_tab, sin_tab, cur_kv);
    else
        qk_norm_rope_pack_kernel<false><<<T, 256, 0, stream>>>(q, k, v, q_norm, k_norm, T,
                                                              pos_dev, cos_tab, sin_tab, cur_kv);
    return cudaGetLastError();
}

// ---------------------------------------------------------------------------
// kv_append / k8v4_quantize reading p0 from a device scalar.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) kv_append_pos_kernel(
    const __half* __restrict__ cur_kv, __half* __restrict__ cache, int cache_stride, int T,
    const int* __restrict__ pos_dev, int ring_size) {
    const int t = int(blockIdx.x);
    if (t >= T) return;
    const int tid = int(threadIdx.x);
    const int h = tid >> 7;
    const int d = tid & 127;
    const int pos = *pos_dev + t;
    int slot = pos;
    if (ring_size > 0) slot = pos & (ring_size - 1);
    __half* dst = cache + (size_t(h) * cache_stride + size_t(slot)) * 256;
    const __half* src = cur_kv + (size_t(t) * 2 + h) * 256;
    dst[d] = src[d];
    dst[128 + d] = src[128 + d];
}

inline cudaError_t launch_kv_append_pos(const __half* cur_kv, __half* cache, int cache_stride,
                                        int T, const int* pos_dev, int ring_size,
                                        cudaStream_t stream) {
    if (T <= 0) return cudaSuccess;
    kv_append_pos_kernel<<<T, 256, 0, stream>>>(cur_kv, cache, cache_stride, T, pos_dev,
                                                ring_size);
    return cudaGetLastError();
}

__global__ void __launch_bounds__(64) k8v4_quantize_pos_kernel(
    const __half* __restrict__ cur_kv, uint8_t* __restrict__ k8_cache, int T,
    const int* __restrict__ pos_dev) {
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
    cu::fwht256_warp(x, lane);
    const int pos = *pos_dev + t;
    uint8_t* row = k8_cache + size_t(pos) * 416;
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

inline cudaError_t launch_k8v4_quantize_pos(const __half* cur_kv, uint8_t* k8_cache, int T,
                                            const int* pos_dev, cudaStream_t stream) {
    if (T <= 0) return cudaSuccess;
    k8v4_quantize_pos_kernel<<<T, 64, 0, stream>>>(cur_kv, k8_cache, T, pos_dev);
    return cudaGetLastError();
}

// ---------------------------------------------------------------------------
// 512-thread norm variants (K = kHidden = 6656 -> 832 chunks; each thread
// caches up to 2 chunks). Bit-identical outputs to the 256-thread versions.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(512) centered_rmsnorm_q8_kernel512(
    const float* __restrict__ x, const float* __restrict__ w, int T, int8_t* __restrict__ qx,
    float* __restrict__ dx, float* __restrict__ sx8) {
    __shared__ float swarp[16];
    const int t = int(blockIdx.x);
    if (t >= T) return;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int K = kHidden;
    constexpr int kNChunks = K / 8;  // 832
    const float* xr = x + size_t(t) * K;
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int c = tid + i * 512;
        if (c < kNChunks) {
            const float4 u = *reinterpret_cast<const float4*>(xr + c * 8);
            const float4 v = *reinterpret_cast<const float4*>(xr + c * 8 + 4);
            sum += u.x * u.x + u.y * u.y + u.z * u.z + u.w * u.w;
            sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }
    sum = warp_sum_f(sum);
    if (lane == 0) swarp[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float total = (lane < 16) ? swarp[lane] : 0.f;
        total = warp_sum_f(total);
        if (lane == 0) swarp[0] = total;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(swarp[0] / float(K) + kEpsPre);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int c = tid + i * 512;
        const bool valid = c < kNChunks;
        float v[8];
        if (valid) {
            const float4 u = *reinterpret_cast<const float4*>(xr + c * 8);
            const float4 x1 = *reinterpret_cast<const float4*>(xr + c * 8 + 4);
            const float4 w0 = *reinterpret_cast<const float4*>(w + c * 8);
            const float4 w1 = *reinterpret_cast<const float4*>(w + c * 8 + 4);
            v[0] = u.x * inv * w0.x;
            v[1] = u.y * inv * w0.y;
            v[2] = u.z * inv * w0.z;
            v[3] = u.w * inv * w0.w;
            v[4] = x1.x * inv * w1.x;
            v[5] = x1.y * inv * w1.y;
            v[6] = x1.z * inv * w1.z;
            v[7] = x1.w * inv * w1.w;
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = 0.f;
        }
        float amax = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(v[j]));
        quant_chunk_store(v, amax, lane, t, c, K, valid, qx, dx, sx8);
    }
}

__global__ void __launch_bounds__(512) postnorm_nextnorm_q8_kernel512(
    const float* __restrict__ branch, const float* __restrict__ post_w, float* __restrict__ x,
    const float* __restrict__ next_w, int T, int8_t* __restrict__ qx, float* __restrict__ dx,
    float* __restrict__ sx8) {
    __shared__ float swarp[16];
    const int t = int(blockIdx.x);
    if (t >= T) return;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int K = kHidden;
    constexpr int kNChunks = K / 8;  // 832
    const float* br = branch + size_t(t) * K;
    float* xr = x + size_t(t) * K;
    float4 a0[2], a1[2];
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int c = tid + i * 512;
        if (c < kNChunks) {
            const float4 u = *reinterpret_cast<const float4*>(br + c * 8);
            const float4 v = *reinterpret_cast<const float4*>(br + c * 8 + 4);
            a0[i] = u;
            a1[i] = v;
            sum += u.x * u.x + u.y * u.y + u.z * u.z + u.w * u.w;
            sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        } else {
            a0[i] = a1[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
    sum = warp_sum_f(sum);
    if (lane == 0) swarp[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float total = (lane < 16) ? swarp[lane] : 0.f;
        total = warp_sum_f(total);
        if (lane == 0) swarp[0] = total;
    }
    __syncthreads();
    const float inv_post = 1.0f / sqrtf(swarp[0] / float(K) + kEpsPost);
    float sum2 = 0.f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int c = tid + i * 512;
        if (c < kNChunks) {
            const float4 w0 = *reinterpret_cast<const float4*>(post_w + c * 8);
            const float4 w1 = *reinterpret_cast<const float4*>(post_w + c * 8 + 4);
            const float4 x0 = *reinterpret_cast<const float4*>(xr + c * 8);
            const float4 x1 = *reinterpret_cast<const float4*>(xr + c * 8 + 4);
            float4 o0, o1;
            o0.x = x0.x + a0[i].x * inv_post * w0.x;
            o0.y = x0.y + a0[i].y * inv_post * w0.y;
            o0.z = x0.z + a0[i].z * inv_post * w0.z;
            o0.w = x0.w + a0[i].w * inv_post * w0.w;
            o1.x = x1.x + a1[i].x * inv_post * w1.x;
            o1.y = x1.y + a1[i].y * inv_post * w1.y;
            o1.z = x1.z + a1[i].z * inv_post * w1.z;
            o1.w = x1.w + a1[i].w * inv_post * w1.w;
            *reinterpret_cast<float4*>(xr + c * 8) = o0;
            *reinterpret_cast<float4*>(xr + c * 8 + 4) = o1;
            a0[i] = o0;
            a1[i] = o1;
            sum2 += o0.x * o0.x + o0.y * o0.y + o0.z * o0.z + o0.w * o0.w;
            sum2 += o1.x * o1.x + o1.y * o1.y + o1.z * o1.z + o1.w * o1.w;
        }
    }
    sum2 = warp_sum_f(sum2);
    if (lane == 0) swarp[warp] = sum2;
    __syncthreads();
    if (warp == 0) {
        float total = (lane < 16) ? swarp[lane] : 0.f;
        total = warp_sum_f(total);
        if (lane == 0) swarp[0] = total;
    }
    __syncthreads();
    const float inv_pre = 1.0f / sqrtf(swarp[0] / float(K) + kEpsPre);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int c = tid + i * 512;
        const bool valid = c < kNChunks;
        float v[8];
        if (valid) {
            const float4 w0 = *reinterpret_cast<const float4*>(next_w + c * 8);
            const float4 w1 = *reinterpret_cast<const float4*>(next_w + c * 8 + 4);
            v[0] = a0[i].x * inv_pre * w0.x;
            v[1] = a0[i].y * inv_pre * w0.y;
            v[2] = a0[i].z * inv_pre * w0.z;
            v[3] = a0[i].w * inv_pre * w0.w;
            v[4] = a1[i].x * inv_pre * w1.x;
            v[5] = a1[i].y * inv_pre * w1.y;
            v[6] = a1[i].z * inv_pre * w1.z;
            v[7] = a1[i].w * inv_pre * w1.w;
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = 0.f;
        }
        float amax = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(v[j]));
        quant_chunk_store(v, amax, lane, t, c, K, valid, qx, dx, sx8);
    }
}

// ---------------------------------------------------------------------------
// Multi-block K-parallel elementwise -> q8_1 producers:
// grid = (nblk, T), block = 256 threads. Chunk slices are multiples of 32
// chunks (256 elements) so 4-lane k32 groups never straddle blocks.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void q8_slice_bounds(int nchunks, int* c0, int* c1) {
    const int nblk = int(gridDim.x);
    int per = (nchunks + nblk - 1) / nblk;
    per = ((per + 31) / 32) * 32;
    *c0 = int(blockIdx.x) * per;
    *c1 = *c0 + per;
    if (*c1 > nchunks) *c1 = nchunks;
}

__global__ void __launch_bounds__(256) attn_gate_sigmoid_q8_multi_kernel(
    const float* __restrict__ attn, const float* __restrict__ gate, int T, int K,
    int8_t* __restrict__ qx, float* __restrict__ dx, float* __restrict__ sx8) {
    const int t = int(blockIdx.y);
    if (t >= T) return;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const float* ap = attn + size_t(t) * K;
    const float* gp = gate + size_t(t) * K;
    const int nchunks = K >> 3;
    int c0, c1;
    q8_slice_bounds(nchunks, &c0, &c1);
    for (int c = c0 + tid; c < c1; c += 256) {
        const int j = c * 8;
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
        float amax = 0.f;
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) amax = fmaxf(amax, fabsf(v[jj]));
        quant_chunk_store(v, amax, lane, t, c, K, c < c1, qx, dx, sx8);
    }
}

__global__ void __launch_bounds__(256) swiglu_q8_multi_kernel(
    const float* __restrict__ g, const float* __restrict__ u, int T, int K,
    int8_t* __restrict__ qx, float* __restrict__ dx, float* __restrict__ sx8) {
    const int t = int(blockIdx.y);
    if (t >= T) return;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const float* gp = g + size_t(t) * K;
    const float* up = u + size_t(t) * K;
    const int nchunks = K >> 3;
    int c0, c1;
    q8_slice_bounds(nchunks, &c0, &c1);
    for (int c = c0 + tid; c < c1; c += 256) {
        const int j = c * 8;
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
        float amax = 0.f;
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) amax = fmaxf(amax, fabsf(v[jj]));
        quant_chunk_store(v, amax, lane, t, c, K, c < c1, qx, dx, sx8);
    }
}

inline int q8_multi_blocks(int K) {
    const int nchunks = K >> 3;
    int nb = (nchunks + 255) / 256;
    if (nb < 1) nb = 1;
    if (nb > 8) nb = 8;
    return nb;
}

}  // namespace fd
}  // namespace mg
