#pragma once
// M2B fast decode: exact q8_1 activation contract + high-BW dp4a GEMV for all
// 13 quantized GGUF types (M=1) + batched mma.s8 verify kernel (M=2..16).
//
// Exact arithmetic contract (matches mg_s8_quant.cuh Piece16 / Stage 0 tests):
//   W_j = A * qw_j - B[j/8]                 (+ A2 * qw2_j for IQ2_XS/IQ2_S,
//                                             + A for Q3_K +128 ovf elements)
//   x_j ~= d_x[g] * qx_j   (q8_1: d = amax/127, q = rn(x/d), clamp +-127)
//   dot = (A*d_x) * dp4a(qw, qx) - B * Sx8  (Sx8 = exact float sum per 8)
// Every lane owns 8 contiguous elements = slot e=(lane&3) of k32 group
// g=8*c+(lane>>2); warp covers one 256-element chunk per step (matches the
// native GGUF block layout so weight reads are contiguous/coalesced).
#include "mg/mg_config.h"
#include "mg/mg_quant.cuh"
#include "mg/mg_s8_quant.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace mg {
namespace fd {

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ int warp_sum_i(int v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_sum_f(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float exp2_approx(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ int dp4a_ss(uint32_t a, uint32_t b, int c) {
    return __dp4a(int(a), int(b), c);
}
// per-byte two's complement negation (safe for zero bytes; uses __vadd4 wrap)
__device__ __forceinline__ uint32_t neg_bytes(uint32_t x, uint32_t m01) {
    return __vadd4(x ^ (m01 * 255u), m01);
}

// ---------------------------------------------------------------------------
// q8_1 producers (fused norm / gate / SwiGLU epilogues)
// layout: qx[T][K] int8, dx[T][K/32] f32, sx8[T][K/8] f32 (K % 256 == 0)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void quant_chunk_store(
    const float v[8], float amax, int lane, int t, int c, int K, bool valid,
    int8_t* __restrict__ qx, float* __restrict__ dx, float* __restrict__ sx8) {
    // group amax over 4 adjacent lanes (32 elements)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    if (!valid) return;
    const float d = amax / 127.f;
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
    *reinterpret_cast<uint2*>(qx + size_t(t) * K + c * 8) = make_uint2(lo, hi);
    sx8[size_t(t) * (K >> 3) + c] = ((v[0] + v[1]) + (v[2] + v[3])) +
                                    ((v[4] + v[5]) + (v[6] + v[7]));
    if ((lane & 3) == 0) dx[size_t(t) * (K >> 5) + (c >> 2)] = d;
}

// Centered (direct-weight) RMSNorm -> q8_1. Also serves as final norm.
// Grid = T blocks, 256 threads; K = kHidden (832 8-element chunks).
__global__ void __launch_bounds__(256) centered_rmsnorm_q8_kernel(
    const float* __restrict__ x, const float* __restrict__ w, int T,
    int8_t* __restrict__ qx, float* __restrict__ dx, float* __restrict__ sx8) {
    __shared__ float swarp[8];
    const int t = int(blockIdx.x);
    if (t >= T) return;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int K = kHidden;
    constexpr int kNChunks = K / 8;  // 832
    const float* xr = x + size_t(t) * K;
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
    sum = warp_sum_f(sum);
    if (lane == 0) swarp[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float total = (lane < 8) ? swarp[lane] : 0.f;
        total = warp_sum_f(total);
        if (lane == 0) swarp[0] = total;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(swarp[0] / float(K) + kEpsPre);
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
        quant_chunk_store(v, amax, lane, t, c, K, valid, qx, dx, sx8);
    }
}

// Fused residual add + post-norm + next centered RMSNorm -> q8_1.
// x_buf[t] <- x_buf[t] + rmsnorm(branch[t], eps_post) * post_w
// q8_1    <- rmsnorm(x_buf[t], eps_pre) * next_w
__global__ void __launch_bounds__(256) postnorm_nextnorm_q8_kernel(
    const float* __restrict__ branch, const float* __restrict__ post_w,
    float* __restrict__ x, const float* __restrict__ next_w, int T, int8_t* __restrict__ qx,
    float* __restrict__ dx, float* __restrict__ sx8) {
    __shared__ float swarp[8];
    const int t = int(blockIdx.x);
    if (t >= T) return;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int K = kHidden;
    constexpr int kNChunks = K / 8;  // 832
    const float* br = branch + size_t(t) * K;
    float* xr = x + size_t(t) * K;
    float4 a0[4], a1[4];
    // Pass 1: cache branch, sum squares for post-norm.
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
        } else {
            a0[i] = a1[i] = make_float4(0.f, 0.f, 0.f, 0.f);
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
    const float inv_post = 1.0f / sqrtf(swarp[0] / float(K) + kEpsPost);
    // Pass 2: update residual x and cache xn; sum squares for next norm.
    float sum2 = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = tid + i * 256;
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
        float total = (lane < 8) ? swarp[lane] : 0.f;
        total = warp_sum_f(total);
        if (lane == 0) swarp[0] = total;
    }
    __syncthreads();
    const float inv_pre = 1.0f / sqrtf(swarp[0] / float(K) + kEpsPre);
    // Pass 3: next centered RMSNorm -> q8_1.
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = tid + i * 256;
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

// attn_out * sigmoid(gate) -> q8_1 (K = kQDim or generic multiple of 256).
__global__ void __launch_bounds__(256) attn_gate_sigmoid_q8_kernel(
    const float* __restrict__ attn, const float* __restrict__ gate, int T, int K,
    int8_t* __restrict__ qx, float* __restrict__ dx, float* __restrict__ sx8) {
    const int t = int(blockIdx.x);
    if (t >= T) return;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const float* ap = attn + size_t(t) * K;
    const float* gp = gate + size_t(t) * K;
    const int nchunks = K >> 3;
    for (int c = tid; c < nchunks; c += 256) {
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
        quant_chunk_store(v, amax, lane, t, c, K, true, qx, dx, sx8);
    }
}

// SwiGLU(gate, up) -> q8_1 (K = kFfn / generic multiple of 256).
__global__ void __launch_bounds__(256) swiglu_q8_kernel(
    const float* __restrict__ g, const float* __restrict__ u, int T, int K,
    int8_t* __restrict__ qx, float* __restrict__ dx, float* __restrict__ sx8) {
    const int t = int(blockIdx.x);
    if (t >= T) return;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const float* gp = g + size_t(t) * K;
    const float* up = u + size_t(t) * K;
    const int nchunks = K >> 3;
    for (int c = tid; c < nchunks; c += 256) {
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
        quant_chunk_store(v, amax, lane, t, c, K, true, qx, dx, sx8);
    }
}

// ---------------------------------------------------------------------------
// Lane-8 weight decoders: lane derives 8 int8 codes + scales/A/B/ovf for its
// slot e=(lane&3) of k32 group (8*c + ib), ib=(lane>>2).
// `row_c` points at this warp step's 256-element chunk base of the row.
// SMEMTAB: look up codebook tables from shared memory (copied per block) to
// avoid L1 thrash from streaming weights. IQ2_SPLIT emits the hi/lo two-scale
// decomposition used by the MMA verify kernel; otherwise IQ2 uses the exact
// single-scale form W = d*(0.5+nh)*0.25 * signed_grid (nh is lane-constant).
// ---------------------------------------------------------------------------
constexpr int kTabSignsOff(int grid_bytes) { return grid_bytes; }
template <int QT>
constexpr int kTabBytes() {
    if (QT == T_IQ2_XXS) return 256 * 8 + 128;
    if (QT == T_IQ2_XS) return 512 * 8 + 128;
    if (QT == T_IQ3_XXS) return 256 * 4 + 128;
    if (QT == T_IQ2_S) return 1024 * 8;
    if (QT == T_IQ3_S) return 512 * 4;
    if (QT == T_IQ1_S || QT == T_IQ1_M) return 2048 * 8;
    if (QT == T_Q2_0) return 256 * 4;
    return 0;
}
template <bool SMEMTAB>
__device__ __forceinline__ uint32_t tab32(const uint8_t* stab, const uint32_t* gt, int idx) {
    if constexpr (SMEMTAB) return *reinterpret_cast<const uint32_t*>(stab + size_t(idx) * 4);
    else return __ldg(&gt[idx]);
}
template <bool SMEMTAB>
__device__ __forceinline__ uint64_t tab64(const uint8_t* stab, const uint64_t* gt, int idx) {
    if constexpr (SMEMTAB) return *reinterpret_cast<const uint64_t*>(stab + size_t(idx) * 8);
    else return __ldg(&gt[idx]);
}
template <bool SMEMTAB>
__device__ __forceinline__ uint32_t tab8(const uint8_t* stab, const uint8_t* gt, int idx,
                                         int smem_off) {
    if constexpr (SMEMTAB) return uint32_t(stab[smem_off + idx]);
    else return __ldg(&gt[idx]);
}

__device__ __forceinline__ uint16_t ldcs16(const void* p) {
    uint16_t v;
    asm("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t ldcs32(const void* p) {
    uint32_t v;
    asm("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ uint64_t ldcs64(const void* p) {
    uint64_t v;
    asm("ld.global.cs.u64 %0, [%1];" : "=l"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t ldcs8(const void* p) {
    uint32_t v;
    asm("ld.global.cs.u8 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
template <bool CS>
__device__ __forceinline__ float wf16(const uint8_t* p) {
    if constexpr (CS) return __half2float(__ushort_as_half(ldcs16(p)));
    else return s8::ldf16(p);
}
template <bool CS>
__device__ __forceinline__ uint16_t w16(const uint8_t* p) {
    if constexpr (CS) return ldcs16(p);
    else return s8::ldg16(p);
}
template <bool CS>
__device__ __forceinline__ uint32_t w32a(const uint8_t* p) {
    if constexpr (CS) return ldcs32(p);
    else return s8::ldg32a(p);
}
template <bool CS>
__device__ __forceinline__ uint32_t w32u(const uint8_t* p) {
    if constexpr (CS) return uint32_t(ldcs16(p)) | (uint32_t(ldcs16(p + 2)) << 16);
    else return s8::ldg32u(p);
}
template <bool CS>
__device__ __forceinline__ uint64_t w64a(const uint8_t* p) {
    if constexpr (CS) return ldcs64(p);
    else return s8::ldg64a(p);
}
template <bool CS>
__device__ __forceinline__ uint32_t w8(const uint8_t* p) {
    if constexpr (CS) return ldcs8(p);
    else return uint32_t(*p);
}

// Exact IQ2 hi/lo split (for the MMA verify kernel path).
__device__ __forceinline__ void iq2_split_word_fast(uint32_t gu, uint32_t m01, int mult,
                                                    uint32_t& hi, uint32_t& lo) {
    const uint32_t x = (gu & 0x00FF00FFu) * uint32_t(mult);
    const uint32_t y = ((gu >> 8) & 0x00FF00FFu) * uint32_t(mult);
    const uint32_t lx = x & 0x007F007Fu, ly = y & 0x007F007Fu;
    const uint32_t hx = (x >> 7) & 0x001F001Fu, hy = (y >> 7) & 0x001F001Fu;
    const uint32_t lu = (lx & 0x000000FFu) | ((ly & 0x000000FFu) << 8) |
                        (lx & 0x00FF0000u) | ((ly & 0x00FF0000u) << 8);
    const uint32_t hu = (hx & 0x000000FFu) | ((hy & 0x000000FFu) << 8) |
                        (hx & 0x00FF0000u) | ((hy & 0x00FF0000u) << 8);
    lo = neg_bytes(lu, m01);
    hi = neg_bytes(hu, m01);
}

// Q3_K packed 8-element decode: exact raw = s8scale*(qb + hi), hi in {0,-4}.
// Fast path handles s8scale != -32 (|raw| <= 124) with byte SIMD; the rare
// s8scale == -32 case (raw == +128 clamp + ovf) uses an exact scalar fixup.
__device__ __forceinline__ void q3k_decode8(uint32_t qw0, uint32_t qw1, uint32_t hw0,
                                            uint32_t hw1, int ib, int s8scale, uint32_t& w0,
                                            uint32_t& w1, uint32_t& ovf) {
    const int shift = 2 * (ib & 3);
    const uint32_t mbit4 = (1u << ib) * 0x01010101u;
    const int m = s8scale < 0 ? -s8scale : s8scale;
    const uint32_t c4 = 0x04040404u * uint32_t(m);
    uint32_t outs[2];
    const uint32_t qws[2] = {qw0, qw1};
    const uint32_t hws[2] = {hw0, hw1};
#pragma unroll
    for (int w = 0; w < 2; ++w) {
        const uint32_t q4 = (qws[w] >> shift) & 0x03030303u;
        const uint32_t set01 = ((hws[w] & mbit4) >> ib) & 0x01010101u;
        const uint32_t u4 = __vadd4(q4, set01 << 2);  // u = qb + (hi + 4) in [0,7]
        const uint32_t xu = (u4 & 0x00FF00FFu) * uint32_t(m);
        const uint32_t yu = ((u4 >> 8) & 0x00FF00FFu) * uint32_t(m);
        const uint32_t p4 = __byte_perm(xu, yu, 0x6240u);
        uint32_t r4 = __vsub4(p4, c4);
        const uint32_t sgnm = uint32_t(s8scale >> 31);
        r4 = __vadd4(r4 ^ sgnm, sgnm & 0x01010101u);
        outs[w] = r4;
    }
    w0 = outs[0];
    w1 = outs[1];
    ovf = 0;
    if (s8scale == -32) {
        // rare: u == 0 gives raw = +128 -> clamp 127 and flag ovf; recompute exact
        uint32_t o0 = 0, o1 = 0, ov = 0;
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const uint32_t qword = (l < 4) ? qw0 : qw1;
            const uint32_t hword = (l < 4) ? hw0 : hw1;
            const int qb = int((qword >> (shift + 8 * (l & 3))) & 3u);
            const int hb = int((hword >> (8 * (l & 3))) & 0xFFu);
            const int hi = (hb & (1 << ib)) ? 0 : -4;
            int raw = s8scale * (qb + hi);
            if (raw == 128) {
                raw = 127;
                ov |= 1u << l;
            }
            const uint32_t byte = uint32_t(raw) & 0xFFu;
            if (l < 4) o0 |= byte << (8 * l);
            else o1 |= byte << (8 * (l - 4));
        }
        w0 = o0;
        w1 = o1;
        ovf = ov;
    }
}

// Single-lane Q3_K decode for 8 elements (ib = k32 group 0..7 within the
// 256-element chunk, e = 8-element slot 0..3). ALIGNED selects the 4-byte
// aligned fast loads vs the 2-mod-4 shift-pair loads. Exact +128 ovf clamp.
template <bool ALIGNED, bool CS>
__device__ __forceinline__ void q3k_decode_chunk(const uint8_t* __restrict__ blk, int ib, int e,
                                                 uint32_t& w0, uint32_t& w1, float& A,
                                                 uint32_t& ovf) {
    const int n128 = ib >> 2;
    const int half = e >> 1;
    const int eh = e & 1;
    const int sc_i = ib * 2 + half;
    const int q_off = 32 + n128 * 32 + half * 16 + eh * 8;
    const int hm_off = half * 16 + eh * 8;
    const uint32_t q_shift = 2u * uint32_t(ib & 3);
    uint32_t a0, a1, tmp, qw0, qw1, hw0, hw1;
    float dall;
    if constexpr (ALIGNED) {
        a0 = w32a<CS>(blk + 96);
        a1 = w32a<CS>(blk + 100);
        tmp = w32a<CS>(blk + 104);
        qw0 = w32a<CS>(blk + q_off);
        qw1 = w32a<CS>(blk + q_off + 4);
        hw0 = w32a<CS>(blk + hm_off);
        hw1 = w32a<CS>(blk + hm_off + 4);
        dall = wf16<CS>(blk + 108);
    } else {
        const uint32_t ha0 = w32a<CS>(blk + 94), ha1 = w32a<CS>(blk + 98),
                       ha2 = w32a<CS>(blk + 102), ha3 = w32a<CS>(blk + 106);
        a0 = __funnelshift_r(ha0, ha1, 16);
        a1 = __funnelshift_r(ha1, ha2, 16);
        tmp = __funnelshift_r(ha2, ha3, 16);
        dall = __half2float(__ushort_as_half(uint16_t(ha3 >> 16)));
        const uint32_t qa = w32a<CS>(blk + q_off - 2), qb_ = w32a<CS>(blk + q_off + 2),
                       qc = w32a<CS>(blk + q_off + 6);
        qw0 = __funnelshift_r(qa, qb_, 16);
        qw1 = __funnelshift_r(qb_, qc, 16);
        // unaligned chunk is never the first chunk of a row -> hm_off-2 is safe
        const uint32_t h0 = w32a<CS>(blk + hm_off - 2), h1 = w32a<CS>(blk + hm_off + 2),
                       h2 = w32a<CS>(blk + hm_off + 6);
        hw0 = __funnelshift_r(h0, h1, 16);
        hw1 = __funnelshift_r(h1, h2, 16);
    }
    const int sw = sc_i >> 2;
    const uint32_t base_w = (sw & 1) ? a1 : a0;
    const uint32_t nib_sh = (sw >> 1) ? 4u : 0u;
    const uint32_t wsel = ((base_w >> nib_sh) & 0x0f0f0f0fu) |
                          (((tmp >> (2u * uint32_t(sw))) & 0x03030303u) << 4);
    const int sbyte = int((wsel >> (8u * uint32_t(sc_i & 3))) & 0xFFu);
    const int s8scale = sbyte - 32;
    A = dall;
    const uint32_t m = uint32_t(s8scale < 0 ? -s8scale : s8scale);
    const bool neg = s8scale < 0;
    uint32_t r0, r1;
    if (s8scale != -32) {
        const uint32_t bias =
            uint32_t(neg ? (128 + 4 * int(m)) : (128 - 4 * int(m))) * 0x01010101u;
        const uint32_t q4a = (qw0 >> q_shift) & 0x03030303u;
        const uint32_t q4b = (qw1 >> q_shift) & 0x03030303u;
        const uint32_t ta = ((hw0 >> ib) & 0x01010101u) << 2;
        const uint32_t tb = ((hw1 >> ib) & 0x01010101u) << 2;
        const uint32_t pa = (q4a + ta) * m;
        const uint32_t pb = (q4b + tb) * m;
        const uint32_t b0 = neg ? (bias - pa) : (bias + pa);
        const uint32_t b1 = neg ? (bias - pb) : (bias + pb);
        r0 = b0 ^ 0x80808080u;
        r1 = b1 ^ 0x80808080u;
        ovf = 0u;
    } else {
        const uint32_t q4a = (qw0 >> q_shift) & 0x03030303u;
        const uint32_t q4b = (qw1 >> q_shift) & 0x03030303u;
        const uint32_t ta = ((hw0 >> ib) & 0x01010101u) << 2;
        const uint32_t tb = ((hw1 >> ib) & 0x01010101u) << 2;
        const uint32_t pa = (q4a + ta) * 32u;
        const uint32_t pb = (q4b + tb) * 32u;
        uint32_t eq0 = __vcmpeq4(pa, 0u);
        uint32_t eq1 = __vcmpeq4(pb, 0u);
        const uint32_t bb0 = __vsub4(0u, pa);
        const uint32_t bb1 = __vsub4(0u, pb);
        r0 = (bb0 | eq0) ^ 0x80808080u;
        r1 = (bb1 | eq1) ^ 0x80808080u;
        ovf = 0u;
        if ((eq0 | eq1) != 0u) {
            const uint32_t m0 = (eq0 >> 7) & 0x01010101u;
            const uint32_t m1 = (eq1 >> 7) & 0x01010101u;
            ovf |= ((m0 & 1u) >> 0) | ((m0 >> 7) & 2u) | ((m0 >> 14) & 4u) |
                   ((m0 >> 21) & 8u);
            ovf |= (((m1 & 1u) >> 0) | ((m1 >> 7) & 2u) | ((m1 >> 14) & 4u) |
                    ((m1 >> 21) & 8u)) << 4;
        }
    }
    w0 = r0;
    w1 = r1;
}

template <int QT, bool IQ2_SPLIT, bool SMEMTAB, bool CS>
__device__ __forceinline__ void decode_lane8(const uint8_t* __restrict__ row_c,
                                             const uint8_t* stab, int ib, int e, uint32_t& w0,
                                             uint32_t& w1, float& A, float& B, uint32_t& w0b,
                                             uint32_t& w1b, float& A2, uint32_t& ovf) {
    const int half = e >> 1;
    const int eh = e & 1;
    B = 0.f;
    w0b = w1b = 0u;
    A2 = 0.f;
    ovf = 0u;

    if constexpr (QT == T_Q8_0) {
        const uint8_t* blk = row_c + ib * 34;
        A = wf16<CS>(blk);
        const uint8_t* q = blk + 2 + e * 8;
        w0 = w32u<CS>(q);
        w1 = w32u<CS>(q + 4);
    } else if constexpr (QT == T_Q2_0) {
        const uint8_t* blk = row_c + (ib >> 1) * 18;
        A = wf16<CS>(blk);
        const uint8_t* qs = blk + 2 + (ib & 1) * 8 + e * 2;
        w0 = tab32<SMEMTAB>(stab, s8::d_q2_0_pack, w8<CS>(qs));
        w1 = tab32<SMEMTAB>(stab, s8::d_q2_0_pack, w8<CS>(qs + 1));
    } else if constexpr (QT == T_Q2_K) {
        const uint8_t* blk = row_c;
        const int n128 = ib >> 2;
        const int j = ib & 3;
        const uint8_t sc = w8<CS>(blk + (n128 * 8 + j * 2 + half));
        const uint32_t dd = w32a<CS>(blk + 80);
        const float d = __half2float(__ushort_as_half(uint16_t(dd)));
        const float dmin = __half2float(__ushort_as_half(uint16_t(dd >> 16)));
        A = d;
        B = dmin * float(sc >> 4);
        const int dl = int(sc & 15);
        const int shift = 2 * j;
        const uint8_t* q = blk + 16 + n128 * 32 + half * 16 + eh * 8;
        w0 = ((w32a<CS>(q) >> shift) & 0x03030303u) * uint32_t(dl);
        w1 = ((w32a<CS>(q + 4) >> shift) & 0x03030303u) * uint32_t(dl);
    } else if constexpr (QT == T_Q3_K) {
        if ((reinterpret_cast<uintptr_t>(row_c) & 2u) == 0u)
            q3k_decode_chunk<true, CS>(row_c, ib, e, w0, w1, A, ovf);
        else
            q3k_decode_chunk<false, CS>(row_c, ib, e, w0, w1, A, ovf);
    } else if constexpr (QT == T_Q4_K) {
        const uint8_t* blk = row_c;
        const uint32_t dd = w32a<CS>(blk);
        const float d = __half2float(__ushort_as_half(uint16_t(dd)));
        const float dmin = __half2float(__ushort_as_half(uint16_t(dd >> 16)));
        uint32_t ds, m_;
        cu::scale_min_k4_dev(ib, blk + 4, ds, m_);
        A = d * float(ds);
        B = dmin * float(m_);
        const uint8_t* q = blk + 16 + (ib >> 1) * 32 + half * 16 + eh * 8;
        const uint32_t shift = (ib & 1) ? 4u : 0u;
        w0 = (w32a<CS>(q) >> shift) & 0x0f0f0f0fu;
        w1 = (w32a<CS>(q + 4) >> shift) & 0x0f0f0f0fu;
    } else if constexpr (QT == T_IQ2_XXS) {
        const uint8_t* blk = row_c;
        const uint8_t* aux8 = blk + 2 + 8 * ib;
        const uint32_t aux1 = w32u<CS>(aux8 + 4);
        const float d = wf16<CS>(blk);
        const int a = int(aux1 >> 28);
        A = d * (0.5f + float(a)) * 0.25f;
        const int l = e;
        const uint32_t signs = tab8<SMEMTAB>(stab, cu::d_ksigns_iq2xs,
                                             int((aux1 >> (7 * l)) & 127), 256 * 8);
        const uint64_t g64 = tab64<SMEMTAB>(stab, cu::d_iq2xxs_grid, w8<CS>(aux8 + l));
        w0 = s8::apply_signs4(uint32_t(g64), s8::expand_signs4(signs & 0xF));
        w1 = s8::apply_signs4(uint32_t(g64 >> 32), s8::expand_signs4(signs >> 4));
    } else if constexpr (QT == T_IQ2_XS) {
        const uint8_t* blk = row_c;
        const uint8_t* qs = blk + 2;
        const uint8_t sc = w8<CS>(blk + (66 + ib));
        const int nh = half ? int(sc >> 4) : int(sc & 15);
        const float d = wf16<CS>(blk);
        const int l = e;
        const uint16_t q16 = w16<CS>(qs + 2 * (4 * ib + l));
        const uint32_t signs = tab8<SMEMTAB>(stab, cu::d_ksigns_iq2xs, int(q16 >> 9),
                                             512 * 8);
        const uint64_t g64 = tab64<SMEMTAB>(stab, cu::d_iq2xs_grid, int(q16 & 511));
        if constexpr (!IQ2_SPLIT) {
            A = d * (0.5f + float(nh)) * 0.25f;
            w0 = s8::apply_signs4(uint32_t(g64), s8::expand_signs4(signs & 0xF));
            w1 = s8::apply_signs4(uint32_t(g64 >> 32), s8::expand_signs4(signs >> 4));
        } else {
            A = d * 16.0f;
            A2 = d * 0.125f;
            const uint32_t m01_0 = s8::expand_signs4(signs & 0xF);
            const uint32_t m01_1 = s8::expand_signs4(signs >> 4);
            const int mult = 1 + 2 * nh;
            iq2_split_word_fast(uint32_t(g64), m01_0, mult, w0, w0b);
            iq2_split_word_fast(uint32_t(g64 >> 32), m01_1, mult, w1, w1b);
        }
    } else if constexpr (QT == T_IQ2_S) {
        const uint8_t* blk = row_c;
        const uint8_t sc = w8<CS>(blk + (74 + ib));
        const int nh = half ? int(sc >> 4) : int(sc & 15);
        const uint8_t qhb = w8<CS>(blk + (66 + ib));
        const float d = wf16<CS>(blk);
        const int l = e;
        const int idx = int(w8<CS>(blk + (2 + 4 * ib + l))) |
                        ((int(qhb) << (8 - 2 * l)) & 0x300);
        const uint32_t sgn = w8<CS>(blk + (34 + 4 * ib + l));
        const uint64_t g64 = tab64<SMEMTAB>(stab, cu::d_iq2s_grid, idx);
        if constexpr (!IQ2_SPLIT) {
            A = d * (0.5f + float(nh)) * 0.25f;
            w0 = s8::apply_signs4(uint32_t(g64), s8::expand_signs4(sgn & 0xF));
            w1 = s8::apply_signs4(uint32_t(g64 >> 32), s8::expand_signs4(sgn >> 4));
        } else {
            A = d * 16.0f;
            A2 = d * 0.125f;
            const uint32_t m01_0 = s8::expand_signs4(sgn & 0xF);
            const uint32_t m01_1 = s8::expand_signs4(sgn >> 4);
            const int mult = 1 + 2 * nh;
            iq2_split_word_fast(uint32_t(g64), m01_0, mult, w0, w0b);
            iq2_split_word_fast(uint32_t(g64 >> 32), m01_1, mult, w1, w1b);
        }
    } else if constexpr (QT == T_IQ3_XXS) {
        const uint8_t* blk = row_c;
        const uint8_t* qs = blk + 2 + 8 * ib;
        const uint32_t aux = w32u<CS>(blk + 66 + 4 * ib);
        const float d = wf16<CS>(blk);
        const int a = int(aux >> 28);
        A = d * (0.5f + float(a)) * 0.5f;
        const int l = e;
        const uint16_t q01 = w16<CS>(qs + 2 * l);
        const uint32_t signs = tab8<SMEMTAB>(stab, cu::d_ksigns_iq2xs,
                                             int((aux >> (7 * l)) & 127), 256 * 4);
        const uint32_t g1 = tab32<SMEMTAB>(stab, cu::d_iq3xxs_grid, q01 & 0xFF);
        const uint32_t g2 = tab32<SMEMTAB>(stab, cu::d_iq3xxs_grid, q01 >> 8);
        w0 = s8::apply_signs4(g1, s8::expand_signs4(signs & 0xF));
        w1 = s8::apply_signs4(g2, s8::expand_signs4(signs >> 4));
    } else if constexpr (QT == T_IQ3_S) {
        const uint8_t* blk = row_c;
        const uint8_t sc = w8<CS>(blk + (106 + (ib >> 1)));
        const int sel = (ib & 1) ? int(sc >> 4) : int(sc & 15);
        const float d = wf16<CS>(blk);
        A = d * float(1 + 2 * sel);
        const uint32_t qhval = w8<CS>(blk + (66 + ib));
        const int l = e;
        const int c = 4 * ib + l;
        const uint16_t q01 = w16<CS>(blk + 2 + 2 * c);
        const uint32_t sgn = w8<CS>(blk + (74 + c));
        const int idx1 = int(q01 & 0xFF) | int((uint32_t(qhval) << (8 - 2 * l)) & 256u);
        const int idx2 = int(q01 >> 8) | int((uint32_t(qhval) << (7 - 2 * l)) & 256u);
        const uint32_t g1 = tab32<SMEMTAB>(stab, cu::d_iq3s_grid, idx1);
        const uint32_t g2 = tab32<SMEMTAB>(stab, cu::d_iq3s_grid, idx2);
        w0 = s8::apply_signs4(g1, s8::expand_signs4(sgn & 0xF));
        w1 = s8::apply_signs4(g2, s8::expand_signs4(sgn >> 4));
    } else if constexpr (QT == T_IQ4_XS) {
        const uint8_t* blk = row_c;
        const float d = wf16<CS>(blk);
        const uint16_t sh = w16<CS>(blk + 2);
        const uint8_t sl = w8<CS>(blk + (4 + (ib >> 1)));
        const int ls = int((sl >> (4 * (ib & 1))) & 0xf) |
                       (int((sh >> (2 * ib)) & 3) << 4);
        A = d * float(ls - 32);
        const uint8_t* q = blk + 8 + ib * 16 + eh * 8;
        const uint64_t w64 = w64a<CS>(q);
        const uint32_t shift = half ? 4u : 0u;
        w0 = s8::lut4_iq4((uint32_t(w64) >> shift) & 0x0F0F0F0Fu);
        w1 = s8::lut4_iq4((uint32_t(w64 >> 32) >> shift) & 0x0F0F0F0Fu);
    } else if constexpr (QT == T_IQ1_S) {
        const uint8_t* blk = row_c;
        const float d = wf16<CS>(blk);
        const uint16_t q = w16<CS>(blk + 34 + 2 * ib);
        const float dl = d * float(2 * int((q >> 12) & 7) + 1);
        const float delta = (q & 0x8000u) ? -0.125f : 0.125f;
        A = dl;
        B = -dl * delta;
        const int l = e;
        const int idx = int(w8<CS>(blk + (2 + 4 * ib + l))) | (int((q >> (3 * l)) & 7) << 8);
        const uint64_t g64 = tab64<SMEMTAB>(stab, cu::d_iq1s_grid, idx);
        w0 = uint32_t(g64);
        w1 = uint32_t(g64 >> 32);
    } else if constexpr (QT == T_IQ1_M) {
        const uint8_t* blk = row_c;
        // s0..s3 at blk+48..55 are 8-byte aligned (56-byte blocks): two
        // aligned u32 loads replace 4 u16 loads + the sl reload.
        const uint32_t lo = w32a<CS>(blk + 48);
        const uint32_t hi = w32a<CS>(blk + 52);
        const uint32_t scale_u16 =
            ((lo >> 12) & 0x000Fu) | ((lo >> 24) & 0x00F0u) | ((hi >> 4) & 0x0F00u) |
            ((hi >> 16) & 0xF000u);
        const float d = __half2float(__ushort_as_half(uint16_t(scale_u16)));
        const uint32_t slw = ((ib & 4) ? hi : lo) >> (((ib >> 1) & 1) << 4);
        const int sb = 6 * (ib & 1);
        const int m1 = 2 * int((slw >> (sb + 0)) & 7) + 1;
        const int m2 = 2 * int((slw >> (sb + 3)) & 7) + 1;
        const int m = half ? m2 : m1;
        A = d;
        const float dm = d * float(m);
        const uint8_t hv = uint8_t(w8<CS>(blk + (32 + 2 * ib + half)));
        const int l = e;
        const int hi_shift = (l & 1) ? 4 : 8;
        const int idx = int(w8<CS>(blk + (4 * ib + l))) | ((int(hv) << hi_shift) & 0x700);
        const bool neg = (l & 1) ? ((hv & 0x80) != 0) : ((hv & 0x08) != 0);
        const float delta = neg ? -0.125f : 0.125f;
        B = -dm * delta;
        const uint64_t g64 = tab64<SMEMTAB>(stab, cu::d_iq1s_grid, idx);
        const uint32_t g0 = uint32_t(g64), g1 = uint32_t(g64 >> 32);
        const uint32_t p0 = (g0 & 0x01010101u) * uint32_t(m);
        const uint32_t p1 = (g1 & 0x01010101u) * uint32_t(m);
        const uint32_t n0 = (g0 & 0x80808080u) >> 7;
        const uint32_t n1 = (g1 & 0x80808080u) >> 7;
        w0 = s8::apply_signs4(p0, n0);
        w1 = s8::apply_signs4(p1, n1);
    }
}

// Copy this type's codebook table into shared memory (if SMEMTAB enabled).
template <int QT>
__device__ __forceinline__ void load_tables_smem(uint8_t* stab) {
    constexpr int nb = kTabBytes<QT>();
    if constexpr (nb > 0) {
        const int tid = int(threadIdx.x);
        const int nthr = int(blockDim.x);
        if constexpr (QT == T_IQ2_XXS || QT == T_IQ2_XS || QT == T_IQ3_XXS) {
            constexpr int gb = (QT == T_IQ2_XXS) ? (256 * 8)
                                                 : (QT == T_IQ2_XS ? 512 * 8 : 256 * 4);
            const uint32_t* src = reinterpret_cast<const uint32_t*>(
                (QT == T_IQ2_XXS)
                    ? reinterpret_cast<const void*>(cu::d_iq2xxs_grid)
                    : (QT == T_IQ2_XS ? reinterpret_cast<const void*>(cu::d_iq2xs_grid)
                                      : reinterpret_cast<const void*>(cu::d_iq3xxs_grid)));
            for (int i = tid; i < gb / 4; i += nthr)
                reinterpret_cast<uint32_t*>(stab)[i] = src[i];
            if (tid < 32) {
                reinterpret_cast<uint32_t*>(stab + gb)[tid] =
                    reinterpret_cast<const uint32_t*>(cu::d_ksigns_iq2xs)[tid];
            }
        } else {
            const uint8_t* src = nullptr;
            if constexpr (QT == T_IQ2_S) src = reinterpret_cast<const uint8_t*>(cu::d_iq2s_grid);
            else if constexpr (QT == T_IQ3_S) src = reinterpret_cast<const uint8_t*>(cu::d_iq3s_grid);
            else if constexpr (QT == T_IQ1_S || QT == T_IQ1_M)
                src = reinterpret_cast<const uint8_t*>(cu::d_iq1s_grid);
            else if constexpr (QT == T_Q2_0) src = reinterpret_cast<const uint8_t*>(s8::d_q2_0_pack);
            for (int i = tid; i < nb / 4; i += nthr)
                reinterpret_cast<uint32_t*>(stab)[i] = reinterpret_cast<const uint32_t*>(src)[i];
        }
    }
}

// ---------------------------------------------------------------------------
// M=1 dp4a GEMV: one warp computes R output rows (shared q8_1 activation
// loads). Grid = ceil(N/(8*R)) x 256 threads.
// ---------------------------------------------------------------------------
template <int QT, int R, int UNR, bool SMEMTAB, bool CS>
__global__ void __launch_bounds__(256, 3) gemv_q8_kernel(
    const uint8_t* __restrict__ W, int64_t rb, int64_t N, int64_t K,
    const int8_t* __restrict__ qx, const float* __restrict__ dx,
    const float* __restrict__ sx8, float* __restrict__ y) {
    constexpr bool kNB = s8::Trait<QT>::kNB > 0;
    constexpr bool kOvf = s8::Trait<QT>::kOvf;
    constexpr int kStepBytes = (256 / int(type_block_elems(QT))) * int(type_block_bytes(QT));
    extern __shared__ __align__(16) uint8_t smem_tab[];
    const uint8_t* stab = nullptr;
    if constexpr (SMEMTAB) {
        load_tables_smem<QT>(smem_tab);
        stab = smem_tab;
    }
    const int lane = int(threadIdx.x) & 31;
    const int warp = int(threadIdx.x) >> 5;
    const int64_t row0 = (int64_t(blockIdx.x) * 8 + warp) * R;
    if (row0 >= N) return;
    const uint8_t* rp[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int64_t rr = (row0 + r < N) ? (row0 + r) : row0;
        rp[r] = W + uint64_t(rr) * uint64_t(rb);
    }
    if constexpr (SMEMTAB) __syncthreads();
    const int64_t nb = K >> 8;
    const int e = lane & 3;
    const int lgrp = lane >> 2;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
    const uint2* xp = reinterpret_cast<const uint2*>(qx + lane * 8);
    const float* dp = dx + lgrp;
    const float* sp = sx8 + lane;
    for (int64_t c0 = 0; c0 < nb; c0 += UNR) {
#pragma unroll
        for (int u = 0; u < UNR; ++u) {
            const int64_t c = c0 + u;
            if (c >= nb) break;
            const uint2 xv = *xp;
            const float dxv = *dp;
            const float s8v = *sp;
            xp += 32;
            dp += 8;
            sp += 32;
            const int64_t step_off = c * kStepBytes;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                uint32_t w0, w1, w0b = 0, w1b = 0, ovf = 0;
                float A, B = 0.f, A2 = 0.f;
                decode_lane8<QT, false, SMEMTAB, CS>(rp[r] + step_off, stab, lgrp, e, w0, w1,
                                                     A, B, w0b, w1b, A2, ovf);
                int isum = dp4a_ss(xv.x, w0, 0);
                isum = dp4a_ss(xv.y, w1, isum);
                float contrib = (A * dxv) * float(isum);
                if constexpr (kNB) {
                    if (B != 0.f) contrib = fmaf(-B, s8v, contrib);
                }
                if constexpr (kOvf) {
                    if (ovf != 0) {
                        uint32_t m0 = 0, m1 = 0;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            m0 |= ((ovf >> j) & 1u) << (8 * j);
                            m1 |= ((ovf >> (4 + j)) & 1u) << (8 * j);
                        }
                        int oc = dp4a_ss(xv.x, m0, 0);
                        oc = dp4a_ss(xv.y, m1, oc);
                        contrib = fmaf(A * dxv, float(oc), contrib);
                    }
                }
                acc[r] += contrib;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float a = warp_sum_f(acc[r]);
        if (lane == 0 && row0 + r < N) y[row0 + r] = a;
    }
}

// Q3_K paired-chunk GEMV: requires 4-byte aligned rows and even chunk count
// (K % 512 == 0; all model matrices). Even chunks use aligned 32-bit loads,
// odd chunks use static shift-pair loads (no runtime alignment branch).
template <int R, int UP, bool CS>
__global__ void __launch_bounds__(256, 3) gemv_q3k_kernel(
    const uint8_t* __restrict__ W, int64_t rb, int64_t N, int64_t K,
    const int8_t* __restrict__ qx, const float* __restrict__ dx, float* __restrict__ y) {
    constexpr int kPairBytes = 2 * 110;
    const int lane = int(threadIdx.x) & 31;
    const int warp = int(threadIdx.x) >> 5;
    const int64_t row0 = (int64_t(blockIdx.x) * 8 + warp) * R;
    if (row0 >= N) return;
    const uint8_t* rp[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int64_t rr = (row0 + r < N) ? (row0 + r) : row0;
        rp[r] = W + uint64_t(rr) * uint64_t(rb);
    }
    const int e = lane & 3;
    const int lgrp = lane >> 2;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
    const int8_t* xq = qx + lane * 8;
    const float* xdp = dx + lgrp;
    const int64_t npairs = K >> 9;
    int64_t p = 0;
    for (; p + UP <= npairs; p += UP) {
#pragma unroll
        for (int u = 0; u < UP; ++u) {
            const int64_t off0 = (p + u) * kPairBytes;
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const uint2 xv = *reinterpret_cast<const uint2*>(xq);
                const float dxv = *xdp;
                xq += 256;
                xdp += 8;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    uint32_t w0, w1, ovf = 0;
                    float A = 0.f;
                    const uint8_t* blk = rp[r] + off0 + k * 110;
                    if (k == 0)
                        q3k_decode_chunk<true, CS>(blk, lgrp, e, w0, w1, A, ovf);
                    else
                        q3k_decode_chunk<false, CS>(blk, lgrp, e, w0, w1, A, ovf);
                    int isum = dp4a_ss(xv.x, w0, 0);
                    isum = dp4a_ss(xv.y, w1, isum);
                    float contrib = (A * dxv) * float(isum);
                    if (ovf != 0) {
                        uint32_t m0 = 0, m1 = 0;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            m0 |= ((ovf >> j) & 1u) << (8 * j);
                            m1 |= ((ovf >> (4 + j)) & 1u) << (8 * j);
                        }
                        int oc = dp4a_ss(xv.x, m0, 0);
                        oc = dp4a_ss(xv.y, m1, oc);
                        contrib = fmaf(A * dxv, float(oc), contrib);
                    }
                    acc[r] += contrib;
                }
            }
        }
    }
    for (; p < npairs; ++p) {
        const int64_t off0 = p * kPairBytes;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint2 xv = *reinterpret_cast<const uint2*>(xq);
            const float dxv = *xdp;
            xq += 256;
            xdp += 8;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                uint32_t w0, w1, ovf = 0;
                float A = 0.f;
                const uint8_t* blk = rp[r] + off0 + k * 110;
                if (k == 0)
                    q3k_decode_chunk<true, CS>(blk, lgrp, e, w0, w1, A, ovf);
                else
                    q3k_decode_chunk<false, CS>(blk, lgrp, e, w0, w1, A, ovf);
                int isum = dp4a_ss(xv.x, w0, 0);
                isum = dp4a_ss(xv.y, w1, isum);
                float contrib = (A * dxv) * float(isum);
                if (ovf != 0) {
                    uint32_t m0 = 0, m1 = 0;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        m0 |= ((ovf >> j) & 1u) << (8 * j);
                        m1 |= ((ovf >> (4 + j)) & 1u) << (8 * j);
                    }
                    int oc = dp4a_ss(xv.x, m0, 0);
                    oc = dp4a_ss(xv.y, m1, oc);
                    contrib = fmaf(A * dxv, float(oc), contrib);
                }
                acc[r] += contrib;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float a = warp_sum_f(acc[r]);
        if (lane == 0 && row0 + r < N) y[row0 + r] = a;
    }
}

// Split-K GEMV for small N (e.g. K/V projections, N=256): one 128-thread
// block per output row, 4 warps split K chunks, deterministic smem reduction.
template <int QT>
__global__ void __launch_bounds__(128) gemv_q8_splitk_kernel(
    const uint8_t* __restrict__ W, int64_t rb, int64_t N, int64_t K,
    const int8_t* __restrict__ qx, const float* __restrict__ dx,
    const float* __restrict__ sx8, float* __restrict__ y) {
    constexpr bool kNB = s8::Trait<QT>::kNB > 0;
    constexpr bool kOvf = s8::Trait<QT>::kOvf;
    constexpr int kStepBytes = (256 / int(type_block_elems(QT))) * int(type_block_bytes(QT));
    __shared__ float spart[4];
    const int64_t row = int64_t(blockIdx.x);
    if (row >= N) return;
    const int lane = int(threadIdx.x) & 31;
    const int warp = int(threadIdx.x) >> 5;
    const int e = lane & 3;
    const int lgrp = lane >> 2;
    const uint8_t* rp = W + uint64_t(row) * uint64_t(rb);
    const int64_t nb = K >> 8;
    float acc = 0.f;
    for (int64_t c = warp; c < nb; c += 4) {
        const uint2 xv = *reinterpret_cast<const uint2*>(qx + c * 256 + lane * 8);
        const float dxv = dx[c * 8 + lgrp];
        const float s8v = sx8[c * 32 + lane];
        uint32_t w0, w1, w0b = 0, w1b = 0, ovf = 0;
        float A, B = 0.f, A2 = 0.f;
        decode_lane8<QT, false, false, true>(rp + c * kStepBytes, nullptr, lgrp, e, w0, w1,
                                              A, B, w0b, w1b, A2, ovf);
        int isum = dp4a_ss(xv.x, w0, 0);
        isum = dp4a_ss(xv.y, w1, isum);
        float contrib = (A * dxv) * float(isum);
        if constexpr (kNB) {
            if (B != 0.f) contrib = fmaf(-B, s8v, contrib);
        }
        if constexpr (kOvf) {
            if (ovf != 0) {
                uint32_t m0 = 0, m1 = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    m0 |= ((ovf >> j) & 1u) << (8 * j);
                    m1 |= ((ovf >> (4 + j)) & 1u) << (8 * j);
                }
                int oc = dp4a_ss(xv.x, m0, 0);
                oc = dp4a_ss(xv.y, m1, oc);
                contrib = fmaf(A * dxv, float(oc), contrib);
            }
        }
        acc += contrib;
    }
    const float a = warp_sum_f(acc);
    if (lane == 0) spart[warp] = a;
    __syncthreads();
    if (threadIdx.x == 0) y[row] = (spart[0] + spart[1]) + (spart[2] + spart[3]);
}


// ---------------------------------------------------------------------------
// Batched verify GEMV (M=2..16 tokens): BM=64 (O) x BN=16 (tokens) x BK=64,
// 4 warps (128 threads), mma.m16n8k32.s32.s8.s8.s32. Weights decode once per
// batch into SMEM (swizzled int8 tile + per-k32 scale + B_w), activations
// staged from q8_1. Accumulators flush per k32 group (exact contract).
// ---------------------------------------------------------------------------
__device__ __forceinline__ int off64v(int r, int c) {
    return r * 64 + ((c ^ ((r >> 1) & 3)) << 4);
}
__device__ __forceinline__ void ldm4v(uint32_t r[4], unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}

__device__ __forceinline__ void cp16s_v(unsigned sdst, const void* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sdst), "l"(src),
                 "r"(bytes));
}
__device__ __forceinline__ void cpcommit_v() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cpwait_v() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

template <int QT, bool IQ2_TWO, bool NB>
struct VerSmem {
    static constexpr bool kOvf = (QT == T_Q3_K);
    static constexpr int kA = 0;                    // 64x64 int8 swizzled
    static constexpr int kA2 = 4096;                // IQ2 second component / Q3_K ovf mask
    static constexpr int kAw = kA2 + ((IQ2_TWO || kOvf) ? 4096 : 0);  // 64x2 floats
    static constexpr int kAw2 = kAw + 512;              // 64x2 floats (IQ2)
    static constexpr int kBw = kAw2 + (IQ2_TWO ? 512 : 0);  // 64x2x4 floats (NB)
    static constexpr int kX = kBw + (NB ? 2048 : 0);     // 16x64 int8 swizzled
    static constexpr int kDx = kX + 1024;                // 2x16 floats
    static constexpr int kSx = kDx + 128;                // 2x16x4 floats (NB)
    static constexpr int kBytes = kSx + (NB ? 512 : 0);
};

template <int QT, bool IQ2_TWO, bool NB>
__global__ void __launch_bounds__(128) gemm_s8_ver_kernel(
    const uint8_t* __restrict__ W, int64_t rb, int O, int T, int K,
    const int8_t* __restrict__ qx, const float* __restrict__ dx,
    const float* __restrict__ sx8, float* __restrict__ Y) {
    using SM = VerSmem<QT, IQ2_TWO, NB>;
    extern __shared__ __align__(16) uint8_t smem[];
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int o0 = int(blockIdx.x) * 64;
    const int nbk = K / 64;
    constexpr int kStepBytes =
        (256 / int(type_block_elems(QT))) * int(type_block_bytes(QT));
    uint8_t* smA = smem + SM::kA;
    uint8_t* smA2 = smem + SM::kA2;
    float* smAw = reinterpret_cast<float*>(smem + SM::kAw);
    float* smAw2 = reinterpret_cast<float*>(smem + SM::kAw2);
    float* smBw = reinterpret_cast<float*>(smem + SM::kBw);
    uint8_t* smX = smem + SM::kX;
    float* smDx = reinterpret_cast<float*>(smem + SM::kDx);
    float* smSx = reinterpret_cast<float*>(smem + SM::kSx);
    const unsigned sm_base = static_cast<unsigned>(__cvta_generic_to_shared(smem));

    float acc[2][4];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[j][q] = 0.f;

    const int row_g = warp * 16 + g;
    const int row_h = row_g + 8;
    const int arl = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ach = (lane >> 4) & 1;
    const int brl = ((lane >> 3) & 1) * 8 + (lane & 7);
    const int khalf = (lane >> 4) & 1;

    for (int kb = 0; kb < nbk; ++kb) {
        // ---- decode weights + scales into SMEM ----
        const int c256 = kb >> 2;
        const int ib0 = (kb & 3) * 2;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = tid + i * 128;   // 0..511
            const int e = d & 3;
            const int kg = (d >> 2) & 1;
            const int r = d >> 3;          // 0..63
            const int row = o0 + r;
            uint32_t w0 = 0, w1 = 0, w0b = 0, w1b = 0, ovf = 0;
            float A = 0.f, B = 0.f, A2 = 0.f;
            if (row < O) {
                const uint8_t* row_c = W + uint64_t(row) * uint64_t(rb) + size_t(c256) * kStepBytes;
                decode_lane8<QT, IQ2_TWO, false, false>(row_c, nullptr, ib0 + kg, e, w0, w1, A,
                                                        B, w0b, w1b, A2, ovf);
            }
            const int ch = kg * 2 + (e >> 1);
            const int off = off64v(r, ch) + (e & 1) * 8;
            *reinterpret_cast<uint2*>(smA + off) = make_uint2(w0, w1);
            if constexpr (IQ2_TWO) {
                *reinterpret_cast<uint2*>(smA2 + off) = make_uint2(w0b, w1b);
            }
            if constexpr (SM::kOvf) {
                uint32_t m0 = 0, m1 = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    m0 |= ((ovf >> j) & 1u) << (8 * j);
                    m1 |= ((ovf >> (4 + j)) & 1u) << (8 * j);
                }
                *reinterpret_cast<uint2*>(smA2 + off) = make_uint2(m0, m1);
            }
            if (e == 0) {
                smAw[r * 2 + kg] = A;
                if constexpr (IQ2_TWO) smAw2[r * 2 + kg] = A2;
            }
            if constexpr (NB) smBw[(r * 2 + kg) * 4 + e] = B;
        }
        // ---- stage activation tile (cp.async) + scales ----
        if (tid < 64) {
            const int t = tid >> 2;
            const int ch = tid & 3;
            const int8_t* src = qx + size_t((t < T) ? t : 0) * size_t(K) + size_t(kb) * 64 + ch * 16;
            const unsigned dst = sm_base + unsigned(SM::kX + off64v(t, ch));
            cp16s_v(dst, src, (t < T) ? 16 : 0);
        }
        cpcommit_v();
        if (tid < 32) {
            const int kg = tid & 1;
            const int t = tid >> 1;
            smDx[kg * 16 + t] =
                (t < T) ? dx[size_t(t) * (K >> 5) + size_t(kb) * 2 + kg] : 0.f;
        }
        if constexpr (NB) {
            const int e = tid & 3;
            const int kg = (tid >> 2) & 1;
            const int t = tid >> 3;  // 0..15
            smSx[(kg * 16 + t) * 4 + e] =
                (t < T) ? sx8[size_t(t) * (K >> 3) + (size_t(kb) * 2 + kg) * 4 + e] : 0.f;
        }
        cpwait_v<0>();
        __syncthreads();

        // ---- compute (each warp: 16 O rows x 16 tokens) ----
#pragma unroll
        for (int kg = 0; kg < 2; ++kg) {
            uint32_t af[4], bf[4];
            ldm4v(af, sm_base + unsigned(SM::kA + off64v(warp * 16 + arl, 2 * kg + ach)));
            ldm4v(bf, sm_base + unsigned(SM::kX + off64v(brl, 2 * kg + khalf)));
            int tmp[2][4];
            {
                int z = 0;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                    : "=r"(tmp[0][0]), "=r"(tmp[0][1]), "=r"(tmp[0][2]), "=r"(tmp[0][3])
                    : "r"(af[0]), "r"(af[1]), "r"(af[2]), "r"(af[3]), "r"(bf[0]), "r"(bf[2]),
                      "r"(z));
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                    : "=r"(tmp[1][0]), "=r"(tmp[1][1]), "=r"(tmp[1][2]), "=r"(tmp[1][3])
                    : "r"(af[0]), "r"(af[1]), "r"(af[2]), "r"(af[3]), "r"(bf[1]), "r"(bf[3]),
                      "r"(z));
            }
            const float aw_g = smAw[row_g * 2 + kg];
            const float aw_h = smAw[row_h * 2 + kg];
            const float2 dx0 = *reinterpret_cast<const float2*>(&smDx[kg * 16 + 2 * t4]);
            const float2 dx1 = *reinterpret_cast<const float2*>(&smDx[kg * 16 + 8 + 2 * t4]);
            const float s00 = aw_g * dx0.x, s01 = aw_g * dx0.y;
            const float s10 = aw_h * dx0.x, s11 = aw_h * dx0.y;
            const float u00 = aw_g * dx1.x, u01 = aw_g * dx1.y;
            const float u10 = aw_h * dx1.x, u11 = aw_h * dx1.y;
            acc[0][0] = fmaf(float(tmp[0][0]), s00, acc[0][0]);
            acc[0][1] = fmaf(float(tmp[0][1]), s01, acc[0][1]);
            acc[0][2] = fmaf(float(tmp[0][2]), s10, acc[0][2]);
            acc[0][3] = fmaf(float(tmp[0][3]), s11, acc[0][3]);
            acc[1][0] = fmaf(float(tmp[1][0]), u00, acc[1][0]);
            acc[1][1] = fmaf(float(tmp[1][1]), u01, acc[1][1]);
            acc[1][2] = fmaf(float(tmp[1][2]), u10, acc[1][2]);
            acc[1][3] = fmaf(float(tmp[1][3]), u11, acc[1][3]);
            if constexpr (IQ2_TWO || SM::kOvf) {
                uint32_t af2[4];
                ldm4v(af2, sm_base + unsigned(SM::kA2 + off64v(warp * 16 + arl, 2 * kg + ach)));
                int t2[2][4];
                {
                    int z = 0;
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                        : "=r"(t2[0][0]), "=r"(t2[0][1]), "=r"(t2[0][2]), "=r"(t2[0][3])
                        : "r"(af2[0]), "r"(af2[1]), "r"(af2[2]), "r"(af2[3]), "r"(bf[0]),
                          "r"(bf[2]), "r"(z));
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                        : "=r"(t2[1][0]), "=r"(t2[1][1]), "=r"(t2[1][2]), "=r"(t2[1][3])
                        : "r"(af2[0]), "r"(af2[1]), "r"(af2[2]), "r"(af2[3]), "r"(bf[1]),
                          "r"(bf[3]), "r"(z));
                }
                // Q3_K ovf mask uses the same A scale as the primary component.
                const float a2_g = IQ2_TWO ? smAw2[row_g * 2 + kg] : aw_g;
                const float a2_h = IQ2_TWO ? smAw2[row_h * 2 + kg] : aw_h;
                const float w00 = a2_g * dx0.x, w01 = a2_g * dx0.y;
                const float w10 = a2_h * dx0.x, w11 = a2_h * dx0.y;
                const float v00 = a2_g * dx1.x, v01 = a2_g * dx1.y;
                const float v10 = a2_h * dx1.x, v11 = a2_h * dx1.y;
                acc[0][0] = fmaf(float(t2[0][0]), w00, acc[0][0]);
                acc[0][1] = fmaf(float(t2[0][1]), w01, acc[0][1]);
                acc[0][2] = fmaf(float(t2[0][2]), w10, acc[0][2]);
                acc[0][3] = fmaf(float(t2[0][3]), w11, acc[0][3]);
                acc[1][0] = fmaf(float(t2[1][0]), v00, acc[1][0]);
                acc[1][1] = fmaf(float(t2[1][1]), v01, acc[1][1]);
                acc[1][2] = fmaf(float(t2[1][2]), v10, acc[1][2]);
                acc[1][3] = fmaf(float(t2[1][3]), v11, acc[1][3]);
            }
            if constexpr (NB) {
                const float4 bw_g = *reinterpret_cast<const float4*>(&smBw[(row_g * 2 + kg) * 4]);
                const float4 bw_h = *reinterpret_cast<const float4*>(&smBw[(row_h * 2 + kg) * 4]);
                const int t0 = 2 * t4, t1 = t0 + 1, t2i = 8 + t0, t3 = t2i + 1;
                const float4 sx0 = *reinterpret_cast<const float4*>(&smSx[(kg * 16 + t0) * 4]);
                const float4 sx1 = *reinterpret_cast<const float4*>(&smSx[(kg * 16 + t1) * 4]);
                const float4 sx2 = *reinterpret_cast<const float4*>(&smSx[(kg * 16 + t2i) * 4]);
                const float4 sx3 = *reinterpret_cast<const float4*>(&smSx[(kg * 16 + t3) * 4]);
                auto dot4 = [](float4 b, float4 s) {
                    return fmaf(b.x, s.x, fmaf(b.y, s.y, fmaf(b.z, s.z, b.w * s.w)));
                };
                acc[0][0] = fmaf(-1.f, dot4(bw_g, sx0), acc[0][0]);
                acc[0][1] = fmaf(-1.f, dot4(bw_g, sx1), acc[0][1]);
                acc[0][2] = fmaf(-1.f, dot4(bw_h, sx0), acc[0][2]);
                acc[0][3] = fmaf(-1.f, dot4(bw_h, sx1), acc[0][3]);
                acc[1][0] = fmaf(-1.f, dot4(bw_g, sx2), acc[1][0]);
                acc[1][1] = fmaf(-1.f, dot4(bw_g, sx3), acc[1][1]);
                acc[1][2] = fmaf(-1.f, dot4(bw_h, sx2), acc[1][2]);
                acc[1][3] = fmaf(-1.f, dot4(bw_h, sx3), acc[1][3]);
            }
        }
        __syncthreads();
    }
    // Epilogue: Y[t][o] row-major.
    const int org = o0 + row_g;
    const int orh = o0 + row_h;
    const int t0 = 2 * t4, t1 = t0 + 1, t2i = 8 + t0, t3 = t2i + 1;
    if (org < O) {
        if (t0 < T) Y[size_t(t0) * O + org] = acc[0][0];
        if (t1 < T) Y[size_t(t1) * O + org] = acc[0][1];
        if (t2i < T) Y[size_t(t2i) * O + org] = acc[1][0];
        if (t3 < T) Y[size_t(t3) * O + org] = acc[1][1];
    }
    if (orh < O) {
        if (t0 < T) Y[size_t(t0) * O + orh] = acc[0][2];
        if (t1 < T) Y[size_t(t1) * O + orh] = acc[0][3];
        if (t2i < T) Y[size_t(t2i) * O + orh] = acc[1][2];
        if (t3 < T) Y[size_t(t3) * O + orh] = acc[1][3];
    }
}

}  // namespace fd
}  // namespace mg
