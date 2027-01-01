#pragma once
// CitrusMaxima int8 activation quantization + dp4a helpers for Mistral 5
// Nano decode (header-only, sm_86).  Replaces per-element FP32 weight
// dequant/FFMA with per-32-element symmetric int8 activation quantization
// (d = amax/127, q = rn(x/d), sum_q kept for the Q4_K min correction) and
// int8 x int8 -> int32 dp4a accumulation.  Weight codebooks are decoded to
// signed int8 bytes matching the GGUF block layouts; the per-32 block float
// scale is applied once per block.  The two-level residual path (q8_2)
// restores exact quality; see m5_fast_q8_2.cuh.
#include "m5/m5_cuda_quant.cuh"
#include "m5/m5_quant.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>

namespace m5 {
namespace fast {
namespace q81 {

// Per-32-element activation block metadata: d = amax/127 (F32), sum_q = sum of
// the 32 signed int8 quantized values (exact integer stored as F32).  The 32
// int8 bytes live in a separate contiguous plane for coalesced uint2 loads.
__device__ __forceinline__ int dp4a_u32(uint32_t a, uint32_t b, int c) {
    return __dp4a(int(a), int(b), c);
}

__device__ __forceinline__ uint32_t expands4(uint32_t s4) {
    return (s4 * 0x00204081u) & 0x01010101u;
}
__device__ __forceinline__ uint32_t applys4(uint32_t g, uint32_t m01) {
    return (g ^ (m01 * 255u)) + m01;
}

// ---------------------------------------------------------------------------
// Weight decode: one 256-element chunk -> lane's 8 signed/unsigned int8 values
// packed in w0 (elements 0..3) and w1 (elements 4..7), plus block floats
// s0 (weight scale; Q4_K d*d_scale) and s1 (Q4_K dmin*min).  Lane->element map
// matches cu::decode_lane exactly (lane*8 + 0..7).
// ---------------------------------------------------------------------------
template <int TYPE, bool CS = false>
__device__ __forceinline__ void decode_i8(const uint8_t* __restrict__ p, int lane,
                                          uint32_t& w0, uint32_t& w1, float& s0,
                                          float& s1) {
    if constexpr (TYPE == T_Q8_0) {
        s1 = 0.f;
        const uint8_t* blk = p + (lane >> 2) * 34;
        uint16_t d16;
        memcpy(&d16, blk, 2);
        s0 = __half2float(__ushort_as_half(d16));
        const uint16_t* q = reinterpret_cast<const uint16_t*>(blk + 2 + (lane & 3) * 8);
        uint16_t q0, q1, q2, q3;
        if constexpr (CS) {
            q0 = __ldcs(q); q1 = __ldcs(q + 1); q2 = __ldcs(q + 2); q3 = __ldcs(q + 3);
        } else {
            q0 = q[0]; q1 = q[1]; q2 = q[2]; q3 = q[3];
        }
        w0 = uint32_t(q0) | (uint32_t(q1) << 16);
        w1 = uint32_t(q2) | (uint32_t(q3) << 16);
    } else if constexpr (TYPE == T_Q4_K) {
        const uint32_t d2 = CS ? __ldcs(reinterpret_cast<const uint32_t*>(p))
                               : *reinterpret_cast<const uint32_t*>(p);
        const float d = __half2float(__ushort_as_half(uint16_t(d2 & 0xFFFFu)));
        const float dmin = __half2float(__ushort_as_half(uint16_t(d2 >> 16)));
        const uint8_t* sc = p + 4;
        const int sb = lane >> 2;
        const int off = (lane & 3) * 8;
        const uint32_t hi = uint32_t(sb >= 4);
        const uint32_t mhi = uint32_t(-int32_t(hi));
        const uint32_t ba = CS ? __ldcs(sc + (sb & 3)) : sc[sb & 3];
        const uint32_t bb = CS ? __ldcs(sc + (sb + 4)) : sc[sb + 4];
        const uint32_t bc = CS ? __ldcs(sc + sb) : sc[sb];
        const uint32_t d_lo = ba & 63u, d_hi = (bb & 0xFu) | ((ba >> 6) << 4);
        const uint32_t m_lo = bb & 63u, m_hi = (bb >> 4) | ((bc >> 6) << 4);
        const uint32_t d_scale = (d_lo & ~mhi) | (d_hi & mhi);
        const uint32_t m_ = (m_lo & ~mhi) | (m_hi & mhi);
        s0 = d * float(d_scale);
        s1 = dmin * float(m_);
        uint2 q;
        if constexpr (CS)
            q = __ldcs(reinterpret_cast<const uint2*>(p + 16 + (sb >> 1) * 32 + off));
        else
            q = *reinterpret_cast<const uint2*>(p + 16 + (sb >> 1) * 32 + off);
        const uint32_t shiftb = 4u * uint32_t(sb & 1);
        w0 = (q.x >> shiftb) & 0x0F0F0F0Fu;
        w1 = (q.y >> shiftb) & 0x0F0F0F0Fu;
    } else if constexpr (TYPE == T_IQ4_XS) {
        uint16_t d16, sh;
        if constexpr (CS) {
            d16 = __ldcs(reinterpret_cast<const uint16_t*>(p));
            sh = __ldcs(reinterpret_cast<const uint16_t*>(p + 2));
        } else {
            memcpy(&d16, p, 2);
            memcpy(&sh, p + 2, 2);
        }
        const float d = __half2float(__ushort_as_half(d16));
        const int ib = lane >> 2, off = (lane & 3) * 8;
        const uint32_t sl = CS ? __ldcs(p + 4 + (ib >> 1)) : p[4 + (ib >> 1)];
        const int ls = ((sl >> (4 * (ib & 1))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4);
        s0 = d * float(ls - 32);
        s1 = 0.f;
        uint2 q;
        if constexpr (CS)
            q = __ldcs(reinterpret_cast<const uint2*>(p + 8 + ib * 16 + (off & 8)));
        else
            q = *reinterpret_cast<const uint2*>(p + 8 + ib * 16 + (off & 8));
        uint32_t r0 = q.x, r1 = q.y;
        if (off >= 16) { r0 >>= 4; r1 >>= 4; }
        const uint32_t x0 = r0 & 0x0F0F0F0Fu, x1 = r1 & 0x0F0F0F0Fu;
        const uint32_t y0 = (x0 | (x0 >> 4)) & 0x00FF00FFu;
        const uint32_t y1 = (x1 | (x1 >> 4)) & 0x00FF00FFu;
        const uint32_t z0 = y0 | (y0 >> 8), z1 = y1 | (y1 >> 8);
        const uint32_t sel = (z0 & 0xFFFFu) | ((z1 & 0xFFFFu) << 16);
        const uint32_t s7 = sel & 0x77777777u;
        const uint32_t T0 = 0xBFAD9881u, T1 = 0xF6EADDCFu, T2 = 0x26190D01u,
                       T3 = 0x71594535u;
        const uint32_t lo0 = __byte_perm(T0, T1, s7), hi0 = __byte_perm(T2, T3, s7);
        const uint32_t lo1 = __byte_perm(T0, T1, s7 >> 16);
        const uint32_t hi1 = __byte_perm(T2, T3, s7 >> 16);
        const uint32_t bit = ((sel >> 3) & 0x11111111u) << 2;
        const uint32_t m0 = __byte_perm(0u, 0xFFFFFFFFu, bit);
        const uint32_t m1 = __byte_perm(0u, 0xFFFFFFFFu, bit >> 16);
        w0 = (lo0 & ~m0) | (hi0 & m0);
        w1 = (lo1 & ~m1) | (hi1 & m1);
    } else if constexpr (TYPE == T_IQ3_S) {
        s1 = 0.f;
        uint16_t d16;
        if constexpr (CS) d16 = __ldcs(reinterpret_cast<const uint16_t*>(p));
        else memcpy(&d16, p, 2);
        const float d = __half2float(__ushort_as_half(d16));
        const int ib32 = lane >> 2;
        const int l = lane & 3;
        uint16_t q01;
        if constexpr (CS) q01 = __ldcs(reinterpret_cast<const uint16_t*>(p + 2 + 2 * lane));
        else memcpy(&q01, p + 2 + 2 * lane, 2);
        const uint32_t q0 = q01 & 0xFF;
        const uint32_t q1 = q01 >> 8;
        const uint32_t qhval = p[66 + ib32];
        const uint32_t sgn = p[74 + lane];
        const uint32_t sc = p[106 + (ib32 >> 1)];
        const uint32_t sel = ((ib32 & 1) ? (sc >> 4) : (sc & 0xF));
        s0 = d * float(1 + 2 * sel);
        const uint32_t g1 = __ldg(&cu::d_iq3s_grid[q0 | ((qhval << (8 - 2 * l)) & 256u)]);
        const uint32_t g2 = __ldg(&cu::d_iq3s_grid[q1 | ((qhval << (7 - 2 * l)) & 256u)]);
        w0 = applys4(g1, expands4(sgn & 0xF));
        w1 = applys4(g2, expands4(sgn >> 4));
    } else if constexpr (TYPE == T_IQ3_XXS) {
        s1 = 0.f;
        uint16_t d16;
        if constexpr (CS) d16 = __ldcs(reinterpret_cast<const uint16_t*>(p));
        else memcpy(&d16, p, 2);
        const float d = __half2float(__ushort_as_half(d16));
        const int ib32 = lane >> 2;
        const int l = lane & 3;
        uint16_t a0, a1;
        if constexpr (CS) {
            a0 = __ldcs(reinterpret_cast<const uint16_t*>(p + 66 + 4 * ib32));
            a1 = __ldcs(reinterpret_cast<const uint16_t*>(p + 68 + 4 * ib32));
        } else {
            memcpy(&a0, p + 66 + 4 * ib32, 2);
            memcpy(&a1, p + 68 + 4 * ib32, 2);
        }
        const uint32_t aux = uint32_t(a0) | (uint32_t(a1) << 16);
        s0 = d * (0.5f + float(aux >> 28)) * 0.5f;
        const uint32_t signs = __ldg(&cu::d_ksigns_iq2xs[(aux >> (7 * l)) & 127]);
        uint16_t q01;
        if constexpr (CS) q01 = __ldcs(reinterpret_cast<const uint16_t*>(p + 2 + 2 * lane));
        else memcpy(&q01, p + 2 + 2 * lane, 2);
        const uint32_t g1 = __ldg(&cu::d_iq3xxs_grid[q01 & 0xFF]);
        const uint32_t g2 = __ldg(&cu::d_iq3xxs_grid[q01 >> 8]);
        w0 = applys4(g1, expands4(signs & 0xF));
        w1 = applys4(g2, expands4(signs >> 4));
    } else if constexpr (TYPE == T_IQ2_S) {
        s1 = 0.f;
        uint16_t d16;
        if constexpr (CS) d16 = __ldcs(reinterpret_cast<const uint16_t*>(p));
        else memcpy(&d16, p, 2);
        const float d = __half2float(__ushort_as_half(d16));
        const int ib32 = lane >> 2;
        const int l = lane & 3;
        const uint8_t* qs = p + 2;
        const uint8_t* qh = p + 66;
        const uint8_t* scales = p + 74;
        const uint8_t* signs_p = qs + 32;
        const uint8_t qsb = CS ? __ldcs(qs + 4 * ib32 + l) : qs[4 * ib32 + l];
        const uint8_t qhb = CS ? __ldcs(qh + ib32) : qh[ib32];
        const uint8_t sc = CS ? __ldcs(scales + ib32) : scales[ib32];
        const uint8_t sgn = CS ? __ldcs(signs_p + 4 * ib32 + l) : signs_p[4 * ib32 + l];
        const int idx = int(qsb) | ((int(qhb) << (8 - 2 * l)) & 0x300);
        s0 = d * (0.5f + float((l < 2) ? (sc & 0xf) : (sc >> 4))) * 0.25f;
        const uint2 g = __ldg(reinterpret_cast<const uint2*>(&cu::d_iq2s_grid[idx]));
        w0 = applys4(g.x, expands4(sgn & 0xF));
        w1 = applys4(g.y, expands4(sgn >> 4));
    } else if constexpr (TYPE == T_IQ2_XXS) {
        s1 = 0.f;
        uint16_t d16;
        if constexpr (CS) d16 = __ldcs(reinterpret_cast<const uint16_t*>(p));
        else memcpy(&d16, p, 2);
        const float d = __half2float(__ushort_as_half(d16));
        const int ib32 = lane >> 2;
        const int l = lane & 3;
        const uint8_t* aux8 = p + 2 + 8 * ib32;
        const uint8_t idx = aux8[l];
        uint16_t a0, a1;
        if constexpr (CS) {
            a0 = __ldcs(reinterpret_cast<const uint16_t*>(aux8 + 4));
            a1 = __ldcs(reinterpret_cast<const uint16_t*>(aux8 + 6));
        } else {
            memcpy(&a0, aux8 + 4, 2);
            memcpy(&a1, aux8 + 6, 2);
        }
        const uint32_t aux1 = uint32_t(a0) | (uint32_t(a1) << 16);
        s0 = d * (0.5f + float(aux1 >> 28)) * 0.25f;
        const uint32_t signs = __ldg(&cu::d_ksigns_iq2xs[(aux1 >> (7 * l)) & 127]);
        const uint2 g = __ldg(reinterpret_cast<const uint2*>(&cu::d_iq2xxs_grid[idx]));
        w0 = applys4(g.x, expands4(signs & 0xF));
        w1 = applys4(g.y, expands4(signs >> 4));
    } else if constexpr (TYPE == T_IQ2_XS) {
        s1 = 0.f;
        uint16_t d16;
        if constexpr (CS) d16 = __ldcs(reinterpret_cast<const uint16_t*>(p));
        else memcpy(&d16, p, 2);
        const float d = __half2float(__ushort_as_half(d16));
        const int ib32 = lane >> 2;
        const int l = lane & 3;
        uint16_t qs16;
        if constexpr (CS) qs16 = __ldcs(reinterpret_cast<const uint16_t*>(p + 2 + 2 * lane));
        else memcpy(&qs16, p + 2 + 2 * lane, 2);
        const uint32_t idx = uint32_t(qs16) & 511u;
        const uint32_t sidx = uint32_t(qs16) >> 9;
        const uint8_t sc = CS ? __ldcs(p + 66 + ib32) : p[66 + ib32];
        const uint32_t nib = (l < 2) ? uint32_t(sc & 0xF) : uint32_t(sc >> 4);
        s0 = d * (0.5f + float(nib)) * 0.25f;
        const uint32_t signs = sidx | ((__popc(sidx) & 1u) << 7);
        const uint2 g = __ldg(reinterpret_cast<const uint2*>(&cu::d_iq2xs_grid[idx]));
        w0 = applys4(g.x, expands4(signs & 0xF));
        w1 = applys4(g.y, expands4(signs >> 4));
    } else {
        s0 = 0.f;
        s1 = 0.f;
        w0 = 0u;
        w1 = 0u;
    }
}

// 256-element chunk byte size for FastChunk<TYPE>::kBytes semantics.
template <int TYPE> struct ChunkBytes;
template <> struct ChunkBytes<T_Q8_0> { static constexpr int kBytes = 8 * 34; };
template <> struct ChunkBytes<T_Q4_K> { static constexpr int kBytes = 144; };
template <> struct ChunkBytes<T_IQ2_XXS> { static constexpr int kBytes = 66; };
template <> struct ChunkBytes<T_IQ2_S> { static constexpr int kBytes = 82; };
template <> struct ChunkBytes<T_IQ2_XS> { static constexpr int kBytes = 74; };
template <> struct ChunkBytes<T_IQ3_XXS> { static constexpr int kBytes = 98; };
template <> struct ChunkBytes<T_IQ3_S> { static constexpr int kBytes = 110; };
template <> struct ChunkBytes<T_IQ4_XS> { static constexpr int kBytes = 136; };

// Per-lane contribution of one chunk for one token: int8 weight x q8_1
// activation dot product with per-32-block scales.  `dv` is the token's
// q8_1 block metadata for the 32-element subgroup lane>>2 of this chunk.
template <int TYPE>
__device__ __forceinline__ void dp4a_apply(float& acc, uint32_t w0, uint32_t w1, float s0,
                                           float s1, uint2 qv, float2 dv) {
    const int di = dp4a_u32(w0, qv.x, dp4a_u32(w1, qv.y, 0));
    if constexpr (TYPE == T_Q4_K) {
        // Each 32-element Q4_K subblock is shared by 4 lanes; the min term
        // uses the exact block sum_q split 1/4 per lane (sums to the full
        // block sum after the warp reduction).
        const float w0s = s0 * dv.x;
        const float w1s = s1 * dv.x;
        acc = fmaf(w0s, float(di), acc - w1s * (0.25f * dv.y));
    } else {
        const float sc = s0 * dv.x;
        acc = fmaf(sc, float(di), acc);
    }
}

// ---------------------------------------------------------------------------
// Activation quantization kernels (one warp per 32-element block).
// q layout: [rows][K] int8 contiguous; ds layout: [rows][K/32] float2(d,sum_q).
// ---------------------------------------------------------------------------
__device__ __forceinline__ int8_t quant_q8_scalar(float v, float inv, int& qsum) {
    int qi = __float2int_rn(v * inv);
    if (qi > 127) qi = 127;
    if (qi < -127) qi = -127;
    qsum = qi;
    return int8_t(qi);
}

template <bool CLAMP>
__global__ void __launch_bounds__(64) quantize_q8_1_kernel(
    const float* __restrict__ x, int64_t K, int rows, int8_t* __restrict__ q,
    float2* __restrict__ ds) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nb32 = int(K >> 5);
    const int wid = int(blockIdx.x) * 2 + warp;
    const int total = rows * nb32;
    if (wid >= total) return;
    const int row = wid / nb32;
    const int bi = wid - row * nb32;
    float v = x[size_t(row) * size_t(K) + size_t(bi) * 32 + size_t(lane)];
    if constexpr (CLAMP) v = cu::clamp_relu2_scalar(v);
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax * (1.0f / 127.0f);
    const float inv = (d > 0.f) ? (1.0f / d) : 0.f;
    int qsum = 0;
    const int8_t qb = quant_q8_scalar(v, inv, qsum);
    int sum = qsum;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    q[size_t(row) * size_t(K) + size_t(bi) * 32 + size_t(lane)] = qb;
    if (lane == 0) ds[size_t(row) * size_t(nb32) + size_t(bi)] = make_float2(d, float(sum));
}

inline void quantize_q8_1(const float* x, int rows, int64_t K, int8_t* q, float2* ds,
                          bool clamp_act = false, cudaStream_t stream = 0) {
    if (rows <= 0) return;
    if ((K & 31) != 0) throw std::runtime_error("quantize_q8_1: K % 32 != 0");
    const int total = rows * int(K >> 5);
    const int blocks = (total + 1) / 2;
    if (clamp_act)
        quantize_q8_1_kernel<true><<<blocks, 64, 0, stream>>>(x, K, rows, q, ds);
    else
        quantize_q8_1_kernel<false><<<blocks, 64, 0, stream>>>(x, K, rows, q, ds);
}

// ---------------------------------------------------------------------------
// Fused RMSNorm + q8_1 quantization (same arithmetic as wide_read_rms_kernel /
// rmsnorm_kernel; adds the q8_1 output planes so the following dp4a GEMV needs
// no extra launch).  Single-block 256-thread kernels (grid.x = M).
// ---------------------------------------------------------------------------
__device__ __forceinline__ double q81_block_sum_d(double v, double* sh) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        double t = 0.0;
        for (int w = 0; w < 8; ++w) t += sh[w];
        sh[0] = t;
    }
    __syncthreads();
    return sh[0];
}

// Quantize an already-materialized row y[0..N) into q[0..N) / ds[0..N/32)
// using the 8 warps of the block.  Caller must have y in shared (or global).
__device__ __forceinline__ void q81_quant_row_block(const float* __restrict__ y, int N,
                                                    int8_t* __restrict__ q,
                                                    float2* __restrict__ ds) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nb32 = N >> 5;
    for (int bi = warp; bi < nb32; bi += 8) {
        const float v = y[bi * 32 + lane];
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float d = amax * (1.0f / 127.0f);
        const float inv = (d > 0.f) ? (1.0f / d) : 0.f;
        int qsum = 0;
        const int8_t qb = quant_q8_scalar(v, inv, qsum);
        int sum = qsum;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            sum += __shfl_xor_sync(0xffffffffu, sum, o);
        q[bi * 32 + lane] = qb;
        if (lane == 0) ds[bi] = make_float2(d, float(sum));
    }
}

// wide_read RMSNorm + q8_1 output (per token row; mirrors wide_read_rms_kernel
// and wide_read_rms_batch_kernel arithmetic exactly).
__global__ void __launch_bounds__(256) wide_read_rms_q8_kernel(
    const float* __restrict__ streams, const float* __restrict__ read3,
    const float* __restrict__ norm_w, int H, float eps, float* __restrict__ out,
    int8_t* __restrict__ q, float2* __restrict__ ds) {
    __shared__ float sx[3072];
    __shared__ double shd[8];
    const int tid = threadIdx.x;
    const float r0 = read3[0], r1 = read3[1], r2 = read3[2];
    double ss = 0.0;
    for (int i = tid; i < H; i += 256) {
        float v = r0 * streams[i] + r1 * streams[H + i] + r2 * streams[2 * H + i];
        sx[i] = v;
        ss += double(v) * double(v);
    }
    const double total = q81_block_sum_d(ss, shd);
    const float inv = 1.0f / sqrtf(float(total / double(H)) + eps);
    for (int i = tid; i < H; i += 256) {
        const float v = sx[i] * inv * norm_w[i];
        out[i] = v;
        sx[i] = v;
    }
    __syncthreads();
    q81_quant_row_block(sx, H, q, ds);
}

__global__ void __launch_bounds__(256) wide_read_rms_batch_q8_kernel(
    const float* __restrict__ streams_b, const float* __restrict__ read3,
    const float* __restrict__ norm_w, int M, int H, float eps,
    float* __restrict__ out_b, int8_t* __restrict__ q, float2* __restrict__ ds) {
    const int t = blockIdx.x;
    if (t >= M) return;
    __shared__ float sx[3072];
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
    const double total = q81_block_sum_d(ss, shd);
    const float inv = 1.0f / sqrtf(float(total / double(H)) + eps);
    for (int i = tid; i < H; i += 256) {
        const float v = sx[i] * inv * norm_w[i];
        out[i] = v;
        sx[i] = v;
    }
    __syncthreads();
    q81_quant_row_block(sx, H, q + size_t(t) * size_t(H), ds + size_t(t) * size_t(H >> 5));
}

// rmsnorm (x -> y) + q8_1 of y (single block; mirrors rmsnorm_kernel /
// rmsnorm_batch_kernel exactly).  N <= 3072.
__global__ void __launch_bounds__(256) rmsnorm_q8_kernel(
    const float* __restrict__ x, const float* __restrict__ w, int N, float eps,
    int8_t* __restrict__ q, float2* __restrict__ ds) {
    __shared__ float sx[3072];
    __shared__ double shd[8];
    const int tid = threadIdx.x;
    double ss = 0.0;
    for (int i = tid; i < N; i += 256) {
        const float v = x[i];
        sx[i] = v;
        ss += double(v) * double(v);
    }
    const double total = q81_block_sum_d(ss, shd);
    const float inv = 1.0f / sqrtf(float(total / double(N)) + eps);
    for (int i = tid; i < N; i += 256) sx[i] = sx[i] * inv * w[i];
    __syncthreads();
    q81_quant_row_block(sx, N, q, ds);
}

template <int TT, int R>
__device__ __forceinline__ void q81_epilogue(int t, int64_t row, int64_t N, float a,
                                             bool act, float alpha, float beta,
                                             float* __restrict__ y,
                                             const float* __restrict__ add_vec,
                                             float* __restrict__ streams,
                                             const float* __restrict__ mix9,
                                             const float* __restrict__ write3,
                                             int stream_H) {
    if (act) a = cu::clamp_relu2_scalar(a);
    if (add_vec) a += add_vec[int64_t(t) * N + row];
    if (alpha != 1.f) a *= alpha;
    if (beta != 0.f) a += beta * y[int64_t(t) * N + row];
    y[int64_t(t) * N + row] = a;
    if (streams) {
        const int64_t H = stream_H;
        float* st = streams + int64_t(t) * 3 * H;
        const float s0 = st[row], s1 = st[H + row], s2 = st[2 * H + row];
        st[row] = mix9[0] * s0 + mix9[1] * s1 + mix9[2] * s2 + write3[0] * a;
        st[H + row] = mix9[3] * s0 + mix9[4] * s1 + mix9[5] * s2 + write3[1] * a;
        st[2 * H + row] = mix9[6] * s0 + mix9[7] * s1 + mix9[8] * s2 + write3[2] * a;
    }
}


}  // namespace q81
}  // namespace fast
}  // namespace m5
