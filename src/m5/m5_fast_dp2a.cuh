#pragma once
// Mistral 5 Nano fast quant GEMV / MoE / head kernels (header-only, sm_86).
//
// Design: quant GEMV is dominated by per-weight decode instructions (byte
// extraction, int->float conversion on the quarter-rate XU pipe, sign
// application, scalar FMA).  Instead, this implementation quantizes the
// activation vector x to int16 (one scale per 8-element lane group) and uses
// integer dot-product instructions (dp2a = 2-way int16 x int8 MAC) against the
// decoded int8 weight bytes.  For IQ types the grid values are small integers
// <= 127; signs are applied exactly via XOR/add (two's complement) on packed
// bytes, and the float scale is applied once per block.
//
// Accuracy: weights are exact int8; only x is quantized (int16, scale per 8
// elements, ~1e-5 relative error).  Reduction order and epilogues mirror the
// classic kernels in m5_cuda_quant.cuh; results are deterministic.
//
// All host helpers enqueue kernels on the current device stream (stream 0) and
// manage a small static device workspace lazily.  Public API in m5::fast:
//   gemv_raw(type, W, K, N, row_bytes, x, y, alpha, beta, act)      // M=1
//   gemv_group(pieces, n)                                           // M=1 group
//   gemv_batch(type, W, K, N, rb, x, y, M, act, add_vec, streams_b,
//              mix9, write3, stream_H)                              // M=1..8
//   gemv_batch_group(pieces, n, M)                                  // M=1..8
//   moe_hits(up_type, down_type, up_rb, down_rb, K_up, K_down,
//            up_ptrs, down_ptrs, tok, w, A, M, x, eup, edown)       // hit path
//   head_argmax(type, W, K, N, rb, x, M, d_argmax)                  // fused
//   workspace_reserve(bytes) / workspace_free()
// K must be a multiple of 256 for quantized types.
#include "m5/m5_cuda_quant.cuh"
#include "m5/m5_quant.h"

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <stdexcept>
#include <string>

namespace m5 {
namespace fast_dp2a {

// ---------------------------------------------------------------------------
// PTX integer dot products (dp2a: 2 x (int16 * int8) into int32 accumulator)
// ---------------------------------------------------------------------------
__device__ __forceinline__ int dp2a_lo(int a, uint32_t b, int c) {
    int d;
    asm("dp2a.lo.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
__device__ __forceinline__ int dp2a_hi(int a, uint32_t b, int c) {
    int d;
    asm("dp2a.hi.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

// Low 4 bits of s -> one 0x01 byte per byte position.
__device__ __forceinline__ uint32_t expand_signs4(uint32_t s4) {
    return (s4 * 0x00204081u) & 0x01010101u;
}
// Apply packed signs (0x01 per negative byte) to 4 unsigned small-int grid
// bytes (each in 1..127): exact two's-complement negation, no byte carries.
__device__ __forceinline__ uint32_t apply_signs4(uint32_t g, uint32_t m01) {
    return (g ^ (m01 * 255u)) + m01;
}

// ---------------------------------------------------------------------------
// Per-type weight decode for one 256-element chunk.  `p` points at the chunk
// base of one row; lane l covers elements [chunk*256 + 8l, +8), decoded to 8
// int8 weight bytes packed in w0 (elements 0..3) and w1 (elements 4..7).
// a,b are float scale params (b used by Q4_K min).
// ---------------------------------------------------------------------------
template <int TYPE> struct FastChunk;
template <> struct FastChunk<T_Q8_0> { static constexpr int kBytes = 8 * 34; };
template <> struct FastChunk<T_Q4_K> { static constexpr int kBytes = 144; };
template <> struct FastChunk<T_IQ2_XXS> { static constexpr int kBytes = 66; };
template <> struct FastChunk<T_IQ2_S> { static constexpr int kBytes = 82; };
template <> struct FastChunk<T_IQ3_XXS> { static constexpr int kBytes = 98; };
template <> struct FastChunk<T_IQ3_S> { static constexpr int kBytes = 110; };
template <> struct FastChunk<T_IQ4_XS> { static constexpr int kBytes = 136; };

template <int TYPE>
__device__ __forceinline__ void fast_decode_chunk(const uint8_t* __restrict__ p, int lane,
                                                  uint32_t& w0, uint32_t& w1,
                                                  float& a, float& b);

template <>
__device__ __forceinline__ void fast_decode_chunk<T_Q8_0>(
    const uint8_t* __restrict__ p, int lane, uint32_t& w0, uint32_t& w1, float& a,
    float& b) {
    b = 0.f;
    const uint8_t* blk = p + (lane >> 2) * 34;
    uint16_t d16;
    memcpy(&d16, blk, 2);
    a = __half2float(__ushort_as_half(d16));
    const uint16_t* q = reinterpret_cast<const uint16_t*>(blk + 2 + (lane & 3) * 8);
    w0 = uint32_t(q[0]) | (uint32_t(q[1]) << 16);
    w1 = uint32_t(q[2]) | (uint32_t(q[3]) << 16);
}

template <>
__device__ __forceinline__ void fast_decode_chunk<T_Q4_K>(
    const uint8_t* __restrict__ p, int lane, uint32_t& w0, uint32_t& w1, float& a,
    float& b) {
    const uint32_t d2 = *reinterpret_cast<const uint32_t*>(p);
    const float d = __half2float(__ushort_as_half(uint16_t(d2 & 0xFFFFu)));
    const float dmin = __half2float(__ushort_as_half(uint16_t(d2 >> 16)));
    const uint8_t* sc = p + 4;
    const int sb = lane >> 2;
    const int off = (lane & 3) * 8;
    const uint32_t hi = uint32_t(sb >= 4);
    const uint32_t mhi = uint32_t(-int32_t(hi));
    const uint32_t ba = sc[sb & 3];
    const uint32_t bb = sc[sb + 4];
    const uint32_t bc = sc[sb];
    const uint32_t d_lo = ba & 63u;
    const uint32_t d_hi = (bb & 0xFu) | ((ba >> 6) << 4);
    const uint32_t m_lo = bb & 63u;
    const uint32_t m_hi = (bb >> 4) | ((bc >> 6) << 4);
    const uint32_t d_scale = (d_lo & ~mhi) | (d_hi & mhi);
    const uint32_t m_ = (m_lo & ~mhi) | (m_hi & mhi);
    a = d * float(d_scale);
    b = dmin * float(m_);
    const uint2 q = *reinterpret_cast<const uint2*>(p + 16 + (sb >> 1) * 32 + off);
    const uint32_t shiftb = 4u * uint32_t(sb & 1);
    w0 = (q.x >> shiftb) & 0x0F0F0F0Fu;
    w1 = (q.y >> shiftb) & 0x0F0F0F0Fu;
}

template <>
__device__ __forceinline__ void fast_decode_chunk<T_IQ2_XXS>(
    const uint8_t* __restrict__ p, int lane, uint32_t& w0, uint32_t& w1, float& a,
    float& b) {
    b = 0.f;
    uint16_t d16;
    memcpy(&d16, p, 2);
    a = __half2float(__ushort_as_half(d16));
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const uint8_t* aux8 = p + 2 + 8 * ib32;
    const uint8_t idx = aux8[l];
    uint16_t a0, a1;
    memcpy(&a0, aux8 + 4, 2);
    memcpy(&a1, aux8 + 6, 2);
    const uint32_t aux1 = uint32_t(a0) | (uint32_t(a1) << 16);
    a = a * (0.5f + float(aux1 >> 28)) * 0.25f;
    const uint32_t signs = __ldg(&cu::d_ksigns_iq2xs[(aux1 >> (7 * l)) & 127]);
    const uint2 g = __ldg(reinterpret_cast<const uint2*>(&cu::d_iq2xxs_grid[idx]));
    w0 = apply_signs4(g.x, expand_signs4(signs & 0xF));
    w1 = apply_signs4(g.y, expand_signs4(signs >> 4));
}

template <>
__device__ __forceinline__ void fast_decode_chunk<T_IQ2_S>(
    const uint8_t* __restrict__ p, int lane, uint32_t& w0, uint32_t& w1, float& a,
    float& b) {
    b = 0.f;
    uint16_t d16;
    memcpy(&d16, p, 2);
    a = __half2float(__ushort_as_half(d16));
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const uint8_t* qs = p + 2;
    const uint8_t* qh = p + 66;
    const uint8_t* scales = p + 74;
    const uint8_t* signs = qs + 32;
    const int idx = int(qs[4 * ib32 + l]) | ((int(qh[ib32]) << (8 - 2 * l)) & 0x300);
    const uint8_t sc = scales[ib32];
    a = a * (0.5f + float((l < 2) ? (sc & 0xf) : (sc >> 4))) * 0.25f;
    const uint32_t sgn = signs[4 * ib32 + l];
    const uint2 g = __ldg(reinterpret_cast<const uint2*>(&cu::d_iq2s_grid[idx]));
    w0 = apply_signs4(g.x, expand_signs4(sgn & 0xF));
    w1 = apply_signs4(g.y, expand_signs4(sgn >> 4));
}

template <>
__device__ __forceinline__ void fast_decode_chunk<T_IQ3_XXS>(
    const uint8_t* __restrict__ p, int lane, uint32_t& w0, uint32_t& w1, float& a,
    float& b) {
    b = 0.f;
    uint16_t d16;
    memcpy(&d16, p, 2);
    a = __half2float(__ushort_as_half(d16));
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    uint16_t a0, a1;
    memcpy(&a0, p + 66 + 4 * ib32, 2);
    memcpy(&a1, p + 68 + 4 * ib32, 2);
    const uint32_t aux = uint32_t(a0) | (uint32_t(a1) << 16);
    a = a * (0.5f + float(aux >> 28)) * 0.5f;
    const uint32_t signs = __ldg(&cu::d_ksigns_iq2xs[(aux >> (7 * l)) & 127]);
    uint16_t q01;
    memcpy(&q01, p + 2 + 2 * lane, 2);
    const uint32_t g1 = __ldg(&cu::d_iq3xxs_grid[q01 & 0xFF]);
    const uint32_t g2 = __ldg(&cu::d_iq3xxs_grid[q01 >> 8]);
    w0 = apply_signs4(g1, expand_signs4(signs & 0xF));
    w1 = apply_signs4(g2, expand_signs4(signs >> 4));
}

template <>
__device__ __forceinline__ void fast_decode_chunk<T_IQ3_S>(
    const uint8_t* __restrict__ p, int lane, uint32_t& w0, uint32_t& w1, float& a,
    float& b) {
    b = 0.f;
    uint16_t d16;
    memcpy(&d16, p, 2);
    const float d = __half2float(__ushort_as_half(d16));
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    uint16_t q01;
    memcpy(&q01, p + 2 + 2 * lane, 2);
    const uint32_t q0 = q01 & 0xFF;
    const uint32_t q1 = q01 >> 8;
    const uint32_t qhval = p[66 + ib32];
    const uint32_t sgn = p[74 + lane];
    const uint32_t sc = p[106 + (ib32 >> 1)];
    const uint32_t sel = ((ib32 & 1) ? (sc >> 4) : (sc & 0xF));
    a = d * float(1 + 2 * sel);
    const uint32_t g1 = __ldg(&cu::d_iq3s_grid[q0 | ((qhval << (8 - 2 * l)) & 256u)]);
    const uint32_t g2 = __ldg(&cu::d_iq3s_grid[q1 | ((qhval << (7 - 2 * l)) & 256u)]);
    w0 = apply_signs4(g1, expand_signs4(sgn & 0xF));
    w1 = apply_signs4(g2, expand_signs4(sgn >> 4));
}

template <>
__device__ __forceinline__ void fast_decode_chunk<T_IQ4_XS>(
    const uint8_t* __restrict__ p, int lane, uint32_t& w0, uint32_t& w1, float& a,
    float& b) {
    b = 0.f;
    uint16_t d16, sh;
    memcpy(&d16, p, 2);
    memcpy(&sh, p + 2, 2);
    const float d = __half2float(__ushort_as_half(d16));
    const int ib = lane >> 2;
    const int off = (lane & 3) * 8;
    const uint32_t sl = p[4 + (ib >> 1)];
    const int ls = ((sl >> (4 * (ib & 1))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4);
    a = d * float(ls - 32);
    const uint2 q = *reinterpret_cast<const uint2*>(p + 8 + ib * 16 + (off & 8));
    uint32_t r0 = q.x, r1 = q.y;
    if (off >= 16) {
        r0 >>= 4;
        r1 >>= 4;
    }
    // In-register 16-entry codebook lookup via PRMT (no table loads).
    auto lut4 = [](uint32_t r) -> uint32_t {
        const uint32_t x = r & 0x0F0F0F0Fu;
        const uint32_t y = (x | (x >> 4)) & 0x00FF00FFu;
        const uint32_t sel = (y | (y >> 8)) & 0xFFFFu;  // nibbles n0..n3
        const uint32_t T0 = 0xBFAD9881u, T1 = 0xF6EADDCFu, T2 = 0x26190D01u,
                       T3 = 0x71594535u;
        const uint32_t s7 = sel & 0x7777u;
        const uint32_t lo = __byte_perm(T0, T1, s7);
        const uint32_t hi = __byte_perm(T2, T3, s7);
        const uint32_t m = __byte_perm(0u, 0xFFFFFFFFu, ((sel >> 3) & 0x1111u) << 2);
        return (lo & ~m) | (hi & m);
    };
    w0 = lut4(r0);
    w1 = lut4(r1);
}

// ---------------------------------------------------------------------------
// Workspace (lazy static device buffer, process lifetime)
// ---------------------------------------------------------------------------
struct Workspace {
    void* ptr = nullptr;
    size_t cap = 0;
};
inline Workspace& workspace() {
    static Workspace w;
    return w;
}
inline void* workspace_reserve(size_t bytes) {
    Workspace& w = workspace();
    if (bytes > w.cap) {
        if (w.ptr) {
            cudaFree(w.ptr);  // synchronizes; rare growth only
            w.ptr = nullptr;
            w.cap = 0;
        }
        size_t want = bytes < (4u << 20) ? (4u << 20) : (bytes + bytes / 4);
        cudaError_t e = cudaMalloc(&w.ptr, want);
        if (e != cudaSuccess) {
            w.ptr = nullptr;
            w.cap = 0;
            throw std::runtime_error(std::string("m5::fast workspace cudaMalloc failed: ") +
                                     cudaGetErrorString(e));
        }
        w.cap = want;
    }
    return w.ptr;
}
inline void workspace_free() {
    Workspace& w = workspace();
    if (w.ptr) cudaFree(w.ptr);
    w.ptr = nullptr;
    w.cap = 0;
}
inline size_t align_up(size_t v, size_t a) { return (v + a - 1) / a * a; }

// ---------------------------------------------------------------------------
// Activation quantization: x[rows, K] f32 -> int16 xq[rows, K], scale
// sx[rows, K/8] (one scale per 8-element lane group), xsum8[rows, K/8] (exact
// pairwise sum of the 8 f32 elements, for the Q4_K min correction).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) quantize_x_kernel(
    const float* __restrict__ x, int64_t K, int rows, int16_t* __restrict__ xq,
    float* __restrict__ sx, float* __restrict__ xsum8, bool need_sum) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.y;
    if (row >= rows) return;
    const int sb = blockIdx.x * 8 + warp;  // 32-element subblock index
    if (sb >= int(K >> 5)) return;
    const int64_t i = int64_t(row) * K + int64_t(sb) * 32 + lane;
    const float xf = x[i];
    float amax = fabsf(xf);
#pragma unroll
    for (int off = 1; off < 8; off <<= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float scale = (amax > 0.f) ? (amax / 32767.0f) : 1.0f;
    const float inv = (amax > 0.f) ? (32767.0f / amax) : 0.0f;
    int q = __float2int_rn(xf * inv);
    q = max(-32767, min(32767, q));
    xq[i] = int16_t(q);
    const int g8 = sb * 4 + (lane >> 3);  // 8-element group index
    if ((lane & 7) == 0) sx[int64_t(row) * (K >> 3) + g8] = scale;
    if (need_sum) {
        float s = xf;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1)
            s += __shfl_xor_sync(0xffffffffu, s, off);
        if ((lane & 7) == 0) xsum8[int64_t(row) * (K >> 3) + g8] = s;
    }
}

inline void quantize_x(const float* x, int rows, int64_t K, int16_t* xq, float* sx,
                       float* xsum8, bool need_sum) {
    if (rows <= 0) return;
    if (K % 256 != 0)
        throw std::runtime_error("m5::fast: K must be a multiple of 256");
    const int nsb = int(K >> 5);
    dim3 grid((nsb + 7) / 8, rows);
    quantize_x_kernel<<<grid, 256>>>(x, K, rows, xq, sx, xsum8, need_sum);
}

// ---------------------------------------------------------------------------
// Core device body: one warp processes R output rows over K/256 chunks for
// TT tokens, reading weight chunks once and reusing x across rows.
// ---------------------------------------------------------------------------
template <int TYPE, int TT, int R>
__device__ __forceinline__ void fast_gemv_body(
    const uint8_t* __restrict__ W, int64_t K, int64_t N, uint64_t row_bytes,
    const int16_t* __restrict__ xq, const float* __restrict__ sx,
    const float* __restrict__ xsum8, int64_t row0, int lane,
    float acc[TT][R]) {
    constexpr bool kQ4 = (TYPE == T_Q4_K);
    constexpr int kCB = FastChunk<TYPE>::kBytes;
    const int64_t nb = K >> 8;
    const int64_t nsx = K >> 3;
#pragma unroll
    for (int t = 0; t < TT; ++t)
#pragma unroll
        for (int r = 0; r < R; ++r) acc[t][r] = 0.f;
    const uint8_t* rp[R];
    bool valid[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        valid[r] = (row0 + r) < N;
        rp[r] = W + uint64_t(valid[r] ? (row0 + r) : row0) * row_bytes;
    }
    const uint4* xp[TT];
    const float* sp[TT];
    const float* xsp[TT];
    const int64_t xoff = int64_t(lane) * 8;
    const int64_t soff = lane;
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        xp[t] = reinterpret_cast<const uint4*>(xq + int64_t(t) * K + xoff);
        sp[t] = sx + int64_t(t) * nsx + soff;
        if constexpr (kQ4) xsp[t] = xsum8 + int64_t(t) * nsx + soff;
    }
    for (int64_t c = 0; c < nb; ++c) {
        uint4 xv[TT];
        float sxf[TT];
        float xsu[TT];
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            xv[t] = *xp[t];
            sxf[t] = *sp[t];
            if constexpr (kQ4) xsu[t] = *xsp[t];
            xp[t] += 32;  // 256 int16 = 32 uint4
            sp[t] += 32;  // 32 groups of 8 elements
            if constexpr (kQ4) xsp[t] += 32;
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (!valid[r]) continue;
            uint32_t w0, w1;
            float da, db;
            fast_decode_chunk<TYPE>(rp[r], lane, w0, w1, da, db);
            rp[r] += kCB;
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                int isum = 0;
                isum = dp2a_lo(int(xv[t].x), w0, isum);
                isum = dp2a_hi(int(xv[t].y), w0, isum);
                isum = dp2a_lo(int(xv[t].z), w1, isum);
                isum = dp2a_hi(int(xv[t].w), w1, isum);
                const float f = float(isum);
                if constexpr (kQ4) {
                    const float dotq = sxf[t] * f;
                    acc[t][r] += fmaf(da, dotq, -db * xsu[t]);
                } else {
                    acc[t][r] += (da * sxf[t]) * f;
                }
            }
        }
    }
}

template <int TT, int R>
__device__ __forceinline__ void fast_epilogue(
    int t, int64_t row, int64_t N, float a, bool act, float alpha, float beta,
    float* __restrict__ y, const float* __restrict__ add_vec,
    float* __restrict__ streams, const float* __restrict__ mix9,
    const float* __restrict__ write3, int stream_H) {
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

template <int TYPE, int TT, int R>
__global__ void __launch_bounds__(256) fast_gemv_kernel(
    const uint8_t* __restrict__ W, int64_t K, int64_t N, uint64_t row_bytes,
    const int16_t* __restrict__ xq, const float* __restrict__ sx,
    const float* __restrict__ xsum8, float* __restrict__ y, bool act,
    float alpha, float beta, const float* __restrict__ add_vec,
    float* __restrict__ streams, const float* __restrict__ mix9,
    const float* __restrict__ write3, int stream_H) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row0 = (int64_t(blockIdx.x) * 8 + warp) * R;
    if (row0 >= N) return;
    float acc[TT][R];
    fast_gemv_body<TYPE, TT, R>(W, K, N, row_bytes, xq, sx, xsum8, row0, lane, acc);
#pragma unroll
    for (int t = 0; t < TT; ++t) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float a = acc[t][r];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                a += __shfl_xor_sync(0xffffffffu, a, off);
            if (lane == 0 && row0 + r < N)
                fast_epilogue<TT, R>(t, row0 + r, N, a, act, alpha, beta, y, add_vec,
                                     streams, mix9, write3, stream_H);
        }
    }
}

// ---------------------------------------------------------------------------
// Dense (F32 / F16 / BF16) GEMV bodies used for grouped pieces.
// ---------------------------------------------------------------------------
template <int DK, int TT>
__device__ __forceinline__ void fast_dense_body(
    const uint8_t* __restrict__ W, int64_t K, uint64_t row_bytes, int64_t row,
    const float* __restrict__ x, int lane, float acc[TT]) {
#pragma unroll
    for (int t = 0; t < TT; ++t) acc[t] = 0.f;
    const uint8_t* wr = W + uint64_t(row) * row_bytes;
    if constexpr (DK == cu::kDenseF32) {
        const float* wf = reinterpret_cast<const float*>(wr);
        for (int64_t i = int64_t(lane) * 4; i < K; i += 128) {
            const float4 w = *reinterpret_cast<const float4*>(wf + i);
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float4 xv = *reinterpret_cast<const float4*>(x + int64_t(t) * K + i);
                acc[t] = fmaf(w.x, xv.x, acc[t]);
                acc[t] = fmaf(w.y, xv.y, acc[t]);
                acc[t] = fmaf(w.z, xv.z, acc[t]);
                acc[t] = fmaf(w.w, xv.w, acc[t]);
            }
        }
    } else if constexpr (DK == cu::kDenseBF16) {
        for (int64_t i = int64_t(lane) * 4; i < K; i += 128) {
            const uint2 w = *reinterpret_cast<const uint2*>(wr + size_t(i) * 2);
            const float w0 = __uint_as_float((w.x & 0xffffu) << 16);
            const float w1 = __uint_as_float(w.x & 0xffff0000u);
            const float w2 = __uint_as_float((w.y & 0xffffu) << 16);
            const float w3 = __uint_as_float(w.y & 0xffff0000u);
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float4 xv = *reinterpret_cast<const float4*>(x + int64_t(t) * K + i);
                acc[t] = fmaf(w0, xv.x, acc[t]);
                acc[t] = fmaf(w1, xv.y, acc[t]);
                acc[t] = fmaf(w2, xv.z, acc[t]);
                acc[t] = fmaf(w3, xv.w, acc[t]);
            }
        }
    } else {
        for (int64_t i = int64_t(lane) * 4; i < K; i += 128) {
            const uint2 w = *reinterpret_cast<const uint2*>(wr + size_t(i) * 2);
            const float w0 = __half2float(__ushort_as_half(uint16_t(w.x & 0xffffu)));
            const float w1 = __half2float(__ushort_as_half(uint16_t(w.x >> 16)));
            const float w2 = __half2float(__ushort_as_half(uint16_t(w.y & 0xffffu)));
            const float w3 = __half2float(__ushort_as_half(uint16_t(w.y >> 16)));
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float4 xv = *reinterpret_cast<const float4*>(x + int64_t(t) * K + i);
                acc[t] = fmaf(w0, xv.x, acc[t]);
                acc[t] = fmaf(w1, xv.y, acc[t]);
                acc[t] = fmaf(w2, xv.z, acc[t]);
                acc[t] = fmaf(w3, xv.w, acc[t]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Host-side planning: collect unique x quantizations, reserve workspace once,
// launch all quantize kernels, then return QuantX views.
// ---------------------------------------------------------------------------
inline bool type_is_quant(uint32_t type) {
    return type != T_F32 && type != T_F16 && type != T_BF16;
}
struct QuantX {
    const int16_t* xq = nullptr;
    const float* sx = nullptr;
    const float* xsum8 = nullptr;
};
struct QuantPlanner {
    int rows = 0;
    int n = 0;
    const float* xs[8] = {};
    int64_t ks[8] = {};
    bool sums[8] = {};
    QuantX q[8];
    int rows_alloc = 0;
    QuantPlanner(int r) : rows(r), rows_alloc(r > 4 && r <= 8 ? 8 : r) {}
    int add(const float* x, int64_t K, bool need_sum) {
        for (int i = 0; i < n; ++i)
            if (xs[i] == x && ks[i] == K) {
                sums[i] = sums[i] || need_sum;
                return i;
            }
        if (n >= 8) throw std::runtime_error("m5::fast: too many unique x");
        xs[n] = x;
        ks[n] = K;
        sums[n] = need_sum;
        return n++;
    }
    void commit() {
        if (n == 0) return;
        // rows_alloc may be 8 when rows is 5..7 so TT=8 kernels stay in bounds;
        // unused tail rows are zeroed (xq=0 -> zero contribution).
        // Pad 5..7 rows to 8 only when a TT=8 batch kernel will read them;
        // MoE quantization passes up to 80 rows and must allocate all of them.
        const int ra = (rows > 4 && rows <= 8) ? 8 : rows;
        rows_alloc = ra;
        size_t offs[8];
        size_t total = 0;
        for (int i = 0; i < n; ++i) {
            offs[i] = total;
            const size_t nx = align_up(size_t(ra) * ks[i] * sizeof(int16_t), 256);
            const size_t ns = align_up(size_t(ra) * (ks[i] >> 3) * sizeof(float), 256);
            total += nx + 2 * ns;
        }
        uint8_t* base = reinterpret_cast<uint8_t*>(workspace_reserve(total));
        for (int i = 0; i < n; ++i) {
            uint8_t* p = base + offs[i];
            const size_t nx = align_up(size_t(ra) * ks[i] * sizeof(int16_t), 256);
            const size_t ns = align_up(size_t(ra) * (ks[i] >> 3) * sizeof(float), 256);
            q[i].xq = reinterpret_cast<const int16_t*>(p);
            int16_t* xqp = reinterpret_cast<int16_t*>(p);
            p += nx;
            q[i].sx = reinterpret_cast<const float*>(p);
            float* sxp = reinterpret_cast<float*>(p);
            p += ns;
            q[i].xsum8 = reinterpret_cast<const float*>(p);
            float* xsp = reinterpret_cast<float*>(p);
            if (rows > 0)
                quantize_x(xs[i], rows, ks[i], xqp, sxp, xsp, sums[i]);
            if (ra > rows) {
                cudaMemsetAsync(xqp + size_t(rows) * ks[i], 0,
                                size_t(ra - rows) * ks[i] * sizeof(int16_t), 0);
                cudaMemsetAsync(sxp + size_t(rows) * (ks[i] >> 3), 0,
                                size_t(ra - rows) * (ks[i] >> 3) * sizeof(float), 0);
                if (sums[i])
                    cudaMemsetAsync(xsp + size_t(rows) * (ks[i] >> 3), 0,
                                    size_t(ra - rows) * (ks[i] >> 3) * sizeof(float), 0);
            }
        }
    }
};

// ---------------------------------------------------------------------------
// Single-matrix / group / batch launchers
// ---------------------------------------------------------------------------
constexpr int kFastHidden = 3072;

struct GemvPiece {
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
    const QuantX* qx = nullptr;  // optional pre-quantized x (shared across pieces)
};
struct GemvBatchPiece {
    const uint8_t* W = nullptr;
    int64_t K = 0, N = 0;
    uint64_t rb = 0;
    float* y = nullptr;
    uint32_t type = 0;
    const float* x = nullptr;
    const QuantX* qx = nullptr;  // optional pre-quantized x
};

template <int TYPE, int TT, int R>
inline void launch_quant_single(const uint8_t* W, int64_t K, int64_t N, uint64_t rb,
                                const QuantX& q, float* y, bool act, float alpha,
                                float beta, const float* add_vec, float* streams,
                                const float* mix9, const float* write3, int stream_H) {
    const int64_t blocks = (N + int64_t(8 * R) - 1) / int64_t(8 * R);
    if (blocks <= 0) return;
    fast_gemv_kernel<TYPE, TT, R><<<dim3(unsigned(blocks)), 256>>>(
        W, K, N, rb, q.xq, q.sx, q.xsum8, y, act, alpha, beta, add_vec, streams,
        mix9, write3, stream_H);
}

inline int pick_rows_per_warp(uint32_t type, int64_t N, int TT) {
    if (TT <= 1) return 1;
    if (type == T_Q4_K) return (N >= 2048) ? 2 : 1;
    if (type == T_Q8_0) return (TT >= 8 && N >= 8192) ? 2 : 1;
    return 1;
}

template <int TYPE, int TT>
inline void dispatch_quant_type(uint32_t type, const uint8_t* W, int64_t K, int64_t N,
                                uint64_t rb, const QuantX& q, float* y, bool act,
                                float alpha, float beta, const float* add_vec,
                                float* streams, const float* mix9, const float* write3,
                                int stream_H, int R) {
    (void)type;
    if (R == 2)
        launch_quant_single<TYPE, TT, 2>(W, K, N, rb, q, y, act, alpha, beta, add_vec,
                                         streams, mix9, write3, stream_H);
    else
        launch_quant_single<TYPE, TT, 1>(W, K, N, rb, q, y, act, alpha, beta, add_vec,
                                         streams, mix9, write3, stream_H);
}

template <int TT>
inline void dispatch_quant_single(uint32_t type, const uint8_t* W, int64_t K, int64_t N,
                                  uint64_t rb, const QuantX& q, float* y, bool act,
                                  float alpha, float beta, const float* add_vec,
                                  float* streams, const float* mix9, const float* write3,
                                  int stream_H, int R) {
    switch (type) {
        case T_Q8_0:
            dispatch_quant_type<T_Q8_0, TT>(type, W, K, N, rb, q, y, act, alpha, beta,
                                            add_vec, streams, mix9, write3, stream_H, R);
            break;
        case T_Q4_K:
            dispatch_quant_type<T_Q4_K, TT>(type, W, K, N, rb, q, y, act, alpha, beta,
                                            add_vec, streams, mix9, write3, stream_H, R);
            break;
        case T_IQ2_XXS:
            dispatch_quant_type<T_IQ2_XXS, TT>(type, W, K, N, rb, q, y, act, alpha, beta,
                                               add_vec, streams, mix9, write3, stream_H, R);
            break;
        case T_IQ2_S:
            dispatch_quant_type<T_IQ2_S, TT>(type, W, K, N, rb, q, y, act, alpha, beta,
                                             add_vec, streams, mix9, write3, stream_H, R);
            break;
        case T_IQ3_XXS:
            dispatch_quant_type<T_IQ3_XXS, TT>(type, W, K, N, rb, q, y, act, alpha, beta,
                                               add_vec, streams, mix9, write3, stream_H, R);
            break;
        case T_IQ3_S:
            dispatch_quant_type<T_IQ3_S, TT>(type, W, K, N, rb, q, y, act, alpha, beta,
                                             add_vec, streams, mix9, write3, stream_H, R);
            break;
        case T_IQ4_XS:
            dispatch_quant_type<T_IQ4_XS, TT>(type, W, K, N, rb, q, y, act, alpha, beta,
                                              add_vec, streams, mix9, write3, stream_H, R);
            break;
        default:
            throw std::runtime_error("m5::fast: unsupported quant type " +
                                     std::to_string(type));
    }
}

template <int DK, int TT, int R>
__global__ void __launch_bounds__(256) fast_dense_gemv_kernel(
    const uint8_t* __restrict__ W, int64_t K, int64_t N, uint64_t row_bytes,
    const float* __restrict__ x, float* __restrict__ y, bool act, float alpha,
    float beta, const float* __restrict__ add_vec, float* __restrict__ streams,
    const float* __restrict__ mix9, const float* __restrict__ write3,
    int stream_H) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row0 = (int64_t(blockIdx.x) * 8 + warp) * R;
    if (row0 >= N) return;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int64_t row = row0 + r;
        if (row >= N) break;
        float acc[TT];
        fast_dense_body<DK, TT>(W, K, row_bytes, row, x, lane, acc);
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            float a = acc[t];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                a += __shfl_xor_sync(0xffffffffu, a, off);
            if (lane == 0)
                fast_epilogue<TT, R>(t, row, N, a, act, alpha, beta, y, add_vec,
                                     streams, mix9, write3, stream_H);
        }
    }
}

inline void gemv_raw(uint32_t type, const uint8_t* W, int64_t K, int64_t N, uint64_t rb,
                     const float* x, float* y, float alpha = 1.f, float beta = 0.f,
                     bool act = false, const QuantX* q_override = nullptr) {
    if (type_is_quant(type)) {
        QuantX qx;
        if (q_override) {
            qx = *q_override;
        } else {
            QuantPlanner qp(1);
            const int qi = qp.add(x, K, type == T_Q4_K);
            qp.commit();
            qx = qp.q[qi];
        }
        dispatch_quant_single<1>(type, W, K, N, rb, qx, y, act, alpha, beta,
                                 nullptr, nullptr, nullptr, nullptr, 0,
                                 pick_rows_per_warp(type, N, 1));
    } else if (type == T_F32) {
        fast_dense_gemv_kernel<cu::kDenseF32, 1, 1><<<int((N + 7) / 8), 256>>>(
            W, K, N, rb, x, y, act, alpha, beta, nullptr, nullptr, nullptr, nullptr, 0);
    } else if (type == T_BF16) {
        fast_dense_gemv_kernel<cu::kDenseBF16, 1, 1><<<int((N + 7) / 8), 256>>>(
            W, K, N, rb, x, y, act, alpha, beta, nullptr, nullptr, nullptr, nullptr, 0);
    } else {
        fast_dense_gemv_kernel<cu::kDenseF16, 1, 1><<<int((N + 7) / 8), 256>>>(
            W, K, N, rb, x, y, act, alpha, beta, nullptr, nullptr, nullptr, nullptr, 0);
    }
}

template <int DK, int TT, int R>
inline void launch_dense_batch(const uint8_t* W, int64_t K, int64_t N, uint64_t rb,
                               const float* x, float* y, bool act, float alpha,
                               float beta, const float* add_vec, float* streams,
                               const float* mix9, const float* write3, int stream_H) {
    const int blocks = int((N + int64_t(8 * R) - 1) / int64_t(8 * R));
    if (blocks <= 0) return;
    fast_dense_gemv_kernel<DK, TT, R><<<blocks, 256>>>(
        W, K, N, rb, x, y, act, alpha, beta, add_vec, streams, mix9, write3, stream_H);
}

inline void gemv_batch(uint32_t type, const uint8_t* W, int64_t K, int64_t N, uint64_t rb,
                       const float* x, float* y, int M, bool act = false,
                       const float* add_vec = nullptr, float* streams_b = nullptr,
                       const float* mix9 = nullptr, const float* write3 = nullptr,
                       int stream_H = 0, const QuantX* q_override = nullptr) {
    if (M <= 0) return;
    if (M > 8) throw std::runtime_error("m5::fast::gemv_batch: M > 8");
    if (!type_is_quant(type)) {
        auto ld = [&](auto tt) {
            constexpr int TT = decltype(tt)::value;
            if (type == T_F32)
                launch_dense_batch<cu::kDenseF32, TT, 1>(W, K, N, rb, x, y, act, 1.f, 0.f,
                                                         add_vec, streams_b, mix9,
                                                         write3, stream_H);
            else if (type == T_BF16)
                launch_dense_batch<cu::kDenseBF16, TT, 1>(W, K, N, rb, x, y, act, 1.f,
                                                          0.f, add_vec, streams_b, mix9,
                                                          write3, stream_H);
            else
                launch_dense_batch<cu::kDenseF16, TT, 1>(W, K, N, rb, x, y, act, 1.f, 0.f,
                                                         add_vec, streams_b, mix9,
                                                         write3, stream_H);
        };
        if (M == 1) ld(std::integral_constant<int, 1>{});
        else if (M == 2) ld(std::integral_constant<int, 2>{});
        else if (M == 3) ld(std::integral_constant<int, 3>{});
        else if (M == 4) ld(std::integral_constant<int, 4>{});
        else ld(std::integral_constant<int, 8>{});
        return;
    }
    QuantX qx;
    if (q_override) {
        qx = *q_override;
    } else {
        QuantPlanner qp(M);
        const int qi = qp.add(x, K, type == T_Q4_K);
        qp.commit();
        qx = qp.q[qi];
    }
    const int R = pick_rows_per_warp(type, N, M);
    auto ld = [&](auto tt) {
        constexpr int TT = decltype(tt)::value;
        dispatch_quant_single<TT>(type, W, K, N, rb, qx, y, act, 1.f, 0.f,
                                  add_vec, streams_b, mix9, write3, stream_H, R);
    };
    if (M == 1) ld(std::integral_constant<int, 1>{});
    else if (M == 2) ld(std::integral_constant<int, 2>{});
    else if (M == 3) ld(std::integral_constant<int, 3>{});
    else if (M == 4) ld(std::integral_constant<int, 4>{});
    else ld(std::integral_constant<int, 8>{});
}

// ---------------------------------------------------------------------------
// Grouped heterogeneous GEMV (one launch per group; shared x quantized once).
// ---------------------------------------------------------------------------
constexpr int kMaxGroupPieces = 6;
constexpr int kMaxGroupUniqueX = 6;

struct GroupPieceArg {
    const uint8_t* W;
    int64_t K, N;
    uint64_t rb;
    float* y;
    uint32_t type;
    const int16_t* xq;
    const float* sx;
    const float* xsum8;
    const float* x;
    const float* add_vec;
    float* streams;
    const float* mix9;
    const float* write3;
};
struct GroupArg {
    GroupPieceArg m[kMaxGroupPieces];
    int32_t blocks[kMaxGroupPieces];
    int32_t n;
    int32_t stream_H;
    bool act;
};

template <int TT, int R>
__global__ void __launch_bounds__(256) fast_gemv_group_kernel(GroupArg g) {
    int b = blockIdx.x;
    int mi = 0;
    while (mi < g.n && b >= g.blocks[mi]) {
        b -= g.blocks[mi];
        ++mi;
    }
    if (mi >= g.n) return;
    const GroupPieceArg& d = g.m[mi];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row0 = (int64_t(b) * 8 + warp) * R;
    if (row0 >= d.N) return;
    if (d.type == T_F32 || d.type == T_F16 || d.type == T_BF16) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int64_t row = row0 + r;
            if (row >= d.N) break;
            float acc[TT];
            if (d.type == T_F32)
                fast_dense_body<cu::kDenseF32, TT>(d.W, d.K, d.rb, row, d.x, lane, acc);
            else if (d.type == T_BF16)
                fast_dense_body<cu::kDenseBF16, TT>(d.W, d.K, d.rb, row, d.x, lane, acc);
            else
                fast_dense_body<cu::kDenseF16, TT>(d.W, d.K, d.rb, row, d.x, lane, acc);
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                float a = acc[t];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    a += __shfl_xor_sync(0xffffffffu, a, off);
                if (lane == 0)
                    fast_epilogue<TT, R>(t, row, d.N, a, g.act, 1.f, 0.f, d.y, d.add_vec,
                                         d.streams, d.mix9, d.write3, g.stream_H);
            }
        }
        return;
    }
    float acc[TT][R];
    switch (d.type) {
        case T_Q8_0:
            fast_gemv_body<T_Q8_0, TT, R>(d.W, d.K, d.N, d.rb, d.xq, d.sx, d.xsum8,
                                          row0, lane, acc);
            break;
        case T_Q4_K:
            fast_gemv_body<T_Q4_K, TT, R>(d.W, d.K, d.N, d.rb, d.xq, d.sx, d.xsum8,
                                          row0, lane, acc);
            break;
        case T_IQ2_XXS:
            fast_gemv_body<T_IQ2_XXS, TT, R>(d.W, d.K, d.N, d.rb, d.xq, d.sx, d.xsum8,
                                             row0, lane, acc);
            break;
        case T_IQ2_S:
            fast_gemv_body<T_IQ2_S, TT, R>(d.W, d.K, d.N, d.rb, d.xq, d.sx, d.xsum8,
                                           row0, lane, acc);
            break;
        case T_IQ3_XXS:
            fast_gemv_body<T_IQ3_XXS, TT, R>(d.W, d.K, d.N, d.rb, d.xq, d.sx, d.xsum8,
                                             row0, lane, acc);
            break;
        case T_IQ3_S:
            fast_gemv_body<T_IQ3_S, TT, R>(d.W, d.K, d.N, d.rb, d.xq, d.sx, d.xsum8,
                                           row0, lane, acc);
            break;
        case T_IQ4_XS:
            fast_gemv_body<T_IQ4_XS, TT, R>(d.W, d.K, d.N, d.rb, d.xq, d.sx, d.xsum8,
                                            row0, lane, acc);
            break;
        default:
            return;
    }
#pragma unroll
    for (int t = 0; t < TT; ++t) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float a = acc[t][r];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                a += __shfl_xor_sync(0xffffffffu, a, off);
            if (lane == 0 && row0 + r < d.N)
                fast_epilogue<TT, R>(t, row0 + r, d.N, a, g.act, 1.f, 0.f, d.y, d.add_vec,
                                     d.streams, d.mix9, d.write3, g.stream_H);
        }
    }
}

// Split-K kernel for small-N pieces (router gate_inp N=512, latent_down N=768):
// one 128-thread block per output row, 4 warps split K chunks, deterministic
// block reduction.  Dense (F32/F16/BF16) and quantized types supported.
constexpr int kSplitKNW = 4;
constexpr int kSplitKThreads = 32 * kSplitKNW;

template <int TYPE, int TT>
__device__ __forceinline__ void splitk_quant_row(
    const GroupPieceArg& d, int64_t row, int warp, int lane, float acc[TT]) {
    constexpr int kCB = FastChunk<TYPE>::kBytes;
    const int64_t nb = d.K >> 8;
    const int64_t nsx = d.K >> 3;
    const int64_t rowb = uint64_t(row) * d.rb;
    for (int64_t c = warp; c < nb; c += kSplitKNW) {
        uint32_t w0, w1;
        float da, db;
        fast_decode_chunk<TYPE>(d.W + rowb + c * kCB, lane, w0, w1, da, db);
        const uint4* xp = reinterpret_cast<const uint4*>(d.xq + c * 256 + lane * 8);
        const float* sp = d.sx + c * 32 + lane;
        const float* xsp = (TYPE == T_Q4_K) ? (d.xsum8 + c * 32 + lane) : nullptr;
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const uint4 xv = xp[int64_t(t) * nb * 32];
            const float sxf = sp[int64_t(t) * nb * 32];
            int isum = 0;
            isum = dp2a_lo(int(xv.x), w0, isum);
            isum = dp2a_hi(int(xv.y), w0, isum);
            isum = dp2a_lo(int(xv.z), w1, isum);
            isum = dp2a_hi(int(xv.w), w1, isum);
            if constexpr (TYPE == T_Q4_K) {
                const float xs = xsp[int64_t(t) * nb * 32];
                acc[t] += fmaf(da, sxf * float(isum), -db * xs);
            } else {
                acc[t] += (da * sxf) * float(isum);
            }
        }
    }
}

template <int DK, int TT>
__device__ __forceinline__ void splitk_dense_row(
    const GroupPieceArg& d, int64_t row, int warp, int lane, float acc[TT]) {
    const int64_t nsteps = d.K >> 7;  // 128 floats per step
    const uint8_t* wr = d.W + uint64_t(row) * d.rb;
#pragma unroll
    for (int t = 0; t < TT; ++t) acc[t] = 0.f;
    for (int64_t c = warp; c < nsteps; c += kSplitKNW) {
        const int64_t i = c * 128 + lane * 4;
        float w0, w1, w2, w3;
        if constexpr (DK == cu::kDenseF32) {
            const float4 w = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(wr) + i);
            w0 = w.x; w1 = w.y; w2 = w.z; w3 = w.w;
        } else if constexpr (DK == cu::kDenseBF16) {
            const uint2 w = *reinterpret_cast<const uint2*>(wr + size_t(i) * 2);
            w0 = __uint_as_float((w.x & 0xffffu) << 16);
            w1 = __uint_as_float(w.x & 0xffff0000u);
            w2 = __uint_as_float((w.y & 0xffffu) << 16);
            w3 = __uint_as_float(w.y & 0xffff0000u);
        } else {
            const uint2 w = *reinterpret_cast<const uint2*>(wr + size_t(i) * 2);
            w0 = __half2float(__ushort_as_half(uint16_t(w.x & 0xffffu)));
            w1 = __half2float(__ushort_as_half(uint16_t(w.x >> 16)));
            w2 = __half2float(__ushort_as_half(uint16_t(w.y & 0xffffu)));
            w3 = __half2float(__ushort_as_half(uint16_t(w.y >> 16)));
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const float4 xv = *reinterpret_cast<const float4*>(d.x + int64_t(t) * d.K + i);
            acc[t] = fmaf(w0, xv.x, acc[t]);
            acc[t] = fmaf(w1, xv.y, acc[t]);
            acc[t] = fmaf(w2, xv.z, acc[t]);
            acc[t] = fmaf(w3, xv.w, acc[t]);
        }
    }
}

struct SplitKArg {
    GroupPieceArg m[kMaxGroupPieces];
    int32_t row_off[kMaxGroupPieces];
    int32_t n;
    int32_t stream_H;
    bool act;
};

template <int TT>
__global__ void __launch_bounds__(kSplitKThreads) fast_splitk_group_kernel(SplitKArg g) {
    __shared__ float red[kSplitKNW][TT];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t r = blockIdx.x;
    int mi = 0;
    while (mi < g.n && r >= g.row_off[mi + 1]) ++mi;
    if (mi >= g.n) return;
    const GroupPieceArg& d = g.m[mi];
    const int64_t row = r - g.row_off[mi];
    float acc[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) acc[t] = 0.f;
    if (d.type == T_F32 || d.type == T_F16 || d.type == T_BF16) {
        if (d.type == T_F32)
            splitk_dense_row<cu::kDenseF32, TT>(d, row, warp, lane, acc);
        else if (d.type == T_BF16)
            splitk_dense_row<cu::kDenseBF16, TT>(d, row, warp, lane, acc);
        else
            splitk_dense_row<cu::kDenseF16, TT>(d, row, warp, lane, acc);
    } else {
        switch (d.type) {
            case T_Q8_0: splitk_quant_row<T_Q8_0, TT>(d, row, warp, lane, acc); break;
            case T_Q4_K: splitk_quant_row<T_Q4_K, TT>(d, row, warp, lane, acc); break;
            case T_IQ2_XXS: splitk_quant_row<T_IQ2_XXS, TT>(d, row, warp, lane, acc); break;
            case T_IQ2_S: splitk_quant_row<T_IQ2_S, TT>(d, row, warp, lane, acc); break;
            case T_IQ3_XXS: splitk_quant_row<T_IQ3_XXS, TT>(d, row, warp, lane, acc); break;
            case T_IQ3_S: splitk_quant_row<T_IQ3_S, TT>(d, row, warp, lane, acc); break;
            case T_IQ4_XS: splitk_quant_row<T_IQ4_XS, TT>(d, row, warp, lane, acc); break;
            default: break;
        }
    }
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        float a = acc[t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0) red[warp][t] = a;
    }
    __syncthreads();
    if (threadIdx.x < TT) {
        const int t = threadIdx.x;
        float s = 0.f;
#pragma unroll
        for (int w = 0; w < kSplitKNW; ++w) s += red[w][t];
        fast_epilogue<TT, 1>(t, row, d.N, s, g.act, 1.f, 0.f, d.y, d.add_vec, d.streams,
                             d.mix9, d.write3, g.stream_H);
    }
}

inline bool splitk_eligible(const GroupPieceArg& a) {
    // small-N dense/quant pieces with K multiple of 128 (all model matrices)
    return a.N >= 256 && a.N <= 1024 && (a.K % 256) == 0;
}

template <int TT>
inline int launch_splitk_group(const GroupPieceArg* m, int n, int stream_H, bool act,
                               const int* subset, int nsub) {
    SplitKArg g{};
    g.n = nsub;
    g.stream_H = stream_H;
    g.act = act;
    int total = 0;
    for (int i = 0; i < nsub; ++i) {
        g.m[i] = m[subset[i]];
        g.row_off[i] = total;
        total += int(m[subset[i]].N);
    }
    g.row_off[nsub] = total;
    if (total <= 0) return 0;
    fast_splitk_group_kernel<TT><<<total, kSplitKThreads>>>(g);
    return total;
}

template <int TT, int R>
inline void dispatch_group(const GemvPiece* pieces, int n, int stream_H, bool act = false) {
    QuantPlanner qp(TT);
    int qidx[kMaxGroupPieces];
    GroupPieceArg args[kMaxGroupPieces];
    for (int i = 0; i < n; ++i) {
        const GemvPiece& p = pieces[i];
        GroupPieceArg& a = args[i];
        a.W = p.W; a.K = p.K; a.N = p.N; a.rb = p.rb; a.y = p.y; a.type = p.type;
        a.x = p.x; a.add_vec = p.add_vec; a.streams = p.streams; a.mix9 = p.mix9;
        a.write3 = p.write3;
        if (type_is_quant(p.type)) {
            if (p.qx) {
                qidx[i] = -2;
                a.xq = p.qx->xq; a.sx = p.qx->sx; a.xsum8 = p.qx->xsum8;
            } else {
                qidx[i] = qp.add(p.x, p.K, p.type == T_Q4_K);
            }
        } else {
            qidx[i] = -1;
            a.xq = nullptr; a.sx = nullptr; a.xsum8 = nullptr;
        }
    }
    qp.commit();
    int split_idx[kMaxGroupPieces];
    int nsplit = 0, nreg = 0;
    int reg_idx[kMaxGroupPieces];
    const bool use_split = (TT <= 4);
    for (int i = 0; i < n; ++i) {
        if (qidx[i] >= 0) {
            args[i].xq = qp.q[qidx[i]].xq;
            args[i].sx = qp.q[qidx[i]].sx;
            args[i].xsum8 = qp.q[qidx[i]].xsum8;
        }
        if (use_split && splitk_eligible(args[i])) split_idx[nsplit++] = i;
        else reg_idx[nreg++] = i;
    }
    if (nsplit > 0) launch_splitk_group<TT>(args, n, stream_H, act, split_idx, nsplit);
    if (nreg > 0) {
        GroupArg g{};
        g.n = nreg;
        g.stream_H = stream_H;
        g.act = act;
        int total = 0;
        for (int k = 0; k < nreg; ++k) {
            const int i = reg_idx[k];
            g.blocks[k] = int32_t((args[i].N + int64_t(8 * R) - 1) / int64_t(8 * R));
            total += g.blocks[k];
            g.m[k] = args[i];
        }
        if (total > 0) fast_gemv_group_kernel<TT, R><<<total, 256>>>(g);
    }
}

inline void gemv_group(const GemvPiece* pieces, int n) {
    if (n <= 0) return;
    if (n > kMaxGroupPieces)
        throw std::runtime_error("m5::fast::gemv_group: too many pieces");
    dispatch_group<1, 1>(pieces, n, kFastHidden);
}

template <int TT, int R>
inline void dispatch_batch_group(const GemvBatchPiece* pieces, int n) {
    QuantPlanner qp(TT);
    int qidx[kMaxGroupPieces];
    GroupPieceArg args[kMaxGroupPieces];
    for (int i = 0; i < n; ++i) {
        const GemvBatchPiece& p = pieces[i];
        GroupPieceArg& a = args[i];
        a.W = p.W; a.K = p.K; a.N = p.N; a.rb = p.rb; a.y = p.y; a.type = p.type;
        a.x = p.x; a.add_vec = nullptr; a.streams = nullptr; a.mix9 = nullptr;
        a.write3 = nullptr;
        if (type_is_quant(p.type)) {
            if (p.qx) {
                qidx[i] = -2;
                a.xq = p.qx->xq; a.sx = p.qx->sx; a.xsum8 = p.qx->xsum8;
            } else {
                qidx[i] = qp.add(p.x, p.K, p.type == T_Q4_K);
            }
        } else {
            qidx[i] = -1;
            a.xq = nullptr; a.sx = nullptr; a.xsum8 = nullptr;
        }
    }
    qp.commit();
    int split_idx[kMaxGroupPieces];
    int nsplit = 0, nreg = 0;
    int reg_idx[kMaxGroupPieces];
    const bool use_split = (TT <= 4);
    for (int i = 0; i < n; ++i) {
        if (qidx[i] >= 0) {
            args[i].xq = qp.q[qidx[i]].xq;
            args[i].sx = qp.q[qidx[i]].sx;
            args[i].xsum8 = qp.q[qidx[i]].xsum8;
        }
        if (use_split && splitk_eligible(args[i])) split_idx[nsplit++] = i;
        else reg_idx[nreg++] = i;
    }
    if (nsplit > 0) launch_splitk_group<TT>(args, n, 0, false, split_idx, nsplit);
    if (nreg > 0) {
        GroupArg g{};
        g.n = nreg;
        g.stream_H = 0;
        g.act = false;
        int total = 0;
        for (int k = 0; k < nreg; ++k) {
            const int i = reg_idx[k];
            g.blocks[k] = int32_t((args[i].N + int64_t(8 * R) - 1) / int64_t(8 * R));
            total += g.blocks[k];
            g.m[k] = args[i];
        }
        if (total > 0) fast_gemv_group_kernel<TT, R><<<total, 256>>>(g);
    }
}

inline void gemv_batch_group(const GemvBatchPiece* pieces, int n, int M) {
    if (n <= 0) return;
    if (n > kMaxGroupPieces)
        throw std::runtime_error("m5::fast::gemv_batch_group: too many pieces");
    if (M <= 0) return;
    if (M == 1) {
        GemvPiece p[kMaxGroupPieces];
        for (int i = 0; i < n; ++i) {
            p[i].W = pieces[i].W; p[i].K = pieces[i].K; p[i].N = pieces[i].N;
            p[i].rb = pieces[i].rb; p[i].y = pieces[i].y; p[i].type = pieces[i].type;
            p[i].x = pieces[i].x; p[i].qx = pieces[i].qx;
        }
        gemv_group(p, n);
        return;
    }
    if (M == 2) dispatch_batch_group<2, 1>(pieces, n);
    else if (M == 3) dispatch_batch_group<3, 1>(pieces, n);
    else if (M == 4) dispatch_batch_group<4, 1>(pieces, n);
    else if (M <= 8) dispatch_batch_group<8, 1>(pieces, n);
    else throw std::runtime_error("m5::fast::gemv_batch_group: M > 8");
}

// ---------------------------------------------------------------------------
// MoE hit path: grouped/deduplicated expert up (+clamp_relu2) and down (+w),
// with int16 activation quantization and dp2a.  Groups cap at 4 members so
// every group is handled by one TT<=4 pass; expert weights are decoded once
// per group across the member tokens.  Outputs are written at the original
// assignment slots (eup[a*N+row] / edown[a*N+row]) so existing reduce/scatter
// kernels and host-miss accumulation are unchanged.
// ---------------------------------------------------------------------------
constexpr int kFastMaxAssign = 80;   // 8 tokens * 10 experts
constexpr int kFastMaxGroups = 80;

struct MoeArg {
    const uint8_t* ptr[kFastMaxGroups];
    int32_t off[kFastMaxGroups];
    int32_t cnt[kFastMaxGroups];
    int16_t tok[kFastMaxAssign];
    int16_t dst[kFastMaxAssign];
    float wmem[kFastMaxAssign];
    int32_t ngroups;
    int64_t K, N;
    uint64_t rb;
};

template <int TYPE, bool UP, int R>
__global__ void __launch_bounds__(256) fast_moe_kernel(
    MoeArg m, const int16_t* __restrict__ xq, const float* __restrict__ sx,
    float* __restrict__ y) {
    const int g = blockIdx.y;
    if (g >= m.ngroups) return;
    constexpr int kCB = FastChunk<TYPE>::kBytes;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row0 = (int64_t(blockIdx.x) * 8 + warp) * R;
    if (row0 >= m.N) return;
    const int off = m.off[g];
    const int cnt = m.cnt[g];
    const uint8_t* W = m.ptr[g];
    const int64_t nb = m.K >> 8;
    const int64_t nsx = m.K >> 3;
    int64_t xrow[4];
    int16_t adst[4];
    float aw[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < cnt) {
            const int mem = off + i;
            xrow[i] = UP ? int64_t(m.tok[mem]) : int64_t(m.dst[mem]);
            adst[i] = m.dst[mem];
            aw[i] = m.wmem[mem];
        } else {
            xrow[i] = xrow[0];
            adst[i] = 0;
            aw[i] = 0.f;
        }
    }
    const uint8_t* rows[R];
    bool valid[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        valid[r] = (row0 + r) < m.N;
        rows[r] = W + uint64_t(valid[r] ? (row0 + r) : row0) * m.rb;
    }
    const uint4* xp[4];
    const float* sp[4];
    const int64_t xoff = int64_t(lane) * 8;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < cnt) {
            xp[i] = reinterpret_cast<const uint4*>(xq + xrow[i] * m.K + xoff);
            sp[i] = sx + xrow[i] * nsx + lane;
        } else {
            xp[i] = reinterpret_cast<const uint4*>(xq + xrow[0] * m.K + xoff);
            sp[i] = sx + xrow[0] * nsx + lane;
        }
    }
    float acc[4][R];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int r = 0; r < R; ++r) acc[i][r] = 0.f;
    for (int64_t c = 0; c < nb; ++c) {
        uint4 xv[4];
        float sxf[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (i < cnt) {
                xv[i] = *xp[i];
                sxf[i] = *sp[i];
                xp[i] += 32;
                sp[i] += 32;
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (!valid[r]) continue;
            uint32_t w0, w1;
            float da, db;
            fast_decode_chunk<TYPE>(rows[r], lane, w0, w1, da, db);
            rows[r] += kCB;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (i < cnt) {
                    int isum = 0;
                    isum = dp2a_lo(int(xv[i].x), w0, isum);
                    isum = dp2a_hi(int(xv[i].y), w0, isum);
                    isum = dp2a_lo(int(xv[i].z), w1, isum);
                    isum = dp2a_hi(int(xv[i].w), w1, isum);
                    acc[i][r] += (da * sxf[i]) * float(isum);
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < cnt) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float a = acc[i][r];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1)
                    a += __shfl_xor_sync(0xffffffffu, a, o);
                if (lane == 0 && valid[r]) {
                    if constexpr (UP)
                        y[int64_t(adst[i]) * m.N + row0 + r] = cu::clamp_relu2_scalar(a);
                    else
                        y[int64_t(adst[i]) * m.N + row0 + r] = aw[i] * a;
                }
            }
        }
    }
}

template <int TYPE, bool UP, int R>
inline void launch_moe_t(const MoeArg& m, const QuantX& q, float* y, int GRID_R) {
    const int rows = int((m.N + 8 * R - 1) / (8 * R));
    (void)GRID_R;
    dim3 grid(rows, m.ngroups);
    fast_moe_kernel<TYPE, UP, R><<<grid, 256>>>(m, q.xq, q.sx, y);
}

template <bool UP, int R>
inline void dispatch_moe(uint32_t type, const MoeArg& m, const QuantX& q, float* y) {
    switch (type) {
        case T_Q8_0: launch_moe_t<T_Q8_0, UP, R>(m, q, y, 0); break;
        case T_Q4_K: launch_moe_t<T_Q4_K, UP, R>(m, q, y, 0); break;
        case T_IQ2_XXS: launch_moe_t<T_IQ2_XXS, UP, R>(m, q, y, 0); break;
        case T_IQ2_S: launch_moe_t<T_IQ2_S, UP, R>(m, q, y, 0); break;
        case T_IQ3_XXS: launch_moe_t<T_IQ3_XXS, UP, R>(m, q, y, 0); break;
        case T_IQ3_S: launch_moe_t<T_IQ3_S, UP, R>(m, q, y, 0); break;
        case T_IQ4_XS: launch_moe_t<T_IQ4_XS, UP, R>(m, q, y, 0); break;
        default:
            throw std::runtime_error("m5::fast::moe_hits: unsupported quant type");
    }
}

// Builds groups (cap 4 members) on the host from raw assignment arrays and
// enqueues quantize(x), up, quantize(eup), down on stream 0.
inline void moe_hits(uint32_t up_type, uint32_t down_type, uint64_t up_rb,
                     uint64_t down_rb, int64_t K_up, int64_t K_down,
                     const uint8_t* const* up_ptrs, const uint8_t* const* down_ptrs,
                     const int16_t* tok, const float* w, int A, int M,
                     const float* x, float* eup, float* edown, int R_up = 2,
                     int R_down = 2) {
    if (A <= 0) return;
    if (M <= 0) throw std::runtime_error("m5::fast::moe_hits: M <= 0");
    if (A > kFastMaxAssign)
        throw std::runtime_error("m5::fast::moe_hits: A > 80");
    if (K_up % 256 || K_down % 256)
        throw std::runtime_error("m5::fast::moe_hits: K not multiple of 256");
    // Group assignments by up pointer, max 4 members per group (contiguous
    // member lists: two-pass group identity then prefix-sum offsets).
    MoeArg mu{};
    mu.ngroups = 0;
    mu.K = K_up;
    mu.N = 4096;  // kExpertHidden
    mu.rb = up_rb;
    int gid[kFastMaxAssign];
    int cnt[kFastMaxGroups];
    for (int a = 0; a < A; ++a) {
        int g = -1;
        for (int q = 0; q < mu.ngroups; ++q)
            if (mu.ptr[q] == up_ptrs[a] && cnt[q] < 4) { g = q; break; }
        if (g < 0) {
            g = mu.ngroups++;
            mu.ptr[g] = up_ptrs[a];
            cnt[g] = 0;
        }
        gid[a] = g;
        ++cnt[g];
    }
    int cur[kFastMaxGroups];
    int members = 0;
    for (int g = 0; g < mu.ngroups; ++g) {
        mu.off[g] = members;
        cur[g] = members;
        mu.cnt[g] = cnt[g];
        members += cnt[g];
    }
    for (int a = 0; a < A; ++a) {
        const int m = cur[gid[a]]++;
        mu.tok[m] = tok[a];
        mu.dst[m] = int16_t(a);
        mu.wmem[m] = w[a];
    }
    // Quantize x rows (M tokens) then up.
    QuantPlanner qp(M);
    const int qi = qp.add(x, K_up, up_type == T_Q4_K);
    qp.commit();
    if (R_up == 4) dispatch_moe<true, 4>(up_type, mu, qp.q[qi], eup);
    else if (R_up == 1) dispatch_moe<true, 1>(up_type, mu, qp.q[qi], eup);
    else dispatch_moe<true, 2>(up_type, mu, qp.q[qi], eup);
    // Quantize eup rows (A assignments) then down (grouped by down pointer:
    // same grouping as up since each expert has a unique up/down pair).
    MoeArg md{};
    md.ngroups = mu.ngroups;
    for (int g = 0; g < mu.ngroups; ++g) {
        md.ptr[g] = down_ptrs[mu.dst[mu.off[g]]];
        md.off[g] = mu.off[g];
        md.cnt[g] = mu.cnt[g];
    }
    md.rb = down_rb;
    md.K = K_down;
    md.N = 768;
    for (int i = 0; i < A; ++i) {
        md.tok[i] = mu.tok[i];
        md.dst[i] = mu.dst[i];
        md.wmem[i] = mu.wmem[i];
    }
    QuantPlanner qd(A);
    const int qe = qd.add(eup, K_down, down_type == T_Q4_K);
    qd.commit();
    if (R_down == 4) dispatch_moe<false, 4>(down_type, md, qd.q[qe], edown);
    else if (R_down == 1) dispatch_moe<false, 1>(down_type, md, qd.q[qe], edown);
    else dispatch_moe<false, 2>(down_type, md, qd.q[qe], edown);
}

// ---------------------------------------------------------------------------
// Fused output head + argmax (ties broken by lower index, matching
// argmax_rows_kernel).  Per-block partial keys are reduced by a small merge
// kernel; avoids materializing [M, vocab] logits.
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t float_order_u32(float v) {
    uint32_t u = __float_as_uint(v);
    if (u == 0x80000000u) u = 0u;  // treat -0 same as +0
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ unsigned long long argmax_key(float v, int64_t idx) {
    return (uint64_t(float_order_u32(v)) << 32) | uint64_t(~uint32_t(idx));
}

template <int TT, int R>
__global__ void __launch_bounds__(256) fast_head_argmax_kernel(
    const uint8_t* __restrict__ W, int64_t K, int64_t N, uint64_t rb,
    const int16_t* __restrict__ xq, const float* __restrict__ sx,
    const float* __restrict__ xsum8, unsigned long long* __restrict__ keys) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row0 = (int64_t(blockIdx.x) * 8 + warp) * R;
    float bestv[TT];
    int64_t besti[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) { bestv[t] = -INFINITY; besti[t] = -1; }
    if (row0 < N) {
        float acc[TT][R];
        fast_gemv_body<T_Q4_K, TT, R>(W, K, N, rb, xq, sx, xsum8, row0, lane, acc);
#pragma unroll
        for (int t = 0; t < TT; ++t) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float a = acc[t][r];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    a += __shfl_xor_sync(0xffffffffu, a, off);
                if (lane == 0 && row0 + r < N) {
                    if (a > bestv[t] || (a == bestv[t] && (besti[t] < 0 || row0 + r < besti[t]))) {
                        bestv[t] = a;
                        besti[t] = row0 + r;
                    }
                }
            }
        }
    }
    __shared__ float sv[8][8];
    __shared__ int64_t si[8][8];
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            sv[warp][t] = bestv[t];
            si[warp][t] = besti[t];
        }
    }
    __syncthreads();
    if (threadIdx.x < TT) {
        const int t = threadIdx.x;
        float bv = -INFINITY;
        int64_t bi = -1;
        for (int w = 0; w < 8; ++w) {
            const float v = sv[w][t];
            const int64_t idx = si[w][t];
            if (idx >= 0 && (v > bv || (v == bv && (bi < 0 || idx < bi)))) {
                bv = v;
                bi = idx;
            }
        }
        keys[int64_t(t) * gridDim.x + blockIdx.x] = argmax_key(bv, bi);
    }
}

__global__ void __launch_bounds__(256) fast_head_merge_kernel(
    const unsigned long long* __restrict__ keys, int nblocks, int M,
    int32_t* __restrict__ argmax) {
    __shared__ unsigned long long sm[8];
    const int t = blockIdx.x;
    if (t >= M) return;
    unsigned long long best = 0;
    const unsigned long long* kp = keys + int64_t(t) * nblocks;
    for (int i = threadIdx.x; i < nblocks; i += 256) {
        const unsigned long long k = kp[i];
        if (k > best) best = k;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const unsigned long long o = __shfl_xor_sync(0xffffffffu, best, off);
        if (o > best) best = o;
    }
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = best;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned long long b = 0;
        for (int w = 0; w < 8; ++w)
            if (sm[w] > b) b = sm[w];
        argmax[t] = int32_t(~uint32_t(b & 0xFFFFFFFFull));
    }
}

inline unsigned long long* head_keys_buf(size_t bytes) {
    static unsigned long long* p = nullptr;
    static size_t cap = 0;
    if (bytes > cap) {
        if (p) cudaFree(p);
        cudaError_t e = cudaMalloc(&p, bytes);
        if (e != cudaSuccess) { p = nullptr; cap = 0; throw std::runtime_error("m5::fast head keys alloc"); }
        cap = bytes;
    }
    return p;
}

inline void head_argmax_q(uint32_t type, const uint8_t* W, int64_t K, int64_t N, uint64_t rb,
                          const QuantX& q, int M, int32_t* d_argmax) {
    if (type != T_Q4_K)
        throw std::runtime_error("m5::fast::head_argmax: only Q4_K supported");
    if (M <= 0 || M > 8) throw std::runtime_error("m5::fast::head_argmax: M 1..8");
    const int R = (M <= 4) ? 2 : 1;
    const int blocks = int((N + int64_t(8 * R) - 1) / int64_t(8 * R));
    unsigned long long* keys = head_keys_buf(size_t(M) * blocks * sizeof(unsigned long long));
    if (M == 1)
        fast_head_argmax_kernel<1, 2><<<blocks, 256>>>(W, K, N, rb, q.xq, q.sx, q.xsum8, keys);
    else if (M == 2)
        fast_head_argmax_kernel<2, 2><<<blocks, 256>>>(W, K, N, rb, q.xq, q.sx, q.xsum8, keys);
    else if (M == 3)
        fast_head_argmax_kernel<3, 2><<<blocks, 256>>>(W, K, N, rb, q.xq, q.sx, q.xsum8, keys);
    else if (M == 4)
        fast_head_argmax_kernel<4, 2><<<blocks, 256>>>(W, K, N, rb, q.xq, q.sx, q.xsum8, keys);
    else
        fast_head_argmax_kernel<8, 1><<<blocks, 256>>>(W, K, N, rb, q.xq, q.sx, q.xsum8, keys);
    fast_head_merge_kernel<<<M, 256>>>(keys, blocks, M, d_argmax);
}

// type must be T_Q4_K (output head); x is [M, K] floats.
inline void head_argmax(uint32_t type, const uint8_t* W, int64_t K, int64_t N, uint64_t rb,
                        const float* x, int M, int32_t* d_argmax) {
    QuantPlanner qp(M);
    const int qi = qp.add(x, K, true);
    qp.commit();
    head_argmax_q(type, W, K, N, rb, qp.q[qi], M, d_argmax);
}

// ---------------------------------------------------------------------------
// Fused wide_read (RMSNorm over 3 residual streams) + activation quantization
// for H=3072.  Outputs bit-identical `out` to wide_read_rms_batch_kernel and
// also writes xq/sx/xsum8 into the workspace (reused at offset 0; safe because
// all launches are serialized on the stream).  Use with GemvPiece::qx /
// GemvBatchPiece::qx / gemv_raw(..., q_override) / head_argmax_q.
// ---------------------------------------------------------------------------
template <bool NEED_SUM>
__global__ void __launch_bounds__(256) fast_wide_read_rms_quant_kernel(
    const float* __restrict__ streams_b, const float* __restrict__ read3,
    const float* __restrict__ norm_w, int M, int H, float eps,
    float* __restrict__ out_b, int16_t* __restrict__ xq, float* __restrict__ sx,
    float* __restrict__ xsum8) {
    const int t = blockIdx.x;
    if (t >= M) return;
    __shared__ float sxo[3072];
    __shared__ double shd[8];
    const int tid = threadIdx.x;
    const float* streams = streams_b + size_t(t) * 3 * H;
    float* out = out_b + size_t(t) * H;
    const float r0 = read3[0], r1 = read3[1], r2 = read3[2];
    double ss = 0.0;
    for (int i = tid; i < H; i += 256) {
        const float v = r0 * streams[i] + r1 * streams[H + i] + r2 * streams[2 * H + i];
        sxo[i] = v;
        ss += double(v) * double(v);
    }
    // block_sum_d inlined (matches existing wide_read_rms_batch_kernel)
    double vd = ss;
    {
        double v = vd;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if ((tid & 31) == 0) shd[tid >> 5] = v;
        __syncthreads();
        if (tid == 0) {
            double s = 0.0;
            for (int w = 0; w < 8; ++w) s += shd[w];
            shd[0] = s;
        }
        __syncthreads();
        vd = shd[0];
    }
    const float inv = 1.0f / sqrtf(float(vd / double(H)) + eps);
    for (int i = tid; i < H; i += 256) {
        const float v = sxo[i] * inv * norm_w[i];
        out[i] = v;
        sxo[i] = v;
    }
    __syncthreads();
    const int ng = H >> 3;
    const int64_t row = t;
    for (int g = tid; g < ng; g += 256) {
        float v[8];
        float amax = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) { v[j] = sxo[g * 8 + j]; amax = fmaxf(amax, fabsf(v[j])); }
        const float scale = (amax > 0.f) ? (amax / 32767.0f) : 1.0f;
        const float finv = (amax > 0.f) ? (32767.0f / amax) : 0.0f;
        int16_t qv[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int q = __float2int_rn(v[j] * finv);
            q = max(-32767, min(32767, q));
            qv[j] = int16_t(q);
        }
        // 8 int16 = 16 bytes, 16B-aligned
        uint4 pack;
        memcpy(&pack, qv, 16);
        *reinterpret_cast<uint4*>(xq + row * H + g * 8) = pack;
        sx[row * (H >> 3) + g] = scale;
        if constexpr (NEED_SUM) {
            const float s = ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]));
            xsum8[row * (H >> 3) + g] = s;
        }
    }
}

inline QuantX wide_read_rms_quant(const float* streams_b, const float* read3,
                                  const float* norm_w, int M, int H, float eps,
                                  float* out_b, bool need_sum) {
    if (H != 3072) throw std::runtime_error("m5::fast::wide_read_rms_quant: H must be 3072");
    const size_t nx = align_up(size_t(M) * H * sizeof(int16_t), 256);
    const size_t ns = align_up(size_t(M) * (H >> 3) * sizeof(float), 256);
    uint8_t* base = reinterpret_cast<uint8_t*>(workspace_reserve(nx + 2 * ns));
    QuantX q;
    q.xq = reinterpret_cast<const int16_t*>(base);
    q.sx = reinterpret_cast<const float*>(base + nx);
    q.xsum8 = reinterpret_cast<const float*>(base + nx + ns);
    if (need_sum)
        fast_wide_read_rms_quant_kernel<true><<<M, 256>>>(
            streams_b, read3, norm_w, M, H, eps, out_b, const_cast<int16_t*>(q.xq),
            const_cast<float*>(q.sx), const_cast<float*>(q.xsum8));
    else
        fast_wide_read_rms_quant_kernel<false><<<M, 256>>>(
            streams_b, read3, norm_w, M, H, eps, out_b, const_cast<int16_t*>(q.xq),
            const_cast<float*>(q.sx), const_cast<float*>(q.xsum8));
    return q;
}

}  // namespace fast_dp2a
}  // namespace m5
