#pragma once
// Mistral 5 Nano fast quant GEMV / MoE / output-head kernels (header-only,
// sm_86).  Exact FP32 arithmetic, bit-identical to the classic kernels in
// m5_cuda_quant.cuh for the same per-row math (same FMA order, block parity
// accumulation, warp reduction and epilogues).
//
// Why this is fast: the classic quant kernels spend most of their issue slots
// decoding weight bytes and converting them to float on the quarter-rate XU
// pipe (I2F).  Here each 256-element weight chunk is decoded to eight floats
// once per row using integer ALU + FP32 magic-OR bit conversion (no I2F),
// reused across all TT verify tokens, and register-blocked across R output
// rows per warp so the float activation loads are shared across rows.  A
// typical dense/mixer/expert matrix runs at 300-420 GB/s (streaming read
// ceiling measured ~433 GB/s) instead of 110-250 GB/s.
//
// Specialised per-type decodes:
//   * IQ3_S/IQ3_XXS/IQ2_S/IQ2_XXS/Q4_K: exact grid/nibble bytes, packed-sign
//     two's-complement byte negation, magic float conversion.
//   * IQ4_XS: in-register 16-entry codebook lookup via PRMT (no table loads).
//   * Q8_0: direct signed-byte magic conversion with 8 rows/lane mapping.
//
// Public API in m5::fast (all enqueue on default stream 0):
//   gemv_raw(type, W, K, N, row_bytes, x, y, alpha, beta, act)
//   gemv_group(pieces, n)                                // M=1, H=3072 streams
//   gemv_batch(type, W, K, N, rb, x, y, M, act, add_vec,
//              streams_b, mix9, write3, stream_H)        // M=1..8
//   gemv_batch_group(pieces, n, M)
//   moe_hits(up_type, down_type, up_rb, down_rb, K_up, K_down,
//            up_ptrs, down_ptrs, tok, w, A, M, x, eup, edown)
//       - dedups identical experts across batch tokens (groups of <=4),
//         writes edown[a*K_down + row] = w[a] * down(up(x_tok[a])) exactly at
//         the original assignment slots (compatible with existing
//         moe_hits_reduce_kernel / moe_scatter_kernel).
//   head_argmax(type /*T_Q4_K*/, W, K, N, rb, x, M, d_argmax)
//       - fused Q4_K head + argmax (lower-index tie-break) for M=1..8; no
//         [M,vocab] logits traffic.
// K must be a multiple of 256 for quantized types (all model matrices are).
#include "m5/m5_cuda_quant.cuh"
#include "m5/m5_quant.h"
#include "m5/m5_fast_dp2a.cuh"
#include "m5/m5_fast_gdn.cuh"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace m5 {
namespace fast {

// ---------------------------------------------------------------------------
// Packed-sign helpers (exact two's-complement negation of small grid bytes)
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t expand_signs4(uint32_t s4) {
    return (s4 * 0x00204081u) & 0x01010101u;
}
__device__ __forceinline__ uint32_t apply_signs4(uint32_t g, uint32_t m01) {
    return (g ^ (m01 * 255u)) + m01;
}

template <int TYPE> struct FastChunk;
template <> struct FastChunk<T_Q8_0> { static constexpr int kBytes = 8 * 34; };
template <> struct FastChunk<T_Q4_K> { static constexpr int kBytes = 144; };
template <> struct FastChunk<T_IQ2_XXS> { static constexpr int kBytes = 66; };
template <> struct FastChunk<T_IQ2_XS> { static constexpr int kBytes = 74; };
template <> struct FastChunk<T_IQ2_S> { static constexpr int kBytes = 82; };
template <> struct FastChunk<T_IQ3_XXS> { static constexpr int kBytes = 98; };
template <> struct FastChunk<T_IQ3_S> { static constexpr int kBytes = 110; };
template <> struct FastChunk<T_IQ4_XS> { static constexpr int kBytes = 136; };

// Decode one 256-element chunk to signed int8 words (w0: elements 0..3,
// w1: elements 4..7) + float scales s0 (and s1 = Q4_K min).  Matches
// cu::decode_lane element/lane mapping exactly.
template <int TYPE, bool CS = false>
__device__ __forceinline__ void decode_signed_chunk(const uint8_t* __restrict__ p,
                                                    int lane, uint32_t& w0, uint32_t& w1,
                                                    float& s0, float& s1);

template <>
__device__ __forceinline__ void decode_signed_chunk<T_Q8_0, false>(
    const uint8_t* __restrict__ p, int lane, uint32_t& w0, uint32_t& w1, float& s0,
    float& s1) {
    s1 = 0.f;
    const uint8_t* blk = p + (lane >> 2) * 34;
    uint16_t d16;
    memcpy(&d16, blk, 2);
    s0 = __half2float(__ushort_as_half(d16));
    const uint16_t* q = reinterpret_cast<const uint16_t*>(blk + 2 + (lane & 3) * 8);
    w0 = uint32_t(q[0]) | (uint32_t(q[1]) << 16);
    w1 = uint32_t(q[2]) | (uint32_t(q[3]) << 16);
}
template <>
__device__ __forceinline__ void decode_signed_chunk<T_Q8_0, true>(
    const uint8_t* __restrict__ p, int lane, uint32_t& w0, uint32_t& w1, float& s0,
    float& s1) {
    s1 = 0.f;
    const uint8_t* blk = p + (lane >> 2) * 34;
    const uint16_t d16 = __ldcs(reinterpret_cast<const uint16_t*>(blk));
    s0 = __half2float(__ushort_as_half(d16));
    const uint16_t* q = reinterpret_cast<const uint16_t*>(blk + 2 + (lane & 3) * 8);
    const uint16_t q0 = __ldcs(q), q1 = __ldcs(q + 1), q2 = __ldcs(q + 2),
                   q3 = __ldcs(q + 3);
    w0 = uint32_t(q0) | (uint32_t(q1) << 16);
    w1 = uint32_t(q2) | (uint32_t(q3) << 16);
}

template <>
__device__ __forceinline__ void decode_signed_chunk<T_IQ2_XXS>(
    const uint8_t* __restrict__ p, int lane, uint32_t& w0, uint32_t& w1, float& s0,
    float& s1) {
    s1 = 0.f;
    uint16_t d16;
    memcpy(&d16, p, 2);
    s0 = __half2float(__ushort_as_half(d16));
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const uint8_t* aux8 = p + 2 + 8 * ib32;
    const uint8_t idx = aux8[l];
    uint16_t a0, a1;
    memcpy(&a0, aux8 + 4, 2);
    memcpy(&a1, aux8 + 6, 2);
    const uint32_t aux1 = uint32_t(a0) | (uint32_t(a1) << 16);
    s0 = s0 * (0.5f + float(aux1 >> 28)) * 0.25f;
    const uint32_t signs = __ldg(&cu::d_ksigns_iq2xs[(aux1 >> (7 * l)) & 127]);
    const uint2 g = __ldg(reinterpret_cast<const uint2*>(&cu::d_iq2xxs_grid[idx]));
    w0 = apply_signs4(g.x, expand_signs4(signs & 0xF));
    w1 = apply_signs4(g.y, expand_signs4(signs >> 4));
}

template <>
__device__ __forceinline__ void decode_signed_chunk<T_IQ2_XS>(
    const uint8_t* __restrict__ p, int lane, uint32_t& w0, uint32_t& w1, float& s0,
    float& s1) {
    s1 = 0.f;
    uint16_t d16;
    memcpy(&d16, p, 2);
    s0 = __half2float(__ushort_as_half(d16));
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    uint16_t qs16;
    memcpy(&qs16, p + 2 + 2 * lane, 2);
    const uint32_t idx = uint32_t(qs16) & 511u;
    const uint32_t sidx = uint32_t(qs16) >> 9;
    const uint8_t sc = p[66 + ib32];
    const uint32_t nib = (l < 2) ? uint32_t(sc & 0xF) : uint32_t(sc >> 4);
    s0 = s0 * (0.5f + float(nib)) * 0.25f;
    const uint32_t signs = sidx | ((__popc(sidx) & 1u) << 7);
    const uint2 g = __ldg(reinterpret_cast<const uint2*>(&cu::d_iq2xs_grid[idx]));
    w0 = apply_signs4(g.x, expand_signs4(signs & 0xF));
    w1 = apply_signs4(g.y, expand_signs4(signs >> 4));
}

template <>
__device__ __forceinline__ void decode_signed_chunk<T_IQ2_S>(
    const uint8_t* __restrict__ p, int lane, uint32_t& w0, uint32_t& w1, float& s0,
    float& s1) {
    s1 = 0.f;
    uint16_t d16;
    memcpy(&d16, p, 2);
    s0 = __half2float(__ushort_as_half(d16));
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const uint8_t* qs = p + 2;
    const uint8_t* qh = p + 66;
    const uint8_t* scales = p + 74;
    const uint8_t* signs = qs + 32;
    const int idx = int(qs[4 * ib32 + l]) | ((int(qh[ib32]) << (8 - 2 * l)) & 0x300);
    const uint8_t sc = scales[ib32];
    s0 = s0 * (0.5f + float((l < 2) ? (sc & 0xf) : (sc >> 4))) * 0.25f;
    const uint32_t sgn = signs[4 * ib32 + l];
    const uint2 g = __ldg(reinterpret_cast<const uint2*>(&cu::d_iq2s_grid[idx]));
    w0 = apply_signs4(g.x, expand_signs4(sgn & 0xF));
    w1 = apply_signs4(g.y, expand_signs4(sgn >> 4));
}

template <>
__device__ __forceinline__ void decode_signed_chunk<T_IQ2_S, true>(
    const uint8_t* __restrict__ p, int lane, uint32_t& w0, uint32_t& w1, float& s0,
    float& s1) {
    s1 = 0.f;
    const uint16_t d16 = __ldcs(reinterpret_cast<const uint16_t*>(p));
    s0 = __half2float(__ushort_as_half(d16));
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const uint8_t* qs = p + 2;
    const uint8_t* qh = p + 66;
    const uint8_t* scales = p + 74;
    const uint8_t* signs = qs + 32;
    const uint8_t qsb = __ldcs(qs + 4 * ib32 + l);
    const uint8_t qhb = __ldcs(qh + ib32);
    const uint8_t sc = __ldcs(scales + ib32);
    const uint8_t sgn = __ldcs(signs + 4 * ib32 + l);
    const int idx = int(qsb) | ((int(qhb) << (8 - 2 * l)) & 0x300);
    s0 = s0 * (0.5f + float((l < 2) ? (sc & 0xf) : (sc >> 4))) * 0.25f;
    const uint2 g = __ldg(reinterpret_cast<const uint2*>(&cu::d_iq2s_grid[idx]));
    w0 = apply_signs4(g.x, expand_signs4(sgn & 0xF));
    w1 = apply_signs4(g.y, expand_signs4(sgn >> 4));
}
template <>
__device__ __forceinline__ void decode_signed_chunk<T_IQ3_XXS, true>(
    const uint8_t* __restrict__ p, int lane, uint32_t& w0, uint32_t& w1, float& s0,
    float& s1) {
    s1 = 0.f;
    const uint16_t d16 = __ldcs(reinterpret_cast<const uint16_t*>(p));
    s0 = __half2float(__ushort_as_half(d16));
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const uint16_t a0 = __ldcs(reinterpret_cast<const uint16_t*>(p + 66 + 4 * ib32));
    const uint16_t a1 = __ldcs(reinterpret_cast<const uint16_t*>(p + 68 + 4 * ib32));
    const uint32_t aux = uint32_t(a0) | (uint32_t(a1) << 16);
    s0 = s0 * (0.5f + float(aux >> 28)) * 0.5f;
    const uint32_t signs = __ldg(&cu::d_ksigns_iq2xs[(aux >> (7 * l)) & 127]);
    const uint16_t q01 = __ldcs(reinterpret_cast<const uint16_t*>(p + 2 + 2 * lane));
    const uint32_t g1 = __ldg(&cu::d_iq3xxs_grid[q01 & 0xFF]);
    const uint32_t g2 = __ldg(&cu::d_iq3xxs_grid[q01 >> 8]);
    w0 = apply_signs4(g1, expand_signs4(signs & 0xF));
    w1 = apply_signs4(g2, expand_signs4(signs >> 4));
}
template <>
__device__ __forceinline__ void decode_signed_chunk<T_IQ3_XXS>(
    const uint8_t* __restrict__ p, int lane, uint32_t& w0, uint32_t& w1, float& s0,
    float& s1) {
    s1 = 0.f;
    uint16_t d16;
    memcpy(&d16, p, 2);
    s0 = __half2float(__ushort_as_half(d16));
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    uint16_t a0, a1;
    memcpy(&a0, p + 66 + 4 * ib32, 2);
    memcpy(&a1, p + 68 + 4 * ib32, 2);
    const uint32_t aux = uint32_t(a0) | (uint32_t(a1) << 16);
    s0 = s0 * (0.5f + float(aux >> 28)) * 0.5f;
    const uint32_t signs = __ldg(&cu::d_ksigns_iq2xs[(aux >> (7 * l)) & 127]);
    uint16_t q01;
    memcpy(&q01, p + 2 + 2 * lane, 2);
    const uint32_t g1 = __ldg(&cu::d_iq3xxs_grid[q01 & 0xFF]);
    const uint32_t g2 = __ldg(&cu::d_iq3xxs_grid[q01 >> 8]);
    w0 = apply_signs4(g1, expand_signs4(signs & 0xF));
    w1 = apply_signs4(g2, expand_signs4(signs >> 4));
}

template <>
__device__ __forceinline__ void decode_signed_chunk<T_IQ3_S>(
    const uint8_t* __restrict__ p, int lane, uint32_t& w0, uint32_t& w1, float& s0,
    float& s1) {
    s1 = 0.f;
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
    s0 = d * float(1 + 2 * sel);
    const uint32_t g1 = __ldg(&cu::d_iq3s_grid[q0 | ((qhval << (8 - 2 * l)) & 256u)]);
    const uint32_t g2 = __ldg(&cu::d_iq3s_grid[q1 | ((qhval << (7 - 2 * l)) & 256u)]);
    w0 = apply_signs4(g1, expand_signs4(sgn & 0xF));
    w1 = apply_signs4(g2, expand_signs4(sgn >> 4));
}

__device__ __forceinline__ void s8x4_to_f4(uint32_t w, float* v);

// ---- Two-stage software-pipelined raw chunk load/decode (expert types) ----
// RawChunk holds just the memory loads for one 256-K chunk; the LUT/magic
// decode runs on the previous chunk while the next chunk's loads are in
// flight. Decode is bit-identical to decode_signed_chunk<TYPE>.
template <int TYPE> struct RawChunk {
    uint16_t d16;
};
template <> struct RawChunk<T_IQ3_S> {
    uint16_t d16;
    uint16_t q01;
    uint8_t qh, sgn, sc;
};
template <> struct RawChunk<T_IQ3_XXS> {
    uint16_t d16;
    uint16_t q01;
    uint16_t a0, a1;
};
template <> struct RawChunk<T_IQ2_XS> {
    uint16_t d16;
    uint16_t q16;
    uint8_t sc;
};
template <> struct RawChunk<T_IQ2_S> {
    uint16_t d16;
    uint8_t qsb, qhb, sc, sgn;
};
template <> struct RawChunk<T_IQ2_XXS> {
    uint16_t d16;
    uint8_t idx;
    uint16_t a0, a1;
};

template <int TYPE>
__device__ __forceinline__ void load_raw_chunk(const uint8_t* __restrict__ p, int lane,
                                               RawChunk<TYPE>& r);
template <>
__device__ __forceinline__ void load_raw_chunk<T_IQ3_S>(const uint8_t* __restrict__ p,
                                                        int lane, RawChunk<T_IQ3_S>& r) {
    memcpy(&r.d16, p, 2);
    memcpy(&r.q01, p + 2 + 2 * lane, 2);
    const int ib32 = lane >> 2;
    r.qh = __ldg(p + 66 + ib32);
    r.sgn = __ldg(p + 74 + lane);
    r.sc = __ldg(p + 106 + (ib32 >> 1));
}
template <>
__device__ __forceinline__ void load_raw_chunk<T_IQ3_XXS>(const uint8_t* __restrict__ p,
                                                          int lane, RawChunk<T_IQ3_XXS>& r) {
    memcpy(&r.d16, p, 2);
    memcpy(&r.q01, p + 2 + 2 * lane, 2);
    const int ib32 = lane >> 2;
    memcpy(&r.a0, p + 66 + 4 * ib32, 2);
    memcpy(&r.a1, p + 68 + 4 * ib32, 2);
}
template <>
__device__ __forceinline__ void load_raw_chunk<T_IQ2_XS>(const uint8_t* __restrict__ p,
                                                         int lane, RawChunk<T_IQ2_XS>& r) {
    memcpy(&r.d16, p, 2);
    const int ib32 = lane >> 2;
    memcpy(&r.q16, p + 2 + 2 * lane, 2);
    r.sc = __ldg(p + 66 + ib32);
}
template <>
__device__ __forceinline__ void load_raw_chunk<T_IQ2_S>(const uint8_t* __restrict__ p,
                                                        int lane, RawChunk<T_IQ2_S>& r) {
    memcpy(&r.d16, p, 2);
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    r.qsb = __ldg(p + 2 + 4 * ib32 + l);
    r.qhb = __ldg(p + 66 + ib32);
    r.sc = __ldg(p + 74 + ib32);
    r.sgn = __ldg(p + 2 + 32 + 4 * ib32 + l);
}
template <>
__device__ __forceinline__ void load_raw_chunk<T_IQ2_XXS>(const uint8_t* __restrict__ p,
                                                          int lane, RawChunk<T_IQ2_XXS>& r) {
    memcpy(&r.d16, p, 2);
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    r.idx = __ldg(p + 2 + 8 * ib32 + l);
    memcpy(&r.a0, p + 2 + 8 * ib32 + 4, 2);
    memcpy(&r.a1, p + 2 + 8 * ib32 + 6, 2);
}

template <int TYPE>
__device__ __forceinline__ void decode_raw_chunk(const RawChunk<TYPE>& r, int lane,
                                                 float v[8], float& s0, float& s1);
template <>
__device__ __forceinline__ void decode_raw_chunk<T_IQ3_S>(const RawChunk<T_IQ3_S>& r,
                                                          int lane, float v[8], float& s0,
                                                          float& s1) {
    s1 = 0.f;
    const float d = __half2float(__ushort_as_half(r.d16));
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const uint32_t q0 = r.q01 & 0xFF, q1 = r.q01 >> 8;
    const uint32_t sel = ((ib32 & 1) ? (r.sc >> 4) : (r.sc & 0xF));
    s0 = d * float(1 + 2 * sel);
    const uint32_t g1 = __ldg(&cu::d_iq3s_grid[q0 | ((uint32_t(r.qh) << (8 - 2 * l)) & 256u)]);
    const uint32_t g2 = __ldg(&cu::d_iq3s_grid[q1 | ((uint32_t(r.qh) << (7 - 2 * l)) & 256u)]);
    const uint32_t w0 = apply_signs4(g1, expand_signs4(r.sgn & 0xF));
    const uint32_t w1 = apply_signs4(g2, expand_signs4(r.sgn >> 4));
    s8x4_to_f4(w0, v);
    s8x4_to_f4(w1, v + 4);
}
template <>
__device__ __forceinline__ void decode_raw_chunk<T_IQ3_XXS>(const RawChunk<T_IQ3_XXS>& r,
                                                            int lane, float v[8], float& s0,
                                                            float& s1) {
    s1 = 0.f;
    const float d = __half2float(__ushort_as_half(r.d16));
    const int l = lane & 3;
    const uint32_t aux = uint32_t(r.a0) | (uint32_t(r.a1) << 16);
    s0 = d * (0.5f + float(aux >> 28)) * 0.5f;
    const uint32_t signs = __ldg(&cu::d_ksigns_iq2xs[(aux >> (7 * l)) & 127]);
    const uint32_t g1 = __ldg(&cu::d_iq3xxs_grid[r.q01 & 0xFF]);
    const uint32_t g2 = __ldg(&cu::d_iq3xxs_grid[r.q01 >> 8]);
    const uint32_t w0 = apply_signs4(g1, expand_signs4(signs & 0xF));
    const uint32_t w1 = apply_signs4(g2, expand_signs4(signs >> 4));
    s8x4_to_f4(w0, v);
    s8x4_to_f4(w1, v + 4);
}
template <>
__device__ __forceinline__ void decode_raw_chunk<T_IQ2_XS>(const RawChunk<T_IQ2_XS>& r,
                                                           int lane, float v[8], float& s0,
                                                           float& s1) {
    s1 = 0.f;
    const float d = __half2float(__ushort_as_half(r.d16));
    const int l = lane & 3;
    const uint32_t idx = uint32_t(r.q16) & 511u;
    const uint32_t sidx = uint32_t(r.q16) >> 9;
    const uint32_t nib = (l < 2) ? uint32_t(r.sc & 0xF) : uint32_t(r.sc >> 4);
    s0 = d * (0.5f + float(nib)) * 0.25f;
    const uint32_t signs = sidx | ((__popc(sidx) & 1u) << 7);
    const uint2 g = __ldg(reinterpret_cast<const uint2*>(&cu::d_iq2xs_grid[idx]));
    const uint32_t w0 = apply_signs4(g.x, expand_signs4(signs & 0xF));
    const uint32_t w1 = apply_signs4(g.y, expand_signs4(signs >> 4));
    s8x4_to_f4(w0, v);
    s8x4_to_f4(w1, v + 4);
}
template <>
__device__ __forceinline__ void decode_raw_chunk<T_IQ2_S>(const RawChunk<T_IQ2_S>& r,
                                                          int lane, float v[8], float& s0,
                                                          float& s1) {
    s1 = 0.f;
    const float d = __half2float(__ushort_as_half(r.d16));
    const int l = lane & 3;
    const int idx = int(r.qsb) | ((int(r.qhb) << (8 - 2 * l)) & 0x300);
    s0 = d * (0.5f + float((l < 2) ? (r.sc & 0xF) : (r.sc >> 4))) * 0.25f;
    const uint2 g = __ldg(reinterpret_cast<const uint2*>(&cu::d_iq2s_grid[idx]));
    const uint32_t w0 = apply_signs4(g.x, expand_signs4(r.sgn & 0xF));
    const uint32_t w1 = apply_signs4(g.y, expand_signs4(r.sgn >> 4));
    s8x4_to_f4(w0, v);
    s8x4_to_f4(w1, v + 4);
}
template <>
__device__ __forceinline__ void decode_raw_chunk<T_IQ2_XXS>(const RawChunk<T_IQ2_XXS>& r,
                                                            int lane, float v[8], float& s0,
                                                            float& s1) {
    s1 = 0.f;
    const float d = __half2float(__ushort_as_half(r.d16));
    const int l = lane & 3;
    const uint32_t aux1 = uint32_t(r.a0) | (uint32_t(r.a1) << 16);
    s0 = d * (0.5f + float(aux1 >> 28)) * 0.25f;
    const uint32_t signs = __ldg(&cu::d_ksigns_iq2xs[(aux1 >> (7 * l)) & 127]);
    const uint2 g = __ldg(reinterpret_cast<const uint2*>(&cu::d_iq2xxs_grid[r.idx]));
    const uint32_t w0 = apply_signs4(g.x, expand_signs4(signs & 0xF));
    const uint32_t w1 = apply_signs4(g.y, expand_signs4(signs >> 4));
    s8x4_to_f4(w0, v);
    s8x4_to_f4(w1, v + 4);
}

// Convert 4 signed int8 bytes packed in w to 4 floats (exact; no I2F).
__device__ __forceinline__ void s8x4_to_f4(uint32_t w, float* v) {
    w ^= 0x80808080u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t bits = __byte_perm(w, 0x4B000000u, 0x7440u + j);
        v[j] = __uint_as_float(bits) - 8388736.0f;  // 2^23 + 128
    }
}
// Convert 4 unsigned nibble bytes (0..15) packed in w to 4 floats.
__device__ __forceinline__ void n4x4_to_f4(uint32_t w, float* v) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t bits = __byte_perm(w, 0x4B000000u, 0x7440u + j);
        v[j] = __uint_as_float(bits) - 8388608.0f;
    }
}

// Decode a chunk to 8 exact floats v[0..7] (element order 0..7) + scales.
template <int TYPE, bool CS = false>
__device__ __forceinline__ void ffma_decode(const uint8_t* __restrict__ p, int lane,
                                            float v[8], float& s0, float& s1) {
    if constexpr (TYPE == T_Q4_K) {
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
        const uint2 q = CS ? __ldcs(reinterpret_cast<const uint2*>(
                                        p + 16 + (sb >> 1) * 32 + off))
                           : *reinterpret_cast<const uint2*>(
                                 p + 16 + (sb >> 1) * 32 + off);
        const uint32_t shiftb = 4u * uint32_t(sb & 1);
        const uint32_t w0 = (q.x >> shiftb) & 0x0F0F0F0Fu;
        const uint32_t w1 = (q.y >> shiftb) & 0x0F0F0F0Fu;
        n4x4_to_f4(w0, v);
        n4x4_to_f4(w1, v + 4);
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
        const uint2 q = CS ? __ldcs(reinterpret_cast<const uint2*>(p + 8 + ib * 16 + (off & 8)))
                           : *reinterpret_cast<const uint2*>(p + 8 + ib * 16 + (off & 8));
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
        const uint32_t w0 = (lo0 & ~m0) | (hi0 & m0);
        const uint32_t w1 = (lo1 & ~m1) | (hi1 & m1);
        s8x4_to_f4(w0, v);
        s8x4_to_f4(w1, v + 4);
    } else {
        uint32_t w0, w1;
        decode_signed_chunk<TYPE, CS>(p, lane, w0, w1, s0, s1);
        s8x4_to_f4(w0, v);
        s8x4_to_f4(w1, v + 4);
    }
}

// Per-lane 8-element dot in the exact FMA order of the classic kernels.
template <int TYPE>
__device__ __forceinline__ float ffma_dot8(const float v[8], float4 xa, float4 xb) {
    float dot = 0.f;
    if constexpr (TYPE == T_IQ4_XS || TYPE == T_Q8_0) {
        dot = fmaf(v[0], xa.x, dot); dot = fmaf(v[1], xa.y, dot);
        dot = fmaf(v[2], xa.z, dot); dot = fmaf(v[3], xa.w, dot);
        dot = fmaf(v[4], xb.x, dot); dot = fmaf(v[5], xb.y, dot);
        dot = fmaf(v[6], xb.z, dot); dot = fmaf(v[7], xb.w, dot);
    } else {
        dot = fmaf(v[0], xa.x, dot); dot = fmaf(v[4], xb.x, dot);
        dot = fmaf(v[1], xa.y, dot); dot = fmaf(v[5], xb.y, dot);
        dot = fmaf(v[2], xa.z, dot); dot = fmaf(v[6], xb.z, dot);
        dot = fmaf(v[3], xa.w, dot); dot = fmaf(v[7], xb.w, dot);
    }
    return dot;
}

// Full K loop for R rows x TT tokens.  `rp` / `xp` are advanced to the end.
// Accumulates blocks with even/odd parity into acc0/acc1 (PARITY=true,
// bit-identical to quant_gemv_kernel / quant_gemv_batch_pair_kernel) or
// sequentially into acc0 only (PARITY=false, matching the classic grouped /
// MoE kernels).
// Register blocking: when R >= TT the activation vectors (TT float4 pairs)
// are kept live and reused across R rows (KEEPX); when TT > R the R decoded
// weight chunks are kept live and reused across all TT tokens (KEEPW), which
// cuts register pressure for verify batches.
template <int TYPE, int TT, int R, bool PARITY = true, bool CS = false,
          bool XBASE = true>
__device__ __forceinline__ void ffma_rows_loop(const uint8_t** rp, const bool* valid,
                                               const float4** xp, int64_t nb, int lane,
                                               float (*acc0)[R], float (*acc1)[R]) {
    constexpr int kCB = FastChunk<TYPE>::kBytes;
    constexpr bool kQ4 = (TYPE == T_Q4_K);
    // Cache-streaming weight loads for verify batches (TT>=3) keep the shared
    // activation vector resident in L1: measured paired header bench +35% Q8_0
    // M3, +34% M4; +24% IQ4_XS M3, +31% M4; Q4_K head +18%; exact arithmetic
    // unchanged.  IQ3 types use L1-cached grid tables and are excluded
    // (paired bench showed -11% for IQ3_XXS when weights are .cs).
    constexpr bool CS_USE = CS || (TT >= 3 && (TYPE == T_Q4_K || TYPE == T_Q8_0 ||
                                               TYPE == T_IQ4_XS));
    constexpr bool KEEPW = (TT > R) && (R >= 2) && !(TYPE == T_IQ2_S && TT == 4 && R == 2);
    if constexpr (!KEEPW) {
        auto do_chunk = [&](float (*dst)[R]) {
            float4 xa[TT], xb[TT];
            float sxv[TT];
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                xa[t] = xp[t][0];
                xb[t] = xp[t][1];
                xp[t] += 64;  // 256 floats = 64 float4
                if constexpr (kQ4) {
                    sxv[t] = ((xa[t].x + xa[t].y) + (xa[t].z + xa[t].w)) +
                             ((xb[t].x + xb[t].y) + (xb[t].z + xb[t].w));
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (!valid[r]) continue;
                float v[8];
                float s0, s1;
                ffma_decode<TYPE, CS_USE>(rp[r], lane, v, s0, s1);
                rp[r] += kCB;
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    const float dot = ffma_dot8<TYPE>(v, xa[t], xb[t]);
                    if constexpr (kQ4)
                        dst[t][r] += fmaf(s0, dot, -s1 * sxv[t]);
                    else
                        dst[t][r] += __fmul_rn(s0, dot);
                }
            }
        };
        if constexpr (PARITY) {
            int64_t c = 0;
            for (; c + 1 < nb; c += 2) {
                do_chunk(acc0);
                do_chunk(acc1);
            }
            if (c < nb) do_chunk(acc0);
        } else {
            for (int64_t c = 0; c < nb; ++c) do_chunk(acc0);
        }
    } else if constexpr (XBASE) {
        // Derive per-token x addresses from xp[0] + token stride instead of
        // keeping TT pointer pairs live (frees ~6 registers at TT=4,R=2 so
        // the kernel fits its occupancy target with zero spills).
        const float4* xbase = xp[0];
        const int xstride = int(nb) * 64;
        auto do_chunk = [&](int c, float (*dst)[R]) {
            float v[R][8];
            float s0[R], s1[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (!valid[r]) continue;
                ffma_decode<TYPE, CS_USE>(rp[r], lane, v[r], s0[r], s1[r]);
                rp[r] += kCB;
            }
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float4* xt = xbase + t * xstride + c * 64;
                const float4 xa = xt[0];
                const float4 xb = xt[1];
                float sx = 0.f;
                if constexpr (kQ4)
                    sx = ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (!valid[r]) continue;
                    const float dot = ffma_dot8<TYPE>(v[r], xa, xb);
                    if constexpr (kQ4)
                        dst[t][r] += fmaf(s0[r], dot, -s1[r] * sx);
                    else
                        dst[t][r] += __fmul_rn(s0[r], dot);
                }
            }
        };
        const int nc = int(nb);
        if constexpr (PARITY) {
            int c = 0;
            for (; c + 1 < nc; c += 2) {
                do_chunk(c, acc0);
                do_chunk(c + 1, acc1);
            }
            if (c < nc) do_chunk(c, acc0);
        } else {
            for (int c = 0; c < nc; ++c) do_chunk(c, acc0);
        }
    } else {
        auto do_chunk = [&](float (*dst)[R]) {
            float v[R][8];
            float s0[R], s1[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (!valid[r]) continue;
                ffma_decode<TYPE, CS_USE>(rp[r], lane, v[r], s0[r], s1[r]);
                rp[r] += kCB;
            }
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float4 xa = xp[t][0];
                const float4 xb = xp[t][1];
                xp[t] += 64;
                float sx = 0.f;
                if constexpr (kQ4)
                    sx = ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (!valid[r]) continue;
                    const float dot = ffma_dot8<TYPE>(v[r], xa, xb);
                    if constexpr (kQ4)
                        dst[t][r] += fmaf(s0[r], dot, -s1[r] * sx);
                    else
                        dst[t][r] += __fmul_rn(s0[r], dot);
                }
            }
        };
        if constexpr (PARITY) {
            int64_t c = 0;
            for (; c + 1 < nb; c += 2) {
                do_chunk(acc0);
                do_chunk(acc1);
            }
            if (c < nb) do_chunk(acc0);
        } else {
            for (int64_t c = 0; c < nb; ++c) do_chunk(acc0);
        }
    }
}

// ---------------------------------------------------------------------------
// Epilogue (matches quant_gemv_kernel / batch_gemv_epilogue ordering)
// ---------------------------------------------------------------------------
template <int TT, int R>
__device__ __forceinline__ void fast_epilogue(int t, int64_t row, int64_t N, float a,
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

// ---------------------------------------------------------------------------
// Single-matrix GEMV kernel
// ---------------------------------------------------------------------------
template <int TYPE, int TT, int R>
__global__ void __launch_bounds__(256) fast_gemv_kernel(
    const uint8_t* __restrict__ W, int64_t K, int64_t N, uint64_t row_bytes,
    const float* __restrict__ x, float* __restrict__ y, bool act, float alpha, float beta,
    const float* __restrict__ add_vec, float* __restrict__ streams,
    const float* __restrict__ mix9, const float* __restrict__ write3, int stream_H) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row0 = (int64_t(blockIdx.x) * 8 + warp) * R;
    if (row0 >= N) return;
    const uint8_t* rp[R];
    bool valid[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        valid[r] = (row0 + r) < N;
        rp[r] = W + uint64_t(valid[r] ? (row0 + r) : row0) * row_bytes;
    }
    const float4* xp[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t)
        xp[t] = reinterpret_cast<const float4*>(x + int64_t(t) * K + int64_t(lane) * 8);
    float acc0[TT][R], acc1[TT][R];
#pragma unroll
    for (int t = 0; t < TT; ++t)
#pragma unroll
        for (int r = 0; r < R; ++r) { acc0[t][r] = 0.f; acc1[t][r] = 0.f; }
    ffma_rows_loop<TYPE, TT, R>(rp, valid, xp, K >> 8, lane, acc0, acc1);
#pragma unroll
    for (int t = 0; t < TT; ++t) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (!valid[r]) continue;
            float a = acc0[t][r] + acc1[t][r];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                a += __shfl_xor_sync(0xffffffffu, a, off);
            if (lane == 0)
                fast_epilogue<TT, R>(t, row0 + r, N, a, act, alpha, beta, y, add_vec,
                                     streams, mix9, write3, stream_H);
        }
    }
}

// ---------------------------------------------------------------------------
// Dense (F32/F16/BF16) body for grouped pieces
// ---------------------------------------------------------------------------
template <int DK, int TT>
__device__ __forceinline__ void fast_dense_body(const uint8_t* __restrict__ W, int64_t K,
                                                uint64_t row_bytes, int64_t row,
                                                const float* __restrict__ x, int lane,
                                                float acc[TT]) {
#pragma unroll
    for (int t = 0; t < TT; ++t) acc[t] = 0.f;
    const uint8_t* wr = W + uint64_t(row) * row_bytes;
    if constexpr (DK == cu::kDenseF32) {
        const float* wf = reinterpret_cast<const float*>(wr);
        const bool vec = ((reinterpret_cast<uintptr_t>(wr) & 15u) == 0) && ((K & 3) == 0) &&
                         ((reinterpret_cast<uintptr_t>(x) & 15u) == 0);
        if (vec) {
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
        } else {
            for (int64_t i = lane; i < K; i += 32) {
#pragma unroll
                for (int t = 0; t < TT; ++t)
                    acc[t] = fmaf(wf[i], x[int64_t(t) * K + i], acc[t]);
            }
        }
    } else if constexpr (DK == cu::kDenseBF16) {
        const bool vec = ((reinterpret_cast<uintptr_t>(wr) & 7u) == 0) && ((K & 3) == 0) &&
                         ((reinterpret_cast<uintptr_t>(x) & 15u) == 0);
        if (vec) {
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
            for (int64_t i = lane; i < K; i += 32) {
                const uint16_t u = uint16_t(wr[2 * i]) | (uint16_t(wr[2 * i + 1]) << 8);
                const float wv = __uint_as_float(uint32_t(u) << 16);
#pragma unroll
                for (int t = 0; t < TT; ++t)
                    acc[t] = fmaf(wv, x[int64_t(t) * K + i], acc[t]);
            }
        }
    } else {
        const bool vec = ((reinterpret_cast<uintptr_t>(wr) & 7u) == 0) && ((K & 3) == 0) &&
                         ((reinterpret_cast<uintptr_t>(x) & 15u) == 0);
        if (vec) {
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
        } else {
            for (int64_t i = lane; i < K; i += 32) {
                const uint16_t u = uint16_t(wr[2 * i]) | (uint16_t(wr[2 * i + 1]) << 8);
                const float wv = __half2float(__ushort_as_half(u));
#pragma unroll
                for (int t = 0; t < TT; ++t)
                    acc[t] = fmaf(wv, x[int64_t(t) * K + i], acc[t]);
            }
        }
    }
}

template <int DK, int TT, int R>
__global__ void __launch_bounds__(256) fast_dense_gemv_kernel(
    const uint8_t* __restrict__ W, int64_t K, int64_t N, uint64_t row_bytes,
    const float* __restrict__ x, float* __restrict__ y, bool act, float alpha, float beta,
    const float* __restrict__ add_vec, float* __restrict__ streams,
    const float* __restrict__ mix9, const float* __restrict__ write3, int stream_H) {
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
                fast_epilogue<TT, R>(t, row, N, a, act, alpha, beta, y, add_vec, streams,
                                     mix9, write3, stream_H);
        }
    }
}

inline bool type_is_quant(uint32_t type) {
    return type != T_F32 && type != T_F16 && type != T_BF16;
}

// ---------------------------------------------------------------------------
// Optional non-bit-exact dp2a path (int16 quantized activations): opt-in via
// env M5_FAST_DP2A bits: 1 = IQ2/IQ3/IQ4 dense/mixer GEMVs (all M),
// 2 = MoE hit path (only faster when expert groups have duplicates), 4 = Q8_0
// single-matrix batch GEMVs at M>=3.  Default 0 keeps the exact FFMA kernels.
// Q4_K and the output head always use the exact FFMA path.  See
// experiments/mistral5/GPU_KERNEL_SPEED.md.
// ---------------------------------------------------------------------------
inline int dp2a_mode() {
    static const int mode = []() {
        const char* e = std::getenv("M5_FAST_DP2A");
        return e ? std::atoi(e) : 0;
    }();
    return mode;
}
inline bool dp2a_type(uint32_t type) {
    return type == T_IQ2_XXS || type == T_IQ2_S || type == T_IQ3_XXS ||
           type == T_IQ3_S || type == T_IQ4_XS;
}
// Q8_0 dp2a is opt-in via bit 4 and only used for single-matrix batch GEMVs
// with M>=3: it is ~1.3-1.4x faster than the exact Q8_0 FFMA kernel at
// M=3/4/8 (ffn_up 245->321 GB/s at M=3), but slower at M=1/2, and inside
// grouped launches its extra quantization/launch overhead costs more than it
// saves (router/dense pieces).
inline bool dp2a_use(uint32_t type, int M) {
    if (dp2a_type(type)) return true;
    return type == T_Q8_0 && M >= 3 && (dp2a_mode() & 4) != 0;
}

// ---------------------------------------------------------------------------
// Split-K kernel for small-N pieces (router gate_inp N=512, latent_down N=768):
// one 128-thread block per output row, 4 warps split K chunks, deterministic
// shared reduction.  Dense and quant types supported.
// ---------------------------------------------------------------------------
constexpr int kSplitKNW = 4;
constexpr int kSplitKThreads = 32 * kSplitKNW;

template <int TYPE, int TT>
__device__ __forceinline__ void splitk_quant_row(const uint8_t* W, int64_t K, uint64_t rb,
                                                 int64_t row, const float* x, int warp,
                                                 int lane, float acc[TT]) {
    constexpr int kCB = FastChunk<TYPE>::kBytes;
    const int64_t nb = K >> 8;
    const uint8_t* rp = W + uint64_t(row) * rb;
    const float4* xp[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t)
        xp[t] = reinterpret_cast<const float4*>(x + int64_t(t) * K + int64_t(lane) * 8);
    constexpr bool CS_USE = (TT >= 3 && (TYPE == T_Q4_K || TYPE == T_Q8_0 ||
                                          TYPE == T_IQ4_XS));
    for (int64_t c = warp; c < nb; c += kSplitKNW) {
        float v[8];
        float s0, s1;
        ffma_decode<TYPE, CS_USE>(rp + c * kCB, lane, v, s0, s1);
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const float4 xa = xp[t][c * 64];
            const float4 xb = xp[t][c * 64 + 1];
            const float dot = ffma_dot8<TYPE>(v, xa, xb);
            if constexpr (TYPE == T_Q4_K) {
                const float sx = ((xa.x + xa.y) + (xa.z + xa.w)) +
                                 ((xb.x + xb.y) + (xb.z + xb.w));
                acc[t] += fmaf(s0, dot, -s1 * sx);
            } else {
                acc[t] += __fmul_rn(s0, dot);
            }
        }
    }
}

template <int DK, int TT>
__device__ __forceinline__ void splitk_dense_row(const uint8_t* W, int64_t K, uint64_t rb,
                                                 int64_t row, const float* x, int warp,
                                                 int lane, float acc[TT]) {
    const int64_t nsteps = K >> 7;  // 128 floats per step
    const uint8_t* wr = W + uint64_t(row) * rb;
#pragma unroll
    for (int t = 0; t < TT; ++t) acc[t] = 0.f;
    for (int64_t c = warp; c < nsteps; c += kSplitKNW) {
        const int64_t i = c * 128 + lane * 4;
        float w0, w1, w2, w3;
        if constexpr (DK == cu::kDenseF32) {
            const float4 w = __ldcs(reinterpret_cast<const float4*>(
                reinterpret_cast<const float*>(wr) + i));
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
            const float4 xv = *reinterpret_cast<const float4*>(x + int64_t(t) * K + i);
            acc[t] = fmaf(w0, xv.x, acc[t]);
            acc[t] = fmaf(w1, xv.y, acc[t]);
            acc[t] = fmaf(w2, xv.z, acc[t]);
            acc[t] = fmaf(w3, xv.w, acc[t]);
        }
    }
}

// ---------------------------------------------------------------------------
// Grouped heterogeneous GEMV (one launch per group)
// ---------------------------------------------------------------------------
constexpr int kMaxGroupPieces = 6;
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
};
struct GemvBatchPiece {
    const uint8_t* W = nullptr;
    int64_t K = 0, N = 0;
    uint64_t rb = 0;
    float* y = nullptr;
    uint32_t type = 0;
    const float* x = nullptr;
};

struct GroupPieceArg {
    const uint8_t* W;
    int64_t K, N;
    uint64_t rb;
    float* y;
    uint32_t type;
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
__device__ __forceinline__ void fast_gemv_group_body(const GroupArg& g) {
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
    const uint8_t* rp[R];
    bool valid[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        valid[r] = (row0 + r) < d.N;
        rp[r] = d.W + uint64_t(valid[r] ? (row0 + r) : row0) * d.rb;
    }
    const float4* xp[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t)
        xp[t] = reinterpret_cast<const float4*>(d.x + int64_t(t) * d.K + int64_t(lane) * 8);
    float acc0[TT][R], acc1[TT][R];
#pragma unroll
    for (int t = 0; t < TT; ++t)
#pragma unroll
        for (int r = 0; r < R; ++r) { acc0[t][r] = 0.f; acc1[t][r] = 0.f; }
    const int64_t nb = d.K >> 8;
    switch (d.type) {
        case T_Q8_0:
            ffma_rows_loop<T_Q8_0, TT, R, false>(rp, valid, xp, nb, lane, acc0, acc1);
            break;
        case T_Q4_K:
            ffma_rows_loop<T_Q4_K, TT, R, false>(rp, valid, xp, nb, lane, acc0, acc1);
            break;
        case T_IQ2_XXS:
            ffma_rows_loop<T_IQ2_XXS, TT, R, false>(rp, valid, xp, nb, lane, acc0, acc1);
            break;
        case T_IQ2_XS:
            ffma_rows_loop<T_IQ2_XS, TT, R, false>(rp, valid, xp, nb, lane, acc0, acc1);
            break;
        case T_IQ2_S:
            ffma_rows_loop<T_IQ2_S, TT, R, false>(rp, valid, xp, nb, lane, acc0, acc1);
            break;
        case T_IQ3_XXS:
            ffma_rows_loop<T_IQ3_XXS, TT, R, false>(rp, valid, xp, nb, lane, acc0, acc1);
            break;
        case T_IQ3_S:
            ffma_rows_loop<T_IQ3_S, TT, R, false>(rp, valid, xp, nb, lane, acc0, acc1);
            break;
        case T_IQ4_XS:
            ffma_rows_loop<T_IQ4_XS, TT, R, false>(rp, valid, xp, nb, lane, acc0, acc1);
            break;
        default:
            return;
    }
#pragma unroll
    for (int t = 0; t < TT; ++t) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (!valid[r]) continue;
            float a = acc0[t][r] + acc1[t][r];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                a += __shfl_xor_sync(0xffffffffu, a, off);
            if (lane == 0)
                fast_epilogue<TT, R>(t, row0 + r, d.N, a, g.act, 1.f, 0.f, d.y, d.add_vec,
                                     d.streams, d.mix9, d.write3, g.stream_H);
        }
    }
}

template <int TT, int R>
__global__ void __launch_bounds__(256) fast_gemv_group_kernel(GroupArg g) {
    fast_gemv_group_body<TT, R>(g);
}
// The TT=4,R=2 instantiation needs ~86-94 registers; with the default
// occupancy target (80 regs = 3 CTAs) ptxas spills 16 B. Allowing 2 CTAs/SM
// (128-reg cap) keeps the kernel spill-free with no effect on the hot
// M=1/M=2/M=3 instantiations.
template <int TT, int R>
__global__ void __launch_bounds__(256, 2) fast_gemv_group_kernel_lb2(GroupArg g) {
    fast_gemv_group_body<TT, R>(g);
}

struct SplitKArg {
    GroupPieceArg m[kMaxGroupPieces];
    int32_t row_off[kMaxGroupPieces + 1];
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
            splitk_dense_row<cu::kDenseF32, TT>(d.W, d.K, d.rb, row, d.x, warp, lane, acc);
        else if (d.type == T_BF16)
            splitk_dense_row<cu::kDenseBF16, TT>(d.W, d.K, d.rb, row, d.x, warp, lane, acc);
        else
            splitk_dense_row<cu::kDenseF16, TT>(d.W, d.K, d.rb, row, d.x, warp, lane, acc);
    } else {
        switch (d.type) {
            case T_Q8_0: splitk_quant_row<T_Q8_0, TT>(d.W, d.K, d.rb, row, d.x, warp, lane, acc); break;
            case T_Q4_K: splitk_quant_row<T_Q4_K, TT>(d.W, d.K, d.rb, row, d.x, warp, lane, acc); break;
            case T_IQ2_XXS: splitk_quant_row<T_IQ2_XXS, TT>(d.W, d.K, d.rb, row, d.x, warp, lane, acc); break;
            case T_IQ2_XS: splitk_quant_row<T_IQ2_XS, TT>(d.W, d.K, d.rb, row, d.x, warp, lane, acc); break;
            case T_IQ2_S: splitk_quant_row<T_IQ2_S, TT>(d.W, d.K, d.rb, row, d.x, warp, lane, acc); break;
            case T_IQ3_XXS: splitk_quant_row<T_IQ3_XXS, TT>(d.W, d.K, d.rb, row, d.x, warp, lane, acc); break;
            case T_IQ3_S: splitk_quant_row<T_IQ3_S, TT>(d.W, d.K, d.rb, row, d.x, warp, lane, acc); break;
            case T_IQ4_XS: splitk_quant_row<T_IQ4_XS, TT>(d.W, d.K, d.rb, row, d.x, warp, lane, acc); break;
            default: break;
        }
    }
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        float a = acc[t];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            a += __shfl_xor_sync(0xffffffffu, a, off);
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
    if (!(a.N >= 256 && a.N <= 1024 && (a.K % 256) == 0)) return false;
    // splitk dense path uses float4/uint2 vector loads on 16B-aligned x and
    // 16B-aligned rows (K%256 guarantees row_bytes alignment; check base).
    if (a.type != T_F32 && a.type != T_BF16 && a.type != T_F16) return true;
    return ((reinterpret_cast<uintptr_t>(a.W) & 15u) == 0) &&
           ((reinterpret_cast<uintptr_t>(a.x) & 15u) == 0);
}

template <int TT>
inline void launch_splitk_group(const GroupPieceArg* args, int stream_H, bool act,
                                const int* subset, int nsub, cudaStream_t stream = 0) {
    SplitKArg g{};
    g.n = nsub;
    g.stream_H = stream_H;
    g.act = act;
    int total = 0;
    for (int i = 0; i < nsub; ++i) {
        g.m[i] = args[subset[i]];
        g.row_off[i] = total;
        total += int(args[subset[i]].N);
    }
    g.row_off[nsub] = total;
    if (total <= 0) return;
    fast_splitk_group_kernel<TT><<<total, kSplitKThreads, 0, stream>>>(g);
}

template <int TT, int R>
inline void dispatch_group(const GemvPiece* pieces, int n, int stream_H, bool act = false,
                           cudaStream_t stream = 0) {
    GroupPieceArg args[kMaxGroupPieces];
    for (int i = 0; i < n; ++i) {
        const GemvPiece& p = pieces[i];
        GroupPieceArg& a = args[i];
        a.W = p.W; a.K = p.K; a.N = p.N; a.rb = p.rb; a.y = p.y; a.type = p.type;
        a.x = p.x; a.add_vec = p.add_vec; a.streams = p.streams; a.mix9 = p.mix9;
        a.write3 = p.write3;
    }
    int split_idx[kMaxGroupPieces], reg_idx[kMaxGroupPieces];
    int nsplit = 0, nreg = 0;
    const bool use_split = (TT <= 4);
    for (int i = 0; i < n; ++i) {
        if (use_split && splitk_eligible(args[i])) split_idx[nsplit++] = i;
        else reg_idx[nreg++] = i;
    }
    if (nsplit > 0) launch_splitk_group<TT>(args, stream_H, act, split_idx, nsplit, stream);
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
        if (total > 0) {
            if constexpr (TT == 4 && R == 2)
                fast_gemv_group_kernel_lb2<TT, R><<<total, 256, 0, stream>>>(g);
            else
                fast_gemv_group_kernel<TT, R><<<total, 256, 0, stream>>>(g);
        }
    }
}

template <int TT, int R>
inline void dispatch_batch_group(const GemvBatchPiece* pieces, int n, cudaStream_t stream = 0) {
    GemvPiece p[kMaxGroupPieces];
    for (int i = 0; i < n; ++i) {
        p[i].W = pieces[i].W; p[i].K = pieces[i].K; p[i].N = pieces[i].N;
        p[i].rb = pieces[i].rb; p[i].y = pieces[i].y; p[i].type = pieces[i].type;
        p[i].x = pieces[i].x;
    }
    dispatch_group<TT, R>(p, n, 0, false, stream);
}

// ---------------------------------------------------------------------------
// Host launchers with type/TT dispatch
// ---------------------------------------------------------------------------
template <int TYPE, int TT, int R>
inline void launch_quant_single(const uint8_t* W, int64_t K, int64_t N, uint64_t rb,
                                const float* x, float* y, bool act, float alpha, float beta,
                                const float* add_vec, float* streams, const float* mix9,
                                const float* write3, int stream_H, cudaStream_t stream = 0) {
    const int64_t blocks = (N + int64_t(8 * R) - 1) / int64_t(8 * R);
    if (blocks <= 0) return;
    fast_gemv_kernel<TYPE, TT, R><<<dim3(unsigned(blocks)), 256, 0, stream>>>(
        W, K, N, rb, x, y, act, alpha, beta, add_vec, streams, mix9, write3, stream_H);
}

template <int DK, int TT, int R>
inline void launch_dense_batch(const uint8_t* W, int64_t K, int64_t N, uint64_t rb,
                               const float* x, float* y, bool act, float alpha, float beta,
                               const float* add_vec, float* streams, const float* mix9,
                               const float* write3, int stream_H, cudaStream_t stream = 0) {
    const int64_t blocks = (N + int64_t(8 * R) - 1) / int64_t(8 * R);
    if (blocks <= 0) return;
    fast_dense_gemv_kernel<DK, TT, R><<<dim3(unsigned(blocks)), 256, 0, stream>>>(
        W, K, N, rb, x, y, act, alpha, beta, add_vec, streams, mix9, write3, stream_H);
}

inline int pick_rows_per_warp(uint32_t type, int64_t N, int TT) {
    // M=1: R=1 (max occupancy; small x amortization).  M=2..4: R=2 for larger
    // matrices shares the float activation loads across two rows.  M=8 keeps
    // R=1 (except large Q8_0) to limit register pressure.
    if (TT <= 1) return 1;
    if (TT >= 8) return (type == T_Q8_0 && N >= 8192) ? 2 : 1;
    return (N >= 2048) ? 2 : 1;
}

template <int TYPE, int TT>
inline void dispatch_quant_type(uint32_t type, const uint8_t* W, int64_t K, int64_t N,
                                uint64_t rb, const float* x, float* y, bool act,
                                float alpha, float beta, const float* add_vec,
                                float* streams, const float* mix9, const float* write3,
                                int stream_H, int R, cudaStream_t stream) {
    (void)type;
    if (R == 2)
        launch_quant_single<TYPE, TT, 2>(W, K, N, rb, x, y, act, alpha, beta, add_vec,
                                         streams, mix9, write3, stream_H, stream);
    else
        launch_quant_single<TYPE, TT, 1>(W, K, N, rb, x, y, act, alpha, beta, add_vec,
                                         streams, mix9, write3, stream_H, stream);
}

template <int TT>
inline void dispatch_quant_single(uint32_t type, const uint8_t* W, int64_t K, int64_t N,
                                  uint64_t rb, const float* x, float* y, bool act,
                                  float alpha, float beta, const float* add_vec,
                                  float* streams, const float* mix9, const float* write3,
                                  int stream_H, int R, cudaStream_t stream) {
    switch (type) {
        case T_Q8_0:
            dispatch_quant_type<T_Q8_0, TT>(type, W, K, N, rb, x, y, act, alpha, beta,
                                            add_vec, streams, mix9, write3, stream_H, R, stream);
            break;
        case T_Q4_K:
            dispatch_quant_type<T_Q4_K, TT>(type, W, K, N, rb, x, y, act, alpha, beta,
                                            add_vec, streams, mix9, write3, stream_H, R, stream);
            break;
        case T_IQ2_XXS:
            dispatch_quant_type<T_IQ2_XXS, TT>(type, W, K, N, rb, x, y, act, alpha, beta,
                                               add_vec, streams, mix9, write3, stream_H, R, stream);
            break;
        case T_IQ2_XS:
            dispatch_quant_type<T_IQ2_XS, TT>(type, W, K, N, rb, x, y, act, alpha, beta,
                                              add_vec, streams, mix9, write3, stream_H, R, stream);
            break;
        case T_IQ2_S:
            dispatch_quant_type<T_IQ2_S, TT>(type, W, K, N, rb, x, y, act, alpha, beta,
                                             add_vec, streams, mix9, write3, stream_H, R, stream);
            break;
        case T_IQ3_XXS:
            dispatch_quant_type<T_IQ3_XXS, TT>(type, W, K, N, rb, x, y, act, alpha, beta,
                                               add_vec, streams, mix9, write3, stream_H, R, stream);
            break;
        case T_IQ3_S:
            dispatch_quant_type<T_IQ3_S, TT>(type, W, K, N, rb, x, y, act, alpha, beta,
                                             add_vec, streams, mix9, write3, stream_H, R, stream);
            break;
        case T_IQ4_XS:
            dispatch_quant_type<T_IQ4_XS, TT>(type, W, K, N, rb, x, y, act, alpha, beta,
                                              add_vec, streams, mix9, write3, stream_H, R, stream);
            break;
        default:
            throw std::runtime_error("m5::fast: unsupported quant type " +
                                     std::to_string(type));
    }
}

inline void gemv_raw(uint32_t type, const uint8_t* W, int64_t K, int64_t N, uint64_t rb,
                     const float* x, float* y, float alpha = 1.f, float beta = 0.f,
                     bool act = false, cudaStream_t stream = 0) {
    if (stream == nullptr && (dp2a_mode() & 1) && dp2a_type(type)) {
        fast_dp2a::gemv_raw(type, W, K, N, rb, x, y, alpha, beta, act);
        return;
    }
    if (type_is_quant(type)) {
        dispatch_quant_single<1>(type, W, K, N, rb, x, y, act, alpha, beta, nullptr,
                                 nullptr, nullptr, nullptr, 0,
                                 pick_rows_per_warp(type, N, 1), stream);
    } else if (type == T_F32) {
        launch_dense_batch<cu::kDenseF32, 1, 1>(W, K, N, rb, x, y, act, alpha, beta,
                                                nullptr, nullptr, nullptr, nullptr, 0, stream);
    } else if (type == T_BF16) {
        launch_dense_batch<cu::kDenseBF16, 1, 1>(W, K, N, rb, x, y, act, alpha, beta,
                                                 nullptr, nullptr, nullptr, nullptr, 0, stream);
    } else {
        launch_dense_batch<cu::kDenseF16, 1, 1>(W, K, N, rb, x, y, act, alpha, beta,
                                                nullptr, nullptr, nullptr, nullptr, 0, stream);
    }
}

inline void gemv_batch(uint32_t type, const uint8_t* W, int64_t K, int64_t N, uint64_t rb,
                       const float* x, float* y, int M, bool act = false,
                       const float* add_vec = nullptr, float* streams_b = nullptr,
                       const float* mix9 = nullptr, const float* write3 = nullptr,
                       int stream_H = 0, cudaStream_t stream = 0) {
    if (M <= 0) return;
    if (M > 8) throw std::runtime_error("m5::fast::gemv_batch: M > 8");
    if (stream == nullptr && (dp2a_mode() & 1) && dp2a_use(type, M)) {
        fast_dp2a::gemv_batch(type, W, K, N, rb, x, y, M, act, add_vec, streams_b,
                              mix9, write3, stream_H);
        return;
    }
    if (!type_is_quant(type)) {
        auto ld = [&](auto tt) {
            constexpr int TT = decltype(tt)::value;
            if (type == T_F32)
                launch_dense_batch<cu::kDenseF32, TT, 1>(W, K, N, rb, x, y, act, 1.f, 0.f,
                                                         add_vec, streams_b, mix9, write3,
                                                         stream_H, stream);
            else if (type == T_BF16)
                launch_dense_batch<cu::kDenseBF16, TT, 1>(W, K, N, rb, x, y, act, 1.f, 0.f,
                                                          add_vec, streams_b, mix9, write3,
                                                          stream_H, stream);
            else
                launch_dense_batch<cu::kDenseF16, TT, 1>(W, K, N, rb, x, y, act, 1.f, 0.f,
                                                         add_vec, streams_b, mix9, write3,
                                                         stream_H, stream);
        };
        if (M == 1) ld(std::integral_constant<int, 1>{});
        else if (M == 2) ld(std::integral_constant<int, 2>{});
        else if (M == 3) ld(std::integral_constant<int, 3>{});
        else if (M == 4) ld(std::integral_constant<int, 4>{});
        else ld(std::integral_constant<int, 8>{});
        return;
    }
    const int R = pick_rows_per_warp(type, N, M);
    auto ld = [&](auto tt) {
        constexpr int TT = decltype(tt)::value;
        dispatch_quant_single<TT>(type, W, K, N, rb, x, y, act, 1.f, 0.f, add_vec,
                                  streams_b, mix9, write3, stream_H, R, stream);
    };
    if (M == 1) ld(std::integral_constant<int, 1>{});
    else if (M == 2) ld(std::integral_constant<int, 2>{});
    else if (M == 3) ld(std::integral_constant<int, 3>{});
    else if (M == 4) ld(std::integral_constant<int, 4>{});
    else ld(std::integral_constant<int, 8>{});
}

inline void gemv_group(const GemvPiece* pieces, int n, cudaStream_t stream = 0) {
    if (n <= 0) return;
    if (n > kMaxGroupPieces)
        throw std::runtime_error("m5::fast::gemv_group: too many pieces");
    if (stream == nullptr && (dp2a_mode() & 1)) {
        GemvPiece ff[kMaxGroupPieces];
        fast_dp2a::GemvPiece dd[kMaxGroupPieces];
        int nf = 0, nd = 0;
        for (int i = 0; i < n; ++i) {
            if (dp2a_type(pieces[i].type)) {
                fast_dp2a::GemvPiece& q = dd[nd++];
                q.W = pieces[i].W; q.K = pieces[i].K; q.N = pieces[i].N;
                q.rb = pieces[i].rb; q.y = pieces[i].y; q.type = pieces[i].type;
                q.x = pieces[i].x; q.add_vec = pieces[i].add_vec;
                q.streams = pieces[i].streams; q.mix9 = pieces[i].mix9;
                q.write3 = pieces[i].write3; q.qx = nullptr;
            } else {
                ff[nf++] = pieces[i];
            }
        }
        if (nd > 0) fast_dp2a::gemv_group(dd, nd);
        if (nf > 0) dispatch_group<1, 1>(ff, nf, kFastHidden, false, stream);
        return;
    }
    dispatch_group<1, 1>(pieces, n, kFastHidden, false, stream);
}

inline void gemv_batch_group(const GemvBatchPiece* pieces, int n, int M, cudaStream_t stream = 0) {
    if (n <= 0) return;
    if (n > kMaxGroupPieces)
        throw std::runtime_error("m5::fast::gemv_batch_group: too many pieces");
    if (M <= 0) return;
    if (M == 1) {
        GemvPiece p[kMaxGroupPieces];
        for (int i = 0; i < n; ++i) {
            p[i].W = pieces[i].W; p[i].K = pieces[i].K; p[i].N = pieces[i].N;
            p[i].rb = pieces[i].rb; p[i].y = pieces[i].y; p[i].type = pieces[i].type;
            p[i].x = pieces[i].x;
        }
        gemv_group(p, n, stream);
        return;
    }
    if (stream == nullptr && (dp2a_mode() & 1)) {
        GemvBatchPiece ff[kMaxGroupPieces];
        fast_dp2a::GemvBatchPiece dd[kMaxGroupPieces];
        int nf = 0, nd = 0;
        for (int i = 0; i < n; ++i) {
            if (dp2a_type(pieces[i].type)) {
                fast_dp2a::GemvBatchPiece& q = dd[nd++];
                q.W = pieces[i].W; q.K = pieces[i].K; q.N = pieces[i].N;
                q.rb = pieces[i].rb; q.y = pieces[i].y; q.type = pieces[i].type;
                q.x = pieces[i].x; q.qx = nullptr;
            } else {
                ff[nf++] = pieces[i];
            }
        }
        if (nd > 0) fast_dp2a::gemv_batch_group(dd, nd, M);
        if (nf > 0) {
            if (M == 2) dispatch_batch_group<2, 2>(ff, nf, stream);
            else if (M == 3) dispatch_batch_group<3, 2>(ff, nf, stream);
            else if (M == 4) dispatch_batch_group<4, 2>(ff, nf, stream);
            else if (M <= 8) dispatch_batch_group<8, 1>(ff, nf, stream);
        }
        return;
    }
    if (M == 2) dispatch_batch_group<2, 2>(pieces, n, stream);
    else if (M == 3) dispatch_batch_group<3, 2>(pieces, n, stream);
    else if (M == 4) dispatch_batch_group<4, 2>(pieces, n, stream);
    else if (M <= 8) dispatch_batch_group<8, 1>(pieces, n, stream);
    else throw std::runtime_error("m5::fast::gemv_batch_group: M > 8");
}

// ---------------------------------------------------------------------------
// MoE hit path: grouped/deduplicated exact expert up (+clamp_relu2) and down
// (+weight), written at the original assignment slots.  Groups cap at 4
// members so duplicate experts across verify tokens decode weights once.
// ---------------------------------------------------------------------------
constexpr int kFastMaxAssign = 80;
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

template <int TYPE, bool UP, int R, int MAXMEM>
__global__ void __launch_bounds__(256) fast_moe_kernel(
    MoeArg m, const float* __restrict__ x, float* __restrict__ y) {
    const int g = blockIdx.y;
    if (g >= m.ngroups) return;
    constexpr int kCB = FastChunk<TYPE>::kBytes;
    constexpr bool kQ4 = (TYPE == T_Q4_K);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row0 = (int64_t(blockIdx.x) * 8 + warp) * R;
    if (row0 >= m.N) return;
    const int off = m.off[g];
    const int cnt = m.cnt[g];
    const uint8_t* W = m.ptr[g];
    const int64_t nb = m.K >> 8;
    const uint8_t* rp[R];
    bool valid[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        valid[r] = (row0 + r) < m.N;
        rp[r] = W + uint64_t(valid[r] ? (row0 + r) : row0) * m.rb;
    }
    const float4* xp[MAXMEM];
    int16_t adst[MAXMEM];
    float aw[MAXMEM];
    int64_t xrow[MAXMEM];
#pragma unroll
    for (int i = 0; i < MAXMEM; ++i) {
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
        xp[i] = reinterpret_cast<const float4*>(x + xrow[i] * m.K + int64_t(lane) * 8);
    }
    float acc[MAXMEM][R];
#pragma unroll
    for (int i = 0; i < MAXMEM; ++i)
#pragma unroll
        for (int r = 0; r < R; ++r) acc[i][r] = 0.f;
    for (int64_t c = 0; c < nb; ++c) {
        float4 xa[MAXMEM], xb[MAXMEM];
#pragma unroll
        for (int i = 0; i < MAXMEM; ++i) {
            if (i < cnt) {
                xa[i] = xp[i][0];
                xb[i] = xp[i][1];
                xp[i] += 64;
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (!valid[r]) continue;
            float v[8];
            float s0, s1;
            constexpr bool CS_MOE = (TYPE == T_Q4_K || TYPE == T_Q8_0 ||
                                     TYPE == T_IQ4_XS || TYPE == T_IQ3_XXS ||
                                     TYPE == T_IQ2_S);
            ffma_decode<TYPE, CS_MOE>(rp[r], lane, v, s0, s1);
            rp[r] += kCB;
#pragma unroll
            for (int i = 0; i < MAXMEM; ++i) {
                if (i < cnt) {
                    const float dot = ffma_dot8<TYPE>(v, xa[i], xb[i]);
                    if constexpr (kQ4) {
                        const float sx = ((xa[i].x + xa[i].y) + (xa[i].z + xa[i].w)) +
                                         ((xb[i].x + xb[i].y) + (xb[i].z + xb[i].w));
                        acc[i][r] += fmaf(s0, dot, -s1 * sx);
                    } else {
                        acc[i][r] += __fmul_rn(s0, dot);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < MAXMEM; ++i) {
        if (i < cnt) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (!valid[r]) continue;
                float a = acc[i][r];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1)
                    a += __shfl_xor_sync(0xffffffffu, a, o);
                if (lane == 0) {
                    if constexpr (UP)
                        y[int64_t(adst[i]) * m.N + row0 + r] = cu::clamp_relu2_scalar(a);
                    else
                        y[int64_t(adst[i]) * m.N + row0 + r] = aw[i] * a;
                }
            }
        }
    }
}

// Two-stage software-pipelined MoE kernel for IQ expert types: issues the
// next 256-K chunk's weight loads before decoding/FMA of the current chunk.
// Arithmetic is bit-identical to fast_moe_kernel (same decode values, dot
// order and accumulation).
template <int TYPE>
struct PipeableType { static constexpr bool value = false; };
template <> struct PipeableType<T_IQ3_S> { static constexpr bool value = true; };
template <> struct PipeableType<T_IQ3_XXS> { static constexpr bool value = true; };
template <> struct PipeableType<T_IQ2_XS> { static constexpr bool value = true; };
template <> struct PipeableType<T_IQ2_S> { static constexpr bool value = true; };
template <> struct PipeableType<T_IQ2_XXS> { static constexpr bool value = true; };

template <int TYPE, bool UP, int R, int MAXMEM>
__global__ void __launch_bounds__(256) fast_moe_kernel_pipe(
    MoeArg m, const float* __restrict__ x, float* __restrict__ y) {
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
    const uint8_t* rp[R];
    bool valid[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        valid[r] = (row0 + r) < m.N;
        rp[r] = W + uint64_t(valid[r] ? (row0 + r) : row0) * m.rb;
    }
    const float4* xp[MAXMEM];
    int16_t adst[MAXMEM];
    float aw[MAXMEM];
    int64_t xrow[MAXMEM];
#pragma unroll
    for (int i = 0; i < MAXMEM; ++i) {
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
        xp[i] = reinterpret_cast<const float4*>(x + xrow[i] * m.K + int64_t(lane) * 8);
    }
    float acc[MAXMEM][R];
#pragma unroll
    for (int i = 0; i < MAXMEM; ++i)
#pragma unroll
        for (int r = 0; r < R; ++r) acc[i][r] = 0.f;
    RawChunk<TYPE> cur[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (valid[r]) load_raw_chunk<TYPE>(rp[r], lane, cur[r]);
        rp[r] += kCB;
    }
    for (int64_t c = 0; c < nb; ++c) {
        const bool has_next = (c + 1) < nb;
        RawChunk<TYPE> nxt[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (valid[r] && has_next) load_raw_chunk<TYPE>(rp[r], lane, nxt[r]);
            rp[r] += kCB;
        }
        float4 xa[MAXMEM], xb[MAXMEM];
#pragma unroll
        for (int i = 0; i < MAXMEM; ++i) {
            if (i < cnt) {
                xa[i] = xp[i][0];
                xb[i] = xp[i][1];
                xp[i] += 64;
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (!valid[r]) continue;
            float v[8];
            float s0, s1;
            decode_raw_chunk<TYPE>(cur[r], lane, v, s0, s1);
            if (has_next) cur[r] = nxt[r];
#pragma unroll
            for (int i = 0; i < MAXMEM; ++i) {
                if (i < cnt) {
                    const float dot = ffma_dot8<TYPE>(v, xa[i], xb[i]);
                    acc[i][r] += __fmul_rn(s0, dot);
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < MAXMEM; ++i) {
        if (i < cnt) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (!valid[r]) continue;
                float a = acc[i][r];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1)
                    a += __shfl_xor_sync(0xffffffffu, a, o);
                if (lane == 0) {
                    if constexpr (UP)
                        y[int64_t(adst[i]) * m.N + row0 + r] = cu::clamp_relu2_scalar(a);
                    else
                        y[int64_t(adst[i]) * m.N + row0 + r] = aw[i] * a;
                }
            }
        }
    }
}

// Persistent statically-scheduled MoE kernel for CUDA-graph replay: reads its
// MoeArg from device memory (built by the device-side prep kernel) and walks
// (group, row-block) tiles with a fixed block-strided loop (no atomics, no
// per-tile barriers; earlier atomic work-queue version measured +13% vs eager
// on the 10-expert hit microbench).  Arithmetic is identical to
// fast_moe_kernel.
template <int TYPE, bool UP, int R, int MAXMEM, int MINBLOCKS = 1>
__global__ void __launch_bounds__(256, MINBLOCKS) fast_moe_kernel_devq(
    const MoeArg* __restrict__ dm, const float* __restrict__ x,
    float* __restrict__ y, int* __restrict__ counter) {
    (void)counter;
    const int ng = dm->ngroups;
    if (ng <= 0) return;
    const int64_t mN = dm->N;
    const int64_t mK = dm->K;
    const uint64_t mrb = dm->rb;
    constexpr int kCB = FastChunk<TYPE>::kBytes;
    constexpr bool kQ4 = (TYPE == T_Q4_K);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nrb = int((mN + 8 * R - 1) / (8 * R));
    const int total = ng * nrb;
    for (int tile = int(blockIdx.x); tile < total; tile += int(gridDim.x)) {
        const int g = tile / nrb;
        const int rb = tile - g * nrb;
        const int64_t row0 = (int64_t(rb) * 8 + warp) * R;
        const int off = dm->off[g];
        const int cnt = dm->cnt[g];
        const uint8_t* W = dm->ptr[g];
        const int64_t nb = mK >> 8;
        const uint8_t* rp[R];
        bool valid[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            valid[r] = (row0 + r) < mN;
            rp[r] = W + uint64_t(valid[r] ? (row0 + r) : row0) * mrb;
        }
        const float4* xp[MAXMEM];
        int16_t adst[MAXMEM];
        float aw[MAXMEM];
        int64_t xrow[MAXMEM];
#pragma unroll
        for (int i = 0; i < MAXMEM; ++i) {
            if (i < cnt) {
                const int mem = off + i;
                xrow[i] = UP ? int64_t(dm->tok[mem]) : int64_t(dm->dst[mem]);
                adst[i] = dm->dst[mem];
                aw[i] = dm->wmem[mem];
            } else {
                xrow[i] = xrow[0];
                adst[i] = 0;
                aw[i] = 0.f;
            }
            xp[i] = reinterpret_cast<const float4*>(x + xrow[i] * mK + int64_t(lane) * 8);
        }
        float acc[MAXMEM][R];
#pragma unroll
        for (int i = 0; i < MAXMEM; ++i)
#pragma unroll
            for (int r = 0; r < R; ++r) acc[i][r] = 0.f;
        for (int64_t c = 0; c < nb; ++c) {
            float4 xa[MAXMEM], xb[MAXMEM];
#pragma unroll
            for (int i = 0; i < MAXMEM; ++i) {
                if (i < cnt) {
                    xa[i] = xp[i][0];
                    xb[i] = xp[i][1];
                    xp[i] += 64;
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (!valid[r]) continue;
                float v[8];
                float s0, s1;
                constexpr bool CS_MOE = (TYPE == T_Q4_K || TYPE == T_Q8_0 ||
                                         TYPE == T_IQ4_XS || TYPE == T_IQ3_XXS ||
                                         TYPE == T_IQ2_S);
                ffma_decode<TYPE, CS_MOE>(rp[r], lane, v, s0, s1);
                rp[r] += kCB;
#pragma unroll
                for (int i = 0; i < MAXMEM; ++i) {
                    if (i < cnt) {
                        const float dot = ffma_dot8<TYPE>(v, xa[i], xb[i]);
                        if constexpr (kQ4) {
                            const float sx = ((xa[i].x + xa[i].y) + (xa[i].z + xa[i].w)) +
                                             ((xb[i].x + xb[i].y) + (xb[i].z + xb[i].w));
                            acc[i][r] += fmaf(s0, dot, -s1 * sx);
                        } else {
                            acc[i][r] += __fmul_rn(s0, dot);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int i = 0; i < MAXMEM; ++i) {
            if (i < cnt) {
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (!valid[r]) continue;
                    float a = acc[i][r];
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1)
                        a += __shfl_xor_sync(0xffffffffu, a, o);
                    if (lane == 0) {
                        if constexpr (UP)
                            y[int64_t(adst[i]) * mN + row0 + r] = cu::clamp_relu2_scalar(a);
                        else
                            y[int64_t(adst[i]) * mN + row0 + r] = aw[i] * a;
                    }
                }
            }
        }
    }
}

template <int TYPE, bool UP, int R, int MAXMEM>
inline void launch_moe_t(const MoeArg& m, const float* x, float* y, cudaStream_t stream = 0) {
    if (m.ngroups <= 0) return;
    const int rows = int((m.N + 8 * R - 1) / (8 * R));
    dim3 grid(rows, m.ngroups);
    // A/B (paired fixed-K2 M=3 verify, same-session): the 2-stage prefetch
    // variant (fast_moe_kernel_pipe) measured ~+2.1 ms/round slower than this
    // kernel in engine (higher register pressure at MAXMEM=4 / read-only LUT
    // path); keep the baseline kernel until a faster pipeline is validated.
    fast_moe_kernel<TYPE, UP, R, MAXMEM><<<grid, 256, 0, stream>>>(m, x, y);
}

template <bool UP, int R, int MAXMEM>
inline void dispatch_moe(uint32_t type, const MoeArg& m, const float* x, float* y, cudaStream_t stream = 0) {
    switch (type) {
        case T_Q8_0: launch_moe_t<T_Q8_0, UP, R, MAXMEM>(m, x, y, stream); break;
        case T_Q4_K: launch_moe_t<T_Q4_K, UP, R, MAXMEM>(m, x, y, stream); break;
        case T_IQ2_XXS: launch_moe_t<T_IQ2_XXS, UP, R, MAXMEM>(m, x, y, stream); break;
        case T_IQ2_XS: launch_moe_t<T_IQ2_XS, UP, R, MAXMEM>(m, x, y, stream); break;
        case T_IQ2_S: launch_moe_t<T_IQ2_S, UP, R, MAXMEM>(m, x, y, stream); break;
        case T_IQ3_XXS: launch_moe_t<T_IQ3_XXS, UP, R, MAXMEM>(m, x, y, stream); break;
        case T_IQ3_S: launch_moe_t<T_IQ3_S, UP, R, MAXMEM>(m, x, y, stream); break;
        case T_IQ4_XS: launch_moe_t<T_IQ4_XS, UP, R, MAXMEM>(m, x, y, stream); break;
        default:
            throw std::runtime_error("m5::fast::moe_hits: unsupported quant type");
    }
}

// Split groups of src with member count in [lo, hi] into a compact MoeArg.
inline void split_moe_arg(const MoeArg& src, int lo, int hi, MoeArg& dst) {
    dst = MoeArg{};
    dst.K = src.K;
    dst.N = src.N;
    dst.rb = src.rb;
    dst.ngroups = 0;
    int mem = 0;
    for (int g = 0; g < src.ngroups; ++g) {
        const int c = src.cnt[g];
        if (c < lo || c > hi) continue;
        const int d = dst.ngroups++;
        dst.ptr[d] = src.ptr[g];
        dst.off[d] = mem;
        dst.cnt[d] = c;
        for (int i = 0; i < c; ++i) {
            dst.tok[mem] = src.tok[src.off[g] + i];
            dst.dst[mem] = src.dst[src.off[g] + i];
            dst.wmem[mem] = src.wmem[src.off[g] + i];
            ++mem;
        }
    }
}


#include "m5/m5_fast_coltile.cuh"

inline void moe_hits(uint32_t up_type, uint32_t down_type, uint64_t up_rb,
                     uint64_t down_rb, int64_t K_up, int64_t K_down,
                     const uint8_t* const* up_ptrs, const uint8_t* const* down_ptrs,
                     const int16_t* tok, const float* w, int A, int M,
                     const float* x, float* eup, float* edown, int R_up = 0,
                     int R_down = 0, cudaStream_t stream = 0, bool down_coltile = false,
                     uint64_t* ct_masks = nullptr, uint16_t* ct_cmasks = nullptr) {
    if (A <= 0) return;
    if (stream == nullptr && (dp2a_mode() & 2) && dp2a_type(up_type) && dp2a_type(down_type)) {
        fast_dp2a::moe_hits(up_type, down_type, up_rb, down_rb, K_up, K_down,
                            up_ptrs, down_ptrs, tok, w, A, M, x, eup, edown,
                            R_up ? R_up : 2, R_down ? R_down : 2);
        return;
    }
    if (R_up == 0) R_up = (M <= 1) ? 1 : 2;
    if (R_down == 0) R_down = (M <= 1) ? 1 : 2;
    if (M <= 0) throw std::runtime_error("m5::fast::moe_hits: M <= 0");
    if (A > kFastMaxAssign) throw std::runtime_error("m5::fast::moe_hits: A > 80");
    if (K_up % 256 || K_down % 256)
        throw std::runtime_error("m5::fast::moe_hits: K not multiple of 256");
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
    // Up: split groups by member count (MAXMEM=1/2/4) so singleton groups
    // keep a ~40-register footprint even in verify batches; multi-token
    // groups share weight decode.  R=1 for M<=1, R=2 for M>=2.
    const int ru = (R_up == 1) ? 1 : (R_up == 2 ? 2 : ((M <= 1) ? 1 : 2));
    const int rd = (R_down == 1) ? 1 : (R_down == 2 ? 2 : ((M <= 1) ? 1 : 2));
    {
        MoeArg a1, a2, a4;
        split_moe_arg(mu, 1, 1, a1);
        split_moe_arg(mu, 2, 2, a2);
        split_moe_arg(mu, 3, 4, a4);
        // Singleton groups (MAXMEM=1) dominate realistic verify routing.
        // Paired MoE probe (30 singleton experts, real IQ3_XXS up + IQ2_S
        // down): .cs weights + R=2 is fastest (0.398 ms vs 0.456 ms for R=1
        // without .cs, +14.5%); R=4/8/16 and shared-x staging were slower.
        if (a1.ngroups > 0) dispatch_moe<true, 2, 1>(up_type, a1, x, eup, stream);
        if (ru == 1) {
            if (a2.ngroups > 0) dispatch_moe<true, 1, 2>(up_type, a2, x, eup, stream);
            if (a4.ngroups > 0) dispatch_moe<true, 1, 4>(up_type, a4, x, eup, stream);
        } else {
            if (a2.ngroups > 0) dispatch_moe<true, 2, 2>(up_type, a2, x, eup, stream);
            if (a4.ngroups > 0) dispatch_moe<true, 2, 4>(up_type, a4, x, eup, stream);
        }
    }
    // Down: same groups, x rows = up outputs at the assignment slots.
    MoeArg md{};
    md.ngroups = mu.ngroups;
    md.rb = down_rb;
    md.K = K_down;
    md.N = 768;  // kLatent
    for (int g = 0; g < mu.ngroups; ++g) {
        md.ptr[g] = down_ptrs[mu.dst[mu.off[g]]];
        md.off[g] = mu.off[g];
        md.cnt[g] = mu.cnt[g];
    }
    for (int i = 0; i < A; ++i) {
        md.tok[i] = mu.tok[i];
        md.dst[i] = mu.dst[i];
        md.wmem[i] = mu.wmem[i];
    }
    if (down_coltile && ct_masks && ct_cmasks && ct::supported(down_type, K_down, md.N)) {
        ct::moe_down_hits(down_type, md, eup, edown, ct_masks, ct_cmasks, stream);
        return;
    }
    {
        MoeArg a1, a2, a4;
        split_moe_arg(md, 1, 1, a1);
        split_moe_arg(md, 2, 2, a2);
        split_moe_arg(md, 3, 4, a4);
        if (a1.ngroups > 0) dispatch_moe<false, 2, 1>(down_type, a1, eup, edown, stream);
        if (rd == 1) {
            if (a2.ngroups > 0) dispatch_moe<false, 1, 2>(down_type, a2, eup, edown, stream);
            if (a4.ngroups > 0) dispatch_moe<false, 1, 4>(down_type, a4, eup, edown, stream);
        } else {
            if (a2.ngroups > 0) dispatch_moe<false, 2, 2>(down_type, a2, eup, edown, stream);
            if (a4.ngroups > 0) dispatch_moe<false, 2, 4>(down_type, a4, eup, edown, stream);
        }
    }
}

// ---------------------------------------------------------------------------
// Fused output head + argmax (lower-index tie; matches argmax_rows_kernel).
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t float_order_u32(float v) {
    uint32_t u = __float_as_uint(v);
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ unsigned long long argmax_key(float v, int64_t idx) {
    return (uint64_t(float_order_u32(v)) << 32) | uint64_t(~uint32_t(idx));
}

template <int TT, int R, bool CS = false>
__global__ void __launch_bounds__(256) fast_head_argmax_kernel(
    const uint8_t* __restrict__ W, int64_t K, int64_t N, uint64_t rb,
    const float* __restrict__ x, unsigned long long* __restrict__ keys) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row0 = (int64_t(blockIdx.x) * 8 + warp) * R;
    float bestv[TT];
    int64_t besti[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) { bestv[t] = -INFINITY; besti[t] = -1; }
    __shared__ float sv[8][8];
    __shared__ int64_t si[8][8];
    if (row0 < N) {
        const uint8_t* rp[R];
        bool valid[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            valid[r] = (row0 + r) < N;
            rp[r] = W + uint64_t(valid[r] ? (row0 + r) : row0) * rb;
        }
        const float4* xp[TT];
#pragma unroll
        for (int t = 0; t < TT; ++t)
            xp[t] = reinterpret_cast<const float4*>(x + int64_t(t) * K + int64_t(lane) * 8);
        float acc0[TT][R], acc1[TT][R];
#pragma unroll
        for (int t = 0; t < TT; ++t)
#pragma unroll
            for (int r = 0; r < R; ++r) { acc0[t][r] = 0.f; acc1[t][r] = 0.f; }
        ffma_rows_loop<T_Q4_K, TT, R, true, CS, false>(rp, valid, xp, K >> 8, lane, acc0, acc1);
#pragma unroll
        for (int t = 0; t < TT; ++t) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (!valid[r]) continue;
                float a = acc0[t][r] + acc1[t][r];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    a += __shfl_xor_sync(0xffffffffu, a, off);
                if (lane == 0) {
                    if (a > bestv[t] ||
                        (a == bestv[t] && (besti[t] < 0 || row0 + r < besti[t]))) {
                        bestv[t] = a;
                        besti[t] = row0 + r;
                    }
                }
            }
        }
    }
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
    const size_t want = bytes < (4u << 20) ? (4u << 20) : bytes;  // covers M<=8
    if (want > cap) {
        if (p) cudaFree(p);  // only first call in practice (4 MiB covers max)
        cudaError_t e = cudaMalloc(&p, want);
        if (e != cudaSuccess) {
            p = nullptr;
            cap = 0;
            throw std::runtime_error("m5::fast head keys alloc failed");
        }
        cap = want;
    }
    return p;
}

// x is [M, K] floats (M=1..8; for M=5..7 the buffer must hold 8 rows, as the
// engine's kMaxBatch-sized scratch buffers do).
inline void head_argmax(uint32_t type, const uint8_t* W, int64_t K, int64_t N, uint64_t rb,
                        const float* x, int M, int32_t* d_argmax, cudaStream_t stream = 0) {
    if (type != T_Q4_K)
        throw std::runtime_error("m5::fast::head_argmax: only Q4_K supported");
    if (M <= 0 || M > 8) throw std::runtime_error("m5::fast::head_argmax: M 1..8");
    // M=1 uses R=2 as well: same per-row arithmetic/order, halves activation
    // loads per weight byte (measured 1.30 -> 1.18 ms / 385 GB/s).
    const int R = (M >= 1 && M <= 4) ? 2 : 1;
    const int blocks = int((N + int64_t(8 * R) - 1) / int64_t(8 * R));
    unsigned long long* keys = head_keys_buf(size_t(M) * blocks * sizeof(unsigned long long));
    if (M == 1)
        fast_head_argmax_kernel<1, 2><<<blocks, 256, 0, stream>>>(W, K, N, rb, x, keys);
    else if (M == 2)
        fast_head_argmax_kernel<2, 2><<<blocks, 256, 0, stream>>>(W, K, N, rb, x, keys);
    else if (M == 3)
        fast_head_argmax_kernel<3, 2, true><<<blocks, 256, 0, stream>>>(W, K, N, rb, x, keys);
    else if (M == 4)
        fast_head_argmax_kernel<4, 2, true><<<blocks, 256, 0, stream>>>(W, K, N, rb, x, keys);
    else
        fast_head_argmax_kernel<8, 1><<<blocks, 256, 0, stream>>>(W, K, N, rb, x, keys);
    fast_head_merge_kernel<<<M, 256, 0, stream>>>(keys, blocks, M, d_argmax);
}

}  // namespace fast
}  // namespace m5
#include "m5/m5_fast_packed.cuh"
