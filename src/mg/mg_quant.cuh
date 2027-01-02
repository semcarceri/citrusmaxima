#pragma once
// CUDA device-side exact GGUF quantization decoders for all 15 types.
// Included only by mg_gpu.cu (single CUDA translation unit).
#include "mg/mg_quant.h"
#include "mg/mg_tables.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace mg {
namespace cu {

// Device copies of the GGUF codebooks (initialized by mg_cuda_init_tables()).
__device__ uint64_t d_iq2xxs_grid[256];
__device__ uint64_t d_iq2xs_grid[512];
__device__ uint64_t d_iq2s_grid[1024];
__device__ uint32_t d_iq3xxs_grid[256];
__device__ uint32_t d_iq3s_grid[512];
__device__ uint64_t d_iq1s_grid[2048];
__device__ uint8_t d_ksigns_iq2xs[128];
__device__ int8_t d_kvalues_iq4nl[16];

__device__ __forceinline__ float ld_f16(const uint8_t* p) {
    uint16_t u;
    memcpy(&u, p, 2);
    return __half2float(__ushort_as_half(u));
}
__device__ __forceinline__ uint16_t ld_u16(const uint8_t* p) {
    uint16_t u;
    memcpy(&u, p, 2);
    return u;
}
__device__ __forceinline__ uint32_t ld_u32(const uint8_t* p) {
    uint32_t u;
    memcpy(&u, p, 4);
    return u;
}
__device__ __forceinline__ uint64_t ld_u64(const uint8_t* p) {
    uint64_t u;
    memcpy(&u, p, 8);
    return u;
}
__device__ __forceinline__ float sgn_bit(uint32_t signs, int bit) {
    return (signs & (1u << bit)) ? -1.f : 1.f;
}
__device__ __forceinline__ void scale_min_k4_dev(int j, const uint8_t* q, uint32_t& d,
                                                 uint32_t& m) {
    if (j < 4) {
        d = uint32_t(q[j] & 63u);
        m = uint32_t(q[j + 4] & 63u);
    } else {
        d = uint32_t((q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4));
        m = uint32_t((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

// Decode 8 elements at chunk index `c` of one quant block (for F32/BF16/F16
// scalar types, use decode8_scalar directly with elem index).
template <int QT>
__device__ __forceinline__ void decode_chunk(const uint8_t* blk, int c, float* out);

template <>
__device__ __forceinline__ void decode_chunk<T_Q8_0>(const uint8_t* blk, int c, float* out) {
    const float d = ld_f16(blk);
    const int8_t* q = reinterpret_cast<const int8_t*>(blk + 2 + 8 * c);
#pragma unroll
    for (int j = 0; j < 8; ++j) out[j] = d * float(q[j]);
}

template <>
__device__ __forceinline__ void decode_chunk<T_Q2_0>(const uint8_t* blk, int c, float* out) {
    const float d = ld_f16(blk);
    const uint8_t* qs = blk + 2;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int e = 8 * c + j;
        const uint32_t code = (uint32_t(qs[e >> 2]) >> (2 * (e & 3))) & 3u;
        out[j] = float(int(code) - 1) * d;
    }
}

template <>
__device__ __forceinline__ void decode_chunk<T_Q2_K>(const uint8_t* blk, int c, float* out) {
    const uint8_t* scales = blk;
    const uint8_t* qb = blk + 16;
    const float d = ld_f16(blk + 80);
    const float dmin = ld_f16(blk + 82);
    const int e = 8 * c;
    const int n128 = e >> 7;
    const int e128 = e & 127;
    const int j = e128 >> 5;
    const int within = e128 & 31;
    const int half = within >> 4;
    const int l0 = within & 15;  // within 16-group offset
    const uint8_t sc = scales[n128 * 8 + j * 2 + half];
    const float dl = d * float(sc & 0xFu);
    const float ml = dmin * float(sc >> 4);
    const uint8_t* q = qb + n128 * 32 + (half ? 16 : 0) + l0;
    const int shift = 2 * j;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int qv = (q[k] >> shift) & 3;
        out[k] = dl * float(qv) - ml;
    }
}

template <>
__device__ __forceinline__ void decode_chunk<T_Q3_K>(const uint8_t* blk, int c, float* out) {
    const uint8_t* hm = blk;
    const uint8_t* qs = blk + 32;
    const uint8_t* sraw = blk + 96;
    const float dall = ld_f16(blk + 108);
    const int e = 8 * c;
    const int n128 = e >> 7;
    const int e128 = e & 127;
    const int j = e128 >> 5;
    const int within = e128 & 31;
    const int half = within >> 4;
    const int l0 = within & 15;
    const int is = n128 * 8 + j * 2 + half;
    // Unpack the 16 6-bit scales into bytes (only need byte `is`).
    const uint32_t a0 = ld_u32(sraw + 0);
    const uint32_t a1 = ld_u32(sraw + 4);
    const uint32_t tmp = ld_u32(sraw + 8);
    constexpr uint32_t kLo4 = 0x0f0f0f0fu;
    constexpr uint32_t kHi2 = 0x03030303u;
    uint32_t w[4];
    w[0] = (a0 & kLo4) | (((tmp >> 0) & kHi2) << 4);
    w[1] = (a1 & kLo4) | (((tmp >> 2) & kHi2) << 4);
    w[2] = ((a0 >> 4) & kLo4) | (((tmp >> 4) & kHi2) << 4);
    w[3] = ((a1 >> 4) & kLo4) | (((tmp >> 6) & kHi2) << 4);
    const int8_t s8 = int8_t(uint8_t(w[is >> 2] >> (8 * (is & 3))));
    const float dl = dall * float(int(s8) - 32);
    const uint8_t* q = qs + n128 * 32 + (half ? 16 : 0) + l0;
    const uint8_t* h = hm + (half ? 16 : 0) + l0;
    const int shift = 2 * j;
    const uint8_t m = uint8_t(1u << (e >> 5));
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int lo = (q[k] >> shift) & 3;
        const int hi = (h[k] & m) ? 0 : -4;
        out[k] = dl * float(lo + hi);
    }
}

template <>
__device__ __forceinline__ void decode_chunk<T_Q4_K>(const uint8_t* blk, int c, float* out) {
    const float d = ld_f16(blk + 0);
    const float dmin = ld_f16(blk + 2);
    const uint8_t* sc = blk + 4;
    const uint8_t* qs = blk + 16;
    const int sb = c >> 2;
    const int off = (c & 3) * 8;
    uint32_t d_scale, m_;
    scale_min_k4_dev(sb, sc, d_scale, m_);
    const float d1 = d * float(d_scale);
    const float m1 = dmin * float(m_);
    uint64_t q8;
    memcpy(&q8, qs + (sb >> 1) * 32 + off, 8);
    const uint32_t w0 = uint32_t(q8), w1 = uint32_t(q8 >> 32);
    const uint32_t shiftb = 4u * uint32_t(sb & 1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t v0 = (w0 >> (8 * j + shiftb)) & 0xFu;
        const uint32_t v1 = (w1 >> (8 * j + shiftb)) & 0xFu;
        out[j] = d1 * float(v0) - m1;
        out[j + 4] = d1 * float(v1) - m1;
    }
}

template <>
__device__ __forceinline__ void decode_chunk<T_IQ2_XXS>(const uint8_t* blk, int c, float* out) {
    const float d = ld_f16(blk);
    const int ib = c >> 2;
    const int l = c & 3;
    const uint8_t* aux8 = blk + 2 + 8 * ib;
    const uint32_t aux1 = ld_u32(aux8 + 4);
    const float db = d * (0.5f + float(aux1 >> 28)) * 0.25f;
    const uint32_t signs = __ldg(&d_ksigns_iq2xs[(aux1 >> (7 * l)) & 127]);
    const uint64_t g = __ldg(&d_iq2xxs_grid[aux8[l]]);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float gv = float((g >> (8 * j)) & 0xffu);
        out[j] = db * gv * sgn_bit(signs, j);
    }
}

template <>
__device__ __forceinline__ void decode_chunk<T_IQ2_XS>(const uint8_t* blk, int c, float* out) {
    const float d = ld_f16(blk);
    const int ib = c >> 2;
    const int l = c & 3;
    const uint16_t q16 = ld_u16(blk + 2 + 2 * c);
    const int idx = int(q16 & 511u);
    const uint8_t sc = blk[66 + ib];
    const float dl = d * (0.5f + float((l < 2) ? (sc & 0xf) : (sc >> 4))) * 0.25f;
    const uint32_t signs = __ldg(&d_ksigns_iq2xs[q16 >> 9]);
    const uint64_t g = __ldg(&d_iq2xs_grid[idx]);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float gv = float((g >> (8 * j)) & 0xffu);
        out[j] = dl * gv * sgn_bit(signs, j);
    }
}

template <>
__device__ __forceinline__ void decode_chunk<T_IQ2_S>(const uint8_t* blk, int c, float* out) {
    const float d = ld_f16(blk);
    const int ib = c >> 2;
    const int l = c & 3;
    const uint8_t* qs = blk + 2;
    const uint8_t* qh = blk + 66;
    const uint8_t* signs = blk + 2 + 32;
    const uint8_t* scales = blk + 74;
    const int idx = int(qs[4 * ib + l]) | ((int(qh[ib]) << (8 - 2 * l)) & 0x300);
    const uint8_t sc = scales[ib];
    const float dl = d * (0.5f + float((l < 2) ? (sc & 0xf) : (sc >> 4))) * 0.25f;
    const uint32_t sgn = signs[4 * ib + l];
    const uint64_t g = __ldg(&d_iq2s_grid[idx]);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float gv = float((g >> (8 * j)) & 0xffu);
        out[j] = dl * gv * sgn_bit(sgn, j);
    }
}

template <>
__device__ __forceinline__ void decode_chunk<T_IQ3_XXS>(const uint8_t* blk, int c, float* out) {
    const float d = ld_f16(blk);
    const int ib = c >> 2;
    const int l = c & 3;
    const uint8_t* qs = blk + 2 + 8 * ib;
    const uint8_t* auxp = blk + 66;
    const uint32_t aux32 = ld_u32(auxp + 4 * ib);
    const float db = d * (0.5f + float(aux32 >> 28)) * 0.5f;
    const uint32_t signs = __ldg(&d_ksigns_iq2xs[(aux32 >> (7 * l)) & 127]);
    const uint32_t g1 = __ldg(&d_iq3xxs_grid[qs[2 * l]]);
    const uint32_t g2 = __ldg(&d_iq3xxs_grid[qs[2 * l + 1]]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        out[j] = db * float((g1 >> (8 * j)) & 0xffu) * sgn_bit(signs, j);
        out[j + 4] = db * float((g2 >> (8 * j)) & 0xffu) * sgn_bit(signs, j + 4);
    }
}

template <>
__device__ __forceinline__ void decode_chunk<T_IQ3_S>(const uint8_t* blk, int c, float* out) {
    const float d = ld_f16(blk);
    const int ib = c >> 2;
    const int l = c & 3;
    const uint8_t* qs = blk + 2;
    const uint8_t* qh = blk + 66;
    const uint8_t* signs = blk + 74;
    const uint8_t* scales = blk + 106;
    const uint8_t q0 = qs[2 * c];
    const uint8_t q1 = qs[2 * c + 1];
    const int qhval = qh[ib];
    const uint32_t sgn = signs[c];
    const uint8_t sc = scales[ib >> 1];
    const int sel = (ib & 1) ? (sc >> 4) : (sc & 0xf);
    const float db = d * float(1 + 2 * sel);
    const uint32_t g1 = __ldg(&d_iq3s_grid[int(q0) | ((qhval << (8 - 2 * l)) & 256)]);
    const uint32_t g2 = __ldg(&d_iq3s_grid[int(q1) | ((qhval << (7 - 2 * l)) & 256)]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        out[j] = db * float((g1 >> (8 * j)) & 0xffu) * sgn_bit(sgn, j);
        out[j + 4] = db * float((g2 >> (8 * j)) & 0xffu) * sgn_bit(sgn, j + 4);
    }
}

template <>
__device__ __forceinline__ void decode_chunk<T_IQ4_XS>(const uint8_t* blk, int c, float* out) {
    const float d = ld_f16(blk);
    const uint16_t sh = ld_u16(blk + 2);
    const uint8_t* sl = blk + 4;
    const int ib = c >> 2;
    const int off = (c & 3) * 8;
    const int ls = ((sl[ib >> 1] >> (4 * (ib & 1))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4);
    const float dl = d * float(ls - 32);
    const uint8_t* qs = blk + 8 + ib * 16 + (off & 8);
    const int hi = (off >= 16) ? 1 : 0;
    uint64_t q8;
    memcpy(&q8, qs, 8);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t b = uint32_t(q8 >> (8 * k)) & 0xffu;
        const int nib = hi ? int(b >> 4) : int(b & 0xf);
        out[k] = dl * float(__ldg(&d_kvalues_iq4nl[nib]));
    }
}

template <>
__device__ __forceinline__ void decode_chunk<T_IQ1_S>(const uint8_t* blk, int c, float* out) {
    const float d = ld_f16(blk);
    const uint8_t* qs = blk + 2;
    const uint8_t* qh = blk + 34;
    const int ib = c >> 2;
    const int l = c & 3;
    const uint16_t q = ld_u16(qh + 2 * ib);
    const float dl = d * float(2 * ((q >> 12) & 7) + 1);
    const float delta = (q & 0x8000u) ? -kIQ1SDelta : kIQ1SDelta;
    const int idx = int(qs[4 * ib + l]) | (int((q >> (3 * l)) & 7) << 8);
    const uint64_t g = __ldg(&d_iq1s_grid[idx]);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int8_t gv = int8_t(uint8_t((g >> (8 * j)) & 0xffu));
        out[j] = dl * (float(gv) + delta);
    }
}

template <>
__device__ __forceinline__ void decode_chunk<T_IQ1_M>(const uint8_t* blk, int c, float* out) {
    const uint8_t* qs = blk;
    const uint8_t* qh = blk + 32;
    const uint8_t* sc = blk + 48;
    const uint16_t s0 = ld_u16(sc + 0), s1 = ld_u16(sc + 2), s2 = ld_u16(sc + 4),
                   s3 = ld_u16(sc + 6);
    const uint16_t scale_u16 =
        uint16_t((s0 >> 12) | ((s1 >> 8) & 0x00f0) | ((s2 >> 4) & 0x0f00) | (s3 & 0xf000));
    const float d = __half2float(__ushort_as_half(scale_u16));
    const int ib = c >> 2;
    const int l = c & 3;
    const uint16_t sl = ld_u16(sc + 2 * (ib >> 1));
    const int sb = 6 * (ib & 1);
    const float dl1 = d * float(2 * int((sl >> (sb + 0)) & 7) + 1);
    const float dl2 = d * float(2 * int((sl >> (sb + 3)) & 7) + 1);
    const uint8_t qh0 = qh[2 * ib + 0];
    const uint8_t qh1 = qh[2 * ib + 1];
    const uint8_t hv = (l < 2) ? qh0 : qh1;
    const int hi_shift = (l & 1) ? 4 : 8;
    const int idx = int(qs[4 * ib + l]) | ((int(hv) << hi_shift) & 0x700);
    const float delta = ((l & 1) ? (hv & 0x80) : (hv & 0x08)) ? -kIQ1SDelta : kIQ1SDelta;
    const float dl = (l < 2) ? dl1 : dl2;
    const uint64_t g = __ldg(&d_iq1s_grid[idx]);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int8_t gv = int8_t(uint8_t((g >> (8 * j)) & 0xffu));
        out[j] = dl * (float(gv) + delta);
    }
}

__device__ __forceinline__ float bf16_to_f32_gpu(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    return __uint_as_float(u);
}

// Decode 8 contiguous elements starting at global element index `elem`
// (elem must be a multiple of 8) within a row of quantized type QT.
template <int QT>
__device__ __forceinline__ void decode8_at(const uint8_t* row, int64_t elem, float* out) {
    constexpr uint32_t kBE = type_block_elems(QT);
    constexpr uint32_t kBB = type_block_bytes(QT);
    if constexpr (QT == T_F32) {
        const float* p = reinterpret_cast<const float*>(row) + elem;
#pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = p[j];
    } else if constexpr (QT == T_BF16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(row) + elem;
#pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = bf16_to_f32_gpu(p[j]);
    } else if constexpr (QT == T_F16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(row) + elem;
#pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = __half2float(__ushort_as_half(p[j]));
    } else {
        const int64_t blk = elem / int64_t(kBE);
        const int c = int((elem % int64_t(kBE)) / 8);
        decode_chunk<QT>(row + blk * int64_t(kBB), c, out);
    }
}

// Runtime dispatch for a ggml type (used by GEMV; template dispatch outside
// the inner loop is preferred).
}  // namespace cu
}  // namespace mg
