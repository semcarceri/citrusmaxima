#pragma once
// Muse Glimmer 1.5 exact direct-to-s8 weight decode contract for
// mma.m16n8k32.s32.s8.s8.s32 (Milestone 2A Stage 0).
//
// For every 16-element piece of a quantized row, decode_piece16<QT> produces:
//   qw[4]   : 16 int8 weight codes (little-endian bytes, element j in byte j)
//   A       : per-k32 fp32 scale
//   B[2]    : per-8-group fp32 offsets for the two 8-element groups in the
//             piece, such that
//                 W_j = A * float(qw_j) - B[j / 8]
//             (for Q3_K the raw value +128 from s8=-32,q=-4 is clamped to 127
//              and flagged in ovf bit j; the exact correction adds A for each
//              flagged element, matching the mandated exact ovf_mask path)
//   qw2/A2  : exact IQ2_XS/IQ2_S second integer component (hi/lo split),
//             W_j = A * qw_hi_j + A2 * qw_lo_j
//
// All 13 quantized GGUF types match src/mg/mg_quant.cuh arithmetic (trusted
// over the early blueprint). Only included by mg_gpu.cu.
#include "mg/mg_quant.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace mg {
namespace s8 {

// Fast aligned (2/4/8-byte) global loads via ld.global.nc (no byte-splitting).
__device__ __forceinline__ uint16_t ldg16(const uint8_t* p) {
    uint16_t v;
    asm("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t ldg32a(const uint8_t* p) {
    uint32_t v;
    asm("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
// 2-byte aligned 32-bit load as two aligned u16 loads.
__device__ __forceinline__ uint32_t ldg32u(const uint8_t* p) {
    const uint32_t lo = ldg16(p);
    const uint32_t hi = ldg16(p + 2);
    return lo | (hi << 16);
}
__device__ __forceinline__ uint64_t ldg64a(const uint8_t* p) {
    uint64_t v;
    asm("ld.global.nc.u64 %0, [%1];" : "=l"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ float ldf16(const uint8_t* p) {
    return __half2float(__ushort_as_half(ldg16(p)));
}

__device__ uint32_t d_q2_0_pack[256];

struct Piece16 {
    uint32_t qw[4];
    float A;
    float B[2];
    uint32_t ovf;
    uint32_t qw2[4];
    float A2;
};

struct Piece32 {
    uint32_t qw[8];
    float A;
    float B[4];
    uint32_t ovf;
    uint32_t qw2[8];
    float A2;
};

template <int QT>
struct Trait {
    static constexpr bool kIq2 = (QT == T_IQ2_XS || QT == T_IQ2_S);
    static constexpr bool kOvf = (QT == T_Q3_K);
    static constexpr int kNB =
        (QT == T_Q4_K || QT == T_IQ1_S) ? 1 :
        (QT == T_Q2_K) ? 2 :
        (QT == T_IQ1_M) ? 4 : 0;
};

// Low 4 bits of s -> one 0x01 byte per byte position.
__device__ __forceinline__ uint32_t expand_signs4(uint32_t s4) {
    return (s4 * 0x00204081u) & 0x01010101u;
}
// Apply packed signs (0x01 per negative byte) to 4 small positive grid bytes.
__device__ __forceinline__ uint32_t apply_signs4(uint32_t g, uint32_t m01) {
    return (g ^ (m01 * 255u)) + m01;
}

// In-register 16-entry int8 codebook lookup via PRMT (kvalues_iq4nl).
__device__ __forceinline__ uint32_t lut4_iq4(uint32_t r) {
    const uint32_t x = r & 0x0F0F0F0Fu;
    const uint32_t y = (x | (x >> 4)) & 0x00FF00FFu;
    const uint32_t sel = (y | (y >> 8)) & 0xFFFFu;
    const uint32_t T0 = 0xBFAD9881u, T1 = 0xF6EADDCFu, T2 = 0x26190D01u,
                   T3 = 0x71594535u;
    const uint32_t s7 = sel & 0x7777u;
    const uint32_t lo = __byte_perm(T0, T1, s7);
    const uint32_t hi = __byte_perm(T2, T3, s7);
    const uint32_t m = __byte_perm(0u, 0xFFFFFFFFu, ((sel >> 3) & 0x1111u) << 2);
    return (lo & ~m) | (hi & m);
}

__device__ __forceinline__ uint32_t iq2_map_word(uint32_t x, uint32_t rep_v8,
                                                 uint32_t d1, uint32_t d2,
                                                 uint32_t sign_half) {
    // t1 bit7 set per byte iff byte >= 25; t2 iff byte >= 43.
    const uint32_t t1 = (x + 0x67676767u) & 0x80808080u;
    const uint32_t t2 = (x + 0x55555555u) & 0x80808080u;
    const uint32_t m1 = t1 >> 7;
    const uint32_t m2 = t2 >> 7;
    const uint32_t mag = rep_v8 + m1 * d1 + m2 * d2;
    return apply_signs4(mag, expand_signs4(sign_half));
}

// Exact IQ2 hi/lo split for one packed 4-element word:
// P = signed(g) * (1 + 2n) in [-1333, 1333]; q_hi = P >> 7, q_lo = P & 127.
__device__ __forceinline__ void iq2_split_word(uint32_t g_signed4, int mult,
                                               uint32_t& hi_w, uint32_t& lo_w) {
    hi_w = 0;
    lo_w = 0;
#pragma unroll 1
    for (int j = 0; j < 4; ++j) {
        const int b = int((g_signed4 >> (8 * j)) & 0xFFu);
        const int sv = (b >= 128) ? (b - 256) : b;
        const int p = sv * mult;
        const int hi = p >> 7;   // arithmetic shift; p/128 floor
        const int lo = p & 127;
        hi_w |= (uint32_t(hi) & 0xFFu) << (8 * j);
        lo_w |= (uint32_t(lo) & 0xFFu) << (8 * j);
    }
}

// Exact IQ2_XS/IQ2_S hi/lo split of one 8-element chunk (16-element piece
// half's low/high 8-group). Outputs 2 words of q_hi and 2 words of q_lo.
template <int QT>
__device__ __forceinline__ void decode_iq2_exact_8(const uint8_t* __restrict__ row,
                                                   int64_t k32, int half, int lc,
                                                   uint32_t& hi0, uint32_t& hi1,
                                                   uint32_t& lo0, uint32_t& lo1,
                                                   float& A, float& A2) {
    if constexpr (QT == T_IQ2_XS) {
        const uint8_t* blk = row + (k32 >> 3) * 74;
        const int ib = int(k32 & 7);
        const uint8_t* qs = blk + 2;
        const uint8_t sc = blk[66 + ib];
        const int nh = half ? int(sc >> 4) : int(sc & 15);
        const float d = ldf16(blk);
        A = d * 16.0f;
        A2 = d * 0.125f;
        const int l = 2 * half + lc;
        const uint16_t q16 = ldg16(qs + 2 * (4 * ib + l));
        const uint32_t signs = __ldg(&cu::d_ksigns_iq2xs[q16 >> 9]);
        const uint2 g = __ldg(reinterpret_cast<const uint2*>(
            &cu::d_iq2xs_grid[int(q16 & 511)]));
        const uint32_t s0 = apply_signs4(g.x, expand_signs4(signs & 0xF));
        const uint32_t s1 = apply_signs4(g.y, expand_signs4(signs >> 4));
        const int mult = 1 + 2 * nh;
        iq2_split_word(s0, mult, hi0, lo0);
        iq2_split_word(s1, mult, hi1, lo1);
    } else {
        const uint8_t* blk = row + (k32 >> 3) * 82;
        const int ib = int(k32 & 7);
        const uint8_t sc = blk[74 + ib];
        const int nh = half ? int(sc >> 4) : int(sc & 15);
        const uint8_t qhb = blk[66 + ib];
        const float d = ldf16(blk);
        A = d * 16.0f;
        A2 = d * 0.125f;
        const int l = 2 * half + lc;
        const int idx = int(blk[2 + 4 * ib + l]) |
                        ((int(qhb) << (8 - 2 * l)) & 0x300);
        const uint32_t sgn = blk[34 + 4 * ib + l];
        const uint2 g = __ldg(reinterpret_cast<const uint2*>(
            &cu::d_iq2s_grid[idx]));
        const uint32_t s0 = apply_signs4(g.x, expand_signs4(sgn & 0xF));
        const uint32_t s1 = apply_signs4(g.y, expand_signs4(sgn >> 4));
        const int mult = 1 + 2 * nh;
        iq2_split_word(s0, mult, hi0, lo0);
        iq2_split_word(s1, mult, hi1, lo1);
    }
}

// Decode 16 elements starting at k32 group `k32` half `half` (0 = elements
// 0..15 of the k32 group, 1 = 16..31). `row` points at the row start.
template <int QT>
__device__ __forceinline__ void decode_piece16(const uint8_t* __restrict__ row,
                                               int64_t k32, int half, bool iq2_single,
                                               Piece16& o) {
    if constexpr (Trait<QT>::kNB > 0) {
        o.B[0] = 0.f;
        o.B[1] = 0.f;
    }
    if constexpr (Trait<QT>::kOvf) o.ovf = 0u;
    if constexpr (Trait<QT>::kIq2) {
        o.qw2[0] = o.qw2[1] = o.qw2[2] = o.qw2[3] = 0u;
        o.A2 = 0.f;
    }

    if constexpr (QT == T_Q8_0) {
        const uint8_t* blk = row + k32 * 34;
        o.A = ldf16(blk);
        const uint8_t* q = blk + 2 + half * 16;
#pragma unroll
        for (int i = 0; i < 4; ++i) o.qw[i] = ldg32u(q + 4 * i);
    } else if constexpr (QT == T_Q2_0) {
        const int blk_i = int(k32 >> 1);
        const int eoff = int((k32 & 1) * 32) + half * 16;
        const uint8_t* blk = row + int64_t(blk_i) * 18;
        o.A = ldf16(blk);
        const uint8_t* qs = blk + 2 + (eoff >> 2);
#pragma unroll
        for (int i = 0; i < 4; ++i) o.qw[i] = d_q2_0_pack[qs[i]];
    } else if constexpr (QT == T_Q2_K) {
        const uint8_t* blk = row + (k32 >> 3) * 84;
        const int ib = int(k32 & 7);
        const int n128 = ib >> 2;
        const int j = ib & 3;
        const int sc_i = n128 * 8 + j * 2 + half;
        const uint8_t sc = blk[sc_i];
        const float d = ldf16(blk + 80);
        const float dmin = ldf16(blk + 82);
        o.A = d;
        const float b = dmin * float(sc >> 4);
        o.B[0] = b;
        o.B[1] = b;
        const int dl = int(sc & 15);
        const int shift = 2 * j;
        const uint8_t* q = blk + 16 + n128 * 32 + half * 16;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t w = ldg32a(q + 4 * i);
            const uint32_t cv = (w >> shift) & 0x03030303u;
            o.qw[i] = cv * uint32_t(dl);
        }
    } else if constexpr (QT == T_Q3_K) {
        const uint8_t* blk = row + (k32 >> 3) * 110;
        const int ib = int(k32 & 7);
        const int n128 = ib >> 2;
        const int sc_i = ib * 2 + half;
        const uint32_t a0 = ldg32u(blk + 96);
        const uint32_t a1 = ldg32u(blk + 100);
        const uint32_t tmp = ldg32u(blk + 104);
        constexpr uint32_t kLo4 = 0x0f0f0f0fu;
        constexpr uint32_t kHi2 = 0x03030303u;
        uint32_t w4[4];
        w4[0] = (a0 & kLo4) | (((tmp >> 0) & kHi2) << 4);
        w4[1] = (a1 & kLo4) | (((tmp >> 2) & kHi2) << 4);
        w4[2] = ((a0 >> 4) & kLo4) | (((tmp >> 4) & kHi2) << 4);
        w4[3] = ((a1 >> 4) & kLo4) | (((tmp >> 6) & kHi2) << 4);
        const int sbyte =
            int((w4[sc_i >> 2] >> (8 * (sc_i & 3))) & 0xFFu);
        const int s8 = sbyte - 32;  // stored 6-bit scale 0..63
        const float dall = ldf16(blk + 108);
        o.A = dall;
        const int shift = 2 * (ib & 3);
        const uint32_t m_bit = 1u << ib;
        const uint8_t* q = blk + 32 + n128 * 32 + half * 16;
        const uint8_t* hm = blk + half * 16;
        uint32_t outw = 0;
        uint32_t ovf = 0;
#pragma unroll
        for (int l = 0; l < 16; ++l) {
            const int qb = int((ldg32u(q + (l & ~3)) >> shift) >> (8 * (l & 3))) & 3;
            const int hb = int((ldg32u(hm + (l & ~3)) >> (8 * (l & 3))) & 0xFFu);
            const int hi = (hb & int(m_bit)) ? 0 : -4;
            int raw = s8 * (qb + hi);
            if (raw == 128) {
                raw = 127;
                ovf |= 1u << l;
            } else if (raw > 127) {
                raw = 127;
            } else if (raw < -127) {
                raw = -127;
            }
            const uint32_t byte = uint32_t(raw) & 0xFFu;
            const int wd = l >> 2;
            if ((l & 3) == 0) outw = byte;
            else if ((l & 3) == 1) outw |= byte << 8;
            else if ((l & 3) == 2) outw |= byte << 16;
            else {
                outw |= byte << 24;
                o.qw[wd] = outw;
            }
        }
        o.ovf = ovf;
    } else if constexpr (QT == T_Q4_K) {
        const uint8_t* blk = row + (k32 >> 3) * 144;
        const int ib = int(k32 & 7);
        const float d = ldf16(blk + 0);
        const float dmin = ldf16(blk + 2);
        uint32_t ds, m_;
        cu::scale_min_k4_dev(ib, blk + 4, ds, m_);
        o.A = d * float(ds);
        const float b = dmin * float(m_);
        o.B[0] = b;
        o.B[1] = b;
        const uint8_t* q = blk + 16 + (ib >> 1) * 32 + half * 16;
        const uint32_t shift = (ib & 1) ? 4u : 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t w = ldg32a(q + 4 * i);
            o.qw[i] = (w >> shift) & 0x0f0f0f0fu;
        }
    } else if constexpr (QT == T_IQ2_XXS) {
        const uint8_t* blk = row + (k32 >> 3) * 66;
        const int ib = int(k32 & 7);
        const uint8_t* aux8 = blk + 2 + 8 * ib;
        const uint32_t aux1 = ldg32u(aux8 + 4);
        const float d = ldf16(blk);
        const int a = int(aux1 >> 28);
        o.A = d * (0.5f + float(a)) * 0.25f;
#pragma unroll
        for (int lc = 0; lc < 2; ++lc) {
            const int l = 2 * half + lc;
            const uint32_t signs = __ldg(&cu::d_ksigns_iq2xs[(aux1 >> (7 * l)) & 127]);
            const uint2 g = __ldg(reinterpret_cast<const uint2*>(
                &cu::d_iq2xxs_grid[aux8[l]]));
            o.qw[2 * lc + 0] = apply_signs4(g.x, expand_signs4(signs & 0xF));
            o.qw[2 * lc + 1] = apply_signs4(g.y, expand_signs4(signs >> 4));
        }
    } else if constexpr (QT == T_IQ2_XS) {
        const uint8_t* blk = row + (k32 >> 3) * 74;
        const int ib = int(k32 & 7);
        const uint8_t* qs = blk + 2;
        const uint8_t sc = blk[66 + ib];
        const int n0 = int(sc & 15), n1 = int(sc >> 4);
        const int nh = half ? n1 : n0;
        const float d = ldf16(blk);
        if (iq2_single) {
            const int mx = n0 > n1 ? n0 : n1;
            const float scale_f = 127.0f / (43.0f * float(1 + 2 * mx));
            const float s_half = float(1 + 2 * nh) * scale_f;
            const int v8 = __float2int_rn(8.0f * s_half);
            const int v25 = __float2int_rn(25.0f * s_half);
            const int v43 = __float2int_rn(43.0f * s_half);
            const uint32_t rep_v8 = 0x01010101u * uint32_t(v8);
            const uint32_t d1 = uint32_t(v25 - v8);
            const uint32_t d2 = uint32_t(v43 - v25);
            o.A = (d * 0.125f) / scale_f;
#pragma unroll
            for (int lc = 0; lc < 2; ++lc) {
                const int l = 2 * half + lc;
                const uint16_t q16 = ldg16(qs + 2 * (4 * ib + l));
                const uint32_t signs =
                    __ldg(&cu::d_ksigns_iq2xs[q16 >> 9]);
                const uint2 g = __ldg(reinterpret_cast<const uint2*>(
                    &cu::d_iq2xs_grid[int(q16 & 511)]));
                o.qw[2 * lc + 0] =
                    iq2_map_word(g.x, rep_v8, d1, d2, signs & 0xF);
                o.qw[2 * lc + 1] =
                    iq2_map_word(g.y, rep_v8, d1, d2, signs >> 4);
            }
        } else {
            float A2tmp = 0.f;
#pragma unroll
            for (int lc = 0; lc < 2; ++lc) {
                float A16tmp = 0.f;
                decode_iq2_exact_8<QT>(row, k32, half, lc, o.qw[2 * lc + 0],
                                       o.qw[2 * lc + 1], o.qw2[2 * lc + 0],
                                       o.qw2[2 * lc + 1], A16tmp, A2tmp);
                o.A = A16tmp;
                o.A2 = A2tmp;
            }
        }
    } else if constexpr (QT == T_IQ2_S) {
        const uint8_t* blk = row + (k32 >> 3) * 82;
        const int ib = int(k32 & 7);
        const uint8_t sc = blk[74 + ib];
        const int n0 = int(sc & 15), n1 = int(sc >> 4);
        const int nh = half ? n1 : n0;
        const uint8_t qhb = blk[66 + ib];
        const float d = ldf16(blk);
        if (iq2_single) {
            const int mx = n0 > n1 ? n0 : n1;
            const float scale_f = 127.0f / (43.0f * float(1 + 2 * mx));
            const float s_half = float(1 + 2 * nh) * scale_f;
            const int v8 = __float2int_rn(8.0f * s_half);
            const int v25 = __float2int_rn(25.0f * s_half);
            const int v43 = __float2int_rn(43.0f * s_half);
            const uint32_t rep_v8 = 0x01010101u * uint32_t(v8);
            const uint32_t d1 = uint32_t(v25 - v8);
            const uint32_t d2 = uint32_t(v43 - v25);
            o.A = (d * 0.125f) / scale_f;
#pragma unroll
            for (int lc = 0; lc < 2; ++lc) {
                const int l = 2 * half + lc;
                const int idx = int(blk[2 + 4 * ib + l]) |
                                ((int(qhb) << (8 - 2 * l)) & 0x300);
                const uint32_t sgn = blk[34 + 4 * ib + l];
                const uint2 g = __ldg(reinterpret_cast<const uint2*>(
                    &cu::d_iq2s_grid[idx]));
                o.qw[2 * lc + 0] =
                    iq2_map_word(g.x, rep_v8, d1, d2, sgn & 0xF);
                o.qw[2 * lc + 1] =
                    iq2_map_word(g.y, rep_v8, d1, d2, sgn >> 4);
            }
        } else {
            float A2tmp = 0.f;
#pragma unroll
            for (int lc = 0; lc < 2; ++lc) {
                float A16tmp = 0.f;
                decode_iq2_exact_8<QT>(row, k32, half, lc, o.qw[2 * lc + 0],
                                       o.qw[2 * lc + 1], o.qw2[2 * lc + 0],
                                       o.qw2[2 * lc + 1], A16tmp, A2tmp);
                o.A = A16tmp;
                o.A2 = A2tmp;
            }
        }
    } else if constexpr (QT == T_IQ3_XXS) {
        const uint8_t* blk = row + (k32 >> 3) * 98;
        const int ib = int(k32 & 7);
        const uint8_t* qs = blk + 2 + 8 * ib;
        const uint32_t aux = ldg32u(blk + 66 + 4 * ib);
        const float d = ldf16(blk);
        const int a = int(aux >> 28);
        o.A = d * (0.5f + float(a)) * 0.5f;
#pragma unroll
        for (int lc = 0; lc < 2; ++lc) {
            const int l = 2 * half + lc;
            const uint16_t q01 = ldg16(qs + 2 * l);
            const uint32_t signs =
                __ldg(&cu::d_ksigns_iq2xs[(aux >> (7 * l)) & 127]);
            const uint32_t g1 = __ldg(&cu::d_iq3xxs_grid[q01 & 0xFF]);
            const uint32_t g2 = __ldg(&cu::d_iq3xxs_grid[q01 >> 8]);
            o.qw[2 * lc + 0] = apply_signs4(g1, expand_signs4(signs & 0xF));
            o.qw[2 * lc + 1] = apply_signs4(g2, expand_signs4(signs >> 4));
        }
    } else if constexpr (QT == T_IQ3_S) {
        const uint8_t* blk = row + (k32 >> 3) * 110;
        const int ib = int(k32 & 7);
        const uint8_t sc = blk[106 + (ib >> 1)];
        const int sel = (ib & 1) ? int(sc >> 4) : int(sc & 15);
        const float d = ldf16(blk);
        o.A = d * float(1 + 2 * sel);
        const uint32_t qhval = blk[66 + ib];
#pragma unroll
        for (int lc = 0; lc < 2; ++lc) {
            const int l = 2 * half + lc;
            const int c = 4 * ib + l;
            const uint16_t q01 = ldg16(blk + 2 + 2 * c);
            const uint32_t sgn = blk[74 + c];
            const int idx1 = int(q01 & 0xFF) |
                             int((qhval << (8 - 2 * l)) & 256u);
            const int idx2 = int(q01 >> 8) |
                             int((qhval << (7 - 2 * l)) & 256u);
            const uint32_t g1 = __ldg(&cu::d_iq3s_grid[idx1]);
            const uint32_t g2 = __ldg(&cu::d_iq3s_grid[idx2]);
            o.qw[2 * lc + 0] = apply_signs4(g1, expand_signs4(sgn & 0xF));
            o.qw[2 * lc + 1] = apply_signs4(g2, expand_signs4(sgn >> 4));
        }
    } else if constexpr (QT == T_IQ4_XS) {
        const uint8_t* blk = row + (k32 >> 3) * 136;
        const int ib = int(k32 & 7);
        const float d = ldf16(blk);
        const uint16_t sh = ldg16(blk + 2);
        const uint8_t sl = blk[4 + (ib >> 1)];
        const int ls = int((sl >> (4 * (ib & 1))) & 0xf) |
                       (int((sh >> (2 * ib)) & 3) << 4);
        o.A = d * float(ls - 32);
        const uint8_t* q = blk + 8 + ib * 16;
        const uint32_t shift = half ? 4u : 0u;
        const uint64_t w0 = ldg64a(q);
        const uint64_t w1 = ldg64a(q + 8);
        const uint32_t ww[4] = {uint32_t(w0), uint32_t(w0 >> 32), uint32_t(w1),
                                uint32_t(w1 >> 32)};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t r = (ww[i] >> shift) & 0x0F0F0F0Fu;
            o.qw[i] = lut4_iq4(r);
        }
    } else if constexpr (QT == T_IQ1_S) {
        const uint8_t* blk = row + (k32 >> 3) * 50;
        const int ib = int(k32 & 7);
        const float d = ldf16(blk);
        const uint16_t q = ldg16(blk + 34 + 2 * ib);
        const float dl = d * float(2 * int((q >> 12) & 7) + 1);
        const float delta = (q & 0x8000u) ? -0.125f : 0.125f;
        o.A = dl;
        const float b = -dl * delta;
        o.B[0] = b;
        o.B[1] = b;
#pragma unroll
        for (int lc = 0; lc < 2; ++lc) {
            const int l = 2 * half + lc;
            const int idx = int(blk[2 + 4 * ib + l]) |
                            (int((q >> (3 * l)) & 7) << 8);
            const uint64_t g = __ldg(&cu::d_iq1s_grid[idx]);
            o.qw[2 * lc + 0] = uint32_t(g);
            o.qw[2 * lc + 1] = uint32_t(g >> 32);
        }
    } else if constexpr (QT == T_IQ1_M) {
        const uint8_t* blk = row + (k32 >> 3) * 56;
        const int ib = int(k32 & 7);
        const uint16_t s0 = ldg16(blk + 48), s1 = ldg16(blk + 50),
                       s2 = ldg16(blk + 52), s3 = ldg16(blk + 54);
        const uint16_t scale_u16 = uint16_t((s0 >> 12) | ((s1 >> 8) & 0x00f0) |
                                            ((s2 >> 4) & 0x0f00) |
                                            (s3 & 0xf000));
        const float d = __half2float(__ushort_as_half(scale_u16));
        const uint16_t sl = ldg16(blk + 48 + 2 * (ib >> 1));
        const int sb = 6 * (ib & 1);
        const int m1 = 2 * int((sl >> (sb + 0)) & 7) + 1;
        const int m2 = 2 * int((sl >> (sb + 3)) & 7) + 1;
        const int m = half ? m2 : m1;
        o.A = d;
        const float dm = d * float(m);
        const uint8_t hv = blk[32 + 2 * ib + half];
#pragma unroll
        for (int lc = 0; lc < 2; ++lc) {
            const int l = 2 * half + lc;
            const int hi_shift = (l & 1) ? 4 : 8;
            const int idx = int(blk[4 * ib + l]) |
                            ((int(hv) << hi_shift) & 0x700);
            const bool neg = (l & 1) ? ((hv & 0x80) != 0) : ((hv & 0x08) != 0);
            const float delta = neg ? -0.125f : 0.125f;
            o.B[lc] = -dm * delta;
            const uint64_t g = __ldg(&cu::d_iq1s_grid[idx]);
            const uint32_t g0 = uint32_t(g);
            const uint32_t g1 = uint32_t(g >> 32);
            const uint32_t p0 = (g0 & 0x01010101u) * uint32_t(m);
            const uint32_t p1 = (g1 & 0x01010101u) * uint32_t(m);
            const uint32_t n0 = (g0 & 0x80808080u) >> 7;
            const uint32_t n1 = (g1 & 0x80808080u) >> 7;
            o.qw[2 * lc + 0] = apply_signs4(p0, n0);
            o.qw[2 * lc + 1] = apply_signs4(p1, n1);
        }
    } else if constexpr (QT == T_Q2_0 || QT == T_F32 || QT == T_F16 || QT == T_BF16) {
        // Handled above / dense types are not s8-body weights.
    }
}

// Full 32-element group wrapper (Stage 0 contract).
template <int QT>
__device__ __forceinline__ void decode_s8_32(const uint8_t* __restrict__ row,
                                             int64_t k32, bool iq2_single,
                                             Piece32& o) {
    Piece16 lo, hi;
    decode_piece16<QT>(row, k32, 0, iq2_single, lo);
    decode_piece16<QT>(row, k32, 1, iq2_single, hi);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        o.qw[i] = lo.qw[i];
        o.qw[4 + i] = hi.qw[i];
        o.qw2[i] = lo.qw2[i];
        o.qw2[4 + i] = hi.qw2[i];
    }
    o.A = lo.A;
    o.A2 = lo.A2;
    o.B[0] = lo.B[0];
    o.B[1] = lo.B[1];
    o.B[2] = hi.B[0];
    o.B[3] = hi.B[1];
    o.ovf = (lo.ovf & 0xFFFFu) | (hi.ovf << 16);
}

// Reconstruct 16 floats from a Piece16 (used by the Stage 0 exactness test).
template <int QT>
__device__ __forceinline__ void reconstruct16(const Piece16& p, float* out,
                                              bool iq2_single = false) {
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint32_t b = (p.qw[j >> 2] >> (8 * (j & 3))) & 0xFFu;
        const int8_t q = int8_t(uint8_t(b));
        float v = p.A * float(q);
        if constexpr (Trait<QT>::kNB > 0) v -= p.B[j >> 3];
        if constexpr (Trait<QT>::kOvf) {
            if (p.ovf & (1u << j)) v += p.A;
        }
        if constexpr (Trait<QT>::kIq2) {
            if (!iq2_single) {
                const uint32_t b2 = (p.qw2[j >> 2] >> (8 * (j & 3))) & 0xFFu;
                const int8_t q2 = int8_t(uint8_t(b2));
                v = p.A * float(q) + p.A2 * float(q2);
            }
        }
        out[j] = v;
    }
}

}  // namespace s8
}  // namespace mg
