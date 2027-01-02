#pragma once
// Split phase decoder: `load_raw16<QT,CB>` issues every global load needed to
// decode one 16-element piece (no dependent arithmetic), and
// `decode_raw16<QT>` performs the table lookups / arithmetic producing the
// identical Lane16 output as decode_lane16<QT, SMEMTAB, false>.  Splitting the
// two lets the GEMM kernel issue next-next-stage loads before the MMA phase
// and consume them after it, hiding HBM latency.
#include "mg/mg_fast_decode16.cuh"

namespace mg {
namespace fd {

template <int QT>
struct Raw16;

// ---------------- Q8_0 ----------------
template <>
struct Raw16<T_Q8_0> {
    uint16_t d;
    uint32_t q[4];
};
template <bool SMEMTAB, int CB>
__device__ __forceinline__ Raw16<T_Q8_0> lr_q80(const uint8_t* __restrict__ rp,
                                                    int lib, int dhalf) {
    const int ib = 2 * CB + lib;
    const uint8_t* blk = rp + ib * 34;
    Raw16<T_Q8_0> r;
    r.d = w16<false>(blk);
    const uint8_t* q = blk + 2 + dhalf * 16;
#pragma unroll
    for (int i = 0; i < 4; ++i) r.q[i] = w32u<false>(q + 4 * i);
    return r;
}
template <bool SMEMTAB, int CB>
__device__ __forceinline__ void dr_q80(const Raw16<T_Q8_0>& r, const uint8_t* stab,
                                             int lib, int dhalf, Lane16& o) {
    (void)stab; (void)lib; (void)dhalf;
    o.A = __half2float(__ushort_as_half(r.d));
    o.w = make_uint4(r.q[0], r.q[1], r.q[2], r.q[3]);
}

// ---------------- Q2_0 ----------------
template <>
struct Raw16<T_Q2_0> {
    uint16_t d;
    uint8_t b[4];
};
template <bool SMEMTAB, int CB>
__device__ __forceinline__ Raw16<T_Q2_0> lr_q20(const uint8_t* __restrict__ rp, int lib,
                                                    int dhalf) {
    const int ib = 2 * CB + lib;
    const uint8_t* blk = rp + (ib >> 1) * 18;
    Raw16<T_Q2_0> r;
    r.d = w16<false>(blk);
    const uint8_t* qs = blk + 2 + (ib & 1) * 8 + dhalf * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) r.b[i] = uint8_t(w8<false>(qs + i));
    return r;
}
template <bool SMEMTAB, int CB>
__device__ __forceinline__ void dr_q20(const Raw16<T_Q2_0>& r, const uint8_t* stab,
                                             int lib, int dhalf, Lane16& o) {
    (void)lib; (void)dhalf;
    o.A = __half2float(__ushort_as_half(r.d));
    o.w = make_uint4(tab32<SMEMTAB>(stab, s8::d_q2_0_pack, r.b[0]),
                     tab32<SMEMTAB>(stab, s8::d_q2_0_pack, r.b[1]),
                     tab32<SMEMTAB>(stab, s8::d_q2_0_pack, r.b[2]),
                     tab32<SMEMTAB>(stab, s8::d_q2_0_pack, r.b[3]));
}

// ---------------- Q2_K ----------------
template <>
struct Raw16<T_Q2_K> {
    uint32_t dd;
    uint8_t sc;
    uint32_t q[4];
};
template <bool SMEMTAB, int CB>
__device__ __forceinline__ Raw16<T_Q2_K> lr_q2k(const uint8_t* __restrict__ rp, int lib,
                                                    int dhalf) {
    const int ib = 2 * CB + lib;
    const int n128 = ib >> 2, j = ib & 3;
    const uint8_t* blk = rp;
    Raw16<T_Q2_K> r;
    r.sc = uint8_t(w8<false>(blk + (n128 * 8 + j * 2 + dhalf)));
    r.dd = w32a<false>(blk + 80);
    const uint8_t* q = blk + 16 + n128 * 32 + dhalf * 16;
#pragma unroll
    for (int i = 0; i < 4; ++i) r.q[i] = w32a<false>(q + 4 * i);
    return r;
}
template <bool SMEMTAB, int CB>
__device__ __forceinline__ void dr_q2k(const Raw16<T_Q2_K>& r, const uint8_t* stab,
                                             int lib, int dhalf, Lane16& o) {
    (void)stab; (void)dhalf;
    const int ib = 2 * CB + lib;
    const int j = ib & 3;
    const float d = __half2float(__ushort_as_half(uint16_t(r.dd)));
    const float dmin = __half2float(__ushort_as_half(uint16_t(r.dd >> 16)));
    o.A = d;
    const float b = dmin * float(r.sc >> 4);
    o.B0 = b;
    o.B1 = b;
    const uint32_t dl = uint32_t(r.sc & 15);
    const uint32_t shift = 2u * uint32_t(j);
    uint32_t ws[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        ws[i] = ((r.q[i] >> shift) & 0x03030303u) * dl;
    o.w = make_uint4(ws[0], ws[1], ws[2], ws[3]);
}

// ---------------- Q3_K ----------------
template <>
struct Raw16<T_Q3_K> {
    uint32_t aw[4];   // aligned: words at +96,+100,+104 (idx 0..2); unaligned: +94,+98,+102,+106
    uint32_t qr[5];
    uint32_t hr[5];
    uint16_t dall;
    uint32_t aligned;
};
template <bool SMEMTAB, int CB>
__device__ __forceinline__ Raw16<T_Q3_K> lr_q3k(const uint8_t* __restrict__ rp, int lib,
                                                    int dhalf) {
    const int ib = 2 * CB + lib;
    const int n128 = ib >> 2;
    const uint8_t* blk = rp;
    Raw16<T_Q3_K> r;
    const bool al = (reinterpret_cast<uintptr_t>(blk) & 2u) == 0u;
    r.aligned = al ? 1u : 0u;
    const uint8_t* q = blk + 32 + n128 * 32 + dhalf * 16;
    const uint8_t* hm = blk + dhalf * 16;
    if (al) {
        r.aw[0] = w32a<false>(blk + 96);
        r.aw[1] = w32a<false>(blk + 100);
        r.aw[2] = w32a<false>(blk + 104);
        r.aw[3] = 0u;
        r.dall = w16<false>(blk + 108);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            r.qr[i] = w32a<false>(q + 4 * i);
            r.hr[i] = w32a<false>(hm + 4 * i);
        }
        r.qr[4] = 0u;
        r.hr[4] = 0u;
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) r.aw[i] = w32a<false>(blk + 94 + 4 * i);
        r.dall = uint16_t(r.aw[3] >> 16);
#pragma unroll
        for (int i = 0; i < 5; ++i) {
            r.qr[i] = w32a<false>(q + 4 * i - 2);
            r.hr[i] = w32a<false>(hm + 4 * i - 2);
        }
    }
    return r;
}
template <bool SMEMTAB, int CB>
__device__ __forceinline__ void dr_q3k(const Raw16<T_Q3_K>& r, const uint8_t* stab,
                                             int lib, int dhalf, Lane16& o) {
    (void)stab; (void)dhalf;
    const int ib = 2 * CB + lib;
    const int sc_i = ib * 2 + dhalf;
    const uint32_t q_shift = 2u * uint32_t(ib & 3);
    uint32_t a0, a1, tmp, qw[4], hw[4];
    float dall;
    if (r.aligned) {
        a0 = r.aw[0];
        a1 = r.aw[1];
        tmp = r.aw[2];
        dall = __half2float(__ushort_as_half(r.dall));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            qw[i] = r.qr[i];
            hw[i] = r.hr[i];
        }
    } else {
        a0 = __funnelshift_r(r.aw[0], r.aw[1], 16);
        a1 = __funnelshift_r(r.aw[1], r.aw[2], 16);
        tmp = __funnelshift_r(r.aw[2], r.aw[3], 16);
        dall = __half2float(__ushort_as_half(r.dall));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            qw[i] = __funnelshift_r(r.qr[i], r.qr[i + 1], 16);
            hw[i] = __funnelshift_r(r.hr[i], r.hr[i + 1], 16);
        }
    }
    const int sw = sc_i >> 2;
    const uint32_t base_w = (sw & 1) ? a1 : a0;
    const uint32_t nib_sh = (sw >> 1) ? 4u : 0u;
    const uint32_t wsel = ((base_w >> nib_sh) & 0x0f0f0f0fu) |
                          (((tmp >> (2u * uint32_t(sw))) & 0x03030303u) << 4);
    const int sbyte = int((wsel >> (8u * uint32_t(sc_i & 3))) & 0xFFu);
    const int s8scale = sbyte - 32;
    o.A = dall;
    const uint32_t m = uint32_t(s8scale < 0 ? -s8scale : s8scale);
    const bool neg = s8scale < 0;
    uint32_t outw[4];
    uint32_t ovf = 0;
    if (s8scale != -32) {
        const uint32_t bias =
            uint32_t(neg ? (128 + 4 * int(m)) : (128 - 4 * int(m))) * 0x01010101u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t q4 = (qw[i] >> q_shift) & 0x03030303u;
            const uint32_t t = ((hw[i] >> ib) & 0x01010101u) << 2;
            const uint32_t p = (q4 + t) * m;
            const uint32_t b = neg ? (bias - p) : (bias + p);
            outw[i] = b ^ 0x80808080u;
        }
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t q4 = (qw[i] >> q_shift) & 0x03030303u;
            const uint32_t t = ((hw[i] >> ib) & 0x01010101u) << 2;
            const uint32_t p = (q4 + t) * 32u;
            const uint32_t eq = __vcmpeq4(p, 0u);
            const uint32_t bb = __vsub4(0u, p);
            outw[i] = (bb | eq) ^ 0x80808080u;
            if (eq != 0u) {
                const uint32_t m0 = (eq >> 7) & 0x01010101u;
                const uint32_t c = ((m0 & 1u) >> 0) | ((m0 >> 7) & 2u) |
                                   ((m0 >> 14) & 4u) | ((m0 >> 21) & 8u);
                ovf |= c << (4 * i);
            }
        }
    }
    o.w = make_uint4(outw[0], outw[1], outw[2], outw[3]);
    o.ovf = ovf;
}

// ---------------- Q4_K ----------------
template <>
struct Raw16<T_Q4_K> {
    uint32_t dd;
    uint32_t w0, w1, w2;
    uint32_t q[4];
};
template <bool SMEMTAB, int CB>
__device__ __forceinline__ Raw16<T_Q4_K> lr_q4k(const uint8_t* __restrict__ rp, int lib,
                                                    int dhalf) {
    const int ib = 2 * CB + lib;
    const uint8_t* blk = rp;
    Raw16<T_Q4_K> r;
    r.dd = w32a<false>(blk);
    r.w0 = w32a<false>(blk + 4);
    r.w1 = w32a<false>(blk + 8);
    r.w2 = w32a<false>(blk + 12);
    const uint8_t* q = blk + 16 + (ib >> 1) * 32 + dhalf * 16;
#pragma unroll
    for (int i = 0; i < 4; ++i) r.q[i] = w32a<false>(q + 4 * i);
    return r;
}
template <bool SMEMTAB, int CB>
__device__ __forceinline__ void dr_q4k(const Raw16<T_Q4_K>& r, const uint8_t* stab,
                                             int lib, int dhalf, Lane16& o) {
    (void)stab; (void)dhalf;
    const int ib = 2 * CB + lib;
    const float d = __half2float(__ushort_as_half(uint16_t(r.dd)));
    const float dmin = __half2float(__ushort_as_half(uint16_t(r.dd >> 16)));
    // Bytes of the 12 scale bytes q[0..11] (q[k] = blk[4+k]) from w0..w2.
    auto byte_at = [&](int k) -> uint32_t {
        if (k < 4) return (r.w0 >> (8 * k)) & 0xFFu;
        if (k < 8) return (r.w1 >> (8 * (k - 4))) & 0xFFu;
        return (r.w2 >> (8 * (k - 8))) & 0xFFu;
    };
    uint32_t ds, m_;
    if (ib < 4) {
        ds = byte_at(ib) & 63u;
        m_ = byte_at(ib + 4) & 63u;
    } else {
        ds = (byte_at(ib + 4) & 0xFu) | ((byte_at(ib - 4) >> 6) << 4);
        m_ = (byte_at(ib + 4) >> 4) | ((byte_at(ib) >> 6) << 4);
    }
    o.A = d * float(ds);
    const float b = dmin * float(m_);
    o.B0 = b;
    o.B1 = b;
    const uint32_t shift = (ib & 1) ? 4u : 0u;
    uint32_t ws[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) ws[i] = (r.q[i] >> shift) & 0x0f0f0f0fu;
    o.w = make_uint4(ws[0], ws[1], ws[2], ws[3]);
}

// ---------------- IQ2_XXS ----------------
template <>
struct Raw16<T_IQ2_XXS> {
    uint16_t d;
    uint32_t aux1;
    uint8_t g[2];
};
template <bool SMEMTAB, int CB>
__device__ __forceinline__ Raw16<T_IQ2_XXS> lr_iq2xxs(const uint8_t* __restrict__ rp,
                                                       int lib, int dhalf) {
    const int ib = 2 * CB + lib;
    const uint8_t* blk = rp;
    const uint8_t* aux8 = blk + 2 + 8 * ib;
    Raw16<T_IQ2_XXS> r;
    r.aux1 = w32u<false>(aux8 + 4);
    r.d = w16<false>(blk);
#pragma unroll
    for (int lc = 0; lc < 2; ++lc) r.g[lc] = uint8_t(w8<false>(aux8 + 2 * dhalf + lc));
    return r;
}
template <bool SMEMTAB, int CB>
__device__ __forceinline__ void dr_iq2xxs(const Raw16<T_IQ2_XXS>& r, const uint8_t* stab,
                                             int lib, int dhalf, Lane16& o) {
    (void)lib;
    const float d = __half2float(__ushort_as_half(r.d));
    const int a = int(r.aux1 >> 28);
    o.A = d * (0.5f + float(a)) * 0.25f;
    uint32_t ws[4];
#pragma unroll
    for (int lc = 0; lc < 2; ++lc) {
        const int l = 2 * dhalf + lc;
        const uint32_t signs = tab8<SMEMTAB>(stab, cu::d_ksigns_iq2xs,
                                             int((r.aux1 >> (7 * l)) & 127), 256 * 8);
        const uint64_t g64 = tab64<SMEMTAB>(stab, cu::d_iq2xxs_grid, int(r.g[lc]));
        ws[2 * lc + 0] = s8::apply_signs4(uint32_t(g64), s8::expand_signs4(signs & 0xF));
        ws[2 * lc + 1] = s8::apply_signs4(uint32_t(g64 >> 32), s8::expand_signs4(signs >> 4));
    }
    o.w = make_uint4(ws[0], ws[1], ws[2], ws[3]);
}

// ---------------- IQ2_XS ----------------
template <>
struct Raw16<T_IQ2_XS> {
    uint16_t d;
    uint8_t sc;
    uint16_t q16[2];
};
template <bool SMEMTAB, int CB>
__device__ __forceinline__ Raw16<T_IQ2_XS> lr_iq2xs(const uint8_t* __restrict__ rp, int lib,
                                                      int dhalf) {
    const int ib = 2 * CB + lib;
    const uint8_t* blk = rp;
    const uint8_t* qs = blk + 2;
    Raw16<T_IQ2_XS> r;
    r.sc = uint8_t(w8<false>(blk + (66 + ib)));
    r.d = w16<false>(blk);
#pragma unroll
    for (int lc = 0; lc < 2; ++lc) {
        const int l = 2 * dhalf + lc;
        r.q16[lc] = w16<false>(qs + 2 * (4 * ib + l));
    }
    return r;
}
template <bool SMEMTAB, int CB>
__device__ __forceinline__ void dr_iq2xs(const Raw16<T_IQ2_XS>& r, const uint8_t* stab,
                                             int lib, int dhalf, Lane16& o) {
    (void)lib;
    const int nh = dhalf ? int(r.sc >> 4) : int(r.sc & 15);
    const float d = __half2float(__ushort_as_half(r.d));
    o.A = d * (0.5f + float(nh)) * 0.25f;
    uint32_t ws[4];
#pragma unroll
    for (int lc = 0; lc < 2; ++lc) {
        const uint16_t q16 = r.q16[lc];
        const uint32_t signs = tab8<SMEMTAB>(stab, cu::d_ksigns_iq2xs, int(q16 >> 9),
                                             512 * 8);
        const uint64_t g64 = tab64<SMEMTAB>(stab, cu::d_iq2xs_grid, int(q16 & 511));
        ws[2 * lc + 0] = s8::apply_signs4(uint32_t(g64), s8::expand_signs4(signs & 0xF));
        ws[2 * lc + 1] = s8::apply_signs4(uint32_t(g64 >> 32), s8::expand_signs4(signs >> 4));
    }
    o.w = make_uint4(ws[0], ws[1], ws[2], ws[3]);
}

// ---------------- IQ2_S ----------------
template <>
struct Raw16<T_IQ2_S> {
    uint16_t d;
    uint8_t sc, qhb;
    uint8_t qb[2];
    uint8_t sgn[2];
};
template <bool SMEMTAB, int CB>
__device__ __forceinline__ Raw16<T_IQ2_S> lr_iq2s(const uint8_t* __restrict__ rp, int lib,
                                                     int dhalf) {
    const int ib = 2 * CB + lib;
    const uint8_t* blk = rp;
    Raw16<T_IQ2_S> r;
    r.sc = uint8_t(w8<false>(blk + (74 + ib)));
    r.qhb = uint8_t(w8<false>(blk + (66 + ib)));
    r.d = w16<false>(blk);
#pragma unroll
    for (int lc = 0; lc < 2; ++lc) {
        const int l = 2 * dhalf + lc;
        r.qb[lc] = uint8_t(w8<false>(blk + (2 + 4 * ib + l)));
        r.sgn[lc] = uint8_t(w8<false>(blk + (34 + 4 * ib + l)));
    }
    return r;
}
template <bool SMEMTAB, int CB>
__device__ __forceinline__ void dr_iq2s(const Raw16<T_IQ2_S>& r, const uint8_t* stab,
                                             int lib, int dhalf, Lane16& o) {
    (void)lib;
    const int nh = dhalf ? int(r.sc >> 4) : int(r.sc & 15);
    const float d = __half2float(__ushort_as_half(r.d));
    o.A = d * (0.5f + float(nh)) * 0.25f;
    uint32_t ws[4];
#pragma unroll
    for (int lc = 0; lc < 2; ++lc) {
        const int l = 2 * dhalf + lc;
        const int idx = int(r.qb[lc]) | ((int(r.qhb) << (8 - 2 * l)) & 0x300);
        const uint64_t g64 = tab64<SMEMTAB>(stab, cu::d_iq2s_grid, idx);
        ws[2 * lc + 0] = s8::apply_signs4(uint32_t(g64), s8::expand_signs4(r.sgn[lc] & 0xF));
        ws[2 * lc + 1] =
            s8::apply_signs4(uint32_t(g64 >> 32), s8::expand_signs4(r.sgn[lc] >> 4));
    }
    o.w = make_uint4(ws[0], ws[1], ws[2], ws[3]);
}

// ---------------- IQ3_XXS ----------------
template <>
struct Raw16<T_IQ3_XXS> {
    uint16_t d;
    uint32_t aux;
    uint16_t q01[2];
};
template <bool SMEMTAB, int CB>
__device__ __forceinline__ Raw16<T_IQ3_XXS> lr_iq3xxs(const uint8_t* __restrict__ rp,
                                                       int lib, int dhalf) {
    const int ib = 2 * CB + lib;
    const uint8_t* blk = rp;
    const uint8_t* qs = blk + 2 + 8 * ib;
    Raw16<T_IQ3_XXS> r;
    r.aux = w32u<false>(blk + 66 + 4 * ib);
    r.d = w16<false>(blk);
#pragma unroll
    for (int lc = 0; lc < 2; ++lc) {
        const int l = 2 * dhalf + lc;
        r.q01[lc] = w16<false>(qs + 2 * l);
    }
    return r;
}
template <bool SMEMTAB, int CB>
__device__ __forceinline__ void dr_iq3xxs(const Raw16<T_IQ3_XXS>& r, const uint8_t* stab,
                                             int lib, int dhalf, Lane16& o) {
    (void)lib;
    const float d = __half2float(__ushort_as_half(r.d));
    const int a = int(r.aux >> 28);
    o.A = d * (0.5f + float(a)) * 0.5f;
    uint32_t ws[4];
#pragma unroll
    for (int lc = 0; lc < 2; ++lc) {
        const int l = 2 * dhalf + lc;
        const uint16_t q01 = r.q01[lc];
        const uint32_t signs = tab8<SMEMTAB>(stab, cu::d_ksigns_iq2xs,
                                             int((r.aux >> (7 * l)) & 127), 256 * 4);
        const uint32_t g1 = tab32<SMEMTAB>(stab, cu::d_iq3xxs_grid, int(q01 & 0xFF));
        const uint32_t g2 = tab32<SMEMTAB>(stab, cu::d_iq3xxs_grid, int(q01 >> 8));
        ws[2 * lc + 0] = s8::apply_signs4(g1, s8::expand_signs4(signs & 0xF));
        ws[2 * lc + 1] = s8::apply_signs4(g2, s8::expand_signs4(signs >> 4));
    }
    o.w = make_uint4(ws[0], ws[1], ws[2], ws[3]);
}

// ---------------- IQ3_S ----------------
template <>
struct Raw16<T_IQ3_S> {
    uint16_t d;
    uint8_t sc, qhval;
    uint16_t q01[2];
    uint8_t sgn[2];
};
template <bool SMEMTAB, int CB>
__device__ __forceinline__ Raw16<T_IQ3_S> lr_iq3s(const uint8_t* __restrict__ rp, int lib,
                                                     int dhalf) {
    const int ib = 2 * CB + lib;
    const uint8_t* blk = rp;
    Raw16<T_IQ3_S> r;
    r.sc = uint8_t(w8<false>(blk + (106 + (ib >> 1))));
    r.d = w16<false>(blk);
    r.qhval = uint8_t(w8<false>(blk + (66 + ib)));
#pragma unroll
    for (int lc = 0; lc < 2; ++lc) {
        const int l = 2 * dhalf + lc;
        const int c = 4 * ib + l;
        r.q01[lc] = w16<false>(blk + 2 + 2 * c);
        r.sgn[lc] = uint8_t(w8<false>(blk + (74 + c)));
    }
    return r;
}
template <bool SMEMTAB, int CB>
__device__ __forceinline__ void dr_iq3s(const Raw16<T_IQ3_S>& r, const uint8_t* stab,
                                             int lib, int dhalf, Lane16& o) {
    const int ib = 2 * CB + lib;
    const int sel = (ib & 1) ? int(r.sc >> 4) : int(r.sc & 15);
    const float d = __half2float(__ushort_as_half(r.d));
    o.A = d * float(1 + 2 * sel);
    uint32_t ws[4];
#pragma unroll
    for (int lc = 0; lc < 2; ++lc) {
        const int l = 2 * dhalf + lc;
        const uint16_t q01 = r.q01[lc];
        const uint32_t sgn = r.sgn[lc];
        const int idx1 = int(q01 & 0xFF) | int((uint32_t(r.qhval) << (8 - 2 * l)) & 256u);
        const int idx2 = int(q01 >> 8) | int((uint32_t(r.qhval) << (7 - 2 * l)) & 256u);
        const uint32_t g1 = tab32<SMEMTAB>(stab, cu::d_iq3s_grid, idx1);
        const uint32_t g2 = tab32<SMEMTAB>(stab, cu::d_iq3s_grid, idx2);
        ws[2 * lc + 0] = s8::apply_signs4(g1, s8::expand_signs4(sgn & 0xF));
        ws[2 * lc + 1] = s8::apply_signs4(g2, s8::expand_signs4(sgn >> 4));
    }
    o.w = make_uint4(ws[0], ws[1], ws[2], ws[3]);
}

// ---------------- IQ4_XS ----------------
template <>
struct Raw16<T_IQ4_XS> {
    uint16_t d, sh;
    uint8_t sl;
    uint32_t q[4];
};
template <bool SMEMTAB, int CB>
__device__ __forceinline__ Raw16<T_IQ4_XS> lr_iq4xs(const uint8_t* __restrict__ rp, int lib,
                                                      int dhalf) {
    const int ib = 2 * CB + lib;
    const uint8_t* blk = rp;
    Raw16<T_IQ4_XS> r;
    r.d = w16<false>(blk);
    r.sh = w16<false>(blk + 2);
    r.sl = uint8_t(w8<false>(blk + (4 + (ib >> 1))));
    const uint8_t* q = blk + 8 + ib * 16;
    const uint64_t w0 = w64a<false>(q);
    const uint64_t w1 = w64a<false>(q + 8);
    r.q[0] = uint32_t(w0);
    r.q[1] = uint32_t(w0 >> 32);
    r.q[2] = uint32_t(w1);
    r.q[3] = uint32_t(w1 >> 32);
    return r;
}
template <bool SMEMTAB, int CB>
__device__ __forceinline__ void dr_iq4xs(const Raw16<T_IQ4_XS>& r, const uint8_t* stab,
                                             int lib, int dhalf, Lane16& o) {
    const int ib = 2 * CB + lib;
    const float d = __half2float(__ushort_as_half(r.d));
    const int ls = int((r.sl >> (4 * (ib & 1))) & 0xf) |
                   (int((r.sh >> (2 * ib)) & 3) << 4);
    o.A = d * float(ls - 32);
    const uint32_t shift = dhalf ? 4u : 0u;
    uint32_t ws[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) ws[i] = s8::lut4_iq4((r.q[i] >> shift) & 0x0F0F0F0Fu);
    o.w = make_uint4(ws[0], ws[1], ws[2], ws[3]);
}

// ---------------- IQ1_S ----------------
template <>
struct Raw16<T_IQ1_S> {
    uint16_t d, q;
    uint8_t b[2];
};
template <bool SMEMTAB, int CB>
__device__ __forceinline__ Raw16<T_IQ1_S> lr_iq1s(const uint8_t* __restrict__ rp, int lib,
                                                     int dhalf) {
    const int ib = 2 * CB + lib;
    const uint8_t* blk = rp;
    Raw16<T_IQ1_S> r;
    r.d = w16<false>(blk);
    r.q = w16<false>(blk + 34 + 2 * ib);
#pragma unroll
    for (int lc = 0; lc < 2; ++lc) {
        const int l = 2 * dhalf + lc;
        r.b[lc] = uint8_t(w8<false>(blk + (2 + 4 * ib + l)));
    }
    return r;
}
template <bool SMEMTAB, int CB>
__device__ __forceinline__ void dr_iq1s(const Raw16<T_IQ1_S>& r, const uint8_t* stab,
                                             int lib, int dhalf, Lane16& o) {
    (void)lib;
    const float d = __half2float(__ushort_as_half(r.d));
    const uint16_t q = r.q;
    const float dl = d * float(2 * int((q >> 12) & 7) + 1);
    const float delta = (q & 0x8000u) ? -0.125f : 0.125f;
    o.A = dl;
    const float b = -dl * delta;
    o.B0 = b;
    o.B1 = b;
    uint32_t ws[4];
#pragma unroll
    for (int lc = 0; lc < 2; ++lc) {
        const int l = 2 * dhalf + lc;
        const int idx = int(r.b[lc]) | (int((q >> (3 * l)) & 7) << 8);
        const uint64_t g = tab64<SMEMTAB>(stab, cu::d_iq1s_grid, idx);
        ws[2 * lc + 0] = uint32_t(g);
        ws[2 * lc + 1] = uint32_t(g >> 32);
    }
    o.w = make_uint4(ws[0], ws[1], ws[2], ws[3]);
}

// ---------------- IQ1_M ----------------
template <>
struct Raw16<T_IQ1_M> {
    uint32_t lo, hi;
    uint8_t b[2];
    uint8_t hv;
};
template <bool SMEMTAB, int CB>
__device__ __forceinline__ Raw16<T_IQ1_M> lr_iq1m(const uint8_t* __restrict__ rp, int lib,
                                                     int dhalf) {
    const int ib = 2 * CB + lib;
    const uint8_t* blk = rp;
    Raw16<T_IQ1_M> r;
    r.lo = w32a<false>(blk + 48);
    r.hi = w32a<false>(blk + 52);
    r.hv = uint8_t(w8<false>(blk + (32 + 2 * ib + dhalf)));
#pragma unroll
    for (int lc = 0; lc < 2; ++lc) {
        const int l = 2 * dhalf + lc;
        r.b[lc] = uint8_t(w8<false>(blk + (4 * ib + l)));
    }
    return r;
}
template <bool SMEMTAB, int CB>
__device__ __forceinline__ void dr_iq1m(const Raw16<T_IQ1_M>& r, const uint8_t* stab,
                                             int lib, int dhalf, Lane16& o) {
    const int ib = 2 * CB + lib;
    const uint32_t lo = r.lo, hi = r.hi;
    const uint32_t scale_u16 = ((lo >> 12) & 0x000Fu) | ((lo >> 24) & 0x00F0u) |
                               ((hi >> 4) & 0x0F00u) | ((hi >> 16) & 0xF000u);
    const float d = __half2float(__ushort_as_half(uint16_t(scale_u16)));
    const uint32_t slw = ((ib & 4) ? hi : lo) >> (((ib >> 1) & 1) << 4);
    const int sb = 6 * (ib & 1);
    const int m1 = 2 * int((slw >> (sb + 0)) & 7) + 1;
    const int m2 = 2 * int((slw >> (sb + 3)) & 7) + 1;
    const int m = dhalf ? m2 : m1;
    o.A = d;
    const float dm = d * float(m);
    const uint8_t hv = r.hv;
    uint32_t ws[4];
#pragma unroll
    for (int lc = 0; lc < 2; ++lc) {
        const int l = 2 * dhalf + lc;
        const int hi_shift = (l & 1) ? 4 : 8;
        const int idx = int(r.b[lc]) | ((int(hv) << hi_shift) & 0x700);
        const bool neg = (l & 1) ? ((hv & 0x80) != 0) : ((hv & 0x08) != 0);
        const float delta = neg ? -0.125f : 0.125f;
        if (lc == 0) o.B0 = -dm * delta;
        else o.B1 = -dm * delta;
        const uint64_t g = tab64<SMEMTAB>(stab, cu::d_iq1s_grid, idx);
        const uint32_t g0 = uint32_t(g);
        const uint32_t g1 = uint32_t(g >> 32);
        const uint32_t p0 = (g0 & 0x01010101u) * uint32_t(m);
        const uint32_t p1 = (g1 & 0x01010101u) * uint32_t(m);
        const uint32_t n0 = (g0 & 0x80808080u) >> 7;
        const uint32_t n1 = (g1 & 0x80808080u) >> 7;
        ws[2 * lc + 0] = s8::apply_signs4(p0, n0);
        ws[2 * lc + 1] = s8::apply_signs4(p1, n1);
    }
    o.w = make_uint4(ws[0], ws[1], ws[2], ws[3]);
}

template <int QT, bool SMEMTAB, int CB>
__device__ __forceinline__ Raw16<QT> load_raw16(const uint8_t* __restrict__ rp, int lib,
                                                int dhalf) {
    if constexpr (QT == T_Q8_0) return lr_q80<SMEMTAB, CB>(rp, lib, dhalf);
    if constexpr (QT == T_Q2_0) return lr_q20<SMEMTAB, CB>(rp, lib, dhalf);
    if constexpr (QT == T_Q2_K) return lr_q2k<SMEMTAB, CB>(rp, lib, dhalf);
    if constexpr (QT == T_Q3_K) return lr_q3k<SMEMTAB, CB>(rp, lib, dhalf);
    if constexpr (QT == T_Q4_K) return lr_q4k<SMEMTAB, CB>(rp, lib, dhalf);
    if constexpr (QT == T_IQ2_XXS) return lr_iq2xxs<SMEMTAB, CB>(rp, lib, dhalf);
    if constexpr (QT == T_IQ2_XS) return lr_iq2xs<SMEMTAB, CB>(rp, lib, dhalf);
    if constexpr (QT == T_IQ2_S) return lr_iq2s<SMEMTAB, CB>(rp, lib, dhalf);
    if constexpr (QT == T_IQ3_XXS) return lr_iq3xxs<SMEMTAB, CB>(rp, lib, dhalf);
    if constexpr (QT == T_IQ3_S) return lr_iq3s<SMEMTAB, CB>(rp, lib, dhalf);
    if constexpr (QT == T_IQ4_XS) return lr_iq4xs<SMEMTAB, CB>(rp, lib, dhalf);
    if constexpr (QT == T_IQ1_S) return lr_iq1s<SMEMTAB, CB>(rp, lib, dhalf);
    if constexpr (QT == T_IQ1_M) return lr_iq1m<SMEMTAB, CB>(rp, lib, dhalf);
    return Raw16<QT>{};
}
template <int QT, bool SMEMTAB, int CB>
__device__ __forceinline__ void decode_raw16(const Raw16<QT>& r, const uint8_t* stab, int lib,
                                             int dhalf, Lane16& o) {
    if constexpr (QT == T_Q8_0) dr_q80<SMEMTAB, CB>(r, stab, lib, dhalf, o);
    if constexpr (QT == T_Q2_0) dr_q20<SMEMTAB, CB>(r, stab, lib, dhalf, o);
    if constexpr (QT == T_Q2_K) dr_q2k<SMEMTAB, CB>(r, stab, lib, dhalf, o);
    if constexpr (QT == T_Q3_K) dr_q3k<SMEMTAB, CB>(r, stab, lib, dhalf, o);
    if constexpr (QT == T_Q4_K) dr_q4k<SMEMTAB, CB>(r, stab, lib, dhalf, o);
    if constexpr (QT == T_IQ2_XXS) dr_iq2xxs<SMEMTAB, CB>(r, stab, lib, dhalf, o);
    if constexpr (QT == T_IQ2_XS) dr_iq2xs<SMEMTAB, CB>(r, stab, lib, dhalf, o);
    if constexpr (QT == T_IQ2_S) dr_iq2s<SMEMTAB, CB>(r, stab, lib, dhalf, o);
    if constexpr (QT == T_IQ3_XXS) dr_iq3xxs<SMEMTAB, CB>(r, stab, lib, dhalf, o);
    if constexpr (QT == T_IQ3_S) dr_iq3s<SMEMTAB, CB>(r, stab, lib, dhalf, o);
    if constexpr (QT == T_IQ4_XS) dr_iq4xs<SMEMTAB, CB>(r, stab, lib, dhalf, o);
    if constexpr (QT == T_IQ1_S) dr_iq1s<SMEMTAB, CB>(r, stab, lib, dhalf, o);
    if constexpr (QT == T_IQ1_M) dr_iq1m<SMEMTAB, CB>(r, stab, lib, dhalf, o);
}

}  // namespace fd
}  // namespace mg
