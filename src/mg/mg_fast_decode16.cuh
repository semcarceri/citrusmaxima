#pragma once
// M2B lane-16 fast decoders: each lane decodes a 16-element piece (half of a
// k32 group) = both 8-element slots, sharing d/scale/offset metadata. Matches
// the exact mg_s8_quant Piece16 arithmetic (A*qw - B[j/8], +A2*qw2 for the
// exact IQ2 split, +A on Q3_K ovf bits). Used by the M=1 gemv16 kernel.
#include "mg/mg_config.h"
#include "mg/mg_quant.cuh"
#include "mg/mg_s8_quant.cuh"
#include "mg/mg_fast_decode.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace mg {
namespace fd {

struct Lane16 {
    uint4 w;      // 16 int8 weight codes, element j in byte j
    float A;
    float A2;
    float B0, B1;
    uint32_t ovf;  // 16-bit Q3_K +128 overflow flags
};

// Fast per-lane 16-element decode for all quantized types. `row_c` points at
// the 256-element chunk base of the row; `ib` is the k32 group (0..7), `half`
// selects elements 0..15 (0) or 16..31 (1) of that group.
template <int QT, bool SMEMTAB, bool CS>
__device__ __forceinline__ void decode_lane16(const uint8_t* __restrict__ row_c,
                                              const uint8_t* stab, int ib, int half,
                                              Lane16& o) {
    o.A2 = 0.f;
    o.B0 = 0.f;
    o.B1 = 0.f;
    o.ovf = 0u;

    if constexpr (QT == T_Q8_0) {
        const uint8_t* blk = row_c + ib * 34;
        o.A = wf16<CS>(blk);
        const uint8_t* q = blk + 2 + half * 16;
        o.w = make_uint4(w32u<CS>(q), w32u<CS>(q + 4), w32u<CS>(q + 8), w32u<CS>(q + 12));
    } else if constexpr (QT == T_Q2_0) {
        const uint8_t* blk = row_c + (ib >> 1) * 18;
        o.A = wf16<CS>(blk);
        const uint8_t* qs = blk + 2 + (ib & 1) * 8 + half * 4;
        const uint32_t b0 = w8<CS>(qs), b1 = w8<CS>(qs + 1), b2 = w8<CS>(qs + 2),
                       b3 = w8<CS>(qs + 3);
        o.w = make_uint4(tab32<SMEMTAB>(stab, s8::d_q2_0_pack, b0),
                         tab32<SMEMTAB>(stab, s8::d_q2_0_pack, b1),
                         tab32<SMEMTAB>(stab, s8::d_q2_0_pack, b2),
                         tab32<SMEMTAB>(stab, s8::d_q2_0_pack, b3));
    } else if constexpr (QT == T_Q2_K) {
        const uint8_t* blk = row_c;
        const int n128 = ib >> 2;
        const int j = ib & 3;
        const uint8_t sc = w8<CS>(blk + (n128 * 8 + j * 2 + half));
        const uint32_t dd = w32a<CS>(blk + 80);
        const float d = __half2float(__ushort_as_half(uint16_t(dd)));
        const float dmin = __half2float(__ushort_as_half(uint16_t(dd >> 16)));
        o.A = d;
        const float b = dmin * float(sc >> 4);
        o.B0 = b;
        o.B1 = b;
        const uint32_t dl = uint32_t(sc & 15);
        const uint32_t shift = 2u * uint32_t(j);
        const uint8_t* q = blk + 16 + n128 * 32 + half * 16;
        uint32_t ws[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            ws[i] = ((w32a<CS>(q + 4 * i) >> shift) & 0x03030303u) * dl;
        o.w = make_uint4(ws[0], ws[1], ws[2], ws[3]);
    } else if constexpr (QT == T_Q3_K) {
        const uint8_t* blk = row_c;
        const int n128 = ib >> 2;
        const int sc_i = ib * 2 + half;
        const uint32_t q_shift = 2u * uint32_t(ib & 3);
        uint32_t a0, a1, tmp, qw[4], hw[4];
        float dall;
        if ((reinterpret_cast<uintptr_t>(blk) & 2u) == 0u) {
            a0 = w32a<CS>(blk + 96);
            a1 = w32a<CS>(blk + 100);
            tmp = w32a<CS>(blk + 104);
            const uint8_t* q = blk + 32 + n128 * 32 + half * 16;
            const uint8_t* hm = blk + half * 16;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                qw[i] = w32a<CS>(q + 4 * i);
                hw[i] = w32a<CS>(hm + 4 * i);
            }
            dall = wf16<CS>(blk + 108);
        } else {
            const uint32_t ha0 = w32a<CS>(blk + 94), ha1 = w32a<CS>(blk + 98),
                           ha2 = w32a<CS>(blk + 102), ha3 = w32a<CS>(blk + 106);
            a0 = __funnelshift_r(ha0, ha1, 16);
            a1 = __funnelshift_r(ha1, ha2, 16);
            tmp = __funnelshift_r(ha2, ha3, 16);
            dall = __half2float(__ushort_as_half(uint16_t(ha3 >> 16)));
            const uint8_t* q = blk + 32 + n128 * 32 + half * 16;
            const uint8_t* hm = blk + half * 16;
            // q/hm offsets are 16B-aligned relative to blk; blk is 2 mod 4
            uint32_t qa[5], hwa[5];
#pragma unroll
            for (int i = 0; i < 5; ++i) {
                qa[i] = w32a<CS>(q + 4 * i - 2);
                hwa[i] = w32a<CS>(hm + 4 * i - 2);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                qw[i] = __funnelshift_r(qa[i], qa[i + 1], 16);
                hw[i] = __funnelshift_r(hwa[i], hwa[i + 1], 16);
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
    } else if constexpr (QT == T_Q4_K) {
        const uint8_t* blk = row_c;
        const uint32_t dd = w32a<CS>(blk);
        const float d = __half2float(__ushort_as_half(uint16_t(dd)));
        const float dmin = __half2float(__ushort_as_half(uint16_t(dd >> 16)));
        uint32_t ds, m_;
        cu::scale_min_k4_dev(ib, blk + 4, ds, m_);
        o.A = d * float(ds);
        const float b = dmin * float(m_);
        o.B0 = b;
        o.B1 = b;
        const uint8_t* q = blk + 16 + (ib >> 1) * 32 + half * 16;
        const uint32_t shift = (ib & 1) ? 4u : 0u;
        uint32_t ws[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            ws[i] = (w32a<CS>(q + 4 * i) >> shift) & 0x0f0f0f0fu;
        o.w = make_uint4(ws[0], ws[1], ws[2], ws[3]);
    } else if constexpr (QT == T_IQ2_XXS) {
        const uint8_t* blk = row_c;
        const uint8_t* aux8 = blk + 2 + 8 * ib;
        const uint32_t aux1 = w32u<CS>(aux8 + 4);
        const float d = wf16<CS>(blk);
        const int a = int(aux1 >> 28);
        o.A = d * (0.5f + float(a)) * 0.25f;
        uint32_t ws[4];
#pragma unroll
        for (int lc = 0; lc < 2; ++lc) {
            const int l = 2 * half + lc;
            const uint32_t signs = tab8<SMEMTAB>(stab, cu::d_ksigns_iq2xs,
                                                 int((aux1 >> (7 * l)) & 127), 256 * 8);
            const uint64_t g64 = tab64<SMEMTAB>(stab, cu::d_iq2xxs_grid, w8<CS>(aux8 + l));
            ws[2 * lc + 0] =
                s8::apply_signs4(uint32_t(g64), s8::expand_signs4(signs & 0xF));
            ws[2 * lc + 1] =
                s8::apply_signs4(uint32_t(g64 >> 32), s8::expand_signs4(signs >> 4));
        }
        o.w = make_uint4(ws[0], ws[1], ws[2], ws[3]);
    } else if constexpr (QT == T_IQ2_XS) {
        const uint8_t* blk = row_c;
        const uint8_t* qs = blk + 2;
        const uint8_t sc = w8<CS>(blk + (66 + ib));
        const int nh = half ? int(sc >> 4) : int(sc & 15);
        const float d = wf16<CS>(blk);
        o.A = d * (0.5f + float(nh)) * 0.25f;
        uint32_t ws[4];
#pragma unroll
        for (int lc = 0; lc < 2; ++lc) {
            const int l = 2 * half + lc;
            const uint16_t q16 = w16<CS>(qs + 2 * (4 * ib + l));
            const uint32_t signs = tab8<SMEMTAB>(stab, cu::d_ksigns_iq2xs,
                                                 int(q16 >> 9), 512 * 8);
            const uint64_t g64 = tab64<SMEMTAB>(stab, cu::d_iq2xs_grid, int(q16 & 511));
            ws[2 * lc + 0] =
                s8::apply_signs4(uint32_t(g64), s8::expand_signs4(signs & 0xF));
            ws[2 * lc + 1] =
                s8::apply_signs4(uint32_t(g64 >> 32), s8::expand_signs4(signs >> 4));
        }
        o.w = make_uint4(ws[0], ws[1], ws[2], ws[3]);
    } else if constexpr (QT == T_IQ2_S) {
        const uint8_t* blk = row_c;
        const uint8_t sc = w8<CS>(blk + (74 + ib));
        const int nh = half ? int(sc >> 4) : int(sc & 15);
        const uint8_t qhb = w8<CS>(blk + (66 + ib));
        const float d = wf16<CS>(blk);
        o.A = d * (0.5f + float(nh)) * 0.25f;
        uint32_t ws[4];
#pragma unroll
        for (int lc = 0; lc < 2; ++lc) {
            const int l = 2 * half + lc;
            const int idx = int(w8<CS>(blk + (2 + 4 * ib + l))) |
                            ((int(qhb) << (8 - 2 * l)) & 0x300);
            const uint32_t sgn = w8<CS>(blk + (34 + 4 * ib + l));
            const uint64_t g64 = tab64<SMEMTAB>(stab, cu::d_iq2s_grid, idx);
            ws[2 * lc + 0] =
                s8::apply_signs4(uint32_t(g64), s8::expand_signs4(sgn & 0xF));
            ws[2 * lc + 1] =
                s8::apply_signs4(uint32_t(g64 >> 32), s8::expand_signs4(sgn >> 4));
        }
        o.w = make_uint4(ws[0], ws[1], ws[2], ws[3]);
    } else if constexpr (QT == T_IQ3_XXS) {
        const uint8_t* blk = row_c;
        const uint8_t* qs = blk + 2 + 8 * ib;
        const uint32_t aux = w32u<CS>(blk + 66 + 4 * ib);
        const float d = wf16<CS>(blk);
        const int a = int(aux >> 28);
        o.A = d * (0.5f + float(a)) * 0.5f;
        uint32_t ws[4];
#pragma unroll
        for (int lc = 0; lc < 2; ++lc) {
            const int l = 2 * half + lc;
            const uint16_t q01 = w16<CS>(qs + 2 * l);
            const uint32_t signs = tab8<SMEMTAB>(stab, cu::d_ksigns_iq2xs,
                                                 int((aux >> (7 * l)) & 127), 256 * 4);
            const uint32_t g1 = tab32<SMEMTAB>(stab, cu::d_iq3xxs_grid, int(q01 & 0xFF));
            const uint32_t g2 = tab32<SMEMTAB>(stab, cu::d_iq3xxs_grid, int(q01 >> 8));
            ws[2 * lc + 0] = s8::apply_signs4(g1, s8::expand_signs4(signs & 0xF));
            ws[2 * lc + 1] = s8::apply_signs4(g2, s8::expand_signs4(signs >> 4));
        }
        o.w = make_uint4(ws[0], ws[1], ws[2], ws[3]);
    } else if constexpr (QT == T_IQ3_S) {
        const uint8_t* blk = row_c;
        const uint8_t sc = w8<CS>(blk + (106 + (ib >> 1)));
        const int sel = (ib & 1) ? int(sc >> 4) : int(sc & 15);
        const float d = wf16<CS>(blk);
        o.A = d * float(1 + 2 * sel);
        const uint32_t qhval = w8<CS>(blk + (66 + ib));
        uint32_t ws[4];
#pragma unroll
        for (int lc = 0; lc < 2; ++lc) {
            const int l = 2 * half + lc;
            const int c = 4 * ib + l;
            const uint16_t q01 = w16<CS>(blk + 2 + 2 * c);
            const uint32_t sgn = w8<CS>(blk + (74 + c));
            const int idx1 = int(q01 & 0xFF) | int((qhval << (8 - 2 * l)) & 256u);
            const int idx2 = int(q01 >> 8) | int((qhval << (7 - 2 * l)) & 256u);
            const uint32_t g1 = tab32<SMEMTAB>(stab, cu::d_iq3s_grid, idx1);
            const uint32_t g2 = tab32<SMEMTAB>(stab, cu::d_iq3s_grid, idx2);
            ws[2 * lc + 0] = s8::apply_signs4(g1, s8::expand_signs4(sgn & 0xF));
            ws[2 * lc + 1] = s8::apply_signs4(g2, s8::expand_signs4(sgn >> 4));
        }
        o.w = make_uint4(ws[0], ws[1], ws[2], ws[3]);
    } else if constexpr (QT == T_IQ4_XS) {
        const uint8_t* blk = row_c;
        const float d = wf16<CS>(blk);
        const uint16_t sh = w16<CS>(blk + 2);
        const uint8_t sl = w8<CS>(blk + (4 + (ib >> 1)));
        const int ls = int((sl >> (4 * (ib & 1))) & 0xf) |
                       (int((sh >> (2 * ib)) & 3) << 4);
        o.A = d * float(ls - 32);
        const uint8_t* q = blk + 8 + ib * 16;
        const uint32_t shift = half ? 4u : 0u;
        const uint64_t w0 = w64a<CS>(q);
        const uint64_t w1 = w64a<CS>(q + 8);
        const uint32_t ww[4] = {uint32_t(w0), uint32_t(w0 >> 32), uint32_t(w1),
                                uint32_t(w1 >> 32)};
        uint32_t ws[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            ws[i] = s8::lut4_iq4((ww[i] >> shift) & 0x0F0F0F0Fu);
        o.w = make_uint4(ws[0], ws[1], ws[2], ws[3]);
    } else if constexpr (QT == T_IQ1_S) {
        const uint8_t* blk = row_c;
        const float d = wf16<CS>(blk);
        const uint16_t q = w16<CS>(blk + 34 + 2 * ib);
        const float dl = d * float(2 * int((q >> 12) & 7) + 1);
        const float delta = (q & 0x8000u) ? -0.125f : 0.125f;
        o.A = dl;
        const float b = -dl * delta;
        o.B0 = b;
        o.B1 = b;
        uint32_t ws[4];
#pragma unroll
        for (int lc = 0; lc < 2; ++lc) {
            const int l = 2 * half + lc;
            const int idx = int(w8<CS>(blk + (2 + 4 * ib + l))) |
                            (int((q >> (3 * l)) & 7) << 8);
            const uint64_t g = tab64<SMEMTAB>(stab, cu::d_iq1s_grid, idx);
            ws[2 * lc + 0] = uint32_t(g);
            ws[2 * lc + 1] = uint32_t(g >> 32);
        }
        o.w = make_uint4(ws[0], ws[1], ws[2], ws[3]);
    } else if constexpr (QT == T_IQ1_M) {
        const uint8_t* blk = row_c;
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
        o.A = d;
        const float dm = d * float(m);
        const uint8_t hv = uint8_t(w8<CS>(blk + (32 + 2 * ib + half)));
        uint32_t ws[4];
#pragma unroll
        for (int lc = 0; lc < 2; ++lc) {
            const int l = 2 * half + lc;
            const int hi_shift = (l & 1) ? 4 : 8;
            const int idx = int(w8<CS>(blk + (4 * ib + l))) |
                            ((int(hv) << hi_shift) & 0x700);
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
}

// M=1 lane-16 GEMV: each warp handles 2 output rows (lanes 0..15 row A,
// lanes 16..31 row B); x/dx/sx8 loads are shared between the two rows.
// Grid = ceil(N / 16) blocks x 256 threads (8 warps).
template <int QT, int UNR, bool SMEMTAB, bool CS>
__global__ void __launch_bounds__(256, 3) gemv16_kernel(
    const uint8_t* __restrict__ W, int64_t rb, int64_t N, int64_t K,
    const int8_t* __restrict__ qx, const float* __restrict__ dx,
    const float* __restrict__ sx8, float* __restrict__ y) {
    constexpr bool kNB = s8::Trait<QT>::kNB > 0;
    constexpr int kStepBytes = (256 / int(type_block_elems(QT))) * int(type_block_bytes(QT));
    extern __shared__ __align__(16) uint8_t smem_tab[];
    const uint8_t* stab = nullptr;
    if constexpr (SMEMTAB) {
        load_tables_smem<QT>(smem_tab);
        stab = smem_tab;
    }
    const int lane = int(threadIdx.x) & 31;
    const int warp = int(threadIdx.x) >> 5;
    const int l16 = lane & 15;
    const int rsel = lane >> 4;
    const int64_t row_base = (int64_t(blockIdx.x) * 8 + warp) * 2;
    if (row_base >= N) return;
    if constexpr (SMEMTAB) __syncthreads();
    const int ib = l16 >> 1;
    const int half = l16 & 1;
    const int64_t row = (row_base + rsel < N) ? (row_base + rsel) : row_base;
    const uint8_t* rp = W + uint64_t(row) * uint64_t(rb);
    const int64_t nb = K >> 8;
    float acc = 0.f;
    const int8_t* xq = qx + l16 * 16;
    const float* xdp = dx + ib;
    const float* xsp = sx8 + 2 * l16;
    for (int64_t c0 = 0; c0 < nb; c0 += UNR) {
#pragma unroll
        for (int u = 0; u < UNR; ++u) {
            const int64_t c = c0 + u;
            if (c >= nb) break;
            const uint4 xv = *reinterpret_cast<const uint4*>(xq);
            const float dxv = *xdp;
            xq += 256;
            xdp += 8;
            Lane16 o;
            decode_lane16<QT, SMEMTAB, CS>(rp + c * kStepBytes, stab, ib, half, o);
            int isum = dp4a_ss(xv.x, o.w.x, 0);
            isum = dp4a_ss(xv.y, o.w.y, isum);
            isum = dp4a_ss(xv.z, o.w.z, isum);
            isum = dp4a_ss(xv.w, o.w.w, isum);
            const float scale = __fmul_rn(o.A, dxv);
            float contrib = __fmul_rn(scale, float(isum));
            if constexpr (kNB) {
                const float2 sv = *reinterpret_cast<const float2*>(xsp);
                xsp += 32;
                contrib = __fmaf_rn(-o.B0, sv.x, contrib);
                contrib = __fmaf_rn(-o.B1, sv.y, contrib);
            }
            if constexpr (QT == T_Q3_K) {
                if (o.ovf != 0) {
                    uint32_t m[4] = {0, 0, 0, 0};
#pragma unroll
                    for (int j = 0; j < 4; ++j)
#pragma unroll
                        for (int k = 0; k < 4; ++k)
                            m[j] |= ((o.ovf >> (4 * j + k)) & 1u) << (8 * k);
                    int oc = dp4a_ss(xv.x, m[0], 0);
                    oc = dp4a_ss(xv.y, m[1], oc);
                    oc = dp4a_ss(xv.z, m[2], oc);
                    oc = dp4a_ss(xv.w, m[3], oc);
                    contrib = __fmaf_rn(scale, float(oc), contrib);
                }
            }
            acc += contrib;
        }
    }
    // reduce within each 16-lane half (2-chunk lane split)
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (l16 == 0 && row_base + rsel < N) y[row_base + rsel] = acc;
}

template <int QT>
inline void launch_gemv16(const uint8_t* W, int64_t N, int64_t K, const int8_t* qx,
                          const float* dx, const float* sx8, float* y, bool smemtab,
                          cudaStream_t stream) {
    const int64_t rb = int64_t(row_bytes(QT, uint64_t(K)));
    const int blocks = int((N + 15) / 16);
    if (smemtab) {
        const int smem = kTabBytes<QT>();
        gemv16_kernel<QT, 8, true, true><<<blocks, 256, smem, stream>>>(W, rb, N, K, qx, dx,
                                                                        sx8, y);
    } else {
        gemv16_kernel<QT, 8, false, true><<<blocks, 256, 0, stream>>>(W, rb, N, K, qx, dx,
                                                                      sx8, y);
    }
}

// Exact IQ2_XS/IQ2_S hi/lo split for the MMA verify kernel (16-element piece:
// qw[4] = hi int8 codes, qw2[4] = lo codes, A = 16*d, A2 = 0.125*d).
template <int QT, bool SMEMTAB, bool CS>
__device__ __forceinline__ void decode_lane16_iq2split(const uint8_t* __restrict__ row_c,
                                                       const uint8_t* stab, int ib, int half,
                                                       Lane16& o, uint4& qw2v) {
    if constexpr (QT == T_IQ2_XS) {
        const uint8_t* blk = row_c;
        const uint8_t* qs = blk + 2;
        const uint8_t sc = w8<CS>(blk + (66 + ib));
        const int nh = half ? int(sc >> 4) : int(sc & 15);
        const float d = wf16<CS>(blk);
        o.A = d * 16.0f;
        o.A2 = d * 0.125f;
        const int mult = 1 + 2 * nh;
        uint32_t hi[4], lo[4];
#pragma unroll
        for (int lc = 0; lc < 2; ++lc) {
            const int l = 2 * half + lc;
            const uint16_t q16 = w16<CS>(qs + 2 * (4 * ib + l));
            const uint32_t signs = tab8<SMEMTAB>(stab, cu::d_ksigns_iq2xs, int(q16 >> 9),
                                                 512 * 8);
            const uint64_t g64 = tab64<SMEMTAB>(stab, cu::d_iq2xs_grid, int(q16 & 511));
            const uint32_t m0 = s8::expand_signs4(signs & 0xF);
            const uint32_t m1 = s8::expand_signs4(signs >> 4);
            iq2_split_word_fast(uint32_t(g64), m0, mult, hi[2 * lc], lo[2 * lc]);
            iq2_split_word_fast(uint32_t(g64 >> 32), m1, mult, hi[2 * lc + 1], lo[2 * lc + 1]);
        }
        o.w = make_uint4(hi[0], hi[1], hi[2], hi[3]);
        qw2v = make_uint4(lo[0], lo[1], lo[2], lo[3]);
    } else {
        const uint8_t* blk = row_c;
        const uint8_t sc = w8<CS>(blk + (74 + ib));
        const int nh = half ? int(sc >> 4) : int(sc & 15);
        const uint8_t qhb = w8<CS>(blk + (66 + ib));
        const float d = wf16<CS>(blk);
        o.A = d * 16.0f;
        o.A2 = d * 0.125f;
        const int mult = 1 + 2 * nh;
        uint32_t hi[4], lo[4];
#pragma unroll
        for (int lc = 0; lc < 2; ++lc) {
            const int l = 2 * half + lc;
            const int idx = int(w8<CS>(blk + (2 + 4 * ib + l))) |
                            ((int(qhb) << (8 - 2 * l)) & 0x300);
            const uint32_t sgn = w8<CS>(blk + (34 + 4 * ib + l));
            const uint64_t g64 = tab64<SMEMTAB>(stab, cu::d_iq2s_grid, idx);
            const uint32_t m0 = s8::expand_signs4(sgn & 0xF);
            const uint32_t m1 = s8::expand_signs4(sgn >> 4);
            iq2_split_word_fast(uint32_t(g64), m0, mult, hi[2 * lc], lo[2 * lc]);
            iq2_split_word_fast(uint32_t(g64 >> 32), m1, mult, hi[2 * lc + 1], lo[2 * lc + 1]);
        }
        o.w = make_uint4(hi[0], hi[1], hi[2], hi[3]);
        qw2v = make_uint4(lo[0], lo[1], lo[2], lo[3]);
    }
}

// Lane-16 GEMV, 2-chunk lane split: lanes 0..15 decode chunk 2p, lanes 16..31
// decode chunk 2p+1 of the same row; each warp handles R=2 rows per pair,
// sharing x/dx/sx float4 loads across both rows and keeping consecutive
// 512-element reads contiguous. (Q3_K uses gemv16_kernel: per-chunk alignment
// differs between the two lanes halves there.)
template <int QT, int UP, bool SMEMTAB, bool CS>
__global__ void __launch_bounds__(256, 3) gemv16c_kernel(
    const uint8_t* __restrict__ W, int64_t rb, int64_t N, int64_t K,
    const int8_t* __restrict__ qx, const float* __restrict__ dx,
    const float* __restrict__ sx8, float* __restrict__ y) {
    constexpr bool kNB = s8::Trait<QT>::kNB > 0;
    constexpr int kStepBytes = (256 / int(type_block_elems(QT))) * int(type_block_bytes(QT));
    extern __shared__ __align__(16) uint8_t smem_tab[];
    const uint8_t* stab = nullptr;
    if constexpr (SMEMTAB) {
        load_tables_smem<QT>(smem_tab);
        stab = smem_tab;
    }
    const int lane = int(threadIdx.x) & 31;
    const int warp = int(threadIdx.x) >> 5;
    const int l16 = lane & 15;
    const int hsel = lane >> 4;
    const int64_t row_base = (int64_t(blockIdx.x) * 8 + warp) * 2;
    if (row_base >= N) return;
    if constexpr (SMEMTAB) __syncthreads();
    const int ib = l16 >> 1;
    const int half = l16 & 1;
    const int64_t row_a = row_base;
    const int64_t row_b = (row_base + 1 < N) ? row_base + 1 : row_base;
    const uint8_t* bp0 = W + uint64_t(row_a) * uint64_t(rb) + hsel * kStepBytes;
    const uint8_t* bp1 = W + uint64_t(row_b) * uint64_t(rb) + hsel * kStepBytes;
    const int64_t nb = K >> 8;
    const int64_t npairs = nb >> 1;
    float acc0 = 0.f, acc1 = 0.f;
    const int8_t* xq = qx + hsel * 256 + l16 * 16;
    const float* xdp = dx + hsel * 8 + ib;
    const float* xsp = sx8 + hsel * 32 + 2 * l16;
    for (int64_t p0 = 0; p0 < npairs; p0 += UP) {
#pragma unroll
        for (int u = 0; u < UP; ++u) {
            const int64_t p = p0 + u;
            if (p >= npairs) break;
            const uint4 xv = *reinterpret_cast<const uint4*>(xq);
            const float dxv = *xdp;
            xq += 512;
            xdp += 16;
            float2 sv;
            if constexpr (kNB) {
                sv = *reinterpret_cast<const float2*>(xsp);
                xsp += 64;
            }
            const int64_t off = int64_t(u) * 2 * kStepBytes;
            {
                Lane16 o;
                decode_lane16<QT, SMEMTAB, CS>(bp0 + off, stab, ib, half, o);
                int isum = dp4a_ss(xv.x, o.w.x, 0);
                isum = dp4a_ss(xv.y, o.w.y, isum);
                isum = dp4a_ss(xv.z, o.w.z, isum);
                isum = dp4a_ss(xv.w, o.w.w, isum);
                const float scale = __fmul_rn(o.A, dxv);
                float c = __fmul_rn(scale, float(isum));
                if constexpr (kNB) {
                    c = __fmaf_rn(-o.B0, sv.x, c);
                    c = __fmaf_rn(-o.B1, sv.y, c);
                }
                acc0 += c;
            }
            {
                Lane16 o;
                decode_lane16<QT, SMEMTAB, CS>(bp1 + off, stab, ib, half, o);
                int isum = dp4a_ss(xv.x, o.w.x, 0);
                isum = dp4a_ss(xv.y, o.w.y, isum);
                isum = dp4a_ss(xv.z, o.w.z, isum);
                isum = dp4a_ss(xv.w, o.w.w, isum);
                const float scale = __fmul_rn(o.A, dxv);
                float c = __fmul_rn(scale, float(isum));
                if constexpr (kNB) {
                    c = __fmaf_rn(-o.B0, sv.x, c);
                    c = __fmaf_rn(-o.B1, sv.y, c);
                }
                acc1 += c;
            }
        }
        bp0 += int64_t(UP) * 2 * kStepBytes;
        bp1 += int64_t(UP) * 2 * kStepBytes;
    }
    if (nb & 1) {
        if (hsel == 0) {
            const int64_t off = (nb - 1) * kStepBytes;
            const uint4 xv = *reinterpret_cast<const uint4*>(
                qx + (nb - 1) * 256 + l16 * 16);
            const float dxv = dx[(nb - 1) * 8 + ib];
            float2 sv;
            if constexpr (kNB) sv = *reinterpret_cast<const float2*>(
                sx8 + (nb - 1) * 32 + 2 * l16);
            {
                Lane16 o;
                decode_lane16<QT, SMEMTAB, CS>(W + uint64_t(row_a) * uint64_t(rb) + off,
                                               stab, ib, half, o);
                int isum = dp4a_ss(xv.x, o.w.x, 0);
                isum = dp4a_ss(xv.y, o.w.y, isum);
                isum = dp4a_ss(xv.z, o.w.z, isum);
                isum = dp4a_ss(xv.w, o.w.w, isum);
                const float scale = __fmul_rn(o.A, dxv);
                float c = __fmul_rn(scale, float(isum));
                if constexpr (kNB) {
                    c = __fmaf_rn(-o.B0, sv.x, c);
                    c = __fmaf_rn(-o.B1, sv.y, c);
                }
                acc0 += c;
            }
            {
                Lane16 o;
                decode_lane16<QT, SMEMTAB, CS>(W + uint64_t(row_b) * uint64_t(rb) + off,
                                               stab, ib, half, o);
                int isum = dp4a_ss(xv.x, o.w.x, 0);
                isum = dp4a_ss(xv.y, o.w.y, isum);
                isum = dp4a_ss(xv.z, o.w.z, isum);
                isum = dp4a_ss(xv.w, o.w.w, isum);
                const float scale = __fmul_rn(o.A, dxv);
                float c = __fmul_rn(scale, float(isum));
                if constexpr (kNB) {
                    c = __fmaf_rn(-o.B0, sv.x, c);
                    c = __fmaf_rn(-o.B1, sv.y, c);
                }
                acc1 += c;
            }
        }
    }
    // Reduce across the 16 lanes of each half (piece order), then combine
    // the two chunk parities (hsel 0/1) exactly once (E + O).
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, off);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, off);
    }
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 16);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 16);
    if (lane == 0) {
        if (row_base < N) y[row_base] = acc0;
        if (row_base + 1 < N) y[row_base + 1] = acc1;
    }
}

template <int QT>
inline void launch_gemv16c(const uint8_t* W, int64_t N, int64_t K, const int8_t* qx,
                           const float* dx, const float* sx8, float* y, bool smemtab,
                           cudaStream_t stream) {
    const int64_t rb = int64_t(row_bytes(QT, uint64_t(K)));
    const int blocks = int((N + 15) / 16);
    if (smemtab) {
        const int smem = kTabBytes<QT>();
        gemv16c_kernel<QT, 4, true, true><<<blocks, 256, smem, stream>>>(W, rb, N, K, qx, dx,
                                                                         sx8, y);
    } else {
        gemv16c_kernel<QT, 4, false, true><<<blocks, 256, 0, stream>>>(W, rb, N, K, qx, dx,
                                                                       sx8, y);
    }
}

}  // namespace fd
}  // namespace mg
