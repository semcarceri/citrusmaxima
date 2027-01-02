#pragma once
// M2D INT8 Tensor-Core verify GEMM (M = 2..16) — v4: shared 16-row tile,
// warp-per-k32-group, double-buffered shared memory, one barrier per block.
//
// Geometry:
//   - CTA = 256 threads = 8 warps; each CTA owns 16 output rows (NE = 16).
//   - Decode: warp w decodes rows 2w and 2w+1 of the CTA tile; lanes 0..15
//     decode the 16 16-element pieces of row 2w, lanes 16..31 of row 2w+1
//     (16 lanes per row, full 256-element block per decode_lane16 call).
//     Decoded weights go into a shared CTA tile [16 rows x 256 B] (4 KiB,
//     double buffered) with the conflict-free chunk swizzle chunk^(row&7).
//   - MMA: warp w owns k32 group w of every 256-block for all 16 rows x up
//     to 16 tokens: 1 ldmatrix.x4 for A (16 rows x 32 B from the shared
//     tile), 1 ldmatrix.x4 for B (4 matrices = n-tile0/1 x k-half0/1 from
//     the shared X tile), 2 mma.m16n8k32 (4 for IQ2_XS/IQ2_S piece split).
//     Each warp keeps its own 2-parity FP32 accumulators for its kg; at the
//     end of K all 8 warps' kg partials are reduced in shared memory.
//   - Per-block pipeline: issue X/dx/sx global loads for block b -> decode
//     current block's raw piece (VRaw prefetched in block b-1) -> issue raw
//     loads for block b+1 into registers -> store decoded tile/scales/X/
//     dx/sx into shared buffer[buf] -> single __syncthreads -> MMA phase.
//     Double-buffered shared layout makes one barrier per block sufficient.
//   - Scale storage is compact shared CTA (per-kg for half-invariant types,
//     per-piece for IQ2_XS/IQ2_S and Q2_K; IQ1_M stores B0/B1 planes; Q3_K
//     stores 16-bit overflow words + per-warp 8-bit overflow masks and
//     materializes the 0/1 mask in place over its kg weight slots).
//   - Small N (gridx below SM resident capacity) uses split-K over grid.y
//     with a deterministic streaming-combine kernel.
#include "mg/mg_fast_decode16.cuh"
#include "mg/mg_tc_attn.cuh"

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace mg {
namespace fsr {

constexpr unsigned kFullMask = 0xffffffffu;

__device__ __forceinline__ void mma_s8(int d[4], const uint32_t a[4], uint32_t b0,
                                       uint32_t b1) {
    const uint32_t z = 0u;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(z));
}

__device__ __forceinline__ float i2f_exact(int v) { return __int2float_rn(v); }

__device__ __forceinline__ uint4 ovf_to_mask4(uint32_t ovf) {
    uint32_t m[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t b = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) b |= ((ovf >> (4 * i + j)) & 1u) << (8 * j);
        m[i] = b;
    }
    return make_uint4(m[0], m[1], m[2], m[3]);
}

template <int QT>
struct RfLayout {
    static constexpr bool kNB = s8::Trait<QT>::kNB > 0;
    static constexpr bool kQ3 = (QT == T_Q3_K);
    static constexpr bool kIQ2 = (QT == T_IQ2_XS || QT == T_IQ2_S);
    static constexpr int kAFloats = kIQ2 ? (16 * 16) : (16 * 8);
    static constexpr int kBFloats =
        !kNB ? 0 : (QT == T_IQ1_M ? (2 * 16 * 16)
                                  : (QT == T_Q2_K ? (16 * 16) : (16 * 8)));
    static constexpr int kWOff = 0;                 // weights 4096
    static constexpr int kAOff = 4096;              // A scales
    static constexpr int kBOff = kAOff + kAFloats * 4;
    static constexpr int kOvfOff = kBOff + kBFloats * 4;  // uint16[16][16]
    static constexpr int kOvfBytes = kQ3 ? (16 * 16 * 2) : 0;
    static constexpr int kOvfMaskOff = kOvfOff + kOvfBytes;  // uint8[8] (+pad 16)
    static constexpr int kOvfMaskBytes = kQ3 ? 16 : 0;
    static constexpr int kWEnd = kOvfMaskOff + kOvfMaskBytes;
    static constexpr int kXOff = kWEnd;             // [16 tokens][256 B] = 4096
    static constexpr int kDxOff = kXOff + 4096;     // [8 kg][16 tok] floats = 512
    static constexpr int kSxOff = kDxOff + 512;     // kNB: [8 kg][68] floats = 2176
    static constexpr int kSxBytes = kNB ? (8 * 68 * 4) : 0;
    static constexpr int kBufTotal = kSxOff + kSxBytes;
    static constexpr int kTabOff = 2 * kBufTotal;
    static constexpr int kTabBytes = fd::kTabBytes<QT>();
    static constexpr int kTotal = kTabOff + kTabBytes;
};

// ---------------------------------------------------------------------------
// Split-phase per-type raw load / decode for the verify mapping: `ib` is the
// k32 group (0..7) inside the 256-element block and `dh` the 16-element half.
// `blk` points at the row's 256-element block base. load_vraw issues all
// global loads (with combined 16-bit loads where contiguous+aligned);
// decode_vraw performs the exact decode_lane16 arithmetic + table lookups.
// ---------------------------------------------------------------------------
template <int QT> struct VRaw {};

template <> struct VRaw<T_Q8_0> { uint16_t d; uint16_t q[8]; };
template <> struct VRaw<T_Q2_0> { uint16_t d, qb0, qb1; };
template <> struct VRaw<T_Q2_K> { uint32_t dd; uint8_t sc; uint32_t q[4]; };
template <> struct VRaw<T_Q4_K> {
    uint32_t dd, w0, w1, w2;
    uint64_t q0, q1;
};
template <> struct VRaw<T_IQ2_XXS> { uint16_t d, g; uint32_t aux1; };
template <> struct VRaw<T_IQ2_XS> { uint16_t d, q16[2]; uint8_t sc; };
template <> struct VRaw<T_IQ2_S> { uint16_t d, qb, sgn; uint8_t sc, qhb; };
template <> struct VRaw<T_IQ3_XXS> { uint16_t d, q01[2]; uint32_t aux; };
template <> struct VRaw<T_IQ3_S> {
    uint16_t d, q01[2], sgn;
    uint8_t sc, qhval;
};
template <> struct VRaw<T_IQ4_XS> { uint16_t d, sh; uint8_t sl; uint64_t q0, q1; };
template <> struct VRaw<T_IQ1_S> { uint16_t d, q, b16; };
template <> struct VRaw<T_IQ1_M> { uint8_t hv; uint16_t b16; uint64_t lohi; };

template <bool SMEMTAB>
__device__ __forceinline__ void load_vraw(const uint8_t* __restrict__ blk, int ib, int dh,
                                          VRaw<T_Q8_0>& r) {
    const uint8_t* b = blk + ib * 34;
    r.d = fd::w16<true>(b);
    const uint8_t* q = b + 2 + dh * 16;
#pragma unroll
    for (int i = 0; i < 8; ++i) r.q[i] = fd::w16<true>(q + 2 * i);
}
template <bool SMEMTAB>
__device__ __forceinline__ void decode_vraw(const VRaw<T_Q8_0>& r, const uint8_t* stab, int ib,
                                            int dh, fd::Lane16& o) {
    (void)stab; (void)ib; (void)dh;
    o.A = __half2float(__ushort_as_half(r.d));
    uint32_t w4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        w4[i] = uint32_t(r.q[2 * i]) | (uint32_t(r.q[2 * i + 1]) << 16);
    o.w = make_uint4(w4[0], w4[1], w4[2], w4[3]);
}
template <bool SMEMTAB>
__device__ __forceinline__ void load_vraw(const uint8_t* __restrict__ blk, int ib, int dh,
                                          VRaw<T_Q2_0>& r) {
    const uint8_t* b = blk + (ib >> 1) * 18;
    r.d = fd::w16<true>(b);
    const uint8_t* qs = b + 2 + (ib & 1) * 8 + dh * 4;
    r.qb0 = fd::w16<true>(qs);
    r.qb1 = fd::w16<true>(qs + 2);
}
template <bool SMEMTAB>
__device__ __forceinline__ void decode_vraw(const VRaw<T_Q2_0>& r, const uint8_t* stab, int ib,
                                            int dh, fd::Lane16& o) {
    (void)ib; (void)dh;
    o.A = __half2float(__ushort_as_half(r.d));
    const uint32_t b0 = r.qb0 & 0xFFu, b1 = r.qb0 >> 8, b2 = r.qb1 & 0xFFu,
                   b3 = r.qb1 >> 8;
    o.w = make_uint4(fd::tab32<SMEMTAB>(stab, s8::d_q2_0_pack, b0),
                     fd::tab32<SMEMTAB>(stab, s8::d_q2_0_pack, b1),
                     fd::tab32<SMEMTAB>(stab, s8::d_q2_0_pack, b2),
                     fd::tab32<SMEMTAB>(stab, s8::d_q2_0_pack, b3));
}
template <bool SMEMTAB>
__device__ __forceinline__ void load_vraw(const uint8_t* __restrict__ blk, int ib, int dh,
                                          VRaw<T_Q2_K>& r) {
    const int n128 = ib >> 2, j = ib & 3;
    r.sc = uint8_t(fd::w8<true>(blk + (n128 * 8 + j * 2 + dh)));
    r.dd = fd::w32a<true>(blk + 80);
    const uint8_t* q = blk + 16 + n128 * 32 + dh * 16;
#pragma unroll
    for (int i = 0; i < 4; ++i) r.q[i] = fd::w32a<true>(q + 4 * i);
}
template <bool SMEMTAB>
__device__ __forceinline__ void decode_vraw(const VRaw<T_Q2_K>& r, const uint8_t* stab, int ib,
                                            int dh, fd::Lane16& o) {
    (void)stab; (void)dh;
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
template <bool SMEMTAB>
__device__ __forceinline__ void load_vraw(const uint8_t* __restrict__ blk, int ib, int dh,
                                          VRaw<T_Q4_K>& r) {
    r.dd = fd::w32a<true>(blk);
    r.w0 = fd::w32a<true>(blk + 4);
    r.w1 = fd::w32a<true>(blk + 8);
    r.w2 = fd::w32a<true>(blk + 12);
    const uint8_t* q = blk + 16 + (ib >> 1) * 32 + dh * 16;
    r.q0 = fd::w64a<true>(q);
    r.q1 = fd::w64a<true>(q + 8);
}
template <bool SMEMTAB>
__device__ __forceinline__ void decode_vraw(const VRaw<T_Q4_K>& r, const uint8_t* stab, int ib,
                                            int dh, fd::Lane16& o) {
    (void)stab; (void)dh;
    const float d = __half2float(__ushort_as_half(uint16_t(r.dd)));
    const float dmin = __half2float(__ushort_as_half(uint16_t(r.dd >> 16)));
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
    const uint32_t qw[4] = {uint32_t(r.q0), uint32_t(r.q0 >> 32), uint32_t(r.q1),
                            uint32_t(r.q1 >> 32)};
    uint32_t ws[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) ws[i] = (qw[i] >> shift) & 0x0f0f0f0fu;
    o.w = make_uint4(ws[0], ws[1], ws[2], ws[3]);
}
template <bool SMEMTAB>
__device__ __forceinline__ void load_vraw(const uint8_t* __restrict__ blk, int ib, int dh,
                                          VRaw<T_IQ2_XXS>& r) {
    const uint8_t* aux8 = blk + 2 + 8 * ib;
    r.aux1 = fd::w32u<true>(aux8 + 4);
    r.d = fd::w16<true>(blk);
    r.g = fd::w16<true>(aux8 + 2 * dh);
}
template <bool SMEMTAB>
__device__ __forceinline__ void decode_vraw(const VRaw<T_IQ2_XXS>& r, const uint8_t* stab,
                                            int ib, int dh, fd::Lane16& o) {
    (void)ib;
    const float d = __half2float(__ushort_as_half(r.d));
    const int a = int(r.aux1 >> 28);
    o.A = d * (0.5f + float(a)) * 0.25f;
    uint32_t ws[4];
#pragma unroll
    for (int lc = 0; lc < 2; ++lc) {
        const int l = 2 * dh + lc;
        const uint32_t signs = fd::tab8<SMEMTAB>(stab, cu::d_ksigns_iq2xs,
                                                 int((r.aux1 >> (7 * l)) & 127), 256 * 8);
        const uint32_t gb = (lc == 0) ? (r.g & 0xFFu) : (r.g >> 8);
        const uint64_t g64 = fd::tab64<SMEMTAB>(stab, cu::d_iq2xxs_grid, int(gb));
        ws[2 * lc + 0] = s8::apply_signs4(uint32_t(g64), s8::expand_signs4(signs & 0xF));
        ws[2 * lc + 1] =
            s8::apply_signs4(uint32_t(g64 >> 32), s8::expand_signs4(signs >> 4));
    }
    o.w = make_uint4(ws[0], ws[1], ws[2], ws[3]);
}
template <bool SMEMTAB>
__device__ __forceinline__ void load_vraw(const uint8_t* __restrict__ blk, int ib, int dh,
                                          VRaw<T_IQ2_XS>& r) {
    r.sc = uint8_t(fd::w8<true>(blk + (66 + ib)));
    r.d = fd::w16<true>(blk);
    const uint8_t* qs = blk + 2;
    r.q16[0] = fd::w16<true>(qs + 2 * (4 * ib + 2 * dh));
    r.q16[1] = fd::w16<true>(qs + 2 * (4 * ib + 2 * dh + 1));
}
template <bool SMEMTAB>
__device__ __forceinline__ void decode_vraw(const VRaw<T_IQ2_XS>& r, const uint8_t* stab,
                                            int ib, int dh, fd::Lane16& o) {
    (void)ib;
    const int nh = dh ? int(r.sc >> 4) : int(r.sc & 15);
    const float d = __half2float(__ushort_as_half(r.d));
    o.A = d * (0.5f + float(nh)) * 0.25f;
    uint32_t ws[4];
#pragma unroll
    for (int lc = 0; lc < 2; ++lc) {
        const uint16_t q16 = r.q16[lc];
        const uint32_t signs = fd::tab8<SMEMTAB>(stab, cu::d_ksigns_iq2xs, int(q16 >> 9),
                                                 512 * 8);
        const uint64_t g64 = fd::tab64<SMEMTAB>(stab, cu::d_iq2xs_grid, int(q16 & 511));
        ws[2 * lc + 0] = s8::apply_signs4(uint32_t(g64), s8::expand_signs4(signs & 0xF));
        ws[2 * lc + 1] =
            s8::apply_signs4(uint32_t(g64 >> 32), s8::expand_signs4(signs >> 4));
    }
    o.w = make_uint4(ws[0], ws[1], ws[2], ws[3]);
}
template <bool SMEMTAB>
__device__ __forceinline__ void load_vraw(const uint8_t* __restrict__ blk, int ib, int dh,
                                          VRaw<T_IQ2_S>& r) {
    r.sc = uint8_t(fd::w8<true>(blk + (74 + ib)));
    r.qhb = uint8_t(fd::w8<true>(blk + (66 + ib)));
    r.d = fd::w16<true>(blk);
    r.qb = fd::w16<true>(blk + (2 + 4 * ib + 2 * dh));
    r.sgn = fd::w16<true>(blk + (34 + 4 * ib + 2 * dh));
}
template <bool SMEMTAB>
__device__ __forceinline__ void decode_vraw(const VRaw<T_IQ2_S>& r, const uint8_t* stab, int ib,
                                            int dh, fd::Lane16& o) {
    (void)ib;
    const int nh = dh ? int(r.sc >> 4) : int(r.sc & 15);
    const float d = __half2float(__ushort_as_half(r.d));
    o.A = d * (0.5f + float(nh)) * 0.25f;
    uint32_t ws[4];
#pragma unroll
    for (int lc = 0; lc < 2; ++lc) {
        const int l = 2 * dh + lc;
        const uint32_t qb = (lc == 0) ? (r.qb & 0xFFu) : (r.qb >> 8);
        const uint32_t sgn = (lc == 0) ? (r.sgn & 0xFFu) : (r.sgn >> 8);
        const int idx = int(qb) | ((int(r.qhb) << (8 - 2 * l)) & 0x300);
        const uint64_t g64 = fd::tab64<SMEMTAB>(stab, cu::d_iq2s_grid, idx);
        ws[2 * lc + 0] = s8::apply_signs4(uint32_t(g64), s8::expand_signs4(sgn & 0xF));
        ws[2 * lc + 1] =
            s8::apply_signs4(uint32_t(g64 >> 32), s8::expand_signs4(sgn >> 4));
    }
    o.w = make_uint4(ws[0], ws[1], ws[2], ws[3]);
}
template <bool SMEMTAB>
__device__ __forceinline__ void load_vraw(const uint8_t* __restrict__ blk, int ib, int dh,
                                          VRaw<T_IQ3_XXS>& r) {
    const uint8_t* qs = blk + 2 + 8 * ib;
    r.aux = fd::w32u<true>(blk + 66 + 4 * ib);
    r.d = fd::w16<true>(blk);
    r.q01[0] = fd::w16<true>(qs + 2 * (2 * dh));
    r.q01[1] = fd::w16<true>(qs + 2 * (2 * dh + 1));
}
template <bool SMEMTAB>
__device__ __forceinline__ void decode_vraw(const VRaw<T_IQ3_XXS>& r, const uint8_t* stab,
                                            int ib, int dh, fd::Lane16& o) {
    (void)ib;
    const float d = __half2float(__ushort_as_half(r.d));
    const int a = int(r.aux >> 28);
    o.A = d * (0.5f + float(a)) * 0.5f;
    uint32_t ws[4];
#pragma unroll
    for (int lc = 0; lc < 2; ++lc) {
        const int l = 2 * dh + lc;
        const uint16_t q01 = r.q01[lc];
        const uint32_t signs = fd::tab8<SMEMTAB>(stab, cu::d_ksigns_iq2xs,
                                                 int((r.aux >> (7 * l)) & 127), 256 * 4);
        const uint32_t g1 = fd::tab32<SMEMTAB>(stab, cu::d_iq3xxs_grid, int(q01 & 0xFF));
        const uint32_t g2 = fd::tab32<SMEMTAB>(stab, cu::d_iq3xxs_grid, int(q01 >> 8));
        ws[2 * lc + 0] = s8::apply_signs4(g1, s8::expand_signs4(signs & 0xF));
        ws[2 * lc + 1] = s8::apply_signs4(g2, s8::expand_signs4(signs >> 4));
    }
    o.w = make_uint4(ws[0], ws[1], ws[2], ws[3]);
}
template <bool SMEMTAB>
__device__ __forceinline__ void load_vraw(const uint8_t* __restrict__ blk, int ib, int dh,
                                          VRaw<T_IQ3_S>& r) {
    r.sc = uint8_t(fd::w8<true>(blk + (106 + (ib >> 1))));
    r.d = fd::w16<true>(blk);
    r.qhval = uint8_t(fd::w8<true>(blk + (66 + ib)));
    r.q01[0] = fd::w16<true>(blk + 2 + 2 * (4 * ib + 2 * dh));
    r.q01[1] = fd::w16<true>(blk + 2 + 2 * (4 * ib + 2 * dh + 1));
    r.sgn = fd::w16<true>(blk + (74 + 4 * ib + 2 * dh));
}
template <bool SMEMTAB>
__device__ __forceinline__ void decode_vraw(const VRaw<T_IQ3_S>& r, const uint8_t* stab, int ib,
                                            int dh, fd::Lane16& o) {
    const int sel = (ib & 1) ? int(r.sc >> 4) : int(r.sc & 15);
    const float d = __half2float(__ushort_as_half(r.d));
    o.A = d * float(1 + 2 * sel);
    uint32_t ws[4];
#pragma unroll
    for (int lc = 0; lc < 2; ++lc) {
        const int l = 2 * dh + lc;
        const uint16_t q01 = r.q01[lc];
        const uint32_t sgn = (lc == 0) ? (r.sgn & 0xFFu) : (r.sgn >> 8);
        const int idx1 = int(q01 & 0xFF) | int((uint32_t(r.qhval) << (8 - 2 * l)) & 256u);
        const int idx2 = int(q01 >> 8) | int((uint32_t(r.qhval) << (7 - 2 * l)) & 256u);
        const uint32_t g1 = fd::tab32<SMEMTAB>(stab, cu::d_iq3s_grid, idx1);
        const uint32_t g2 = fd::tab32<SMEMTAB>(stab, cu::d_iq3s_grid, idx2);
        ws[2 * lc + 0] = s8::apply_signs4(g1, s8::expand_signs4(sgn & 0xF));
        ws[2 * lc + 1] = s8::apply_signs4(g2, s8::expand_signs4(sgn >> 4));
    }
    o.w = make_uint4(ws[0], ws[1], ws[2], ws[3]);
}
template <bool SMEMTAB>
__device__ __forceinline__ void load_vraw(const uint8_t* __restrict__ blk, int ib, int dh,
                                          VRaw<T_IQ4_XS>& r) {
    r.d = fd::w16<true>(blk);
    r.sh = fd::w16<true>(blk + 2);
    r.sl = uint8_t(fd::w8<true>(blk + (4 + (ib >> 1))));
    const uint8_t* q = blk + 8 + ib * 16;
    r.q0 = fd::w64a<true>(q);
    r.q1 = fd::w64a<true>(q + 8);
}
template <bool SMEMTAB>
__device__ __forceinline__ void decode_vraw(const VRaw<T_IQ4_XS>& r, const uint8_t* stab,
                                            int ib, int dh, fd::Lane16& o) {
    (void)stab;
    const float d = __half2float(__ushort_as_half(r.d));
    const int ls = int((r.sl >> (4 * (ib & 1))) & 0xf) |
                   (int((r.sh >> (2 * ib)) & 3) << 4);
    o.A = d * float(ls - 32);
    const uint32_t shift = dh ? 4u : 0u;
    const uint32_t qw[4] = {uint32_t(r.q0), uint32_t(r.q0 >> 32), uint32_t(r.q1),
                            uint32_t(r.q1 >> 32)};
    uint32_t ws[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) ws[i] = s8::lut4_iq4((qw[i] >> shift) & 0x0F0F0F0Fu);
    o.w = make_uint4(ws[0], ws[1], ws[2], ws[3]);
}
template <bool SMEMTAB>
__device__ __forceinline__ void load_vraw(const uint8_t* __restrict__ blk, int ib, int dh,
                                          VRaw<T_IQ1_S>& r) {
    r.d = fd::w16<true>(blk);
    r.q = fd::w16<true>(blk + 34 + 2 * ib);
    r.b16 = fd::w16<true>(blk + (2 + 4 * ib + 2 * dh));
}
template <bool SMEMTAB>
__device__ __forceinline__ void decode_vraw(const VRaw<T_IQ1_S>& r, const uint8_t* stab, int ib,
                                            int dh, fd::Lane16& o) {
    (void)ib;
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
        const int l = 2 * dh + lc;
        const uint32_t bb = (lc == 0) ? (r.b16 & 0xFFu) : (r.b16 >> 8);
        const int idx = int(bb) | (int((q >> (3 * l)) & 7) << 8);
        const uint64_t g = fd::tab64<SMEMTAB>(stab, cu::d_iq1s_grid, idx);
        ws[2 * lc + 0] = uint32_t(g);
        ws[2 * lc + 1] = uint32_t(g >> 32);
    }
    o.w = make_uint4(ws[0], ws[1], ws[2], ws[3]);
}
template <bool SMEMTAB>
__device__ __forceinline__ void load_vraw(const uint8_t* __restrict__ blk, int ib, int dh,
                                          VRaw<T_IQ1_M>& r) {
    r.lohi = fd::w64a<true>(blk + 48);
    r.hv = uint8_t(fd::w8<true>(blk + (32 + 2 * ib + dh)));
    r.b16 = fd::w16<true>(blk + (4 * ib + 2 * dh));
}
template <bool SMEMTAB>
__device__ __forceinline__ void decode_vraw(const VRaw<T_IQ1_M>& r, const uint8_t* stab, int ib,
                                            int dh, fd::Lane16& o) {
    const uint32_t lo = uint32_t(r.lohi), hi = uint32_t(r.lohi >> 32);
    const uint32_t scale_u16 = ((lo >> 12) & 0x000Fu) | ((lo >> 24) & 0x00F0u) |
                               ((hi >> 4) & 0x0F00u) | ((hi >> 16) & 0xF000u);
    const float d = __half2float(__ushort_as_half(uint16_t(scale_u16)));
    const uint32_t slw = ((ib & 4) ? hi : lo) >> (((ib >> 1) & 1) << 4);
    const int sb = 6 * (ib & 1);
    const int m1 = 2 * int((slw >> (sb + 0)) & 7) + 1;
    const int m2 = 2 * int((slw >> (sb + 3)) & 7) + 1;
    const int m = dh ? m2 : m1;
    o.A = d;
    const float dm = d * float(m);
    const uint8_t hv = r.hv;
    uint32_t ws[4];
#pragma unroll
    for (int lc = 0; lc < 2; ++lc) {
        const int l = 2 * dh + lc;
        const int hi_shift = (l & 1) ? 4 : 8;
        const uint32_t bb = (lc == 0) ? (r.b16 & 0xFFu) : (r.b16 >> 8);
        const int idx = int(bb) | ((int(hv) << hi_shift) & 0x700);
        const bool neg = (l & 1) ? ((hv & 0x80) != 0) : ((hv & 0x08) != 0);
        const float delta = neg ? -0.125f : 0.125f;
        if (lc == 0) o.B0 = -dm * delta;
        else o.B1 = -dm * delta;
        const uint64_t g = fd::tab64<SMEMTAB>(stab, cu::d_iq1s_grid, idx);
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


template <int QT, bool SMEMTAB, bool TWO_N, bool SPLITK>
__global__ void __launch_bounds__(256) gemm_s8rf_kernel(
    const uint8_t* __restrict__ W, int64_t rb, int O, int T, int K,
    const int8_t* __restrict__ qx, const float* __restrict__ dx,
    const float* __restrict__ sx8, float* __restrict__ Y, float* __restrict__ P) {
    using L = RfLayout<QT>;
    constexpr bool kNB = L::kNB;
    constexpr bool kQ3 = L::kQ3;
    constexpr bool kIQ2 = L::kIQ2;
    constexpr int NOUT = TWO_N ? 8 : 4;
    constexpr int NTILES = TWO_N ? 2 : 1;
    constexpr int kStepBytes =
        (256 / int(type_block_elems(QT))) * int(type_block_bytes(QT));

    const int tidx = int(threadIdx.x);
    const int warp = tidx >> 5;  // 0..7 = k32 group owner in MMA phase
    const int lane = tidx & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* const stab = smem + L::kTabOff;
    if constexpr (SMEMTAB) {
        fd::load_tables_smem<QT>(stab);
        __syncthreads();
    }

    // ---- decode mapping (warp w -> rows 2w, 2w+1; 16 lanes per row) ----
    const int l16 = lane & 15;
    const int halfw = lane >> 4;
    const int row_ld = 2 * warp + halfw;
    const int ib_p = l16 >> 1;
    const int dh_p = l16 & 1;
    const int row_base = int(blockIdx.x) * 16;
    const int row_g = row_base + row_ld;
    const int row_gc = (row_g < O) ? row_g : (O - 1);
    const uint8_t* const row_ptr0 = W + uint64_t(row_gc) * uint64_t(rb);
    const int w_st_off = row_ld * 256 + ((l16 ^ (row_ld & 7)) << 4);
    const int A_st_idx = kIQ2 ? (row_ld * 16 + l16) : (row_ld * 8 + ib_p);
    const bool A_st_ok = kIQ2 || (dh_p == 0);
    const int B_st_idx =
        (QT == T_IQ1_M || QT == T_Q2_K) ? (row_ld * 16 + l16) : (row_ld * 8 + ib_p);
    const bool B_st_ok = (QT == T_IQ1_M || QT == T_Q2_K) || (dh_p == 0);
    const int ovf_st_idx = row_ld * 16 + l16;

    // ---- X / dx / sx staging constants ----
    const int nchunksX = TWO_N ? 256 : 128;
    const bool x_active = tidx < nchunksX;
    const int x_tok = tidx >> 4;
    const int x_lc = tidx & 15;
    const bool x_ok = x_active && (x_tok < T);
    const int x_st_off = x_tok * 256 + ((x_lc ^ (x_tok & 7)) << 4);
    const int8_t* const x_ptr = qx + size_t(x_tok) * size_t(K) + size_t(x_lc) * 16;
    const bool d_active = tidx < 128;
    const int d_tok = tidx & 15;
    const int d_kg = tidx >> 4;
    const bool dx_ok = d_active && (d_tok < T);
    const float* const dx_ptr = dx + size_t(d_tok) * size_t(K >> 5) + d_kg;
    const int s_tok = tidx >> 3;
    const int s_kg = tidx & 7;
    const bool sx_ok = kNB && (tidx < 128) && (s_tok < T);
    const float* const sx_ptr = sx8 + size_t(s_tok) * size_t(K >> 3) + s_kg * 4;
    const int sx_st_off = s_kg * 68 + s_tok * 4;  // floats

    // ---- MMA constants (warp = kg owner, fixed per thread) ----
    const unsigned sm_base = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    const int arl = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ach = (lane >> 4) & 1;
    const unsigned a_off = unsigned(arl * 256 + (((2 * warp + ach) ^ (arl & 7)) << 4));
    const int b_tok = (lane & 7) + ((lane >> 4) & 1) * 8;
    const int b_chunk = 2 * warp + ((lane >> 3) & 1);
    const unsigned b_off =
        unsigned(b_tok * 256 + ((b_chunk ^ (b_tok & 7)) << 4));
    const int aA_base = kIQ2 ? (gid * 16 + 2 * warp) : (gid * 8 + warp);
    const int aB_base = kIQ2 ? ((gid + 8) * 16 + 2 * warp) : ((gid + 8) * 8 + warp);
    const int bA_base =
        (QT == T_Q2_K) ? (gid * 16 + 2 * warp)
                       : ((QT == T_IQ1_M) ? (gid * 16 + 2 * warp) : (gid * 8 + warp));
    const int bB_base =
        (QT == T_Q2_K) ? ((gid + 8) * 16 + 2 * warp)
                       : ((QT == T_IQ1_M) ? ((gid + 8) * 16 + 2 * warp)
                                          : ((gid + 8) * 8 + warp));
    const int sx_o0 = warp * 68 + (2 * tid4) * 4;
    const int sx_o1 = warp * 68 + (2 * tid4 + 1) * 4;
    const int sx_o2 = warp * 68 + (8 + 2 * tid4) * 4;
    const int sx_o3 = warp * 68 + (8 + 2 * tid4 + 1) * 4;

    const int nblk = K >> 8;
    const int split = SPLITK ? int(blockIdx.y) : 0;
    const int nsplit = SPLITK ? int(gridDim.y) : 1;
    const size_t step_bytes = size_t(kStepBytes);
    size_t blk_off = size_t(split) * step_bytes;
    const size_t blk_step = size_t(nsplit) * step_bytes;
    size_t x_blk_off = size_t(split) * 256;
    size_t dx_blk_off = size_t(split) * 8;
    size_t sx_blk_off = size_t(split) * 32;

    VRaw<QT> rcur;
    if constexpr (QT != T_Q3_K)
        load_vraw<SMEMTAB>(row_ptr0 + blk_off, ib_p, dh_p, rcur);

    float accE[NOUT], accO[NOUT];
#pragma unroll
    for (int o = 0; o < NOUT; ++o) {
        accE[o] = 0.f;
        accO[o] = 0.f;
    }

    int buf = 0;
    for (int blk = split; blk < nblk; blk += nsplit) {
        // A: issue X / dx / sx global loads for this block
        uint4 xv = make_uint4(0u, 0u, 0u, 0u);
        if (x_ok) xv = *reinterpret_cast<const uint4*>(x_ptr + x_blk_off);
        float dxv = 0.f;
        if (dx_ok) dxv = dx_ptr[dx_blk_off];
        float4 sxv = make_float4(0.f, 0.f, 0.f, 0.f);
        if constexpr (kNB) {
            if (sx_ok)
                sxv = *reinterpret_cast<const float4*>(sx_ptr + sx_blk_off);
        }

        // B: decode this warp's 2 rows x 256 elements (one 16-piece per lane)
        fd::Lane16 o;
        if constexpr (QT == T_Q3_K)
            fd::decode_lane16<QT, SMEMTAB, true>(row_ptr0 + blk_off, stab, ib_p, dh_p, o);
        else
            decode_vraw<SMEMTAB>(rcur, stab, ib_p, dh_p, o);

        // C: prefetch next block's raw loads into registers
        const size_t next_off = blk_off + blk_step;
        if constexpr (QT != T_Q3_K) {
            if (blk + nsplit < nblk)
                load_vraw<SMEMTAB>(row_ptr0 + next_off, ib_p, dh_p, rcur);
        }

        // D: store decoded piece + scales + X/dx/sx into shared[buf]
        uint8_t* const sbuf = smem + buf * L::kBufTotal;
        *reinterpret_cast<uint4*>(sbuf + w_st_off) = o.w;
        if (A_st_ok)
            reinterpret_cast<float*>(sbuf + L::kAOff)[A_st_idx] = o.A;
        if constexpr (kNB) {
            float* const Bbuf = reinterpret_cast<float*>(sbuf + L::kBOff);
            if constexpr (QT == T_IQ1_M) {
                Bbuf[B_st_idx] = o.B0;
                Bbuf[256 + B_st_idx] = o.B1;
            } else if (B_st_ok) {
                Bbuf[B_st_idx] = o.B0;
            }
        }
        if constexpr (kQ3) {
            reinterpret_cast<uint16_t*>(sbuf + L::kOvfOff)[ovf_st_idx] =
                uint16_t(o.ovf & 0xFFFFu);
            unsigned m = (o.ovf != 0u) ? (1u << ib_p) : 0u;
#pragma unroll
            for (int sh = 16; sh > 0; sh >>= 1)
                m |= __shfl_xor_sync(kFullMask, m, sh);
            if (lane == 0) sbuf[L::kOvfMaskOff + warp] = uint8_t(m & 0xFFu);
        }
        if (x_active)
            *reinterpret_cast<uint4*>(sbuf + L::kXOff + x_st_off) = xv;
        if (d_active) {
            reinterpret_cast<float*>(sbuf + L::kDxOff)[tidx] = dxv;
            if constexpr (kNB)
                *reinterpret_cast<float4*>(sbuf + L::kSxOff + sx_st_off * 4) = sxv;
        }

        // E: single barrier per block
        __syncthreads();

        // F: MMA phase for kg = warp
        const unsigned sm_wbuf = sm_base + unsigned(buf * L::kBufTotal);
        const unsigned sm_xbuf = sm_wbuf + unsigned(L::kXOff);
        uint32_t auf[4];
        tca::ldm4s(auf, sm_wbuf + a_off);
        uint32_t br[4];
        tca::ldm4s(br, sm_xbuf + b_off);
        const float* const dxb =
            reinterpret_cast<const float*>(sbuf + L::kDxOff) + warp * 16;
        const float2 d01 = *reinterpret_cast<const float2*>(dxb + 2 * tid4);
        float2 d23 = make_float2(0.f, 0.f);
        if constexpr (TWO_N)
            d23 = *reinterpret_cast<const float2*>(dxb + 8 + 2 * tid4);

        uint32_t of[4];
        int any_ovf_kg = 0;
        if constexpr (kQ3) {
            const uint64_t om = *reinterpret_cast<const uint64_t*>(sbuf + L::kOvfMaskOff);
            const uint64_t bit = 0x0101010101010101ULL << warp;
            any_ovf_kg = (om & bit) != 0ULL;
            if (any_ovf_kg) {
                // Materialize 0/1 mask in place over this kg's weight slots
                // (auf already in registers); mask region is exclusive to
                // this warp's kg columns.
                const int mrow = lane >> 1;
                const int mh = lane & 1;
                const int pce = 2 * warp + mh;
                const uint32_t ov = uint32_t(
                    reinterpret_cast<const uint16_t*>(sbuf + L::kOvfOff)[mrow * 16 + pce]);
                uint4 mv = make_uint4(0u, 0u, 0u, 0u);
                if (ov != 0u) mv = ovf_to_mask4(ov);
                const unsigned moff = unsigned(mrow * 256 + ((pce ^ (mrow & 7)) << 4));
                *reinterpret_cast<uint4*>(sbuf + moff) = mv;
                __syncwarp();
                tca::ldm4s(of, sm_wbuf + a_off);
            }
        }

        float AwA = 0.f, AwB = 0.f;
        float A0A = 0.f, A1A = 0.f, A0B = 0.f, A1B = 0.f;
        const float* const Abuf = reinterpret_cast<const float*>(sbuf + L::kAOff);
        if constexpr (kIQ2) {
            A0A = Abuf[aA_base];
            A1A = Abuf[aA_base + 1];
            A0B = Abuf[aB_base];
            A1B = Abuf[aB_base + 1];
        } else {
            AwA = Abuf[aA_base];
            AwB = Abuf[aB_base];
        }

        float c[NOUT];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const uint32_t b_lo = br[2 * nt + 0];
            const uint32_t b_hi = br[2 * nt + 1];
            const float dx0 = (nt == 0) ? d01.x : d23.x;
            const float dx1 = (nt == 0) ? d01.y : d23.y;
            if constexpr (kIQ2) {
                int th0[4], th1[4];
                mma_s8(th0, auf, b_lo, 0u);
                mma_s8(th1, auf, 0u, b_hi);
                const float sA0h0 = __fmul_rn(A0A, dx0);
                const float sA0h1 = __fmul_rn(A1A, dx0);
                const float sA1h0 = __fmul_rn(A0A, dx1);
                const float sA1h1 = __fmul_rn(A1A, dx1);
                const float sB0h0 = __fmul_rn(A0B, dx0);
                const float sB0h1 = __fmul_rn(A1B, dx0);
                const float sB1h0 = __fmul_rn(A0B, dx1);
                const float sB1h1 = __fmul_rn(A1B, dx1);
                c[nt * 4 + 0] =
                    __fmaf_rn(sA0h1, i2f_exact(th1[0]), __fmul_rn(sA0h0, i2f_exact(th0[0])));
                c[nt * 4 + 1] =
                    __fmaf_rn(sA1h1, i2f_exact(th1[1]), __fmul_rn(sA1h0, i2f_exact(th0[1])));
                c[nt * 4 + 2] =
                    __fmaf_rn(sB0h1, i2f_exact(th1[2]), __fmul_rn(sB0h0, i2f_exact(th0[2])));
                c[nt * 4 + 3] =
                    __fmaf_rn(sB1h1, i2f_exact(th1[3]), __fmul_rn(sB1h0, i2f_exact(th0[3])));
            } else {
                int tv[4];
                mma_s8(tv, auf, b_lo, b_hi);
                if constexpr (kQ3) {
                    if (any_ovf_kg) {
                        int ovr[4];
                        mma_s8(ovr, of, b_lo, b_hi);
                        tv[0] += ovr[0];
                        tv[1] += ovr[1];
                        tv[2] += ovr[2];
                        tv[3] += ovr[3];
                    }
                }
                const float sA0 = __fmul_rn(AwA, dx0);
                const float sA1 = __fmul_rn(AwA, dx1);
                const float sB0 = __fmul_rn(AwB, dx0);
                const float sB1 = __fmul_rn(AwB, dx1);
                c[nt * 4 + 0] = __fmul_rn(sA0, i2f_exact(tv[0]));
                c[nt * 4 + 1] = __fmul_rn(sA1, i2f_exact(tv[1]));
                c[nt * 4 + 2] = __fmul_rn(sB0, i2f_exact(tv[2]));
                c[nt * 4 + 3] = __fmul_rn(sB1, i2f_exact(tv[3]));
            }
        }

        if constexpr (kNB) {
            const float* const Bbuf = reinterpret_cast<const float*>(sbuf + L::kBOff);
            const float* const sxb = reinterpret_cast<const float*>(sbuf + L::kSxOff);
            const float4 sv0 = *reinterpret_cast<const float4*>(sxb + sx_o0);
            const float4 sv1 = *reinterpret_cast<const float4*>(sxb + sx_o1);
            float4 sv2 = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 sv3 = make_float4(0.f, 0.f, 0.f, 0.f);
            if constexpr (TWO_N) {
                sv2 = *reinterpret_cast<const float4*>(sxb + sx_o2);
                sv3 = *reinterpret_cast<const float4*>(sxb + sx_o3);
            }
            if constexpr (QT == T_IQ1_M) {
                const float Ba00 = Bbuf[bA_base];
                const float Ba10 = Bbuf[bA_base + 1];
                const float Ba01 = Bbuf[256 + bA_base];
                const float Ba11 = Bbuf[256 + bA_base + 1];
                const float Bb00 = Bbuf[bB_base];
                const float Bb10 = Bbuf[bB_base + 1];
                const float Bb01 = Bbuf[256 + bB_base];
                const float Bb11 = Bbuf[256 + bB_base + 1];
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
#pragma unroll
                    for (int jj = 0; jj < 4; ++jj) {
                        const int oi = nt * 4 + jj;
                        const int t = nt * 2 + (jj & 1);
                        const float4 sv = (t == 0) ? sv0 : ((t == 1) ? sv1
                                         : ((t == 2) ? sv2 : sv3));
                        if (jj < 2) {
                            c[oi] = __fmaf_rn(-Ba00, sv.x, c[oi]);
                            c[oi] = __fmaf_rn(-Ba01, sv.y, c[oi]);
                            c[oi] = __fmaf_rn(-Ba10, sv.z, c[oi]);
                            c[oi] = __fmaf_rn(-Ba11, sv.w, c[oi]);
                        } else {
                            c[oi] = __fmaf_rn(-Bb00, sv.x, c[oi]);
                            c[oi] = __fmaf_rn(-Bb01, sv.y, c[oi]);
                            c[oi] = __fmaf_rn(-Bb10, sv.z, c[oi]);
                            c[oi] = __fmaf_rn(-Bb11, sv.w, c[oi]);
                        }
                    }
                }
            } else {
                const float p00 = __fadd_rn(sv0.x, sv0.y), p01 = __fadd_rn(sv0.z, sv0.w);
                const float p10 = __fadd_rn(sv1.x, sv1.y), p11 = __fadd_rn(sv1.z, sv1.w);
                const float p20 = __fadd_rn(sv2.x, sv2.y), p21 = __fadd_rn(sv2.z, sv2.w);
                const float p30 = __fadd_rn(sv3.x, sv3.y), p31 = __fadd_rn(sv3.z, sv3.w);
                float Ba0, Ba1, Bb0, Bb1;
                if constexpr (QT == T_Q2_K) {
                    Ba0 = Bbuf[bA_base];
                    Ba1 = Bbuf[bA_base + 1];
                    Bb0 = Bbuf[bB_base];
                    Bb1 = Bbuf[bB_base + 1];
                } else {  // Q4_K / IQ1_S: B constant across both halves
                    Ba0 = Ba1 = Bbuf[bA_base];
                    Bb0 = Bb1 = Bbuf[bB_base];
                }
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
#pragma unroll
                    for (int jj = 0; jj < 4; ++jj) {
                        const int oi = nt * 4 + jj;
                        const int t = nt * 2 + (jj & 1);
                        const float p0 = (t == 0) ? p00 : ((t == 1) ? p10
                                         : ((t == 2) ? p20 : p30));
                        const float p1 = (t == 0) ? p01 : ((t == 1) ? p11
                                         : ((t == 2) ? p21 : p31));
                        if (jj < 2) {
                            c[oi] = __fmaf_rn(-Ba0, p0, c[oi]);
                            c[oi] = __fmaf_rn(-Ba1, p1, c[oi]);
                        } else {
                            c[oi] = __fmaf_rn(-Bb0, p0, c[oi]);
                            c[oi] = __fmaf_rn(-Bb1, p1, c[oi]);
                        }
                    }
                }
            }
        }

        if constexpr (kQ3) {
#pragma unroll
            for (int oi = 0; oi < NOUT; ++oi) accE[oi] = __fadd_rn(accE[oi], c[oi]);
        } else if (blk & 1) {
#pragma unroll
            for (int oi = 0; oi < NOUT; ++oi) accO[oi] = __fadd_rn(accO[oi], c[oi]);
        } else {
#pragma unroll
            for (int oi = 0; oi < NOUT; ++oi) accE[oi] = __fadd_rn(accE[oi], c[oi]);
        }

        blk_off = next_off;
        x_blk_off += size_t(nsplit) * 256;
        dx_blk_off += size_t(nsplit) * 8;
        sx_blk_off += size_t(nsplit) * 32;
        buf ^= 1;
    }

    // ---- final warp-partial reduction across the 8 k32-group warps ----
    float out_self[NOUT];
#pragma unroll
    for (int oi = 0; oi < NOUT; ++oi)
        out_self[oi] = kQ3 ? accE[oi] : __fadd_rn(accE[oi], accO[oi]);
    __syncthreads();
    float* const red = reinterpret_cast<float*>(smem);
#pragma unroll
    for (int oi = 0; oi < NOUT; ++oi)
        red[(oi * 8 + warp) * 32 + lane] = out_self[oi];
    __syncthreads();
    if (warp < NOUT) {
        const int j = warp;
        float r[8];
#pragma unroll
        for (int wv = 0; wv < 8; ++wv) r[wv] = red[(j * 8 + wv) * 32 + lane];
        const float s01 = __fadd_rn(r[0], r[1]);
        const float s23 = __fadd_rn(r[2], r[3]);
        const float s45 = __fadd_rn(r[4], r[5]);
        const float s67 = __fadd_rn(r[6], r[7]);
        const float s = __fadd_rn(__fadd_rn(s01, s23), __fadd_rn(s45, s67));
        const int nt = j >> 2;
        const int jj = j & 3;
        const int row = row_base + gid + ((jj >= 2) ? 8 : 0);
        const int tok = nt * 8 + 2 * tid4 + (jj & 1);
        if (tok < T && row < O) {
            if constexpr (SPLITK)
                P[(size_t(split) * size_t(T) + size_t(tok)) * size_t(O) + size_t(row)] = s;
            else
                Y[size_t(tok) * size_t(O) + size_t(row)] = s;
        }
    }
}

__global__ void __launch_bounds__(256) split_combine_rf_kernel(
    const float* __restrict__ P, int split_count, int total, float* __restrict__ Y) {
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i >= total) return;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    int s = 0;
    for (; s + 4 <= split_count; s += 4) {
        a0 += P[size_t(s + 0) * size_t(total) + size_t(i)];
        a1 += P[size_t(s + 1) * size_t(total) + size_t(i)];
        a2 += P[size_t(s + 2) * size_t(total) + size_t(i)];
        a3 += P[size_t(s + 3) * size_t(total) + size_t(i)];
    }
    for (; s < split_count; ++s) {
        a0 += P[size_t(s) * size_t(total) + size_t(i)];
    }
    Y[i] = __fadd_rn(__fadd_rn(a0, a1), __fadd_rn(a2, a3));
}

template <int QT, bool SMEMTAB, bool TWO_N, bool SPLITK>
inline int rf_best_split(int64_t N, int64_t K, int T, int* out_occ) {
    constexpr int smem = RfLayout<QT>::kTotal;
    static int occ_cache = -1;
    if (occ_cache < 0) {
        cudaFuncSetAttribute(gemm_s8rf_kernel<QT, SMEMTAB, TWO_N, SPLITK>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        cudaFuncSetAttribute(gemm_s8rf_kernel<QT, SMEMTAB, TWO_N, SPLITK>,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
        int occ = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &occ, gemm_s8rf_kernel<QT, SMEMTAB, TWO_N, SPLITK>, 256, smem);
        if (occ < 1) occ = 1;
        occ_cache = occ;
        if (getenv("MG_RF_DEBUG")) {
            std::fprintf(stderr, "[rf4] QT=%d TWO_N=%d SK=%d smem=%d occ=%d\\n", QT,
                         int(TWO_N), int(SPLITK), smem, occ);
        }
    }
    const int occ = occ_cache;
    if (out_occ) *out_occ = occ;
    const int64_t rb = int64_t(row_bytes(QT, uint64_t(K)));
    const int nblk = int(K >> 8);
    const int max_splits = (N <= 1024) ? 48 : 8;
    const double wbytes = double(N) * double(rb);
    const long gridx = long((N + 15) / 16);
    const long resident = 48L * long(occ);
    int best_s = 1;
    double best_score = 1e30;
    for (int s = 1; s <= max_splits && s <= nblk; ++s) {
        if (s > 1 && double(s) * double(T) * double(N) > 1048576.0) break;
        const long total = gridx * long(s);
        const long waves = (total + resident - 1) / resident;
        const int blocks = (nblk + s - 1) / s;
        const double extra = 8.0 * double(s) * double(T) * double(N) / wbytes;
        double score = double(waves) * double(blocks) * (1.0 + extra);
        if (s > 1) score *= 1.05;
        if (score < best_score - 1e-9) {
            best_score = score;
            best_s = s;
        }
    }
    return best_s;
}

template <int QT, bool SMEMTAB, bool TWO_N, bool SPLITK>
inline void launch_rf_impl(const uint8_t* W, int64_t N, int64_t K, int T, const int8_t* qx,
                           const float* dx, const float* sx8, float* y, float* split_scratch,
                           cudaStream_t stream) {
    constexpr int smem = RfLayout<QT>::kTotal;
    const int64_t rb = int64_t(row_bytes(QT, uint64_t(K)));
    const int nsplit = rf_best_split<QT, SMEMTAB, TWO_N, SPLITK>(N, K, T, nullptr);
    const int gridx = int((N + 15) / 16);
    dim3 grid;
    grid.x = unsigned(gridx);
    grid.y = SPLITK ? unsigned(nsplit) : 1u;
    grid.z = 1;
    gemm_s8rf_kernel<QT, SMEMTAB, TWO_N, SPLITK><<<grid, 256, smem, stream>>>(
        W, rb, int(N), T, int(K), qx, dx, sx8, y, split_scratch);
    if constexpr (SPLITK) {
        const int total = T * int(N);
        const int cblocks = (total + 255) / 256;
        split_combine_rf_kernel<<<cblocks, 256, 0, stream>>>(split_scratch, nsplit, total, y);
    }
}

template <int QT>
inline void launch_verify_rf(const uint8_t* W, int64_t N, int64_t K, int T,
                             const int8_t* qx, const float* dx, const float* sx8, float* y,
                             float* split_scratch, cudaStream_t stream) {
    constexpr bool kSM = fd::kTabBytes<QT>() > 0;
    const bool two_n = (T > 8);
    int s_ns = 1;
    if (two_n)
        s_ns = rf_best_split<QT, kSM, true, false>(N, K, T, nullptr);
    else
        s_ns = rf_best_split<QT, kSM, false, false>(N, K, T, nullptr);
    if (s_ns <= 1) {
        if (two_n)
            launch_rf_impl<QT, kSM, true, false>(W, N, K, T, qx, dx, sx8, y, split_scratch,
                                                 stream);
        else
            launch_rf_impl<QT, kSM, false, false>(W, N, K, T, qx, dx, sx8, y, split_scratch,
                                                  stream);
        return;
    }
    int s_sk = 1;
    if (two_n)
        s_sk = rf_best_split<QT, kSM, true, true>(N, K, T, nullptr);
    else
        s_sk = rf_best_split<QT, kSM, false, true>(N, K, T, nullptr);
    if (s_sk <= 1) {
        if (two_n)
            launch_rf_impl<QT, kSM, true, false>(W, N, K, T, qx, dx, sx8, y, split_scratch,
                                                 stream);
        else
            launch_rf_impl<QT, kSM, false, false>(W, N, K, T, qx, dx, sx8, y, split_scratch,
                                                  stream);
        return;
    }
    if (two_n)
        launch_rf_impl<QT, kSM, true, true>(W, N, K, T, qx, dx, sx8, y, split_scratch,
                                            stream);
    else
        launch_rf_impl<QT, kSM, false, true>(W, N, K, T, qx, dx, sx8, y, split_scratch,
                                             stream);
}

}  // namespace fsr
}  // namespace mg
