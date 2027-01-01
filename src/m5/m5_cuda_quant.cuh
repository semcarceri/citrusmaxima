#pragma once
// Mistral 5 Nano (NemoChonk) CUDA quantization kernels: exact GGUF block
// decode for F32/F16/BF16/Q8_0/Q4_K/IQ2_XXS/IQ2_S/IQ3_XXS/IQ3_S/IQ4_XS.
// Every 256-element IQ/Q4_K block is decoded by the 32 lanes of a warp: lane
// t decodes the 8 contiguous elements [8t, 8t+8) (the layouts below all satisfy
// this mapping, see m5_quant.cpp for the scalar reference). Q8_0 has 32-element
// blocks: lane t decodes element t (chunk size 1).
#include "m5/m5_quant.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace m5 {
namespace cu {

// Device-side copies of the GGUF IQ codebooks (filled by m5_init_quant_tables).
__device__ uint64_t d_iq2xxs_grid[256];
__device__ uint64_t d_iq2xs_grid[512];
__device__ uint64_t d_iq2s_grid[1024];
__device__ uint32_t d_iq3xxs_grid[256];
__device__ uint32_t d_iq3s_grid[512];
__device__ uint8_t d_ksigns_iq2xs[128];
__device__ int8_t d_kvalues_iq4nl[16];

__device__ __forceinline__ float fp16_ld(const uint8_t* p) {
    uint16_t u;
    memcpy(&u, p, 2);
    return __half2float(__ushort_as_half(u));
}

// Load the 12 Q4_K scale bytes cooperatively (one LDG.U8 per warp) and
// extract the two 6-bit (scale,min) values needed by lane's subblock sb.
__device__ __forceinline__ void q4k_scales(const uint8_t* sc, int lane, int sb,
                                            uint8_t& d_scale, uint8_t& m_) {
    uint32_t sv = 0;
    if (lane < 12) sv = uint32_t(sc[lane]);
    const int sb_p4 = sb + 4;
    const int sb_m4 = (sb >= 4) ? (sb - 4) : 0;
    const uint32_t b_sb = __shfl_sync(0xffffffffu, sv, sb);
    const uint32_t b_p4 = __shfl_sync(0xffffffffu, sv, sb_p4);
    const uint32_t b_m4 = __shfl_sync(0xffffffffu, sv, sb_m4);
    if (sb < 4) {
        d_scale = uint8_t(b_sb & 63);
        m_ = uint8_t(b_p4 & 63);
    } else {
        d_scale = uint8_t((b_p4 & 0xF) | ((b_m4 >> 6) << 4));
        m_ = uint8_t((b_p4 >> 4) | ((b_sb >> 6) << 4));
    }
}

__device__ __forceinline__ uint32_t ld_u32(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) |
           (uint32_t(p[3]) << 24);
}

__device__ __forceinline__ float sgn_bit(uint32_t signs, int bit) {
    return (signs & (1u << bit)) ? -1.f : 1.f;
}

__device__ __forceinline__ float clamp_relu2_scalar(float x) {
    float c = 16.0f * tanhf(x / 16.0f);
    if (c < 0.0f) c = 0.0f;
    return c * c;
}

template <int TYPE>
struct BlockInfo;

template <>
struct BlockInfo<T_Q8_0> {
    static constexpr int kElems = 32;
    static constexpr int kBytes = 34;
    static constexpr int kChunk = 1;
};
template <>
struct BlockInfo<T_Q4_K> {
    static constexpr int kElems = 256;
    static constexpr int kBytes = 144;
    static constexpr int kChunk = 8;
};
template <>
struct BlockInfo<T_IQ2_XXS> {
    static constexpr int kElems = 256;
    static constexpr int kBytes = 66;
    static constexpr int kChunk = 8;
};
template <>
struct BlockInfo<T_IQ2_XS> {
    static constexpr int kElems = 256;
    static constexpr int kBytes = 74;
    static constexpr int kChunk = 8;
};
template <>
struct BlockInfo<T_IQ2_S> {
    static constexpr int kElems = 256;
    static constexpr int kBytes = 82;
    static constexpr int kChunk = 8;
};
template <>
struct BlockInfo<T_IQ3_XXS> {
    static constexpr int kElems = 256;
    static constexpr int kBytes = 98;
    static constexpr int kChunk = 8;
};
template <>
struct BlockInfo<T_IQ3_S> {
    static constexpr int kElems = 256;
    static constexpr int kBytes = 110;
    static constexpr int kChunk = 8;
};
template <>
struct BlockInfo<T_IQ4_XS> {
    static constexpr int kElems = 256;
    static constexpr int kBytes = 136;
    static constexpr int kChunk = 8;
};

// Decode lane's elements of one block (out[0..kChunk)). Matches the exact
// dequant in src/m5/m5_quant.cpp.
template <int TYPE>
__device__ __forceinline__ void decode_lane(const uint8_t* p, int lane, float* out);

template <>
__device__ __forceinline__ void decode_lane<T_Q8_0>(const uint8_t* p, int lane, float* out) {
    const float d = fp16_ld(p);
    out[0] = d * float(int8_t(p[2 + lane]));
}

template <>
__device__ __forceinline__ void decode_lane<T_Q4_K>(const uint8_t* p, int lane, float* out) {
    const float d = fp16_ld(p);
    const float dmin = fp16_ld(p + 2);
    const uint8_t* sc = p + 4;
    const uint8_t* qs = p + 16;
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
__device__ __forceinline__ void decode_lane<T_IQ2_XXS>(const uint8_t* p, int lane, float* out) {
    const float d = fp16_ld(p);
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const uint8_t* aux8 = p + 2 + 8 * ib32;
    const uint8_t idx = aux8[l];
    uint16_t a0, a1;
    memcpy(&a0, aux8 + 4, 2);
    memcpy(&a1, aux8 + 6, 2);
    const uint32_t aux1 = uint32_t(a0) | (uint32_t(a1) << 16);
    const float db = d * (0.5f + float(aux1 >> 28)) * 0.25f;
    const uint32_t signs = __ldg(&d_ksigns_iq2xs[(aux1 >> (7 * l)) & 127]);
    const uint32_t* gp = reinterpret_cast<const uint32_t*>(&d_iq2xxs_grid[idx]);
    const uint32_t g0 = __ldg(gp);
    const uint32_t g1 = __ldg(gp + 1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        out[j] = db * float((g0 >> (8 * j)) & 0xff) * sgn_bit(signs, j);
        out[j + 4] = db * float((g1 >> (8 * j)) & 0xff) * sgn_bit(signs, j + 4);
    }
}

template <>
__device__ __forceinline__ void decode_lane<T_IQ2_XS>(const uint8_t* p, int lane, float* out) {
    const float d = fp16_ld(p);
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    uint16_t qs16;
    memcpy(&qs16, p + 2 + 2 * lane, 2);
    const int idx = int(qs16 & 511u);
    const uint32_t sidx = uint32_t(qs16) >> 9;
    const uint8_t sc = p[66 + ib32];
    const float dl = d * (0.5f + float((l < 2) ? (sc & 0xf) : (sc >> 4))) * 0.25f;
    const uint32_t sgn = sidx | ((__popc(sidx) & 1u) << 7);
    const uint32_t* gp = reinterpret_cast<const uint32_t*>(&d_iq2xs_grid[idx]);
    const uint32_t g0 = __ldg(gp);
    const uint32_t g1 = __ldg(gp + 1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        out[j] = dl * float((g0 >> (8 * j)) & 0xff) * sgn_bit(sgn, j);
        out[j + 4] = dl * float((g1 >> (8 * j)) & 0xff) * sgn_bit(sgn, j + 4);
    }
}

template <>
__device__ __forceinline__ void decode_lane<T_IQ2_S>(const uint8_t* p, int lane, float* out) {
    const float d = fp16_ld(p);
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const uint8_t* qs = p + 2;
    const uint8_t* qh = p + 66;
    const uint8_t* scales = p + 74;
    const uint8_t* signs = qs + 32;
    const int idx = int(qs[4 * ib32 + l]) | ((int(qh[ib32]) << (8 - 2 * l)) & 0x300);
    const uint8_t sc = scales[ib32];
    const float dl = d * (0.5f + float((l < 2) ? (sc & 0xf) : (sc >> 4))) * 0.25f;
    const uint32_t sgn = signs[4 * ib32 + l];
    const uint32_t* gp = reinterpret_cast<const uint32_t*>(&d_iq2s_grid[idx]);
    const uint32_t g0 = __ldg(gp);
    const uint32_t g1 = __ldg(gp + 1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        out[j] = dl * float((g0 >> (8 * j)) & 0xff) * sgn_bit(sgn, j);
        out[j + 4] = dl * float((g1 >> (8 * j)) & 0xff) * sgn_bit(sgn, j + 4);
    }
}

template <>
__device__ __forceinline__ void decode_lane<T_IQ3_XXS>(const uint8_t* p, int lane, float* out) {
    const float d = fp16_ld(p);
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    uint16_t a0, a1;
    memcpy(&a0, p + 66 + 4 * ib32, 2);
    memcpy(&a1, p + 68 + 4 * ib32, 2);
    const uint32_t aux = uint32_t(a0) | (uint32_t(a1) << 16);
    const float db = d * (0.5f + float(aux >> 28)) * 0.5f;
    const uint32_t signs = __ldg(&d_ksigns_iq2xs[(aux >> (7 * l)) & 127]);
    const uint8_t* qs = p + 2 + 8 * ib32;
    const uint32_t g1 = __ldg(&d_iq3xxs_grid[qs[2 * l]]);
    const uint32_t g2 = __ldg(&d_iq3xxs_grid[qs[2 * l + 1]]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        out[j] = db * float((g1 >> (8 * j)) & 0xff) * sgn_bit(signs, j);
        out[j + 4] = db * float((g2 >> (8 * j)) & 0xff) * sgn_bit(signs, j + 4);
    }
}

template <>
__device__ __forceinline__ void decode_lane<T_IQ3_S>(const uint8_t* p, int lane, float* out) {
    const float d = fp16_ld(p);
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const uint8_t* qs = p + 2;
    const uint8_t* qh = p + 66;
    const uint8_t* signs = p + 74;
    const uint8_t* scales = p + 106;
    const int qoff = 2 * lane;
    uint16_t q01;
    memcpy(&q01, qs + qoff, 2);
    const uint8_t q0 = uint8_t(q01 & 0xFF), q1 = uint8_t(q01 >> 8);
    const int qhval = qh[ib32];
    const uint8_t sgn = signs[lane];
    const uint8_t sc = scales[ib32 >> 1];
    const int sel = (ib32 & 1) ? (sc >> 4) : (sc & 0xf);
    const float db = d * float(1 + 2 * sel);
    const uint32_t g1 = __ldg(&d_iq3s_grid[int(q0) | ((qhval << (8 - 2 * l)) & 256)]);
    const uint32_t g2 = __ldg(&d_iq3s_grid[int(q1) | ((qhval << (7 - 2 * l)) & 256)]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        out[j] = db * float((g1 >> (8 * j)) & 0xff) * sgn_bit(sgn, j);
        out[j + 4] = db * float((g2 >> (8 * j)) & 0xff) * sgn_bit(sgn, j + 4);
    }
}

template <>
__device__ __forceinline__ void decode_lane<T_IQ4_XS>(const uint8_t* p, int lane, float* out) {
    const float d = fp16_ld(p);
    const uint16_t sh = uint16_t(p[2]) | (uint16_t(p[3]) << 8);
    const uint8_t* sl = p + 4;
    const int ib = lane >> 2;
    const int off = (lane & 3) * 8;
    const int ls = ((sl[ib >> 1] >> (4 * (ib & 1))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4);
    const float dl = d * float(ls - 32);
    const uint8_t* qs = p + 8 + ib * 16 + (off & 8);
    const int hi = (off >= 16) ? 1 : 0;
    uint64_t q8;
    memcpy(&q8, qs, 8);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t b = uint32_t(q8 >> (8 * k)) & 0xFFu;
        const int nib = hi ? int(b >> 4) : int(b & 0xF);
        out[k] = dl * float(__ldg(&d_kvalues_iq4nl[nib]));
    }
}

template <int TYPE>
__device__ __forceinline__ float quant_block_dot(const uint8_t* p, const float* x, int lane) {
    constexpr int kChunk = BlockInfo<TYPE>::kChunk;
    float v[kChunk];
    decode_lane<TYPE>(p, lane, v);
    const float* xp = x + lane * kChunk;
    if constexpr (kChunk == 8) {
        const float4 a = *reinterpret_cast<const float4*>(xp);
        const float4 c = *reinterpret_cast<const float4*>(xp + 4);
        float acc = 0.f;
        acc = fmaf(v[0], a.x, acc);
        acc = fmaf(v[1], a.y, acc);
        acc = fmaf(v[2], a.z, acc);
        acc = fmaf(v[3], a.w, acc);
        acc = fmaf(v[4], c.x, acc);
        acc = fmaf(v[5], c.y, acc);
        acc = fmaf(v[6], c.z, acc);
        acc = fmaf(v[7], c.w, acc);
        return acc;
    } else {
        return __fmul_rn(v[0], xp[0]);
    }
}

__device__ __forceinline__ void load_x8(const float* x, int lane, float xv[8]) {
    const float* xp = x + lane * 8;
    const float4 a = *reinterpret_cast<const float4*>(xp);
    const float4 c = *reinterpret_cast<const float4*>(xp + 4);
    xv[0] = a.x; xv[1] = a.y; xv[2] = a.z; xv[3] = a.w;
    xv[4] = c.x; xv[5] = c.y; xv[6] = c.z; xv[7] = c.w;
}

// Specialized block dots factor the per-lane block scale out of the 8-value
// accumulation (saves one multiply per element vs decode-then-dot).
template <>
__device__ __forceinline__ float quant_block_dot<T_Q4_K>(const uint8_t* p, const float* x,
                                                         int lane) {
    const float d = fp16_ld(p);
    const float dmin = fp16_ld(p + 2);
    const uint8_t* sc = p + 4;
    const uint8_t* qs = p + 16;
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
    uint64_t q8;
    memcpy(&q8, qs + (sb >> 1) * 32 + off, 8);
    const uint32_t w0 = uint32_t(q8), w1 = uint32_t(q8 >> 32);
    const uint32_t shiftb = 4u * uint32_t(sb & 1);
    float xv[8];
    load_x8(x, lane, xv);
    const float sx = ((xv[0] + xv[1]) + (xv[2] + xv[3])) +
                     ((xv[4] + xv[5]) + (xv[6] + xv[7]));
    float dot = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t v0 = (w0 >> (8 * j + shiftb)) & 0xFu;
        const uint32_t v1 = (w1 >> (8 * j + shiftb)) & 0xFu;
        dot = fmaf(float(v0), xv[j], dot);
        dot = fmaf(float(v1), xv[j + 4], dot);
    }
    const float d1 = d * float(d_scale);
    const float m1 = dmin * float(m_);
    return fmaf(d1, dot, -m1 * sx);
}

template <>
__device__ __forceinline__ float quant_block_dot<T_IQ2_XXS>(const uint8_t* p, const float* x,
                                                            int lane) {
    const float d = fp16_ld(p);
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const uint8_t* aux8 = p + 2 + 8 * ib32;
    const uint8_t idx = aux8[l];
    uint16_t a0, a1;
    memcpy(&a0, aux8 + 4, 2);
    memcpy(&a1, aux8 + 6, 2);
    const uint32_t aux1 = uint32_t(a0) | (uint32_t(a1) << 16);
    const float db = d * (0.5f + float(aux1 >> 28)) * 0.25f;
    const uint32_t signs = __ldg(&d_ksigns_iq2xs[(aux1 >> (7 * l)) & 127]);
    const uint32_t* gp = reinterpret_cast<const uint32_t*>(&d_iq2xxs_grid[idx]);
    const uint32_t g0 = __ldg(gp);
    const uint32_t g1 = __ldg(gp + 1);
    float xv[8];
    load_x8(x, lane, xv);
    float dot = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float v0 = float((g0 >> (8 * j)) & 0xff) * sgn_bit(signs, j);
        const float v1 = float((g1 >> (8 * j)) & 0xff) * sgn_bit(signs, j + 4);
        dot = fmaf(v0, xv[j], dot);
        dot = fmaf(v1, xv[j + 4], dot);
    }
    return __fmul_rn(db, dot);
}

template <>
__device__ __forceinline__ float quant_block_dot<T_IQ2_S>(const uint8_t* p, const float* x,
                                                          int lane) {
    const float d = fp16_ld(p);
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const uint8_t* qs = p + 2;
    const uint8_t* qh = p + 66;
    const uint8_t* scales = p + 74;
    const uint8_t* signs = qs + 32;
    const int idx = int(qs[4 * ib32 + l]) | ((int(qh[ib32]) << (8 - 2 * l)) & 0x300);
    const uint8_t sc = scales[ib32];
    const float dl = d * (0.5f + float((l < 2) ? (sc & 0xf) : (sc >> 4))) * 0.25f;
    const uint32_t sgn = signs[4 * ib32 + l];
    const uint32_t* gp = reinterpret_cast<const uint32_t*>(&d_iq2s_grid[idx]);
    const uint32_t g0 = __ldg(gp);
    const uint32_t g1 = __ldg(gp + 1);
    float xv[8];
    load_x8(x, lane, xv);
    float dot = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float v0 = float((g0 >> (8 * j)) & 0xff) * sgn_bit(sgn, j);
        const float v1 = float((g1 >> (8 * j)) & 0xff) * sgn_bit(sgn, j + 4);
        dot = fmaf(v0, xv[j], dot);
        dot = fmaf(v1, xv[j + 4], dot);
    }
    return __fmul_rn(dl, dot);
}

template <>
__device__ __forceinline__ float quant_block_dot<T_IQ3_XXS>(const uint8_t* p, const float* x,
                                                            int lane) {
    const float d = fp16_ld(p);
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    uint16_t a0, a1;
    memcpy(&a0, p + 66 + 4 * ib32, 2);
    memcpy(&a1, p + 68 + 4 * ib32, 2);
    const uint32_t aux = uint32_t(a0) | (uint32_t(a1) << 16);
    const float db = d * (0.5f + float(aux >> 28)) * 0.5f;
    const uint32_t signs = __ldg(&d_ksigns_iq2xs[(aux >> (7 * l)) & 127]);
    const uint8_t* qs = p + 2 + 8 * ib32;
    const uint32_t g1 = __ldg(&d_iq3xxs_grid[qs[2 * l]]);
    const uint32_t g2 = __ldg(&d_iq3xxs_grid[qs[2 * l + 1]]);
    float xv[8];
    load_x8(x, lane, xv);
    float dot = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float v0 = float((g1 >> (8 * j)) & 0xff) * sgn_bit(signs, j);
        const float v1 = float((g2 >> (8 * j)) & 0xff) * sgn_bit(signs, j + 4);
        dot = fmaf(v0, xv[j], dot);
        dot = fmaf(v1, xv[j + 4], dot);
    }
    return __fmul_rn(db, dot);
}

template <>
__device__ __forceinline__ float quant_block_dot<T_IQ3_S>(const uint8_t* p, const float* x,
                                                          int lane) {
    const float d = fp16_ld(p);
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const uint8_t* qs = p + 2;
    const uint8_t* qh = p + 66;
    const uint8_t* signs = p + 74;
    const uint8_t* scales = p + 106;
    uint16_t q01;
    memcpy(&q01, qs + 2 * lane, 2);
    const uint8_t q0 = uint8_t(q01 & 0xFF), q1 = uint8_t(q01 >> 8);
    const int qhval = qh[ib32];
    const uint8_t sgn = signs[lane];
    const uint8_t sc = scales[ib32 >> 1];
    const int sel = (ib32 & 1) ? (sc >> 4) : (sc & 0xf);
    const float db = d * float(1 + 2 * sel);
    const uint32_t g1 = __ldg(&d_iq3s_grid[int(q0) | ((qhval << (8 - 2 * l)) & 256)]);
    const uint32_t g2 = __ldg(&d_iq3s_grid[int(q1) | ((qhval << (7 - 2 * l)) & 256)]);
    float xv[8];
    load_x8(x, lane, xv);
    float dot = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float v0 = float((g1 >> (8 * j)) & 0xff) * sgn_bit(sgn, j);
        const float v1 = float((g2 >> (8 * j)) & 0xff) * sgn_bit(sgn, j + 4);
        dot = fmaf(v0, xv[j], dot);
        dot = fmaf(v1, xv[j + 4], dot);
    }
    return __fmul_rn(db, dot);
}

template <>
__device__ __forceinline__ float quant_block_dot<T_IQ4_XS>(const uint8_t* p, const float* x,
                                                           int lane) {
    const float d = fp16_ld(p);
    const uint16_t sh = uint16_t(p[2]) | (uint16_t(p[3]) << 8);
    const uint8_t* sl = p + 4;
    const int ib = lane >> 2;
    const int off = (lane & 3) * 8;
    const int ls = ((sl[ib >> 1] >> (4 * (ib & 1))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4);
    const float dl = d * float(ls - 32);
    const uint8_t* qs = p + 8 + ib * 16 + (off & 8);
    const int hi = (off >= 16) ? 1 : 0;
    uint64_t q8;
    memcpy(&q8, qs, 8);
    float xv[8];
    load_x8(x, lane, xv);
    float dot = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t b = uint32_t(q8 >> (8 * k)) & 0xFFu;
        const int nib = hi ? int(b >> 4) : int(b & 0xF);
        dot = fmaf(float(__ldg(&d_kvalues_iq4nl[nib])), xv[k], dot);
    }
    return __fmul_rn(dl, dot);
}

// Exact batched block dot for two weight rows and TT tokens: decodes each
// row's block once and reproduces the single-token quant_block_dot<TYPE>
// arithmetic order bit-for-bit for every token.
template <int TYPE, int TT>
__device__ __forceinline__ void quant_block_dot_pair(
    const uint8_t* p0, const uint8_t* p1, const float* xb, int64_t x_stride,
    int lane, bool has1, float* out0, float* out1);

template <int TT>
__device__ __forceinline__ void quant_block_dot_pair_q8(
    const uint8_t* p0, const uint8_t* p1, const float* xb, int64_t x_stride,
    int lane, bool has1, float* out0, float* out1) {
    const float d0 = fp16_ld(p0);
    const float v0 = d0 * float(int8_t(p0[2 + lane]));
    float v1 = 0.f;
    if (has1) {
        const float d1 = fp16_ld(p1);
        v1 = d1 * float(int8_t(p1[2 + lane]));
    }
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        const float* xp = xb + int64_t(t) * x_stride;
        out0[t] = __fmul_rn(v0, xp[lane]);
        if (has1) out1[t] = __fmul_rn(v1, xp[lane]);
    }
}

template <int TT>
__device__ __forceinline__ void quant_block_dot_pair_q4k(
    const uint8_t* p0, const uint8_t* p1, const float* xb, int64_t x_stride,
    int lane, bool has1, float* out0, float* out1) {
    auto prep = [&](const uint8_t* p, float& d1, float& m1, uint32_t& w0,
                    uint32_t& w1, uint32_t& shiftb) {
        const float d = fp16_ld(p);
        const float dmin = fp16_ld(p + 2);
        const uint8_t* sc = p + 4;
        const uint8_t* qs = p + 16;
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
        uint64_t q8;
        memcpy(&q8, qs + (sb >> 1) * 32 + off, 8);
        w0 = uint32_t(q8); w1 = uint32_t(q8 >> 32);
        shiftb = 4u * uint32_t(sb & 1);
        d1 = d * float(d_scale);
        m1 = dmin * float(m_);
    };
    float d10, m10, d11 = 0.f, m11 = 0.f;
    uint32_t w00, w10, sh0, w01 = 0, w11 = 0, sh1 = 0;
    prep(p0, d10, m10, w00, w10, sh0);
    if (has1) prep(p1, d11, m11, w01, w11, sh1);
    // Decode nibbles to floats once for all TT tokens.
    float wv0[8], wv1[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        wv0[j] = float((w00 >> (8 * j + sh0)) & 0xFu);
        wv0[j + 4] = float((w10 >> (8 * j + sh0)) & 0xFu);
        if (has1) {
            wv1[j] = float((w01 >> (8 * j + sh1)) & 0xFu);
            wv1[j + 4] = float((w11 >> (8 * j + sh1)) & 0xFu);
        }
    }
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        const float* x = xb + int64_t(t) * x_stride;
        float xv[8];
        load_x8(x, lane, xv);
        const float sx = ((xv[0] + xv[1]) + (xv[2] + xv[3])) +
                         ((xv[4] + xv[5]) + (xv[6] + xv[7]));
        float dot0 = 0.f, dot1 = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            dot0 = fmaf(wv0[j], xv[j], dot0);
            dot0 = fmaf(wv0[j + 4], xv[j + 4], dot0);
            if (has1) {
                dot1 = fmaf(wv1[j], xv[j], dot1);
                dot1 = fmaf(wv1[j + 4], xv[j + 4], dot1);
            }
        }
        out0[t] = fmaf(d10, dot0, -m10 * sx);
        if (has1) out1[t] = fmaf(d11, dot1, -m11 * sx);
    }
}

template <int TT>
__device__ __forceinline__ void quant_block_dot_pair_iq2xxs(
    const uint8_t* p0, const uint8_t* p1, const float* xb, int64_t x_stride,
    int lane, bool has1, float* out0, float* out1) {
    struct Dec { float db; uint32_t signs, g0, g1; };
    auto dec = [&](const uint8_t* p) {
        Dec r{};
        const float d = fp16_ld(p);
        const int ib32 = lane >> 2;
        const int l = lane & 3;
        const uint8_t* aux8 = p + 2 + 8 * ib32;
        const uint8_t idx = aux8[l];
        uint16_t a0, a1;
        memcpy(&a0, aux8 + 4, 2);
        memcpy(&a1, aux8 + 6, 2);
        const uint32_t aux1 = uint32_t(a0) | (uint32_t(a1) << 16);
        r.db = d * (0.5f + float(aux1 >> 28)) * 0.25f;
        r.signs = __ldg(&d_ksigns_iq2xs[(aux1 >> (7 * l)) & 127]);
        const uint32_t* gp = reinterpret_cast<const uint32_t*>(&d_iq2xxs_grid[idx]);
        r.g0 = __ldg(gp); r.g1 = __ldg(gp + 1);
        return r;
    };
    const Dec a = dec(p0);
    Dec b{};
    if (has1) b = dec(p1);
    float av[8], bv[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        av[j] = float((a.g0 >> (8 * j)) & 0xff) * sgn_bit(a.signs, j);
        av[j + 4] = float((a.g1 >> (8 * j)) & 0xff) * sgn_bit(a.signs, j + 4);
        if (has1) {
            bv[j] = float((b.g0 >> (8 * j)) & 0xff) * sgn_bit(b.signs, j);
            bv[j + 4] = float((b.g1 >> (8 * j)) & 0xff) * sgn_bit(b.signs, j + 4);
        }
    }
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        float xv[8];
        load_x8(xb + int64_t(t) * x_stride, lane, xv);
        float dot0 = 0.f, dot1 = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            dot0 = fmaf(av[j], xv[j], dot0);
            dot0 = fmaf(av[j + 4], xv[j + 4], dot0);
            if (has1) {
                dot1 = fmaf(bv[j], xv[j], dot1);
                dot1 = fmaf(bv[j + 4], xv[j + 4], dot1);
            }
        }
        out0[t] = __fmul_rn(a.db, dot0);
        if (has1) out1[t] = __fmul_rn(b.db, dot1);
    }
}

template <int TT>
__device__ __forceinline__ void quant_block_dot_pair_iq2xs(
    const uint8_t* p0, const uint8_t* p1, const float* xb, int64_t x_stride,
    int lane, bool has1, float* out0, float* out1) {
    struct Dec { float dl; uint32_t sgn, g0, g1; };
    auto dec = [&](const uint8_t* p) {
        Dec r{};
        const float d = fp16_ld(p);
        const int ib32 = lane >> 2;
        const int l = lane & 3;
        uint16_t qs16;
        memcpy(&qs16, p + 2 + 2 * lane, 2);
        const int idx = int(qs16 & 511u);
        const uint32_t sidx = uint32_t(qs16) >> 9;
        const uint8_t sc = p[66 + ib32];
        r.dl = d * (0.5f + float((l < 2) ? (sc & 0xf) : (sc >> 4))) * 0.25f;
        r.sgn = sidx | ((__popc(sidx) & 1u) << 7);
        const uint32_t* gp = reinterpret_cast<const uint32_t*>(&d_iq2xs_grid[idx]);
        r.g0 = __ldg(gp);
        r.g1 = __ldg(gp + 1);
        return r;
    };
    const Dec a = dec(p0);
    Dec b{};
    if (has1) b = dec(p1);
    float av[8], bv[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        av[j] = float((a.g0 >> (8 * j)) & 0xff) * sgn_bit(a.sgn, j);
        av[j + 4] = float((a.g1 >> (8 * j)) & 0xff) * sgn_bit(a.sgn, j + 4);
        if (has1) {
            bv[j] = float((b.g0 >> (8 * j)) & 0xff) * sgn_bit(b.sgn, j);
            bv[j + 4] = float((b.g1 >> (8 * j)) & 0xff) * sgn_bit(b.sgn, j + 4);
        }
    }
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        float xv[8];
        load_x8(xb + int64_t(t) * x_stride, lane, xv);
        float dot0 = 0.f, dot1 = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            dot0 = fmaf(av[j], xv[j], dot0);
            dot0 = fmaf(av[j + 4], xv[j + 4], dot0);
            if (has1) {
                dot1 = fmaf(bv[j], xv[j], dot1);
                dot1 = fmaf(bv[j + 4], xv[j + 4], dot1);
            }
        }
        out0[t] = __fmul_rn(a.dl, dot0);
        if (has1) out1[t] = __fmul_rn(b.dl, dot1);
    }
}

template <int TT>
__device__ __forceinline__ void quant_block_dot_pair_iq2s(
    const uint8_t* p0, const uint8_t* p1, const float* xb, int64_t x_stride,
    int lane, bool has1, float* out0, float* out1) {
    struct Dec { float dl; uint32_t sgn, g0, g1; };
    auto dec = [&](const uint8_t* p) {
        Dec r{};
        const float d = fp16_ld(p);
        const int ib32 = lane >> 2;
        const int l = lane & 3;
        const uint8_t* qs = p + 2;
        const uint8_t* qh = p + 66;
        const uint8_t* scales = p + 74;
        const uint8_t* signs = qs + 32;
        const int idx = int(qs[4 * ib32 + l]) | ((int(qh[ib32]) << (8 - 2 * l)) & 0x300);
        const uint8_t sc = scales[ib32];
        r.dl = d * (0.5f + float((l < 2) ? (sc & 0xf) : (sc >> 4))) * 0.25f;
        r.sgn = signs[4 * ib32 + l];
        const uint32_t* gp = reinterpret_cast<const uint32_t*>(&d_iq2s_grid[idx]);
        r.g0 = __ldg(gp); r.g1 = __ldg(gp + 1);
        return r;
    };
    const Dec a = dec(p0);
    Dec b{};
    if (has1) b = dec(p1);
    float av[8], bv[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        av[j] = float((a.g0 >> (8 * j)) & 0xff) * sgn_bit(a.sgn, j);
        av[j + 4] = float((a.g1 >> (8 * j)) & 0xff) * sgn_bit(a.sgn, j + 4);
        if (has1) {
            bv[j] = float((b.g0 >> (8 * j)) & 0xff) * sgn_bit(b.sgn, j);
            bv[j + 4] = float((b.g1 >> (8 * j)) & 0xff) * sgn_bit(b.sgn, j + 4);
        }
    }
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        float xv[8];
        load_x8(xb + int64_t(t) * x_stride, lane, xv);
        float dot0 = 0.f, dot1 = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            dot0 = fmaf(av[j], xv[j], dot0);
            dot0 = fmaf(av[j + 4], xv[j + 4], dot0);
            if (has1) {
                dot1 = fmaf(bv[j], xv[j], dot1);
                dot1 = fmaf(bv[j + 4], xv[j + 4], dot1);
            }
        }
        out0[t] = __fmul_rn(a.dl, dot0);
        if (has1) out1[t] = __fmul_rn(b.dl, dot1);
    }
}

template <int TT>
__device__ __forceinline__ void quant_block_dot_pair_iq3xxs(
    const uint8_t* p0, const uint8_t* p1, const float* xb, int64_t x_stride,
    int lane, bool has1, float* out0, float* out1) {
    struct Dec { float db; uint32_t signs, g1, g2; };
    auto dec = [&](const uint8_t* p) {
        Dec r{};
        const float d = fp16_ld(p);
        const int ib32 = lane >> 2;
        const int l = lane & 3;
        uint16_t a0, a1;
        memcpy(&a0, p + 66 + 4 * ib32, 2);
        memcpy(&a1, p + 68 + 4 * ib32, 2);
        const uint32_t aux = uint32_t(a0) | (uint32_t(a1) << 16);
        r.db = d * (0.5f + float(aux >> 28)) * 0.5f;
        r.signs = __ldg(&d_ksigns_iq2xs[(aux >> (7 * l)) & 127]);
        const uint8_t* qs = p + 2 + 8 * ib32;
        r.g1 = __ldg(&d_iq3xxs_grid[qs[2 * l]]);
        r.g2 = __ldg(&d_iq3xxs_grid[qs[2 * l + 1]]);
        return r;
    };
    const Dec a = dec(p0);
    Dec b{};
    if (has1) b = dec(p1);
    float av[8], bv[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        av[j] = float((a.g1 >> (8 * j)) & 0xff) * sgn_bit(a.signs, j);
        av[j + 4] = float((a.g2 >> (8 * j)) & 0xff) * sgn_bit(a.signs, j + 4);
        if (has1) {
            bv[j] = float((b.g1 >> (8 * j)) & 0xff) * sgn_bit(b.signs, j);
            bv[j + 4] = float((b.g2 >> (8 * j)) & 0xff) * sgn_bit(b.signs, j + 4);
        }
    }
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        float xv[8];
        load_x8(xb + int64_t(t) * x_stride, lane, xv);
        float dot0 = 0.f, dot1 = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            dot0 = fmaf(av[j], xv[j], dot0);
            dot0 = fmaf(av[j + 4], xv[j + 4], dot0);
            if (has1) {
                dot1 = fmaf(bv[j], xv[j], dot1);
                dot1 = fmaf(bv[j + 4], xv[j + 4], dot1);
            }
        }
        out0[t] = __fmul_rn(a.db, dot0);
        if (has1) out1[t] = __fmul_rn(b.db, dot1);
    }
}

template <int TT>
__device__ __forceinline__ void quant_block_dot_pair_iq3s(
    const uint8_t* p0, const uint8_t* p1, const float* xb, int64_t x_stride,
    int lane, bool has1, float* out0, float* out1) {
    struct Dec { float db; uint32_t sgn, g1, g2; };
    auto dec = [&](const uint8_t* p) {
        Dec r{};
        const float d = fp16_ld(p);
        const int ib32 = lane >> 2;
        const int l = lane & 3;
        const uint8_t* qs = p + 2;
        const uint8_t* qh = p + 66;
        const uint8_t* signs = p + 74;
        const uint8_t* scales = p + 106;
        uint16_t q01;
        memcpy(&q01, qs + 2 * lane, 2);
        const uint8_t q0 = uint8_t(q01 & 0xFF), q1 = uint8_t(q01 >> 8);
        const int qhval = qh[ib32];
        r.sgn = signs[lane];
        const uint8_t sc = scales[ib32 >> 1];
        const int sel = (ib32 & 1) ? (sc >> 4) : (sc & 0xF);
        r.db = d * float(1 + 2 * sel);
        r.g1 = __ldg(&d_iq3s_grid[int(q0) | ((qhval << (8 - 2 * l)) & 256)]);
        r.g2 = __ldg(&d_iq3s_grid[int(q1) | ((qhval << (7 - 2 * l)) & 256)]);
        return r;
    };
    const Dec a = dec(p0);
    Dec b{};
    if (has1) b = dec(p1);
    float av[8], bv[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        av[j] = float((a.g1 >> (8 * j)) & 0xff) * sgn_bit(a.sgn, j);
        av[j + 4] = float((a.g2 >> (8 * j)) & 0xff) * sgn_bit(a.sgn, j + 4);
        if (has1) {
            bv[j] = float((b.g1 >> (8 * j)) & 0xff) * sgn_bit(b.sgn, j);
            bv[j + 4] = float((b.g2 >> (8 * j)) & 0xff) * sgn_bit(b.sgn, j + 4);
        }
    }
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        float xv[8];
        load_x8(xb + int64_t(t) * x_stride, lane, xv);
        float dot0 = 0.f, dot1 = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            dot0 = fmaf(av[j], xv[j], dot0);
            dot0 = fmaf(av[j + 4], xv[j + 4], dot0);
            if (has1) {
                dot1 = fmaf(bv[j], xv[j], dot1);
                dot1 = fmaf(bv[j + 4], xv[j + 4], dot1);
            }
        }
        out0[t] = __fmul_rn(a.db, dot0);
        if (has1) out1[t] = __fmul_rn(b.db, dot1);
    }
}

template <int TT>
__device__ __forceinline__ void quant_block_dot_pair_iq4xs(
    const uint8_t* p0, const uint8_t* p1, const float* xb, int64_t x_stride,
    int lane, bool has1, float* out0, float* out1) {
    struct Dec { float dl; uint64_t q8; int hi; };
    auto dec = [&](const uint8_t* p) {
        Dec r{};
        const float d = fp16_ld(p);
        const uint16_t sh = uint16_t(p[2]) | (uint16_t(p[3]) << 8);
        const uint8_t* sl = p + 4;
        const int ib = lane >> 2;
        const int off = (lane & 3) * 8;
        const int ls = ((sl[ib >> 1] >> (4 * (ib & 1))) & 0xf) |
                       (((sh >> (2 * ib)) & 3) << 4);
        r.dl = d * float(ls - 32);
        const uint8_t* qs = p + 8 + ib * 16 + (off & 8);
        r.hi = (off >= 16) ? 1 : 0;
        memcpy(&r.q8, qs, 8);
        return r;
    };
    const Dec a = dec(p0);
    Dec b{};
    if (has1) b = dec(p1);
    float av[8], bv[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t ba = uint32_t(a.q8 >> (8 * k)) & 0xFFu;
        const int niba = a.hi ? int(ba >> 4) : int(ba & 0xF);
        av[k] = float(__ldg(&d_kvalues_iq4nl[niba]));
        if (has1) {
            const uint32_t bb = uint32_t(b.q8 >> (8 * k)) & 0xFFu;
            const int nibb = b.hi ? int(bb >> 4) : int(bb & 0xF);
            bv[k] = float(__ldg(&d_kvalues_iq4nl[nibb]));
        }
    }
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        float xv[8];
        load_x8(xb + int64_t(t) * x_stride, lane, xv);
        float dot0 = 0.f, dot1 = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            dot0 = fmaf(av[k], xv[k], dot0);
            if (has1) dot1 = fmaf(bv[k], xv[k], dot1);
        }
        out0[t] = __fmul_rn(a.dl, dot0);
        if (has1) out1[t] = __fmul_rn(b.dl, dot1);
    }
}

#define M5_DEF_PAIR_DOT(TYPE, FN) \
template <int TT> \
__device__ __forceinline__ void quant_block_dot_pair<TYPE, TT>( \
    const uint8_t* p0, const uint8_t* p1, const float* xb, int64_t x_stride, \
    int lane, bool has1, float* out0, float* out1) { \
    FN<TT>(p0, p1, xb, x_stride, lane, has1, out0, out1); }
// Explicit specializations for each TYPE and TT=1..4
#define M5_DEF_PAIR_DOT_TT(TYPE, FN, TT) \
template <> \
__device__ __forceinline__ void quant_block_dot_pair<TYPE, TT>( \
    const uint8_t* p0, const uint8_t* p1, const float* xb, int64_t x_stride, \
    int lane, bool has1, float* out0, float* out1) { \
    FN<TT>(p0, p1, xb, x_stride, lane, has1, out0, out1); }
#define M5_DEF_PAIR_ALL(TYPE, FN) \
    M5_DEF_PAIR_DOT_TT(TYPE, FN, 1) M5_DEF_PAIR_DOT_TT(TYPE, FN, 2) \
    M5_DEF_PAIR_DOT_TT(TYPE, FN, 3) M5_DEF_PAIR_DOT_TT(TYPE, FN, 4)
M5_DEF_PAIR_ALL(T_Q8_0, quant_block_dot_pair_q8)
M5_DEF_PAIR_ALL(T_Q4_K, quant_block_dot_pair_q4k)
M5_DEF_PAIR_ALL(T_IQ2_XXS, quant_block_dot_pair_iq2xxs)
M5_DEF_PAIR_ALL(T_IQ2_XS, quant_block_dot_pair_iq2xs)
M5_DEF_PAIR_ALL(T_IQ2_S, quant_block_dot_pair_iq2s)
M5_DEF_PAIR_ALL(T_IQ3_XXS, quant_block_dot_pair_iq3xxs)
M5_DEF_PAIR_ALL(T_IQ3_S, quant_block_dot_pair_iq3s)
M5_DEF_PAIR_ALL(T_IQ4_XS, quant_block_dot_pair_iq4xs)

// Warp-per-row quantized GEMV: y[row] = alpha * dot(W[row], x) + beta*y[row].
// K must be a multiple of the type's block element count (all model matrices
// satisfy this; verified in launch dispatch). ACT fuses clamped_relu2 on the
// output (FFN / shared-expert / routed-expert up projections).
template <int TYPE, bool ACT = false>
__global__ void __launch_bounds__(256) quant_gemv_kernel(
    const uint8_t* __restrict__ W, int64_t K, int64_t N, uint64_t row_bytes,
    const float* __restrict__ x, float* __restrict__ y, float alpha, float beta) {
    constexpr int BE = BlockInfo<TYPE>::kElems;
    constexpr int BB = BlockInfo<TYPE>::kBytes;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row = int64_t(blockIdx.x) * 8 + warp;
    if (row >= N) return;
    const uint8_t* wr = W + uint64_t(row) * row_bytes;
    const int64_t nb = K / BE;
    float acc0 = 0.f, acc1 = 0.f;
    int64_t b = 0;
    for (; b + 1 < nb; b += 2) {
        acc0 += quant_block_dot<TYPE>(wr + b * BB, x + b * BE, lane);
        acc1 += quant_block_dot<TYPE>(wr + (b + 1) * BB, x + (b + 1) * BE, lane);
    }
    if (b < nb) acc0 += quant_block_dot<TYPE>(wr + b * BB, x + b * BE, lane);
    float acc = acc0 + acc1;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) {
        if constexpr (ACT) acc = clamp_relu2_scalar(acc);
        float v = alpha * acc;
        if (beta != 0.f) v += beta * y[row];
        y[row] = v;
    }
}

// Dequantize a contiguous row of `K` elements (K multiple of block elems) into
// float out; used by the CPU-vs-GPU dequant self-test.
template <int TYPE>
__global__ void __launch_bounds__(32) quant_dequant_kernel(const uint8_t* __restrict__ src,
                                                           float* __restrict__ dst) {
    constexpr int BE = BlockInfo<TYPE>::kElems;
    constexpr int BB = BlockInfo<TYPE>::kBytes;
    constexpr int kChunk = BlockInfo<TYPE>::kChunk;
    const int lane = threadIdx.x;
    const uint8_t* p = src + uint64_t(blockIdx.x) * BB;
    float v[kChunk];
    decode_lane<TYPE>(p, lane, v);
    float* out = dst + uint64_t(blockIdx.x) * BE + lane * kChunk;
#pragma unroll
    for (int i = 0; i < kChunk; ++i) out[i] = v[i];
}

// ---------------------------------------------------------------------------
// Unquantized (F32 / F16 / BF16) warp-per-row GEMV.
// ---------------------------------------------------------------------------
enum DenseKind { kDenseF32 = 0, kDenseF16 = 1, kDenseBF16 = 2 };

template <int DK, bool ACT = false>
__global__ void __launch_bounds__(256) dense_gemv_kernel(
    const uint8_t* __restrict__ W, int64_t K, int64_t N, uint64_t row_bytes,
    const float* __restrict__ x, float* __restrict__ y, float alpha, float beta) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row = int64_t(blockIdx.x) * 8 + warp;
    if (row >= N) return;
    const uint8_t* wr = W + uint64_t(row) * row_bytes;
    float acc = 0.f;
    if constexpr (DK == kDenseF32) {
        const bool vec = ((reinterpret_cast<uintptr_t>(wr) & 15u) == 0) && ((K & 3) == 0);
        if (vec) {
            for (int64_t i = int64_t(lane) * 4; i < K; i += 128) {
                const float4 w = *reinterpret_cast<const float4*>(wr + size_t(i) * 4);
                const float4 xv = *reinterpret_cast<const float4*>(x + i);
                acc = fmaf(w.x, xv.x, acc);
                acc = fmaf(w.y, xv.y, acc);
                acc = fmaf(w.z, xv.z, acc);
                acc = fmaf(w.w, xv.w, acc);
            }
        } else {
            const float* wf = reinterpret_cast<const float*>(wr);
            for (int64_t i = lane; i < K; i += 32) acc = fmaf(wf[i], x[i], acc);
        }
    } else if constexpr (DK == kDenseBF16) {
        const bool vec = ((reinterpret_cast<uintptr_t>(wr) & 7u) == 0) && ((K & 3) == 0);
        if (vec) {
            for (int64_t i = int64_t(lane) * 4; i < K; i += 128) {
                const uint2 w = *reinterpret_cast<const uint2*>(wr + size_t(i) * 2);
                const float4 xv = *reinterpret_cast<const float4*>(x + i);
                acc = fmaf(__uint_as_float((w.x & 0xffffu) << 16), xv.x, acc);
                acc = fmaf(__uint_as_float(w.x & 0xffff0000u), xv.y, acc);
                acc = fmaf(__uint_as_float((w.y & 0xffffu) << 16), xv.z, acc);
                acc = fmaf(__uint_as_float(w.y & 0xffff0000u), xv.w, acc);
            }
        } else {
            for (int64_t i = lane; i < K; i += 32) {
                const uint16_t u = uint16_t(wr[2 * i]) | (uint16_t(wr[2 * i + 1]) << 8);
                acc = fmaf(__uint_as_float(uint32_t(u) << 16), x[i], acc);
            }
        }
    } else {  // F16
        const bool vec = ((reinterpret_cast<uintptr_t>(wr) & 7u) == 0) && ((K & 3) == 0);
        if (vec) {
            for (int64_t i = int64_t(lane) * 4; i < K; i += 128) {
                const uint2 w = *reinterpret_cast<const uint2*>(wr + size_t(i) * 2);
                const float4 xv = *reinterpret_cast<const float4*>(x + i);
                acc = fmaf(__half2float(__ushort_as_half(uint16_t(w.x & 0xffffu))), xv.x, acc);
                acc = fmaf(__half2float(__ushort_as_half(uint16_t(w.x >> 16))), xv.y, acc);
                acc = fmaf(__half2float(__ushort_as_half(uint16_t(w.y & 0xffffu))), xv.z, acc);
                acc = fmaf(__half2float(__ushort_as_half(uint16_t(w.y >> 16))), xv.w, acc);
            }
        } else {
            for (int64_t i = lane; i < K; i += 32) {
                const uint16_t u = uint16_t(wr[2 * i]) | (uint16_t(wr[2 * i + 1]) << 8);
                acc = fmaf(__half2float(__ushort_as_half(u)), x[i], acc);
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) {
        if constexpr (ACT) acc = clamp_relu2_scalar(acc);
        float v = alpha * acc;
        if (beta != 0.f) v += beta * y[row];
        y[row] = v;
    }
}


// Shared epilogue for batched GEMV: optional clamped_relu2, per-token add_vec
// (token-major [TT, N]), and optional fused hc wide-write into streams_b
// (token-major [TT, 3, stream_H]) using mix9/write3.
__device__ __forceinline__ void batch_gemv_epilogue(
    int t, int64_t row, int64_t N, float a, bool act, float* __restrict__ y,
    const float* __restrict__ add_vec, float* __restrict__ streams_b,
    const float* __restrict__ mix9, const float* __restrict__ write3,
    int stream_H) {
    if (act) a = clamp_relu2_scalar(a);
    if (add_vec) a += add_vec[int64_t(t) * N + row];
    y[int64_t(t) * N + row] = a;
    if (streams_b) {
        const int64_t H = stream_H;
        float* st = streams_b + int64_t(t) * 3 * H;
        const float s0 = st[row], s1 = st[H + row], s2 = st[2 * H + row];
        const float v = a;
        st[row] = mix9[0] * s0 + mix9[1] * s1 + mix9[2] * s2 + write3[0] * v;
        st[H + row] = mix9[3] * s0 + mix9[4] * s1 + mix9[5] * s2 + write3[1] * v;
        st[2 * H + row] = mix9[6] * s0 + mix9[7] * s1 + mix9[8] * s2 + write3[2] * v;
    }
}

// ---------------------------------------------------------------------------
// Batched (multi-token) GEMV: weight read once, TT tokens computed.
// x/y layout is token-major: x[t*K + i], y[t*N + row]. TT is compile-time;
// callers pad up to {1,2,4,8}.
// ---------------------------------------------------------------------------
template <int TYPE, int TT>
__global__ void __launch_bounds__(256) quant_gemv_batch_kernel(
    const uint8_t* __restrict__ W, int64_t K, int64_t N, uint64_t row_bytes,
    const float* __restrict__ x, float* __restrict__ y, bool act,
    const float* __restrict__ add_vec, float* __restrict__ streams_b,
    const float* __restrict__ mix9, const float* __restrict__ write3,
    int stream_H) {
    constexpr int BE = BlockInfo<TYPE>::kElems;
    constexpr int BB = BlockInfo<TYPE>::kBytes;
    constexpr int CH = BlockInfo<TYPE>::kChunk;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row = int64_t(blockIdx.x) * 8 + warp;
    if (row >= N) return;
    const uint8_t* wr = W + uint64_t(row) * row_bytes;
    const int64_t nb = K / BE;
    float acc[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) acc[t] = 0.f;
    for (int64_t b = 0; b < nb; ++b) {
        float v[CH];
        decode_lane<TYPE>(wr + b * BB, lane, v);
        const float* xb = x + b * BE + lane * CH;
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const float* xp = xb + int64_t(t) * K;
            if constexpr (CH == 8) {
                const float4 a = *reinterpret_cast<const float4*>(xp);
                const float4 c = *reinterpret_cast<const float4*>(xp + 4);
                float s = 0.f;
                s = fmaf(v[0], a.x, s); s = fmaf(v[1], a.y, s);
                s = fmaf(v[2], a.z, s); s = fmaf(v[3], a.w, s);
                s = fmaf(v[4], c.x, s); s = fmaf(v[5], c.y, s);
                s = fmaf(v[6], c.z, s); s = fmaf(v[7], c.w, s);
                acc[t] += s;
            } else {
                acc[t] += v[0] * xp[0];
            }
        }
    }
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        float a = acc[t];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
        if (lane == 0)
            batch_gemv_epilogue(t, row, N, a, act, y, add_vec, streams_b, mix9,
                                write3, stream_H);
    }
}

template <int DK, int TT>
__global__ void __launch_bounds__(256) dense_gemv_batch_kernel(
    const uint8_t* __restrict__ W, int64_t K, int64_t N, uint64_t row_bytes,
    const float* __restrict__ x, float* __restrict__ y, bool act,
    const float* __restrict__ add_vec, float* __restrict__ streams_b,
    const float* __restrict__ mix9, const float* __restrict__ write3,
    int stream_H) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row = int64_t(blockIdx.x) * 8 + warp;
    if (row >= N) return;
    const uint8_t* wr = W + uint64_t(row) * row_bytes;
    float acc[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) acc[t] = 0.f;
    if constexpr (DK == kDenseF32) {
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
    } else if constexpr (DK == kDenseBF16) {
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
    } else {  // F16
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
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        float a = acc[t];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
        if (lane == 0)
            batch_gemv_epilogue(t, row, N, a, act, y, add_vec, streams_b, mix9,
                                write3, stream_H);
    }
}


// Batched GEMV, two rows per warp (shares x loads across the row pair and
// increases ILP). Used for TT<=4 (decode/verify/MTP); grids are ceil(N/16).
template <int TYPE, int TT>
__global__ void __launch_bounds__(256) quant_gemv_batch_pair_kernel(
    const uint8_t* __restrict__ W, int64_t K, int64_t N, uint64_t row_bytes,
    const float* __restrict__ x, float* __restrict__ y, bool act,
    const float* __restrict__ add_vec, float* __restrict__ streams_b,
    const float* __restrict__ mix9, const float* __restrict__ write3,
    int stream_H, bool two_acc) {
    constexpr int BE = BlockInfo<TYPE>::kElems;
    constexpr int BB = BlockInfo<TYPE>::kBytes;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t r0 = (int64_t(blockIdx.x) * 8 + warp) * 2;
    if (r0 >= N) return;
    const bool has1 = (r0 + 1 < N);
    const uint8_t* wr0 = W + uint64_t(r0) * row_bytes;
    const uint8_t* wr1 = wr0 + row_bytes;
    const int64_t nb = K / BE;
    float acc0[TT], acc1[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) { acc0[t] = 0.f; acc1[t] = 0.f; }
    if (two_acc) {
        float a0[TT], a1[TT], b0[TT], b1[TT];
#pragma unroll
        for (int t = 0; t < TT; ++t) { a0[t] = 0.f; a1[t] = 0.f; b0[t] = 0.f; b1[t] = 0.f; }
        int64_t b = 0;
        for (; b + 1 < nb; b += 2) {
            float o00[TT], o01[TT], o10[TT], o11[TT];
            quant_block_dot_pair<TYPE, TT>(wr0 + b * BB, wr1 + b * BB, x + b * BE,
                                           K, lane, has1, o00, o01);
            quant_block_dot_pair<TYPE, TT>(wr0 + (b + 1) * BB, wr1 + (b + 1) * BB,
                                           x + (b + 1) * BE, K, lane, has1, o10, o11);
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                a0[t] += o00[t]; a1[t] += o01[t];
                b0[t] += o10[t]; b1[t] += o11[t];
            }
        }
        if (b < nb) {
            float o00[TT], o01[TT];
            quant_block_dot_pair<TYPE, TT>(wr0 + b * BB, wr1 + b * BB, x + b * BE,
                                           K, lane, has1, o00, o01);
#pragma unroll
            for (int t = 0; t < TT; ++t) { a0[t] += o00[t]; a1[t] += o01[t]; }
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            acc0[t] = a0[t] + b0[t];
            acc1[t] = a1[t] + b1[t];
        }
    } else {
        for (int64_t b = 0; b < nb; ++b) {
            float o0[TT], o1[TT];
            quant_block_dot_pair<TYPE, TT>(wr0 + b * BB, wr1 + b * BB, x + b * BE,
                                           K, lane, has1, o0, o1);
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                acc0[t] += o0[t];
                acc1[t] += o1[t];
            }
        }
    }
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        float a = acc0[t], b = acc1[t];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a += __shfl_xor_sync(0xffffffffu, a, off);
            if (has1) b += __shfl_xor_sync(0xffffffffu, b, off);
        }
        if (lane == 0) {
            batch_gemv_epilogue(t, r0, N, a, act, y, add_vec, streams_b, mix9,
                                write3, stream_H);
            if (has1)
                batch_gemv_epilogue(t, r0 + 1, N, b, act, y, add_vec, streams_b,
                                    mix9, write3, stream_H);
        }
    }
}

template <int DK, int TT>
__global__ void __launch_bounds__(256) dense_gemv_batch_pair_kernel(
    const uint8_t* __restrict__ W, int64_t K, int64_t N, uint64_t row_bytes,
    const float* __restrict__ x, float* __restrict__ y, bool act,
    const float* __restrict__ add_vec, float* __restrict__ streams_b,
    const float* __restrict__ mix9, const float* __restrict__ write3,
    int stream_H) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t r0 = (int64_t(blockIdx.x) * 8 + warp) * 2;
    if (r0 >= N) return;
    const bool has1 = (r0 + 1 < N);
    const uint8_t* wr0 = W + uint64_t(r0) * row_bytes;
    const uint8_t* wr1 = wr0 + row_bytes;
    float acc0[TT], acc1[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) { acc0[t] = 0.f; acc1[t] = 0.f; }
    if constexpr (DK == kDenseF32) {
        const float* wf0 = reinterpret_cast<const float*>(wr0);
        const float* wf1 = reinterpret_cast<const float*>(wr1);
        for (int64_t i = int64_t(lane) * 4; i < K; i += 128) {
            const float4 w0 = *reinterpret_cast<const float4*>(wf0 + i);
            const float4 w1 = has1 ? *reinterpret_cast<const float4*>(wf1 + i)
                                   : make_float4(0, 0, 0, 0);
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float4 xv = *reinterpret_cast<const float4*>(x + int64_t(t) * K + i);
                acc0[t] = fmaf(w0.x, xv.x, acc0[t]);
                acc0[t] = fmaf(w0.y, xv.y, acc0[t]);
                acc0[t] = fmaf(w0.z, xv.z, acc0[t]);
                acc0[t] = fmaf(w0.w, xv.w, acc0[t]);
                if (has1) {
                    acc1[t] = fmaf(w1.x, xv.x, acc1[t]);
                    acc1[t] = fmaf(w1.y, xv.y, acc1[t]);
                    acc1[t] = fmaf(w1.z, xv.z, acc1[t]);
                    acc1[t] = fmaf(w1.w, xv.w, acc1[t]);
                }
            }
        }
    } else if constexpr (DK == kDenseBF16) {
        for (int64_t i = int64_t(lane) * 4; i < K; i += 128) {
            const uint2 w0 = *reinterpret_cast<const uint2*>(wr0 + size_t(i) * 2);
            const uint2 w1 = has1 ? *reinterpret_cast<const uint2*>(wr1 + size_t(i) * 2)
                                  : make_uint2(0, 0);
            const float a0 = __uint_as_float((w0.x & 0xffffu) << 16);
            const float a1 = __uint_as_float(w0.x & 0xffff0000u);
            const float a2 = __uint_as_float((w0.y & 0xffffu) << 16);
            const float a3 = __uint_as_float(w0.y & 0xffff0000u);
            const float b0 = __uint_as_float((w1.x & 0xffffu) << 16);
            const float b1 = __uint_as_float(w1.x & 0xffff0000u);
            const float b2 = __uint_as_float((w1.y & 0xffffu) << 16);
            const float b3 = __uint_as_float(w1.y & 0xffff0000u);
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float4 xv = *reinterpret_cast<const float4*>(x + int64_t(t) * K + i);
                acc0[t] = fmaf(a0, xv.x, acc0[t]);
                acc0[t] = fmaf(a1, xv.y, acc0[t]);
                acc0[t] = fmaf(a2, xv.z, acc0[t]);
                acc0[t] = fmaf(a3, xv.w, acc0[t]);
                if (has1) {
                    acc1[t] = fmaf(b0, xv.x, acc1[t]);
                    acc1[t] = fmaf(b1, xv.y, acc1[t]);
                    acc1[t] = fmaf(b2, xv.z, acc1[t]);
                    acc1[t] = fmaf(b3, xv.w, acc1[t]);
                }
            }
        }
    } else {  // F16
        for (int64_t i = int64_t(lane) * 4; i < K; i += 128) {
            const uint2 w0 = *reinterpret_cast<const uint2*>(wr0 + size_t(i) * 2);
            const uint2 w1 = has1 ? *reinterpret_cast<const uint2*>(wr1 + size_t(i) * 2)
                                  : make_uint2(0, 0);
            const float a0 = __half2float(__ushort_as_half(uint16_t(w0.x & 0xffffu)));
            const float a1 = __half2float(__ushort_as_half(uint16_t(w0.x >> 16)));
            const float a2 = __half2float(__ushort_as_half(uint16_t(w0.y & 0xffffu)));
            const float a3 = __half2float(__ushort_as_half(uint16_t(w0.y >> 16)));
            const float b0 = __half2float(__ushort_as_half(uint16_t(w1.x & 0xffffu)));
            const float b1 = __half2float(__ushort_as_half(uint16_t(w1.x >> 16)));
            const float b2 = __half2float(__ushort_as_half(uint16_t(w1.y & 0xffffu)));
            const float b3 = __half2float(__ushort_as_half(uint16_t(w1.y >> 16)));
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float4 xv = *reinterpret_cast<const float4*>(x + int64_t(t) * K + i);
                acc0[t] = fmaf(a0, xv.x, acc0[t]);
                acc0[t] = fmaf(a1, xv.y, acc0[t]);
                acc0[t] = fmaf(a2, xv.z, acc0[t]);
                acc0[t] = fmaf(a3, xv.w, acc0[t]);
                if (has1) {
                    acc1[t] = fmaf(b0, xv.x, acc1[t]);
                    acc1[t] = fmaf(b1, xv.y, acc1[t]);
                    acc1[t] = fmaf(b2, xv.z, acc1[t]);
                    acc1[t] = fmaf(b3, xv.w, acc1[t]);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        float a = acc0[t], b = acc1[t];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a += __shfl_xor_sync(0xffffffffu, a, off);
            if (has1) b += __shfl_xor_sync(0xffffffffu, b, off);
        }
        if (lane == 0) {
            batch_gemv_epilogue(t, r0, N, a, act, y, add_vec, streams_b, mix9,
                                write3, stream_H);
            if (has1)
                batch_gemv_epilogue(t, r0 + 1, N, b, act, y, add_vec, streams_b,
                                    mix9, write3, stream_H);
        }
    }
}

// Split-K GEMV: SPLIT warps collaborate on one row; 8 warps/block => 8/SPLIT rows.
template <int TYPE, int SPLIT, bool ACT = false>
__global__ void __launch_bounds__(256) quant_gemv_split_kernel(
    const uint8_t* __restrict__ W, int64_t K, int64_t N, uint64_t row_bytes,
    const float* __restrict__ x, float* __restrict__ y, float alpha, float beta) {
    constexpr int BE = BlockInfo<TYPE>::kElems;
    constexpr int BB = BlockInfo<TYPE>::kBytes;
    constexpr int ROWS = 8 / SPLIT;
    __shared__ float red[ROWS][SPLIT];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int lr = warp / SPLIT;
    const int sp = warp - lr * SPLIT;
    const int64_t row = int64_t(blockIdx.x) * ROWS + lr;
    const int64_t nb = K / BE;
    float acc = 0.f;
    if (row < N) {
        const uint8_t* wr = W + uint64_t(row) * row_bytes;
        const int64_t b0 = (nb * sp) / SPLIT;
        const int64_t b1 = (nb * (sp + 1)) / SPLIT;
        for (int64_t b = b0; b < b1; ++b)
            acc += quant_block_dot<TYPE>(wr + b * BB, x + b * BE, lane);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) red[lr][sp] = acc;
    __syncthreads();
    if (sp == 0 && lane == 0 && row < N) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < SPLIT; ++i) s += red[lr][i];
        if (ACT) s = clamp_relu2_scalar(s);
        float v = alpha * s;
        if (beta != 0.f) v += beta * y[row];
        y[row] = v;
    }
}

template <int DK, int SPLIT, bool ACT = false>
__global__ void __launch_bounds__(256) dense_gemv_split_kernel(
    const uint8_t* __restrict__ W, int64_t K, int64_t N, uint64_t row_bytes,
    const float* __restrict__ x, float* __restrict__ y, float alpha, float beta) {
    constexpr int ROWS = 8 / SPLIT;
    __shared__ float red[ROWS][SPLIT];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int lr = warp / SPLIT;
    const int sp = warp - lr * SPLIT;
    const int64_t row = int64_t(blockIdx.x) * ROWS + lr;
    const int64_t chunks = K / 128;
    float acc = 0.f;
    if (row < N) {
        const uint8_t* wr = W + uint64_t(row) * row_bytes;
        const int64_t c0 = (chunks * sp) / SPLIT;
        const int64_t c1 = (chunks * (sp + 1)) / SPLIT;
        if constexpr (DK == kDenseF32) {
            const float* wf = reinterpret_cast<const float*>(wr);
            for (int64_t c = c0; c < c1; ++c) {
                const int64_t i = c * 128 + int64_t(lane) * 4;
                const float4 w = *reinterpret_cast<const float4*>(wf + i);
                const float4 xv = *reinterpret_cast<const float4*>(x + i);
                acc = fmaf(w.x, xv.x, acc);
                acc = fmaf(w.y, xv.y, acc);
                acc = fmaf(w.z, xv.z, acc);
                acc = fmaf(w.w, xv.w, acc);
            }
        } else if constexpr (DK == kDenseBF16) {
            for (int64_t c = c0; c < c1; ++c) {
                const int64_t i = c * 128 + int64_t(lane) * 4;
                const uint2 w = *reinterpret_cast<const uint2*>(wr + size_t(i) * 2);
                const float4 xv = *reinterpret_cast<const float4*>(x + i);
                acc = fmaf(__uint_as_float((w.x & 0xffffu) << 16), xv.x, acc);
                acc = fmaf(__uint_as_float(w.x & 0xffff0000u), xv.y, acc);
                acc = fmaf(__uint_as_float((w.y & 0xffffu) << 16), xv.z, acc);
                acc = fmaf(__uint_as_float(w.y & 0xffff0000u), xv.w, acc);
            }
        } else {
            for (int64_t c = c0; c < c1; ++c) {
                const int64_t i = c * 128 + int64_t(lane) * 4;
                const uint2 w = *reinterpret_cast<const uint2*>(wr + size_t(i) * 2);
                const float4 xv = *reinterpret_cast<const float4*>(x + i);
                acc = fmaf(__half2float(__ushort_as_half(uint16_t(w.x & 0xffffu))), xv.x, acc);
                acc = fmaf(__half2float(__ushort_as_half(uint16_t(w.x >> 16))), xv.y, acc);
                acc = fmaf(__half2float(__ushort_as_half(uint16_t(w.y & 0xffffu))), xv.z, acc);
                acc = fmaf(__half2float(__ushort_as_half(uint16_t(w.y >> 16))), xv.w, acc);
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) red[lr][sp] = acc;
    __syncthreads();
    if (sp == 0 && lane == 0 && row < N) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < SPLIT; ++i) s += red[lr][i];
        if (ACT) s = clamp_relu2_scalar(s);
        float v = alpha * s;
        if (beta != 0.f) v += beta * y[row];
        y[row] = v;
    }
}

}  // namespace cu
}  // namespace m5
