#pragma once
// Mistral 5 MTP sidecar: MXFP4 (GGUF type 39) block helpers + CPU reference.
// Self-contained (does not touch m5_quant.* / m5_cuda_quant.cuh).
//
// MXFP4 block: 1-byte E8M0 scale + 16 bytes packed nibbles = 17 bytes
// for 32 weights. Nibble ordering (low nibble = even index):
//   y[j]      = kvalues_mxfp4[qs[j] & 0xf] * e8m0_to_fp32_half(e)
//   y[j + 16] = kvalues_mxfp4[qs[j] >>  4] * e8m0_to_fp32_half(e)
// with kvalues_mxfp4 = {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12} and
// e8m0_to_fp32_half(e) = e<2 ? bitcast(0x00200000<<e) : bitcast((e-1)<<23).
#include "m5/m5_quant.h"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace m5 {
namespace mtp {

constexpr uint32_t T_MXFP4 = 39;
constexpr int kMxfp4BlockElems = 32;
constexpr int kMxfp4BlockBytes = 17;

struct BlockMXFP4 {
    uint8_t e;
    uint8_t qs[16];
};
static_assert(sizeof(BlockMXFP4) == kMxfp4BlockBytes, "mxfp4 block size");

inline float e8m0_to_fp32_half(uint8_t e) {
    uint32_t bits = (e < 2) ? (0x00200000u << e) : (uint32_t(e - 1) << 23);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline constexpr int8_t kMxfp4Values[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
};

inline uint64_t mxfp4_row_bytes(int64_t k) {
    return uint64_t(k / kMxfp4BlockElems) * uint64_t(kMxfp4BlockBytes);
}

// Exact MXFP4 dequantization matching the GGUF block layout.
inline void dequant_row_mxfp4(const uint8_t* src, int64_t n, float* dst) {
    const int64_t nb = n / kMxfp4BlockElems;
    for (int64_t b = 0; b < nb; ++b, src += kMxfp4BlockBytes, dst += kMxfp4BlockElems) {
        const float d = e8m0_to_fp32_half(src[0]);
        const uint8_t* qs = src + 1;
        for (int j = 0; j < 16; ++j) {
            dst[j] = float(kMxfp4Values[qs[j] & 0xF]) * d;
            dst[j + 16] = float(kMxfp4Values[qs[j] >> 4]) * d;
        }
    }
}

// FP32 -> IEEE half (round to nearest even), matching the GGUF
// half conversion, used to pack derived draft-head scales.
inline uint16_t fp32_to_fp16_bits(float f) {
    uint32_t w;
    std::memcpy(&w, &f, 4);
    const float scale_to_inf = 0x1.0p+112f;
    const float scale_to_zero = 0x1.0p-110f;
    float base = (std::fabs(f) * scale_to_inf) * scale_to_zero;
    const uint32_t shl1_w = w + w;
    const uint32_t sign = w & 0x80000000u;
    uint32_t bias = shl1_w & 0xFF000000u;
    if (bias < 0x71000000u) bias = 0x71000000u;
    uint32_t bits_in;
    {
        const float b2 = float(0);
        (void)b2;
        const uint32_t bb = (bias >> 1) + 0x07800000u;
        float bf;
        std::memcpy(&bf, &bb, 4);
        bf += base;
        std::memcpy(&bits_in, &bf, 4);
    }
    const uint32_t exp_bits = (bits_in >> 13) & 0x00007C00u;
    const uint32_t mantissa_bits = bits_in & 0x00000FFFu;
    const uint32_t nonsign = exp_bits + mantissa_bits;
    return uint16_t((sign >> 16) | (shl1_w > 0xFF000000u ? 0x7E00u : nonsign));
}

// Standard Q4_0 reference block quantization (same formula as
// quantize_row_q4_0_ref): 32 weights -> half scale d + 16 packed nibble bytes
// (low nibble = element j, high nibble = element j+16, value = (q-8)*d).
inline uint16_t quantize_q4_0_block(const float* x, uint8_t qs[16]) {
    float amax = 0.0f;
    float maxv = 0.0f;
    for (int j = 0; j < 32; ++j) {
        const float v = x[j];
        if (amax < std::fabs(v)) {
            amax = std::fabs(v);
            maxv = v;
        }
    }
    const float d = maxv / -8.0f;
    const float id = d ? 1.0f / d : 0.0f;
    for (int j = 0; j < 16; ++j) {
        int q0 = int(x[j] * id + 8.5f);
        int q1 = int(x[j + 16] * id + 8.5f);
        if (q0 < 0) q0 = 0;
        if (q0 > 15) q0 = 15;
        if (q1 < 0) q1 = 0;
        if (q1 > 15) q1 = 15;
        qs[j] = uint8_t(q0 | (q1 << 4));
    }
    return fp32_to_fp16_bits(d);
}

// Dequantize one 32-element block from the separated layout (scale half bits +
// 16 packed nibble bytes).
inline void dequant_q4_0_block(uint16_t d_bits, const uint8_t qs[16], float* dst) {
    const float d = fp16_to_f32(d_bits);
    for (int j = 0; j < 16; ++j) {
        dst[j] = float(int(qs[j] & 0xF) - 8) * d;
        dst[j + 16] = float(int(qs[j] >> 4) - 8) * d;
    }
}

// y[row] = alpha * dot(W[row], x) + beta*y[row] (CPU reference).
inline void matvec_ref_mxfp4(const uint8_t* w, int64_t K, int64_t N, const float* x,
                             float* y, float alpha = 1.0f, float beta = 0.0f) {
    const int64_t nb = K / kMxfp4BlockElems;
    const uint64_t rb = uint64_t(nb) * uint64_t(kMxfp4BlockBytes);
    for (int64_t row = 0; row < N; ++row) {
        const uint8_t* p = w + uint64_t(row) * rb;
        float acc = 0.f;
        for (int64_t b = 0; b < nb; ++b, p += kMxfp4BlockBytes) {
            const float d = e8m0_to_fp32_half(p[0]);
            const uint8_t* qs = p + 1;
            const float* xb = x + b * kMxfp4BlockElems;
            float s = 0.f;
            for (int j = 0; j < 16; ++j) {
                s = std::fmaf(float(kMxfp4Values[qs[j] & 0xF]), xb[j], s);
                s = std::fmaf(float(kMxfp4Values[qs[j] >> 4]), xb[j + 16], s);
            }
            acc = std::fmaf(d, s, acc);
        }
        y[row] = (beta != 0.f) ? alpha * acc + beta * y[row] : alpha * acc;
    }
}

}  // namespace mtp
}  // namespace m5
