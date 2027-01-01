#pragma once
// Mistral 5 Nano (NemoChonk) GGUF quantization helpers (CPU + shared ABI).
// Block layouts and codebooks follow the GGUF IQ/QK format specification.
#include "m5_tables.h"

#include <cstddef>
#include <cstdint>

namespace m5 {

enum GgufType : uint32_t {
    T_F32 = 0,
    T_F16 = 1,
    T_Q8_0 = 8,
    T_Q4_K = 12,
    T_IQ2_XXS = 16,
    T_IQ2_XS = 17,
    T_IQ3_XXS = 18,
    T_IQ3_S = 21,
    T_IQ2_S = 22,
    T_IQ4_XS = 23,
    T_BF16 = 30,
};

constexpr int kQK = 256;

struct BlockIQ2XXS { uint16_t d; uint16_t qs[32]; };
struct BlockIQ2XS { uint16_t d; uint16_t qs[32]; uint8_t scales[8]; };
struct BlockIQ2S { uint16_t d; uint8_t qs[64]; uint8_t qh[8]; uint8_t scales[8]; };
struct BlockIQ3XXS { uint16_t d; uint8_t qs[96]; };
struct BlockIQ3S { uint16_t d; uint8_t qs[64]; uint8_t qh[8]; uint8_t signs[32]; uint8_t scales[4]; };
struct BlockIQ4XS { uint16_t d; uint16_t scales_h; uint8_t scales_l[4]; uint8_t qs[128]; };
struct BlockQ8_0 { uint16_t d; int8_t qs[32]; };
struct BlockQ4K { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qs[128]; };
static_assert(sizeof(BlockIQ2XXS) == 66, "iq2_xxs size");
static_assert(sizeof(BlockIQ2XS) == 74, "iq2_xs size");
static_assert(sizeof(BlockIQ2S) == 82, "iq2_s size");
static_assert(sizeof(BlockIQ3XXS) == 98, "iq3_xxs size");
static_assert(sizeof(BlockIQ3S) == 110, "iq3_s size");
static_assert(sizeof(BlockIQ4XS) == 136, "iq4_xs size");
static_assert(sizeof(BlockQ8_0) == 34, "q8_0 size");
static_assert(sizeof(BlockQ4K) == 144, "q4_k size");

inline float fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // subnormal
            exp = 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x3FFu;
            bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    __builtin_memcpy(&f, &bits, 4);
    return f;
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t bits = (uint32_t)b << 16;
    float f;
    __builtin_memcpy(&f, &bits, 4);
    return f;
}

inline uint16_t ld_u16(const uint8_t* p) {
    uint16_t v;
    __builtin_memcpy(&v, p, 2);
    return v;
}

inline int type_block_elems(uint32_t t) {
    switch (t) {
        case T_F32: return 1;
        case T_F16: return 1;
        case T_BF16: return 1;
        case T_Q8_0: return 32;
        case T_Q4_K: return kQK;
        case T_IQ2_XXS: return kQK;
        case T_IQ2_XS: return kQK;
        case T_IQ3_XXS: return kQK;
        case T_IQ3_S: return kQK;
        case T_IQ2_S: return kQK;
        case T_IQ4_XS: return kQK;
        default: return 0;
    }
}

inline int type_block_bytes(uint32_t t) {
    switch (t) {
        case T_F32: return 4;
        case T_F16: return 2;
        case T_BF16: return 2;
        case T_Q8_0: return 34;
        case T_Q4_K: return 144;
        case T_IQ2_XXS: return 66;
        case T_IQ2_XS: return 74;
        case T_IQ3_XXS: return 98;
        case T_IQ3_S: return 110;
        case T_IQ2_S: return 82;
        case T_IQ4_XS: return 136;
        default: return 0;
    }
}

inline uint64_t row_bytes(uint32_t t, int64_t ne0) {
    int be = type_block_elems(t), bb = type_block_bytes(t);
    if (!be || ne0 % be) return 0;
    return (uint64_t)(ne0 / be) * (uint64_t)bb;
}

void dequant_row(uint32_t type, const uint8_t* src, int64_t n, float* dst);
// y[0..N) = alpha * (W [N rows, K cols] * x[K]) + beta * y
void matvec_ref(uint32_t type, const uint8_t* w, int64_t K, int64_t N,
                const float* x, float* y, float alpha = 1.0f, float beta = 0.0f);

}  // namespace m5
