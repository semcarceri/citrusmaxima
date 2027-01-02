#pragma once
// Muse Glimmer 1.5 quantization type definitions and exact CPU dequantizers.
// All 15 ggml_type ids present in the main GGUF are supported:
//   F32(0), F16(1), Q8_0(8), Q2_K(10), Q3_K(11), Q4_K(12), IQ2_XXS(16),
//   IQ2_XS(17), IQ3_XXS(18), IQ1_S(19), IQ3_S(21), IQ2_S(22), IQ4_XS(23),
//   IQ1_M(29), BF16(30), Q2_0(42).
#include "mg/mg_tables.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace mg {

enum GgufType : uint32_t {
    T_F32 = 0,
    T_F16 = 1,
    T_Q8_0 = 8,
    T_Q2_K = 10,
    T_Q3_K = 11,
    T_Q4_K = 12,
    T_IQ2_XXS = 16,
    T_IQ2_XS = 17,
    T_IQ3_XXS = 18,
    T_IQ1_S = 19,
    T_IQ3_S = 21,
    T_IQ2_S = 22,
    T_IQ4_XS = 23,
    T_IQ1_M = 29,
    T_BF16 = 30,
    T_Q2_0 = 42,
};

constexpr int kQK = 256;

const char* type_name(uint32_t type);
bool type_supported(uint32_t type);
inline constexpr uint32_t type_block_elems(uint32_t type) {
    switch (type) {
        case T_F32: case T_F16: case T_BF16: return 1;
        case T_Q8_0: return 32;
        case T_Q2_0: return 64;
        case T_Q2_K: case T_Q3_K: case T_Q4_K: case T_IQ2_XXS:
        case T_IQ2_XS: case T_IQ3_XXS: case T_IQ1_S: case T_IQ3_S:
        case T_IQ2_S: case T_IQ4_XS: case T_IQ1_M:
            return 256;
        default: return 0;
    }
}
inline constexpr uint32_t type_block_bytes(uint32_t type) {
    switch (type) {
        case T_F32: return 4;
        case T_F16: return 2;
        case T_BF16: return 2;
        case T_Q8_0: return 34;
        case T_Q2_0: return 18;
        case T_Q2_K: return 84;
        case T_Q3_K: return 110;
        case T_Q4_K: return 144;
        case T_IQ2_XXS: return 66;
        case T_IQ2_XS: return 74;
        case T_IQ3_XXS: return 98;
        case T_IQ1_S: return 50;
        case T_IQ3_S: return 110;
        case T_IQ2_S: return 82;
        case T_IQ4_XS: return 136;
        case T_IQ1_M: return 56;
        default: return 0;
    }
}
float type_bpw(uint32_t type);
// Bytes for one row of `ne0` contiguous elements; throws on malformed row.
uint64_t row_bytes(uint32_t type, uint64_t ne0);

// FP16/BF16 conversion helpers (IEEE round-to-nearest-even for output casts).
float fp16_to_f32(uint16_t h);
uint16_t f32_to_fp16(float f);
float bf16_to_f32(uint16_t b);
uint16_t f32_to_bf16(float f);

// Exact CPU dequantization of `n` elements from GGUF block data into FP32.
// Matches the upstream GGUF dequantization arithmetic (see mg_tables.h).
void dequant_row(uint32_t type, const uint8_t* src, int64_t n, float* dst);

// Convenience: dequantize one complete matrix (rows x cols) into FP32 row-major.
void dequant_matrix(uint32_t type, const uint8_t* src, int64_t rows, int64_t cols,
                    float* dst);

// Exact arithmetic for individual quant block types (exposed for unit tests).
void dequant_q2_0(const uint8_t* blk, float* out64);
void dequant_q2_k(const uint8_t* blk, float* out256);
void dequant_q3_k(const uint8_t* blk, float* out256);
void dequant_q4_k(const uint8_t* blk, float* out256);
void dequant_iq1_s(const uint8_t* blk, float* out256);
void dequant_iq1_m(const uint8_t* blk, float* out256);

}  // namespace mg
