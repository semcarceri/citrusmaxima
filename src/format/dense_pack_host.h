#pragma once
// Phase 8F: runtime-dispatched host helpers for the dense Q8/dense packer
// (AVX-512 / AVX2+F16C / scalar backends; bit-identical results).
// Also exposed for citrus_portability_test cross-ISA parity checks.

#include "format/model.h"

#include <cstdint>

namespace q4 {

// In-place normalized 128-point Sylvester FWHT.
void dense_pack_fwht128_host(float* v);

// Row conversions (length n): IEEE fp16 bits <-> fp32.
void dense_pack_f16_to_f32_host(const uint16_t* src, float* dst, int n);
void dense_pack_f32_to_f16_host(const float* src, uint16_t* dst, int n);

// 32x32 uint16 matrix transpose: dst[r*32 + c] = src[c*32 + r].
void dense_pack_transpose32x32_u16_host(uint16_t* dst, const uint16_t* src);

// Dense Q8 packer probe: reconstruct one EXL3 matrix into the packed Q8 mma
// layout + scale table. `dst` must hold O*I + O*(I/32)*2 bytes (weights
// immediately followed by fp16 scales), matching reconstruct_exl3_matrix.
void dense_pack_exl3_matrix_q8_host(const Exl3MatrixHost& m, uint8_t* dst);

}  // namespace q4
