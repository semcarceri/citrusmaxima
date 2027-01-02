#pragma once
// Phase 8F: internal ISA-backend contract for the CPU cold-expert engine.
// Three backends (AVX-512 VNNI, AVX2+FMA+F16C, scalar) implement this table
// with bit-identical outputs. cold_expert_avx512.cpp selects one at init time
// via q4::cpu_isa() (Q4_CPU_ISA=auto|avx512|avx2|scalar).

#include "format/model.h"

#include <cstdint>

namespace q4 {
namespace cold {

// P5L-1: prefill buckets up to 32 same-expert cold routes per task (matches
// the 32-entry plan task chunking) so each INT8 weight matrix is loaded once
// per up-to-32 tokens (M=1..32 dispatch).
constexpr int kMaxBatch = 32;

// Per-worker scratch buffers (identical layout for all backends).
struct Scratch {
    alignas(64) float xrot[kMaxBatch * 2048];
    alignas(64) float yg[kMaxBatch * 512];
    alignas(64) float yu[kMaxBatch * 512];
    alignas(64) float h[kMaxBatch * 512];
    alignas(64) float xd[kMaxBatch * 512];
    alignas(64) float yd[kMaxBatch * 2048];
    alignas(64) uint8_t act[kMaxBatch * 2048];
    alignas(64) float ytmp[512];
};

struct Backend {
    const char* name;
    // 128-point normalized Sylvester FWHT on 128 floats (in place).
    void (*fwht128)(float* v);
    // out = H128(x * suh) per 128-block over I elements.
    void (*rotate_suh_fwht128)(const float* x, const uint16_t* suh, int I, float* out);
    // y = svh * H128(y) per 128-block over O elements (in place).
    void (*scale_svh_fwht128)(float* y, int O, const uint16_t* svh);
    // Quantize one token's I-float input into the offset-binary INT8-VNNI
    // activation layout (I bytes + I/128 fp32 block scales).
    void (*quantize_act_to_buf)(const float* x, int I, uint8_t* act, float* sx);
    // M=1 pre-quantized INT8 linear over output groups [og_begin, og_begin+og_count).
    void (*int8_linear_q_m1)(const int8_t* W, const int16_t* rowsum, const uint16_t* wscale,
                             int I, int og_begin, int og_count, const uint8_t* act,
                             const float* sx, float* yr);
    // Row-major [O][I] f32 -> per-128-block INT8-VNNI packed layout.
    void (*quantize_f32_matrix_to_int8_packed)(const float* W, int O, int I,
                                               int8_t* out_weights, uint16_t* out_scales,
                                               int16_t* out_rowsums);
    // EXL3 matrix output-tile range -> per-128-block INT8-VNNI packed layout.
    void (*decode_matrix_to_int8_packed_range)(const Exl3MatrixHost& m, int8_t* out,
                                               uint16_t* scales, int16_t* rowsums, int tb_lo,
                                               int tb_hi, float* bmax, float* winv_s,
                                               int32_t* rsum32);
    // Full (non-split) cold expert forward, M = 1..8 (direct EXL3).
    void (*expert_forward_direct)(int M, const ExpertHost& ex, Scratch& sc,
                                  const float* const* xin, float* const* out,
                                  const float* wgt);
    // Full INT8-VNNI cold expert forward, M = 1..kMaxBatch. When xf16 is true
    // the gate/up inputs xin[m] point to kColdHidden IEEE binary16 values
    // (the FP16 x_host PCIe transfer); otherwise to kColdHidden FP32 floats.
    void (*expert_forward_int8)(int M, bool xf16, bool of16, const ExpertHost& ex,
                                const int8_t* wg, const int8_t* wu, const int8_t* wd,
                                const uint16_t* sg, const uint16_t* su, const uint16_t* sd,
                                const int16_t* gs, const int16_t* us, const int16_t* ds,
                                Scratch& sc, const float* const* xin, float* const* out,
                                const float* wgt);
    // Rotate + FWHT128 from IEEE binary16 input x (I values) -> FP32 out.
    void (*rotate_suh_fwht128_f16)(const uint16_t* x, const uint16_t* suh, int I,
                                   float* out);
    // Row-major FP16 GGUF cold expert forward, M = 1..16.
    void (*expert_forward_fp16)(int M, const uint16_t* wg, const uint16_t* wu, const uint16_t* wd,
                                Scratch& sc, const float* const* xin, float* const* out,
                                const float* wgt);
    // Exhaustive mul1 decode validation against the exact LUT; returns mismatches.
    int (*validate_mul1)(const float* lut);
    // W7B: convert n FP32 values to IEEE binary16 (round-to-nearest-even).
    void (*f32_to_f16_host)(const float* src, uint16_t* dst, int n);
    // Wave 8B I2: rows [o0, o0+nrows) of row-major FP16 matrix W[O][I] times
    // M FP32 x vectors, each with the identical per-row K order/reduction to
    // the backend's expert_forward_fp16 M=1 path. yr[m] receives nrows floats.
    void (*fp16_linear_row_range)(const uint16_t* W, int I, int o0, int nrows, int M,
                                  const float* const* xr, float* const* yr);
};

const Backend& backend_avx512();  // AVX-512 F/BW/VL/DQ/VNNI
const Backend& backend_avx2();    // AVX2 + FMA + F16C
const Backend& backend_scalar();  // scalar fallback

// Selects the backend for q4::cpu_isa().
const Backend& backend_select();

}  // namespace cold
}  // namespace q4
