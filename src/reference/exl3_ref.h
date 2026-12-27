#pragma once
// FP64 scalar oracle for EXL3 decode/linear and Qwen4 Hyper-Connection mix.

#include "format/model.h"
#include "memory/vram_planner.h"

#include <cstdint>
#include <vector>

namespace q4 {

void fwht128_double(double* v);
void fwht_rows_double(double* x, int rows, int cols);
void rmsnorm_rows_double(const double* x, int rows, int cols, double eps, const double* weight_plus_one, double* out);

// Host FP64 dequant of an EXL3 matrix into row-major [O][I] weights.
// apply_rotations=false: decoded inner matrix W_hat (trellis + mul1 codebook).
// apply_rotations=true: full dense linear weight diag(svh) H_O W_hat H_I diag(suh).
// Supports K=4, K=6 and K=8 (throws std::runtime_error otherwise).
void exl3_dequant_host_f64(const Exl3MatrixHost& m, bool apply_rotations,
                           std::vector<double>& out_OI);

struct OracleExl3Matrix {
    Exl3MatrixHost view;
    std::vector<double> w_hat_T;  // output-major [O][I] inner EXL3 matrix, FP64 exact decoded fp16 values

    // Decodes the trellis + mul1 codebook into w_hat_T. Supports K=4/6/8.
    void decode();
    // x [T, I] -> y [T, O], full EXL3 linear (suh, H_I, W_hat, H_O, svh).
    void forward(const double* x, int T, double* y) const;
    // Inner matmul only: xh [T, I] (already rotated) -> yh [T, O] before H_O/svh.
    void forward_inner(const double* xh, int T, double* yh) const;
};

// Reference for the full MoE layer for a fixed routing assignment.
// route_expert[r], route_weight[r], token[r] for r in [0, T*topk).
// Output accumulated in fixed route order: out[token, o] += route_weight[r] * expert_down(gate/up(x[token])).
void moe_layer_oracle(const Layer0Model& model,
                      const float* x, int T,
                      const std::vector<int>& route_expert,
                      const std::vector<int>& route_token,
                      const std::vector<float>& route_weight,
                      std::vector<double>& out);

// Single-expert batch oracle: x [T_r, 2048] -> out [T_r, 2048] (router weights NOT applied).
// Caches decoded matrices inside the supplied objects across calls.
struct OracleExpert {
    int expert_id = -1;
    OracleExl3Matrix gate, up, down;
    void init(const Layer0Model& model, int e);
    void forward(const float* x, int T_r, double* out) const;
};

// Hyper-connection oracle. res [T, HC*E] (streams contiguous), norm_weight [HC*E] is raw Gemma
// weight (multiplier = 1 + weight). block_out [T, E] is the sublayer output.
// Outputs: mixed [T*E], xn [T*HC*E], injection [T*HC], res_new [T*HC*E].
void hc_mix_combine_oracle(const HcHost& hc, const double* res, const double* block_out, int T,
                           double* mixed, double* xn, double* injection, double* res_new);

}  // namespace q4
