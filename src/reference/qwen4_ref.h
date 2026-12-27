#pragma once
// Independent FP64 CPU reference implementations for CitrusMaxima P2a units:
// embed, PLE engram, GDN layer, QSA layer (short + sparse), router+shared, lm_head.

#include "format/qwen4_model.h"

#include <cstdint>
#include <string>
#include <vector>

namespace q4 {

struct RefMatrix {
    int O = 0, I = 0;
    std::vector<double> w;  // row-major [O][I] reconstructed EXL3 linear weight
    bool ok = false;
};

// Reconstructs an EXL3 integer-K linear matrix in FP64 exactly as
// diag(svh) H_O W_hat^T H_I diag(suh).
bool ref_decode_matrix(const Exl3MatrixHost& m, RefMatrix& out, int nthreads, std::string& err);

// ---- embed / ngram ----
void ref_embed_decode_row(const Qwen4Model& model, int token, double* out_2048);
void ref_ngram_decode_row(const NgramHost& ngram, int64_t row, int head, double* out_128);

// ---- PLE ----
struct PleRef {
    const Qwen4Model* model = nullptr;
    std::vector<double> gamma_key, gamma_query, gamma_conv, conv_w;
    std::vector<double> history;  // [8192*9]
    int last_tokens[2] = {-1, -1};
    int64_t seq_len = 0;
};
bool ple_ref_init(PleRef& r, const Qwen4Model& model);
void ple_ref_reset(PleRef& r);
bool ple_ref_forward(PleRef& r, const int* tokens, int T, const float* h_in, double* h_out,
                     int pos0, std::string& err);

// ---- GDN ----
struct GdnRef {
    int layer = -1;
    RefMatrix qkv, z, out;
    std::vector<double> in_a, in_b;  // [32][2048]
    std::vector<double> conv;        // [8192][4]
    double A[32] = {}, dt[32] = {}, norm[128] = {};
    std::vector<double> rec_state;   // [32][128][128]
    std::vector<double> conv_state;  // [8192][3]
};
bool gdn_ref_load(const Qwen4Model& model, int layer, GdnRef& r, int nthreads, std::string& err);
void gdn_ref_reset(GdnRef& r);
bool gdn_ref_forward(GdnRef& r, const float* x, int T, double* y, int nthreads);

// ---- QSA ----
struct QsaRef {
    int layer = -1;
    RefMatrix q, k, v, o, idx;
    double q_norm[256] = {}, k_norm[256] = {};
    double iq_norm[128] = {}, ik_norm[128] = {};
    std::vector<double> Kc, Vc, Ic;  // [cap][512], [cap][512], [cap][256] (INT8-per-32 dequant values)
    int cap = 0;
    int64_t seq_len = 0;
};
// P5C-1: per-32 symmetric INT8 quantization with FP16 group scales (exact
// mirror of the GPU QSA KV/indexer cache storage). W must be a multiple of 32.
void qsa_q8_32_quantize_f32(const float* in, int W, int8_t* q_out, uint16_t* sc_out);
void qsa_q8_32_dequantize_d(const int8_t* q, const uint16_t* sc, int W, double* out);
void qsa_q8_32_round_d(double* v, int W);
bool qsa_ref_set_cache_q8(QsaRef& r, int n_cells,
                          const int8_t* kq, const uint16_t* ksc,
                          const int8_t* vq, const uint16_t* vsc,
                          const int8_t* iq, const uint16_t* isc);

bool qsa_ref_load(const Qwen4Model& model, int layer, int cap_tokens, QsaRef& r, int nthreads,
                  std::string& err);
void qsa_ref_reset(QsaRef& r);
// Prefills logical cells 0..n_cells-1 from F16 cache rows (raw uint16 bits).
bool qsa_ref_set_cache(QsaRef& r, int n_cells, const uint16_t* k_f16, const uint16_t* v_f16,
                       const uint16_t* idx_f16);
// P5C-1 diagnostics (optional outputs, default off): qidx_out [T][4*128] is
// the normed+rope'd Lightning Indexer query; pool_scores_out[t] is the
// n_vis-length double indexer score vector when n_vis > 512 (empty when the
// token's attention is dense, n_vis <= 512).
bool qsa_ref_forward(QsaRef& r, const float* x, int T, int pos0, double* y, int nthreads,
                     std::string& err,
                     std::vector<double>* qidx_out = nullptr,
                     std::vector<std::vector<double>>* pool_scores_out = nullptr);

// ---- router + shared expert ----
struct RouterSharedRef {
    RefMatrix gate, up, down;
    std::vector<double> router;  // [256][2048]
    std::vector<double> gate_w;  // [2048]
};
bool router_shared_ref_load(const Qwen4Model& model, int layer, RouterSharedRef& r, int nthreads,
                            std::string& err);
// shared_out [T][2048] double; top_ids [T*8]; top_weights [T*8] double.
bool router_shared_ref_forward(const RouterSharedRef& r, const float* x, int T,
                               std::vector<double>& shared_out, std::vector<int>& top_ids,
                               std::vector<double>& top_weights, int nthreads);

// ---- lm_head ----
// logits [T][V] double (computed blockwise from the native 5-bit EXL3 head).
bool ref_lm_head_logits(const Qwen4Model& model, const float* x, int T,
                        std::vector<double>& logits, int nthreads, std::string& err);

}  // namespace q4
