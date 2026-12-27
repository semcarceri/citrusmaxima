#pragma once
// VRAM-resident DFlash2 draft model (Qwen3-architecture 5-layer block drafter
// with grouped dynamic causal convs + candidate selector) for sm_86.
// Weights are Q8_0-quantized (per-32 blocks, ~272 MiB VRAM); selector codebooks
// stay BF16 in pinned host RAM and the 7-step greedy chain runs on the CPU
// (runtime AVX-512/AVX2/scalar p-vector projection; loader threads nproc-aware).

#include "format/qwen4_model.h"
#include "kernels/cuda/dense_ops.h"
#include "kernels/cuda/tree_meta.h"

#include <cstdint>
#include <cuda_runtime.h>
#include <string>

namespace q4 {

namespace dflash2 {
constexpr int kHidden = 2048;
constexpr int kInter = 6144;
constexpr int kLayers = 5;
constexpr int kHeads = 16;
constexpr int kKvHeads = 2;
constexpr int kHeadDim = 128;
constexpr int kBlock = 8;
constexpr int kDraft = 7;
constexpr int kWindow = 2048;
constexpr int kVocab = Qwen4Config::kVocab;  // 248320
constexpr int kMaskToken = 248077;
constexpr int kFcIn = 5 * kHidden;  // 10240
constexpr int kConvGroups = 128;
constexpr int kConvGroupSize = 16;
constexpr int kConvProjDim = 2 * 2 * kConvGroups;  // 512
constexpr int kRank = 256;
constexpr int kAttnSplits = 8;  // split-K over the 2048-token ring (171 keys/split)
constexpr int kTopK = 16;
constexpr int kTargetLayerIds[kLayers] = {19, 23, 27, 31, 35};
constexpr int kShiftedLayerIds[kLayers] = {20, 24, 28, 32, 36};
constexpr float kRmsEps = 1e-6f;
constexpr float kRopeTheta = 1e7f;
}  // namespace dflash2

struct DFlash2LayerGpu {
    Q8MatrixGpu q_proj, k_proj, v_proj, o_proj;
    Q8MatrixGpu gate_proj, up_proj, down_proj;
    Q8MatrixGpu attn_conv_proj, mlp_conv_proj;
    float* input_layernorm = nullptr;           // [2048] f32
    float* post_attention_layernorm = nullptr;  // [2048] f32
    float* q_norm = nullptr;                    // [128] f32
    float* k_norm = nullptr;                    // [128] f32
    float* attn_base = nullptr;                 // [2][2][2048] f32 (which,lag,ch)
    float* mlp_base = nullptr;                  // [2][2][2048] f32
};

struct DFlash2Gpu {
    bool loaded = false;
    // Weights
    Q8MatrixGpu fc;  // [2048,10240]
    float* hidden_norm = nullptr;  // [2048]
    float* final_norm = nullptr;   // [2048]
    DFlash2LayerGpu layers[dflash2::kLayers];
    Q8MatrixGpu hidden_proj;  // [256,2048]
    uint8_t* weight_arena = nullptr;
    uint64_t weight_bytes = 0;
    // BF16 selector codebooks pinned on host
    uint16_t* pred_cb = nullptr;  // [vocab][256] bf16 bits
    uint16_t* succ_cb = nullptr;  // [vocab][256] bf16 bits
    uint64_t codebook_host_bytes = 0;
    // Draft KV ring caches: [layer][2048][2][128] f16 bits
    uint16_t* k_cache = nullptr;
    uint16_t* v_cache = nullptr;
    uint64_t kv_bytes = 0;
    // Scratch arena
    uint8_t* scratch_arena = nullptr;
    uint64_t scratch_bytes = 0;
    DenseScratch dense;
    // Scratch views
    float* hidden = nullptr;         // [8][2048]
    float* hn = nullptr;             // [8][2048]
    float* conv_out = nullptr;       // [8][2048]
    float* qraw = nullptr;           // [8][2048]
    float* kraw = nullptr;           // [8][256]
    float* vraw = nullptr;           // [8][256]
    float* qn = nullptr;             // [8][16][128]
    float* attn_out = nullptr;       // [8][2048]
    float* attn_proj = nullptr;      // [8][2048]
    float* hn2 = nullptr;            // [8][2048]
    float* mlp_in = nullptr;         // [8][2048]
    float* gate = nullptr;           // [8][6144]
    float* up = nullptr;             // [8][6144]
    float* mid = nullptr;            // [8][6144]
    float* dyn = nullptr;            // [8][512]
    float* dyn2 = nullptr;           // [8][512]
    uint16_t* noise_k = nullptr;     // [8][2][128] f16
    uint16_t* noise_v = nullptr;     // [8][2][128] f16
    float* noise_embed_dev = nullptr;  // [8][2048]
    float* ctx_chunk = nullptr;      // [16][2048]
    float* ctx_k = nullptr;          // [16][256]
    float* ctx_v = nullptr;          // [16][256]
    float* fc_out = nullptr;         // [16][2048]
    float* draft_hidden = nullptr;   // [7][2048]
    float* h_proj = nullptr;         // [7][256]
    float* target_hidden_ring = nullptr;  // [2048][2048]
    float* target_hidden_new = nullptr;   // [8][2048]
    float* tap_buf = nullptr;        // [16][10240]
    // Split-K attention partials: [S][8][16] acc[128] + m/l scalars.
    float* attn_part = nullptr;      // [S*8*16*(128+2)]
    // Host-side timing diagnostics
    double load_s = 0;
};

// P5B-3B: true when Q4_DFLASH2_Q8=1 forces the legacy all-Q8_0 draft path
// (for A/B acceptance measurements only; default is Q8_0 fc + selected Q8_0
// matrices (hidden,q,k,v,aconv,mconv) + Q4_0 rest).
bool dflash2_env_use_q8();
// P5B-3B: active Q8_0 matrix bitmask (Q4_DFLASH2_Q8=1 -> legacy all-Q8_0
// override for A/B only, else locked production selective default).
uint32_t dflash2_q8_mask();
// Estimated packed draft weight-arena bytes (same desc list/padding as
// dflash2_load): all_q8=true = legacy all-Q8_0; false = dflash2_q8_mask().
uint64_t dflash2_weight_bytes_estimate(bool all_q8);

// Loads DFlash2 config tensors (model.safetensors) from `dir`, quantizes linear
// weights to Q8_0 and uploads them + small parameters, KV caches and scratch to
// the current CUDA device; copies selector codebooks into pinned host memory.
bool dflash2_load(const std::string& dir, DFlash2Gpu& d, cudaStream_t stream, std::string& err);
void dflash2_free(DFlash2Gpu& d);

// Projects packed target taps [T][10240] f32 (5 blocks of 2048 in
// target_layer_ids order) through hidden_norm(fc(x)) and scatters rows into
// the target_hidden ring at slots (pos0 + t) & 2047.
void dflash2_project_taps_to_ring_launch(DFlash2Gpu& d, const float* taps_packed, int T,
                                         int pos0, cudaStream_t stream);
// P5B-2D tree variant: selects tap rows indexed by path.node[0..produced-1] in
// depth order (node order in tap_buf is DFS node index) and writes projected
// target-hidden rows to the ring at pos0..pos0+produced-1.
void dflash2_project_taps_to_ring_path_launch(DFlash2Gpu& d, const float* taps_packed,
                                              const RollbackPath& path, int pos0,
                                              cudaStream_t stream);
// Same projection writing contiguous rows into `out` [T][2048].
void dflash2_project_taps_linear_launch(DFlash2Gpu& d, const float* taps_packed, int T,
                                        float* out, cudaStream_t stream);

// Incremental context K/V commit: projects the already-ring-resident projected
// target_hidden rows for absolute positions [pos0, pos0+T) through each draft
// layer's k_proj/v_proj + k_norm + RoPE and stores them into the draft KV ring
// (sliding window 2048). This is called once per prefill chunk and once per
// accepted speculative round (produced rows) so the draft ring never needs a
// full-window recompute.
void dflash2_commit_ctx_launch(DFlash2Gpu& d, int pos0, int T, cudaStream_t stream);

// Full DFlash2 draft forward (q_len = 8 block). If ctx_hidden/ctx_len are
// supplied they are first committed as context rows at absolute positions
// [start-ctx_len, start-1] (ring slots pos & 2047 when ctx_is_ring, otherwise
// contiguous rows 0..ctx_len-1). The noise block runs at positions
// start..start+7 attending to the cached context ring (window 2048) + transient
// noise K/V. Writes the 7 draft hidden rows (norm(hidden)[1..8]) to
// d.draft_hidden.
// When start_dev is non-null, kernels read the draft block start position
// from that device int (for CUDA Graph replay); otherwise they use `start`.
void dflash2_forward_launch(DFlash2Gpu& d, int start, const float* ctx_hidden, int ctx_len,
                            bool ctx_is_ring, cudaStream_t stream,
                            const int* start_dev = nullptr);

// h_proj = hidden_projection(draft_hidden) -> [7][256] f32 in d.h_proj.
void dflash2_hidden_proj_launch(DFlash2Gpu& d, int T, cudaStream_t stream);

// CPU greedy candidate-selector chain over 7 positions using pinned BF16
// codebooks. cand_ids/unary are [7][16], h_proj [7][256] f32.
void dflash2_select_chain_host(const DFlash2Gpu& d, uint32_t anchor_token, int npos,
                               const int32_t* cand_ids, const float* unary,
                               const float* h_proj, uint32_t* out_tokens);

// ---- P8A O6: bit-exact selector scoring helpers (host, runtime ISA dispatch) ----
// pvec[r] = bf16_to_f32(pred_row[r]) * hp[r] for r in [0, 256).
void dflash2_selector_pvec(const uint16_t* pred_row, const float* hp, float* pvec);
// Gathers 16 candidate successor rows (BF16 -> F32) into transposed layout
// succ_t[r * 16 + k] = bf16_to_f32(succ_cb[cand[k] * 256 + r]); invalid
// candidates (cand < 0 or >= vocab) produce zeros. Bit k of the return value
// is 1 iff candidate k is valid.
uint32_t dflash2_selector_gather_t(const uint16_t* succ_cb, const int32_t* cand16, int vocab,
                                   float* succ_t);
// acc[k] = sum over r=0..255 (sequential fma) of pvec[r] * succ_t[r * 16 + k].
void dflash2_selector_dot16(const float* pvec, const float* succ_t, float* acc16);

}  // namespace q4
