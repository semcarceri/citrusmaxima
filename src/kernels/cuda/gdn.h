#pragma once
// Qwen4 Gated DeltaNet (GDN) CUDA subsystem (sm_86).
// Exact H_k=16, H_v=32, d=128, conv K=4 with FP32 recurrent state [32,128,128],
// grouped value-head mapping (HF grouped order: key head i = value head j / 2).

#include "format/qwen4_model.h"
#include "kernels/cuda/dense_ops.h"
#include "kernels/cuda/tree_meta.h"

#include <cstdint>
#include <cuda_runtime.h>
#include <string>

namespace q4 {

struct GdnContext {
    int Tmax = 16;
    float* qkv = nullptr;       // [Tmax][8192]
    float* z = nullptr;         // [Tmax][4096]
    float* xbar = nullptr;      // [Tmax][8192] conv+silu output
    float* beta_log = nullptr;  // [Tmax][32]
    float* alpha = nullptr;     // [Tmax][32]
    float* beta = nullptr;      // [Tmax][32]
    float* decay = nullptr;     // [Tmax][32] exp(gamma)
    float* qn = nullptr;        // [Tmax][16][128] L2-normalized q
    float* kn = nullptr;        // [Tmax][16][128] L2-normalized k
    float* outv = nullptr;      // [Tmax][4096] gated output before out_proj
    // P5B-2D shared tree branch scratch: 4 slots x 32 heads x 128 x 128 f32
    // = 8 MiB, reused across all 30 GDN layers.
    float* branch_buf = nullptr;
    size_t branch_bytes = 0;
    bool overlay_owned = false;  // P5J: buffers carved from engine prefill arena
};

constexpr int kGdnTreeBranchSlots = 4;
constexpr size_t kGdnTreeBranchBytes =
    size_t(kGdnTreeBranchSlots) * size_t(32) * 128ull * 128ull * sizeof(float);

bool gdn_context_init(GdnContext& c, int Tmax, cudaStream_t stream, std::string& err,
                      int branch_slots = kGdnTreeBranchSlots);
void gdn_context_free(GdnContext& c);
// P5J: decode-scratch overlay helpers (engine prefill arena aliasing).
uint64_t gdn_context_overlay_bytes(const GdnContext& c);
void* gdn_context_overlay_rebind(GdnContext& c, void* base);

// One GDN layer forward for T tokens of a single sequence (T=1..16).
// x: [T][2048] f32; y: [T][2048] f32. layer.rec_state / conv_state persist
// across calls for the sequence.
// When rollback_save != nullptr, also saves the per-token recurrence inputs
// for rows 0..rollback_Tmax-1 (used by speculative verification rollback).
void gdn_forward_launch(const GdnLayerGpu& layer, const float* x, int T,
                        GdnContext& c, const DenseScratch& dense, float* y,
                        cudaStream_t stream, float* rollback_save = nullptr,
                        int rollback_Tmax = 0);

// ---- Exact GDN state snapshot / rollback for speculative verification ----
// Snapshot layout per GDN layer:
//   rec_state  [32*128*128 = 16384 floats]
//   conv_state [8192*3 = 24576 floats]
// Per-token saved inputs (14400 floats per token per layer):
//   [0..8191]    qkv raw pre-conv input
//   [8192..12287] v (xbar value channels 4096..8191, post conv+silu)
//   [12288..14335] kn L2-normalized keys (16*128)
//   [14336..14367] beta [32]
//   [14368..14399] decay [32]
constexpr int kGdnRollbackTokenFloats = 8192 + 4096 + 2048 + 64;  // 14400
// P5B-2D tree compact per-node save: raw qkv [8192] + beta [32] + decay [32];
// kn/v/conv state are re-derived bit-exactly on rollback by replaying the
// winning path's conv from the pre-verify conv snapshot.
constexpr int kGdnTreeSaveFloats = 8192 + 64;  // 8256
constexpr int kGdnTreeMaxNodes = 16;

struct GdnRollbackState {
    int nlayers = 0;
    int max_save_T = 7;  // produced == 8 needs no rollback (linear T=8)
    int tree_max_nodes = kGdnTreeMaxNodes;
    size_t layer_stride_floats = 0;  // per-layer token_save stride (shared linear/tree)
    float** d_rec_ptrs = nullptr;   // device [nlayers] mutable rec_state ptrs
    float** d_conv_ptrs = nullptr;  // device [nlayers] mutable conv_state ptrs
    float** d_conv_w_ptrs = nullptr;  // device [nlayers] conv weight ptrs (tree rollback)
    float* rec_snap = nullptr;      // legacy linear chain only [nlayers * 524288]
    float* conv_snap = nullptr;     // legacy linear chain only [nlayers * 24576]
    float* token_save = nullptr;    // device [nlayers * layer_stride_floats]
    bool token_save_overlaid = false;  // P5J: slice of engine prefill arena
    bool initialized = false;
};

bool gdn_rollback_init(GdnRollbackState& rb, const Qwen4Gpu& gpu, cudaStream_t stream,
                       std::string& err, int max_lin_tokens = 7,
                       int max_tree_nodes = kGdnTreeMaxNodes);
void gdn_rollback_free(GdnRollbackState& rb);
// Copies all GDN rec_state + conv_state into the snapshot buffers (one launch).
// Legacy linear chain mode only; tree mode uses root-commit and leaves
// rec_snap/conv_snap null.
void gdn_rollback_snapshot_launch(const GdnRollbackState& rb, cudaStream_t stream);
// One fused launch: restores rec_state from snapshot and replays the first
// `produced` saved rank-1 updates for all GDN heads/layers, and restores
// conv_state to the exact position after `produced` tokens.
void gdn_rollback_restore_launch(const GdnRollbackState& rb, int produced,
                                 cudaStream_t stream);

// ---- P5B-2D tree verification forward + winning-path rollback ----
// One GDN layer for a tree of T nodes described by device TreeMeta. conv_silu
// walks the parent chain (3 taps back, reading pre-verify conv_state in
// registers) and commits the exact post-root conv_state at t==0; recurrence
// follows DFS node order with branch save/load slots in the shared 8 MiB
// GdnContext::branch_buf and commits the exact post-root rec_state at t==0
// (no snapshot; per-node compact rollback rows raw qkv + beta/decay go to
// tree_rollback_save).
void gdn_forward_tree_launch(const GdnLayerGpu& layer, const float* x, int T,
                             GdnContext& c, const DenseScratch& dense, float* y,
                             cudaStream_t stream, const TreeMeta* meta_dev,
                             float* tree_rollback_save);

// Restores rec_state + conv_state exactly for the winning path (nodes in
// depth order, path.produced in 1..16), re-deriving xbar/kn/v bit-exactly.
// Root-commit: path.produced == 1 is a no-op (state already post-root);
// produced >= 2 replays nodes 1..produced-1 from the committed post-root state.
void gdn_rollback_restore_tree_launch(const GdnRollbackState& rb,
                                      const RollbackPath& path, cudaStream_t stream);

// ---- Phase 5C-2: large-M chunked prefill GDN path ----
// Separate scratch (no tree branch buffer) so T<=16 decode/rollback state is
// untouched. Processes M tokens of one sequence in exact token order; conv
// and recurrent state arithmetic is identical to the T=1 path (bit-exact).
struct GdnPrefillContext {
    int max_M = 0;
    float* qkv = nullptr;       // [max_M][8192]
    float* z = nullptr;         // [max_M][4096]
    float* xbar = nullptr;      // [max_M][8192]
    float* beta_log = nullptr;  // [max_M][32]
    float* alpha = nullptr;     // [max_M][32]
    float* beta = nullptr;      // [max_M][32]
    float* decay = nullptr;     // [max_M][32]
    float* qn = nullptr;        // [max_M][2048]
    float* kn = nullptr;        // [max_M][2048]
    float* outv = nullptr;      // [max_M][4096]
    bool initialized = false;
};

bool gdn_prefill_context_init(GdnPrefillContext& c, int max_M, cudaStream_t stream,
                              std::string& err);
void gdn_prefill_context_free(GdnPrefillContext& c);

void gdn_prefill_forward_launch(const GdnLayerGpu& layer, const float* x, int M,
                                GdnPrefillContext& c, PrefillDenseScratch& dense, float* y,
                                cudaStream_t stream);

// Temporary P5L-3A diagnostic: layer index for diag logging (no-op otherwise).
void gdn_debug_set_layer(int il);

}  // namespace q4
