#pragma once
// P2d GPU-resident Layer-1 PLE Engram:
//   host: 16-head n-gram hash + exl3_ngram_trellis row gather -> z_emb [T][2048]
//   GPU : key/value projections (Q8 weights already resident) + gated
//         RMSNorm/conv1d with dilation 3 and 9-row per-channel history state.
// No host round trip: consumes/updates the 4-stream residual in place.

#include "format/qwen4_model.h"
#include "kernels/cuda/dense_ops.h"
#include "kernels/cuda/tree_meta.h"

#include <cstdint>
#include <cuda_runtime.h>
#include <string>

namespace q4 {

struct PrefillDenseScratch;

struct PleGpuContext {
    int Tmax = 16;
    float* z = nullptr;      // [Tmax][2048] gathered n-gram embeddings
    float* kappa = nullptr;  // [Tmax][8192] key projection output
    float* val = nullptr;    // [Tmax][2048] value projection output
    float* khat = nullptr;   // [Tmax][4][2048] RMSNorm(kappa)
    float* u = nullptr;      // [Tmax][8192] val * gate per stream
    float* nvec = nullptr;   // [Tmax][8192] RMSNorm(u, gamma_conv)
    float* hist = nullptr;   // [8192][9] per-channel conv history
    // P5C-2 large-M prefill projection buffers (null when chunk <= 16).
    int max_M_l = 0;
    float* z_l = nullptr;      // [max_M_l][2048]
    float* kappa_l = nullptr;  // [max_M_l][8192]
    float* val_l = nullptr;    // [max_M_l][2048]
};

bool ple_gpu_context_init(PleGpuContext& c, int Tmax, cudaStream_t stream, std::string& err);
void ple_gpu_context_free(PleGpuContext& c);
void ple_gpu_reset(PleGpuContext& c, cudaStream_t stream);

// Runs the full PLE layer on res_io [T][8192] in place: projections from
// z_dev [T][2048], gated conv, residual add, history update.
void ple_gpu_forward_launch(const Qwen4Gpu& g, PleGpuContext& pc, const float* z_dev,
                            float* res_io, int T, const DenseScratch& dense,
                            cudaStream_t stream);

// P5C-2 large-M PLE path: allocates z/kappa/val buffers sized for max_M and
// reuses the existing 16-row khat/u/nvec staging in batches of 16 tokens
// (history/conv recurrence stays exact in token order).
bool ple_gpu_prefill_init(PleGpuContext& c, int max_M, cudaStream_t stream,
                          std::string& err);
void ple_gpu_forward_prefill_launch(const Qwen4Gpu& g, PleGpuContext& pc,
                                    const float* z_dev, float* res_io, int M,
                                    PrefillDenseScratch& dense, cudaStream_t stream);

// ---- Exact PLE GPU history snapshot / rollback for speculative verification ----
// Snapshot buffers: hist_snap [8192*9] f32, nvec_save [Tmax*8192] f32.
void ple_gpu_snapshot_hist(const PleGpuContext& c, float* hist_snap, cudaStream_t stream);
void ple_gpu_save_nvec(const PleGpuContext& c, int T, float* nvec_save, cudaStream_t stream);
void ple_gpu_rollback_hist_launch(PleGpuContext& c, const float* hist_snap,
                                  const float* nvec_save, int produced, cudaStream_t stream);

// P5B-2D tree PLE: n-gram z rows are gathered on host along the parent chain;
// the gated conv1d walks each node's ancestor chain (lags 3/6/9, falling back
// to the committed 9-row history) without mutating hist; rollback replays the
// winning path's nvec rows (indexed by path.node) into the snapshot history.
void ple_gpu_forward_launch_tree(const Qwen4Gpu& g, PleGpuContext& pc, const float* z_dev,
                                 float* res_io, int T, const DenseScratch& dense,
                                 const TreeMeta* meta_dev, cudaStream_t stream);
void ple_gpu_rollback_hist_tree_launch(PleGpuContext& c, const float* hist_snap,
                                       const float* nvec_rows, const RollbackPath& path,
                                       cudaStream_t stream);

}  // namespace q4
