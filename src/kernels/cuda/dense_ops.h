#pragma once
// Dense Q8/F16 linear kernels, native 5-bit EXL3 lm_head, on-GPU argmax/top-k,
// and device-side MoE router + shared expert for CitrusMaxima (sm_86).

#include "format/qwen4_model.h"

#include <cstdint>
#include <cuda_runtime.h>
#include <string>

namespace q4 {

struct DenseScratch {
    int max_T = 16;
    int max_I = 4096;
    // Legacy row-major single-pass Q8 activation (read only by non-packed
    // row-major weights, i.e. untouched DFlash2 draft matrices).
    int8_t* xq = nullptr;     // [max_T][max_I] int8
    float* xsc = nullptr;     // [max_T][max_I/32]
    // Packed mma.sync.m16n8k32.s8 activation fragments:
    //   bpack [2][max_I/32][32] uint2 = {b0, b1} per lane,
    //   bscale [max_I/32][16] f32 (tokens padded to 16).
    uint2* bpack = nullptr;
    float* bscale = nullptr;
    bool need_rowmajor = true;  // false for the Qwen4 engine (all packed weights)
    bool initialized = false;
};

bool dense_scratch_init(DenseScratch& s, int max_T, int max_I, cudaStream_t stream, std::string& err);
void dense_scratch_free(DenseScratch& s);

// Single-pass Q8_0 activation quantizer writing the packed mma B-fragment
// layout into caller-provided buffers (used by the HC mixers). Capacity:
// bpack >= 2*(I/32)*32 uint2, bscale >= (I/32)*16 float. T in 1..16.
void q8_quantize_packed_launch(const float* x, int T, int I, uint2* bpack, float* bscale,
                               cudaStream_t stream);

// y[t][o] = sum_i x[t][i] * dequant(W_q8[o][i]) with per-32 block weight and
// activation scales; T in 1..16, I multiple of 128. Packed Q8 weights use the
// mma.sync.m16n8k32.s8 path; non-packed row-major weights (DFlash2) use dp4a.
void q8_linear_launch(const Q8MatrixGpu& W, const float* x, int T, float* y,
                      const DenseScratch& scratch, cudaStream_t stream);

// P2d split Q8 API: quantize an activation matrix once, then run one or more
// Q8 GEMMs against the cached Q8 activation (qkv+z / q+k+v share input).
void q8_quantize_launch(const float* x, int T, int I, const DenseScratch& scratch,
                        cudaStream_t stream);
void q8_gemm_launch(const Q8MatrixGpu& W, int T, const DenseScratch& scratch, float* y,
                    cudaStream_t stream);

// P5B-3A: packed Q8 T=8 multi-matrix GEMM (up to 3 matrices sharing bpack) and
// packed Q8 GEMM fused with the grouped residual conv epilogue (DFlash2).
void q8_gemm_packed_multi_t8_launch(const Q8MatrixGpu& A, float* ya, const Q8MatrixGpu& B,
                                    float* yb, const Q8MatrixGpu* C, float* yc,
                                    const DenseScratch& sc, cudaStream_t stream);
void q8_gemm_packed_conv_t8_launch(const Q8MatrixGpu& W, const DenseScratch& sc,
                                   const float* base, const float* dyn, int which,
                                   float* hidden, cudaStream_t stream);

// P5B-3B-1: packed Q8 GEMM over a single combined weight matrix W ([O0+O1, I])
// writing the first O0 rows to y0 ([T][O0]) and the remaining O1 rows to y1
// ([T][O1]) in one launch (GDN in_proj_qkv + in_proj_z; bit-identical to two
// q8_gemm_launch calls).
void q8_gemm_packed_qkvz_launch(const Q8MatrixGpu& W, int O0, int O1, float* y0, float* y1,
                                int T, const DenseScratch& sc, cudaStream_t stream);

// P5K-2C-1: fused three-matrix packed GEMM (QSA q+k+v) in a single launch
// spanning Oq+Ok+Ov output tiles (bit-identical to 3 q8_gemm_launch calls).
void q8_gemm_packed_qkv3_launch(const Q8MatrixGpu& Wq, float* yq, const Q8MatrixGpu& Wk,
                                float* yk, const Q8MatrixGpu& Wv, float* yv, int T,
                                const DenseScratch& sc, cudaStream_t stream);


// y[t][o] = sum_i x[t][i] * W_f16[o][i]; T in 1..16, I multiple of 8.
void f16_linear_launch(const uint16_t* W_f16, int O, int I, const float* x, int T,
                       float* y, cudaStream_t stream);

// ---- lm_head native 5-bit EXL3 / Phase 7B GGUF Q6_K ----
// When lm.is_gguf is true, lm_head_forward_launch, lm_head_forward_argmax_launch
// and lm_head_topk16_fused_launch automatically dispatch to the warp-per-row
// raw Q6_K kernels (T<=16 forward/argmax, T<=8 draft shortlist compact
// logits reusing topk16_compact_split/merge); the EXL3 paths are untouched.
struct LmHeadContext {
    int Tmax = 16;
    int vocab = Qwen4Config::kVocab;
    uint16_t* xh = nullptr;      // [Tmax][2048] rotated half activations
    float* logits = nullptr;     // [Tmax][vocab] f32
    int32_t* argmax = nullptr;   // [Tmax]
    int32_t* topk_ids = nullptr; // [Tmax][8]
    float* topk_vals = nullptr;  // [Tmax][8]
    // P5K-2C-1 compact-logits scratch for the topk16 selector:
    // [8][topk_blocks*128] floats written by lm_head_compact_logits_kernel,
    // plus tiny [8][16][16] stage-2 split partial values/ids.
    float* part_vals = nullptr;
    int32_t* part_ids = nullptr;
    float* topk_logits = nullptr;
    int topk_blocks = 0;
    // Packed rotated activation fragment layout for the T<=8 single-MMA path:
    // [128 K-tiles][2 regs][32 lanes] u32 (32 KiB, fully coalesced per warp).
    uint32_t* xpack = nullptr;
    // P5B-3A draft-selector shortlist: device array of real 128-row lm_head
    // block indices {0..n-1} + the 3 special-token blocks (247936..248319).
    // The target verify path always reads the full vocab (lm_head_forward_launch
    // never uses this map); only the draft selector scans the shortlist.
    int32_t* short_map = nullptr;
    int short_blocks = 0;
    // P5D fused argmax partials (1 float + 1 int per token per 128-output
    // block, nb = vocab/128) + index of the [T][nb] layout.
    float* pv = nullptr;
    int32_t* pi = nullptr;
    int nb_argmax = 0;
};

bool lm_head_context_init(LmHeadContext& c, int Tmax, cudaStream_t stream, std::string& err);
void lm_head_context_free(LmHeadContext& c);

// Writes c.logits [T][V] = svh * H_O( W_hat^T ( H_I( suh * x ) ) ).
// T in 1..16. Attributes T=1..16 through padded 16-row MMA.
void lm_head_forward_launch(const Exl3Gpu& lm, const float* x, int T, LmHeadContext& c,
                            cudaStream_t stream);
// P5D fused forward + argmax: identical logits/argmax to lm_head_forward_launch
// followed by lm_head_argmax_launch, but never materializes [T][V] logits
// (each CTA writes one (val, idx) per token per 128-output block = 124 KiB at
// T=8 instead of 7.95 MiB, then a tiny final reduction). T in 1..16.
void lm_head_forward_argmax_launch(const Exl3Gpu& lm, const float* x, int T,
                                   LmHeadContext& c, int32_t* out_idx,
                                   cudaStream_t stream);
// When enabled, the fused forward+argmax kernels also materialize the full
// [T][V] logits into LmHeadContext::logits (needed by stochastic sampling).
// Disabled by default so greedy decode keeps the zero-logits-traffic fast path.
// State is a device symbol read at execution time, so captured CUDA graphs and
// eager launches both honor the latest mode without recapture or extra passes.
void lm_head_set_materialize_logits(bool enable, cudaStream_t stream);
void lm_head_argmax_launch(const float* logits, int T, int V, int32_t* out_idx,
                           cudaStream_t stream);
// Top-k (k in 1..8) by logit descending, ties lower vocab index first.
void lm_head_topk_launch(const float* logits, int T, int V, int k, int32_t* out_ids,
                         float* out_vals, cudaStream_t stream);
// Top-16 by logit descending (ties lower vocab index first) for DFlash2 selector.
// out_ids / out_vals have stride 16 per row.
void lm_head_topk16_launch(const float* logits, int T, int V, int32_t* out_ids,
                           float* out_vals, cudaStream_t stream);
// Fused batched selector (T <= 8): reads the 5-bit EXL3 trellis ONCE for all
// T draft rows, writing compact 128-logit blocks to c.topk_logits, then runs
// a split stage-2 exact top-16 (deterministic, ties lower vocab id) so the
// 304 MB lm_head weights are never re-read per draft row. Results match
// lm_head_forward_launch + topk16 bit-for-bit.
// T<=8 activations are packed into the coalesced L1-resident m16n8k16 fragment
// buffer c.xpack (128 K-tiles x 2 regs x 32 lanes u32) by lm_head_pack_x_kernel;
// lm_head_forward_launch uses the same packed path for T<=8.
void lm_head_topk16_fused_launch(const Exl3Gpu& lm, const float* x, int T,
                                 LmHeadContext& c, int32_t* out_ids, float* out_vals,
                                 cudaStream_t stream);

// ---- router + shared expert ----
struct RouterSharedScratch {
    int Tmax = 16;
    float* router_logits = nullptr;    // [Tmax][256]
    int32_t* top_ids = nullptr;        // [Tmax][8]
    float* top_weights = nullptr;      // [Tmax][8]
    uint8_t* is_cold = nullptr;        // [Tmax][8]
    float* router_gate_out = nullptr;  // [Tmax][257] (row 256 = shared gate scalar)
    int16_t* route_hot_slot = nullptr; // [Tmax][8] hot slot map result (-1 cold)
    int16_t* route_cold_slot = nullptr;// [Tmax][8] cold slot map result (-1 hot)
    float* sh_gate = nullptr;          // [Tmax][512]
    float* sh_up = nullptr;            // [Tmax][512]
    float* sh_hidden = nullptr;        // [Tmax][512]
    float* sh_out = nullptr;           // [Tmax][2048]
    float* sh_gate_scalar = nullptr;   // [Tmax]
    float* sh_gated = nullptr;         // [Tmax][2048]
};

bool router_shared_scratch_init(RouterSharedScratch& s, int Tmax, cudaStream_t stream,
                                std::string& err, int Troute_max = 0);
void router_shared_scratch_free(RouterSharedScratch& s);

// router: logits from F16 [256][2048], softmax, top-8, renormalize;
// optional expert_hot[256] device array -> writes is_cold[t*8+k] = !expert_hot[id].
void router_launch(const uint16_t* router_f16, const float* x, int T,
                   RouterSharedScratch& s, const uint8_t* expert_hot, cudaStream_t stream);

// shared expert: s = W_down * swiglu(W_gate*x, W_up*x); gated = s * sigmoid(gate_w . x).
void shared_expert_launch(const SharedGpu& w, const uint16_t* gate_weight_f16,
                          const float* x, int T, RouterSharedScratch& s,
                          const DenseScratch& dense, cudaStream_t stream);

void router_shared_launch(const uint16_t* router_f16, const SharedGpu& w,
                          const uint16_t* gate_weight_f16, const float* x, int T,
                          RouterSharedScratch& s, const DenseScratch& dense,
                          const uint8_t* expert_hot, cudaStream_t stream);

// P2c fused router + shared expert:
//  - router_gate_f16 is [257][2048] F16: rows 0..255 router logits, row 256 the
//    shared_expert_gate scalar row.
//  - router_launch_fused runs the fast warp-parallel top-8 kernel and writes
//    top ids/weights plus per-route hot/cold slot map lookups. Optional
//    route_ids_out (mapped-pinned host buffer, stride 8 per token) captures the
//    selected expert ids for dynamic hot-expert tracking.
//  - shared_expert_fused_launch quantizes x once, computes Q8 gate/up + SwiGLU
//    in one kernel, quantizes hidden [T][512] and computes Q8 down *
//    sigmoid(gate_scalar) in one kernel. `dense` supplies the Q8 activation
//    scratch; gate_scalar is row 256 of s.router_gate_out (stride 257).
void router_linear_launch(const uint16_t* router_gate_f16, const float* x, int T,
                          RouterSharedScratch& s, cudaStream_t stream);
void router_launch_fused(const uint16_t* router_gate_f16, const float* x, int T,
                         RouterSharedScratch& s, const int16_t* hot_slot_map,
                         const int16_t* cold_slot_map, cudaStream_t stream,
                         int16_t* route_ids_out = nullptr);
void shared_expert_fused_launch(const SharedGpu& w, const float* x,
                                const RouterSharedScratch& s, const DenseScratch& dense,
                                int T, cudaStream_t stream);
// P7C-5A: shared_expert_fused_launch with the cold==0 MoE combine fused into
// the Q8 down epilogue (out receives sum_{k=0..7} partial[t*8+k] + shared out,
// bit-identical to moe_combine_add_kernel). Requires Q8 packed shared weights.
void shared_expert_fused_combine_launch(const SharedGpu& w, const float* x,
                                        const RouterSharedScratch& s,
                                        const DenseScratch& dense, int T,
                                        const float* partial, float* out,
                                        cudaStream_t stream);
// Wave 8B: split shared gate/up and down+combine so gate/up can run on an
// auxiliary stream concurrently with the routed MoE while preserving stream
// event ordering (bit-identical).
void shared_expert_fused_combine_gate_up_launch(const SharedGpu& w, const float* x,
                                                const RouterSharedScratch& s,
                                                const DenseScratch& dense, int T,
                                                cudaStream_t stream);
void shared_expert_fused_combine_down_launch(const SharedGpu& w,
                                             const RouterSharedScratch& s,
                                             const DenseScratch& dense, int T,
                                             const float* partial, float* out,
                                             cudaStream_t stream);

// ---- Phase 5C-2: large-M (T>16, up to 128/256) chunked prefill pipeline ----
// Separate scratch and kernels so all T<=16 decode/graph paths stay untouched.
struct PrefillDenseScratch {
    int max_M = 0;
    int max_I = 0;
    // Packed mma B fragments: [NTmax][nb][32] uint2 (NTmax = ceil(max_M/8)).
    uint2* bpack = nullptr;
    // Per-block activation scales [nb][max_M] f32 (b-major, token contiguous).
    float* bscale = nullptr;
    // Split-K segment partials [8][max_M][512] f32 (small-O GEMMs only).
    float* part = nullptr;
    bool initialized = false;
};

bool prefill_dense_scratch_init(PrefillDenseScratch& s, int max_M, int max_I,
                                cudaStream_t stream, std::string& err);
void prefill_dense_scratch_free(PrefillDenseScratch& s);

// Quantize x [M][I] f32 once into packed Q8_0 fragments (NT=ceil(M/8) blocks
// of 8 tokens) with exact per-(token,32-block) max/rounding.
void q8_quantize_prefill_launch(const float* x, int M, int I, const PrefillDenseScratch& sc,
                                cudaStream_t stream);

enum PrefillEpi : int {
    kPrefillEpiNone = 0,
    kPrefillEpiSilu025 = 1,  // y = silu(0.25 * v) (HC down mixer)
};

// y[t][o] = x[t] . dequant(W[o]) for M tokens (M>16, <= max_M), Q8/Q4/Q5/Q6
// packed weights, custom tiled mma.sync.m16n8k32.s8 kernel (BM=16, BN=64).
void q8_gemm_prefill_launch(const Q8MatrixGpu& W, int M, const PrefillDenseScratch& sc,
                            float* y, int epi, cudaStream_t stream);

// Fused GDN qkv + z split: W is one contiguous [O0+O1][I] packed matrix.
void q8_gemm_prefill_qkvz_launch(const Q8MatrixGpu& W, int O0, int O1, float* y0,
                                 float* y1, int M, const PrefillDenseScratch& sc,
                                 cudaStream_t stream);

// Large-M tiled F16 Tensor-Core linear: y[t][o] = sum_i x[t][i] * W_f16[o][i]
// (mma.sync.m16n8k16.f32.f16, BM=64 output rows x BN=32 tokens, W staged once
// per tile in smem for all 8 warps; x f32 converted to f16 on the fly).
// I must be a multiple of 64. Writes rows with stride out_stride.
void f16_linear_prefill_launch(const uint16_t* W_f16, int O, int I, const float* x, int M,
                               int out_stride, float* y, cudaStream_t stream);
// P5C-2B paired variant: rows [0,O0) from W0 -> y0 (stride ys0), rows
// [O0,O0+O1) from W1 -> y1 (stride ys1) in one launch (GDN in_b + in_a).
void f16_linear_pair_prefill_launch(const uint16_t* W0, int O0, int I, float* y0, int ys0,
                                    const uint16_t* W1, int O1, float* y1, int ys1,
                                    const float* x, int M, cudaStream_t stream);

// Large-M router + shared expert (separate scratch sized for M tokens; reuses
// the same per-token softmax/top-8 math as the T<=16 fast router).
void router_prefill_launch(const uint16_t* router_gate_f16, const float* x, int M,
                           RouterSharedScratch& s, const int16_t* hot_slot_map,
                           const int16_t* cold_slot_map, cudaStream_t stream,
                           int16_t* route_ids_out = nullptr,
                           float* gate_scalars_out = nullptr);
void shared_expert_prefill_launch(const SharedGpu& w, const float* x,
                                  RouterSharedScratch& s, PrefillDenseScratch& dense,
                                  int M, cudaStream_t stream,
                                  const float* gate_vals = nullptr, int gate_stride = 0);

}  // namespace q4
