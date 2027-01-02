#pragma once
// Qwen4 routed-expert MoE kernels for sm_86 (EXL3 4-bit mul1).
// T=1 uses a warp-cooperative streaming GEMV with ld.global.cs.v4.b32.
// T=8/16 uses grouped mma.sync.aligned.m16n8k16 with each unique active
// expert loaded once and multiplied against all tokens routed to it.

#include "format/model.h"
#include "common/doorbell.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace q4 {

constexpr int kMoeHidden = 2048;
constexpr int kMoeInter = 512;
constexpr int kMoeTopK = 8;
constexpr int kMoeMaxRoutes = 128;  // T=16 * top-8
constexpr int kExl3TileWords = 32;  // 32 uint32 words per 16x16 4-bit tile

struct MoeSchedule {
    int T = 0;
    bool grouped = false;  // true -> mma.sync grouped kernel; false -> T=1 GEMV kernel
    int n_routes = 0;
    std::vector<int> route_token;    // [n_routes] token index 0..T-1
    std::vector<int> route_slot;     // [n_routes] uploaded-weight slot
    std::vector<int> route_orig_id;  // [n_routes] original route id token*8+slot_k
    std::vector<float> route_weight; // [n_routes] router weight
    // Grouped schedule (T>1): groups of routes sharing one unique active expert.
    int n_groups = 0;
    std::vector<int> group_slot;    // [n_groups]
    std::vector<int> group_offset;  // [n_groups+1] into group_routes
    std::vector<int> group_routes;  // [n_routes] local route indices, per group
};

struct GpuMoeWeights {
    int n_experts = 0;
    std::vector<int> expert_ids;  // slot -> original expert id
    uint32_t* gate_trellis = nullptr;  // [n_experts * 131072 words]
    uint32_t* up_trellis = nullptr;
    uint32_t* down_trellis = nullptr;
    __half* gate_suh = nullptr;  // [n_experts * 2048]
    __half* gate_svh = nullptr;  // [n_experts * 512]
    __half* up_suh = nullptr;
    __half* up_svh = nullptr;
    __half* down_suh = nullptr;  // [n_experts * 512]
    __half* down_svh = nullptr;  // [n_experts * 2048]
};

struct GpuMoeWorkspace;

struct GpuMoeContext {
    GpuMoeWeights w;
    GpuMoeWorkspace* ws = nullptr;
};

// Allocate workspace and upload weights for the given subset of experts.
// expert_ids maps uploaded slot -> original expert id (e.g. 0..255 for all, or
// the 85% hot subset for hybrid). Requires a synchronize before timing.
bool gpu_moe_init(GpuMoeContext& ctx, const Layer0Model& model,
                  const std::vector<int>& expert_ids, cudaStream_t stream,
                  std::string& err);
void gpu_moe_free(GpuMoeContext& ctx);

// Workspace-only helpers for the 40-layer engine: weights live in the shared
// hot-expert arena (`Qwen4Gpu.layers[i].hot_moe`), so one workspace is allocated
// once and `ctx.w` is swapped to the current layer's GpuMoeWeights per layer.
bool gpu_moe_workspace_init(GpuMoeContext& ctx, cudaStream_t stream, std::string& err);
void gpu_moe_workspace_free(GpuMoeContext& ctx);

// Upload schedule metadata into workspace (call outside timed region).
void gpu_moe_upload_schedule(GpuMoeContext& ctx, const MoeSchedule& s, cudaStream_t stream);
// Upload a per-route is_host mask [T*8] (1 => partial comes from mapped host).
void gpu_moe_upload_host_mask(GpuMoeContext& ctx, const std::vector<uint8_t>& mask,
                              cudaStream_t stream);

// Launch the complete MoE layer (rotate -> gate/up -> SwiGLU -> down ->
// finalize per-route partial -> combine across routed slots in slot order).
// x_dev: [T, 2048] f32; out_dev: [T, 2048] f32.
// partial_host_dev: optional device pointer to mapped pinned host
//   [T*8, 2048] f32 containing cold partials; is_host_dev selects where each
//   route's partial is read. If is_host_dev is null, all partials are read
//   from the device partial buffer (GPU-only mode).
// Launch only the GPU MoE compute pipeline (rotate -> gate/up -> SwiGLU ->
// down -> per-route partial_dev[route_orig]); no final combine.
void gpu_moe_launch_compute(GpuMoeContext& ctx, const MoeSchedule& sched,
                            const float* x_dev, cudaStream_t stream);

// Internal partial_dev buffer pointer (writable workspace, [kMoeMaxRoutes][2048]).
float* gpu_moe_partial_dev(GpuMoeContext& ctx);

// Launch only the final combine over T*8 route slots: is_host[r] selects
// partial_host_dev (mapped CPU partials) vs partial_dev (GPU hot partials).
void gpu_moe_combine_launch(const float* partial_dev, const float* partial_host_dev,
                            const uint8_t* is_host_dev, int T, float* out_dev,
                            cudaStream_t stream, int of16 = 0);
// P2d fused combine + shared-expert add + conditional cold wait.
void gpu_moe_combine_add_wait_launch(const float* partial_dev, const float* partial_host_dev,
                                     const uint8_t* is_host_dev, const float* sh_gated,
                                     const ColdDoorbell* doorbell_dev,
                                     const int32_t* n_cold_dev, int mode, int T,
                                     float* out_dev, cudaStream_t stream, int of16 = 0,
                                     const int* of16_dev = nullptr);

// P1b diagnostic: launch one pipeline stage (0=rotate,1=gate_up,2=gate_up_epi,
// 3=down,4=down_epi) in variant 0=full, 1=load-only, 2=decode-only.
void gpu_moe_probe_launch(GpuMoeContext& ctx, const MoeSchedule& sched, const float* x_dev,
                          int stage, int variant, cudaStream_t stream);

// ---- P2c device-driven schedule + cold job view ----
struct GpuMoeColdView {
    int32_t* n_cold = nullptr;
    int32_t* job_expert = nullptr;
    int32_t* job_token = nullptr;
    int32_t* job_orig = nullptr;
    uint32_t* job_weight_bits = nullptr;
};
void gpu_moe_build_schedule_launch(GpuMoeContext& ctx, const float* top_weights,
                                   const int16_t* hot_slots, const int16_t* cold_slots,
                                   const int32_t* top_ids, int T, int layer, int cold_base,
                                   ColdDoorbell* doorbell, const float* x_dev, int mode,
                                   cudaStream_t stream);
// P7C-5A: fused decode router top-8 + bucketize in one CTA. Computes
// top_ids/top_weights/route_hot_slot/route_cold_slot from gate_out [T][257]
// (bit-identical to router_topk_warp_kernel) then runs the unchanged
// bucketize schedule into the workspace.
void gpu_moe_build_schedule_router_launch(
    GpuMoeContext& ctx, const float* gate_out, int gate_stride,
    const int16_t* hot_map, const int16_t* cold_map, float* top_weights,
    int16_t* route_hot_slot, int16_t* route_cold_slot, int32_t* top_ids,
    int16_t* route_ids_out, const float* x_dev, int T, int layer, int cold_base,
    ColdDoorbell* doorbell, int mode, cudaStream_t stream,
    const int* partial_fp16_dev = nullptr);
// P5C-2 large-M prefill: device count-sort/bucketing of up to T*8=1024 routes,
// grouped EXL3 hot MMA (expert decoded once per group of <=16 routes), and
// grouped cold job descriptors (<=8 routes/task per cold expert) rung on the
// mapped doorbell in the same kernel.
void gpu_moe_build_schedule_prefill_launch(GpuMoeContext& ctx, const float* top_weights,
                                           const int16_t* hot_slots, const int16_t* cold_slots,
                                           const int32_t* top_ids, int T, int layer,
                                           int cold_base, ColdDoorbell* doorbell,
                                           const float* x_dev, cudaStream_t stream,
                                           int cold_mode = kColdModeInt8Vnni);
// P5L-4: M>512 multi-pass routed MoE with a bit-exact (to the M<=512 single
// pass path and the T<=16 decode path) route-order combine.
// (T<=512 single-pass prefill launch, kept unchanged for small chunks.)
void gpu_moe_launch_prefill_dev(GpuMoeContext& ctx, const float* x_dev, int T,
                                cudaStream_t stream);
//
// The routed experts are processed in disjoint contiguous hot-slot ranges
// ("gate/up passes", at most kMoeLargePassRoutes routes each) so every hot
// expert's EXL3 weights are read exactly once per M-token chunk. Each pass
// writes its route's post-SwiGLU pre-permuted activation into an orig-indexed
// hilo_down buffer (`lp_hilo_down`, 2 KiB/route). After all passes, the down
// projection runs once over all hot routes (orig-indexed global group list,
// output split into kMoeLargeColBlocks column blocks so the orig-indexed
// partial buffer fits the existing MoE arena), and the final combine sums
// k=0..7 in original route order (hot partials from the column block, cold
// partials from mapped host) then adds the shared-expert output last - the
// exact operation sequence of moe_combine_add_map_kernel. This keeps
// chunk=1024 bit-identical to 2 x chunk=512 (no FP reassociation, no router
// near-tie flips) while still decoding each expert once per chunk.
constexpr int kMoeLargeMaxPasses = 16;
constexpr int kMoeLargePassRoutes = 5440;  // multiple of 32; phase-A scratch <= 64 MiB
constexpr int kMoeLargeMaxRoutes = 32768;  // T*8 max (T <= 4096)
constexpr int kMoeLargeColBlocks = 4;
constexpr int kMoeLargeColBlock = 512;     // 2048 / kMoeLargeColBlocks
constexpr size_t kMoeLargeProjBytes =
    size_t(kMoeLargePassRoutes + 1) * 2048 * sizeof(uint32_t);
constexpr size_t kMoeLargeYGateBytes =
    size_t(kMoeLargePassRoutes + 1) * 512 * sizeof(float);
constexpr size_t kMoeLargeYUpBytes = size_t(kMoeLargePassRoutes) * 512 * sizeof(float);
constexpr size_t kMoeLargeHiloDownOff =
    size_t(kMoeLargeMaxRoutes) * size_t(kMoeLargeColBlock) * sizeof(float);  // 64 MiB
constexpr size_t kMoeLargeHiloDownBytes =
    size_t(kMoeLargeMaxRoutes + 1) * 512u * sizeof(uint32_t);
constexpr size_t kMoeLargePhaseABytes =
    ((kMoeLargeProjBytes + 255u) & ~size_t(255)) +
    ((kMoeLargeYGateBytes + 255u) & ~size_t(255)) +
    ((kMoeLargeYUpBytes + 255u) & ~size_t(255));
constexpr size_t kMoeLargeArenaBytes =
    ((kMoeLargeHiloDownOff + kMoeLargeHiloDownBytes + 255u) & ~size_t(255));
static_assert(kMoeLargePhaseABytes <= kMoeLargeHiloDownOff,
              "P5L-4 large prefill phase-A scratch must fit before hilo_down");
// Keep the alias of the old single-pass arena binding unchanged for callers.
constexpr int kMoePrefillMaxPasses = kMoeLargeMaxPasses;
void gpu_moe_build_schedule_prefill_plan_launch(
    GpuMoeContext& ctx, const float* top_weights, const int16_t* hot_slots,
    const int16_t* cold_slots, const int32_t* top_ids, int T, int layer, int cold_base,
    ColdDoorbell* doorbell, const float* x_dev, cudaStream_t stream,
    int cold_mode = kColdModeInt8Vnni);
void gpu_moe_build_schedule_prefill_pass_launch(
    GpuMoeContext& ctx, const float* top_weights, const int16_t* hot_slots,
    const int16_t* cold_slots, const int32_t* top_ids, int T, int pass,
    cudaStream_t stream);
void gpu_moe_launch_prefill_pass_dev(GpuMoeContext& ctx, const float* x_dev, int T,
                                     cudaStream_t stream);
// W4A: number of active gate/up passes from the most recent prefill plan
// kernel (1..kMoeLargeMaxPasses). Call only after the plan kernel has
// completed on `stream` (the engine synchronizes after launching the shared
// expert slices so idle passes are never launched).
int gpu_moe_prefill_npasses_sync(GpuMoeContext& ctx);
void gpu_moe_launch_prefill_down_dev(GpuMoeContext& ctx, int T, int col_block,
                                     cudaStream_t stream);
void gpu_moe_combine_large_block_dev(GpuMoeContext& ctx, const float* partial_host_dev,
                                     const uint8_t* is_host_dev, const float* sh_gated,
                                     int T, int col_block, float* out_dev,
                                     cudaStream_t stream, bool do_epilogue = true,
                                     int of16 = 0);
void gpu_moe_wait_cold_prefill_dev(GpuMoeContext& ctx, const ColdDoorbell* doorbell_dev,
                                   const int32_t* n_cold_dev, int mode,
                                   cudaStream_t stream);
// P5J: prefill arena scratch bound by the engine (aliases decode workspace
// during prefill; no allocations are made here).
struct MoePrefillScratch {
    uint32_t* proj_hilo = nullptr;  // [(max_routes+1)][2048] u32 (gate then up pass)
    float* y_gate = nullptr;        // [max_routes+1][512] f32 (hilo_down in-place)
    float* y_up = nullptr;          // [max_routes][512] f32
    float* partial = nullptr;       // [max_routes][2048] f32 rank-indexed (aliases proj_hilo)
    int max_routes = 0;
    // P5L-4 bit-exact large-chunk scratch (carved from the same arena M1+M2+M3
    // bytes: phase-A uses [0, kMoeLargeHiloDownOff), phase-B uses
    // [0, 32 MiB) partial + [32 MiB, +kMoeLargeHiloDownBytes) hilo_down).
    uint32_t* lp_proj_hilo = nullptr;  // [(P+1)][2048] u32
    float* lp_y_gate = nullptr;        // [(P+1)][512] f32
    float* lp_y_up = nullptr;          // [P][512] f32
    float* lp_partial = nullptr;       // [kMoeLargeMaxRoutes][1024] f32 (aliases lp_proj_hilo)
    uint32_t* lp_hilo_down = nullptr;  // [(kMoeLargeMaxRoutes+1)][512] u32 orig-indexed
    int lp_max_routes = 0;             // must equal kMoeLargePassRoutes
    int lp_max_nall = 0;               // must equal kMoeLargeMaxRoutes
    int lp_col_block = 0;              // must equal kMoeLargeColBlock
};
void gpu_moe_bind_prefill_scratch(GpuMoeContext& ctx, const MoePrefillScratch& s);
// P5J prefill combine: hot partials are rank-indexed via orig_to_rank[orig].
void gpu_moe_combine_add_wait_prefill_launch(GpuMoeContext& ctx,
                                             const float* partial_host_dev,
                                             const uint8_t* is_host_dev, const float* sh_gated,
                                             const ColdDoorbell* doorbell_dev,
                                             const int32_t* n_cold_dev, int mode, int T,
                                             float* out_dev, cudaStream_t stream,
                                             int of16 = 0);
// P5J decode-workspace overlay helpers for the engine prefill arena.
uint64_t gpu_moe_overlay_bytes(const GpuMoeContext& ctx);
void* gpu_moe_overlay_rebind(GpuMoeContext& ctx, void* base);
void gpu_moe_launch_compute_dev(GpuMoeContext& ctx, const float* x_dev, int T,
                                cudaStream_t stream);
// P5J: re-zero the decode hilo zero-row sentinels (rows live inside the engine
// prefill arena and are overwritten while prefill is active).
void gpu_moe_zero_decode_sentinels(GpuMoeContext& ctx, cudaStream_t stream);
GpuMoeColdView gpu_moe_cold_view(GpuMoeContext& ctx);
const uint8_t* gpu_moe_host_mask_dev(const GpuMoeContext& ctx);

// ---- Phase 7B: GGUF routed-expert schedule/scratch view ----
// Read-only POD snapshot of the shared MoE workspace arrays used by the GGUF
// expert kernels (moe_gguf.cu). No ownership; valid as long as the workspace
// (and, for prefill, the bound engine prefill arena) is alive.
struct GpuMoeGgufView {
    const int32_t* route_token = nullptr;    // [max_routes] token index
    const int32_t* route_slot = nullptr;     // [max_routes] hot slot
    const int32_t* route_orig = nullptr;     // [max_routes] original route id
    const float* route_weight = nullptr;     // [max_routes]
    const int32_t* n_routes = nullptr;       // device scalar
    const int32_t* group_slot = nullptr;     // [max_groups]
    const int32_t* group_offset = nullptr;   // [max_groups + 1]
    const int32_t* group_routes = nullptr;   // [max_routes] rank indices
    const int32_t* n_groups = nullptr;       // device scalar
    const int32_t* orig_to_rank = nullptr;   // [kColdMaxEntries] prefill combine
    const int32_t* orig_slot = nullptr;      // [kMoeLargeMaxRoutes]
    const float* orig_weight = nullptr;      // [kMoeLargeMaxRoutes]
    const int32_t* dn_group_slot = nullptr;  // [kMoeLargeMaxGroups]
    const int32_t* dn_group_offset = nullptr;
    const int32_t* dn_group_routes = nullptr;
    const int32_t* n_down_groups = nullptr;
    const uint8_t* host_mask = nullptr;      // [kColdMaxEntries]
    // Scratch buffers carved from the existing decode/workspace/prefill arena.
    float* y_inter = nullptr;     // decode: [kMoeMaxRoutes][512] orig-indexed
    float* pf_y_inter = nullptr;  // prefill <=512: [pf_max_routes][512] orig-indexed
    float* pf_partial = nullptr;  // prefill <=512: [pf_max_routes][2048] rank-indexed
    float* partial_dev = nullptr; // decode: [kMoeMaxRoutes][2048] orig-indexed
    float* lp_y_inter = nullptr;  // large: [kMoeLargeMaxRoutes][512] orig-indexed
    float* lp_partial = nullptr;  // large: [kMoeLargeMaxRoutes][1024] orig-indexed
};
GpuMoeGgufView gpu_moe_gguf_view(GpuMoeContext& ctx);
void gpu_moe_reset_stats(GpuMoeContext& ctx, cudaStream_t stream);
void gpu_moe_reset_freq(GpuMoeContext& ctx, cudaStream_t stream);
void gpu_moe_copy_stats(GpuMoeContext& ctx, uint32_t* host_stats, cudaStream_t stream);
void gpu_moe_copy_freq(GpuMoeContext& ctx, uint64_t* host_freq, cudaStream_t stream);

void gpu_moe_launch(GpuMoeContext& ctx, const MoeSchedule& sched,
                    const float* x_dev, float* out_dev,
                    const float* partial_host_dev, const uint8_t* is_host_dev,
                    cudaStream_t stream);

// Validation helpers.
// Exhaustively verifies the device mul1 codebook against the exact host LUT for
// all 65536 states; returns the number of mismatching states.
int gpu_validate_mul1_codebook(cudaStream_t stream);
// Decode a full 4-bit matrix from device trellis into output-major [O][I] f32.
void gpu_decode_w_hat(const uint32_t* trellis_dev, int I, int O, float* what_T_dev,
                      cudaStream_t stream);

}  // namespace q4
