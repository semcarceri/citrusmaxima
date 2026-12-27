#pragma once
// Phase 7B-1a: GGUF (GSQ-RCO Q3_K family) routed-expert MoE kernels (sm_86).
//
// Warp-per-output-row dequant-dot kernels with lane-per-element-in-32-subblock
// coalesced loads and R_TILE=8 route tiles:
//   - moe_gguf_gate_up_swiglu_kernel<GateQT, UpQT>: reads each gate/up row once
//     per tile, shares it across <=8 routes for that expert group, applies
//     silu(g)*u in registers, writes y_inter[orig_route][512].
//   - moe_gguf_down_kernel<DownQT>: reads each down row once per tile, writes
//     weighted partials (decode orig-indexed, prefill rank-indexed, large-M
//     2x1024 column-block orig-indexed).
// Schedules, cold doorbell jobs, and route combine are reused unchanged from
// moe_exl3 (zero new combine kernels, canonical k=0..7 + sh_gated order).

#include "format/qwen4_model.h"
#include "kernels/cuda/moe_exl3.h"

#include <cstdint>
#include <cuda_runtime.h>
#include <string>

namespace q4 {

// Device-copyable snapshot of one layer's resident GGUF expert placement.
struct GgufMoeSnapshot {
    const uint8_t* gate = nullptr;
    const uint8_t* up = nullptr;
    const uint8_t* down = nullptr;
    uint64_t gate_stride = 0, up_stride = 0, down_stride = 0;
    uint64_t gate_row_bytes = 0, up_row_bytes = 0, down_row_bytes = 0;
    uint32_t gate_type = 0, up_type = 0, down_type = 0;
    int n_hot = 0;
    uint32_t repack_mask = 0;  // bit0 gate / bit1 up / bit2 down in L32 layout
};

// Supported routed-expert quant types: Q2_0(42), Q2_K(10), Q3_K(11),
// Q4_K(12), Q5_K(13).
bool moe_gguf_type_supported(uint32_t ggml_type);

// Validates the per-layer placement and returns the POD snapshot used by the
// launchers. Throws std::runtime_error with a descriptive message on any
// unsupported type / stride mismatch.
GgufMoeSnapshot moe_gguf_snapshot(const GgufMoeGpu& w);
// Phase 8D: true when the layer's repacked gate/up share one quant type so
// the large-M prefill path can run the one-shot global group schedule.
bool moe_gguf_large_oneshot_ok(const GgufMoeGpu& w);

// Phase 8B (O1): in-place L32 repack of the hot GGUF expert arenas:
//   gate/up: [n_hot][512 rows * 8 blocks], down: [n_hot][2048 rows * 2 blocks].
// Each 32-row tile is permuted within its own byte range (zero extra VRAM).
// Returns bit0 = gate repacked, bit1 = up, bit2 = down (unsupported types are
// left raw). Binds via a weak symbol from qwen4_model.cpp so targets that do
// not link moe_gguf.cu still link.
extern "C" uint32_t q4_moe_gguf_repack_hot_launch(
    uint8_t* gate, uint8_t* up, uint8_t* down, uint32_t gate_type, uint32_t up_type,
    uint32_t down_type, uint64_t gate_stride, uint64_t up_stride, uint64_t down_stride,
    int n_hot, cudaStream_t stream);

// Phase 8M (O1 + O2): after an elastic hot-expert restore copied raw GGUF
// blocks into one hot slot, re-apply the in-place L32 repack to that slot
// when its matrix was repacked at load (repack_mask bit). No-op otherwise.
void moe_gguf_repack_slot_launch(const GgufMoeGpu& w, int slot, cudaStream_t stream);

// Compute-only GGUF routed MoE launches (combine/shared add stay caller-side):
//   decode  (T <= 16): reads schedule built by gpu_moe_build_schedule_launch,
//     writes orig-indexed partial_dev (CUDA-graph safe; zero host syncs).
//   prefill (T <= 512): reads schedule built by
//     gpu_moe_build_schedule_prefill_launch, writes rank-indexed pf_partial.
//   large prefill (M=1024): pass gate/up writes orig-indexed lp_y_inter;
//     down(col_block) reads dn_group_* and writes weighted lp_partial.
void moe_gguf_launch_decode(GpuMoeContext& ctx, const GgufMoeGpu& w,
                            const float* x_dev, int T, cudaStream_t stream);
// Diagnostic: run one stage of the decode path (0 = gate/up, 1 = down,
// -1 = both, identical to moe_gguf_launch_decode). Used by isolated O1
// microbenchmarks to time moe.gguf_gu / moe.gguf_dn separately.
void moe_gguf_launch_decode_stage(GpuMoeContext& ctx, const GgufMoeGpu& w,
                                  const float* x_dev, int T, int stage,
                                  cudaStream_t stream);
void moe_gguf_launch_prefill(GpuMoeContext& ctx, const GgufMoeGpu& w,
                             const float* x_dev, int T, cudaStream_t stream);
void moe_gguf_launch_prefill_pass(GpuMoeContext& ctx, const GgufMoeGpu& w,
                                  const float* x_dev, int T, cudaStream_t stream);
void moe_gguf_launch_prefill_down(GpuMoeContext& ctx, const GgufMoeGpu& w, int T,
                                  int col_block, cudaStream_t stream);

}  // namespace q4
