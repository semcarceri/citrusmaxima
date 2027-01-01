#pragma once
// Fused Qwen4 4-stream Hyper-Connection + grouped Gemma RMSNorm (sm_86).
// P5A-Core: all 81 HC mixers (down, up, inject) are Q8_0; down/up run on
// mma.sync.m16n8k32.s8 with split-K partials, inject uses coalesced Q8 dot.
// Single cooperative kernel launch performs:
//   grouped RMSNorm (4 streams, E=2048, multiplier 1+weight)
//   low-rank down [256,8192] + SiLU / HC
//   up [8192,256] + sigmoid + gated mean
//   injection [4,8192] + 2*sigmoid + residual update
// Supports T=1..16.

#include "format/model.h"
#include "memory/vram_planner.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <string>

namespace q4 {

struct PrefillDenseScratch;

struct GpuHcContext {
    // P5A-Core Q8_0 weights (views into the dense arena, or standalone for
    // hc_gpu_init microbench). down/up use the packed m16n8k32 layout;
    // inject is row-major Q8 [4][8192] with f16 block scales (null for head).
    const int8_t* down_w = nullptr;      // packed down O=256, I=8192
    const uint16_t* down_sc = nullptr;   // packed half2 scales [16][256][8]
    const int8_t* up_w = nullptr;        // packed up O=8192, I=256
    const uint16_t* up_sc = nullptr;     // packed half2 scales [512][8][8]
    const int8_t* inject_w = nullptr;    // row-major Q8 [4][8192]
    const uint16_t* inject_sc = nullptr; // f16 [4][256]
    const __half* norm = nullptr;        // [8192]
    float* xn = nullptr;                 // [Tmax][H]
    float* lo = nullptr;                 // [Tmax][R]
    float* inj = nullptr;                // [Tmax][HC]
    float* gate_buf = nullptr;           // [Tmax][H]
    float* partial = nullptr;            // [Tmax][R]
    uint2* bpack = nullptr;              // packed act [2][H/32][32] uint2
    float* bscale = nullptr;             // packed scales [H/32][16] f32
    int Tmax = 16;
    int R = 256;
    int E = 2048;
    int HC = 4;
};

bool hc_gpu_init(GpuHcContext& ctx, const HcHost& hc, cudaStream_t stream, std::string& err);
void hc_gpu_free(GpuHcContext& ctx);

// Scratch-only allocation (for the 40-layer engine: weight pointers in the
// GpuHcContext are views into the dense arena; all 81 mixers share one scratch).
bool hc_gpu_scratch_init(GpuHcContext& ctx, int Tmax, cudaStream_t stream, std::string& err);
void hc_gpu_scratch_free(GpuHcContext& ctx);

// Full HC cycle: optional xn_out / injection_out expose intermediates for
// validation. res_new is res + block_out * injection (streams contiguous).
void hc_gpu_launch(GpuHcContext& ctx, const float* res_dev, const float* block_out_dev,
                   int T, float* mixed_dev, float* res_new_dev,
                   float* xn_out_dev, float* inj_out_dev, cudaStream_t stream);

// Split HC cycle (T=1..16): mix_launch computes xn/lo/inj/gate and `mixed`
// from res only; combine_launch updates res_new = res + block_out * inj.
void hc_gpu_mix_launch(GpuHcContext& ctx, const float* res_dev, int T, float* mixed_dev,
                       cudaStream_t stream);
void hc_gpu_combine_launch(GpuHcContext& ctx, const float* res_dev, const float* block_out_dev,
                           int T, float* res_new_dev, cudaStream_t stream);
// P2d fused prev-combine + mix: applies res_io += block_out * prev_inj in
// place (when block_out != nullptr), then computes xn/lo/inj/up gates and
// `mixed` = 0.25 * sum_s sigmoid(up.lo) * xn. inj is overwritten with this
// mixer's injection (if inject exists), so prev_inj may alias ctx.inj.
void hc_gpu_mix_combine_launch(GpuHcContext& ctx, float* res_io, const float* block_out,
                               const float* prev_inj, int T, float* mixed,
                               cudaStream_t stream);

// ---- Phase 5C-2: large-M chunked prefill HC mixer ----
struct HcPrefillContext {
    int max_M = 0;
    float* xn = nullptr;        // [max_M][8192] (legacy/test emission only)
    float* lo = nullptr;        // [max_M][256]
    float* inj = nullptr;       // [max_M][4] shared sequential injection buffer
    float* gate_buf = nullptr;  // [max_M][8192] down/inj scratch + inv_rms tail
    bool owns_xn = true, owns_gate = true;
    bool initialized = false;
    bool emit_xn = false;       // test hook: fused cnorm also writes pc.xn
};
bool hc_prefill_context_init(HcPrefillContext& pc, int max_M, cudaStream_t stream,
                             std::string& err);
void hc_prefill_context_free(HcPrefillContext& pc);
// Optional scratch aliasing (engine shares xn with PLE kappa and gate_buf with
// GDN qkv: those subsystems are strictly sequential across layers).
void hc_prefill_context_alias(HcPrefillContext& pc, float* xn_alias, float* gate_alias);

// Full HC mixer for M tokens: combine+norm+Q8 quantization -> down [256,8192]
// with 0.25*SiLU epilogue -> quantize lo -> up [8192,256] -> sigmoid gated
// mean -> inject dot.
void hc_prefill_mix_combine_launch(GpuHcContext& ctx, HcPrefillContext& pc,
                                   PrefillDenseScratch& dense, float* res_io,
                                   const float* block_out, const float* prev_inj, int M,
                                   float* mixed, cudaStream_t stream);
// P5L-3B unit-test parity reference: the pre-fusion 6-launch prefill HC path.
void hc_prefill_mix_combine_legacy_launch(GpuHcContext& ctx, HcPrefillContext& pc,
                                          PrefillDenseScratch& dense, float* res_io,
                                          const float* block_out, const float* prev_inj, int M,
                                          float* mixed, cudaStream_t stream);
void hc_prefill_combine_launch(HcPrefillContext& pc, const float* res,
                               const float* block_out, int M, float* res_new,
                               cudaStream_t stream);

}  // namespace q4
