#pragma once
// Phase 5E-1B-i: standalone self-contained Qwen4 MTP drafter GPU module (sm_86).
//
// One native Qwen4 MTP block:
//   input fusion: RMSNorm_2048(embed) -> fc_embedding -> e [2048]
//                 RMSNorm_8192(h_in) -> 4x fc_hidden + e -> R [4][2048]
//   layer 0:      attn HC mixer -> QSA (dedicated 1-layer INT8 paged KV cache)
//                 -> mlp HC mixer -> router + shared expert + 256 routed
//                 experts (all cold, layer-40 ColdExpertEngine INT8 pool)
//                 -> residual combine
//   head:         optional head HC mixer read + native 5-bit EXL3 lm_head.
//
// Dense weight VRAM stays within the P5E1A planner budget mtp_dense_bytes
// (65,068,032 B = 62.05 MiB at Q8/Q8/Q8/Q8+Q8-to-F16-quarter layout; actual
// packed footprint is reported in MtpGpu::dense_bytes). The 1-layer INT8 paged
// KV/indexer cache matches plan_vram().mtp_kv_cache_bytes exactly.

#include "format/qwen4_model.h"
#include "kernels/cpu/cold_expert_avx512.h"
#include "kernels/cuda/dense_ops.h"
#include "kernels/cuda/hc_norm.h"
#include "kernels/cuda/moe_exl3.h"
#include "kernels/cuda/qsa.h"

#include <cstdint>
#include <string>

namespace q4 {

struct MtpGpu {
    // ---- dense weights (device) ----
    Q8MatrixGpu fc_embedding;  // packed Q8_0 [O=2048, I=2048]
    Q8MatrixGpu fc_hidden;     // packed Q8_0 [O=2048, I=2048]
    QsaLayerGpu qsa_layer;     // slot 0: packed Q8 q/k/v/o + F16 index_qk
    SharedGpu shared;          // packed Q8 gate/up/down; gate_weight -> router row 256
    GpuHcContext hc_attn;      // Q8 down/up/inject + F16 raw norm
    GpuHcContext hc_mlp;
    GpuHcContext hc_head;      // no inject
    HcPrefillContext hc_pc;    // large-M HC scratch
    uint16_t* router_gate = nullptr;          // F16 [257][2048] (row 256 = shared gate)
    float* pre_fc_norm_embedding = nullptr;   // f32 [2048] gamma = 1 + w
    float* pre_fc_norm_hidden = nullptr;      // f32 [8192] gamma = 1 + w

    // ---- 1-layer QSA INT8 paged KV/indexer cache + identity page table ----
    int32_t* page_table = nullptr;  // [pages] logical -> physical page
    int pages = 0;

    // ---- scratch (supports M=1 decode and M<=max_chunk prefill) ----
    float* r_mtp = nullptr;      // [max_chunk][8192] 4-stream residual (fusion + layer output)
    float* e_buf = nullptr;      // [max_chunk][2048] fused token embedding
    float* h_norm = nullptr;     // [max_chunk][8192] normalized hidden (4x2048 contiguous)
    float* mixed = nullptr;      // [max_chunk][2048] HC mixed input
    float* attn_out = nullptr;   // [max_chunk][2048]
    float* mlp_out = nullptr;    // [max_chunk][2048]
    float* h_head = nullptr;     // [max_chunk][2048] head HC read buffer
    int16_t* hot_slot_map = nullptr;   // [256] all -1 (MTP has no hot experts)
    int16_t* cold_slot_map = nullptr;  // [256] identity 0..255
    QsaContext kv_mtp;           // 1-layer QSA context (T<=16 + prefill scratch)
    DenseScratch dense_dec;      // T<=16 Q8 activation scratch
    PrefillDenseScratch dense_pre;  // M<=max_chunk Q8 activation scratch
    RouterSharedScratch rs_dec;  // T<=16 router/shared scratch
    GpuMoeContext moe;           // device-driven cold MoE workspace (no hot weights)

    int max_seq_len = 0;
    int max_chunk = 0;
    int kv_mode = 0;  // 0 INT8, 1 Q4Rot, 2 K8V4Rot, 3 K6V4Rot, 4 K8V2Rot, 5 K6V2Rot
    bool initialized = false;

    // Optional externally owned INT8 pool pointers used by mtp_gpu_init() to
    // pack the 256 layer-40 MTP experts with cold_pack_mtp_experts_int8()
    // (ColdExpertEngine keeps its pool pointers private; when unset,
    // mtp_gpu_init() queries them via cold_engine_int8_pool()).
    int8_t* cold_pool_w = nullptr;
    uint16_t* cold_pool_scales = nullptr;
    int16_t* cold_pool_rowsums = nullptr;

    // Persistent layer-40 MTP expert FP16 suh/svh snapshot (~3.75 MiB) owned by
    // MtpGpu so freeing MtpModel::aligned_data after packing never dangles the
    // ExpertHost views read by ColdExpertEngine INT8 worker threads.
    std::vector<uint16_t> expert_suh;  // [256][4608] (gate/up 2048 + down 512)
    std::vector<uint16_t> expert_svh;  // [256][3072] (gate/up 512 + down 2048)

    // Borrowed target scratch flags (engine reuses target DenseScratch,
    // PrefillDenseScratch, RouterSharedScratch, MoEWorkspace, QsaPrefillScratch
    // and HC scratch sequentially; mtp_gpu_free must not release them).
    bool borrowed_dense_dec = false;
    bool borrowed_dense_pre = false;
    bool borrowed_rs_dec = false;
    bool borrowed_moe = false;
    bool borrowed_qsa_prefill = false;
    bool borrowed_hc = false;

    // Exact device byte accounting (filled by mtp_gpu_init).
    uint64_t dense_bytes = 0;
    uint64_t kv_bytes = 0;
    uint64_t scratch_bytes = 0;
};

// Optional target-engine scratch buffers borrowed by mtp_gpu_init() (all
// pointers may be null -> private allocation as in the standalone module).
struct MtpBorrowedScratch {
    const DenseScratch* dense_dec = nullptr;
    const PrefillDenseScratch* dense_pre = nullptr;
    const RouterSharedScratch* rs_dec = nullptr;
    const GpuMoeContext* moe = nullptr;
    const QsaContext* qsa_prefill = nullptr;
    const GpuHcContext* hc_scratch = nullptr;
};

// Supplies the externally owned INT8 pool backing ColdExpertEngine so that
// mtp_gpu_init() can pack the layer-40 MTP experts via
// cold_pack_mtp_experts_int8(). Optional: when unset, mtp_gpu_init() queries
// the pool pointers from the ColdExpertEngine directly.
void mtp_gpu_set_cold_pool(MtpGpu& g, int8_t* pool_weights, uint16_t* pool_scales,
                           int16_t* pool_rowsums);

// Dequantizes + packs all dense MTP weights to VRAM, allocates the 1-layer
// INT8 KV/indexer cache and scratch, snapshots the 256 MTP expert suh/svh
// scales into MtpGpu (repointing MtpModel experts), and packs the 256 MTP
// experts into the ColdExpertEngine layer-40 INT8 pool. Frees m.aligned_data
// on success. borrow may be null (standalone private scratch).
bool mtp_gpu_init(MtpGpu& g, MtpModel& m, ColdExpertEngine& cold, int max_seq_len,
                  int max_chunk, cudaStream_t stream, std::string& err,
                  const MtpBorrowedScratch* borrow = nullptr, int kv_mode = 0);
void mtp_gpu_free(MtpGpu& g);
// Resets the MTP KV/indexer cache state (sequence length -> 0).
void mtp_gpu_reset(MtpGpu& g, cudaStream_t stream);

// Standalone head HC mixer read: h_head [2048] = head_hc.mixed(R_in [8192]).
void mtp_gpu_head_read(MtpGpu& g, const float* R_in_dev, float* h_head_out_dev,
                       cudaStream_t stream);

// Single-token MTP step at absolute position pos (pos >= 0).
//   embed_dev:   target embed_tokens F16 [V][2048] on device (row tok_id).
//   lm_head/lm_s/out_tok_dev: when lm_head && lm_s && out_tok_dev non-null,
//     runs head_hc read -> lm_head_forward_launch -> lm_head_argmax_launch
//     (writing out_tok_dev[0]); otherwise skips head_hc and lm_head entirely
//     (fast KV refresh path).
//   R_out_dev: optional [8192] f32 final residual output.
//   h_head_out_dev: optional [2048] f32 head_hc mixed output (only when head
//     path runs and non-null; otherwise internal g.h_head holds it).
void mtp_gpu_step(MtpGpu& g, const uint16_t* embed_dev, const Exl3Gpu* lm_head,
                  LmHeadContext* lm_s, ColdExpertEngine& cold, const float* h_in_dev,
                  uint32_t tok_id, int pos, float* R_out_dev, float* h_head_out_dev,
                  uint32_t* out_tok_dev, cudaStream_t stream);
// Phase 5E-1C engine overload: step with a pre-decoded FP32 [2048] target
// embedding row on device (EXL3 ring-decoded on host via embed_decode_row);
// identical to mtp_gpu_step except mtp_input_fusion reads FP32 directly.
void mtp_gpu_step_emb(MtpGpu& g, const float* emb_2048_dev, const Exl3Gpu* lm_head,
                      LmHeadContext* lm_s, ColdExpertEngine& cold, const float* h_in_dev,
                      int pos, float* R_out_dev, float* h_head_out_dev,
                      uint32_t* out_tok_dev, cudaStream_t stream);

// Variant that reads the step's input token id from device memory (*tok_id_dev)
// instead of a host scalar, allowing K draft steps to chain fully on-device
// with a single host synchronization.
void mtp_gpu_step_devtok(MtpGpu& g, const uint16_t* embed_dev, const Exl3Gpu* lm_head,
                         LmHeadContext* lm_s, ColdExpertEngine& cold, const float* h_in_dev,
                         const uint32_t* tok_id_dev, int pos, float* R_out_dev,
                         float* h_head_out_dev, uint32_t* out_tok_dev, cudaStream_t stream);

// Batched M (1..max_chunk, <=128) MTP layer-0 KV prefill at positions
// [pos0 .. pos0+M-1] (chunked QSA + grouped cold layer-40 doorbell). Final
// residual is written into g.r_mtp ([M][8192], stride 8192); head_hc/lm_head
// are not run.
void mtp_gpu_prefill_chunk(MtpGpu& g, const uint16_t* embed_dev, ColdExpertEngine& cold,
                           const float* h_in_dev, const uint32_t* tok_ids_dev, int M,
                           int pos0, cudaStream_t stream);
// Phase 5E-1C engine overload: reads pre-decoded FP32 embeddings
// embs_M_2048_dev [M][2048] (token t_{pos0+1}.. for MTP KV cells pos0..pos0+M-1).
void mtp_gpu_prefill_chunk_emb(MtpGpu& g, const float* embs_M_2048_dev,
                               ColdExpertEngine& cold, const float* h_in_dev, int M,
                               int pos0, cudaStream_t stream);

}  // namespace q4
