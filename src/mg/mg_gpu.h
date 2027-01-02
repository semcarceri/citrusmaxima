#pragma once
// Muse Glimmer 1.5 30B GPU engine (sm_86, smem <= 50 KiB/CTA, 0 spills).
// Implements the exact forward pass with host-mmap BF16 token_embd, hybrid KV
// (39 SWA fp16 2048-ring + 13 global fp16/k8v4rot), per-stage timing and
// teacher-forced logits / PPL head paths.
#include "mg/mg_config.h"
#include "mg/mg_model.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace mg {

enum class KvMode { Fp16 = 0, K8V4Rot = 1 };

struct MgGpuOptions {
    int max_ctx = 8192;          // KV capacity (positions) for global layers
    KvMode kv_mode = KvMode::Fp16;
    int max_chunk = 8192;        // prefill chunk size (T <= max_chunk)
    int head_block_rows = 4096;  // lm_head blocked GEMM rows
    bool profile = false;
    bool verbose = false;
    bool prefill_exact = false;   // M1 row-major f16 dequant-scratch path (calibration)
    bool prefill_f16acc = false;  // diagnostic FP16-accumulate GEMM (+ K_flush)
    int k_flush = 64;             // 32/64/128 for prefill_f16acc
    // M5 W8A8 coarse-group INT8-TC prefill (mg_tc_s8_coarse_gemm.cuh +
    // mg_s8_coarse_kernels.cuh). false = exact M2A blocked FP16 fallback.
    // Incompatible with prefill_exact / prefill_f16acc.
    bool prefill_s8_coarse = false;
    int s8_group = 64;            // weight/activation scale group: 64 | 256 | 512
    bool s8_magic = false;        // magic-I2F bias-fold conversion (approximate)
    bool attn_fp32_accum = false; // diagnostic M1 scalar FP32 attention kernel
    bool decode_exact = false;     // M1 scalar decode path (parity/calibration)
    bool no_graphs = false;        // disable CUDA graph capture
    // DFlash-2 target hidden tap ring: capture residual-stream outputs after
    // 0-indexed layers [1,13,25,37,49] into [2048][5][6656] F32 slot-major
    // (slot = absolute_pos & 2047) during prefill/decode/verify. Zero overhead
    // when false (no allocation, no tap kernels launched).
    bool dflash_taps = false;
};

enum class MgStage : int {
    EmbdH2D = 0,
    Dequant,
    AttnNorm,
    QkvgProj,
    QkNormRope,
    AttnSwa,
    AttnGlobal,
    AttnGateOut,
    PostAttnNorm,
    FfnNorm,
    FfnGateUp,
    FfnDown,
    PostFfnNorm,
    LmHead,
    Misc,
    Count,
};

const char* mg_stage_name(MgStage s);

// Vision embedding span for multimodal prefill: `count` consecutive F32 rows
// [count][kHidden] (already normalized exactly once, e.g. perception RMSNorm)
// replacing the token embedding rows [start, start+count) of the prompt.
struct MgVisionSpan {
    int start = 0;            // first token row (chunk-local for prefill_chunk_mm)
    int count = 0;            // number of rows
    const float* rows = nullptr;  // [count][kHidden] F32 row-major
};

struct MgGpuMetrics {
    double stage_ms[static_cast<int>(MgStage::Count)] = {};
    double total_ms = 0.0;
    uint64_t tokens = 0;  // tokens processed in profiled region
};

class MgGpu {
public:
    MgGpu();
    ~MgGpu();
    MgGpu(const MgGpu&) = delete;
    MgGpu& operator=(const MgGpu&) = delete;

    bool init(const MgModel& model, const MgGpuOptions& opts, std::string& err);
    void shutdown();

    const MgGpuOptions& options() const { return opts_; }
    int position() const { return pos_; }
    void reset_kv();
    // M8 Rank 1: zero-extra-VRAM incremental prefix reuse. set_kv_position()
    // moves the KV cursor without clearing caches (the global cache rows
    // [0,pos) and SWA ring stay intact); snapshot_swa_cache() copies the full
    // 39-layer SWA fp16 ring into host RAM (no VRAM); restore_swa_cache()
    // restores it before a partial_swa prefill. prefix_reuse_supported() is
    // false for diagnostic prefill paths (exact / scalar attention) whose
    // arithmetic is not CTA-aligned like the production TC prefill.
    void set_kv_position(int pos);
    size_t swa_cache_elems() const;
    bool snapshot_swa_cache(uint16_t* dst_pinned, size_t elems, std::string& err);
    bool restore_swa_cache(const uint16_t* src_pinned, size_t elems, std::string& err);
    bool prefix_reuse_supported() const;
    void reset_profile();
    void prof_flush();
    const MgGpuMetrics& metrics() const { return metrics_; }

    // Forward T tokens (T <= max_chunk) at current pos_ using the prefill path
    // (FP16 TC GEMM on dequantized scratch). Appends KV for positions
    // [pos_, pos_+T). Advances pos_. Leaves x_buf[T,H] (residual stream) ready
    // for compute_final_norm().
    bool prefill_chunk(const uint32_t* tokens, int T, std::string& err);

    // Same as prefill_chunk, with optional vision embedding spans in
    // chunk-local token-row coordinates: spanned rows are overwritten with
    // `spans[i].rows` after text embedding normalization.
    bool prefill_chunk_mm(const uint32_t* tokens, int T,
                          const MgVisionSpan* spans, int n_spans,
                          std::string& err);

    // Compute final output_norm for the T rows of the last prefill chunk.
    // xfin_f32[T,H] and optionally xfin_f16[T,H] are populated.
    bool compute_final_norm(int T, bool want_f32, bool want_f16, std::string& err);

    // Run lm_head GEMV on xfin_f32[row] (M=1); optional host logits + argmax.
    bool head_gemv_row(int row, std::vector<float>* logits_host, int& argmax,
                       std::string& err);

    // Run blocked lm_head GEMM on consecutive rows [row0, row0+M) of xfin_f16;
    // computes teacher-forced NLL for target_ids[0..M-1] (device/softcapped
    // logits) and returns sum NLL. Used by --ppl.
    bool head_ppl_rows(int row0, int M, const uint32_t* targets_host, double& nll_sum,
                       std::string& err);

    // Dump FP32 logits (raw post-softcap values) for consecutive rows
    // [row0, row0+M) of xfin_f16 into a binary file [M, V] row-major.
    bool head_dump_rows(int row0, int M, const std::string& path, std::string& err);

    // Prepare fast decode resources (head repack) before timing loops.
    bool prepare_decode(std::string& err);
    // Prepare batched verify resources (head repack + verify buffers).
    bool prepare_verify(std::string& err);
    // Batched verify (M tokens at pos_): runs the full 52-layer forward and
    // writes M argmax ids / optional M x V post-softcap logits. Advances pos_.
    bool verify_step(const uint32_t* tokens, int M, std::vector<float>* logits_all,
                     int* argmax_out, std::string& err);

    // Autoregressive M=1 decode: token_id appended at pos_. Writes logits row
    // (post softcap) into logits_dev_[V], returns argmax.
    bool decode_step(uint32_t token_id, std::vector<float>* logits_host, int& argmax,
                     std::string& err);

    // Device logits of the last head call (post-softcap f32, V floats).
    const float* last_logits_device() const;

    // Shared IQ4_XS lm_head SoA tile buffer (64-row x 256-K tiles, mg_head.cuh
    // layout). Built lazily by prepare_decode()/prepare_verify(); null before
    // that or if the head type is unsupported. Shared with MgDFlashEngine so
    // the 714 MB head is never duplicated.
    const uint8_t* head_soa_ptr() const;

    // DFlash-2 target hidden tap ring base pointer ([2048][5][6656] F32,
    // slot-major by absolute position & 2047). Null when dflash_taps was off.
    static constexpr int kTapRingRows = 2048;
    const float* taps_ring_ptr() const;
    const float* taps_row_ptr(int absolute_pos) const;

    // M6: FP64-precomputed RoPE cos/sin tables ([rows][64] float32, theta =
    // kRopeTheta, row = absolute position). Shaped for `max_ctx + 16` rows so
    // the DFlash-2 drafter can share the exact same table by pointer with
    // zero extra VRAM (it drafts up to 15 positions past the anchor).
    int rope_table_rows() const;
    const float* rope_cos_ptr() const;
    const float* rope_sin_ptr() const;

    // Roll target KV position back to new_pos after a verify_step() batch.
    // new_pos must lie in (last verify start, current position]; restores SWA
    // ring slots overwritten by the rejected suffix of the verify batch (fp16
    // SWA ring) and updates position(). Linear fp16/k8v4 global caches need no
    // restore because their stale rows are overwritten before being read.
    bool rollback_to(int new_pos, std::string& err);

private:
    struct Impl;
    bool opts_profile() const { return opts_.profile; }
    void prof_begin(MgStage s);
    void prof_end(MgStage s);

    MgGpuOptions opts_;
    MgGpuMetrics metrics_;
    bool prof_active_ = false;
    bool prof_pending_ = false;
    MgStage prof_stage_ = MgStage::Misc;
    int pos_ = 0;
    Impl* impl_ = nullptr;
};

// Chunked prompt prefill progress (host callback only; zero device impact).
struct MgPrefillProgress {
    int done = 0;
    int total = 0;
    double elapsed_s = 0.0;
};
using MgPrefillProgressFn = std::function<void(const MgPrefillProgress&)>;

// Standalone CPU vs GPU exact dequantization check for citrus_mg_loader_test.
// Chunked prompt prefill shared by the server and speculative runner. Spans
// are given in absolute prompt token coordinates and are split across
// max_chunk boundaries (last_chunk_T receives the final chunk length).
bool mg_gpu_prefill_prompt(MgGpu& gpu, const uint32_t* prompt, int P,
                           const MgVisionSpan* spans, int n_spans,
                           int& last_chunk_T, std::string& err,
                           const MgPrefillProgressFn& on_progress = {});

struct MgDequantCheck {
    double max_abs = 0.0;
    int nan_inf = 0;
    int elems = 0;
};
bool mg_gpu_dequant_check(const uint8_t* host_src, uint32_t type, int64_t elems,
                          MgDequantCheck& out, std::string& err);

// Stage 0 exact s8 decode contract check (citrus_mg_s8_test): reconstructs
// A_w*q_w - B_w (+ exact Q3_K overflow / IQ2 hi+lo) on GPU and compares to the
// CPU FP32 dequantizer. ovf_elems counts Q3_K +128 overflow flags seen.
struct MgS8Check {
    double max_abs = 0.0;
    double rms = 0.0;
    int nan_inf = 0;
    int elems = 0;
    uint64_t ovf_elems = 0;
    double ref_rms = 0.0;
};
bool mg_gpu_s8_check(const uint8_t* host_src, uint32_t type, int64_t elems,
                     bool iq2_single, MgS8Check& out, std::string& err);
// Debug/unit check: run s8 GEMM on real W[O,K] with a deterministic host float
// activation x[T,K], quantize q8_1 on CPU, compare GPU Y to reference.
bool mg_gpu_s8_gemm_check(const uint8_t* host_w, uint32_t type, int O, int K, int T,
                          bool iq2_single, double& max_abs, double& max_rel,
                          std::string& err);
bool mg_gpu_s8_gemm_bench(const uint8_t* host_w, uint32_t type, int O, int K, int T,
                          bool iq2_single, int iters, double& ms, double& tops,
                          std::string& err);
// M2B fast-decode lane-8 decoder check: compares mg::fd::decode_lane8 against
// the exact s8 decode_piece16 contract on real GGUF tensor bytes.
bool mg_gpu_lane8_check(const uint8_t* host_src, uint32_t type, int64_t elems,
                        double& max_abs, std::string& err);
// M2B verify-GEMM check: rules out the batched mma.s8 kernel against the M=1
// dp4a GEMV for all 13 quant types on real GGUF bytes.
bool mg_gpu_verify_gemm_check(const uint8_t* host_w, uint32_t type, int O, int K, int T,
                              double& max_rel, std::string& err);
// M5 W8A8 coarse-group prefill check: runs the blocked dequantize-to-s8
// kernel + INT8-TC coarse-group GEMM on real GGUF bytes and compares to a
// double-precision CPU reference of the same per-group quantized contract.
bool mg_gpu_s8_coarse_check(const uint8_t* host_w, uint32_t type, int O, int K, int T,
                            int group, bool magic, double& max_rel, std::string& err);

}  // namespace mg
