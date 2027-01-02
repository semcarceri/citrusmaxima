#pragma once
// Clean-room Muse Glimmer 1.5 30B DFlash-2 5-layer bidirectional block drafter.
//
// Validates and streams dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf:
//   * 44 KV keys / 81 tensors (36 Q4_K, 13 BF16, 32 F32; block_size=16,
//     conv_kernel_size=2, conv_group_size=16, selector_rank=256,
//     head_count=32 / head_count_kv=8, causal=False, rope.freq_base=500000,
//     eps=1e-5, mask_token_id=201818, 1-indexed target_layers [2,14,26,38,50]).
//   * Q4_K weights are streamed directly from packed GGUF blocks by an
//     sm_86 FP16 tensor-core (mma.m16n8k16.f32.f16.f16) 16-column GEMM
//     (BM=64/128 rows, BN=16 tokens) with on-the-fly dequantization.
//   * BF16 conv projections / selector_hidden use a low-register FP32 streamer.
//   * Selector codebooks stay in pinned host RAM (206.9 MiB, zero VRAM) and
//     the sequential 15-step candidate path walk runs on the CPU.
//   * A 1-bit IQ4_XS sign screen (168.2 MiB, built from the shared main-engine
//     lm_head SoA weights) shortlists top-16 candidates per column; exact raw
//     unary logits for those <= 240 candidate rows are evaluated from the
//     shared head SoA (zero duplicate lm_head VRAM).
//   * Fixed 16-column backbone + head-screen GPU sequence is CUDA-graph
//     capturable (pos and anchor embedding are read from device buffers).
//
// Draft-only model: every drafted token is verified by the 52-layer target,
// so drafter approximation never changes the output token stream.
//
// C++17-compatible header; CUDA runtime types are used for stream pointers.

#include "mg/mg_config.h"
#include "mg/mg_loader.h"

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mg {
namespace df {

// M8 Rank 2: stochastic selector-walk parameters. temperature <= 0 keeps the
// exact M7 greedy argmax chain. For temperature > 0 the host selector computes
// the top-16 candidate distribution q (temperature, top_k, top_p applied to
// the exact selector scores) and samples the next draft token from it using
// the deterministic splitmix64 stream in `rng_state` (advanced in place).
// The sampled q for all 15 columns is exposed via last_draft_probs_host() so
// MgSpecRunner can verify with exact min(1, p_target/q) rejection + residual.
struct MgDFlashSampling {
    double temperature = 0.0;
    double top_p = 1.0;
    int top_k = 0;
    uint64_t rng_state = 0x9E3779B97F4A7C15ull;
};

// Validated configuration read from dflash-*.gguf (all values cross-checked
// against mg::dflash constants in mg_config.h).
struct MgDFlashInfo {
    int layers = 0;
    int hidden = 0;
    int ffn = 0;
    int q_heads = 0;
    int kv_heads = 0;
    int head_dim = 0;
    int block_size = 0;
    int conv_kernel = 0;
    int conv_group = 0;
    int conv_sides = 0;
    int conv_taps = 0;
    int conv_proj_rows = 0;
    int selector_rank = 0;
    int selector_top_k = 0;
    int swa_window = 0;
    int mask_token_id = 0;
    int target_layers[5] = {0, 0, 0, 0, 0};  // 0-indexed
    bool causal = true;
    float eps = 0.0f;
    float rope_freq_base = 0.0f;
    int tensor_count = 0;
    int kv_count = 0;

    // Memory accounting (measured at runtime by load()/attach()).
    uint64_t gpu_weight_bytes = 0;       // Q4_K + BF16 + F32 backbone/resident
    uint64_t gpu_screen_bytes = 0;       // 1-bit IQ4_XS sign screen + row scale
    uint64_t kv_ring_bytes = 0;          // 5-layer context K/V rings (f16)
    uint64_t scratch_bytes = 0;          // activations / partials / output
    uint64_t selector_host_bytes = 0;    // pinned predecessor+successor codebooks
    double load_s = 0.0;
    double attach_s = 0.0;
};

class MgDFlashEngine {
public:
    MgDFlashEngine();
    ~MgDFlashEngine();
    MgDFlashEngine(const MgDFlashEngine&) = delete;
    MgDFlashEngine& operator=(const MgDFlashEngine&) = delete;

    // Parse + validate all 44 KV keys and 81 tensors of the DFlash-2 GGUF,
    // upload the Q4_K/BF16/F32 weights and small parameters to the current
    // CUDA device, and copy the BF16 selector codebooks into pinned host RAM.
    bool load(const std::string& gguf_path, std::string& err);
    bool load(const std::string& gguf_path);

    // Attach the main engine's shared resources:
    //   embed_bf16_host : host-mapped raw BF16 token_embd [vocab][H]
    //                     (row-major, no embedding norm applied by caller)
    //   head_soa_dev    : device IQ4_XS SoA repacked lm_head tiles
    //                     (mg_head.cuh 64-row x 256-K tile layout)
    // The full lm_head weights are NOT duplicated; only the 1-bit sign screen
    // and per-row scale table are built (168.2 MiB + 0.8 MiB).
    bool attach_shared_embed_and_head(const uint16_t* embed_bf16_host,
                                      const uint8_t* head_soa_dev, int64_t head_vocab,
                                      int64_t head_k, cudaStream_t stream, std::string& err);

    // Capture the fixed 16-column draft backbone + hidden_proj + head screen
    // + exact candidate unary + compact D2H copy into a CUDA graph. Replays
    // read pos/anchor embedding from device buffers so no graph rebuild is
    // needed between rounds.
    bool capture_graph(cudaStream_t stream, std::string& err);
    bool graph_captured() const;

    // M6 Rank 5: FP64-precomputed RoPE cos/sin table ([rows][64] float32,
    // theta = kRopeTheta). Two modes:
    //   * cos_dev/sin_dev non-null: share the target engine's table by pointer
    //     (0 extra VRAM; rows >= max_ctx + 16). The caller keeps ownership.
    //   * cos_dev/sin_dev null: allocate and fill an internal table of `rows`
    //     rows (used by standalone callers without a target engine).
    // Must be called before capture_graph() (the pointers are baked into the
    // captured draft graph). load() installs a default internal 4096-row
    // table when this is never called.
    bool set_rope_table(const float* cos_dev, const float* sin_dev, int rows,
                        std::string& err);

    // Commit T target-hidden feature rows into the 5-layer draft context K/V
    // ring. Layout: d_taps[(t * 5 + slot) * H + e] float32, where slot 0..4
    // are the hidden states after 0-indexed target layers [1,13,25,37,49]
    // (ascending). T must be 1..16; rows are stored at absolute positions
    // pos0..pos0+T-1 (sliding ring of 2048).
    bool commit_target_hidden(const float* d_taps_5, int T, int pos0, cudaStream_t stream,
                              std::string& err);

    // Draft one 16-column block:
    //   d_target_hidden_5: optional device pointer to [5][H] float32 target
    //     hidden features of the most recently verified token at position
    //     pos-1. When non-null it is committed to the context ring before the
    //     draft; pass nullptr when context is already committed.
    //   last_token_id: anchor token (block column 0) at absolute position pos.
    //   pos: absolute position of the anchor token.
    //   d_draft_tokens_16: device uint32_t[16]; on return slots 0..14 hold
    //     drafted token ids for positions pos+1..pos+15, slot 15 is 0.
    //   sampling: optional stochastic selector-walk parameters (nullptr or
    //     temperature <= 0 = exact M7 greedy argmax chain).
    // The token H2D copy is enqueued on `stream`; synchronize before reading.
    bool draft_step(const float* d_target_hidden_5, int last_token_id, int pos,
                    uint32_t* d_draft_tokens_16, cudaStream_t stream, std::string& err,
                    MgDFlashSampling* sampling = nullptr);

    // Same as draft_step(), but also returns the 15 drafted ids on the host
    // (synchronizes the stream).
    bool draft_step_host(const float* d_target_hidden_5, int last_token_id, int pos,
                         uint32_t out_tokens_15[15], cudaStream_t stream, std::string& err,
                         MgDFlashSampling* sampling = nullptr);

    // Clear context K/V rings (start of a new sequence).
    bool reset_context(cudaStream_t stream, std::string& err);

    // M8 Rank 1: host-RAM snapshot/restore of the 5-layer context K/V rings
    // (zero extra VRAM). Element count = 2 * ring_bytes / sizeof(uint16_t).
    size_t context_ring_elems() const;
    bool snapshot_context(uint16_t* dst_pinned, size_t elems, cudaStream_t stream,
                          std::string& err);
    bool restore_context(const uint16_t* src_pinned, size_t elems, cudaStream_t stream,
                         std::string& err);

    // Last drafted tokens on host (valid after draft_step_host() or after a
    // successful synchronized draft_step()).
    const uint32_t* last_draft_tokens_host() const;
    // M8 Rank 2: per-column stochastic proposal distributions from the most
    // recent draft step ([15][16] row-major, indexed by the matching top-16
    // candidate slot; unused/pruned slots have prob 0). Only populated when
    // sampling and sampling->temperature > 0.
    static constexpr int kDraftQMax = 16;
    const double* last_draft_probs_host() const;
    const int32_t* last_draft_cand_ids_host() const;

    const MgDFlashInfo& info() const;
    const std::string& last_error() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::string last_error_;
};

}  // namespace df
}  // namespace mg
