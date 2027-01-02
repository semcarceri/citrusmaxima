#pragma once
// CitrusMaxima full 40-layer Qwen4-35B-A3B runtime engine (sm_86).
// Wires: embed -> layer 0..39 (HC attn mix -> GDN/QSA -> HC fill -> HC mlp mix
// -> router + shared expert + 204-hot/58-cold hybrid EXL3 MoE via atomic
// doorbell -> HC mlp combine; Layer 1 PLE Engram applied to the 4-stream
// residual) -> head HC mixer -> 5-bit EXL3 lm_head -> logits / argmax.
// Supports T=1 decode, chunked prefill (T<=1024), exact PPL scoring and an
// opt-in per-family profiler.

#include "format/qwen4_model.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace q4 {

struct EngineOptions {
    std::string model_dir = "models/qwen4-exl3-4.17bpw";
    std::string hybrid_mode = "int8";  // "int8" | "direct"
    std::string kv_mode = "k6v4rot";   // "int8" | "q4rot" | "k8v4rot" | "k6v4rot" | "k8v2rot" | "k6v2rot" | "k6v3rot" | "k5v3rot"
    std::string expert_profile;        // optional [40][256] uint64 router histogram
    std::string drafter = "none";      // "none" | "dflash2" | "dflash2+suffix" | "mtp"
    int mtp_steps = 2;                 // MTP draft steps K (1..3; verify T = K+1)
    std::string dflash2_dir = "models/dflash2";
    int tap_mode = 2;                  // 0 post-layer HC mean, 1 attn mixed, 2 shifted attn mixed
    int suffix_min_match = 8;          // minimum repeated suffix length (tokens)
    int spec_tree = -1;  // -1 auto (1 when drafter != none), 0 linear, 1 Tree-DFlash2
    int spec_tokens = 0;  // 0 auto (8); 4, 8 or 16 (4/16 require spec_tree=1)
    int spec_adaptive = -1;  // -1 auto (1 when spec_tree=1 && spec_tokens=8), 0 fixed, 1 T=4/T=8 online
    bool spec_debug = false;
    int max_ctx_tokens = 8192;
    int max_T = 16;
    int prefill_chunk = 2048;
    int hot_cap = 0;                   // <=0: auto (VRAM-planned max hot experts, 512 MiB reserve)
    int ple_threads = 0;  // Phase 8F: 0 = auto (nproc-aware, defaults to min(nproc, 8))
    uint64_t reserve_bytes = 512ull << 20;
    bool profile = false;
    bool cuda_graph = false;
    bool dynamic_hot = true;  // deterministic online hot-expert promotion (P5B-1)
    int elastic_kv = -1;      // Phase 8E O2: -1 auto (env Q4_ELASTIC_KV, default on), 0 off, 1 on
    int ppl_debug = 0;  // print per-token (pos, target, argmax, nll) for first N scored tokens
    std::string kld_ref_path;  // optional --kld-ref QKLD binary for --ppl KLD diagnostics
    // L1: GGUF PLE n-gram shard page-policy at init: "" = default ("random";
    // env Q4_PLE_PREFETCH overrides), "off" | "random" | "willneed" | "read"
    // ("read" = MADV_RANDOM + background multi-threaded sequential prefault).
    // The server backend sets "read" for startup page-cache warmth.
    std::string ple_ngram_prefetch;
};

struct FamilyTimes {
    double embed_ms = 0, ple_ms = 0, hc_ms = 0, gdn_ms = 0, qsa_ms = 0;
    double router_shared_ms = 0, moe_ms = 0, lm_head_ms = 0;
    int64_t steps = 0;  // number of profiled tokens / rounds
    double total_ms() const {
        return embed_ms + ple_ms + hc_ms + gdn_ms + qsa_ms + router_shared_ms + moe_ms + lm_head_ms;
    }
};

struct MoeStats {
    uint64_t routes = 0, hot = 0, cold = 0;
    std::vector<uint64_t> per_layer_routes, per_layer_hot, per_layer_cold;
    MoeStats() : per_layer_routes(40, 0), per_layer_hot(40, 0), per_layer_cold(40, 0) {}
    void reset() {
        routes = hot = cold = 0;
        std::fill(per_layer_routes.begin(), per_layer_routes.end(), 0);
        std::fill(per_layer_hot.begin(), per_layer_hot.end(), 0);
        std::fill(per_layer_cold.begin(), per_layer_cold.end(), 0);
    }
    double hit_pct() const { return routes ? 100.0 * double(hot) / double(routes) : 0.0; }
};

struct EngineInfo {
    std::string model_dir, hybrid_mode, kv_mode;
    double schema_s = 0, load_wall_s = 0;
    Qwen4LoadStats load;
    uint64_t free_before = 0, free_after_load = 0, free_after_init = 0, total_vram = 0;
    uint64_t arena_total = 0, dense_arena = 0, lm_arena = 0, kv_arena = 0;
    uint64_t gdn_state = 0, hot_arena = 0, cold_host_bytes = 0;
    int hot_per_layer = 0, cold_per_layer = 0, ctx_tokens = 0, kv_pages_per_layer = 0;
    int total_tensors = 0;
    bool cold_pinned = false;
    long rss_kb = -1, hwm_kb = -1;
    bool cuda_graph_requested = false, cuda_graph_enabled = false;
    std::string cuda_graph_note;
    bool expert_profile_loaded = false;
    double graph_capture_ms = 0.0;
    std::string drafter;
    bool dflash2_loaded = false;
    double dflash2_load_s = 0.0;
    uint64_t dflash2_vram_bytes = 0, dflash2_host_bytes = 0, spec_rollback_bytes = 0;
    // Phase 5E-1C native MTP drafter (--drafter mtp).
    bool mtp_loaded = false;
    int mtp_steps = 0;
    double mtp_load_s = 0.0;
    uint64_t mtp_dense_bytes = 0, mtp_kv_bytes = 0, mtp_scratch_bytes = 0;
    uint64_t mtp_engine_scratch_bytes = 0, mtp_host_bytes = 0;
    int tap_mode = 0;
    int spec_tree = 0, spec_tokens = 0;
    int spec_adaptive = 0;
    bool tree_pipeline = false;
    // Phase 7B-2: resolved dense quant spec ("4565" for EXL3; GGUF default /
    // Q4_GGUF_DENSE_SPEC override).
    std::string dense_spec;
    // Phase 8E O2: elastic VMM KV cache / lendable hot-expert tail.
    bool elastic_kv = false;
    int elastic_initial_tokens = 0;
    int elastic_hot_floor = 0;
    int elastic_cold_cap = 0;
    uint64_t elastic_kv_initial_bytes = 0;
    uint64_t elastic_kv_full_bytes = 0;
    uint64_t elastic_hot_mapped_bytes = 0;
};

struct PplChunkResult {
    int index = 0;
    int scored = 0;
    double nll = 0, ppl = 0, wall_s = 0;
};

struct PplResult {
    std::vector<PplChunkResult> chunks;
    double ppl = 0, mean_nll = 0, wall_s = 0;
    int scored_total = 0;
    int window = 0, stride = 0;
    MoeStats moe;
    // Optional reference-distribution KLD diagnostics (only when --kld-ref
    // is supplied to run_ppl via EngineOptions::kld_ref_path).
    bool kld_ref = false;
    int kld_topk = 0;
    int kld_scored = 0;
    double mean_kld = 0.0;
    float p95_kld = 0.0f, p99_kld = 0.0f, max_kld = 0.0f;
    double top1_match_pct = 0.0;
    int64_t top1_match_count = 0;
    // Optional per-token diagnostics (filled when EngineOptions::ppl_debug > 0).
    std::vector<int> dbg_pos;
    std::vector<int32_t> dbg_target, dbg_argmax;
    std::vector<float> dbg_nll;
};

// Phase 8V: one image's expanded <|image_pad|> run inside the prompt.
struct MmImageSpan {
    int token_start = 0;  // index in the expanded prompt token vector
    int n_tokens = 0;     // nx * ny image token rows
    int nx = 0, ny = 0;   // token grid (across, down)
    int p0 = 0;           // M-RoPE text position where the image starts
    std::vector<float> embd;  // [n_tokens][2048] FP32 projector embeddings
};

// Phase 8V: multimodal prompt state. token_pos3 is the flattened per-token
// M-RoPE triple (t, h, w), 3 * prompt.size() ints; next_text_pos is the M-RoPE
// position of the first generated token.
struct MultimodalInput {
    std::vector<MmImageSpan> images;
    std::vector<int32_t> token_pos3;
    int next_text_pos = 0;
};

// Sampling controls (OpenAI-compatible semantics). temperature <= 0 selects
// the exact original greedy argmax path (penalties ignored there by design so
// explicit temperature:0 is always bit-exact greedy).
struct SamplingParams {
    double temperature = 0.0;
    double top_p = 1.0;             // (0, 1]; <=0 keeps only the top token
    int top_k = 0;                  // 0 = disabled
    double presence_penalty = 0.0;  // subtracted once (generated tokens)
    double frequency_penalty = 0.0; // subtracted per occurrence (generated tokens)
    double repetition_penalty = 1.0;  // multiplicative (prompt + generated tokens)
    int64_t seed = -1;              // >=0 deterministic seeded RNG
    // OpenAI `ignore_eos`: treat EOS as an ordinary token and continue until
    // max_tokens (server benchmark protocol). Default false = original stop.
    bool ignore_eos = false;
};

struct GenResult {
    std::vector<uint32_t> tokens;
    int prompt_tokens = 0;
    int gen_tokens = 0;
    int repeats = 1;
    bool det_2x = true;
    int first_diff_repeat = -1;
    int first_diff_index = -1;
    double prefill_layers_s = 0;  // prompt tokens through 40 layers
    double ttft_s = 0;            // start -> first generated token ready
    double decode_s = 0;          // N-1 decode steps total wall
    double prefill_tok_s = 0, decode_tok_s = 0, decode_ms_per_tok = 0;
    FamilyTimes profile;  // per-token decode profile (only when --profile)
    bool profile_valid = false;
    MoeStats moe;
    // Speculative decoding diagnostics (filled when drafter != none).
    bool spec_active = false;
    int spec_tree = 0, spec_tokens = 0;
    int spec_adaptive = 0;
    int64_t spec_t1_rounds = 0, spec_t2_rounds = 0, spec_t3_rounds = 0;
    int64_t spec_t4_rounds = 0, spec_t8_rounds = 0;
    int64_t spec_rounds = 0, spec_accepted_drafts = 0, spec_produced_tokens = 0;
    std::vector<uint64_t> spec_accept_hist;  // accepted draft count 0..15 -> rounds
    int64_t spec_tree_nodes_sum = 0, spec_tree_branch_rounds = 0;
    int64_t spec_tree_rounds = 0, spec_tree_branch_sum = 0;
    double spec_draft_ms = 0, spec_selector_ms = 0, spec_snapshot_ms = 0;
    double spec_draft_fwd_ms = 0, spec_selector_gpu_ms = 0;
    double spec_verify_ms = 0, spec_rollback_ms = 0, spec_project_ms = 0;
    int64_t spec_suffix_rounds = 0, spec_suffix_tokens = 0;
    // Phase 5E-1C native MTP drafter diagnostics.
    int mtp_steps = 0;
    int64_t mtp_rounds = 0, mtp_p1_hits = 0, mtp_accepted_drafts = 0;
    double mtp_draft_ms = 0, mtp_refresh_ms = 0, mtp_verify_ms = 0;
    // Deterministic dynamic hot-expert promotion diagnostics (P5B-1).
    bool dynamic_enabled = false;
    uint64_t dynamic_swaps_prefill = 0, dynamic_swaps_decode = 0;
    uint64_t dynamic_committed_tokens = 0;
    double dynamic_swap_ms = 0, dynamic_swap_ms_prefill = 0, dynamic_swap_ms_decode = 0;
    double dynamic_restore_ms = 0;
    double dynamic_hot_hit_rate = 0;
    double dynamic_decode_hot_hit_rate = 0;
    double dynamic_committed_hot_hit_rate = 0;
    // Stochastic sampling diagnostics (0 when greedy path is used).
    double sampling_ms = 0.0;
    int64_t sampling_calls = 0;
    // True when generation aborted early because the client disconnected or
    // the streaming cancellation callback returned true.
    bool cancelled = false;
};

// Phase 11 streaming callbacks for run_gen_stream.
struct GenStreamCallbacks {
    // Called for every generated token including terminal EOS (248044/248046).
    // Return false to stop immediately (server stops on EOS / stop string /
    // client disconnect).
    std::function<bool(uint32_t token_id, int index)> on_token;
    // Called when prefill has consumed `pos` prompt tokens (absolute count)
    // and engine state is at a clean chunk boundary. `pos` is each entry of
    // `capture_positions`; return false to abort.
    std::function<bool(size_t pos)> on_prefill_checkpoint;
    // Polled between prefill chunks and between decode rounds. Returning true
    // unwinds prefill/decode promptly with GenResult::cancelled = true and
    // err = "cancelled" without resetting KV state or invalidating anchors.
    std::function<bool()> is_cancelled;
    // Optional: called once after each decode round's emitted token batch
    // (and once after the initial prefill token), so streaming transports can
    // coalesce per-round output and refresh live stats without per-token work.
    std::function<void()> on_round_flush;
};

struct BenchT8Result {
    int context_tokens = 0;
    int rounds = 0;
    double context_prefill_s = 0;
    double mean_ms = 0, min_ms = 0, p50_ms = 0, max_ms = 0;
    double ms_per_tok = 0;
    FamilyTimes profile;  // per-round average when --profile
    bool profile_valid = false;
    MoeStats moe;
};

class CitrusEngine {
public:
    CitrusEngine();
    ~CitrusEngine();
    CitrusEngine(const CitrusEngine&) = delete;
    CitrusEngine& operator=(const CitrusEngine&) = delete;

    bool init(const EngineOptions& opts, std::string& err);
    void shutdown();
    const EngineInfo& info() const;
    const EngineOptions& options() const;

    // Fresh sequence state: zero GDN recurrent/conv state, clear KV arena,
    // reset PLE history/token ring and position counter.
    void reset_sequence();

    // Phase 12C: transient elastic VRAM borrow around on-demand vision encode
    // (called only for multimodal image requests). Guarantees free VRAM >=
    // needed_vision_bytes + 64 MiB by FIRST yielding lendable hot-expert tail
    // chunks (unmap + release; no cold-pool writes, no KV pages touched, and
    // no kv_reset_epoch change -> prefix anchors stay valid). Only if even
    // yielding every lendable hot expert cannot fit the workspace does it
    // fall back to reclaiming grown elastic KV chunks. release_vision_vram()
    // recreates/remaps exactly the borrowed chunks and restores only the
    // yielded hot slots via the O1/O2 on_restore path so the pre-encode hot
    // expert composition (EXL3 220/256 load-time hot count, per-layer
    // watermarks) returns before LLM prefill/decode. Zero work when free VRAM
    // already suffices.
    bool ensure_vision_vram(uint64_t needed_vision_bytes, std::string& err);
    bool release_vision_vram(std::string& err);

    bool run_ppl(const std::vector<uint32_t>& tokens, int window, int stride, int chunks,
                 PplResult& out, std::string& err);
    bool run_gen(const std::vector<uint32_t>& prompt, int gen_n, int repeats,
                 GenResult& out, std::string& err,
                 const SamplingParams& sampling = SamplingParams());
    // Phase 8V multimodal generation: identical greedy decode to run_gen, with
    // image-pad tokens carrying ViT projector embeddings and per-token M-RoPE
    // positions. The text-only run_gen path is untouched (0 changes / 0 VRAM).
    bool run_gen_mm(const std::vector<uint32_t>& prompt, const MultimodalInput& mm,
                    int gen_n, int repeats, GenResult& out, std::string& err,
                    const SamplingParams& sampling = SamplingParams());
    // Phase 11 streaming generation. Zero-overhead when callbacks are null.
    // resume_prefix_len > 0: engine state was restored via restore_prefix_state
    // and prefill starts at prompt[resume_prefix_len..]; == 0: fresh
    // reset_sequence() + full prefill. capture_positions (ascending, absolute
    // token counts) force prefill chunk boundaries at each position and invoke
    // cb.on_prefill_checkpoint(pos) after that chunk completes.
    bool run_gen_stream(const std::vector<uint32_t>& prompt, int gen_n,
                        size_t resume_prefix_len,
                        const std::vector<size_t>& capture_positions,
                        const GenStreamCallbacks& cb, GenResult& out, std::string& err,
                        const SamplingParams& sampling = SamplingParams());
    // Phase 8V + shared decode: multimodal streaming generation using the exact
    // same prefill tap capture, CUDA-graph + DFlash2/suffix decode loops and
    // live on_token callbacks as run_gen_stream. `prompt` is the expanded token
    // sequence; `mm` supplies per-slot M-RoPE triples, image embeddings and the
    // post-prefill decode M-RoPE offset (next_text_pos - prompt.size()). Greedy
    // output is bit-identical to the eager run_gen_mm path.
    bool run_gen_stream_mm(const std::vector<uint32_t>& prompt,
                           const MultimodalInput& mm, int gen_n,
                           size_t resume_prefix_len,
                           const std::vector<size_t>& capture_positions,
                           const GenStreamCallbacks& cb, GenResult& out, std::string& err,
                           const SamplingParams& sampling = SamplingParams());
    // O8 Hybrid Prefix State Anchors (SERVER_WIREUP.md section 3).
    // Exact host-resident state size for the loaded config (0 when not
    // initialized). Snapshot/restore cover all 30 GDN rec+conv FP32 states, the
    // PLE GPU 9-row conv history, the per-QSA-layer raw indexer ring, the
    // DFlash2 draft K/V ring caches when a DFlash2 drafter is loaded (~10 MiB,
    // required so resumed requests propose the same drafts / verify schedule as
    // a cold full prefill), and PLE/QSA position metadata. QSA paged KV lives
    // in the VRAM KV arena and is not duplicated in the host anchor
    // (single-stream serving keeps prefix pages intact; a cold reset_sequence()
    // invalidates all anchors and the server clears the cache before any cold
    // full prefill). Only positions on the prefill chunk grid
    // (prefix_tokens % prefill_chunk == 0) are accepted; non-aligned positions
    // would not be bit-identical to a cold full prefill.
    size_t prefix_state_bytes() const;
    // O8: anchor positions must be multiples of the effective cold-prefill
    // chunk grid (prefill_chunk, clamped to 1024 while the cold engine is
    // active). 0 when not initialized; callers should treat 0 as 1.
    int prefix_anchor_alignment() const;
    bool snapshot_prefix_state(void* host_dst, size_t bytes, uint64_t prefix_tokens,
                               uint64_t generation, uint32_t flags, std::string& err);
    bool restore_prefix_state(const void* host_src, size_t bytes, uint64_t prefix_tokens,
                              uint64_t generation, uint32_t flags, std::string& err);
    bool run_bench_t8(const std::vector<uint32_t>& tokens, int context_tokens, int rounds,
                      BenchT8Result& out, std::string& err);
    // Writes the accumulated [40][256] router selection counts (uint64 LE,
    // layer-major row-major) since the last run_ppl() reset.
    bool save_expert_freq(const std::string& path, std::string& err) const;

private:
    bool run_gen_stream_core(const std::vector<uint32_t>& prompt,
                             const MultimodalInput* mm, int gen_n,
                             size_t resume_prefix_len,
                             const std::vector<size_t>& capture_positions,
                             const GenStreamCallbacks& cb, GenResult& out, std::string& err,
                             const SamplingParams& sampling);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace q4
