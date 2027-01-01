#pragma once
// Mistral 5 Nano (NemoChonk) CUDA backend: GPU-resident dense weights, quant
// GEMV decode path, GPU MoE expert cache with host CPU fallback, and component
// self-tests. See experiments/mistral5/GPU_DESIGN.md.
#include "m5/m5_model.h"
#include "m5/m5_vision.h"  // M5MmSpan (image embedding-row substitution)

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace m5 {

struct M5GpuOptions {
    int max_ctx = 8192;        // KV / indexer cache capacity (tokens)
    double expert_cache_gb = 6.0;  // VRAM expert cache budget (0 = CPU only)
    bool moe_cpu_only = false; // force all routed experts onto host CPU
    bool verbose = false;
    int spec_batch = 0;        // >0: allocate GDN rollback checkpoints (max batch tokens)
    bool host_miss = false;    // decode misses: AVX-512 CPU compute instead of GPU DMA load
    bool admit_misses = false; // host-miss mode: async-admit misses into GPU cache
    bool hot_cache = true;     // preload calibrated hot expert sets after prompt prefill
    bool kv_fp16 = false;      // store attention KV cache as FP16 (halves KV VRAM/bandwidth)
    int kv_mode = 0;           // 0=default (kv_fp16 flag), 1=fp16, 2=k8v4rot (K8V4+Q8idx+Hadamard)
    std::string host_down_sidecar;  // optional repacked-down sidecar (G1 exact skip)
    std::string host_up_sidecar;    // optional repacked-up sidecar (M5UPSC01); auto sibling
    // Deterministic hot-pin budget (slots). 3470 fits plain and Q4/Q8 MTP at
    // <=16K ctx; when the VRAM-clipped cache is smaller the budget is rounded
    // down to a 64-slot grid so tiny allocation/fragmentation differences
    // cannot change hot-set membership between processes (server vs CLI).
    // 0 disables the cap (legacy: use all available slots minus reserve).
    int hot_pin_slots = 0;  // 0 = auto (quant-aware dynamic cache_cap - reserve)
    // Phase M5-5 KV VMM lazy physical mapping:
    //   <0: map full max_ctx at init (legacy allocation footprint; default,
    //       preserves small-ctx parity tests)
    //  >=0: in VMM mode (max_ctx > 16384) reserve VA for max_ctx but physically
    //       map only enough 2 MiB chunks for this many token rows before the
    //       expert pool is sized from remaining free VRAM. The pool grows later
    //       on demand (and shrinks/re-pins cleanly if needed).
    int initial_kv_tokens = -1;
    // Track 1B prototype (M5_KV_RAM=1): exact FP16 KV rows live in pinned
    // host RAM; VRAM holds indexer K plus a small GPU KV block cache.
    // kv_ram_host optionally aliases an existing pinned [layer][max_ctx][row]
    // buffer (the server handoff buffer), avoiding any copy/alloc.
    void* kv_ram_host = nullptr;
    void* kv_ram_host_dev = nullptr;
    size_t kv_ram_host_layer_bytes = 0;
};

struct M5GpuTimings {
    double mixer_s = 0, ffn_s = 0, expert_gpu_s = 0, expert_cpu_s = 0, head_s = 0,
           total_s = 0;
};

class M5Gpu {
public:
    M5Gpu();
    ~M5Gpu();
    M5Gpu(const M5Gpu&) = delete;
    M5Gpu& operator=(const M5Gpu&) = delete;

    bool init(const M5Model* model, const M5GpuOptions& opts, std::string& err);
    // skip_kv_zero: caller immediately overwrites the KV/indexer cache (e.g.
    // import_state_from_prefill_device) so the full zero_mapped pass is wasted.
    void reset(bool skip_kv_zero = false);
    // Forward one token at the current position; writes full vocab logits.
    // embed_row_f32, when non-null, overrides token_embd[token_id] with a
    // 3072-dim F32 projected embedding row (multimodal image span).
    void forward_token(uint32_t token_id, std::vector<float>& logits,
                       bool need_logits = true, const float* embed_row_f32 = nullptr);
    // Multi-token forward (1..8 tokens, layer-by-layer). If speculative=true,
    // saves per-token GDN state checkpoints and writes per-row argmax into
    // batch_argmax(); call commit_speculative(accepted) afterwards to set
    // position/state. Otherwise advances position by tokens.size() and copies
    // the last token's logits to last_logits (if non-null).
    // mm_spans (relative to tokens[0]) replace token_embd lookups at image
    // placeholder positions with F32 projected vision rows; zero overhead when
    // empty.
    void forward_batch(const std::vector<uint32_t>& tokens,
                       std::vector<float>* last_logits, bool speculative,
                       const std::vector<M5MmSpan>& mm_spans = {});
    // Same as forward_batch, but forces the full output head for ALL M rows
    // and copies M * vocab logits (row-major) to all_logits. Used only by the
    // lossless stochastic sampling path; the greedy path stays on fast argmax.
    void forward_batch_rows(const std::vector<uint32_t>& tokens, bool speculative,
                            std::vector<float>& all_logits,
                            const std::vector<M5MmSpan>& mm_spans = {});
    const std::vector<int32_t>& batch_argmax() const;
    int last_argmax() const;
    void commit_speculative(int accepted);
    void set_host_miss(bool on);
    void set_admit_misses(bool on);
    int position() const;
    void set_position(int p);
    const M5GpuTimings& timings() const;
    void reset_timings();
    std::string stats() const;
    bool kv_is_fp16() const;
    int kv_mode() const;
    // Latest target hidden rows (post-output_norm, the input to the output
    // head), width 3072 F32: 1 row after forward_token, M rows after
    // forward_batch (M = tokens forwarded). Used by the MTP drafter.
    int last_hidden_rows() const;
    void get_hidden(std::vector<float>& rows) const;
    // Classify the prompt routing histogram accumulated since reset(),
    // select a calibrated hot expert set, and preload it into the expert
    // cache (called after prompt prefill, before decode). Returns seconds.
    // If reuse_if_same is true and the already-pinned hot set matches the
    // newly selected domain/budget (domain-only policy), the reload is
    // skipped (pinned hot slots remain valid across reset()).
    double prepare_decode_cache(bool reuse_if_same = false,
                                bool host_miss_decode = true);
    // Install an externally computed routing histogram (typically exported by
    // M5Prefill for --prefill-module handoff) before prepare_decode_cache().
    // counts is [n_layers * 512] in layer-major order; nullptr clears it.
    void set_route_counts(const uint64_t* counts, size_t n);
    // Teacher-forced NLL scoring: hidden_rows are post-output_norm target
    // hidden states [n_rows][kH] (as exported by M5Prefill::prefill_with_hidden
    // or M5Gpu::get_hidden); targets[r] is the next token id predicted by row r.
    // Writes nll_out[r] = -log_softmax(output_head(hidden_rows[r]))[targets[r]].
    void score_hidden_nll(const float* hidden_rows, int n_rows, const uint32_t* targets,
                          double* nll_out);
    // Copy prompt state produced by M5Prefill (or compatible engine) from
    // device buffers into this instance (same max_ctx and kv_fp16 layout) and
    // set position to pos. Null pointers zero the corresponding state.
    void import_state_from_device(const float* d_gdp_state, const float* d_conv_hist,
                                  const void* d_kv_cache, const float* d_idx_cache, int pos);
    // Host-memory variant (same layouts; typically saved from M5Prefill before
    // freeing its VRAM, then imported after M5Gpu::init). Copies only the
    // valid `pos` token rows per layer.
    void import_state_from_host(const void* h_gdp_state, const void* h_conv_hist,
                                const void* h_kv_cache, const void* h_idx_cache, int pos);
    // Active-format host state import (server handoff). For kv_mode k8v4rot
    // the host KV/indexer buffers hold K8V4/Q8_0 rows (row bytes 416/136)
    // in [layer][max_ctx][row] layout and are copied directly into the
    // device stores (no FP16->K8V4 conversion).
    void import_state_from_host_active(const void* h_gdp_state, const void* h_conv_hist,
                                       const void* h_kv_cache, const void* h_idx_cache,
                                       int pos);
    // Direct device-to-device handoff from the prefill module (no host
    // roundtrip). Source KV is fp16 [layer][stride][512], indexer fp32
    // [layer][stride][128]. In k8v4rot mode the conversion kernel writes
    // directly into the on-device K8V4/Q8_0 stores.
    void import_state_from_prefill_device(const float* d_gdp_state,
                                          const float* d_conv_hist,
                                          const void* d_kv_fp16_layer0,
                                          size_t kv_layer_stride_bytes,
                                          const float* d_idx_fp32_layer0,
                                          size_t idx_layer_stride_bytes,
                                          int pos);
    // B4 VRAM sharing: expose the persistent expert pool allocation for
    // M5Prefill arena borrowing, and invalidate the pool slots overwritten
    // by a borrowed prefill (surviving slots stay resident for delta reload).
    uint8_t* pool_data() const;
    size_t pool_bytes() const;
    // Wave 5B B3: bytes of the expert pool reserved in the high-address region
    // (outside the borrowed prefill arena) for hot-pinned slots.
    size_t pool_reserve_bytes() const;
    void invalidate_pool_prefix(size_t bytes);
    // Loan the borrowable low prefix (pool_total - pool_reserve) of the expert
    // pool as transient device scratch for an external consumer (the vision
    // encoder) when free VRAM is too small for its cudaMalloc scratch. Drains
    // async promotion copies, invalidates every slot overlapping [0, bytes)
    // (pinned slots in the high-address reserve are untouched), and lets the
    // next prepare_decode_cache() reload the few hot slots that lived there.
    // Returns nullptr when no pool exists or bytes exceeds the borrowable
    // prefix; `err` receives the reason.
    uint8_t* loan_pool_scratch(size_t bytes, std::string& err);
    // Wave 6B: collect expert slots that survive a prefill borrow above byte
    // offset `min_off` (the borrowed arena only writes [0, min_off)). Fills
    // up/dn as [n_layers][512] device pointers to each resident expert's
    // packed bytes (nullptr when absent). Returns the number of slots found.
    // Empty when the pool holds repacked (column-tile / q4t) slots.
    int collect_pool_experts(uint64_t min_off,
                             std::vector<std::vector<const uint8_t*>>& up,
                             std::vector<std::vector<const uint8_t*>>& dn) const;
    // Wave 6B B4a: optional mapped-pinned host source tables (per model layer)
    // for fast hot-slot reload without a host memcpy staging pass.
    void set_host_expert_src(const std::vector<M5HostExpertLayer>& src);
    // B4: make every pool slot evictable (all slots act as LRU cache for a
    // short prompt batch prefill instead of thrashing the small dynamic area).
    void unpin_pool();
    // Ensure VMM KV/indexer backing covers `tokens` rows (may shrink the
    // expert pool on soft-VMM modes; call before borrowing the pool).
    // reload_hot=false skips the pool-shrink hot-expert preload when the
    // caller is about to borrow/overwrite the pool (module prefill); the
    // post-prefill prepare_decode_cache() then loads the hot set once.
    void ensure_state_capacity(int tokens, bool reload_hot = true);

    // State export / restore for prefix anchors and server handoff.
    // Host KV/indexer layout remains [layer][max_ctx][row_bytes], matching the
    // server's pinned handoff buffers; nctx (default: full max_ctx) slices the
    // device-to-host / host-to-device transfer to the valid prefix only.
    size_t gdp_state_bytes() const;
    size_t conv_state_bytes() const;
    size_t kv_state_bytes() const;
    size_t idx_state_bytes() const;
    void export_full_state(void* h_gdp, void* h_conv, void* h_kv, void* h_idx,
                           int nctx = -1);
    void export_recurrent_state(void* h_gdp, void* h_conv) const;
    // Restore GDP/conv state and set the valid length to pos. The live VRAM
    // KV/indexer caches are position-addressed and causally masked, so keeping
    // the matching prefix untouched and rewriting entries >= pos is an exact
    // rollback (stale entries beyond pos are never attended before overwrite).
    void import_recurrent_state(const void* h_gdp, const void* h_conv, int pos);
    void get_route_counts(std::vector<uint64_t>& out) const;
    // Recent-tail route histogram over committed/processed token positions
    // [from_pos, to_pos) (windowed to the last kM5TailWindow tokens; positions
    // are position-addressed by the per-token route ring). Only positions
    // written by forward_token/forward_batch in the current epoch should be
    // queried; out is sized [n_layers * 512].
    void get_tail_route_counts_range(int from_pos, int to_pos,
                                     std::vector<uint64_t>& out,
                                     int* tail_tokens = nullptr) const;
    // Optional recent-tail histogram used for domain classification in
    // prepare_decode_cache() (empty clears; falls back to route_counts_).
    void set_tail_route_counts(const uint64_t* counts, size_t n);
    // Optional last-N-token prompt histogram (same layout) used only by the
    // low-confidence general blend in prepare_decode_cache().
    void set_recent_route_counts(const uint64_t* counts, size_t n);
    int cache_cap() const;
    // Mean per-layer expert slot stride in bytes (quant-aware; 0 if no pool).
    // Used by the decode guard to scale the verify-width CPU-miss slope.
    double mean_layer_slot_bytes() const;
    int hot_slots() const;
    int selected_hot_domain() const;
    double selected_hot_cos() const;
    const char* selected_hot_domain_name() const;
    // Phase M5-8 telemetry surface (read-only, safe after decode).
    double cache_hit_rate() const;
    size_t expert_cache_bytes() const;
    int total_experts() const;
    bool selected_general_blend() const;
    int n_attn_layers() const;
    int kv_row_bytes() const;
    int idx_row_bytes() const;
    // Compact [layer][nctx][row] KV/indexer export/import for prefix session
    // snapshots (host layer stride is nctx rows, not max_ctx).
    void export_kv_compact(void* h_kv, void* h_idx, int nctx,
                           size_t kv_layer_stride, size_t idx_layer_stride);
    void import_kv_compact(const void* h_kv, const void* h_idx, int nctx,
                           size_t kv_src_layer_stride, size_t idx_src_layer_stride);

    // Online tie-preserving hot-expert promotion (M5_PROMOTE, default env-gated).
    // promote_hits is [n_layers * 512] committed decode router-selection counts.
    // The counter vector persists across reset() within one M5Gpu instance and
    // can be saved/restored across module-path engine rebuilds by the caller.
    void get_promote_hits(std::vector<uint32_t>& out) const;
    void set_promote_hits(const std::vector<uint32_t>& hits);
    // Clear all committed-decode promotion counters (new unrelated request /
    // conversation boundary). Cancels pending async promotion copies first.
    void reset_promote_hits();
    // Between-turn bounded incremental promotion (bounded host->GPU slot swaps
    // for the highest-scoring missing experts). Returns wall seconds spent.
    double promote_end_turn();
    long promote_swaps() const;
    bool promote_enabled() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Component self-tests (dequant exactness vs m5::dequant_row, GEMV vs
// m5::matvec_ref on sampled real model rows, norm/wide-residual kernels).
// Returns number of failed checks; report contains a human-readable summary.
int m5_gpu_selftest(const M5Model& model, std::string& report);

}  // namespace m5
