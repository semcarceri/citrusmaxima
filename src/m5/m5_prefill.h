#pragma once
// Mistral 5 Nano (NemoChonk 95B-A7B) batched prefill module.
//
// Independent new prefill path (dense tensor-core GEMM, pinned-host expert
// zero-copy streaming MoE GEMM, batched GDP recurrence, batched attention +
// DSA indexer). Own state buffers are laid out like M5Gpu so decode can be
// handed off (see experiments/mistral5/PREFILL_GEMM.md).
#include "m5/m5_model.h"
#include "m5/m5_vision.h"  // M5MmSpan (image embedding-row substitution)

#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace m5 {

// Thrown from M5Prefill::prefill()/prefill_with_hidden() when an optional
// cancellation callback returns true between micro-batches/chunks. The caller
// must treat the partially updated module state as dirty (reset() or release
// and rebuild before reuse).
struct M5PrefillCancelled : std::runtime_error {
    M5PrefillCancelled() : std::runtime_error("m5 prefill cancelled") {}
};

struct M5PrefillOptions {
    int max_ctx = 8192;        // KV / indexer cache capacity (tokens)
    int max_chunk = 8200;      // largest prefill chunk supported (full-chunk buffers sized for this)
    int chunk = 0;             // runtime chunk size limit (0 => max_chunk)
    int micro_batch = 1024;    // token micro-batch for per-token activation scratch
    double expert_cache_gb = 12.0;  // VRAM expert cache budget (0 = none; capped by free VRAM)
    bool pin_experts = true;   // copy routed experts into pinned mapped host memory
    bool kv_fp16 = false;      // f16 KV cache (saves VRAM/bandwidth at long ctx)
    // Reference-parity mode: split hi+lo f16 GEMMs with Kahan accumulation,
    // reference-order F32 GEMV for router/alpha/beta/idx_proj, Kahan accurate
    // routed experts. Much slower (no light expert streaming); use for quality
    // validation, keep false for throughput benchmarks.
    bool accurate_mode = false;
    // Wave M5-2 fast-mode accelerations (ignored in accurate_mode):
    bool tc_attn = true;        // Tensor-Core exact-FP32 DSA attention
    bool tc_indexer = true;     // split-hi/lo Tensor-Core indexer scoring
    bool gdn_chunk = true;      // chunk-parallel WY GDP recurrence
    bool gemm_v4 = true;        // 128x256 3-stage GEMM + TC split3 router/alpha+b
    bool async_experts = true;  // DMA-pipelined VRAM-staged expert engine
    bool cpu_experts = true;    // AVX-512 CPU offload for small-n_e host experts
    // Recent-tail route histogram tracking (last kM5TailWindow prefill tokens);
    // disabled by default so CLI/bench behavior and timing are unchanged.
    bool track_tail_routes = false;
    // B4 server arena mode: keep a pinned host copy of the dense tensors so
    // acquire_arena() can rebuild the module GPU state inside a borrowed
    // device arena without reading the GGUF mmap again per request.
    bool cache_dense_pinned = false;
    bool verbose = false;
    bool profile = false;
};

struct M5PrefillTimings {
    double embed_s = 0, dense_s = 0, gdn_s = 0, attn_s = 0, moe_s = 0, head_s = 0,
           total_s = 0;
    double moe_expert_s = 0, moe_router_s = 0, moe_shexp_s = 0;
    double idx_s = 0;           // indexer score + top-k select (attn_s excludes it)
    double moe_host_bytes = 0;   // routed-expert bytes streamed from host
    double moe_vram_hits = 0;    // routed routes served by VRAM cached experts
    double moe_cpu_s = 0;        // wall time of AVX-512 CPU expert worker
    double moe_dma_bytes = 0;    // bytes DMA-prefetched to VRAM expert staging
    double moe_host_experts = 0; // host experts streamed on GPU (excl. CPU)
    double moe_heavy_host = 0;   // host experts run through the heavy DMA path
    double moe_remat_experts = 0; // decode-pool survivors rematerialized
    double moe_cpu_experts = 0;  // experts routed to the CPU offload worker
    double moe_pref_experts = 0; // host experts pre-staged into VRAM during compute
};

class M5Prefill {
public:
    M5Prefill();
    ~M5Prefill();
    M5Prefill(const M5Prefill&) = delete;
    M5Prefill& operator=(const M5Prefill&) = delete;

    bool init(const M5Model* model, const M5PrefillOptions& opts, std::string& err);
    // Server mode: release all GPU allocations while keeping the pinned host
    // expert cache and layer metadata alive; reacquire_gpu() rebuilds the GPU
    // side (dense weights, state, scratch, expert pointer tables) without
    // repacking the host experts. Requires expert_cache_gb == 0 (all 512
    // experts per MoE layer pinned in host memory at init()).
    bool release_gpu(std::string& err);
    bool reacquire_gpu(std::string& err);
    bool gpu_acquired() const;
    // B4 server mode: rebuild the module GPU state inside an externally owned
    // device arena (e.g. the M5Gpu expert pool) instead of cudaMalloc/VMM.
    // max_chunk_tokens sizes the token-chunk scratch; kv_rows sizes the
    // KV/indexer slabs. Requires cache_dense_pinned=true at init().
    bool acquire_arena(void* base, size_t bytes, int max_chunk_tokens, int kv_rows,
                       std::string& err);
    void release_arena();
    bool arena_active() const;
    size_t arena_used_bytes() const;
    // Wave 6B: mapped-pinned host expert base pointers per model layer (for the
    // decode hot-cache zero-copy reload). Preserved across release_gpu().
    void get_host_expert_sources(std::vector<M5HostExpertLayer>& out) const;
    // Wave 6B: packed expert bytes already resident in GPU VRAM (decode pool
    // tail) that the prefill may read directly instead of streaming from host.
    // [layer][expert] pointers to up/down packed bytes; empty inner vectors
    // mean "no VRAM copy for this layer". Cleared by release_arena().
    void set_expert_vram_tables(std::vector<std::vector<const uint8_t*>> up,
                                std::vector<std::vector<const uint8_t*>> dn);
    void clear_expert_vram_tables();
    // Wave 6B: carve a scratch region out of the borrowed prefill arena used to
    // rematerialize surviving decode-pool experts (Q4T slots) into the prefill
    // packed layout on GPU before each layer's expert phase. Call right after
    // acquire_arena() and before collecting pool survivors (it advances
    // arena_used_bytes()). Returns nullptr outside arena mode or if too big.
    void* arena_reserve(size_t bytes);
    // Wave 6B: carve a second borrowed-arena region used to pre-stage host
    // experts for the current layer during that layer's non-expert compute.
    // Does not disturb the survivor scratch from arena_reserve().
    void* arena_reserve_prefetch(size_t bytes);
    // Recommend survivor scratch bytes that fit the densest layer in the
    // given decode-pool survivor tables (stride per layer).
    size_t recommend_survivor_scratch(
        const std::vector<std::vector<const uint8_t*>>& up,
        const std::vector<std::vector<const uint8_t*>>& dn) const;
    void reset();
    // Process n tokens at the current position; chunks internally by opts.chunk.
    // If last_logits != nullptr, writes full vocab logits for the last token
    // (D2H) into it.
    // Optional mm_spans: positions (relative to tokens[0]) whose token_embd
    // lookup is replaced by a 3072-dim F32 projected vision embedding row.
    // Spans may include [IMG_BREAK] rows; tokens outside spans use token_embd.
    void prefill(const uint32_t* tokens, int n, std::vector<float>* last_logits,
                 const std::vector<M5MmSpan>& mm_spans = {},
                 const std::function<bool()>* cancel = nullptr);
    // Convenience overload.
    void prefill(const std::vector<uint32_t>& tokens, std::vector<float>* last_logits,
                 const std::vector<M5MmSpan>& mm_spans = {},
                 const std::function<bool()>* cancel = nullptr) {
        prefill(tokens.data(), int(tokens.size()), last_logits, mm_spans, cancel);
    }
    // Same as prefill(), and additionally exports the post-output_norm target
    // hidden rows for every token (layout [n][kH=3072] float row-major, matching
    // M5Gpu::get_hidden()/M5MtpDrafter::observe_target_batch target_hidden).
    // hidden_rows may be nullptr (equivalent to prefill()). Optional cancel
    // callback is polled between micro-batches/chunks; when it returns true a
    // M5PrefillCancelled exception is thrown.
    void prefill_with_hidden(const uint32_t* tokens, int n, std::vector<float>* last_logits,
                             std::vector<float>* hidden_rows,
                             const std::vector<M5MmSpan>& mm_spans = {},
                             const std::function<bool()>* cancel = nullptr);
    void prefill_with_hidden(const std::vector<uint32_t>& tokens,
                             std::vector<float>* last_logits,
                             std::vector<float>* hidden_rows,
                             const std::vector<M5MmSpan>& mm_spans = {},
                             const std::function<bool()>* cancel = nullptr) {
        prefill_with_hidden(tokens.data(), int(tokens.size()), last_logits, hidden_rows,
                            mm_spans, cancel);
    }
    // Same as prefill_with_hidden(), but exports only the last `tail_rows`
    // post-output_norm hidden rows of this call (layout [tail_rows][kH]).
    // `tail_rows <= 0` exports no hidden rows (hidden_rows is cleared). The
    // compute path, logits and KV/indexer/recurrent state are bit-identical to
    // prefill_with_hidden(); only the hidden D2H copy is shortened.
    void prefill_with_hidden_tail(const uint32_t* tokens, int n,
                                  std::vector<float>* last_logits,
                                  std::vector<float>* hidden_rows, int tail_rows,
                                  const std::vector<M5MmSpan>& mm_spans = {},
                                  const std::function<bool()>* cancel = nullptr);
    // Prompt routing histogram accumulated over all tokens processed since
    // init()/reset(): [n_layers * 512] uint64, layer-major
    // (index = layer * 512 + expert). Non-MoE layers (attention/indexer or
    // dense-only) stay zero. Counts include every chunk/micro-batch and all
    // routed tokens regardless of which expert path (heavy/streaming) ran;
    // reset() clears them. Accumulation is host-side from the per-layer route
    // counts already copied for expert scheduling, so no extra GPU kernels or
    // synchronizes are issued.
    void get_route_counts(std::vector<uint64_t>& out) const;
    // Read-only view of the same layer-major [n_layers * 512] buffer.
    const std::vector<uint64_t>& route_counts() const;
    // Recent-tail route histogram over the last min(kM5TailWindow, processed)
    // prefill tokens since init()/reset() (or since set_position()). Only
    // populated when M5PrefillOptions::track_tail_routes is enabled.
    void get_tail_route_counts(std::vector<uint64_t>& out, int* tail_tokens = nullptr) const;
    // Same layer-major histogram restricted to the last `last_n` prefill
    // tokens (bounded by kM5TailWindow). Used by the long-prompt hot-cache
    // blend for recency-local expert routing.
    void get_recent_route_counts(int last_n, std::vector<uint64_t>& out,
                                 int* tail_tokens = nullptr) const;
    // Process a single chunk (n <= max_chunk); device logits pointer optional
    // (must have vocab floats). Does NOT sync unless logits requested via host.
    void forward_chunk(const uint32_t* tokens, int n, float* d_logits_last = nullptr);

    int position() const;
    void set_position(int p);
    int n_gdp_layers() const;
    int n_attn_layers() const;
    int max_ctx() const;

    // State views for decode handoff (layouts match M5Gpu; KV cache is fp32
    // [na][max_ctx][512] when kv_fp16=false, f16 [na][max_ctx][512] otherwise).
    float* gdp_state();
    float* conv_hist();
    // Sliced KV/indexer handoff: host buffers keep the legacy
    // [layer][max_ctx][row] layout (row = 512*elem for KV, 512 B for the FP32
    // indexer); only the first nctx token rows per layer are transferred.
    // import_kv_state maps lazy VMM chunks as needed before copying.
    void export_kv_state(void* h_kv, void* h_idx, int nctx);
    void import_kv_state(const void* h_kv, const void* h_idx, int nctx);
    // Compact [layer][nctx][row] host KV/indexer import (prefix snapshots).
    void import_kv_compact(const void* h_kv, const void* h_idx, int nctx,
                           size_t kv_src_layer_stride_bytes,
                           size_t idx_src_layer_stride_bytes);
    // k8v4rot host-state handoff (server --kv-mode k8v4rot). Requires fp16
    // prefill KV. export converts fp16 device KV + fp32 device indexer into
    // K8V4/Q8_0 host rows with [layer][max_ctx][row] strides; import expands
    // K8V4/Q8_0 host rows back into the fp16/fp32 device state (inverse FWHT).
    void export_kv_state_k8v4(void* h_kv, void* h_idx, int nctx);
    void import_kv_state_k8v4(const void* h_kv, const void* h_idx, int nctx);
    void import_kv_compact_k8v4(const void* h_kv, const void* h_idx, int nctx,
                                size_t kv_src_layer_stride_bytes,
                                size_t idx_src_layer_stride_bytes);
    // Direct device-state accessors (M5Gpu handoff without host roundtrip).
    const void* kv_device_layer(int ai) const;
    const void* idx_device_layer(int ai) const;
    size_t kv_device_layer_stride_bytes() const;
    size_t idx_device_layer_stride_bytes() const;
    int idx_row_bytes() const;
    bool kv_is_fp16() const;

    const M5PrefillTimings& timings() const;
    void reset_timings();
    std::string stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Self-test: dense F16 GEMM/dequant/SGEMM vs m5::matvec_ref on real model
// weights, MoE expert kernel, GDN/attention/indexer kernel checks.
int m5_prefill_selftest(const M5Model& model, std::string& report);
// Microbenchmarks (dense layer GEMM TFLOPS, host expert streaming GB/s, GDN,
// attention) on the real model weights.
int m5_prefill_microbench(const M5Model& model, std::string& report);

}  // namespace m5
