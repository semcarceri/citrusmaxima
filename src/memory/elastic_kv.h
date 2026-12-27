#pragma once
// Phase 8E O2: Elastic KV cache + lendable hot-expert tail via CUDA VMM
// (cuMemAddressReserve / cuMemCreate / cuMemMap / cuMemSetAccess / cuMemUnmap).
//
// - The QSA KV pools of all 10 attention layers reserve their FULL
//   --max-seq-len virtual address range up front (per array), so every
//   kernel-visible pointer is fixed for the lifetime of the engine (CUDA
//   graphs keep working with zero pointer changes). Initially only an
//   `initial_tokens` slice (default 16K) is physically backed with 2 MiB
//   VMM chunks.
// - The large hot-expert arrays (EXL3 512 KiB trellis matrices or raw GGUF
//   gate/up/down matrices) are also VA-reserved and backed by 2 MiB chunks
//   at load. Their highest slot tail is "lendable": when the KV cache must
//   grow and free VRAM is below the safety headroom, tail hot slots are
//   evicted (losslessly routed to the host cold pool via callbacks), their
//   chunks are unmapped from the expert VA tail and mapped directly into
//   the growing KV VA (no copy, no re-allocation).
// - reset_sequence() reclaims all grown KV chunks back into the expert VA
//   tail (re-uploading the base hot experts) and releases any fresh chunks,
//   restoring the load-time hot count and free VRAM.
//
// Only the host-side C++ implementation includes <cuda.h>; this header is
// safe to include from nvcc-compiled translation units.

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace q4 {

// 2 MiB physical allocation granularity (validated against
// cuMemGetAllocationGranularity at init; init fails if the driver minimum
// exceeds this).
constexpr uint64_t kElasticKvChunkBytes = 2ull << 20;

struct ElasticKvConfig {
    int kv_mode = 0;
    int max_ctx_tokens = 0;
    int initial_tokens = 16384;
    int kv_page_size = 128;
    int n_qsa_layers = 10;
    uint64_t headroom_bytes = 64ull << 20;  // keep free VRAM >= this after fresh allocs
    int device = 0;
};

struct ElasticKvLayerPools {
    int8_t* k_pool = nullptr;
    uint16_t* k_scale = nullptr;
    int8_t* v_pool = nullptr;
    uint16_t* v_scale = nullptr;
    int8_t* idx_pool = nullptr;
    uint16_t* idx_scale = nullptr;
    int8_t* idx_ring = nullptr;
    uint16_t* idx_ring_sc = nullptr;
};

struct ElasticExpertConfig {
    int n_layers = 40;
    int n_hot = 0;      // initial hot slots per layer
    int hot_floor = 0;  // minimum hot slots per layer after eviction
    int cold_cap = 0;   // total cold slots per layer (cold-pool stride)
    int cold_init = 0;  // initially populated cold slots per layer
    // Per-layer expert array strides [n_layers*3] (bytes per expert slot for
    // the three lendable arrays: gate/up/down trellis or raw GGUF matrices).
    std::vector<uint64_t> strides;
    std::vector<int16_t> base_hot_ids;  // [n_layers*n_hot] slot -> base expert id
};

struct ElasticKvCallbacks {
    // Current occupant of hot slot [layer, slot]; empty -> base_hot_ids.
    std::function<int(int layer, int slot)> slot_expert;
    // Evict one hot slot to the cold pool at `cold_slot` (per-layer index in
    // [0, cold_cap)). Must pack the cold expert, update host slot maps and
    // any dynamic-hot shadow state. Returns false on error.
    std::function<bool(int layer, int slot, int expert, int cold_slot, std::string& err)> on_evict;
    // Restore one hot slot after reclaim: re-upload the base expert weights
    // into the remapped slot and reset host slot maps. Returns false on error.
    std::function<bool(int layer, int slot, int expert, std::string& err)> on_restore;
};

struct ElasticKvStats {
    uint64_t chunk_bytes = 0;
    uint64_t kv_full_chunks = 0;
    uint64_t kv_initial_chunks = 0;
    uint64_t kv_mapped_chunks = 0;
    uint64_t expert_full_chunks = 0;
    uint64_t expert_mapped_chunks = 0;
    uint64_t kv_vmm_linear_initial = 0;  // linear bytes of the 4 VMM KV arrays at initial_tokens
    uint64_t kv_vmm_linear_full = 0;     // linear bytes of the 4 VMM KV arrays at max_ctx_tokens
    uint64_t kv_plain_bytes = 0;         // full-size plain arena arrays (idx_pool/idx_scale/rings)
    uint64_t kv_slack_bytes = 0;         // mapped KV chunk bytes - linear bytes at initial_tokens
    uint64_t expert_mapped_bytes = 0;
    uint64_t expert_linear_bytes = 0;
    uint64_t expert_slack_bytes = 0;
    uint64_t fresh_chunks_created = 0;
    uint64_t fresh_chunks_released = 0;
    uint64_t chunks_lent_from_experts = 0;     // expert-origin chunks currently mapped in KV
    uint64_t chunks_returned_to_experts = 0;
    uint64_t evict_events = 0;
    uint64_t evicted_slots = 0;
    uint64_t reclaimed_slots = 0;
    uint64_t growth_events = 0;
    uint64_t last_free_bytes = 0;
    uint64_t min_free_bytes = ~0ull;
};

class ElasticKvAllocator {
public:
    ElasticKvAllocator();
    ~ElasticKvAllocator();
    ElasticKvAllocator(const ElasticKvAllocator&) = delete;
    ElasticKvAllocator& operator=(const ElasticKvAllocator&) = delete;

    // Reserves VA + maps initial KV chunks? No: init only validates the
    // driver API and layout; alloc_kv_layer performs per-layer VA reserve +
    // initial mapping, and alloc_expert_array registers/maps one expert array.
    bool init(const ElasticKvConfig& cfg, std::string& err);

    // One call per QSA layer (0..n_qsa_layers-1).
    bool alloc_kv_layer(ElasticKvLayerPools& out, std::string& err);

    // Expert lending configuration; must be called before alloc_expert_array.
    bool configure_experts(const ElasticExpertConfig& ecfg, std::string& err);

    // Allocates one expert array (full init tail backed with 2 MiB VMM
    // chunks) and returns its fixed device pointer. `which` is 0..2.
    bool alloc_expert_array(void** out, int layer, int which, std::string& err);

    void set_callbacks(ElasticKvCallbacks cb);

    // True if physically backing `needed_tokens` would require mapping new
    // chunks (cheap integer check; no stream sync).
    bool needs_mapping(int needed_tokens) const;
    // Number of new 2 MiB chunks that backing `needed_tokens` would map.
    int chunks_to_map(int needed_tokens) const;
    // Free-VRAM headroom required before allocating fresh chunks.
    uint64_t headroom_bytes() const;

    // Grows the KV backing to cover `needed_tokens`. Fresh 2 MiB chunks are
    // created while free VRAM >= headroom_bytes + chunk; otherwise tail hot
    // expert slots are evicted (on_evict) and their chunks remapped into KV.
    bool ensure_tokens(int needed_tokens, std::string& err);

    // True if KV was grown beyond the initial slice or any hot slot was evicted.
    bool needs_reclaim() const;

    // Unmaps all KV chunks above the initial slice, remaps the expert VA
    // tails (calling on_restore for restored slots), releases fresh chunks.
    bool reclaim(std::string& err);

    // Phase 12C: transient VRAM borrow for on-demand vision encode.
    // Evicts tail hot-expert slots (on_evict -> host cold pool) and *releases*
    // their 2 MiB expert chunks back to the driver (cuMemUnmap + cuMemRelease)
    // until cudaMemGetInfo reports free VRAM >= target_free_bytes or the
    // configured hot_floor blocks further yielding.  Pair with
    // restore_yielded() once the transient consumer has freed its buffers.
    bool yield_vram_until(uint64_t target_free_bytes, int& chunks_released,
                          std::string& err);

    // Re-creates and re-maps every chunk released by yield_vram_until(), then
    // restores the evicted hot slots via on_restore (hot_limit returns to
    // n_hot; free_cold is reset to its load-time state).
    bool restore_yielded(std::string& err);
    bool has_yielded() const;

    // Zeroes all currently backed KV pool bytes (used by reset_sequence).
    bool zero_mapped_pools(cudaStream_t stream, std::string& err);

    // ---- introspection ----
    int mapped_tokens() const;
    int initial_tokens() const;
    int max_ctx_tokens() const;
    int hot_limit(int layer) const;
    int mapped_kv_chunks() const;
    int initial_kv_chunks() const;
    bool kv_vmm_enabled() const;
    const ElasticKvStats& stats() const;
    uint64_t kv_bytes_at(int tokens, int which) const;  // which: 0 k,1 ks,2 v,3 vs
    // Exposed for unit tests: current chunk handle kind counts.
    int free_handle_count() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace q4
