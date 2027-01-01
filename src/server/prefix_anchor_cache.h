#pragma once
// O8 Hybrid Prefix State Anchors — bounded multi-scale pool of host-resident
// sequence state snapshots keyed by token-prefix SHA-256.
//
// Default footprint: 8 anchors x 63 MiB = 504 MiB host RAM, 0 VRAM.
// Qwen4 has 40 layers with a 3:1 GDN:QSA pattern (30 GDN layers):
//   per GDN layer: rec_state [32][128][128] f32 = 2,097,152 B
//                  conv_state [8192][3] f32      =    98,304 B
//   30 GDN layers                               = 65,863,680 B (62.8125 MiB)
//   + 192 KiB QSA indexer ring / PLE token ring metadata = 63.0 MiB exactly.
//
// Phase 11 hooks `CitrusEngine` snapshot/restore through IPrefixStateBackend so
// repeated multi-turn agent prefixes restore at ~0.10-0.15 s instead of a full
// 5.6 s cold prefill, with a bit-exact parity gate against cold prefill.

#include "server/sha256.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace q4::server {

inline constexpr size_t kPrefixGdnLayers = 30;
inline constexpr size_t kPrefixGdnRecBytes =
    kPrefixGdnLayers * (size_t(32) * 128 * 128 * sizeof(float));  // 62,914,560 B
inline constexpr size_t kPrefixGdnConvBytes =
    kPrefixGdnLayers * (size_t(8192) * 3 * sizeof(float));  // 2,949,120 B
inline constexpr size_t kPrefixQsaPleMetadataBytes =
    192ull * 1024ull;  // QSA indexer ring + PLE token/history ring metadata
inline constexpr size_t kDefaultPrefixAnchorBytes =
    kPrefixGdnRecBytes + kPrefixGdnConvBytes + kPrefixQsaPleMetadataBytes;  // 66,060,288 = 63 MiB
inline constexpr size_t kDefaultPrefixAnchors = 8;

// SHA-256 of the token prefix encoded as little-endian uint32 values, matching
// bench prompt_token_ids_sha256 convention (`struct.pack("<%dI", *ids)`).
using PrefixHash = std::array<uint8_t, 32>;
PrefixHash hash_token_prefix(const uint32_t* tokens, size_t n);
std::string prefix_hash_hex(const PrefixHash& h);

struct PrefixStateMeta {
    uint64_t prefix_tokens = 0;   // number of tokens represented by the snapshot
    uint64_t generation = 0;      // engine reset/epoch id (diagnostics)
    uint32_t flags = 0;           // bit0: dflash2 draft state, bit1: QSA KV page map, bit2: PLE ring, bit3: multimodal M-RoPE metadata
    uint64_t created_unix_ms = 0; // wall-clock capture time (diagnostics)
};

// Engine-side snapshot/restore adapter (Phase 11 wires CitrusEngine here).
class IPrefixStateBackend {
public:
    virtual ~IPrefixStateBackend() = default;

    // Size required by the current engine configuration (must be <= the cache's
    // bytes_per_anchor, or the cache refuses the capture).
    virtual size_t required_state_bytes() const = 0;

    // Copy engine state at meta.prefix_tokens into host buffer `dst` (bytes
    // long). Must be consistent (e.g. synchronize device before D2H copy).
    // Implementations should validate all preconditions (alignment, position,
    // backing coverage, ...) before writing `dst`: the anchor cache relies on
    // failed snapshots leaving an eviction candidate's buffer untouched.
    virtual bool snapshot_state(void* dst, size_t bytes, const PrefixStateMeta& meta,
                                std::string& err) = 0;

    // Restore engine state from host buffer `src` and position the sequence at
    // meta.prefix_tokens so the caller can prefill remaining prompt tokens.
    virtual bool restore_state(const void* src, size_t bytes, const PrefixStateMeta& meta,
                               std::string& err) = 0;
};

struct PrefixAnchorOptions {
    size_t max_anchors = kDefaultPrefixAnchors;
    size_t bytes_per_anchor = kDefaultPrefixAnchorBytes;
    bool use_mlock = false;  // best-effort mlock() for the default allocator
    // Optional custom pinned allocation (Phase 11: cudaHostAlloc/cudaFreeHost).
    std::function<void*(size_t)> alloc_pinned;
    std::function<void(void*)> free_pinned;
};

class PrefixAnchorCache {
public:
    struct Match {
        bool hit = false;
        uint64_t anchor_id = 0;
        size_t prefix_len = 0;
        PrefixHash hash{};
    };

    struct Stats {
        size_t anchors_used = 0;
        size_t anchors_max = 0;
        uint64_t hits = 0;
        uint64_t misses = 0;
        uint64_t evictions = 0;
        uint64_t captures = 0;
        uint64_t restores = 0;
        uint64_t restore_failures = 0;
        uint64_t saved_prefill_tokens = 0;
        uint64_t bytes_per_anchor = 0;
        uint64_t pinned_bytes = 0;  // allocated pool footprint
    };

    explicit PrefixAnchorCache(PrefixAnchorOptions opts = {});
    ~PrefixAnchorCache();
    PrefixAnchorCache(const PrefixAnchorCache&) = delete;
    PrefixAnchorCache& operator=(const PrefixAnchorCache&) = delete;

    // Longest-prefix lookup. Considers resident anchors with prefix_len <= n,
    // longest first, and verifies the SHA-256 of the query prefix. Pure lookup:
    // does NOT update hits/misses/saved_prefill_tokens or LRU order. Callers
    // must call record_hit(prefix_len) ONLY after restore() succeeds and
    // record_miss() otherwise. Thread-safe.
    Match match_longest(const uint32_t* tokens, size_t n);

    // Non-mutating longest-prefix lookup (no stats / LRU changes).
    Match peek_longest(const uint32_t* tokens, size_t n) const;

    // Lookup accounting. record_hit() increments hits and adds prefix_len to
    // saved_prefill_tokens; both are called by the request path only after a
    // successful restore (or when a lookup misses / restore fails). Thread-safe.
    void record_hit(size_t prefix_len);
    void record_miss();

    // Capture a snapshot of `prefix_tokens[0..prefix_len)` via backend into a
    // pinned anchor buffer. If an identical (len, hash) anchor exists it is
    // refreshed in place. Otherwise, when full, the cache preserves the
    // earliest anchor (smallest prefix_len) and the two newest anchors
    // (largest prefix_len), and evicts the interior anchor whose removal merges
    // the narrowest span (prefix[i+1] - prefix[i-1]) so local clusters are
    // thinned while widely-spaced milestones survive. Ties on merged span
    // prefer the larger prefix_len (dense tail), then oldest LRU; layouts with
    // <= 3 anchors fall back to pure LRU.
    bool capture(IPrefixStateBackend& backend, const uint32_t* prefix_tokens, size_t prefix_len,
                 PrefixStateMeta meta, uint64_t* out_anchor_id, std::string& err);

    // Restore anchor `anchor_id` into backend. Marks LRU touched, restores++.
    bool restore(IPrefixStateBackend& backend, uint64_t anchor_id, std::string& err);

    void clear();

    // L2: eagerly allocate up to max_anchors pinned slot buffers at startup so
    // the first capture request does not pay cudaHostAlloc/page-pin latency.
    // Idempotent; returns the number of newly allocated buffers and reports
    // the first failure (buffers allocated before it stay usable).
    size_t preallocate_blobs(std::string& err);

    // Invalidate anchors whose prefix extends past `keep_max` tokens. A
    // request resuming at `keep_max` overwrites KV pages from that position
    // onward, so any longer cached anchor would no longer have valid backing
    // pages on a later restore.
    void invalidate_longer(size_t keep_max);

    Stats stats() const;
    // Snapshot of resident anchor prefix lengths (ascending, valid anchors
    // only). Used by cache-aware capture selection to fill free slots without
    // forcing eviction of resident milestones.
    std::vector<size_t> anchor_prefix_lens() const;
    size_t capacity() const { return opts_.max_anchors; }
    size_t bytes_per_anchor() const { return opts_.bytes_per_anchor; }

    // Periodic anchor positions: stride, 2*stride, ... <= prompt_len, always
    // including prompt_len. stride == 0 yields only {prompt_len}.
    static std::vector<size_t> periodic_positions(size_t prompt_len, size_t stride);

    // Multi-scale capture selection for one request: from the aligned periodic
    // candidates in (resume_len, prompt_len], choose up to `capacity`
    // ascending positions: always the earliest base/turn anchor, up to 3
    // newest anchors near the prompt end, and evenly spaced milestone anchors
    // across the interior. Keeping early milestones alive lets a later turn
    // that strips historical reasoning (diverging mid-conversation) still
    // restore a pre-divergence prefix.
    static std::vector<size_t> select_capture_positions(size_t prompt_len,
                                                       size_t resume_len, size_t stride,
                                                       size_t align, size_t capacity);

    // Cache-aware variant: `existing_prefix_lens` are the resident anchor
    // prefix lengths surviving the restore/invalidate_longer step (<=
    // resume_len). While slots are free, selects at most capacity - resident
    // well-spread positions so captures fill the pool without evicting any
    // resident milestone. When the cache is full, selects a bounded
    // well-spread batch (<= capacity/2, at least 1) so a large prefix jump
    // replaces only the densest/oldest part of the pool under merged-span
    // eviction instead of churning every resident anchor.
    static std::vector<size_t> select_capture_positions(
        size_t prompt_len, size_t resume_len, size_t stride, size_t align, size_t capacity,
        const std::vector<size_t>& existing_prefix_lens);

private:
    struct Slot {
        bool valid = false;
        uint64_t id = 0;
        size_t prefix_len = 0;
        PrefixHash hash{};
        PrefixStateMeta meta{};
        void* blob = nullptr;
        uint64_t last_used = 0;
    };

    void free_blob(void* ptr) const;
    void* alloc_blob();
    bool valid_anchor_by_id(uint64_t anchor_id, Slot*& out);

    PrefixAnchorOptions opts_;
    mutable std::mutex mu_;
    std::vector<Slot> slots_;  // size == max_anchors
    uint64_t lru_clock_ = 0;
    uint64_t next_id_ = 1;
    size_t live_buffers_ = 0;
    Stats stats_;
};

}  // namespace q4::server
