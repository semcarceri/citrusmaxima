// O8 Hybrid Prefix State Anchors implementation.

#include "server/prefix_anchor_cache.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#endif

namespace q4::server {

PrefixHash hash_token_prefix(const uint32_t* tokens, size_t n) {
    Sha256 h;
    // Hash little-endian uint32 tokens (matches Python struct.pack("<%dI")).
    uint8_t buf[64 * 4];
    size_t fill = 0;
    for (size_t i = 0; i < n; ++i) {
        const uint32_t t = tokens[i];
        buf[fill * 4 + 0] = uint8_t(t & 0xFF);
        buf[fill * 4 + 1] = uint8_t((t >> 8) & 0xFF);
        buf[fill * 4 + 2] = uint8_t((t >> 16) & 0xFF);
        buf[fill * 4 + 3] = uint8_t((t >> 24) & 0xFF);
        ++fill;
        if (fill == 64) {
            h.update(buf, fill * 4);
            fill = 0;
        }
    }
    if (fill > 0) h.update(buf, fill * 4);
    return h.finish();
}

std::string prefix_hash_hex(const PrefixHash& h) { return Sha256::hex(h); }

PrefixAnchorCache::PrefixAnchorCache(PrefixAnchorOptions opts) : opts_(std::move(opts)) {
    slots_.resize(opts_.max_anchors);
    stats_.anchors_max = opts_.max_anchors;
    stats_.bytes_per_anchor = opts_.bytes_per_anchor;
}

PrefixAnchorCache::~PrefixAnchorCache() {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& s : slots_) {
        if (s.blob) {
            free_blob(s.blob);
            s.blob = nullptr;
        }
        s.valid = false;
    }
    live_buffers_ = 0;
}

void PrefixAnchorCache::free_blob(void* ptr) const {
    if (!ptr) return;
    if (opts_.free_pinned) {
        opts_.free_pinned(ptr);
        return;
    }
    std::free(ptr);
}

void* PrefixAnchorCache::alloc_blob() {
    if (opts_.bytes_per_anchor == 0) return nullptr;
    void* p = nullptr;
    if (opts_.alloc_pinned) {
        p = opts_.alloc_pinned(opts_.bytes_per_anchor);
    }
    if (!p) {
        const size_t rounded = (opts_.bytes_per_anchor + 63u) & ~size_t(63u);
        p = std::aligned_alloc(64, rounded);
    }
    if (!p) return nullptr;
#if defined(__unix__) || defined(__APPLE__)
    if (opts_.use_mlock && !opts_.alloc_pinned) {
        (void)::mlock(p, opts_.bytes_per_anchor);  // best-effort
    }
#endif
    return p;
}

PrefixAnchorCache::Match PrefixAnchorCache::peek_longest(const uint32_t* tokens,
                                                         size_t n) const {
    std::lock_guard<std::mutex> lk(mu_);
    Match best;
    std::vector<size_t> order;
    order.reserve(slots_.size());
    for (size_t i = 0; i < slots_.size(); ++i) {
        // Strictly shorter than the query: at least one remaining prompt token
        // must be prefilled to produce next-token logits after restore.
        if (slots_[i].valid && slots_[i].prefix_len > 0 && slots_[i].prefix_len < n) {
            order.push_back(i);
        }
    }
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return slots_[a].prefix_len > slots_[b].prefix_len;
    });
    for (size_t idx : order) {
        const Slot& s = slots_[idx];
        const PrefixHash h =
            (s.prefix_len == 0) ? PrefixHash{} : hash_token_prefix(tokens, s.prefix_len);
        if (std::memcmp(h.data(), s.hash.data(), h.size()) == 0) {
            best.hit = true;
            best.anchor_id = s.id;
            best.prefix_len = s.prefix_len;
            best.hash = s.hash;
            return best;
        }
    }
    return best;
}

PrefixAnchorCache::Match PrefixAnchorCache::match_longest(const uint32_t* tokens, size_t n) {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<size_t> order;
    order.reserve(slots_.size());
    for (size_t i = 0; i < slots_.size(); ++i) {
        if (slots_[i].valid && slots_[i].prefix_len > 0 && slots_[i].prefix_len < n) {
            order.push_back(i);
        }
    }
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (slots_[a].prefix_len != slots_[b].prefix_len) {
            return slots_[a].prefix_len > slots_[b].prefix_len;
        }
        return slots_[a].last_used > slots_[b].last_used;
    });
    for (size_t idx : order) {
        Slot& s = slots_[idx];
        const PrefixHash h = hash_token_prefix(tokens, s.prefix_len);
        if (std::memcmp(h.data(), s.hash.data(), h.size()) == 0) {
            s.last_used = ++lru_clock_;
            ++stats_.hits;
            stats_.saved_prefill_tokens += s.prefix_len;
            Match m;
            m.hit = true;
            m.anchor_id = s.id;
            m.prefix_len = s.prefix_len;
            m.hash = s.hash;
            return m;
        }
    }
    ++stats_.misses;
    return Match{};
}

bool PrefixAnchorCache::capture(IPrefixStateBackend& backend, const uint32_t* prefix_tokens,
                                size_t prefix_len, PrefixStateMeta meta,
                                uint64_t* out_anchor_id, std::string& err) {
    if (opts_.max_anchors == 0) {
        err = "prefix anchor cache disabled (max_anchors=0)";
        return false;
    }
    if (prefix_len == 0 || !prefix_tokens) {
        err = "prefix anchor capture requires a non-empty prefix";
        return false;
    }
    const size_t required = backend.required_state_bytes();
    if (required > opts_.bytes_per_anchor) {
        err = "prefix state size " + std::to_string(required) +
              " bytes exceeds anchor capacity " + std::to_string(opts_.bytes_per_anchor) + " bytes";
        return false;
    }
    meta.prefix_tokens = prefix_len;
    const PrefixHash h = hash_token_prefix(prefix_tokens, prefix_len);

    std::lock_guard<std::mutex> lk(mu_);
    // Reuse an existing identical anchor if present.
    int target = -1;
    for (size_t i = 0; i < slots_.size(); ++i) {
        if (slots_[i].valid && slots_[i].prefix_len == prefix_len &&
            std::memcmp(slots_[i].hash.data(), h.data(), h.size()) == 0) {
            target = int(i);
            break;
        }
    }
    if (target < 0) {
        // Prefer a free slot (with or without an allocated blob).
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (!slots_[i].valid) {
                target = int(i);
                break;
            }
        }
    }
    bool evicting = false;
    if (target < 0) {
        // Candidate LRU victim; it is only replaced after snapshot succeeds.
        size_t victim = 0;
        for (size_t i = 1; i < slots_.size(); ++i) {
            if (slots_[i].last_used < slots_[victim].last_used ||
                (slots_[i].last_used == slots_[victim].last_used && slots_[i].id < slots_[victim].id)) {
                victim = i;
            }
        }
        target = int(victim);
        evicting = true;
    }
    Slot& s = slots_[size_t(target)];
    if (!s.blob) {
        if (live_buffers_ >= opts_.max_anchors) {
            err = "prefix anchor buffer pool exhausted";
            return false;
        }
        s.blob = alloc_blob();
        if (!s.blob) {
            err = "failed to allocate prefix anchor buffer (" +
                  std::to_string(opts_.bytes_per_anchor) + " bytes)";
            return false;
        }
        ++live_buffers_;
    }
    // IPrefixStateBackend::snapshot_state validates all preconditions before
    // writing dst, so a failed snapshot leaves any eviction victim's blob
    // intact; keep its valid flag/metadata and do not count an eviction.
    std::string berr;
    if (!backend.snapshot_state(s.blob, opts_.bytes_per_anchor, meta, berr)) {
        err = "prefix snapshot failed: " + berr;
        return false;
    }
    if (evicting) ++stats_.evictions;
    s.valid = true;
    s.id = next_id_++;
    s.prefix_len = prefix_len;
    s.hash = h;
    s.meta = meta;
    s.last_used = ++lru_clock_;
    ++stats_.captures;
    if (out_anchor_id) *out_anchor_id = s.id;
    err.clear();
    return true;
}

bool PrefixAnchorCache::valid_anchor_by_id(uint64_t anchor_id, Slot*& out) {
    for (auto& s : slots_) {
        if (s.valid && s.id == anchor_id) {
            out = &s;
            return true;
        }
    }
    return false;
}

bool PrefixAnchorCache::restore(IPrefixStateBackend& backend, uint64_t anchor_id,
                                std::string& err) {
    std::lock_guard<std::mutex> lk(mu_);
    Slot* s = nullptr;
    if (!valid_anchor_by_id(anchor_id, s) || !s->blob) {
        ++stats_.restore_failures;
        err = "prefix anchor id not found: " + std::to_string(anchor_id);
        return false;
    }
    std::string berr;
    if (!backend.restore_state(s->blob, opts_.bytes_per_anchor, s->meta, berr)) {
        ++stats_.restore_failures;
        err = "prefix restore failed: " + berr;
        return false;
    }
    s->last_used = ++lru_clock_;
    ++stats_.restores;
    err.clear();
    return true;
}

void PrefixAnchorCache::clear() {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& s : slots_) {
        s.valid = false;
        s.prefix_len = 0;
        s.id = 0;
        s.last_used = 0;
    }
    lru_clock_ = 0;
    next_id_ = 1;
    // Buffers remain allocated for reuse (pool footprint stays bounded).
    // Recompute live_buffers_ defensively.
    live_buffers_ = 0;
    for (const auto& s : slots_) {
        if (s.blob) ++live_buffers_;
    }
}

void PrefixAnchorCache::invalidate_longer(size_t keep_max) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& s : slots_) {
        if (s.valid && s.prefix_len > keep_max) {
            s.valid = false;
            s.prefix_len = 0;
            s.id = 0;
            s.last_used = 0;
        }
    }
}

PrefixAnchorCache::Stats PrefixAnchorCache::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    Stats st = stats_;
    size_t used = 0;
    for (const auto& s : slots_) {
        if (s.valid) ++used;
    }
    st.anchors_used = used;
    st.pinned_bytes = uint64_t(live_buffers_) * opts_.bytes_per_anchor;
    return st;
}

std::vector<size_t> PrefixAnchorCache::periodic_positions(size_t prompt_len, size_t stride) {
    std::vector<size_t> out;
    if (prompt_len == 0) return out;
    if (stride == 0) {
        out.push_back(prompt_len);
        return out;
    }
    for (size_t p = stride; p < prompt_len; p += stride) out.push_back(p);
    if (out.empty() || out.back() != prompt_len) out.push_back(prompt_len);
    return out;
}

}  // namespace q4::server
