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
    // Pure longest-prefix lookup (no stats / LRU mutation). Request handlers
    // use peek_longest() + restore() and only record a hit after restore
    // succeeds, so failed restores never inflate hits/saved_prefill_tokens.
    return peek_longest(tokens, n);
}

void PrefixAnchorCache::record_hit(size_t prefix_len) {
    std::lock_guard<std::mutex> lk(mu_);
    ++stats_.hits;
    stats_.saved_prefill_tokens += uint64_t(prefix_len);
}

void PrefixAnchorCache::record_miss() {
    std::lock_guard<std::mutex> lk(mu_);
    ++stats_.misses;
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
        // Stratified merged-span retention: keep the earliest anchor (smallest
        // prefix_len) and the two newest anchors (largest prefix_len), then
        // evict the interior anchor whose removal merges the narrowest span
        // (prefix[i+1] - prefix[i-1]). This collapses only the densest local
        // cluster, keeping widely-spaced mid-range milestones alive instead of
        // walking the pool forward into {base} + tail. Ties prefer the larger
        // prefix_len (closer to the dense tail), then oldest LRU. Degenerate
        // layouts with <= 3 anchors have no interior candidate and fall back to
        // pure LRU so small-cache behavior stays predictable. The victim is
        // only replaced after snapshot succeeds.
        const size_t N = slots_.size();
        std::vector<size_t> order;  // valid slot indices sorted by prefix_len
        order.reserve(N);
        for (size_t i = 0; i < N; ++i) {
            if (slots_[i].valid) order.push_back(i);
        }
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            if (slots_[a].prefix_len != slots_[b].prefix_len)
                return slots_[a].prefix_len < slots_[b].prefix_len;
            if (slots_[a].last_used != slots_[b].last_used)
                return slots_[a].last_used < slots_[b].last_used;
            return slots_[a].id < slots_[b].id;
        });
        const size_t n = order.size();
        size_t victim = order.empty() ? 0 : order[0];
        if (n <= 3) {
            // Pure LRU fallback (tiny cache / no interior candidates).
            for (size_t k = 1; k < n; ++k) {
                const Slot& cand = slots_[order[k]];
                const Slot& cur = slots_[victim];
                if (cand.last_used < cur.last_used ||
                    (cand.last_used == cur.last_used && cand.id < cur.id)) {
                    victim = order[k];
                }
            }
        } else {
            // Protected: order[0] (earliest), order[n-1] and order[n-2]
            // (two newest). Interior candidates are order[1 .. n-3].
            bool have = false;
            size_t best_span = 0;
            for (size_t k = 1; k + 2 < n; ++k) {
                const size_t idx = order[k];
                const size_t merged_span =
                    slots_[order[k + 1]].prefix_len - slots_[order[k - 1]].prefix_len;
                bool better = false;
                if (!have) {
                    better = true;
                } else if (merged_span != best_span) {
                    better = merged_span < best_span;
                } else {
                    const Slot& cand = slots_[idx];
                    const Slot& cur = slots_[victim];
                    if (cand.prefix_len != cur.prefix_len) {
                        better = cand.prefix_len > cur.prefix_len;
                    } else if (cand.last_used != cur.last_used) {
                        better = cand.last_used < cur.last_used;
                    } else {
                        better = cand.id < cur.id;
                    }
                }
                if (better) {
                    victim = idx;
                    best_span = merged_span;
                    have = true;
                }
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

size_t PrefixAnchorCache::preallocate_blobs(std::string& err) {
    std::lock_guard<std::mutex> lk(mu_);
    err.clear();
    size_t added = 0;
    for (auto& s : slots_) {
        if (s.blob) continue;
        if (live_buffers_ >= opts_.max_anchors) break;
        s.blob = alloc_blob();
        if (!s.blob) {
            err = "failed to preallocate prefix anchor buffer (" +
                  std::to_string(opts_.bytes_per_anchor) + " bytes)";
            break;
        }
        ++live_buffers_;
        ++added;
    }
    return added;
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

std::vector<size_t> PrefixAnchorCache::anchor_prefix_lens() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<size_t> out;
    out.reserve(slots_.size());
    for (const auto& s : slots_) {
        if (s.valid) out.push_back(s.prefix_len);
    }
    std::sort(out.begin(), out.end());
    return out;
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

namespace {

std::vector<size_t> aligned_periodic_candidates(size_t prompt_len, size_t resume_len,
                                                size_t stride, size_t align) {
    if (align == 0) align = 1;
    std::vector<size_t> cand;
    for (size_t p : PrefixAnchorCache::periodic_positions(prompt_len, stride)) {
        if (p == 0 || p > prompt_len || p <= resume_len) continue;
        if (align > 1 && (p % align) != 0) continue;
        cand.push_back(p);
    }
    std::sort(cand.begin(), cand.end());
    cand.erase(std::unique(cand.begin(), cand.end()), cand.end());
    return cand;
}

// Choose up to `budget` well-spread ascending positions from sorted `cand`
// (requires 1 <= budget < cand.size()): earliest base/turn anchor + up to 3
// newest anchors near the prompt end + evenly spaced interior milestones.
// budget 8 -> head 1 + interior 4 + tail 3.
std::vector<size_t> pick_spread_capture_positions(const std::vector<size_t>& cand, size_t budget) {
    std::vector<size_t> out;
    const size_t n = cand.size();
    if (budget == 0 || n == 0) return out;
    if (n <= budget) return cand;
    size_t n_tail = 0;
    if (budget > 2) n_tail = std::min<size_t>(3, budget / 2);
    else if (budget > 1) n_tail = 1;
    n_tail = std::min(n_tail, n - 1);
    const size_t remaining = budget - 1 - n_tail;
    const size_t interior_n = n - 1 - n_tail;  // indices [1, n - n_tail)

    std::vector<uint8_t> chosen(n, 0);
    chosen[0] = 1;
    for (size_t t = 0; t < n_tail; ++t) chosen[n - 1 - t] = 1;
    if (remaining > 0 && interior_n > 0) {
        const size_t take = std::min(remaining, interior_n);
        for (size_t j = 0; j < take; ++j) {
            // j+1 in [1, take]: unique quantiles across the interior range.
            const size_t idx = 1 + ((j + 1) * interior_n) / (take + 1);
            const size_t ci = std::min(idx, n - n_tail - 1);
            chosen[ci] = 1;
        }
    }
    for (size_t i = 0; i < n; ++i) {
        if (chosen[i]) out.push_back(cand[i]);
    }
    if (out.size() > budget) out.resize(budget);
    return out;
}

}  // namespace

std::vector<size_t> PrefixAnchorCache::select_capture_positions(
    size_t prompt_len, size_t resume_len, size_t stride, size_t align, size_t capacity) {
    if (prompt_len == 0 || capacity == 0) return {};
    const std::vector<size_t> cand =
        aligned_periodic_candidates(prompt_len, resume_len, stride, align);
    if (cand.size() <= capacity) return cand;
    return pick_spread_capture_positions(cand, capacity);
}

std::vector<size_t> PrefixAnchorCache::select_capture_positions(
    size_t prompt_len, size_t resume_len, size_t stride, size_t align, size_t capacity,
    const std::vector<size_t>& existing_prefix_lens) {
    if (prompt_len == 0 || capacity == 0) return {};
    const std::vector<size_t> cand =
        aligned_periodic_candidates(prompt_len, resume_len, stride, align);
    if (cand.empty()) return {};
    size_t resident = 0;
    for (size_t p : existing_prefix_lens) {
        if (p > 0 && p <= resume_len) ++resident;
    }
    const size_t budget =
        (resident < capacity) ? (capacity - resident) : std::max<size_t>(1, capacity / 2);
    if (cand.size() <= budget) return cand;
    return pick_spread_capture_positions(cand, budget);
}

}  // namespace q4::server
