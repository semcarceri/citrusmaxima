#pragma once
// Clean-room host-side suffix / n-gram speculative drafter + adaptive
// speculative selector for Muse Glimmer 1.5 30B.
//
// Header-only C++20, zero CUDA dependencies, no VRAM usage. Proposals are
// always verified by the 52-layer target model, so suffix drafts can never
// change the output token stream; they only change tokens per round on
// repetitive code, tool-call, or edit-diff turns.
//
// Design (original CitrusMaxima implementation, independent of src/m5):
//   * 256K-token ring history (power-of-two capacity) with wrap-safe
//     indexing; no reallocation during a long decode session.
//   * Rolling FNV-1a hashes for orders {16, 8, 4, 2}; two most recent
//     positions per hash are retained (most-recent-first, m5-style recency).
//     M8 Rank 5 upgrades the longest order to 16 for longer exact repeats in
//     agentic / coding turns; shorter orders remain the fallback ladder.
//   * propose() checks the longest order first, verifies an exact token match
//     against the ring (hash collisions are rejected), and proposes up to
//     max_n continuation tokens. Typical lookup is O(1) hash probes + O(8)
//     token compares, target < 20 us even with a full 256K history.
//   * MgSpecSelector tracks EMA acceptance of DFlash-2 block-16 drafts and
//     suffix drafts and decides per round between DFlash-2, suffix-only, or
//     hybrid (suffix override on high-order matches).
//   * Exact lossless rejection-sampling helpers implement the standard
//     speculative-decoding accept/reject rule for sampled targets and the
//     exact greedy equality rule for temperature 0.
//
// This file is additive; it does not modify or include Mistral 5 code.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <vector>

namespace mg {

class MgSuffixDrafter {
public:
    // 256K token ring; power of two so slot lookup is a mask.
    static constexpr int kCapacity = 1 << 18;
    static constexpr int kCapacityMask = kCapacity - 1;
    static constexpr int kOrders = 4;
    static constexpr int kOrderN[kOrders] = {16, 8, 4, 2};

    struct Entry {
        uint64_t pos1 = UINT64_MAX;  // most recent absolute position
        uint64_t pos2 = UINT64_MAX;  // second most recent absolute position
    };

    MgSuffixDrafter() {
        hist_.assign(kCapacity, 0u);
        total_ = 0;
    }

    explicit MgSuffixDrafter(int window) : MgSuffixDrafter() { set_window(window); }

    void set_window(int w) {
        // Clamp to the ring capacity; a smaller window only excludes very old
        // matches (adds a recency constraint) and never changes losslessness.
        if (w < 16) w = 16;
        if (w > kCapacity) w = kCapacity;
        window_ = w;
    }
    int window() const { return window_; }

    void clear() {
        hist_.assign(kCapacity, 0u);
        total_ = 0;
        for (auto& m : map_) m.clear();
        last_order_ = 0;
        last_match_len_ = 0;
        last_src_pos_ = UINT64_MAX;
    }

    void reserve(size_t n) {
        const size_t cap = std::min<size_t>(size_t(n), size_t(kCapacity));
        for (auto& m : map_) {
            m.max_load_factor(0.7f);
            m.reserve(cap / 2 + 64);
        }
    }

    // Append one token. When the ring is full, the oldest token is evicted;
    // map entries are not eagerly erased (positions are validated on lookup),
    // so append() stays O(1) and allocation free after reserve().
    void append(uint32_t tok) {
        hist_[size_t(total_ & uint64_t(kCapacityMask))] = tok;
        ++total_;
        for (int mi = 0; mi < kOrders; ++mi) {
            const int n = kOrderN[mi];
            if (total_ < uint64_t(n)) continue;
            const uint64_t start = total_ - uint64_t(n);  // absolute start index
            const uint64_t h = hash_at(start, n);
            Entry& e = map_[mi][h];
            if (e.pos1 != start) {
                e.pos2 = e.pos1;
                e.pos1 = start;
            }
        }
    }

    void append_tokens(const uint32_t* toks, size_t n) {
        for (size_t i = 0; i < n; ++i) append(toks[i]);
    }
    void append_tokens(const std::vector<uint32_t>& toks) {
        append_tokens(toks.data(), toks.size());
    }

    // Remove the most recently appended token (used when a speculative round
    // is rolled back). Rebuilds the affected hash entries conservatively:
    // entries whose position equals the popped index are invalidated; older
    // duplicate positions remain valid because lookups validate positions.
    void pop_back() {
        if (total_ == 0) return;
        const uint64_t popped = total_ - 1;
        for (int mi = 0; mi < kOrders; ++mi) {
            const int n = kOrderN[mi];
            if (total_ < uint64_t(n)) continue;
            const uint64_t start = total_ - uint64_t(n);
            const uint64_t h = hash_at(start, n);
            auto it = map_[mi].find(h);
            if (it != map_[mi].end()) {
                Entry& e = it->second;
                if (e.pos1 == start) {
                    e.pos1 = e.pos2;
                    e.pos2 = UINT64_MAX;
                }
            }
        }
        (void)popped;
        --total_;
    }

    // Propose up to max_n continuation tokens following the current history
    // suffix. Longest matching order (8, 4, 2) wins; at a given order the
    // most recent valid occurrence is used first, then the second most recent
    // if the first produces no continuation tokens. Returns the number of
    // tokens written to `out`. last_order() reports the matched order (0 when
    // no proposal); last_match_len() reports the exact contiguous match length
    // ending at the current suffix (hashed order extended backwards token by
    // token, capped at kMaxMatchLen); last_src_pos() is the absolute history
    // position where the match started (UINT64_MAX when none).
    int propose(int max_n, uint32_t* out) {
        last_order_ = 0;
        last_match_len_ = 0;
        last_src_pos_ = UINT64_MAX;
        if (max_n <= 0 || out == nullptr || total_ < 2) return 0;
        const int max_cap = std::min(max_n, kMaxDraft);
        for (int mi = 0; mi < kOrders; ++mi) {
            const int n = kOrderN[mi];
            if (total_ < uint64_t(n) + 1) continue;
            const uint64_t suf = total_ - uint64_t(n);
            const uint64_t h = hash_at(suf, n);
            auto it = map_[mi].find(h);
            if (it == map_[mi].end()) continue;
            const uint64_t cand[2] = {it->second.pos1, it->second.pos2};
            for (int ci = 0; ci < 2; ++ci) {
                const uint64_t p = cand[ci];
                if (p == UINT64_MAX || p >= suf) continue;
                if (!valid_source(p, suf)) continue;
                if (!eq_at(p, suf, n)) continue;
                int cnt = 0;
                for (int i = 0; i < max_cap; ++i) {
                    const uint64_t idx = p + uint64_t(n) + uint64_t(i);
                    if (idx >= total_) break;
                    // Do not propose tokens that would overlap the current
                    // suffix window itself when the candidate lies close.
                    out[cnt++] = ring_at(idx);
                }
                if (cnt > 0) {
                    last_order_ = n;
                    last_match_len_ = n + match_len_back(p, suf, n);
                    last_src_pos_ = p;
                    return cnt;
                }
            }
        }
        return 0;
    }

    // Convenience overload returning a vector.
    int propose(int max_n, std::vector<uint32_t>& out) {
        out.clear();
        if (max_n <= 0) return 0;
        out.resize(size_t(std::min(max_n, kMaxDraft)));
        const int n = propose(max_n, out.data());
        out.resize(size_t(n));
        return n;
    }

    int size() const { return int(total_ > uint64_t(kCapacity) ? uint64_t(kCapacity) : total_); }
    uint64_t total_appended() const { return total_; }
    bool empty() const { return total_ == 0; }
    int last_order() const { return last_order_; }
    int last_match_len() const { return last_match_len_; }
    uint64_t last_src_pos() const { return last_src_pos_; }

    // Last n tokens in chronological order (for tests / debugging).
    std::vector<uint32_t> tail(int n) const {
        std::vector<uint32_t> v;
        if (n <= 0 || total_ == 0) return v;
        const uint64_t cnt = std::min<uint64_t>(uint64_t(n), total_);
        v.reserve(size_t(cnt));
        for (uint64_t i = total_ - cnt; i < total_; ++i) v.push_back(ring_at(i));
        return v;
    }

    static constexpr int kMaxDraft = 15;
    // Cap for the exact contiguous match length measured by propose().
    static constexpr int kMaxMatchLen = 64;

private:
    uint32_t ring_at(uint64_t idx) const {
        return hist_[size_t(idx & uint64_t(kCapacityMask))];
    }

    // Exact contiguous match length before the hashed n-token match: compares
    // history[p-1-k] against history[suf-1-k] for k = 0,1,... until a mismatch
    // or the cap. Returns the number of additional matching tokens (0..cap).
    int match_len_back(uint64_t p, uint64_t suf, int n) const {
        int ext = 0;
        const int cap = kMaxMatchLen - n;
        while (ext < cap && p > uint64_t(ext) && suf > uint64_t(ext)) {
            if (ring_at(p - 1 - uint64_t(ext)) != ring_at(suf - 1 - uint64_t(ext))) break;
            ++ext;
        }
        return ext;
    }

    bool valid_source(uint64_t p, uint64_t suf) const {
        // Window limit measured from the current suffix end.
        if (window_ > 0 && (total_ - p) > uint64_t(window_)) return false;
        // Candidate continuation must fit before the current suffix start so
        // it describes already-seen history.
        return p < suf;
    }

    bool eq_at(uint64_t a, uint64_t b, int n) const {
        for (int i = 0; i < n; ++i) {
            if (ring_at(a + uint64_t(i)) != ring_at(b + uint64_t(i))) return false;
        }
        return true;
    }

    uint64_t hash_at(uint64_t start, int n) const {
        // FNV-1a 64 with a per-order salt (distinct hash spaces for 16/8/4/2).
        uint64_t h = 1469598103934665603ull ^ (uint64_t(n) * 1099511628211ull);
        for (int i = 0; i < n; ++i) {
            h ^= uint64_t(ring_at(start + uint64_t(i)));
            h *= 1099511628211ull;
        }
        return h;
    }

    std::vector<uint32_t> hist_;
    uint64_t total_ = 0;
    int window_ = kCapacity;
    std::unordered_map<uint64_t, Entry> map_[kOrders];
    int last_order_ = 0;
    int last_match_len_ = 0;
    uint64_t last_src_pos_ = UINT64_MAX;
};

// ---------------------------------------------------------------------------
// Adaptive speculative selector (DFlash-2 block-16 vs suffix vs hybrid)
// ---------------------------------------------------------------------------
enum class MgSpecMode : int {
    DFlash = 0,  // 15 draft tokens from the DFlash-2 16-column block
    Suffix = 1,  // suffix-only proposals (skips the DFlash draft pass)
    Hybrid = 2,  // DFlash block with high-order suffix slots overriding
};

struct MgSpecSelectorConfig {
    // Minimum suffix order considered "predictable repetition" (8-gram by
    // default, matching the 8/4/2 hash orders).
    int strong_order = 8;
    // M4: minimum exact contiguous suffix match length (token-for-token ending
    // at the current position, measured by MgSuffixDrafter::last_match_len())
    // required before suffix proposals may override a healthy DFlash-2 draft
    // (Suffix or Hybrid mode). M3 showed short 8-gram matches replacing
    // stronger DFlash slots; 12-token repeats keep the DFlash acceptance
    // profile intact while preserving exact-coverage gains on long repeats.
    int override_min_match_len = 12;
    // Minimum number of suffix proposals required to skip DFlash entirely.
    int min_suffix_only = 8;
    // Max number of leading draft slots that a strong suffix may override in
    // Hybrid mode.
    int max_hybrid_slots = 15;
    // EMA smoothing factor (0..1; larger reacts faster).
    double ema_alpha = 0.25;
    // Suffix-only requires suffix EMA to beat dflash EMA by this factor (or
    // DFlash to be unhealthy / absent). A fresh suffix predictor no longer
    // skips a healthy DFlash block until it has proven itself.
    double suffix_win_ratio = 1.0;
    double min_dflash_ema = 2.0;
    // Suppress low-order (n < strong_order) or short-match suffix proposals
    // when dflash EMA is healthy, matching the blueprint rule to avoid
    // poisoning DFlash's predecessor chain.
    double low_order_dflash_gate = 3.0;
};

class MgSpecSelector {
public:
    struct Decision {
        MgSpecMode mode = MgSpecMode::DFlash;
        int suffix_proposals = 0;
        int suffix_order = 0;
    };

    explicit MgSpecSelector(const MgSpecSelectorConfig& cfg = {}) : cfg_(cfg) {}

    void reset() {
        dflash_ema_ = 0.0;
        suffix_ema_ = 0.0;
        dflash_rounds_ = 0;
        suffix_rounds_ = 0;
    }

    // Record one verified round. `proposed` and `accepted` count draft tokens
    // (0..15). Suffix and DFlash EMAs are updated independently so turning one
    // off never perturbs the other's history.
    void note_round(MgSpecMode mode, int proposed, int accepted) {
        if (proposed <= 0) return;
        const double a = double(std::clamp(accepted, 0, proposed));
        const double alpha = std::clamp(cfg_.ema_alpha, 0.01, 1.0);
        if (mode == MgSpecMode::Suffix) {
            suffix_ema_ = suffix_rounds_ == 0 ? a : (1.0 - alpha) * suffix_ema_ + alpha * a;
            ++suffix_rounds_;
        } else {
            dflash_ema_ = dflash_rounds_ == 0 ? a : (1.0 - alpha) * dflash_ema_ + alpha * a;
            ++dflash_rounds_;
        }
    }

    double dflash_ema() const { return dflash_ema_; }
    double suffix_ema() const { return suffix_ema_; }
    int dflash_rounds() const { return dflash_rounds_; }
    int suffix_rounds() const { return suffix_rounds_; }

    // Ask the suffixed drafter for proposals and decide the round mode. The
    // caller owns the returned proposal buffer.
    Decision choose(MgSuffixDrafter& suffix, int max_drafts, uint32_t* out_proposals) {
        Decision d;
        const int want = std::min(max_drafts, MgSuffixDrafter::kMaxDraft);
        d.suffix_proposals = suffix.propose(want, out_proposals);
        d.suffix_order = suffix.last_order();

        const bool long_match =
            d.suffix_proposals > 0 &&
            suffix.last_match_len() >= cfg_.override_min_match_len;
        const bool strong = d.suffix_proposals > 0 &&
                            d.suffix_order >= cfg_.strong_order && long_match;
        const bool dflash_healthy =
            dflash_rounds_ > 0 && dflash_ema_ >= cfg_.min_dflash_ema;

        // 1. Skip DFlash entirely on strong, long suffix repetition when the
        // suffix predictor has proven at least as profitable as DFlash (or
        // when DFlash is absent/unhealthy). A fresh suffix predictor must not
        // skip a healthy DFlash block before it has proven itself.
        if (strong && d.suffix_proposals >= cfg_.min_suffix_only) {
            const bool suffix_better =
                !dflash_healthy ||
                (suffix_rounds_ > 0 &&
                 suffix_ema_ * cfg_.suffix_win_ratio >= dflash_ema_);
            if (suffix_better) {
                d.mode = MgSpecMode::Suffix;
                return d;
            }
        }

        // 2. Hybrid: keep the DFlash block but override its leading slots with
        // long, exact suffix proposals (never modifies output; target verifies
        // all). Short 8-gram repeats keep the DFlash draft untouched.
        if (strong && cfg_.max_hybrid_slots > 0) {
            d.mode = MgSpecMode::Hybrid;
            return d;
        }

        // 3. Low-order or short-match suffix proposals are gated off while
        // DFlash acceptance is healthy, matching the blueprint predecessor-
        // chain rule.
        if (dflash_healthy && dflash_ema_ >= cfg_.low_order_dflash_gate &&
            (d.suffix_order < cfg_.strong_order || !long_match)) {
            d.suffix_proposals = 0;
        }
        d.mode = MgSpecMode::DFlash;
        return d;
    }

    // Apply hybrid suffix overrides to the leading draft slots. Returns the
    // updated draft token count (kept fixed at n_draft; slots beyond the
    // suffix proposal count keep the DFlash token).
    static int apply_hybrid(uint32_t* draft16, int n_draft, const uint32_t* suffix_proposals,
                            int n_suffix, int max_slots) {
        if (draft16 == nullptr || suffix_proposals == nullptr) return n_draft;
        const int lim = std::min(std::min(n_draft, n_suffix), max_slots);
        for (int i = 0; i < lim; ++i) draft16[i] = suffix_proposals[i];
        return n_draft;
    }

    const MgSpecSelectorConfig& config() const { return cfg_; }

private:
    MgSpecSelectorConfig cfg_;
    double dflash_ema_ = 0.0;
    double suffix_ema_ = 0.0;
    int dflash_rounds_ = 0;
    int suffix_rounds_ = 0;
};

// ---------------------------------------------------------------------------
// Lossless speculative verification helpers
// ---------------------------------------------------------------------------
struct MgRejectResult {
    bool accepted = false;
    uint32_t token = 0;  // accepted draft token, or resampled residual token
    int source_slot = -1;  // draft position verified (0-based)
};

// Greedy (temperature 0) exact acceptance: a draft token is accepted iff it
// equals the target argmax for that column. Deterministic and lossless.
inline bool mg_greedy_accept(uint32_t target_argmax, uint32_t draft_token) {
    return target_argmax == draft_token;
}

// Sparse proposal distribution over the DFlash-2 selector's top-16 candidates
// (M8 Rank 2: stochastic drafting). Probabilities are normalized inside the
// rejection helper, so callers may pass either raw softmax values or exact
// normalized weights; duplicate token ids are merged by add().
struct MgSparseDraft {
    static constexpr int kMax = 64;  // M8: expanded stochastic candidate support
    int n = 0;
    uint32_t ids[kMax] = {};
    double probs[kMax] = {};

    void clear() { n = 0; }
    void set_one_hot(uint32_t tok) {
        n = 1;
        ids[0] = tok;
        probs[0] = 1.0;
    }
    void add(uint32_t tok, double p) {
        if (!(p > 0.0)) return;
        for (int i = 0; i < n; ++i) {
            if (ids[i] == tok) {
                probs[i] += p;
                return;
            }
        }
        if (n < kMax) {
            ids[n] = tok;
            probs[n] = p;
            ++n;
        }
    }
    double prob_of(uint32_t tok) const {
        double s = 0.0;
        for (int i = 0; i < n; ++i) {
            if (ids[i] == tok) s += probs[i];
        }
        return s;
    }
    double sum() const {
        double s = 0.0;
        for (int i = 0; i < n; ++i) s += probs[i];
        return s;
    }
};

// Exact lossless speculative rejection with a sparse proposal q. Target
// distribution p is given by its (normalized or unnormalized) sparse support
// ids/probs (e.g. the top-k + top-p support actually sampled); q is the
// proposal distribution (DFlash-2 top-16 or one-hot for suffix/hybrid
// overrides). Accepts draft_token with probability min(1, p(d)/q(d)); on
// rejection samples the exact normalized residual max(0, p - q) over p's
// support (q contributes 0 outside its support, so the residual there is p).
// Deterministic given the two uniforms; preserves the target distribution
// exactly for any proposal q with full support on the sampled draft token.
inline MgRejectResult mg_reject_sample_sparse(const uint32_t* p_ids, const double* p_probs,
                                              int p_n, const MgSparseDraft& q,
                                              uint32_t draft_token, double u_accept,
                                              double u_sample) {
    MgRejectResult r;
    if (p_ids == nullptr || p_probs == nullptr || p_n <= 0 || q.n <= 0) return r;
    double sp = 0.0;
    for (int i = 0; i < p_n; ++i) {
        const double pi = std::max(0.0, p_probs[i]);
        sp += pi;
    }
    const double sq = q.sum();
    if (!(sp > 0.0) || !(sq > 0.0)) return r;
    double p_d = 0.0;
    for (int i = 0; i < p_n; ++i) {
        if (p_ids[i] == draft_token) p_d += std::max(0.0, p_probs[i]);
    }
    p_d /= sp;
    const double q_d = q.prob_of(draft_token) / sq;
    r.source_slot = int(draft_token);
    if (q_d > 0.0 && u_accept <= std::min(1.0, p_d / q_d)) {
        r.accepted = true;
        r.token = draft_token;
        return r;
    }
    // Residual r(v) = max(0, p(v) - q(v)) restricted to p's support.
    double sr = 0.0;
    for (int i = 0; i < p_n; ++i) {
        const double pi = std::max(0.0, p_probs[i]) / sp;
        const double qi = q.prob_of(p_ids[i]) / sq;
        sr += std::max(0.0, pi - qi);
    }
    const double u = std::clamp(u_sample, 0.0, 1.0);
    if (sr > 0.0) {
        const double target = u * sr;
        double acc = 0.0;
        int last_pos = -1;
        for (int i = 0; i < p_n; ++i) {
            const double pi = std::max(0.0, p_probs[i]) / sp;
            const double qi = q.prob_of(p_ids[i]) / sq;
            const double rv = std::max(0.0, pi - qi);
            if (!(rv > 0.0)) continue;
            last_pos = i;
            acc += rv;
            if (target <= acc) {
                r.token = p_ids[i];
                r.accepted = false;
                return r;
            }
        }
        if (last_pos >= 0) {
            r.token = p_ids[last_pos];
            r.accepted = false;
            return r;
        }
    }
    // Degenerate fallback (p == q numerically): sample directly from p.
    const double target = u * sp;
    double acc = 0.0;
    for (int i = 0; i < p_n; ++i) {
        acc += std::max(0.0, p_probs[i]);
        if (target <= acc || i + 1 == p_n) {
            r.token = p_ids[i];
            r.accepted = false;
            return r;
        }
    }
    r.token = draft_token;
    r.accepted = false;
    return r;
}

// Sampled (temperature > 0) exact rejection sampling against target
// probabilities p[0..V) and draft probabilities q[0..V) (both unnormalized or
// normalized; they are normalized internally). `u_accept` decides acceptance:
// accept draft token x iff u_accept <= min(1, p(x)/q(x)); otherwise sample from
// the normalized residual distribution max(0, p - q) using `u_sample`.
// Deterministic given the uniforms; exact for speculative decoding.
inline MgRejectResult mg_reject_sample(const float* p, const float* q, int V,
                                       uint32_t draft_token, double u_accept,
                                       double u_sample) {
    MgRejectResult r;
    if (p == nullptr || q == nullptr || V <= 0) return r;
    double sp = 0.0, sq = 0.0;
    for (int i = 0; i < V; ++i) {
        const double pi = std::max(0.0, double(p[i]));
        const double qi = std::max(0.0, double(q[i]));
        sp += pi;
        sq += qi;
    }
    if (sp <= 0.0 || sq <= 0.0) return r;
    if (draft_token >= uint32_t(V)) return r;
    const double px = std::max(0.0, double(p[draft_token])) / sp;
    const double qx = std::max(0.0, double(q[draft_token])) / sq;
    r.source_slot = int(draft_token);
    if (qx > 0.0 && u_accept <= std::min(1.0, px / qx)) {
        r.accepted = true;
        r.token = draft_token;
        return r;
    }
    // Residual distribution r(i) = max(0, p_i - q_i), normalized.
    double sr = 0.0;
    for (int i = 0; i < V; ++i) {
        const double pi = std::max(0.0, double(p[i])) / sp;
        const double qi = std::max(0.0, double(q[i])) / sq;
        sr += std::max(0.0, pi - qi);
    }
    if (sr <= 0.0) {
        // Degenerate fallback: keep draft token (target agrees with draft).
        r.accepted = true;
        r.token = draft_token;
        return r;
    }
    const double target = std::clamp(u_sample, 0.0, 1.0) * sr;
    double acc = 0.0;
    for (int i = 0; i < V; ++i) {
        const double pi = std::max(0.0, double(p[i])) / sp;
        const double qi = std::max(0.0, double(q[i])) / sq;
        const double ri = std::max(0.0, pi - qi);
        acc += ri;
        if (target <= acc || i == V - 1) {
            r.token = uint32_t(i);
            r.accepted = false;
            return r;
        }
    }
    r.token = draft_token;
    r.accepted = false;
    return r;
}

}  // namespace mg
