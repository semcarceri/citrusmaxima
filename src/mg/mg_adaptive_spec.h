#pragma once
// Milestone 6 — Golden Pack Rank 4: confidence-gated dynamic verify length
// T in [4..16] (namespace mg::spec, header-only, NVCC-free, C++17).
//
// Problem (HY41_M5_REVIEW_AND_128K_ANALYSIS.md §3.3.3):
//   MgSpecRunner::run() always drafts n_draft = min(15, draft_cap) -> T = 16
//   regardless of the observed per-position acceptance.  At 128K the measured
//   acceptance is ~0.16 per position (mean accepted length 3.355), so draft
//   positions beyond ~6..8 contribute <0.01 expected tokens per round while
//   every extra verified token costs global attention time (attn_global grows
//   ~2.2 ms/token at 128K) and lm_head/epilogue work.
//
// Solution: a training-free controller that tracks, per draft position i, the
//   survival probability S[i] = P(>= i+1 drafts accepted in a round).
//   Every proposed round yields a directly observable Bernoulli sample
//   obs[i] = (accepted > i) for each proposed position i < proposed (if the
//   accepted prefix stops before i, S[i] did NOT occur this round).  It is
//   updated with an asymmetric EWMA (fast up on recovery, moderate down on
//   collapse) and an exact steady-state de-bias:
//       E' = E + a*(obs - E),   a = (obs > E) ? alpha_up : alpha_down
//   The binary EWMA has steady state E* = a_up*p / (a_d + (a_u - a_d)*p), so
//   the unbiased survival estimate is p = a_d*E / (a_u + (a_d - a_u)*E).
//   Decision: n_draft = min{ n >= 1 : S[n] < eps }, clamped to
//   [min_draft, max_draft].  For flat acceptance S[i] = p^(i+1) this is
//   exactly the classic cutoff
//       n_draft = clamp(ceil(log(eps) / log(p)), min_draft, max_draft),
//       T = n_draft + 1 in [4..16],
//   so eps = 0.01 bounds the expected token loss at ~eps.
//   (M6 note: estimating the survival probability directly is essential on
//   real front-loaded acceptance curves — e.g. 128K/256K where the first 2-3
//   drafts are almost always accepted and the tail almost never — because a
//   per-position conditional hazard beyond the observed failure point is
//   never sampled in a 256-token generation.  The direct survival sample is
//   observed for every proposed position.)
//
// Recovery / confidence gating:
//   * all-proposed-accepted rounds apply one optimism step to the first
//     unproposed position so the controller keeps climbing after a regime
//     improvement;
//   * an optional per-round selector confidence margin (top-1 vs top-2 exact
//     unary logit margin from the DFlash selector, or an AdaEDL-style entropy
//     proxy exposed as a normalized certainty) gates two things:
//       - low margin clamps n_draft <= low_conf_cap (avoid wasting verify
//         slots on rounds the drafter is not confident about);
//       - high margin allows a periodic full-length probe (T = 16) that
//         re-measures the whole survival curve so high-acceptance code/prose
//         regimes recover to T = 16 in a few rounds.
//   * every emitted token is still target-verified: the controller only
//     chooses *how many* drafts to propose and never changes verification
//     math, so quality is unchanged by construction.
//
// Wiring (see M6_GOLDEN_PACK_PREP_REPORT.md for exact lines):
//   MgSpecRunner owns one MgAdaptiveVerifyController; per round call
//   ctrl.update(n_draft_proposed, accepted, have_margin, margin) after the
//   acceptance loop, and replace `draft_cap` by `ctrl.n_draft(draft_cap)`.

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace mg {
namespace spec {

struct MgAdaptiveSpecConfig {
    // Tail probability cutoff eps: draft position n-1 while S[n-1] >= eps.
    double eps = 0.01;
    // n_draft bounds (T = n_draft + 1 -> T in [min_draft+1, max_draft+1]).
    int min_draft = 3;   // T >= 4
    int max_draft = 15;  // T <= 16
    // Asymmetric EWMA step sizes for per-position survival S[i].
    double alpha_up = 0.60;
    double alpha_down = 0.35;
    // Initial optimistic per-position acceptance prior: S_init[i] = prior^i+1.
    double prior_q = 0.60;
    // Rounds at full length before the EWMA is trusted.
    int warmup_rounds = 1;
    // Periodic full-length probe (when margin is not low) every N rounds.
    int probe_every = 12;
    // Confidence margin thresholds (raw top1-top2 unary logit margin).
    double margin_hi = 1.10;
    double margin_lo = 0.35;
    // n_draft cap applied when the smoothed margin is below margin_lo.
    int low_conf_cap = 7;  // T <= 8
    // EWMA coefficient for the smoothed confidence margin.
    double margin_alpha = 0.35;
    // Pull rate of a not-reached position's q toward the preceding position.
    double alpha_nr = 0.06;

    // Clamp config into valid ranges; returns true if anything was repaired.
    bool sanitize() {
        bool changed = false;
        auto fix = [&](double& v, double lo, double hi) {
            if (!(v >= lo)) { v = lo; changed = true; }
            if (v > hi) { v = hi; changed = true; }
        };
        fix(eps, 1e-6, 0.25);
        fix(alpha_up, 0.02, 1.0);
        fix(alpha_down, 0.02, 1.0);
        fix(prior_q, 0.01, 0.99);
        fix(margin_hi, 0.0, 1e6);
        fix(margin_lo, 0.0, 1e6);
        fix(margin_alpha, 0.01, 1.0);
        fix(alpha_nr, 0.0, 1.0);
        if (min_draft < 1) { min_draft = 1; changed = true; }
        if (max_draft > 15) { max_draft = 15; changed = true; }
        if (max_draft < 1) { max_draft = 1; changed = true; }
        if (min_draft > max_draft) { min_draft = max_draft; changed = true; }
        if (warmup_rounds < 0) { warmup_rounds = 0; changed = true; }
        if (probe_every < 0) { probe_every = 0; changed = true; }
        if (low_conf_cap < 1) { low_conf_cap = 1; changed = true; }
        if (low_conf_cap > max_draft) { low_conf_cap = max_draft; changed = true; }
        return changed;
    }
};

// Normalized helper: top1 - top2 margin (>= 0) of one selector column's
// exact unary logits (order agnostic).
inline double top1_top2_margin(const float* vals, int n) {
    if (vals == nullptr || n <= 0) return 0.0;
    double v1 = -1e300, v2 = -1e300;
    for (int i = 0; i < n; ++i) {
        const double v = double(vals[i]);
        if (v > v1) {
            v2 = v1;
            v1 = v;
        } else if (v > v2) {
            v2 = v;
        }
    }
    if (v2 <= -1e299) return 0.0;
    const double m = v1 - v2;
    return (m > 0.0) ? m : 0.0;
}

// Mean top1-top2 margin across `ncols` columns each holding `n` values
// (column-major layout: column c at vals + c*n).
inline double selector_mean_margin(const float* vals_col_major, int ncols, int n) {
    if (vals_col_major == nullptr || ncols <= 0 || n <= 0) return 0.0;
    double acc = 0.0;
    for (int c = 0; c < ncols; ++c)
        acc += top1_top2_margin(vals_col_major + size_t(c) * size_t(n), n);
    return acc / double(ncols);
}

// AdaEDL-style certainty in [0,1]: 1 - normalized entropy of the softmax over
// the candidate unary values.  Optional alternative confidence signal.
inline double selector_mean_certainty(const float* vals_col_major, int ncols, int n) {
    if (vals_col_major == nullptr || ncols <= 0 || n <= 0) return 0.5;
    double acc = 0.0;
    for (int c = 0; c < ncols; ++c) {
        const float* v = vals_col_major + size_t(c) * size_t(n);
        double mx = -1e300;
        for (int i = 0; i < n; ++i) mx = std::max(mx, double(v[i]));
        double sum = 0.0;
        for (int i = 0; i < n; ++i) sum += std::exp(double(v[i]) - mx);
        double H = 0.0;
        if (sum > 0.0) {
            for (int i = 0; i < n; ++i) {
                const double p = std::exp(double(v[i]) - mx) / sum;
                if (p > 0.0) H -= p * std::log(p);
            }
        }
        const double Hmax = (n > 1) ? std::log(double(n)) : 1.0;
        const double cert = (Hmax > 0.0) ? (1.0 - H / Hmax) : 1.0;
        acc += std::min(1.0, std::max(0.0, cert));
    }
    return acc / double(ncols);
}

class MgAdaptiveVerifyController {
public:
    static constexpr int kMaxDraft = 15;
    static constexpr int kMaxT = 16;

    explicit MgAdaptiveVerifyController(const MgAdaptiveSpecConfig& cfg = {}) {
        cfg_ = cfg;
        cfg_.sanitize();
        reset();
    }

    const MgAdaptiveSpecConfig& config() const { return cfg_; }

    void set_config(const MgAdaptiveSpecConfig& cfg) {
        cfg_ = cfg;
        cfg_.sanitize();
        rounds_ = 0;
        since_probe_ = 0;
        init_prior();
    }

    void reset() {
        init_prior();
        p_ewma_ = cfg_.prior_q;
        margin_ewma_ = -1.0;
        have_margin_ = false;
        rounds_ = 0;
        since_probe_ = 0;
        total_proposed_ = 0;
        total_accepted_ = 0;
        last_n_draft_ = cfg_.max_draft;
        last_probe_ = false;
    }

    // Number of draft tokens to propose this round, clamped to `max_allowed`
    // (remaining token budget / room / caller cap).  Returns 0 for <= 0.
    int n_draft(int max_allowed) const {
        if (max_allowed <= 0) return 0;
        const int cap = std::min(cfg_.max_draft, max_allowed);
        if (rounds_ < uint64_t(cfg_.warmup_rounds)) return cap;
        if (cfg_.probe_every > 0 && since_probe_ >= cfg_.probe_every &&
            margin_ok_for_probe()) {
            return cap;
        }
        int n = base_n_draft();
        if (have_margin_ && margin_ewma_ < cfg_.margin_lo)
            n = std::min(n, cfg_.low_conf_cap);
        n = std::max(cfg_.min_draft, std::min(n, cfg_.max_draft));
        return std::min(n, max_allowed);
    }

    // n_draft implied by the current survival curve (no budget clamp, no
    // probe, no low-confidence cap).  Exposed for tests/telemetry.
    int base_n_draft() const {
        for (int i = 0; i < cfg_.max_draft; ++i) {
            if (q_est(i) < cfg_.eps) return std::max(1, i + 1);
        }
        return cfg_.max_draft;
    }

    // De-biased survival estimate q[i] = P(accepted > i) = S_{i+1}.
    double q_ewma(int i) const {
        if (i < 0 || i >= kMaxDraft) return 0.0;
        const double e = e_[i];
        const double au = cfg_.alpha_up, ad = cfg_.alpha_down;
        const double den = au + (ad - au) * e;
        if (!(den > 1e-12)) return 0.0;
        return std::min(1.0, std::max(0.0, ad * e / den));
    }

    // Unbiased survival estimate S[i] = P(>= i+1 drafts accepted in a round).
    double survival(int i) const {
        if (i < 0 || i >= kMaxDraft) return 0.0;
        return q_ewma(i);
    }

    // Scalar effective per-position acceptance (geometric mean of q over
    // max_draft positions).
    double p_eff() const {
        double ls = 0.0;
        for (int i = 0; i < cfg_.max_draft; ++i)
            ls += std::log(std::max(1e-6, q_ewma(i)));
        return std::exp(ls / double(std::max(1, cfg_.max_draft)));
    }

    // Observe the outcome of a verified round.
    //   proposed: number of draft positions proposed (0..15)
    //   accepted: number of drafts accepted (0..proposed)
    //   have_margin / margin: optional selector confidence for this round.
    void update(int proposed, int accepted, bool have_margin = false,
                double margin = 0.0) {
        proposed = std::min(cfg_.max_draft, std::max(0, proposed));
        accepted = std::min(proposed, std::max(0, accepted));
        if (proposed <= 0) return;

        for (int i = 0; i < kMaxDraft; ++i) {
            if (i < proposed) {
                // Direct survival sample: this round's accepted prefix reached
                // position i (accepted > i) or stopped at/before it.
                const double obs = (i < accepted) ? 1.0 : 0.0;
                const double alpha = (obs > e_[i]) ? cfg_.alpha_up : cfg_.alpha_down;
                e_[i] += alpha * (obs - e_[i]);
                ++tries_[i];
                if (i < accepted) ++hits_[i];
            } else {
                // Position beyond the proposed range: unobserved. Pull the
                // estimate toward the preceding survival level so truncated
                // tail values stay coherent (recovered by probes / optimism).
                const double qprev = (i == 0) ? q_est(0) : q_est(i - 1);
                const double qcur = q_est(i);
                const double qnew = qcur + cfg_.alpha_nr * (qprev - qcur);
                // Invert the asymmetric-EWMA map so e_ matches qnew.
                e_[i] = inv_map(qnew);
            }
            e_[i] = std::min(0.999999, std::max(1e-6, e_[i]));
        }
        // All proposed drafts accepted: optimism step on the first unproposed
        // position so the controller keeps climbing after a regime improvement.
        if (accepted == proposed && proposed < cfg_.max_draft) {
            const int i = proposed;
            const double obs = 1.0;
            e_[i] += cfg_.alpha_up * (obs - e_[i]);
            e_[i] = std::min(0.999999, std::max(1e-6, e_[i]));
        }
        // Scalar acceptance telemetry EWMA.
        const double p_hat = double(accepted) / double(proposed);
        const double a_s = (p_hat > p_ewma_) ? cfg_.alpha_up : cfg_.alpha_down;
        p_ewma_ += a_s * (p_hat - p_ewma_);
        total_proposed_ += uint64_t(proposed);
        total_accepted_ += uint64_t(accepted);

        if (have_margin) {
            if (!have_margin_ || margin_ewma_ < 0.0) {
                margin_ewma_ = margin;
            } else {
                margin_ewma_ += cfg_.margin_alpha * (margin - margin_ewma_);
            }
            have_margin_ = true;
        }
        const int base = base_n_draft();
        const int chosen = std::max(cfg_.min_draft, std::min(base, cfg_.max_draft));
        const bool was_probe =
            (cfg_.probe_every > 0 && since_probe_ >= cfg_.probe_every &&
             margin_ok_for_probe() && chosen < cfg_.max_draft);
        last_n_draft_ = proposed;
        last_probe_ = was_probe;
        if (was_probe)
            since_probe_ = 0;
        else
            ++since_probe_;
        ++rounds_;
    }

    // Introspection (telemetry / tests).
    uint64_t rounds() const { return rounds_; }
    int last_n_draft() const { return last_n_draft_; }
    bool last_was_probe() const { return last_probe_; }
    double p_ewma() const {
        const double e = p_ewma_;
        const double au = cfg_.alpha_up, ad = cfg_.alpha_down;
        const double den = au + (ad - au) * e;
        if (!(den > 1e-12)) return 0.0;
        return std::min(1.0, std::max(0.0, ad * e / den));
    }
    double margin_ewma() const { return have_margin_ ? margin_ewma_ : -1.0; }
    bool have_margin() const { return have_margin_; }
    uint64_t total_proposed() const { return total_proposed_; }
    uint64_t total_accepted() const { return total_accepted_; }
    uint32_t position_tries(int i) const {
        return (i >= 0 && i < kMaxDraft) ? tries_[i] : 0;
    }
    uint32_t position_hits(int i) const {
        return (i >= 0 && i < kMaxDraft) ? hits_[i] : 0;
    }

private:
    // Forward map q -> asymmetric-EWMA steady state e (used to seed/convert).
    double inv_map(double q) const {
        const double au = cfg_.alpha_up, ad = cfg_.alpha_down;
        const double qc = std::min(0.995, std::max(0.005, q));
        return std::min(0.999, std::max(0.001, (au * qc) / (ad + (au - ad) * qc)));
    }
    double q_est(int i) const { return q_ewma(i); }
    void init_prior() {
        for (int i = 0; i < kMaxDraft; ++i) {
            e_[i] = inv_map(cfg_.prior_q);
            tries_[i] = 0;
            hits_[i] = 0;
        }
    }
    bool margin_ok_for_probe() const {
        if (!have_margin_ || margin_ewma_ < 0.0) return true;
        return margin_ewma_ >= cfg_.margin_lo;
    }

    MgAdaptiveSpecConfig cfg_{};
    double e_[kMaxDraft] = {};
    uint32_t tries_[kMaxDraft] = {};
    uint32_t hits_[kMaxDraft] = {};
    double p_ewma_ = 0.0;
    double margin_ewma_ = -1.0;
    bool have_margin_ = false;
    uint64_t rounds_ = 0;
    int since_probe_ = 0;
    uint64_t total_proposed_ = 0;
    uint64_t total_accepted_ = 0;
    int last_n_draft_ = 0;
    bool last_probe_ = false;
};

}  // namespace spec
}  // namespace mg
