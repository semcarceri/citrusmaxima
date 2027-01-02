#pragma once
// Clean-room Muse Glimmer 1.5 30B speculative decode loop (M3).
//
// Wires the 52-layer target engine (MgGpu) with the optional DFlash-2 block-16
// drafter (MgDFlashEngine), the host suffix drafter (MgSuffixDrafter) and the
// adaptive selector (MgSpecSelector):
//   * target hidden taps for layers [1,13,25,37,49] are committed to the
//     DFlash-2 context ring (last <=2048 prompt positions up front, then one
//     row batch per verified round),
//   * DFlash drafts 15 tokens from a 16-column block anchored on the last
//     verified token; suffix proposals can replace it (Suffix mode) or
//     override leading slots (Hybrid mode); target verifies every proposal,
//   * greedy (temperature 0) acceptance is exact argmax equality, sampled
//     (temperature > 0) acceptance is exact lossless rejection sampling with
//     the deterministic drafter treated as a one-hot proposal distribution,
//   * target KV is rolled back to the accepted prefix via MgGpu::rollback_to
//     (restoring SWA ring slots overwritten by the verify batch),
//   * all proposals are target-verified: drafter approximations never change
//     the output distribution.
//
// Zero CUDA kernels live here; this header is C++20 and uses the existing
// MgGpu/MgDFlashEngine APIs.

#include "mg/mg_adaptive_spec.h"
#include "mg/mg_config.h"
#include "mg/mg_dflash.h"
#include "mg/mg_gpu.h"
#include "mg/mg_suffix.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace mg {

struct MgSpecParams {
    int max_tokens = 256;
    double temperature = 0.0;
    double top_p = 1.0;
    int top_k = 0;
    int64_t seed = -1;
    bool ignore_eos = false;
    std::vector<uint32_t> stop_ids;
};

struct MgSpecGenResult {
    bool cancelled = false;
    bool stopped_eos = false;
    bool hit_length = false;
    bool stop_hit = false;
    int emitted = 0;
    int stop_token = -1;
    double prefill_s = 0.0;
    double ttft_s = 0.0;
    double decode_s = 0.0;
    double decode_tok_s = 0.0;
    double spec_setup_ms = 0.0;  // DFlash context reset + initial tap commit
    // Speculative telemetry.
    bool spec_active = false;
    uint64_t rounds = 0;
    uint64_t dflash_rounds = 0;
    uint64_t suffix_rounds = 0;
    uint64_t hybrid_rounds = 0;
    uint64_t proposed_drafts = 0;
    uint64_t accepted_drafts = 0;
    uint64_t verify_tokens = 0;
    uint64_t verify_rounds = 0;  // rounds that ran a verify_step batch (T >= 4)
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    double commit_ms = 0.0;
    // M8 Rank 1 prefix-reuse telemetry.
    int cached_tokens = 0;
    double prefix_hit_pct = 0.0;
    std::string prefill_mode = "cold";
    double prefill_tok_s = 0.0;            // freshly prefilled tokens / prefill_s
    double effective_prefill_tok_s = 0.0;  // full prompt tokens / prefill_s
    uint64_t pos_attempts[16] = {};
    uint64_t pos_accepts[16] = {};
    double acceptance() const {
        return proposed_drafts > 0
                   ? double(accepted_drafts) / double(proposed_drafts)
                   : 0.0;
    }
    double mean_accepted_len() const {
        return rounds > 0 ? double(accepted_drafts + rounds) / double(rounds) : 0.0;
    }
};

// Live progress published to the server on every prefill chunk, every
// speculative round, and on prefill completion (lock-free / no GPU work).
struct MgSpecLiveProgress {
    int prefill_done = 0;       // cumulative KV position covered (start + processed)
    int prefill_total = 0;      // full prompt token count P
    int prefill_processed = 0;  // newly prefilled tokens in this request
    int cached_tokens = 0;      // prefix tokens reused from KV / host snapshot
    double prefill_elapsed_s = 0.0;
    bool prefill_complete = false;
    int emitted = 0;
    uint64_t rounds = 0;
    uint64_t proposed = 0;
    uint64_t accepted = 0;
};
using MgSpecLiveProgressFn = std::function<void(const MgSpecLiveProgress&)>;

// M8 Rank 1/5: host-side zero-extra-VRAM incremental prefix state.
// Maintained by the server across requests (or by CLI selftests). Holds the
// exact token sequence currently live in GPU KV, a host-RAM anchor snapshot of
// the SWA ring + DFlash context rings taken at the end of each prompt prefill
// (before generation), and the persistent suffix-drafter token history. All
// buffers are host RAM; no extra VRAM is allocated.
struct MgSpecPrefixCache {
    std::vector<uint32_t> kv_tokens;
    int kv_pos = 0;
    bool kv_valid = false;
    bool dflash_ctx_valid = false;

    std::vector<uint32_t> anchor_tokens;
    int anchor_pos = 0;
    bool anchor_valid = false;
    // Pinned host snapshot buffers (zero VRAM; enabled for fast PCIe copy).
    uint16_t* swa_snapshot = nullptr;
    size_t swa_snapshot_elems = 0;
    uint16_t* dflash_snapshot = nullptr;
    size_t dflash_snapshot_elems = 0;
    bool dflash_snapshot_valid = false;

    std::vector<uint32_t> suffix_tokens;
    uint64_t turns_warm = 0;
    uint64_t turns_partial = 0;
    uint64_t turns_cold = 0;
    uint64_t suffix_prefix_hits = 0;
    uint64_t suffix_rebuilds = 0;

    MgSpecPrefixCache() = default;
    MgSpecPrefixCache(const MgSpecPrefixCache&) = delete;
    MgSpecPrefixCache& operator=(const MgSpecPrefixCache&) = delete;
    ~MgSpecPrefixCache() {
        if (swa_snapshot) cudaFreeHost(swa_snapshot);
        if (dflash_snapshot) cudaFreeHost(dflash_snapshot);
    }
    bool ensure_snapshot_buffers(size_t swa_elems, size_t dflash_elems) {
        if (swa_elems > 0 && swa_snapshot_elems < swa_elems) {
            if (swa_snapshot) {
                cudaFreeHost(swa_snapshot);
                swa_snapshot = nullptr;
                swa_snapshot_elems = 0;
            }
            void* p = nullptr;
            if (cudaHostAlloc(&p, swa_elems * sizeof(uint16_t), cudaHostAllocDefault) !=
                cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            swa_snapshot = static_cast<uint16_t*>(p);
            swa_snapshot_elems = swa_elems;
        }
        if (dflash_elems > 0 && dflash_snapshot_elems < dflash_elems) {
            if (dflash_snapshot) {
                cudaFreeHost(dflash_snapshot);
                dflash_snapshot = nullptr;
                dflash_snapshot_elems = 0;
            }
            void* p = nullptr;
            if (cudaHostAlloc(&p, dflash_elems * sizeof(uint16_t), cudaHostAllocDefault) !=
                cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            dflash_snapshot = static_cast<uint16_t*>(p);
            dflash_snapshot_elems = dflash_elems;
        }
        return true;
    }

    void invalidate_kv() {
        kv_tokens.clear();
        kv_pos = 0;
        kv_valid = false;
        dflash_ctx_valid = false;
        anchor_tokens.clear();
        anchor_pos = 0;
        anchor_valid = false;
        dflash_snapshot_valid = false;
    }
    void invalidate_all() {
        invalidate_kv();
        suffix_tokens.clear();
    }
};

namespace spec_detail {

// Target distribution restricted to the top-k / top-p support, matching the
// server's sampling semantics (temperature, top-k then top-p, renormalized).
struct TopkDist {
    std::vector<uint32_t> ids;
    std::vector<double> probs;  // normalized, sum == 1

    double prob_of(uint32_t tok) const {
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] == tok) return probs[i];
        }
        return 0.0;
    }
    uint32_t sample(std::mt19937_64& rng) const {
        if (ids.empty()) return 0;
        std::uniform_real_distribution<double> u(0.0, 1.0);
        const double r = u(rng);
        double acc = 0.0;
        for (size_t i = 0; i < probs.size(); ++i) {
            acc += probs[i];
            if (r <= acc || i + 1 == probs.size()) return ids[i];
        }
        return ids.back();
    }
    uint32_t sample_residual(std::mt19937_64& rng, uint32_t exclude) const {
        double total = 0.0;
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] != exclude) total += probs[i];
        }
        if (!(total > 0.0)) return sample(rng);
        std::uniform_real_distribution<double> u(0.0, total);
        const double r = u(rng);
        double acc = 0.0;
        uint32_t last = ids.empty() ? 0 : ids[0];
        for (size_t i = 0; i < probs.size(); ++i) {
            if (ids[i] == exclude) continue;
            acc += probs[i];
            last = ids[i];
            if (r <= acc) return ids[i];
        }
        return last;
    }
};

inline TopkDist build_topk_dist(const float* logits, int V, double temperature, double top_p,
                                int top_k) {
    TopkDist d;
    if (logits == nullptr || V <= 0) return d;
    if (temperature <= 1e-6) {
        // Greedy: point mass at argmax.
        int best = 0;
        float bv = logits[0];
        for (int i = 1; i < V; ++i) {
            if (logits[i] > bv) {
                bv = logits[i];
                best = i;
            }
        }
        d.ids.push_back(uint32_t(best));
        d.probs.push_back(1.0);
        return d;
    }
    const int k = (top_k > 0) ? std::min(top_k, V) : V;
    std::vector<int> idx(static_cast<size_t>(V));
    for (int i = 0; i < V; ++i) idx[size_t(i)] = i;
    if (k < V) {
        std::nth_element(idx.begin(), idx.begin() + k, idx.end(),
                         [&](int a, int b) { return logits[a] > logits[b]; });
        idx.resize(static_cast<size_t>(k));
    }
    float mx = -1e38f;
    for (int id : idx) mx = std::max(mx, logits[id]);
    std::vector<double> p(idx.size());
    double sum = 0.0;
    for (size_t i = 0; i < idx.size(); ++i) {
        const double e =
            std::exp((double(logits[idx[i]]) - double(mx)) / temperature);
        p[i] = e;
        sum += e;
    }
    if (!(sum > 0.0)) {
        // Degenerate fallback: argmax.
        return build_topk_dist(logits, V, 0.0, top_p, top_k);
    }
    for (double& v : p) v /= sum;
    if (top_p > 0.0 && top_p < 1.0) {
        std::vector<size_t> order(idx.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(),
                  [&](size_t a, size_t b) { return p[a] > p[b]; });
        double acc = 0.0;
        size_t keep = 0;
        for (size_t oi : order) {
            acc += p[oi];
            ++keep;
            if (acc >= top_p) break;
        }
        keep = std::max<size_t>(1, keep);
        std::vector<int> idx2;
        std::vector<double> p2;
        idx2.reserve(keep);
        p2.reserve(keep);
        for (size_t j = 0; j < keep; ++j) {
            const size_t oi = order[j];
            idx2.push_back(idx[oi]);
            p2.push_back(p[oi]);
        }
        double s2 = 0.0;
        for (double v : p2) s2 += v;
        if (s2 > 0.0) {
            for (double& v : p2) v /= s2;
        }
        idx.swap(idx2);
        p.swap(p2);
    }
    // Sort descending by probability for deterministic residual walks.
    std::vector<size_t> order(idx.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(),
                     [&](size_t a, size_t b) { return p[a] > p[b]; });
    d.ids.reserve(idx.size());
    d.probs.reserve(p.size());
    for (size_t oi : order) {
        d.ids.push_back(uint32_t(idx[oi]));
        d.probs.push_back(p[oi]);
    }
    return d;
}

}  // namespace spec_detail

class MgSpecRunner {
public:
    static constexpr int kDraftMax = 15;

    MgSpecRunner(MgGpu& gpu, df::MgDFlashEngine* dflash, cudaStream_t dflash_stream,
                 MgSuffixDrafter* suffix, MgSpecSelector* selector)
        : gpu_(gpu),
          dflash_(dflash),
          dflash_stream_(dflash_stream),
          suffix_(suffix),
          selector_(selector) {}

    // M6 Rank 4: confidence-gated adaptive verify length T. Enabled by
    // default; --no-adaptive-t (citrus_mg / mg_server) restores the fixed
    // M5 T=16 behaviour for A/B. Every emitted token stays target-verified
    // (the controller only chooses how many drafts are proposed per round).
    void set_adaptive_verify(bool on, double eps = 0.01) {
        adaptive_ = on;
        spec::MgAdaptiveSpecConfig cfg;
        cfg.eps = eps;
        verify_ctrl_.set_config(cfg);
    }
    bool adaptive_verify() const { return adaptive_; }
    const spec::MgAdaptiveVerifyController& verify_controller() const {
        return verify_ctrl_;
    }

    // Pre-capture the T=16 verify graph and reset the drafter context. Safe to
    // call once after MgDFlashEngine::capture_graph() (no model state changes).
    // With adaptive T enabled, the remaining 5 bucket graphs ({4,6,8,10,12})
    // are also captured up front so no capture ever happens mid-generation.
    bool warmup(std::string& err) {
        if (!gpu_.prepare_verify(err)) return false;
        if (dflash_) {
            uint32_t dummy[16] = {0};
            int am[16] = {0};
            const int ts[6] = {16, 4, 6, 8, 10, 12};
            const int n_ts = adaptive_ ? 6 : 1;
            for (int i = 0; i < n_ts; ++i) {
                gpu_.reset_kv();
                if (!gpu_.verify_step(dummy, ts[i], nullptr, am, err)) return false;
            }
            gpu_.reset_kv();
            if (!dflash_->reset_context(dflash_stream_, err)) return false;
            if (cudaStreamSynchronize(dflash_stream_) != cudaSuccess) {
                err = "spec warmup: dflash stream sync failed";
                return false;
            }
        }
        return true;
    }

    // Run generation. on_token(tok) returns false to abort (stop/cancel);
    // returns the same vector of emitted tokens through the callback only.
    // Optional vision spans use absolute prompt token coordinates.
    bool run(const std::vector<uint32_t>& prompt, const MgSpecParams& params,
             const std::function<bool(uint32_t)>& on_token, MgSpecGenResult& res,
             std::string& err,
             const std::vector<MgVisionSpan>* spans = nullptr,
             const MgSpecLiveProgressFn& on_progress = {},
             MgSpecPrefixCache* cache = nullptr,
             std::vector<float>* init_logits_out = nullptr) {
        res = MgSpecGenResult{};
        if (prompt.empty()) {
            err = "empty prompt";
            return false;
        }
        const int max_ctx = gpu_.options().max_ctx;
        const int P = int(prompt.size());
        if (P >= max_ctx) {
            err = "prompt exceeds max_ctx";
            return false;
        }
        const int max_tokens = std::max(1, params.max_tokens);
        const bool greedy = params.temperature <= 1e-6;
        const bool has_dflash = dflash_ != nullptr;
        const bool has_vision = (spans != nullptr && !spans->empty());
        const bool cache_ok =
            cache != nullptr && !has_vision && gpu_.prefix_reuse_supported();
        res.spec_active = has_dflash || suffix_ != nullptr;
        if (cache_ok) {
            if (!cache->ensure_snapshot_buffers(gpu_.swa_cache_elems(),
                                                dflash_ ? dflash_->context_ring_elems() : 0)) {
                err = "prefix cache: pinned snapshot host allocation failed";
                return false;
            }
        }

        struct CacheInvalidGuard {
            MgSpecPrefixCache* c = nullptr;
            bool ok = false;
            ~CacheInvalidGuard() {
                if (!ok && c != nullptr) c->invalidate_kv();
            }
        } cache_guard{cache_ok ? cache : nullptr};

        if (cache != nullptr && !cache_ok) {
            // Vision embeddings (or an unsupported diagnostic prefill path) can
            // never be reconstructed from token ids alone: invalidate cached
            // KV/anchor state and run cold.
            cache->invalidate_kv();
        }
        if (suffix_) {
            if (cache != nullptr && !has_vision) {
                // M8 Rank 5: persist suffix ring across warm prefix turns when
                // the stored history is an exact prefix of the new prompt.
                const size_t m = std::min(cache->suffix_tokens.size(), prompt.size());
                size_t common = 0;
                while (common < m && cache->suffix_tokens[common] == prompt[common]) ++common;
                if (common == cache->suffix_tokens.size()) {
                    if (prompt.size() > common)
                        suffix_->append_tokens(prompt.data() + common,
                                               prompt.size() - common);
                    cache->suffix_tokens.insert(cache->suffix_tokens.end(),
                                                prompt.begin() + long(common), prompt.end());
                    ++cache->suffix_prefix_hits;
                } else {
                    suffix_->clear();
                    suffix_->append_tokens(prompt);
                    cache->suffix_tokens = prompt;
                    ++cache->suffix_rebuilds;
                }
            } else {
                suffix_->clear();
                suffix_->append_tokens(prompt);
                if (cache != nullptr) cache->suffix_tokens = prompt;
            }
        }
        if (selector_) selector_->reset();
        verify_ctrl_.reset();
        gate_rounds_ = 0;
        gate_acc_sum_ = 0.0;
        gate_nat_sum_ = 0;
        round_log_ = std::getenv("MG_SPEC_ROUND_LOG") != nullptr;

        const auto t0 = std::chrono::steady_clock::now();
        int start_pos = 0;
        int cached_tokens = 0;
        std::string prefill_mode = "cold";
        bool dflash_ctx_kept = false;
        if (cache_ok) {
            int L = 0;
            if (cache->kv_valid && !cache->kv_tokens.empty()) {
                const int limit = std::min(
                    {int(cache->kv_tokens.size()), cache->kv_pos, P - 1});
                while (L < limit && prompt[size_t(L)] == cache->kv_tokens[size_t(L)]) ++L;
            }
            static const bool kForceAnchor = []() {
                const char* e = std::getenv("MG_PREFIX_FORCE_ANCHOR");
                return e && std::atoi(e) != 0;
            }();
            if (!kForceAnchor && cache->kv_valid && cache->kv_pos > 0 &&
                L == cache->kv_pos && L > 0 && L < P &&
                (!has_dflash || cache->dflash_ctx_valid)) {
                // Fast Path A: exact continuation. Reuse target KV, DFlash
                // context and suffix ring as-is; prefill only prompt[L..P).
                start_pos = L;
                cached_tokens = L;
                prefill_mode = "warm";
                cache->kv_tokens.resize(size_t(start_pos));
                cache->kv_pos = start_pos;
                dflash_ctx_kept = true;
                gpu_.set_kv_position(start_pos);
            } else if (cache->anchor_valid && cache->anchor_pos > 0 &&
                       cache->anchor_pos < P && L >= cache->anchor_pos &&
                       int(cache->anchor_tokens.size()) == cache->anchor_pos &&
                       int(cache->kv_tokens.size()) >= cache->anchor_pos &&
                       cache->swa_snapshot != nullptr &&
                       cache->swa_snapshot_elems >= gpu_.swa_cache_elems() &&
                       (!has_dflash ||
                        (cache->dflash_snapshot_valid &&
                         cache->dflash_snapshot != nullptr &&
                         cache->dflash_snapshot_elems >=
                             dflash_->context_ring_elems()))) {
                // Fast Path B: reasoning-stripped / re-rendered history. Restore
                // the host-RAM anchor snapshot (SWA ring + DFlash rings) from
                // the end of the previous prompt prefill, then prefill from
                // anchor_pos through P (exact, zero extra VRAM).
                bool amatch = true;
                for (int i = 0; i < cache->anchor_pos; ++i) {
                    if (prompt[size_t(i)] != cache->anchor_tokens[size_t(i)]) {
                        amatch = false;
                        break;
                    }
                }
                if (amatch) {
                    if (!gpu_.restore_swa_cache(cache->swa_snapshot,
                                                cache->swa_snapshot_elems, err))
                        return false;
                    if (dflash_) {
                        if (!dflash_->restore_context(cache->dflash_snapshot,
                                                      cache->dflash_snapshot_elems,
                                                      dflash_stream_, err))
                            return false;
                    }
                    start_pos = cache->anchor_pos;
                    cached_tokens = start_pos;
                    prefill_mode = "partial_swa";
                    cache->kv_tokens.resize(size_t(start_pos));
                    cache->kv_pos = start_pos;
                    cache->kv_valid = true;
                    cache->dflash_ctx_valid = dflash_ != nullptr;
                    dflash_ctx_kept = true;
                    gpu_.set_kv_position(start_pos);
                }
            }
        }
        if (prefill_mode == "cold") {
            gpu_.reset_kv();
            if (dflash_) {
                if (!dflash_->reset_context(dflash_stream_, err)) return false;
            }
            dflash_ctx_kept = false;
        }
        if (cache_ok) {
            if (prefill_mode == "warm") ++cache->turns_warm;
            else if (prefill_mode == "partial_swa") ++cache->turns_partial;
            else ++cache->turns_cold;
        }

        const double setup_offset_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        auto prefill_progress = [&](const MgPrefillProgress& pp) {
            if (!on_progress) return;
            MgSpecLiveProgress p;
            p.prefill_done = start_pos + pp.done;
            p.prefill_total = P;
            p.prefill_processed = pp.done;
            p.cached_tokens = cached_tokens;
            p.prefill_elapsed_s = setup_offset_s + pp.elapsed_s;
            p.prefill_complete = false;
            p.emitted = res.emitted;
            p.rounds = res.rounds;
            p.proposed = res.proposed_drafts;
            p.accepted = res.accepted_drafts;
            on_progress(p);
        };
        int last_T = 0;
        const uint32_t* pptr = prompt.data() + start_pos;
        const int pcount = P - start_pos;
        const MgVisionSpan* sp_ptr =
            (start_pos == 0 && spans != nullptr) ? spans->data() : nullptr;
        const int sp_n = (start_pos == 0 && spans != nullptr) ? int(spans->size()) : 0;
        if (!mg_gpu_prefill_prompt(gpu_, pptr, pcount, sp_ptr, sp_n, last_T, err,
                                   prefill_progress))
            return false;
        if (cache_ok) {
            if (prefill_mode == "cold") {
                cache->kv_tokens.assign(prompt.begin(), prompt.end());
            } else {
                cache->kv_tokens.insert(cache->kv_tokens.end(),
                                        prompt.begin() + long(start_pos), prompt.end());
            }
            cache->kv_pos = P;
            cache->kv_valid = true;
        }
        if (!gpu_.compute_final_norm(last_T, true, false, err)) return false;
        std::vector<float> init_logits;
        int init_argmax = 0;
        const bool need_logits_for_sampling = !greedy || init_logits_out != nullptr;
        if (!gpu_.head_gemv_row(last_T - 1,
                               need_logits_for_sampling ? &init_logits : nullptr,
                               init_argmax, err)) {
            return false;
        }
        if (init_logits_out != nullptr) *init_logits_out = init_logits;
        double prefill_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        auto publish_live = [&]() {
            if (!on_progress) return;
            MgSpecLiveProgress p;
            p.prefill_done = P;
            p.prefill_total = P;
            p.prefill_processed = P - cached_tokens;
            p.cached_tokens = cached_tokens;
            p.prefill_elapsed_s = prefill_s;
            p.prefill_complete = true;
            p.emitted = res.emitted;
            p.rounds = res.rounds;
            p.proposed = res.proposed_drafts;
            p.accepted = res.accepted_drafts;
            on_progress(p);
        };
        publish_live();

        std::mt19937_64 rng;
        uint64_t draft_rng_state = 0;
        {
            uint64_t seed = params.seed >= 0 ? uint64_t(params.seed)
                                             : (uint64_t(std::chrono::high_resolution_clock::now()
                                                             .time_since_epoch()
                                                             .count()) |
                                                0x9E3779B97F4A7C15ull);
            rng.seed(seed);
            draft_rng_state = seed ^ 0xD1B54A32D192ED03ull;
            if (draft_rng_state == 0) draft_rng_state = 0x9E3779B97F4A7C15ull;
        }

        uint32_t tok0 = 0;
        if (greedy) {
            tok0 = uint32_t(init_argmax);
        } else {
            auto d = spec_detail::build_topk_dist(init_logits.data(), kVocab, params.temperature,
                                                  params.top_p, params.top_k);
            tok0 = d.sample(rng);
        }

        // Keeps the suffix drafter and the cached suffix-history mirror in sync.
        auto append_suffix = [&](uint32_t tok) {
            if (suffix_) suffix_->append(tok);
            if (cache != nullptr && suffix_ != nullptr)
                cache->suffix_tokens.push_back(tok);
        };

        // Emit helper mirrors the exact plain loop stop/length/cancel rules.
        // Returns 0=continue, 1=stop-eos, 2=cancelled, 3=hit-length.
        auto emit_one = [&](uint32_t tok) -> int {
            bool is_stop = false;
            if (!params.ignore_eos && (tok == kTokEos || tok == kTokEot)) is_stop = true;
            for (uint32_t sid : params.stop_ids) {
                if (tok == sid) is_stop = true;
            }
            if (is_stop) {
                res.stopped_eos = (tok == kTokEos || tok == kTokEot);
                res.stop_token = int(tok);
                res.hit_length = false;
                return 1;
            }
            if (!on_token(tok)) {
                res.cancelled = true;
                res.emitted++;
                append_suffix(tok);
                return 2;
            }
            res.emitted++;
            append_suffix(tok);
            if (res.emitted >= max_tokens) {
                res.hit_length = true;
                return 3;
            }
            return 0;
        };

        auto finalize_result = [&]() {
            res.prefill_s = prefill_s;
            res.ttft_s = prefill_s;
            res.cached_tokens = cached_tokens;
            res.prefix_hit_pct = P > 0 ? 100.0 * double(cached_tokens) / double(P) : 0.0;
            res.prefill_mode = prefill_mode;
            res.prefill_tok_s =
                prefill_s > 1e-9 ? double(P - cached_tokens) / prefill_s : 0.0;
            res.effective_prefill_tok_s =
                prefill_s > 1e-9 ? double(P) / prefill_s : 0.0;
        };

        // Prompt DFlash commit + host-RAM anchor snapshot (M8 Rank 1).
        // Cold commits the last min(P, 2048) prompt rows (M7 behaviour); warm
        // and partial_swa commit only the prefilled delta because the ring
        // already holds the exact earlier prefix.
        auto run_prompt_setup = [&]() -> bool {
            if (dflash_) {
                const auto tc0 = std::chrono::steady_clock::now();
                int cp0 = 0, ccnt = 0;
                if (prefill_mode == "cold") {
                    cp0 = std::max(0, P - MgGpu::kTapRingRows);
                    ccnt = P - cp0;
                } else {
                    cp0 = start_pos;
                    ccnt = P - start_pos;
                }
                if (ccnt > 0) {
                    if (!commit_ring_range(cp0, ccnt, err)) return false;
                }
                if (cudaStreamSynchronize(dflash_stream_) != cudaSuccess) {
                    err = "spec: dflash commit sync failed";
                    return false;
                }
                const double cms = std::chrono::duration<double, std::milli>(
                                       std::chrono::steady_clock::now() - tc0)
                                       .count();
                res.spec_setup_ms = cms;
                prefill_s += cms / 1000.0;
            }
            if (cache_ok) {
                const auto ts0 = std::chrono::steady_clock::now();
                if (!gpu_.snapshot_swa_cache(cache->swa_snapshot,
                                             cache->swa_snapshot_elems, err))
                    return false;
                if (dflash_) {
                    if (!dflash_->snapshot_context(cache->dflash_snapshot,
                                                   cache->dflash_snapshot_elems,
                                                   dflash_stream_, err))
                        return false;
                    cache->dflash_snapshot_valid = true;
                    cache->dflash_ctx_valid = true;
                } else {
                    cache->dflash_snapshot_valid = false;
                    cache->dflash_ctx_valid = false;
                }
                cache->anchor_tokens = prompt;
                cache->anchor_pos = P;
                cache->anchor_valid = true;
                const double sms = std::chrono::duration<double, std::milli>(
                                       std::chrono::steady_clock::now() - ts0)
                                       .count();
                res.spec_setup_ms += sms;
                prefill_s += sms / 1000.0;
            }
            return true;
        };

        // Emit the token predicted by the prompt head, then finish DFlash
        // prompt commit + anchor snapshot before any generation round mutates
        // the SWA ring / DFlash context.
        {
            const int st = emit_one(tok0);
            if (!run_prompt_setup()) return false;
            if (st != 0) {
                const double dec_s =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() -
                    prefill_s;
                finalize_result();
                res.decode_s = std::max(0.0, dec_s);
                res.decode_tok_s = res.decode_s > 1e-6
                                       ? double(res.emitted) / res.decode_s
                                       : 0.0;
                publish_live();
                cache_guard.ok = true;
                if (dflash_) cudaStreamSynchronize(dflash_stream_);
                return true;
            }
            publish_live();
        }

        const auto td0 = std::chrono::steady_clock::now();
        uint32_t anchor = tok0;
        int pos = P;  // target KV covers positions [0, pos)
        uint32_t suffix_props[kDraftMax] = {};
        uint32_t drafts[kDraftMax] = {};
        uint32_t vtok[16] = {};
        int argmax[16] = {};
        std::vector<float> verify_logits;

        while (res.emitted < max_tokens) {
            int n_draft = 0;
            MgSpecMode mode = MgSpecMode::DFlash;
            int suffix_n = 0;
            if (suffix_ && selector_ && has_dflash) {
                auto dec = selector_->choose(*suffix_, kDraftMax, suffix_props);
                mode = dec.mode;
                suffix_n = dec.suffix_proposals;
            } else if (suffix_) {
                // DFlash disabled (suffix-only spec loop) or no selector:
                // use suffix proposals directly (no DFlash block to override).
                suffix_n = suffix_->propose(kDraftMax, suffix_props);
                mode = MgSpecMode::Suffix;
            }
            const int room = max_ctx - 1 - pos;  // max T-1 drafts that fit
            if (room <= 0) {
                // Context exhausted: mirror plain loop's break before next decode.
                res.hit_length = true;
                break;
            }
            // Cap drafts to the remaining token budget (matches the llama.cpp
            // server draft cap so the last round emits the remaining tokens).
            const int budget = max_tokens - res.emitted - 1;
            if (budget <= 0) {
                // One token left: exact M=1 step below suffices.
            }
            const int draft_cap = std::min(room, std::max(0, budget));
            // M6 Rank 4: confidence-gated adaptive verify length. The
            // controller only shortens the verify batch once the observed
            // acceptance on the natural proposal scale has stayed below the
            // gate ratio for kGateWarmupRounds verified rounds, so
            // high-acceptance contexts keep the exact fixed T=16 arithmetic
            // (bit-identical tokens, no near-tie re-routing) while sustained
            // low-acceptance long-context rounds drop to the verify-T buckets
            // {4,6,8,10,12,16} (at most 6 CUDA verify graphs). A cap smaller
            // than one draft bucket falls back to the exact M=1 path.
            int adaptive_cap = draft_cap;
            if (adaptive_ && draft_cap > 0 && gate_rounds_ >= kGateWarmupRounds &&
                gate_nat_sum_ > 0 &&
                (gate_acc_sum_ / double(gate_nat_sum_)) < kLowAcceptanceGate) {
                adaptive_cap =
                    bucket_adaptive_cap(verify_ctrl_.n_draft(draft_cap), draft_cap);
            }
            bool use_suffix_only = false;
            bool used_dflash_draft = false;
            int natural_n = 0;
            int hybrid_override_n = 0;
            const auto tr0 = std::chrono::steady_clock::now();
            if (has_dflash && adaptive_cap > 0) {
                if (mode == MgSpecMode::Suffix && suffix_n > 0) {
                    natural_n = std::min({suffix_n, kDraftMax, draft_cap});
                    n_draft = std::min({suffix_n, kDraftMax, adaptive_cap});
                    std::memcpy(drafts, suffix_props, size_t(n_draft) * sizeof(uint32_t));
                    use_suffix_only = true;
                } else {
                    uint32_t df[kDraftMax] = {};
                    df::MgDFlashSampling dsampling;
                    df::MgDFlashSampling* dsp = nullptr;
                    if (!greedy) {
                        dsampling.temperature = params.temperature;
                        dsampling.top_p = params.top_p;
                        dsampling.top_k = params.top_k;
                        dsampling.rng_state = draft_rng_state;
                        dsp = &dsampling;
                    }
                    if (!dflash_->draft_step_host(nullptr, int(anchor), pos, df, dflash_stream_,
                                                  err, dsp)) {
                        return false;
                    }
                    if (dsp != nullptr) draft_rng_state = dsp->rng_state;
                    used_dflash_draft = true;
                    natural_n = std::min(kDraftMax, draft_cap);
                    n_draft = std::min({kDraftMax, adaptive_cap});
                    std::memcpy(drafts, df, size_t(n_draft) * sizeof(uint32_t));
                    if (mode == MgSpecMode::Hybrid && suffix_n > 0) {
                        const int max_slots =
                            selector_ ? selector_->config().max_hybrid_slots : kDraftMax;
                        hybrid_override_n = std::min({n_draft, suffix_n, max_slots});
                        MgSpecSelector::apply_hybrid(drafts, n_draft, suffix_props, suffix_n,
                                                     max_slots);
                    }
                }
            } else if (suffix_ && suffix_n > 0 && adaptive_cap > 0) {
                natural_n = std::min({suffix_n, kDraftMax, draft_cap});
                n_draft = std::min({suffix_n, kDraftMax, adaptive_cap});
                std::memcpy(drafts, suffix_props, size_t(n_draft) * sizeof(uint32_t));
                use_suffix_only = true;
            }
            const double draft_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0)
                    .count();
            res.draft_ms += draft_ms;

            // M8 Rank 2: build the exact per-position proposal distribution q
            // used to draw each draft token. DFlash columns expose their
            // normalized top-16 selector distribution; suffix / hybrid slots
            // are deterministic one-hot proposals. Greedy leaves this unused.
            MgSparseDraft sparse_q[kDraftMax];
            if (!greedy && n_draft > 0) {
                if (used_dflash_draft) {
                    const double* dq = dflash_->last_draft_probs_host();
                    const int32_t* dcid = dflash_->last_draft_cand_ids_host();
                    for (int i = 0; i < n_draft; ++i) {
                        sparse_q[i].clear();
                        if (i < hybrid_override_n) {
                            sparse_q[i].set_one_hot(drafts[i]);
                        } else if (dq != nullptr && dcid != nullptr) {
                            constexpr int kQ = df::MgDFlashEngine::kDraftQMax;
                            for (int k = 0; k < kQ; ++k) {
                                const double p = dq[size_t(i) * kQ + size_t(k)];
                                if (!(p > 0.0)) continue;
                                const int32_t id = dcid[size_t(i) * kQ + size_t(k)];
                                if (id >= 0 && id < kVocab)
                                    sparse_q[i].add(uint32_t(id), p);
                            }
                            if (sparse_q[i].n == 0) sparse_q[i].set_one_hot(drafts[i]);
                        } else {
                            sparse_q[i].set_one_hot(drafts[i]);
                        }
                    }
                } else {
                    for (int i = 0; i < n_draft; ++i)
                        sparse_q[i].set_one_hot(drafts[i]);
                }
            }

            if (n_draft <= 0) {
                // No speculative proposal this round: exact M=1 decode fallback.
                std::vector<float> logits;
                int am = 0;
                if (!gpu_.decode_step(anchor, greedy ? nullptr : &logits, am, err)) {
                    return false;
                }
                const int old_pos = pos;
                pos = gpu_.position();
                uint32_t next_tok = 0;
                if (greedy) {
                    next_tok = uint32_t(am);
                } else {
                    auto d = spec_detail::build_topk_dist(logits.data(), kVocab,
                                                          params.temperature, params.top_p,
                                                          params.top_k);
                    next_tok = d.sample(rng);
                }
                if (dflash_) {
                    const auto tc0 = std::chrono::steady_clock::now();
                    if (!commit_ring_range(old_pos, 1, err)) return false;
                    if (cudaStreamSynchronize(dflash_stream_) != cudaSuccess) {
                        err = "spec: dflash commit sync failed";
                        return false;
                    }
                    res.commit_ms += std::chrono::duration<double, std::milli>(
                                         std::chrono::steady_clock::now() - tc0)
                                         .count();
                }
                if (cache_ok) {
                    cache->kv_tokens.push_back(anchor);
                    cache->kv_pos = pos;
                    cache->kv_valid = true;
                    cache->dflash_ctx_valid = dflash_ != nullptr;
                }
                const int st = emit_one(next_tok);
                res.rounds++;
                publish_live();
                if (st != 0) break;
                anchor = next_tok;
                continue;
            }

            const int T = 1 + n_draft;
            vtok[0] = anchor;
            std::memcpy(&vtok[1], drafts, size_t(n_draft) * sizeof(uint32_t));
            const auto tv0 = std::chrono::steady_clock::now();
            if (!gpu_.verify_step(vtok, T, greedy ? nullptr : &verify_logits, argmax, err)) {
                return false;
            }
            res.verify_ms +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0)
                    .count();
            res.verify_tokens += uint64_t(T);
            res.verify_rounds++;

            int accepted = 0;
            uint32_t next_anchor = 0;
            if (greedy) {
                int j = 0;
                while (j < n_draft && uint32_t(argmax[j]) == drafts[j]) ++j;
                accepted = j;
                next_anchor = uint32_t(argmax[j]);
            } else {
                // M8 Rank 2: exact stochastic verification against the sparse
                // proposal distribution q used to sample each draft token:
                // accept with prob min(1, p_target(d)/q(d)); on rejection
                // sample the normalized residual max(0, p_target - q).
                int j = 0;
                bool rejected = false;
                std::uniform_real_distribution<double> u01(0.0, 1.0);
                for (; j < n_draft; ++j) {
                    const float* row = verify_logits.data() + size_t(j) * size_t(kVocab);
                    auto d = spec_detail::build_topk_dist(row, kVocab, params.temperature,
                                                          params.top_p, params.top_k);
                    const double ua = u01(rng);
                    const double us = u01(rng);
                    const MgRejectResult r = mg_reject_sample_sparse(
                        d.ids.data(), d.probs.data(), int(d.ids.size()), sparse_q[j],
                        drafts[j], ua, us);
                    if (r.accepted) continue;
                    next_anchor = r.token;
                    rejected = true;
                    break;
                }
                accepted = j;
                if (!rejected) {
                    // All drafts accepted: bonus sample from the final row.
                    const float* row =
                        verify_logits.data() + size_t(n_draft) * size_t(kVocab);
                    auto d = spec_detail::build_topk_dist(row, kVocab, params.temperature,
                                                          params.top_p, params.top_k);
                    next_anchor = d.sample(rng);
                }
            }

            // M6 Rank 4: feed the observed acceptance outcome to the adaptive
            // verify-T controller (changes only the next round's draft count).
            // The confidence gate tracks acceptance on the natural (untruncated)
            // proposal scale so truncating T never feeds back into the gate.
            if (adaptive_) {
                verify_ctrl_.update(n_draft, accepted);
                ++gate_rounds_;
                gate_acc_sum_ += double(accepted);
                gate_nat_sum_ += uint64_t(natural_n > 0 ? natural_n : n_draft);
            }
            if (round_log_) {
                std::fprintf(stderr,
                             "[spec-round] r=%llu nd=%d acc=%d nat=%d T=%d p_nat=%.3f\n",
                             (unsigned long long)res.rounds, n_draft, accepted,
                             natural_n, T,
                             double(accepted) / double(natural_n > 0 ? natural_n : 1));
            }

            // Emit accepted drafts then the correction/bonus token. Track how
            // many verified drafts actually became part of the output stream
            // so the KV/cache/DFlash prefix stays bit-exact on stop rounds.
            int stop_code = 0;
            int emit_accepted_done = 0;
            for (int i = 0; i < accepted; ++i) {
                stop_code = emit_one(drafts[i]);
                if (stop_code == 1) break;  // stop token itself is not emitted
                ++emit_accepted_done;
                if (stop_code != 0) break;
            }
            if (stop_code == 0) stop_code = emit_one(next_anchor);

            // Record round telemetry even if generation ends inside this round.
            res.rounds++;
            res.proposed_drafts += uint64_t(n_draft);
            res.accepted_drafts += uint64_t(accepted);
            for (int i = 0; i < n_draft; ++i) {
                res.pos_attempts[i]++;
                if (i < accepted) res.pos_accepts[i]++;
            }
            // Note the round to the selector on the natural (untruncated)
            // proposal scale so an adaptive-T cap does not look like a
            // drafter-health collapse to the suffix/DFlash selector.
            if (use_suffix_only) {
                res.suffix_rounds++;
                if (selector_) {
                    const int sp = natural_n > 0 ? natural_n : n_draft;
                    int sa = accepted;
                    if (n_draft > 0 && n_draft < sp)
                        sa = (accepted * sp + n_draft / 2) / n_draft;
                    selector_->note_round(MgSpecMode::Suffix, sp,
                                          std::min(sa, sp));
                }
            } else {
                if (mode == MgSpecMode::Hybrid) res.hybrid_rounds++;
                res.dflash_rounds++;
                if (selector_) {
                    const int sp = natural_n > 0 ? natural_n : kDraftMax;
                    int sa = accepted;
                    if (n_draft > 0 && n_draft < sp)
                        sa = (accepted * sp + n_draft / 2) / n_draft;
                    selector_->note_round(mode, sp, std::min(sa, sp));
                }
            }

            // Advance target KV + DFlash context by the valid emitted draft
            // prefix (anchor + all accepted drafts that were emitted). This
            // also clears verify bookkeeping on a stop round so the cached
            // prefix remains a valid continuation point for the next turn.
            const int new_pos = pos + 1 + emit_accepted_done;
            if (!gpu_.rollback_to(new_pos, err)) return false;
            if (dflash_) {
                const auto tc0 = std::chrono::steady_clock::now();
                if (!commit_ring_range(pos, 1 + emit_accepted_done, err)) return false;
                if (cudaStreamSynchronize(dflash_stream_) != cudaSuccess) {
                    err = "spec: dflash commit sync failed";
                    return false;
                }
                res.commit_ms +=
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                              tc0)
                        .count();
            }
            if (cache_ok) {
                cache->kv_tokens.push_back(anchor);
                for (int i = 0; i < emit_accepted_done; ++i)
                    cache->kv_tokens.push_back(drafts[i]);
                cache->kv_pos = new_pos;
                cache->kv_valid = true;
                cache->dflash_ctx_valid = dflash_ != nullptr;
            }
            pos = new_pos;
            anchor = next_anchor;
            publish_live();
            if (stop_code != 0) {
                // Generation finished; no further rounds are run in this request.
                break;
            }
        }

        const double dec_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
        finalize_result();
        res.decode_s = dec_s;
        res.decode_tok_s = dec_s > 1e-6 ? double(res.emitted) / dec_s : 0.0;
        publish_live();
        cache_guard.ok = true;
        if (dflash_) cudaStreamSynchronize(dflash_stream_);
        return true;
    }

private:
    // Confidence gate for adaptive verify-T: the controller only shortens
    // the verify batch after the observed per-round acceptance on the
    // natural proposal scale has stayed below this ratio for at least
    // kGateWarmupRounds verified rounds (sustained low-acceptance long-context
    // regime). High-acceptance contexts therefore stay on the exact fixed
    // T=16 path — bit-identical tokens and no near-tie re-routing.
    static constexpr double kLowAcceptanceGate = 0.25;
    static constexpr uint64_t kGateWarmupRounds = 24;

    // Round the adaptive draft count to the verify-T bucket set
    // {4,6,8,10,12,16} without exceeding `cap` drafts. Returns 0 when no
    // bucket fits (caller uses the exact M=1 path), which bounds the number
    // of distinct verify CUDA graphs ever captured to 6.
    static int bucket_adaptive_cap(int raw_ndraft, int cap) {
        static const int kT[6] = {4, 6, 8, 10, 12, 16};
        if (cap <= 0) return 0;
        const int t_hi = cap + 1;
        if (t_hi < 4) return 0;
        int t_want = 16;
        const int t_raw = raw_ndraft + 1;
        for (int i = 0; i < 6; ++i) {
            if (kT[i] >= t_raw) {
                t_want = kT[i];
                break;
            }
        }
        if (t_want > t_hi) {
            int best = 0;
            for (int i = 0; i < 6; ++i)
                if (kT[i] <= t_hi) best = kT[i];
            t_want = best;
        }
        return t_want >= 4 ? (t_want - 1) : 0;
    }

    bool commit_ring_range(int pos0, int count, std::string& err) {
        if (!dflash_) return true;
        {
            static bool tap_dbg = false;
            if (!tap_dbg && std::getenv("MG_DFLASH_TAPDEBUG")) {
                tap_dbg = true;
                const float* p0 = gpu_.taps_row_ptr(pos0);
                if (p0) {
                    std::vector<float> h(size_t(5) * size_t(kHidden));
                    if (cudaMemcpy(h.data(), p0, h.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost) == cudaSuccess) {
                        std::fprintf(stderr, "[tap-debug] pos=%d count=%d", pos0, count);
                        for (int s = 0; s < 5; ++s) {
                            double mn = 1e30, mx = -1e30, ss = 0.0;
                            for (int i = 0; i < kHidden; ++i) {
                                const double v = h[size_t(s) * size_t(kHidden) + size_t(i)];
                                mn = std::min(mn, v);
                                mx = std::max(mx, v);
                                ss += v * v;
                            }
                            std::fprintf(stderr, " s%d[rms=%.3f min=%.3f max=%.3f]", s,
                                         std::sqrt(ss / double(kHidden)), mn, mx);
                        }
                        std::fprintf(stderr, "\n");
                    }
                }
            }
        }
        int done = 0;
        while (done < count) {
            const int pos = pos0 + done;
            const int slot = pos & (MgGpu::kTapRingRows - 1);
            int chunk = std::min(count - done, 16);
            chunk = std::min(chunk, MgGpu::kTapRingRows - slot);
            const float* p = gpu_.taps_row_ptr(pos);
            if (!p) {
                err = "spec: target tap ring unavailable (enable dflash_taps)";
                return false;
            }
            if (!dflash_->commit_target_hidden(p, chunk, pos, dflash_stream_, err)) {
                return false;
            }
            done += chunk;
        }
        return true;
    }

    MgGpu& gpu_;
    df::MgDFlashEngine* dflash_ = nullptr;
    cudaStream_t dflash_stream_ = nullptr;
    MgSuffixDrafter* suffix_ = nullptr;
    MgSpecSelector* selector_ = nullptr;
    bool adaptive_ = true;
    spec::MgAdaptiveVerifyController verify_ctrl_;
    // Acceptance history for the confidence gate (natural proposal scale).
    uint64_t gate_rounds_ = 0;
    double gate_acc_sum_ = 0.0;
    uint64_t gate_nat_sum_ = 0;
    bool round_log_ = false;
};

}  // namespace mg
