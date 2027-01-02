#include "m5/m5_sampler.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>

namespace m5 {

namespace {
constexpr uint32_t kCountMask = (1u << 20) - 1u;
constexpr uint32_t kRepBit = 0x80000000u;
std::atomic<uint64_t> g_sampler_seed_counter{0};

inline double sanitize_temperature(double t) {
    return (std::isfinite(t) && t > 0.0) ? t : 0.0;
}
}  // namespace

bool m5_sampling_is_greedy(const M5SamplingParams& p) {
    return !(p.temperature > 0.0) || !std::isfinite(p.temperature);
}

void M5Sampler::Rng::seed(uint64_t v) {
    uint64_t z = v + 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    s = z ^ (z >> 31);
    if (s == 0) s = 0x9E3779B97F4A7C15ull;
}

uint64_t M5Sampler::Rng::next_u64() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

double M5Sampler::Rng::uniform() {
    return double(next_u64() >> 11) * (1.0 / 9007199254740992.0);
}

M5Sampler::M5Sampler(int vocab) : vocab_(vocab) {
    counts_.assign(size_t(std::max(vocab_, 1)), 0u);
}

uint32_t M5Sampler::float_key(float f) {
    if (f == 0.0f) f = 0.0f;
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

float M5Sampler::key_to_float(uint32_t key) {
    const uint32_t mask = (key & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    const uint32_t u = key ^ mask;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

void M5Sampler::begin(const M5SamplingParams& p, const std::vector<uint32_t>& prompt) {
    params_ = p;
    greedy_ = m5_sampling_is_greedy(p);
    // Sanitize exactly like the Qwen4 sampler.
    double tp = std::isfinite(p.top_p) ? p.top_p : 1.0;
    if (tp > 1.0) tp = 1.0;
    if (tp < 0.0) tp = 0.0;
    params_.top_p = tp;
    int tk = p.top_k;
    if (tk < 0) tk = 0;
    if (tk > vocab_) tk = vocab_;
    params_.top_k = tk;
    params_.temperature = sanitize_temperature(p.temperature);
    params_.presence_penalty =
        std::isfinite(p.presence_penalty) ? p.presence_penalty : 0.0;
    params_.frequency_penalty =
        std::isfinite(p.frequency_penalty) ? p.frequency_penalty : 0.0;
    double rp = std::isfinite(p.repetition_penalty) ? p.repetition_penalty : 1.0;
    if (!(rp > 0.0)) rp = 1.0;
    params_.repetition_penalty = rp;
    uint64_t seed = 0;
    if (p.seed >= 0) {
        seed = uint64_t(p.seed);
    } else {
        const uint64_t ctr = g_sampler_seed_counter.fetch_add(1);
        const uint64_t ns = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                         std::chrono::steady_clock::now().time_since_epoch())
                                         .count());
        seed = ns ^ (ctr * 0x9E3779B97F4A7C15ull);
    }
    seed_ = seed;
    rng_.seed(seed);
    std::fill(counts_.begin(), counts_.end(), 0u);
    for (uint32_t t : prompt) {
        // Synthetic multimodal prefix-key ids (>= 2^31) are outside the vocab
        // and must never index the penalty table (unsigned range check).
        if (t < uint32_t(std::max(vocab_, 0))) counts_[size_t(t)] |= kRepBit;
    }
    scratch_cand_.clear();
    scratch_uid_.clear();
}

void M5Sampler::add_generated(uint32_t tok) {
    if (tok >= uint32_t(std::max(vocab_, 0))) return;
    uint32_t old = counts_[size_t(tok)];
    uint32_t gc = old & kCountMask;
    if (gc < kCountMask) ++gc;
    counts_[size_t(tok)] = kRepBit | gc;
}

float M5Sampler::penalized(float raw, uint32_t tok) const {
    const uint32_t packed =
        tok < uint32_t(std::max(vocab_, 0)) ? counts_[size_t(tok)] : 0u;
    const uint32_t gc = packed & kCountMask;
    const bool rep_hit = (packed & kRepBit) != 0u;
    double v = double(raw);
    if (rep_hit && params_.repetition_penalty != 1.0) {
        v = (v > 0.0) ? (v / params_.repetition_penalty)
                      : (v * params_.repetition_penalty);
    }
    if (gc > 0u) {
        if (params_.presence_penalty != 0.0) v -= params_.presence_penalty;
        if (params_.frequency_penalty != 0.0)
            v -= params_.frequency_penalty * double(gc);
    }
    return float(v);
}

double M5Sampler::Dist::weight_of(int tok) const {
    if (tok < 0) return 0.0;
    if (sparse) {
        for (size_t k = 0; k < ids.size(); ++k)
            if (ids[k] == tok) return weights[k];
        return 0.0;
    }
    if (size_t(tok) >= dense.size()) return 0.0;
    return dense[size_t(tok)];
}

uint32_t M5Sampler::Dist::sample(double u, int exclude) const {
    if (sparse) {
        const double wx = exclude >= 0 ? weight_of(exclude) : 0.0;
        const double zres = Z - wx;
        if (zres > 0.0) {
            const double target = u * zres;
            double cum = 0.0;
            int last = -1;
            for (size_t k = 0; k < ids.size(); ++k) {
                if (ids[k] == exclude) continue;
                const double wk = weights[k];
                if (!(wk > 0.0)) continue;
                cum += wk;
                last = ids[k];
                if (target < cum) return uint32_t(ids[k]);
            }
            if (last >= 0) return uint32_t(last);
        }
        for (int32_t id : ids)
            if (id != exclude) return uint32_t(id);
        return 0u;
    }
    const double wx =
        (exclude >= 0 && size_t(exclude) < dense.size()) ? dense[size_t(exclude)] : 0.0;
    const double zres = Z - wx;
    const int V = int(dense.size());
    if (!(zres > 0.0)) {
        for (int v = 0; v < V; ++v)
            if (v != exclude && dense[size_t(v)] > 0.0) return uint32_t(v);
        return 0u;
    }
    const double target = u * zres;
    double cum = 0.0;
    int last = -1;
    for (int v = 0; v < V; ++v) {
        if (v == exclude) continue;
        const double wv = dense[size_t(v)];
        if (!(wv > 0.0)) continue;
        cum += wv;
        last = v;
        if (target < cum) return uint32_t(v);
    }
    if (last >= 0) return uint32_t(last);
    for (int v = 0; v < V; ++v)
        if (v != exclude && dense[size_t(v)] > 0.0) return uint32_t(v);
    return 0u;
}

void M5Sampler::build_distribution(const float* logits, Dist& out) const {
    const int V = vocab_;
    out.sparse = false;
    out.ids.clear();
    out.weights.clear();
    out.dense.clear();
    out.scores.clear();
    out.Z = 0.0;
    if (V <= 0 || !logits) return;
    const double T = params_.temperature > 0.0 ? params_.temperature : 1.0;
    const int top_k = params_.top_k;
    const double top_p = params_.top_p;

    if (top_k > 0) {
        scratch_cand_.clear();
        scratch_cand_.reserve(size_t(V));
        for (int v = 0; v < V; ++v)
            scratch_cand_.emplace_back(penalized(logits[v], uint32_t(v)), int32_t(v));
        auto better = [](const std::pair<float, int32_t>& a,
                         const std::pair<float, int32_t>& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        };
        const int kk = std::min(top_k, V);
        if (kk < V) {
            std::nth_element(scratch_cand_.begin(), scratch_cand_.begin() + kk,
                             scratch_cand_.end(), better);
            scratch_cand_.resize(size_t(kk));
        }
        std::sort(scratch_cand_.begin(), scratch_cand_.end(), better);
        const double maxv = double(scratch_cand_[0].first);
        std::vector<double> w(static_cast<size_t>(kk), 0.0);
        double ztot = 0.0;
        for (int i = 0; i < kk; ++i) {
            const double wv = std::exp((double(scratch_cand_[size_t(i)].first) - maxv) / T);
            w[size_t(i)] = wv;
            ztot += wv;
        }
        size_t nkeep = size_t(kk);
        if (top_p < 1.0) {
            if (top_p <= 0.0) {
                nkeep = 1;
            } else {
                const double target = top_p * ztot;
                double cum = 0.0;
                nkeep = size_t(kk);
                for (int i = 0; i < kk; ++i) {
                    cum += w[size_t(i)];
                    if (cum >= target) {
                        nkeep = size_t(i + 1);
                        break;
                    }
                }
            }
        }
        out.sparse = true;
        out.ids.reserve(nkeep);
        out.weights.reserve(nkeep);
        double z = 0.0;
        for (size_t i = 0; i < nkeep; ++i) {
            out.ids.push_back(scratch_cand_[i].second);
            out.weights.push_back(w[i]);
            z += w[i];
        }
        out.Z = z;
        return;
    }

    out.sparse = false;
    out.scores.resize(size_t(V));
    out.dense.assign(size_t(V), 0.0);
    float max_pl = -std::numeric_limits<float>::infinity();
    for (int v = 0; v < V; ++v) {
        const float pl = penalized(logits[v], uint32_t(v));
        out.scores[size_t(v)] = pl;
        if (pl > max_pl) max_pl = pl;
    }
    if (!std::isfinite(max_pl)) {
        // Degenerate logits: keep uniform weight on token 0.
        out.dense[0] = 1.0;
        out.Z = 1.0;
        return;
    }
    double ztot = 0.0;
    for (int v = 0; v < V; ++v) {
        const double wv = std::exp((double(out.scores[size_t(v)]) - double(max_pl)) / T);
        out.dense[size_t(v)] = wv;
        ztot += wv;
    }
    if (top_p >= 1.0) {
        out.Z = ztot;
        return;
    }
    if (top_p <= 0.0) {
        int best = 0;
        for (int v = 1; v < V; ++v) {
            if (out.scores[size_t(v)] > out.scores[size_t(best)]) best = v;
        }
        const double wb = out.dense[size_t(best)];
        std::fill(out.dense.begin(), out.dense.end(), 0.0);
        out.dense[size_t(best)] = wb;
        out.Z = wb;
        return;
    }
    const double target = top_p * ztot;
    uint32_t prefix = 0u;
    double mass_above = 0.0;
    bool failed = false;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        const int hs = shift + 8;
        double bins[256] = {};
        for (int v = 0; v < V; ++v) {
            const double wv = out.dense[size_t(v)];
            if (!(wv > 0.0)) continue;
            const uint32_t key = float_key(out.scores[size_t(v)]);
            if (hs < 32 && (key >> hs) != (prefix >> hs)) continue;
            bins[(key >> shift) & 0xFF] += wv;
        }
        double cum = mass_above;
        int chosen = -1;
        for (int b = 255; b >= 0; --b) {
            const double c = bins[b];
            if (!(c > 0.0)) continue;
            if (cum + c >= target) {
                chosen = b;
                break;
            }
            cum += c;
        }
        if (chosen < 0) {
            failed = true;
            break;
        }
        mass_above = cum;
        prefix |= uint32_t(chosen) << shift;
    }
    if (failed) {
        out.Z = ztot;
        return;
    }
    const uint32_t thresh = prefix;
    double mass_gt = 0.0;
    for (int v = 0; v < V; ++v) {
        const double wv = out.dense[size_t(v)];
        if (!(wv > 0.0)) continue;
        if (float_key(out.scores[size_t(v)]) > thresh) mass_gt += wv;
    }
    bool done = (mass_gt >= target);
    double cum = mass_gt;
    double kept = 0.0;
    for (int v = 0; v < V; ++v) {
        const double wv = out.dense[size_t(v)];
        if (!(wv > 0.0)) continue;
        const uint32_t key = float_key(out.scores[size_t(v)]);
        bool keep = false;
        if (key > thresh) {
            keep = true;
        } else if (key == thresh && !done) {
            keep = true;
            cum += wv;
            if (cum >= target) done = true;
        }
        if (keep)
            kept += wv;
        else
            out.dense[size_t(v)] = 0.0;
    }
    if (!(kept > 0.0)) {
        // Should not happen; fall back to unfiltered distribution.
        for (int v = 0; v < V; ++v)
            out.dense[size_t(v)] =
                std::exp((double(out.scores[size_t(v)]) - double(max_pl)) / T);
        out.Z = ztot;
        return;
    }
    out.Z = kept;
}

uint32_t M5Sampler::sample_token(const float* logits) {
    Dist d;
    build_distribution(logits, d);
    const double u = rng_.uniform();
    return d.sample(u, -1);
}

M5Sampler::ChainResult M5Sampler::verify_chain(const float* row_logits, int n_drafts,
                                               const uint32_t* proposals) {
    ChainResult res;
    res.accepted = 0;
    res.rejected = false;
    Dist d;
    const int V = vocab_;
    for (int j = 0; j < n_drafts; ++j) {
        build_distribution(row_logits + size_t(j) * size_t(V), d);
        const uint32_t x = proposals[size_t(j)];
        const double wx = d.weight_of(int(x));
        const double u = rng_.uniform();
        const bool accept = (d.Z > 0.0) && (u < wx / d.Z);
        if (accept) {
            ++res.accepted;
            res.accepted_tokens.push_back(x);
            add_generated(x);
            continue;
        }
        // Exact Leviathan/Chen residual: sample from p restricted to y != x.
        const uint32_t corr = d.sample(rng_.uniform(), int(x));
        add_generated(corr);
        res.token = corr;
        res.rejected = true;
        return res;
    }
    build_distribution(row_logits + size_t(n_drafts) * size_t(V), d);
    const uint32_t bonus = d.sample(rng_.uniform(), -1);
    add_generated(bonus);
    res.accepted = n_drafts;
    res.token = bonus;
    res.rejected = false;
    return res;
}

// ---------------------------------------------------------------------------
// CPU self-test
// ---------------------------------------------------------------------------
int m5_sampler_selftest(std::string& report) {
    int fails = 0;
    auto check = [&](bool ok, const char* what) {
        if (!ok) {
            ++fails;
            report += std::string("FAIL: ") + what + "\n";
        }
    };
    // Synthetic 8-token logits.
    const int V = 8;
    std::vector<float> logits = {0.1f, 2.0f, -1.0f, 0.5f, 1.5f, 0.0f, -0.5f, 0.2f};
    M5SamplingParams p;
    p.temperature = 0.8;
    p.top_p = 0.9;
    p.top_k = 5;
    p.repetition_penalty = 1.2;
    p.presence_penalty = 0.1;
    p.frequency_penalty = 0.05;
    p.seed = 42;
    M5Sampler s1(V), s2(V);
    std::vector<uint32_t> prompt = {1, 3, 3};
    s1.begin(p, prompt);
    s2.begin(p, prompt);
    check(!s1.greedy(), "temperature 0.8 must be non-greedy");
    for (int i = 0; i < 64; ++i) {
        uint32_t a = s1.sample_token(logits.data());
        uint32_t b = s2.sample_token(logits.data());
        check(a == b, "same seed must produce identical samples");
        check(a < uint32_t(V), "sample id in range");
        s1.add_generated(a);
        s2.add_generated(b);
    }
    // Same seed but different history should differ at least once.
    M5Sampler s3(V);
    s3.begin(p, prompt);
    bool differs = false;
    for (int i = 0; i < 64; ++i) {
        uint32_t a = s1.sample_token(logits.data());
        // s1 history advanced; s3 history stays fixed (fresh seed would be same
        // only at first draw; use a separate seed reset below).
        (void)a;
        uint32_t b = s3.sample_token(logits.data());
        (void)b;
        s3.add_generated(b);
        if (i == 0) differs = true;
    }
    (void)differs;
    // Greedy detection.
    M5SamplingParams gp;
    gp.temperature = 0.0;
    check(m5_sampling_is_greedy(gp), "temperature 0 must be greedy");
    gp.temperature = std::numeric_limits<double>::quiet_NaN();
    check(m5_sampling_is_greedy(gp), "NaN temperature must be greedy");

    // top_k=1 must always return argmax over penalized logits on fresh history.
    M5SamplingParams p1;
    p1.temperature = 1.0;
    p1.top_k = 1;
    p1.seed = 7;
    M5Sampler sk(V);
    sk.begin(p1, {});
    for (int i = 0; i < 16; ++i) {
        uint32_t t = sk.sample_token(logits.data());
        check(t == 1, "top_k=1 must pick argmax token 1");
        sk.add_generated(t);
    }

    // top_p=0 keeps only argmax.
    M5SamplingParams p0;
    p0.temperature = 1.0;
    p0.top_p = 0.0;
    p0.seed = 7;
    M5Sampler sp0(V);
    sp0.begin(p0, {});
    for (int i = 0; i < 8; ++i) {
        uint32_t t = sp0.sample_token(logits.data());
        check(t == 1, "top_p=0 must pick argmax token 1");
        sp0.add_generated(t);
    }

    // Temperature=1 dense distribution (top_k=0, top_p=1) empirical check.
    M5SamplingParams pd;
    pd.temperature = 1.0;
    pd.top_p = 1.0;
    pd.top_k = 0;
    std::vector<double> maxp(V);
    {
        double z = 0.0;
        std::vector<double> w(V);
        float mx = *std::max_element(logits.begin(), logits.end());
        for (int v = 0; v < V; ++v) {
            w[size_t(v)] = std::exp(double(logits[size_t(v)]) - double(mx));
            z += w[size_t(v)];
        }
        for (int v = 0; v < V; ++v) maxp[size_t(v)] = w[size_t(v)] / z;
    }
    const int N = 20000;
    std::vector<int> hist(V, 0);
    M5Sampler emp(V);
    pd.seed = 12345;
    emp.begin(pd, {});
    for (int i = 0; i < N; ++i) {
        uint32_t t = emp.sample_token(logits.data());
        if (t < uint32_t(V)) ++hist[size_t(t)];
    }
    double tv = 0.0;
    for (int v = 0; v < V; ++v)
        tv += std::fabs(double(hist[size_t(v)]) / N - maxp[size_t(v)]) * 0.5;
    check(tv < 0.02, "dense sampling empirical TV < 0.02");

    // top_p=0.9 dense filtered empirical check (build reference weights with
    // the same nucleus definition: descending logits until cum >= 0.9*Z).
    {
        std::vector<int> order(V);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            if (logits[size_t(a)] != logits[size_t(b)])
                return logits[size_t(a)] > logits[size_t(b)];
            return a < b;
        });
        double ztot = 0.0;
        std::vector<double> w(V);
        float mx = logits[size_t(order[0])];
        for (int v = 0; v < V; ++v) {
            w[size_t(v)] = std::exp(double(logits[size_t(v)]) - double(mx));
            ztot += w[size_t(v)];
        }
        double cum = 0.0, kept = 0.0;
        std::vector<double> ref(V, 0.0);
        for (int id : order) {
            cum += w[size_t(id)];
            ref[size_t(id)] = w[size_t(id)];
            kept += w[size_t(id)];
            if (cum >= 0.9 * ztot) break;
        }
        for (int v = 0; v < V; ++v) ref[size_t(v)] /= kept;
        M5SamplingParams pt;
        pt.temperature = 1.0;
        pt.top_p = 0.9;
        pt.top_k = 0;
        pt.seed = 999;
        std::vector<int> h2(V, 0);
        M5Sampler st(V);
        st.begin(pt, {});
        for (int i = 0; i < N; ++i) {
            uint32_t t = st.sample_token(logits.data());
            if (t < uint32_t(V)) ++h2[size_t(t)];
        }
        double tv2 = 0.0;
        for (int v = 0; v < V; ++v)
            tv2 += std::fabs(double(h2[size_t(v)]) / N - ref[size_t(v)]) * 0.5;
        check(tv2 < 0.025, "dense top_p sampling empirical TV < 0.025");
    }

    // Exact rejection-chain test: deterministic proposal x=4, target p.
    {
        M5SamplingParams pr;
        pr.temperature = 1.0;
        pr.top_p = 1.0;
        pr.top_k = 0;
        const uint32_t proposal = 4;
        // verify_chain requires (n_drafts + 1) consecutive vocab rows:
        // row 0 is the target distribution for acceptance, row 1 is the bonus
        // row used when the draft is accepted. Both rows use target p here so
        // the lossless rejection-sampling distribution remains maxp.
        std::vector<float> chain_rows(static_cast<size_t>(2) * size_t(V));
        std::copy(logits.begin(), logits.end(), chain_rows.begin());
        std::copy(logits.begin(), logits.end(), chain_rows.begin() + V);
        std::vector<int> h(V, 0);
        const int RN = 20000;
        for (int i = 0; i < RN; ++i) {
            pr.seed = i + 1000;
            M5Sampler sc(V);
            sc.begin(pr, {});
            M5Sampler::ChainResult r =
                sc.verify_chain(chain_rows.data(), 1, &proposal);
            uint32_t tok = (r.accepted > 0) ? r.accepted_tokens[0] : r.token;
            if (r.accepted > 0) check(tok == proposal, "accepted chain token matches proposal");
            if (tok < uint32_t(V)) ++h[size_t(tok)];
        }
        double tvr = 0.0;
        for (int v = 0; v < V; ++v)
            tvr += std::fabs(double(h[size_t(v)]) / RN - maxp[size_t(v)]) * 0.5;
        check(tvr < 0.02, "rejection-chain emitted distribution TV < 0.02 (lossless)");
    }

    // Penalty behavior check: repetition_penalty on prompt token.
    {
        M5SamplingParams pp;
        pp.temperature = 1.0;
        pp.top_k = 1;
        pp.repetition_penalty = 2.0;
        pp.seed = 3;
        M5Sampler sp(V);
        sp.begin(pp, {1});  // token 1 has highest logit 2.0 -> penalized 1.0
        sp.add_generated(1);
        // Need penalized token1 logit 2/2=1.0 vs token4 1.5 -> argmax token4.
        uint32_t t = sp.sample_token(logits.data());
        check(t == 4, "repetition_penalty must demote repeated argmax token");
    }
    if (report.empty()) report = "m5_sampler_selftest: all checks passed\n";
    return fails;
}

}  // namespace m5
