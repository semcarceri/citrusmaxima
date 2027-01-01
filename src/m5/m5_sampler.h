#pragma once
// Exact host-side sampling for the Mistral 5 Nano server (M5).
//
// Semantics mirror the Qwen4 CitrusMaxima sampler:
//   * greedy (temperature <= 0 or non-finite) never calls this module for
//     decisions; the caller keeps the bit-exact argmax path.
//   * penalties: repetition_penalty applies to prompt + generated tokens
//     (v>0 ? v/rep : v*rep), presence_penalty/frequency_penalty apply to
//     generated-token counts (presence once per token, frequency * count).
//   * top_k (by logit desc, lower id tie), then nucleus top_p on the softmax
//     weights of the remaining candidates.
//   * deterministic SplitMix64 RNG seeded from the request seed.
//   * speculative MTP drafts are deterministic (point-mass q): the exact
//     Leviathan/Chen acceptance rule reduces to accept draft x with
//     probability p(x), and on rejection sample from p restricted to y != x.
//     This yields exactly the target distribution p for every token.
#include <cstdint>
#include <string>
#include <vector>

namespace m5 {

struct M5SamplingParams {
    double temperature = 0.0;
    double top_p = 1.0;
    int top_k = 0;
    double presence_penalty = 0.0;
    double frequency_penalty = 0.0;
    double repetition_penalty = 1.0;
    long long seed = -1;  // <0: derive from clock + request counter
    std::vector<std::string> stop;
};

bool m5_sampling_is_greedy(const M5SamplingParams& p);

class M5Sampler {
public:
    explicit M5Sampler(int vocab = 262144);

    int vocab() const { return vocab_; }

    // Start a request: sanitize params, seed the RNG, reset penalty state and
    // mark all prompt tokens as present for repetition_penalty.
    void begin(const M5SamplingParams& p, const std::vector<uint32_t>& prompt);
    bool greedy() const { return greedy_; }
    uint64_t seed_used() const { return seed_; }
    const M5SamplingParams& params() const { return params_; }

    // Record a generated token (updates repetition presence + frequency count).
    void add_generated(uint32_t tok);

    // Distribution over the vocabulary for one logits row.
    struct Dist {
        bool sparse = false;
        std::vector<int32_t> ids;
        std::vector<double> weights;
        // Dense mode (top_k == 0): penalized scores and filtered weights.
        std::vector<float> scores;
        std::vector<double> dense;
        double Z = 0.0;

        double weight_of(int tok) const;
        uint32_t sample(double u, int exclude = -1) const;
        size_t size() const { return sparse ? ids.size() : dense.size(); }
    };

    void build_distribution(const float* logits, Dist& out) const;
    // Convenience: build + draw one token (advances RNG). Does NOT update the
    // token history; callers call add_generated() when the token is committed.
    uint32_t sample_token(const float* logits);

    struct ChainResult {
        int accepted = 0;               // number of draft tokens accepted
        uint32_t token = 0;             // correction token (if rejected) or bonus
        bool rejected = false;
        std::vector<uint32_t> accepted_tokens;
    };

    // Exact Leviathan/Chen verification over deterministic (point-mass)
    // draft proposals. row_logits points to (n_drafts + 1) consecutive vocab
    // rows: row j is the target logits after the pending token (j==0) or after
    // draft j-1 (j>0). proposals[0..n_drafts) are deterministic draft tokens.
    // The pending token and all previously generated tokens must already be in
    // the history. On return the accepted tokens and `token` have been added to
    // the history; `accepted_tokens` is proposals[0..accepted).
    ChainResult verify_chain(const float* row_logits, int n_drafts,
                             const uint32_t* proposals);

    // Sanitized parameters actually used.
    double temperature() const { return params_.temperature; }
    double top_p() const { return params_.top_p; }
    int top_k() const { return params_.top_k; }

private:
    struct Rng {
        uint64_t s = 0x9E3779B97F4A7C15ull;
        void seed(uint64_t v);
        uint64_t next_u64();
        double uniform();
    };

    float penalized(float raw, uint32_t tok) const;
    static uint32_t float_key(float f);
    static float key_to_float(uint32_t key);

    int vocab_ = 262144;
    bool greedy_ = true;
    M5SamplingParams params_;
    uint64_t seed_ = 0;
    Rng rng_;
    // counts_[tok]: bit31 = present in prompt+generated, low 20 bits = generated count
    mutable std::vector<uint32_t> counts_;
    mutable std::vector<std::pair<float, int32_t>> scratch_cand_;
    mutable std::vector<uint32_t> scratch_uid_;
};

// CPU self-test: exactness of top_k/top_p/penalty operations, seed determinism,
// and empirical exactness of verify_chain vs direct target sampling on
// synthetic logits. Returns number of failed checks; fills report.
int m5_sampler_selftest(std::string& report);

}  // namespace m5
