#pragma once
// Fast CPU suffix / n-gram matcher over prompt + generated tokens for
// speculative decoding. Finds the longest suffix of the history that occurred
// earlier in the sequence and proposes its continuation as draft tokens.

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace q4 {

class SuffixMatcher {
public:
    void reset();
    void append_tokens(const uint32_t* toks, int n);
    void append_tokens(const std::vector<uint32_t>& toks);

    // Proposes up to max_draft continuation tokens from the most useful early
    // occurrence of the longest matching suffix (minimum suffix length
    // min_match). Writes draft tokens into out and returns their count. If no
    // match is found returns 0 and sets match_len = 0. match_len receives the
    // length of the matched suffix.
    int propose(int max_draft, int min_match, std::vector<uint32_t>& out,
                int& match_len) const;

    const std::vector<uint32_t>& history() const { return hist_; }
    size_t size() const { return hist_.size(); }

private:
    std::vector<uint32_t> hist_;
    // Postings list per token id so propose() only tests candidate positions
    // whose first suffix token matches (keeps the P5B-2B min_match=32 gate
    // ~free on long prompts instead of O(64 * H) per round).
    std::unordered_map<uint32_t, std::vector<int>> pos_;
};

}  // namespace q4
