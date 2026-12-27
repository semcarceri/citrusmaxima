#include "spec/suffix_matcher.h"

#include <algorithm>
#include <cstring>

namespace q4 {

void SuffixMatcher::reset() {
    hist_.clear();
    pos_.clear();
}

void SuffixMatcher::append_tokens(const uint32_t* toks, int n) {
    if (!toks || n <= 0) return;
    const int base = int(hist_.size());
    hist_.insert(hist_.end(), toks, toks + n);
    for (int i = 0; i < n; ++i) pos_[toks[i]].push_back(base + i);
}

void SuffixMatcher::append_tokens(const std::vector<uint32_t>& toks) {
    append_tokens(toks.data(), int(toks.size()));
}

int SuffixMatcher::propose(int max_draft, int min_match, std::vector<uint32_t>& out,
                           int& match_len) const {
    out.clear();
    match_len = 0;
    if (max_draft <= 0) return 0;
    const int H = int(hist_.size());
    if (H < min_match + 1) return 0;
    // Never look for a suffix longer than 64 tokens; far more than the block
    // size (7) and keeps the search cheap.
    const int maxL = std::min(64, H - 1);
    int bestL = 0;
    int bestJ = -1;
    int bestCont = 0;
    for (int L = maxL; L >= min_match; --L) {
        const int S = H - L;  // start of current suffix
        int candJ = -1;
        int candCont = 0;
        auto it = pos_.find(hist_[size_t(S)]);
        if (it != pos_.end()) {
            const auto& plist = it->second;
            // Earlier occurrence must leave at least one known continuation
            // token: j + L <= H - 1 => j <= S - 1. Iterate descending.
            auto pit = std::lower_bound(plist.begin(), plist.end(), S);
            while (pit != plist.begin()) {
                --pit;
                const int j = *pit;
                bool eq = true;
                for (int k = 1; k < L; ++k) {
                    if (hist_[size_t(j + k)] != hist_[size_t(S + k)]) {
                        eq = false;
                        break;
                    }
                }
                if (!eq) continue;
                const int cont = std::min(max_draft, H - (j + L));
                if (cont > candCont || (cont == candCont && j > candJ)) {
                    candJ = j;
                    candCont = cont;
                }
                if (candCont >= max_draft) break;
            }
        }
        if (candJ >= 0 && candCont > 0) {
            bestL = L;
            bestJ = candJ;
            bestCont = candCont;
            break;
        }
    }
    if (bestJ < 0 || bestCont <= 0) return 0;
    match_len = bestL;
    out.reserve(size_t(bestCont));
    for (int i = 0; i < bestCont; ++i) out.push_back(hist_[size_t(bestJ + bestL + i)]);
    return bestCont;
}

}  // namespace q4
