#pragma once
// Lightweight exact suffix/n-gram proposal index for speculative decoding.
// Header-only, host CPU only. Proposals are always verified by the target
// model, so they can never change the output token stream; they only affect
// tokens/round when the prompt/continuation is repetitive (code/tool/edit).
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace m5 {

class M5SuffixDrafter {
public:
    struct Entry {
        int p1 = -1;
        int p2 = -1;
    };

    void set_window(int w) { window_ = w > 64 ? w : 64; }

    void clear() {
        hist_.clear();
        for (auto& m : map_) m.clear();
    }

    void reserve(size_t n) {
        hist_.reserve(n);
        for (auto& m : map_) m.reserve(n / 2 + 16);
    }

    void append(uint32_t tok) {
        hist_.push_back(tok);
        const int H = int(hist_.size());
        static constexpr int kN[3] = {8, 4, 2};
        for (int mi = 0; mi < 3; ++mi) {
            const int n = kN[mi];
            if (H < n) continue;
            const int start = H - n;
            const uint64_t h = hash_at(start, n);
            Entry& e = map_[mi][h];
            if (e.p1 != start) {
                e.p2 = e.p1;
                e.p1 = start;
            }
        }
    }

    void append_all(const uint32_t* t, size_t n) {
        for (size_t i = 0; i < n; ++i) append(t[i]);
    }

    // Propose up to max_n tokens following the current history suffix.
    // Returns count written to out. last_order() reports the matched n-gram
    // order (8/4/2, 0 when no proposal) so callers can gate low-order noise.
    int propose(int max_n, uint32_t* out) {
        last_order_ = 0;
        if (max_n <= 0 || hist_.size() < 2) return 0;
        const int H = int(hist_.size());
        static constexpr int kN[3] = {8, 4, 2};
        for (int mi = 0; mi < 3; ++mi) {
            const int n = kN[mi];
            if (H < n + 1) continue;
            const int suf = H - n;
            const uint64_t h = hash_at(suf, n);
            auto it = map_[mi].find(h);
            if (it == map_[mi].end()) continue;
            int cand[2] = {it->second.p1, it->second.p2};
            for (int ci = 0; ci < 2; ++ci) {
                int p = cand[ci];
                if (p < 0 || p >= suf) continue;
                if (window_ > 0 && setTimeout_ok(p, suf)) continue;
                if (!eq_at(p, suf, n)) continue;
                int cnt = 0;
                for (int i = 0; i < max_n; ++i) {
                    const int idx = p + n + i;
                    if (idx >= H) break;
                    out[cnt++] = hist_[size_t(idx)];
                }
                if (cnt > 0) {
                    last_order_ = n;
                    return cnt;
                }
            }
        }
        return 0;
    }

    // Size of current history (useful for tests / callers).
    int size() const { return int(hist_.size()); }
    int last_order() const { return last_order_; }
    const uint32_t* data() const { return hist_.data(); }
    void pop_back() { if (!hist_.empty()) hist_.pop_back(); }

private:
    bool setTimeout_ok(int p, int suf) const {
        (void)suf;
        return window_ > 0 && (int(hist_.size()) - p) > window_;
    }
    bool eq_at(int a, int b, int n) const {
        return std::memcmp(hist_.data() + a, hist_.data() + b,
                           size_t(n) * sizeof(uint32_t)) == 0;
    }
    uint64_t hash_at(int start, int n) const {
        uint64_t h = 1469598103934665603ull;
        for (int i = 0; i < n; ++i) {
            h ^= uint64_t(hist_[size_t(start + i)]);
            h *= 1099511628211ull;
        }
        return h;
    }

    std::vector<uint32_t> hist_;
    std::unordered_map<uint64_t, Entry> map_[3];
    int window_ = 131072;
    int last_order_ = 0;
};

}  // namespace m5
