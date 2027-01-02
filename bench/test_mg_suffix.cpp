// CPU host unit test for src/mg/mg_suffix.h:
//   * MgSuffixDrafter exact proposals on prose / repeated code / edit diffs
//   * long-history 256K ring lookup (wraparound) + timing (< 20 us/lookup)
//   * edge cases: empty, short, zero draft, pop_back, window, hash collisions
//   * MgSpecSelector adaptive DFlash-2 vs suffix vs hybrid decisions
//   * lossless rejection-sampling math (greedy equality + residual sampling)
//
// Build (Lenovo CPU):
//   g++ -O2 -std=c++20 -I src bench/test_mg_suffix.cpp -o build/test_mg_suffix
#include "mg/mg_suffix.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace mg;

namespace {

int g_checks = 0;
int g_fail = 0;

void expect(bool cond, const char* what) {
    ++g_checks;
    if (!cond) {
        ++g_fail;
        std::printf("FAIL: %s\n", what);
    }
}

void expect_eq_u32(uint32_t a, uint32_t b, const char* what) {
    ++g_checks;
    if (a != b) {
        ++g_fail;
        std::printf("FAIL: %s (got %u expected %u)\n", what, a, b);
    }
}

void expect_eq_int(int a, int b, const char* what) {
    ++g_checks;
    if (a != b) {
        ++g_fail;
        std::printf("FAIL: %s (got %d expected %d)\n", what, a, b);
    }
}

std::vector<uint32_t> tokens_from_text(const std::string& s) {
    // Deterministic toy tokenizer: byte values + 1 (zero reserved for pad).
    std::vector<uint32_t> v;
    v.reserve(s.size());
    for (unsigned char c : s) v.push_back(uint32_t(c) + 1u);
    return v;
}

std::string text_from_tokens(const uint32_t* t, int n) {
    std::string s;
    for (int i = 0; i < n; ++i) s.push_back(char(t[i] - 1u));
    return s;
}

void test_empty_and_edges() {
    MgSuffixDrafter d;
    uint32_t out[16] = {};
    expect_eq_int(d.propose(8, out), 0, "empty propose returns 0");
    expect_eq_int(d.last_order(), 0, "empty last_order 0");
    expect_eq_int(d.size(), 0, "empty size 0");

    d.append(42);
    expect_eq_int(d.size(), 1, "size after one append");
    expect_eq_int(d.propose(0, out), 0, "max_n=0 returns 0");
    expect_eq_int(d.propose(8, out), 0, "one token cannot propose");
    d.pop_back();
    expect_eq_int(d.size(), 0, "pop_back empties");
    d.pop_back();  // no-op on empty
    expect_eq_int(d.size(), 0, "pop_back on empty is safe");
    expect(d.tail(4).empty(), "tail empty");
}

void test_prose_and_repeats() {
    const std::string prose =
        "In a distant valley the river turned north, carrying autumn leaves past "
        "the old mill and through a quiet town where nobody remembered its name.";
    MgSuffixDrafter d;
    d.reserve(2048);
    auto p = tokens_from_text(prose);
    // Append unique prose then a fresh dissimilar suffix: in a non-repetitive
    // prompt we may still find short 2-gram coincidences, but never a high
    // order match, and never an 8-gram match.
    d.append_tokens(p);
    const std::string suffix = "xyzzy plugh";
    auto suf = tokens_from_text(suffix);
    d.append_tokens(suf);
    uint32_t out[16] = {};
    int n = d.propose(8, out);
    expect(d.last_order() == 0 || d.last_order() < 8,
           "prose + unique suffix has no 8-gram match");
    (void)n;

    // Repeated code block: second occurrence followed by its continuation.
    const std::string block =
        "def compute(x, y):\n"
        "    total = 0\n"
        "    for i in range(x):\n"
        "        total += i * y\n"
        "    return total\n";
    const std::string tail = "print(compute(3, 7))\n";
    MgSuffixDrafter c;
    c.reserve(4096);
    auto b = tokens_from_text(block);
    c.append_tokens(b);
    c.append_tokens(tokens_from_text(tail));
    // Re-append the code block but stop before the continuation line, then ask.
    c.append_tokens(b);
    int got = c.propose(15, out);
    expect(got > 0, "repeated code block proposes tokens");
    expect_eq_int(c.last_order(), 16, "repeated code block matches 16-gram");
    // The proposal continues with the previously seen `tail` bytes.
    std::string proposed = text_from_tokens(out, std::min(got, int(tail.size())));
    expect(tail.rfind(proposed, 0) == 0, "proposal matches historical continuation");
    expect(got == std::min(15, int(tail.size())), "proposal limited by max_n / history");

    // Edit diff: file lines edited and re-emitted; repeated hunk context.
    const std::string hunk =
        "    128 |   ret = ret + fmaf(c0, xv, c1 * xp);\n"
        "    129 |   dst = res + ret;\n"
        "    130 |   __syncthreads();\n";
    MgSuffixDrafter e;
    e.reserve(4096);
    auto h = tokens_from_text(hunk);
    e.append_tokens(h);
    e.append_tokens(tokens_from_text("--- edited marker ---\n"));
    e.append_tokens(h);
    int hn = e.propose(12, out);
    expect(hn > 0 && e.last_order() == 16, "edit hunk repeats match 16-gram");
    expect_eq_u32(out[0], uint32_t('-') + 1u, "edit hunk continues into marker");
    // Check exact continuation into the marker line.
    std::string hs = text_from_tokens(out, std::min(hn, 21));
    expect(std::string("--- edited marker ---\n").rfind(hs, 0) == 0,
           "edit hunk proposal continues into marker");
}

void test_order16_and_order8_fallbacks() {
    // Only an 8-gram repeat exists (different 8 tokens precede both copies), so
    // the order-16 hash must miss and the selector fallback ladder must land
    // on order 8 exactly.
    MgSuffixDrafter d;
    d.reserve(1024);
    for (uint32_t t = 100; t <= 107; ++t) d.append(t);
    for (uint32_t t = 200; t <= 207; ++t) d.append(t);
    for (uint32_t t = 300; t <= 304; ++t) d.append(t);  // continuation
    for (uint32_t t = 400; t <= 407; ++t) d.append(t);
    for (uint32_t t = 200; t <= 207; ++t) d.append(t);
    uint32_t out[16] = {};
    int n = d.propose(8, out);
    expect_eq_int(d.last_order(), 8, "order-8 fallback when only 8-gram repeats");
    expect_eq_int(n, 8, "order-8 proposal fills max_n from history");
    expect_eq_u32(out[0], 300, "order-8 fallback proposes exact continuation 0");
    expect_eq_u32(out[4], 304, "order-8 fallback proposes exact continuation 4");

    // A 16-token exact repeat is detected at order 16 and its continuation is
    // proposed from the most recent valid occurrence.
    MgSuffixDrafter s16;
    s16.reserve(1024);
    for (uint32_t t = 1000; t <= 1015; ++t) s16.append(t);
    for (uint32_t t = 2000; t <= 2004; ++t) s16.append(t);
    for (uint32_t t = 3000; t <= 3002; ++t) s16.append(t);
    for (uint32_t t = 1000; t <= 1015; ++t) s16.append(t);
    n = s16.propose(8, out);
    expect_eq_int(s16.last_order(), 16, "order-16 exact repeat detected");
    expect_eq_int(n, 8, "order-16 proposal fills max_n from history");
    expect_eq_u32(out[0], 2000, "order-16 continuation exact token 0");
    expect_eq_u32(out[4], 2004, "order-16 continuation exact token 4");
    expect_eq_u32(out[5], 3000, "order-16 continuation exact token 5");
    expect_eq_u32(out[6], 3001, "order-16 continuation exact token 6");
    expect_eq_u32(out[7], 3002, "order-16 continuation exact token 7");
}

void test_order_priority_and_pop() {
    MgSuffixDrafter d;
    // History: [1,2,3,4,5,6,7,8, 9,10, 1,2,3,4, 77, 1,2,3,4]
    const uint32_t seq[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2, 3, 4, 77, 1, 2, 3, 4};
    d.append_tokens(seq, sizeof(seq) / sizeof(seq[0]));
    uint32_t out[16] = {};
    int n = d.propose(8, out);
    expect_eq_int(d.last_order(), 4, "longest matching order is 4");
    expect(n >= 1, "4-gram proposes continuation");
    // Most recent occurrence of 1,2,3,4 is at tail start? last 4 tokens are 1,2,3,4
    // at positions 15..18, earlier occurrences at 0..3 and 10..13. Proposal comes
    // from position 10..13 continuation (77) or 0..3 continuation (5) depending
    // recency; latest is pos10 -> token at 14 = 77.
    expect_eq_u32(out[0], 77, "most recent valid occurrence chosen");
    // Pop back one token: suffix becomes 2,3,4 (no 4-gram match unless earlier);
    // should fall back cleanly.
    d.pop_back();
    n = d.propose(8, out);
    expect(n == 0 || d.last_order() < 4, "pop_back invalidates 4-gram match");
}

void test_pop_rollback_equivalence() {
    MgSuffixDrafter a;
    MgSuffixDrafter b;
    auto base = tokens_from_text("alpha beta gamma alpha beta gamma delta");
    a.append_tokens(base);
    b.append_tokens(base);
    // Simulate a speculative round appended then rolled back on both, then the
    // same true continuation appended; proposals must match.
    uint32_t draft[] = {900, 901, 902, 903};
    for (auto* d : {&a, &b}) d->append_tokens(draft, 4);
    for (int i = 0; i < 4; ++i) a.pop_back();
    for (auto* d : {&a, &b}) d->append_tokens(draft, 0);
    uint32_t true_cont[] = {500, 501, 502};
    a.append_tokens(true_cont, 3);
    b.append_tokens(true_cont, 3);
    uint32_t oa[16] = {}, ob[16] = {};
    int na = a.propose(8, oa);
    int nb = b.propose(8, ob);
    expect_eq_int(na, nb, "rolled-back drafter matches clean drafter count");
    for (int i = 0; i < std::min(na, nb); ++i)
        expect_eq_u32(oa[i], ob[i], "rolled-back drafter tokens match clean");
}

void test_256k_ring_and_timing() {
    constexpr int kCap = MgSuffixDrafter::kCapacity;
    MgSuffixDrafter d;
    d.set_window(kCap);
    d.reserve(size_t(kCap));
    // Fill with pseudo-random tokens (no 8-gram repetition expected in 256K
    // over a 65536-token space).
    std::mt19937 rng(1234567u);
    std::vector<uint32_t> buf(static_cast<size_t>(kCap));
    for (int i = 0; i < kCap; ++i) buf[size_t(i)] = rng() % 60000u + 1u;

    // Plant a unique 8-gram + continuation in the oldest quarter (will wrap).
    const uint32_t pat[8] = {70001, 70002, 70003, 70004, 70005, 70006, 70007, 70008};
    const uint32_t cont[7] = {71001, 71002, 71003, 71004, 71005, 71006, 71007};
    const int pat_pos = kCap / 4;
    for (int i = 0; i < 8; ++i) buf[size_t(pat_pos + i)] = pat[i];
    for (int i = 0; i < 7; ++i) buf[size_t(pat_pos + 8 + i)] = cont[i];

    d.append_tokens(buf.data(), buf.size());
    expect_eq_int(d.size(), kCap, "ring reaches 256K capacity");

    // Append the pattern again at the tail; old occurrence must survive and be
    // found with its original continuation (ring wrapped 0 times, but oldest
    // quarter is > 131072 tokens behind so window must span capacity).
    d.append_tokens(pat, 8);
    uint32_t out[16] = {};
    int n = d.propose(7, out);
    expect_eq_int(d.last_order(), 8, "256K history finds planted 8-gram");
    expect_eq_int(n, 7, "256K history returns planted continuation length");
    for (int i = 0; i < 7; ++i)
        expect_eq_u32(out[i], cont[i], "256K history continuation exact");

    // Wrap: append 300K more tokens, then re-plant pattern near the current
    // tail (the old occurrence is evicted; hash entries are stale and must be
    // rejected by ring comparison without false proposals).
    std::vector<uint32_t> more(static_cast<size_t>(kCap + 50000));
    for (size_t i = 0; i < more.size(); ++i) more[i] = rng() % 60000u + 1u;
    d.append_tokens(more.data(), more.size());
    expect_eq_int(d.size(), kCap, "ring still reports 256K after wrap");
    // Plant a fresh occurrence in the last 1K tokens with unique continuation.
    const uint32_t pat2[8] = {80001, 80002, 80003, 80004, 80005, 80006, 80007, 80008};
    const uint32_t cont2[3] = {81001, 81002, 81003};
    d.append_tokens(pat2, 8);
    d.append_tokens(cont2, 3);
    d.append_tokens(pat2, 8);
    n = d.propose(3, out);
    expect_eq_int(d.last_order(), 8, "post-wrap finds fresh 8-gram");
    expect_eq_int(n, 3, "post-wrap returns fresh continuation");
    for (int i = 0; i < 3; ++i)
        expect_eq_u32(out[i], cont2[i], "post-wrap continuation exact");

    // Timing: average propose() over a full 256K history.
    constexpr int kIters = 2000;
    auto t0 = std::chrono::steady_clock::now();
    volatile int sink = 0;
    for (int i = 0; i < kIters; ++i) {
        sink += d.propose(7, out);
        d.pop_back();
        d.append(pat2[7]);
    }
    auto t1 = std::chrono::steady_clock::now();
    const double us =
        std::chrono::duration<double, std::micro>(t1 - t0).count() / double(kIters);
    std::printf("measured 256K suffix lookup (propose+pop+append): %.3f us/lookup\n", us);
    expect(us < 20.0, "256K suffix lookup mean < 20 us");
    (void)sink;
}

void test_selector() {
    MgSpecSelectorConfig cfg;
    MgSpecSelector sel(cfg);
    MgSuffixDrafter suf;
    suf.reserve(8192);

    // Build a history ending with a long 8-gram pattern occurrence.
    auto pat = tokens_from_text("    total += i * y\n");
    auto cont = tokens_from_text("    return total\n");
    suf.append_tokens(pat);
    for (int r = 0; r < 4; ++r) {
        suf.append_tokens(cont);
        suf.append_tokens(tokens_from_text("print(compute(3, 7))\n"));
        suf.append_tokens(pat);
    }
    uint32_t props[16] = {};
    auto d0 = sel.choose(suf, 15, props);
    expect(d0.suffix_proposals > 0, "selector sees suffix proposals");
    expect(d0.suffix_order == 16, "selector detects strong 16-gram");
    // No DFlash rounds yet -> suffix-only on strong repetition is allowed.
    expect(d0.mode == MgSpecMode::Suffix,
           "selector skips DFlash on strong suffix repetition (no history)");

    // Give DFlash high EMA and suffix low EMA -> strong suffix still hybrids
    // or suffix-only depending on comparison. With dflash 8 accepted and suffix
    // 1 accepted, suffix_better is false unless dflash unhealthy -> hybrid.
    for (int i = 0; i < 6; ++i) sel.note_round(MgSpecMode::DFlash, 15, 12);
    sel.note_round(MgSpecMode::Suffix, 8, 1);
    sel.reset();
    for (int i = 0; i < 6; ++i) sel.note_round(MgSpecMode::DFlash, 15, 12);
    // Fresh selector with no suffix rounds + strong suffix: suffix_better uses
    // suffix_rounds_ == 0 -> true (first probe). Verify then with suffix EMA
    // recorded poorly it switches to Hybrid.
    auto d1 = sel.choose(suf, 15, props);
    expect(d1.mode == MgSpecMode::Suffix || d1.mode == MgSpecMode::Hybrid,
           "first strong suffix probes suffix/hybrid");
    sel.note_round(MgSpecMode::Suffix, 8, 1);
    auto d2 = sel.choose(suf, 15, props);
    expect(d2.mode == MgSpecMode::Hybrid,
           "suffix EMA worse than DFlash -> hybrid instead of suffix-only");

    // Without strong suffix (short 4-gram match only) and healthy DFlash ->
    // DFlash mode (the selector must not skip the DFlash 16-column block).
    MgSuffixDrafter fresh;
    for (uint32_t t = 1001; t <= 1009; ++t) fresh.append(t);
    const uint32_t quad[4] = {2001, 2002, 2003, 2004};
    const uint32_t cont4[3] = {7001, 7002, 7003};
    fresh.append_tokens(quad, 4);
    fresh.append_tokens(cont4, 3);
    fresh.append_tokens(quad, 4);
    uint32_t p2[16] = {};
    auto d3 = sel.choose(fresh, 15, p2);
    expect(d3.mode == MgSpecMode::DFlash, "non-strong suffix uses DFlash");
    expect_eq_int(d3.suffix_order, 4, "non-strong case matches 4-gram only");
    expect(d3.suffix_proposals == 0,
           "low-order suffix proposals gated when DFlash EMA is healthy");

    // Hybrid override helper.
    uint32_t draft[15];
    for (int i = 0; i < 15; ++i) draft[i] = uint32_t(100 + i);
    uint32_t sp[4] = {900, 901, 902, 903};
    MgSpecSelector::apply_hybrid(draft, 15, sp, 4, 2);
    expect_eq_u32(draft[0], 900, "hybrid overrides slot 0");
    expect_eq_u32(draft[1], 901, "hybrid overrides slot 1");
    expect_eq_u32(draft[2], 102, "hybrid stops at max_slots");

    // M4 hybrid policy: a short exact match (8 tokens, no longer contiguous
    // suffix) must NOT override a healthy DFlash block even though the 8-gram
    // hash matches and produces proposals.
    {
        MgSuffixDrafter shortd;
        shortd.reserve(4096);
        for (uint32_t t = 901; t <= 909; ++t) shortd.append(t);
        for (uint32_t t = 1001; t <= 1008; ++t) shortd.append(t);  // 8-token pattern
        for (uint32_t t = 2001; t <= 2003; ++t) shortd.append(t);  // continuation
        for (uint32_t t = 911; t <= 919; ++t) shortd.append(t);    // different prefix
        for (uint32_t t = 1001; t <= 1008; ++t) shortd.append(t);  // suffix pattern
        uint32_t p3[16] = {};
        auto dshort = sel.choose(shortd, 15, p3);
        expect_eq_int(shortd.last_match_len(), 8, "short 8-gram match reports length 8");
        expect_eq_int(dshort.suffix_order, 8, "short case still matches order 8");
        expect(dshort.mode == MgSpecMode::DFlash,
               "short 8-gram match does not override healthy DFlash");
        expect_eq_int(dshort.suffix_proposals, 0,
                      "short-match proposals gated when DFlash healthy");
    }
    // M4 hybrid policy: an exact long match (>= 12 contiguous tokens) does
    // override the healthy DFlash block (Hybrid mode).
    {
        MgSuffixDrafter longd;
        longd.reserve(4096);
        for (uint32_t t = 3001; t <= 3005; ++t) longd.append(t);
        for (uint32_t t = 4001; t <= 4016; ++t) longd.append(t);  // 16-token block
        for (uint32_t t = 5001; t <= 5003; ++t) longd.append(t);
        for (uint32_t t = 3011; t <= 3015; ++t) longd.append(t);
        for (uint32_t t = 4001; t <= 4016; ++t) longd.append(t);  // repeated block
        uint32_t p4[16] = {};
        auto dlong = sel.choose(longd, 15, p4);
        expect_eq_int(longd.last_match_len(), 16, "long match reports exact length 16");
        expect(dlong.suffix_proposals >= 8, "long match produces full proposal set");
        expect(dlong.mode == MgSpecMode::Hybrid,
               "long match >=12 overrides healthy DFlash via Hybrid");
    }
}

void test_lossless_rejection() {
    // Greedy exact equality.
    expect(mg_greedy_accept(42, 42), "greedy accepts equal token");
    expect(!mg_greedy_accept(42, 43), "greedy rejects different token");

    // V=4 distributions p (target), q (draft).
    const float p[4] = {0.40f, 0.30f, 0.20f, 0.10f};
    const float q[4] = {0.25f, 0.25f, 0.25f, 0.25f};
    // q(x)=0.25 for all; p(0)=0.4 -> ratio 1.6 -> accept for any u<=1.
    auto r0 = mg_reject_sample(p, q, 4, 0, 0.99, 0.5);
    expect(r0.accepted && r0.token == 0, "rejection accepts when p/q >= 1");
    // p(3)=0.1/q(3)=0.25=0.4 -> accept iff u_accept <= 0.4.
    auto r3a = mg_reject_sample(p, q, 4, 3, 0.39, 0.5);
    expect(r3a.accepted && r3a.token == 3, "rejection accepts within p/q");
    auto r3b = mg_reject_sample(p, q, 4, 3, 0.41, 0.0);
    expect(!r3b.accepted, "rejection rejects above p/q");
    // Residual = max(0, p-q) = {0.15,0.05,0,0}, normalized {0.75,0.25,0,0}.
    // u_sample=0.1 -> token 0; u_sample=0.8 -> token 1.
    auto rr0 = mg_reject_sample(p, q, 4, 3, 0.9, 0.1);
    expect(!rr0.accepted && rr0.token == 0, "residual picks token 0 at u=0.1");
    auto rr1 = mg_reject_sample(p, q, 4, 3, 0.9, 0.8);
    expect(!rr1.accepted && rr1.token == 1, "residual picks token 1 at u=0.8");
    // Symmetry: when p == q, all drafts accepted with prob 1.
    for (uint32_t x = 0; x < 4; ++x) {
        auto r = mg_reject_sample(p, p, 4, x, 0.999999, 0.5);
        expect(r.accepted && r.token == x, "p==q always accepts");
    }
    // Statistical check: exact distribution recovery on a toy target.
    std::mt19937 rng(99);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    const int trials = 20000;
    const float qq[4] = {0.4f, 0.3f, 0.2f, 0.1f};
    const float pp[4] = {0.1f, 0.2f, 0.3f, 0.4f};
    double counts[4] = {0, 0, 0, 0};
    for (int i = 0; i < trials; ++i) {
        // Sample draft token from q.
        const double u = u01(rng);
        uint32_t x = 0;
        double acc = 0.0;
        for (; x < 4; ++x) {
            acc += qq[x];
            if (u <= acc) break;
        }
        if (x >= 4) x = 3;
        auto r = mg_reject_sample(pp, qq, 4, x, u01(rng), u01(rng));
        counts[r.token] += 1.0;
    }
    for (int i = 0; i < 4; ++i) {
        const double got = counts[i] / double(trials);
        expect(std::fabs(got - double(pp[i])) < 0.015,
               "rejection recovers target distribution");
    }
}

void test_sparse_spec_distribution() {
    // M8 Rank 2: exact distribution preservation of sparse-q speculative
    // rejection (DFlash-2 top-16 proposal) vs direct target sampling.
    // The toy target has 16 tokens; the draft proposal covers only 8 of them
    // (including one outside the target's top-k/top-p support and missing
    // several target tokens), exercising both p > q and q > 0/p == 0 paths.
    auto build_dist = [](const std::vector<double>& logits, double T, int top_k,
                         double top_p, const std::vector<int>& allow, uint32_t* ids,
                         double* probs) -> int {
        struct Item {
            int id;
            double score;
        };
        std::vector<Item> items;
        for (size_t i = 0; i < logits.size(); ++i) {
            if (!allow.empty() &&
                std::find(allow.begin(), allow.end(), int(i)) == allow.end()) {
                continue;
            }
            items.push_back({int(i), logits[i]});
        }
        std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
            if (a.score != b.score) return a.score > b.score;
            return a.id < b.id;
        });
        int k = top_k > 0 ? std::min<int>(top_k, int(items.size())) : int(items.size());
        items.resize(size_t(k));
        const double mx = items.empty() ? 0.0 : items[0].score;
        std::vector<double> p(items.size());
        double s = 0.0;
        for (size_t i = 0; i < items.size(); ++i) {
            p[i] = std::exp((items[i].score - mx) / T);
            s += p[i];
        }
        for (double& v : p) v /= s;
        size_t keep = items.size();
        if (top_p > 0.0 && top_p < 1.0) {
            double acc = 0.0;
            keep = 0;
            for (size_t i = 0; i < p.size(); ++i) {
                acc += p[i];
                ++keep;
                if (acc >= top_p) break;
            }
            keep = std::max<size_t>(1, keep);
            double s2 = 0.0;
            for (size_t i = 0; i < keep; ++i) s2 += p[i];
            for (size_t i = 0; i < keep; ++i) p[i] /= s2;
        }
        const int n = int(keep);
        for (int i = 0; i < n; ++i) {
            ids[i] = uint32_t(items[size_t(i)].id);
            probs[i] = p[size_t(i)];
        }
        return n;
    };

    const double temps[2] = {0.7, 1.0};
    for (double T : temps) {
        std::vector<double> lp(16), lq(16);
        for (int i = 0; i < 16; ++i) {
            lp[size_t(i)] = 0.35 * double((i * 7 + 3) % 11) - 1.4 * (i == 4 ? 1.0 : 0.0) +
                            0.12 * double(i);
            lq[size_t(i)] = lp[size_t(i)] + 0.22 * double((i * 5 + 1) % 7 - 3);
        }
        uint32_t p_ids[16];
        double p_probs[16];
        const int p_n = build_dist(lp, T, 12, 0.95, {}, p_ids, p_probs);
        MgSparseDraft q;
        {
            // Draft candidates: 8 indices, none merged; includes id 15 which the
            // target support may exclude, and omits several target tokens.
            const int cand[8] = {0, 1, 2, 3, 5, 6, 10, 15};
            std::vector<double> allowed_logits(16, -1e9);
            for (int c : cand) allowed_logits[size_t(c)] = lq[size_t(c)];
            uint32_t q_ids[16];
            double q_probs[16];
            const int q_n = build_dist(allowed_logits, T, 8, 0.95,
                                       {0, 1, 2, 3, 5, 6, 10, 15}, q_ids, q_probs);
            double s = 0.0;
            for (int i = 0; i < q_n; ++i) s += q_probs[i];
            for (int i = 0; i < q_n; ++i) q.add(q_ids[i], q_probs[i] / s);
        }
        std::mt19937_64 rng(0x5EED1234ull + uint64_t(T * 100.0));
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        const int trials = 100000;
        std::vector<double> cnt_plain(16, 0.0), cnt_spec(16, 0.0);
        // Direct target sampling from p.
        for (int t = 0; t < trials; ++t) {
            const double u = u01(rng);
            double acc = 0.0;
            int pick = p_n - 1;
            for (int i = 0; i < p_n; ++i) {
                acc += p_probs[i];
                if (u <= acc) {
                    pick = i;
                    break;
                }
            }
            cnt_plain[p_ids[pick]] += 1.0;
        }
        // Sparse-q speculative sampling: draft from q, exact p/q accept or
        // residual resample.
        const double qsum = q.sum();
        for (int t = 0; t < trials; ++t) {
            const double ud = u01(rng);
            double acc = 0.0;
            uint32_t draft = q.ids[q.n - 1];
            for (int i = 0; i < q.n; ++i) {
                acc += q.probs[i] / qsum;
                if (ud <= acc) {
                    draft = q.ids[i];
                    break;
                }
            }
            const double ua = u01(rng);
            const double us = u01(rng);
            const MgRejectResult r = mg_reject_sample_sparse(p_ids, p_probs, p_n, q, draft,
                                                             ua, us);
            cnt_spec[r.token] += 1.0;
        }
        double tvd = 0.0;
        double max_dev = 0.0;
        double chi2 = 0.0;
        int df = 0;
        for (int i = 0; i < 16; ++i) {
            const double ep = cnt_plain[size_t(i)];
            const double es = cnt_spec[size_t(i)];
            tvd += 0.5 * std::fabs(ep - es) / double(trials);
            max_dev = std::max(max_dev, std::fabs(ep - es) / double(trials));
            const double expct = 0.5 * (ep + es);
            if (expct > 5.0) {
                const double d = ep - es;
                chi2 += d * d / expct;
                ++df;
            }
        }
        std::printf("measured sparse-spec T=%.1f: TVD=%.5f max_abs_dev=%.5f chi2=%.2f df=%d "
                    "(%d trials)\n",
                    T, tvd, max_dev, chi2, df, trials);
        expect(tvd < 0.01, "sparse spec distribution TVD < 0.01");
        expect(max_dev < 0.006, "sparse spec per-token deviation < 0.006");
        expect(chi2 < double(df) * 2.5 + 30.0, "sparse spec chi-square plausible");
        expect(p_n > 0 && q.n > 0, "toy distributions non-empty");
    }
}

void test_window_and_exact_timing_smoke() {
    MgSuffixDrafter d;
    d.set_window(64);
    auto pat = tokens_from_text("0123456789ABCDEF");
    d.append_tokens(pat);
    d.append_tokens(tokens_from_text("_fill_"));
    for (int i = 0; i < 80; ++i) d.append(uint32_t(1000 + i));
    d.append_tokens(pat);
    uint32_t out[16] = {};
    int n = d.propose(4, out);
    expect(n == 0, "window excludes occurrence older than window");
}

}  // namespace

int main() {
    test_empty_and_edges();
    test_prose_and_repeats();
    test_order16_and_order8_fallbacks();
    test_order_priority_and_pop();
    test_pop_rollback_equivalence();
    test_256k_ring_and_timing();
    test_selector();
    test_lossless_rejection();
    test_sparse_spec_distribution();
    test_window_and_exact_timing_smoke();
    std::printf("test_mg_suffix: %d checks, %d failures\n", g_checks, g_fail);
    if (g_fail == 0) std::printf("TEST_MG_SUFFIX: PASS\n");
    else std::printf("TEST_MG_SUFFIX: FAIL\n");
    return g_fail == 0 ? 0 : 1;
}
