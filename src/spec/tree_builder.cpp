#include "spec/tree_builder.h"

#include "runtime/dflash2.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <queue>
#include <vector>

namespace q4 {
namespace {

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct TempNode {
    int parent = -1;
    int depth = 0;
    uint32_t token = 0;
    double joint = 0.0;
    int child_count = 0;
    int rank = 0;  // candidate k it was chosen from
};

struct FrontierCand {
    double joint = 0.0;
    int parent = -1;
    int depth = 0;
    uint32_t token = 0;
    int rank = 0;
};

// P5B-3B confidence-gated tree branching: a side candidate at draft position
// `pos` is only added when the position's primary (top-1) token probability is
// below TreeEvictParams::conf_gate (default 0.85), or when the side branch's
// own path log-probability beats the deepest node of the greedy full-depth
// chain. High-confidence stretches therefore keep the full depth-(Tmax-1)
// chain (no depth stolen by branches), while uncertain positions branch
// normally. max_branch_points is bounded by 4 (GDN tree branch scratch).
constexpr double kConfidenceGateP1 = 0.85;
constexpr int kMaxBranchPoints = 4;

struct CandCmp {
    bool operator()(const FrontierCand& a, const FrontierCand& b) const {
        if (a.joint != b.joint) return a.joint < b.joint;  // max joint on top
        if (a.parent != b.parent) return a.parent > b.parent;
        if (a.rank != b.rank) return a.rank > b.rank;
        return a.token > b.token;
    }
};
struct TreeScratch {
    // P8A O6: transposed [npos][kRank][16] f32 codebook rows so the AVX-512
    // dot product runs 16 candidate lanes in parallel (bit-exact r order).
    std::vector<float> succ_t;
    std::vector<uint8_t> succ_valid;
};

thread_local TreeScratch g_scratch;

// P5K-2A calibrated acceptance probability for a tree node whose draft joint
// probability is p: clamp(alpha * p^beta, 0, 1).
inline double evict_cal_prob(double p, const TreeEvictParams& ev) {
    if (!(p > 0.0)) return 0.0;
    double c = ev.alpha * std::pow(p, ev.beta);
    if (!(c > 0.0)) return 0.0;
    if (c > 1.0) return 1.0;
    return c;
}

// Builds the best-first frontier in creation order: nodes[0] is the anchor
// root, and nodes[1..] are popped from the max joint-probability frontier, so
// their joint log-probabilities are non-increasing and every prefix
// nodes[0..k-1] is the optimal k-node tree of the gated frontier.
int build_frontier_nodes(const DFlash2Gpu& df, uint32_t anchor, int npos, int Tmax,
                         const int32_t* cand_ids, const float* unary, const float* h_proj,
                         const TreeEvictParams& ev, std::vector<TempNode>& nodes) {
    constexpr int kRank = dflash2::kRank;
    constexpr int kTopK = dflash2::kTopK;
    const double conf_gate = ev.conf_gate >= 0.0 ? ev.conf_gate : kConfidenceGateP1;
    int max_branch = ev.max_branch_points;
    if (max_branch < 0) max_branch = 0;
    if (max_branch > kMaxBranchPoints) max_branch = kMaxBranchPoints;

    TreeScratch& sc = g_scratch;
    const size_t cache_elems = size_t(npos) * size_t(kRank) * size_t(kTopK);
    sc.succ_t.resize(cache_elems);
    sc.succ_valid.assign(size_t(npos) * size_t(kTopK), 0);

    // Precompute the candidate successor codebook rows (BF16 -> f32) once,
    // transposed [pos][r][k] for 16-lane AVX-512 dot products.
    for (int pos = 0; pos < npos; ++pos) {
        const uint32_t vm = dflash2_selector_gather_t(
            df.succ_cb, cand_ids + pos * kTopK, dflash2::kVocab,
            sc.succ_t.data() + size_t(pos) * size_t(kRank) * size_t(kTopK));
        for (int k = 0; k < kTopK; ++k)
            sc.succ_valid[size_t(pos) * kTopK + size_t(k)] = uint8_t((vm >> k) & 1u);
    }

    // P8A O6: cache the greedy-chain eval per position (pure function; the
    // node expansion re-evaluates the chain token at the same pos).
    struct ChainCache {
        uint32_t token = 0xffffffffu;
        float scores[kTopK];
        uint8_t ok[kTopK];
        double logz = 0.0;
        bool valid = false;
    };
    ChainCache chain_cache[8];

    // Evaluates the selector's top-16 candidate distribution for `token` at
    // draft position `pos`: fills scores[k] (unary + successor dot product)
    // and ok[k], returning log-softmax normalizer logZ (NaN when no valid
    // candidates). Pure function of the codebooks + selector outputs; the
    // greedy chain precomputation and node expansion share it so the primary
    // token probability p_top1 is identical in both.
    auto eval_candidates = [&](uint32_t token, int pos, float* scores, uint8_t* ok) -> double {
        if (pos >= 0 && pos < 8 && chain_cache[pos].valid &&
            chain_cache[pos].token == token) {
            std::memcpy(scores, chain_cache[pos].scores, sizeof(float) * kTopK);
            std::memcpy(ok, chain_cache[pos].ok, sizeof(uint8_t) * kTopK);
            return chain_cache[pos].logz;
        }
        const uint16_t* prow = df.pred_cb + size_t(token) * kRank;
        const float* hp = h_proj + size_t(pos) * kRank;
        alignas(64) float pvec[kRank];
        alignas(64) float acc16[kTopK];
        dflash2_selector_pvec(prow, hp, pvec);
        dflash2_selector_dot16(
            pvec, sc.succ_t.data() + size_t(pos) * size_t(kRank) * size_t(kTopK), acc16);
        for (int k = 0; k < kTopK; ++k) {
            const int cidx = pos * kTopK + k;
            const int32_t cand = cand_ids[cidx];
            uint8_t good = sc.succ_valid[size_t(cidx)];
            if (good) {
                for (int j = 0; j < k; ++j) {
                    if (ok[j] && cand_ids[pos * kTopK + j] == cand) {
                        good = 0;
                        break;
                    }
                }
            }
            ok[k] = good;
            if (!good) {
                scores[k] = -std::numeric_limits<float>::infinity();
                continue;
            }
            scores[k] = unary[cidx] + acc16[k];
        }
        double mx = -std::numeric_limits<double>::infinity();
        for (int k = 0; k < kTopK; ++k)
            if (ok[k]) mx = std::max(mx, double(scores[k]));
        if (!std::isfinite(mx)) return std::numeric_limits<double>::quiet_NaN();
        double sum = 0.0;
        for (int k = 0; k < kTopK; ++k)
            if (ok[k]) sum += std::exp(double(scores[k]) - mx);
        if (!(sum > 0.0)) return std::numeric_limits<double>::quiet_NaN();
        return mx + std::log(sum);
    };

    // Greedy full-depth chain (root + up to Tmax-1 top-1 continuations): its
    // deepest node's log-probability is the confidence threshold for side
    // branches on confident positions.
    const int max_chain_depth = std::min(npos, Tmax - 1);
    double chain_logp = 0.0;
    {
        uint32_t tok = anchor;
        float scores[kTopK];
        uint8_t ok[kTopK];
        for (int pos = 0; pos < max_chain_depth; ++pos) {
            const double logz = eval_candidates(tok, pos, scores, ok);
            if (pos < 8) {
                chain_cache[pos].token = tok;
                std::memcpy(chain_cache[pos].scores, scores, sizeof(float) * kTopK);
                std::memcpy(chain_cache[pos].ok, ok, sizeof(uint8_t) * kTopK);
                chain_cache[pos].logz = logz;
                chain_cache[pos].valid = true;
            }
            if (!std::isfinite(logz)) break;
            int best_k = -1;
            for (int k = 0; k < kTopK; ++k) {
                if (!ok[k]) continue;
                if (best_k < 0 || scores[k] > scores[best_k]) best_k = k;
            }
            if (best_k < 0) break;
            chain_logp += double(scores[best_k]) - logz;
            tok = uint32_t(cand_ids[pos * kTopK + best_k]);
        }
    }

    nodes.clear();
    nodes.reserve(size_t(Tmax));
    std::priority_queue<FrontierCand, std::vector<FrontierCand>, CandCmp> heap;

    auto push_children = [&](int node_idx) {
        const TempNode& nd = nodes[size_t(node_idx)];
        const int pos = nd.depth;  // draft position index 0..npos-1
        if (pos >= npos) return;
        float scores[kTopK];
        uint8_t ok[kTopK];
        const double logz = eval_candidates(nd.token, pos, scores, ok);
        if (!std::isfinite(logz)) return;
        int best_k = -1;
        for (int k = 0; k < kTopK; ++k) {
            if (!ok[k]) continue;
            if (best_k < 0 || scores[k] > scores[best_k]) best_k = k;
        }
        if (best_k < 0) return;
        const double p_top1 = std::exp(double(scores[best_k]) - logz);
        const bool low_conf = p_top1 < conf_gate;
        for (int k = 0; k < kTopK; ++k) {
            if (!ok[k]) continue;
            FrontierCand c;
            c.joint = nd.joint + (double(scores[k]) - logz);
            if (k != best_k && !low_conf && !(c.joint > chain_logp)) continue;
            c.parent = node_idx;
            c.depth = nd.depth + 1;
            c.token = uint32_t(cand_ids[pos * kTopK + k]);
            c.rank = k;
            heap.push(c);
        }
    };

    // Root node 0 = anchor at depth 0.
    {
        TempNode root;
        root.parent = -1;
        root.depth = 0;
        root.token = anchor;
        root.joint = 0.0;
        root.child_count = 0;
        root.rank = 0;
        nodes.push_back(root);
        push_children(0);
    }

    int branch_count = 0;
    while (int(nodes.size()) < Tmax && !heap.empty()) {
        FrontierCand c = heap.top();
        heap.pop();
        const int pc = c.parent;
        const int cc = nodes[size_t(pc)].child_count;
        if (cc >= 1) {
            // Adding a second child creates a new branch point; a third or
            // later child reuses an existing branch point.
            if (cc == 1 && branch_count >= max_branch) continue;
        }
        if (c.depth > npos) continue;
        TempNode nd;
        nd.parent = pc;
        nd.depth = c.depth;
        nd.token = c.token;
        nd.joint = c.joint;
        nd.child_count = 0;
        nd.rank = c.rank;
        const int idx = int(nodes.size());
        nodes.push_back(nd);
        nodes[size_t(pc)].child_count += 1;
        if (nodes[size_t(pc)].child_count == 2) ++branch_count;
        if (nd.depth < npos) push_children(idx);
    }
    return int(nodes.size());
}

// Emits the DFS-preorder TreePlan for the first `n_out` frontier nodes
// (nodes[0..n_out-1], which are ancestor-closed because parent < child).
void finalize_plan_from_nodes(const std::vector<TempNode>& nodes, int n_out, TreePlan& out) {
    const int n = n_out;
    std::vector<std::vector<int>> kids(static_cast<size_t>(n));
    for (int i = 1; i < n; ++i) kids[size_t(nodes[size_t(i)].parent)].push_back(i);
    for (int i = 0; i < n; ++i) {
        std::sort(kids[size_t(i)].begin(), kids[size_t(i)].end(), [&](int a, int b) {
            if (nodes[size_t(a)].joint != nodes[size_t(b)].joint)
                return nodes[size_t(a)].joint > nodes[size_t(b)].joint;
            if (nodes[size_t(a)].rank != nodes[size_t(b)].rank)
                return nodes[size_t(a)].rank < nodes[size_t(b)].rank;
            if (nodes[size_t(a)].token != nodes[size_t(b)].token)
                return nodes[size_t(a)].token < nodes[size_t(b)].token;
            return a < b;
        });
    }
    // DFS preorder mapping.
    std::vector<int> preorder;
    preorder.reserve(size_t(n));
    std::vector<int> out_idx(size_t(n), -1);
    std::function<void(int)> dfs = [&](int t) {
        out_idx[size_t(t)] = int(preorder.size());
        preorder.push_back(t);
        for (int c : kids[size_t(t)]) dfs(c);
    };
    dfs(0);

    out = TreePlan{};
    out.n_nodes = n;
    out.is_suffix = false;
    for (int i = 0; i < n; ++i) {
        const TempNode& nd = nodes[size_t(preorder[size_t(i)])];
        out.node_ids[i] = nd.token;
        out.depth[i] = int8_t(nd.depth);
        out.node_logp[i] = nd.joint;
        if (nd.parent < 0) {
            out.parent[i] = -1;
            out.mask[i] = uint16_t(1u << i);
        } else {
            const int pi = out_idx[size_t(nd.parent)];
            out.parent[i] = int8_t(pi);
            out.mask[i] = uint16_t(out.mask[pi] | uint16_t(1u << i));
        }
        out.max_depth = std::max(out.max_depth, int(nd.depth));
    }
    // Branch slots in preorder node order.
    out.n_branch = 0;
    int save_slot_of_parent[16];
    for (int i = 0; i < 16; ++i) save_slot_of_parent[i] = -1;
    for (int i = 0; i < n; ++i) {
        int cc = 0;
        for (int j = i + 1; j < n; ++j)
            if (int(out.parent[j]) == i) ++cc;
        if (cc >= 2) {
            out.save_slot[i] = int8_t(out.n_branch);
            save_slot_of_parent[i] = out.n_branch;
            ++out.n_branch;
        } else {
            out.save_slot[i] = -1;
        }
        out.load_slot[i] = -1;
    }
    for (int i = 1; i < n; ++i) {
        const int p = int(out.parent[i]);
        if (i == p + 1) {
            out.load_slot[i] = -1;  // first child directly follows its parent
        } else {
            out.load_slot[i] = int8_t(save_slot_of_parent[p]);
        }
    }
    for (int i = n; i < 16; ++i) {
        out.node_ids[i] = 0;
        out.parent[i] = -1;
        out.depth[i] = 0;
        out.mask[i] = 0;
        out.save_slot[i] = -1;
        out.load_slot[i] = -1;
        out.node_logp[i] = 0.0;
    }
}

}  // namespace

void build_dflash_tree(const DFlash2Gpu& df, uint32_t anchor, int npos, int Tmax,
                       const int32_t* cand_ids, const float* unary, const float* h_proj,
                       const TreeEvictParams& ev, TreePlan& out) {
    out = TreePlan{};
    if (!df.pred_cb || !df.succ_cb || npos <= 0 || Tmax <= 1 || Tmax > 16) {
        const uint32_t tok = anchor;
        build_chain_plan(&tok, 1, Tmax, false, out);
        return;
    }
    if (npos > dflash2::kDraft) npos = dflash2::kDraft;

    std::vector<TempNode> nodes;
    const int n =
        build_frontier_nodes(df, anchor, npos, Tmax, cand_ids, unary, h_proj, ev, nodes);
    if (n < Tmax) {
        // Deterministic safety fallback (no valid candidates beyond the
        // greedy chain): pad to Tmax as a linear chain repeating the anchor.
        build_chain_plan(&anchor, 1, Tmax, false, out);
        return;
    }
    finalize_plan_from_nodes(nodes, n, out);
}

int build_dflash_tree_evict(const DFlash2Gpu& df, uint32_t anchor, int npos, int Tmax,
                            int start, const int32_t* cand_ids, const float* unary,
                            const float* h_proj, const TreeEvictParams& ev, TreePlan& out) {
    out = TreePlan{};
    if (!df.pred_cb || !df.succ_cb || npos <= 0 || Tmax <= 1 || Tmax > 16) {
        const uint32_t tok = anchor;
        build_chain_plan(&tok, 1, Tmax, false, out);
        return out.n_nodes;
    }
    if (npos > dflash2::kDraft) npos = dflash2::kDraft;

    std::vector<TempNode> nodes;
    const int n =
        build_frontier_nodes(df, anchor, npos, Tmax, cand_ids, unary, h_proj, ev, nodes);
    if (n < 4) {
        // Frontier too small for the smallest candidate T=4: deterministic
        // Tmax chain fallback (also guarantees the captured T=8 graph exists).
        build_chain_plan(&anchor, 1, Tmax, false, out);
        return out.n_nodes;
    }

    // Frontier nodes are in non-increasing joint log-probability order, so
    // E[tok(k)] = 1 + sum_{i=1..k-1} cal(exp(nodes[i].joint)) for the k-node
    // prefix. Evaluate the candidate graph sizes {4, 8} (the T>=4 MMA verify
    // path; T=1 is excluded because its FP32 GEMV path diverges numerically).
    static constexpr int kCandK[2] = {4, 8};
    double e_tok[9] = {};
    {
        double sum = 1.0;
        int next = 1;
        for (int ci = 0; ci < 2; ++ci) {
            const int k = kCandK[ci];
            if (k > n || k > Tmax) continue;
            while (next <= k - 1) {
                const double p = std::exp(nodes[size_t(next)].joint);
                sum += evict_cal_prob(p, ev);
                ++next;
            }
            e_tok[k] = sum;
        }
    }

    int chosen = -1;
    double best_score = -1.0;
    double s4 = 0.0;
    for (int ci = 0; ci < 2; ++ci) {
        const int k = kCandK[ci];
        if (k > n || k > Tmax) continue;
        const bool hi = (((start + k) >> 2) > (Qwen4Config::kIndexerBudget / 4));
        const double c_verify = hi ? ev.c_verify_hi[k] : ev.c_verify[k];
        const double cost = ev.c_draft + c_verify;
        if (!(cost > 0.0)) continue;
        const double score = e_tok[k] / cost;
        if (k == 4) s4 = score;
        // Wave 7A 1-Policy: optional T=8 score margin over T=4.
        if (k == 8 && ev.t8_min_ratio > 1.0 && s4 > 0.0 &&
            score < s4 * ev.t8_min_ratio)
            continue;
        if (score > best_score) {
            best_score = score;
            chosen = k;
        }
    }
    if (chosen < 0) chosen = 4;
    if (chosen == 4 && npos >= 3) {
        // P7C-4: when adaptive sizing picks T=4, rebuild the optimal 4-node
        // tree with the Tsel=3 / Tmax=4 shape (identical to fixed T=4) instead
        // of truncating the 8-node frontier, whose branching layout differs.
        TreePlan p4;
        build_dflash_tree(df, anchor, 3, 4, cand_ids, unary, h_proj, ev, p4);
        if (p4.n_nodes == 4) {
            out = p4;
            return 4;
        }
    }
    finalize_plan_from_nodes(nodes, chosen, out);
    return chosen;
}

void build_chain_plan(const uint32_t* node_tokens, int n_tokens, int Tmax, bool is_suffix,
                      TreePlan& out) {
    out = TreePlan{};
    if (Tmax < 1) Tmax = 1;
    if (Tmax > 16) Tmax = 16;
    if (n_tokens < 1) n_tokens = 1;
    if (n_tokens > Tmax) n_tokens = Tmax;
    out.n_nodes = Tmax;
    out.is_suffix = is_suffix;
    out.n_branch = 0;
    const uint32_t last = node_tokens[n_tokens - 1];
    for (int i = 0; i < Tmax; ++i) {
        out.node_ids[i] = (i < n_tokens) ? node_tokens[i] : last;
        out.parent[i] = int8_t(i - 1);
        out.depth[i] = int8_t(i);
        out.mask[i] = (i >= 15) ? uint16_t(0xFFFFu)
                                : uint16_t((1u << (i + 1)) - 1u);
        out.save_slot[i] = -1;
        out.load_slot[i] = -1;
        out.node_logp[i] = 0.0;
    }
    out.max_depth = Tmax - 1;
}

void tree_plan_fill_meta(const TreePlan& plan, int start, TreeMeta& meta) {
    meta = TreeMeta{};
    meta.start = start;
    meta.T = plan.n_nodes;
    for (int i = 0; i < 16; ++i) {
        if (i < plan.n_nodes) {
            meta.pos[i] = start + int(plan.depth[i]);
            meta.mask[i] = plan.mask[i];
            meta.depth[i] = uint8_t(plan.depth[i]);
            meta.parent[i] = plan.parent[i] < 0 ? uint8_t(255)
                                                : uint8_t(plan.parent[i]);
            meta.save_slot[i] = plan.save_slot[i];
            meta.load_slot[i] = plan.load_slot[i];
        } else {
            meta.pos[i] = start;
            meta.mask[i] = 0;
            meta.depth[i] = 0;
            meta.parent[i] = 255;
            meta.save_slot[i] = -1;
            meta.load_slot[i] = -1;
        }
    }
}

}  // namespace q4
