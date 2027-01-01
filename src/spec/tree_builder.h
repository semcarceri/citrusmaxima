#pragma once
// Tree-DFlash2 tree builder (P5B-2D) + P5K-2A EVICT per-round tree sizing.
// Consumes the existing DFlash2 CandidateSelector outputs (7 positions x top-16
// unary values + hyper-hidden h_proj + CPU BF16 predecessor/successor
// codebooks) with ZERO extra draft forward passes and builds an optimal
// T-node verification tree in DFS preorder:
//   - root node 0 = anchor token, parent[i] < i, depth[i] in 0..7
//   - best-first expansion over the exact CandidateSelector bigram-edge
//     log-softmax probabilities (joint probability along parent->child edges)
//   - at most 4 branch points (internal nodes with >= 2 children) so the GDN
//     branch scratch is strictly bounded to 4 slots.
// Also provides linear chain plans (suffix proposals / linear T=16 reference).

#include "kernels/cuda/tree_meta.h"

#include <cstdint>

namespace q4 {

struct DFlash2Gpu;

struct TreePlan {
    int n_nodes = 0;  // always Tmax (<=16) with padding
    uint32_t node_ids[16] = {};
    int8_t parent[16] = {};    // -1 for root, otherwise < index
    int8_t depth[16] = {};     // 0..15
    uint16_t mask[16] = {};    // inclusive ancestor bitmask
    int8_t save_slot[16] = {};  // -1..3
    int8_t load_slot[16] = {};  // -1..3
    int n_branch = 0;          // branch points (<=4)
    int max_depth = 0;
    bool is_suffix = false;
    // Host-only: draft log joint probability of each emitted node (DFS order,
    // node 0 = 0.0). Filled by the tree builders; 0.0 for linear chain plans.
    double node_logp[16] = {};
};

// P5K-2A EVICT per-round confidence-gated tree sizing model.
// Candidates k in {4, 8} (the captured verify graph sizes) are scored
// by calibrated expected tokens per millisecond:
//   E[tok(k)] = 1 + sum_{i=1..k-1} cal(exp(nodes[i].joint))
//   score(k)  = E[tok(k)] / (c_draft + c_verify[k])
// where nodes[1..] are the best-first frontier in non-increasing joint order,
// hence the first k nodes are the optimal k-node tree.
struct TreeEvictParams {
    // P(node accepted | draft joint probability p) = clamp(alpha * p^beta).
    // Calibrated on RTX A5000 frontier traces (4 workloads).
    double alpha = 1.0;
    double beta = 2.5;
    // Round cost model (ms): constant draft-phase cost + verify-side cost per
    // k (verify + snapshot + rollback + project), measured on reference host for the
    // lo (pos < 2048) and hi (pos >= 2048, indexer pool scoring) indexer paths.
    // Only the T=4/T=8 MMA verify sizes are candidates (T=1 uses the FP32 GEMV
    // path which diverges numerically from the T>=4 MMA path).
    double c_draft = 1.62;
    double c_verify[17] = {0.0, 0.0, 0.0, 0.0, 15.56, 0.0, 0.0, 0.0, 18.09};
    double c_verify_hi[17] = {0.0, 0.0, 0.0, 0.0, 17.39, 0.0, 0.0, 0.0, 21.81};
    // P5B-3B confidence-gated branching: side candidates at a draft position
    // are only added when p_top1 < conf_gate or the side joint probability
    // beats the deepest greedy-chain node. max_branch_points is capped at 4
    // by the GDN tree branch-scratch budget.
    double conf_gate = 0.85;
    int max_branch_points = 4;
    // Wave 7A 1-Policy: below the 96K forced-T8 window, require the T=8
    // candidate's predicted token/ms score to beat T=4's by at least this
    // factor (>1.0) before paying the T=8 verify cost (suppresses marginal
    // T=8 probes while keeping high-confidence T=8 streaks).
    double t8_min_ratio = 1.0;
};

// Best-first Tree-DFlash2 builder.
//   npos: selector draft positions (7 for DFlash2).
//   cand_ids/unary: [npos][16] host arrays; h_proj: [npos][kRank].
//   Tmax: 8 or 16 total tree nodes including the anchor root.
//   ev: branching policy (confidence gate + branch-point cap).
void build_dflash_tree(const DFlash2Gpu& df, uint32_t anchor, int npos, int Tmax,
                       const int32_t* cand_ids, const float* unary, const float* h_proj,
                       const TreeEvictParams& ev, TreePlan& out);

// P5K-2A EVICT tree builder: builds the full Tmax-node frontier (same shape
// as build_dflash_tree) and emits only the best prefix of k in {4,8}
// nodes under the calibrated expected-throughput model. `start` is the
// absolute verify position (selects lo/hi verify cost per candidate k).
// Returns the chosen k (out.n_nodes == k; 8-node chain fallback if the
// frontier is degenerate).
int build_dflash_tree_evict(const DFlash2Gpu& df, uint32_t anchor, int npos, int Tmax,
                            int start, const int32_t* cand_ids, const float* unary,
                            const float* h_proj, const TreeEvictParams& ev, TreePlan& out);

// Linear chain plan: node_tokens[0..n_tokens-1] with node_tokens[0] = anchor
// (and each subsequent token a linear continuation). Pads to Tmax by repeating
// the last token (still a valid verifiable continuation).
void build_chain_plan(const uint32_t* node_tokens, int n_tokens, int Tmax, bool is_suffix,
                      TreePlan& out);

// Fills TreeMeta (device-updatable POD) from a plan and absolute start pos.
void tree_plan_fill_meta(const TreePlan& plan, int start, TreeMeta& meta);

}  // namespace q4
