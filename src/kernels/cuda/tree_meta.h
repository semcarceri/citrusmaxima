#pragma once
// Device-visible speculative tree metadata (P5B-2D Tree-DFlash2).
// A small POD struct copied to a pinned host pointer (captured into the
// T=8/T=16 tree CUDA graphs as an async cudaMemcpyAsync into d_tree_meta), so
// every round updates tree topology/start without recapturing any graph.
// Nodes are in DFS preorder: parent[t] < t, depth[t] in 0..15, node 0 is the
// anchor (depth 0). mask[t] is the inclusive ancestor bitmask (bit j set iff
// node j is an ancestor of t, including t itself).

#include <cstdint>

namespace q4 {

struct TreeMeta {
    int32_t start = 0;       // absolute position of anchor / node 0
    int32_t T = 0;           // number of active rows (8 or 16)
    int32_t pos[16] = {};    // start + depth[t]
    uint16_t mask[16] = {};  // inclusive ancestor bitmask
    uint8_t depth[16] = {};  // 0..15
    uint8_t parent[16] = {}; // 0xFF for root
    int8_t save_slot[16] = {};  // GDN branch save slot (-1..3)
    int8_t load_slot[16] = {};  // GDN branch load slot (-1..3)
};

static_assert(sizeof(TreeMeta) <= 256, "TreeMeta must fit in the 256-byte device struct");
constexpr int kTreeMetaBytes = 256;

// GDN winning-path rollback descriptor (passed by value to restore kernels).
struct RollbackPath {
    int32_t produced = 0;   // 1..16 winning path length (depth 0..produced-1)
    int32_t node[16] = {};  // node index at each depth
};

#ifdef __CUDACC__
__device__ __forceinline__ int tree_ancestor_at_depth(const TreeMeta* m, int node, int dc) {
    int u = node;
#pragma unroll 1
    while (int(m->depth[u]) > dc) {
        const int p = int(m->parent[u]);
        if (p == 255 || p < 0) break;
        u = p;
    }
    return u;
}
#endif

}  // namespace q4
