// CitrusMaxima G1 verification: exact bitwise parity of the linear/decode QSA
// pool-score multi-CTA dispatch and the resulting select output (pool_scores,
// sel_pools, kept_cells, kept_count) vs the legacy T*kScoreBlocks kernels at
// 8K, 64K and 128K contexts, for all linear KV dispatch variants, plus an
// independent exact top-512 host reference.
#include "kernels/cuda/qsa.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

using namespace q4;

namespace q4 {
void qsa_pool_score_legacy_test(int kv_mode, const float* qidx, const int8_t* idx_pool,
                                const uint16_t* idx_scale, float* pool_scores, int max_pools,
                                int T, const int32_t* pos_dev, cudaStream_t stream);
void qsa_pool_score_multi_test(int kv_mode, const float* qidx, const int8_t* idx_pool,
                               const uint16_t* idx_scale, float* pool_scores, int max_pools,
                               int T, const int32_t* pos_dev, cudaStream_t stream);
void qsa_select_test(const float* pool_scores, int32_t* sel_pools, int32_t* sel_count,
                     int32_t* kept_cells, int32_t* kept_count, int max_pools, int T,
                     const int32_t* pos_dev, int pos_off, cudaStream_t stream);
void qsa_pool_score_tree_legacy_test(int kv_mode, const float* qidx, const int8_t* idx_pool,
                                     const uint16_t* idx_scale, const int8_t* pool_tree,
                                     const uint16_t* pool_tree_sc, float* pool_scores,
                                     int max_pools, const TreeMeta* meta_dev, int slot, int T,
                                     cudaStream_t stream);
void qsa_pool_score_tree_multi_test(int kv_mode, const float* qidx, const int8_t* idx_pool,
                                    const uint16_t* idx_scale, const int8_t* pool_tree,
                                    const uint16_t* pool_tree_sc, float* pool_scores,
                                    int max_pools, const TreeMeta* meta_dev, int slot, int T,
                                    cudaStream_t stream);
}  // namespace q4

namespace {

#define T_CUDA_TRY(expr)                                                                  \
    do {                                                                                  \
        cudaError_t t_err__ = (expr);                                                     \
        if (t_err__ != cudaSuccess) {                                                     \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr, __FILE__, __LINE__, \
                         cudaGetErrorString(t_err__));                                    \
            std::exit(1);                                                                 \
        }                                                                                 \
    } while (0)

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint32_t next() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return uint32_t(s >> 32);
    }
    float unit() { return float(int(next() >> 8)) * (1.0f / 16777216.0f); }
};

const char* kv_name(int kv_mode) {
    switch (kv_mode) {
        case kQsaKvInt8: return "int8";
        case kQsaKvK6V4Rot: return "k6v4rot";
        case kQsaKvK6V2Rot: return "k6v2rot";
        default: return "other";
    }
}

int pool_bytes(int kv_mode) {
    switch (kv_mode) {
        case kQsaKvInt8: return 128;
        case kQsaKvK6V2Rot: return 32;
        default: return 64;
    }
}

struct Case {
    const char* name;
    int pos0;
    int T;
};

bool run_case(int kv_mode, const Case& cs) {
    const int T = cs.T;
    int max_cells = 0;
    for (int t = 0; t < T; ++t) max_cells = std::max(max_cells, cs.pos0 + t + 1);
    // Matches QsaContext: max_pools = ((max_ctx_tokens / 4 + 2 + 3) / 4) * 4.
    const int mp = ((max_cells / 4 + 2 + 3) / 4) * 4;
    const int pb = pool_bytes(kv_mode);

    Rng rng(0x9E3779B97F4A7C15ULL ^ (uint64_t(kv_mode) << 32) ^
            uint64_t(cs.pos0) * 1000003ULL ^ uint64_t(T));
    std::vector<float> h_q(size_t(T) * 4 * 128);
    for (auto& v : h_q) v = (rng.unit() * 2.0f - 1.0f) * 0.75f;
    std::vector<int8_t> h_pool(size_t(mp) * pb);
    for (auto& v : h_pool) v = int8_t(uint8_t(rng.next() & 0xFFu));
    std::vector<uint16_t> h_scale(size_t(mp) * 4);
    for (auto& v : h_scale) {
        const float f = 0.001f + rng.unit() * 0.05f;
        __half h = __float2half_rn(f);
        v = *reinterpret_cast<uint16_t*>(&h);
    }

    const size_t scores_n = size_t(T) * mp;
    std::vector<float> h_scores_a(scores_n), h_scores_b(scores_n);
    const uint32_t kSentinel = 0x7fc00001u;
    for (size_t i = 0; i < scores_n; ++i) {
        std::memcpy(&h_scores_a[i], &kSentinel, 4);
        std::memcpy(&h_scores_b[i], &kSentinel, 4);
    }

    float *d_q = nullptr, *d_sa = nullptr, *d_sb = nullptr;
    int8_t* d_pool = nullptr;
    uint16_t* d_scale = nullptr;
    int32_t* d_pos = nullptr;
    T_CUDA_TRY(cudaMalloc(&d_q, h_q.size() * 4));
    T_CUDA_TRY(cudaMalloc(&d_pool, h_pool.size()));
    T_CUDA_TRY(cudaMalloc(&d_scale, h_scale.size() * 2));
    T_CUDA_TRY(cudaMalloc(&d_sa, scores_n * 4));
    T_CUDA_TRY(cudaMalloc(&d_sb, scores_n * 4));
    T_CUDA_TRY(cudaMalloc(&d_pos, 4));
    T_CUDA_TRY(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice));
    T_CUDA_TRY(cudaMemcpy(d_pool, h_pool.data(), h_pool.size(), cudaMemcpyHostToDevice));
    T_CUDA_TRY(cudaMemcpy(d_scale, h_scale.data(), h_scale.size() * 2, cudaMemcpyHostToDevice));
    T_CUDA_TRY(cudaMemcpy(d_sa, h_scores_a.data(), scores_n * 4, cudaMemcpyHostToDevice));
    T_CUDA_TRY(cudaMemcpy(d_sb, h_scores_b.data(), scores_n * 4, cudaMemcpyHostToDevice));
    T_CUDA_TRY(cudaMemcpy(d_pos, &cs.pos0, 4, cudaMemcpyHostToDevice));

    qsa_pool_score_legacy_test(kv_mode, d_q, d_pool, d_scale, d_sa, mp, T, d_pos, nullptr);
    qsa_pool_score_multi_test(kv_mode, d_q, d_pool, d_scale, d_sb, mp, T, d_pos, nullptr);
    T_CUDA_TRY(cudaMemcpy(h_scores_a.data(), d_sa, scores_n * 4, cudaMemcpyDeviceToHost));
    T_CUDA_TRY(cudaMemcpy(h_scores_b.data(), d_sb, scores_n * 4, cudaMemcpyDeviceToHost));

    size_t score_diff = 0;
    float score_max_abs = 0.0f;
    for (size_t i = 0; i < scores_n; ++i) {
        uint32_t ba, bb;
        std::memcpy(&ba, &h_scores_a[i], 4);
        std::memcpy(&bb, &h_scores_b[i], 4);
        if (ba != bb) {
            ++score_diff;
            if (!std::isnan(h_scores_a[i]) && !std::isnan(h_scores_b[i]))
                score_max_abs = std::max(score_max_abs, std::fabs(h_scores_a[i] - h_scores_b[i]));
        }
    }

    // Select parity through the production select kernel fed by legacy vs
    // multi-CTA pool scores, checked against an independent exact reference.
    const size_t kept_n = size_t(T) * 2052;
    const size_t sel_n = size_t(T) * 512;
    const auto alloc_bufs = [&](int32_t*& sel, int32_t*& selc, int32_t*& kc, int32_t*& kn) {
        T_CUDA_TRY(cudaMalloc(&sel, sel_n * 4));
        T_CUDA_TRY(cudaMalloc(&selc, size_t(T) * 4));
        T_CUDA_TRY(cudaMalloc(&kc, kept_n * 4));
        T_CUDA_TRY(cudaMalloc(&kn, size_t(T) * 4));
        T_CUDA_TRY(cudaMemset(sel, 0x5a, sel_n * 4));
        T_CUDA_TRY(cudaMemset(selc, 0x5a, size_t(T) * 4));
        T_CUDA_TRY(cudaMemset(kc, 0x5a, kept_n * 4));
        T_CUDA_TRY(cudaMemset(kn, 0x5a, size_t(T) * 4));
    };
    int32_t *d_sel_a, *d_selc_a, *d_kc_a, *d_kn_a;
    int32_t *d_sel_b, *d_selc_b, *d_kc_b, *d_kn_b;
    alloc_bufs(d_sel_a, d_selc_a, d_kc_a, d_kn_a);
    alloc_bufs(d_sel_b, d_selc_b, d_kc_b, d_kn_b);
    qsa_select_test(d_sa, d_sel_a, d_selc_a, d_kc_a, d_kn_a, mp, T, d_pos, 0, nullptr);
    qsa_select_test(d_sb, d_sel_b, d_selc_b, d_kc_b, d_kn_b, mp, T, d_pos, 0, nullptr);
    T_CUDA_TRY(cudaDeviceSynchronize());

    std::vector<int32_t> sel_a(sel_n), sel_b(sel_n), kc_a(kept_n), kc_b(kept_n);
    std::vector<int32_t> selc_a(T), selc_b(T), kn_a(T), kn_b(T);
    T_CUDA_TRY(cudaMemcpy(sel_a.data(), d_sel_a, sel_n * 4, cudaMemcpyDeviceToHost));
    T_CUDA_TRY(cudaMemcpy(sel_b.data(), d_sel_b, sel_n * 4, cudaMemcpyDeviceToHost));
    T_CUDA_TRY(cudaMemcpy(kc_a.data(), d_kc_a, kept_n * 4, cudaMemcpyDeviceToHost));
    T_CUDA_TRY(cudaMemcpy(kc_b.data(), d_kc_b, kept_n * 4, cudaMemcpyDeviceToHost));
    T_CUDA_TRY(cudaMemcpy(selc_a.data(), d_selc_a, size_t(T) * 4, cudaMemcpyDeviceToHost));
    T_CUDA_TRY(cudaMemcpy(selc_b.data(), d_selc_b, size_t(T) * 4, cudaMemcpyDeviceToHost));
    T_CUDA_TRY(cudaMemcpy(kn_a.data(), d_kn_a, size_t(T) * 4, cudaMemcpyDeviceToHost));
    T_CUDA_TRY(cudaMemcpy(kn_b.data(), d_kn_b, size_t(T) * 4, cudaMemcpyDeviceToHost));

    size_t kept_diff = 0, sel_diff = 0, count_diff = 0;
    int kept_max_abs = 0;
    for (size_t i = 0; i < kept_n; ++i)
        if (kc_a[i] != kc_b[i]) {
            ++kept_diff;
            kept_max_abs = std::max(kept_max_abs, std::abs(kc_a[i] - kc_b[i]));
        }
    for (size_t i = 0; i < sel_n; ++i)
        if (sel_a[i] != sel_b[i]) ++sel_diff;
    for (int t = 0; t < T; ++t)
        if (selc_a[t] != selc_b[t] || kn_a[t] != kn_b[t]) ++count_diff;

    size_t ref_sel_diff = 0, ref_kept_diff = 0, ref_cnt_diff = 0;
    for (int t = 0; t < T; ++t) {
        const int p = cs.pos0 + t;
        const int n_cells = p + 1;
        const int n_vis = n_cells >> 2;
        const int tail = n_cells & 3;
        std::vector<int32_t> esel, ekept;
        if (n_vis <= 512) {
            for (int i = 0; i < n_vis; ++i) esel.push_back(i);
            for (int i = 0; i < n_cells; ++i) ekept.push_back(i);
        } else {
            std::vector<std::pair<uint32_t, int>> v(n_vis);
            for (int i = 0; i < n_vis; ++i) {
                uint32_t b;
                std::memcpy(&b, &h_scores_a[size_t(t) * mp + i], 4);
                if (b > 0x7f800000u) b = 0x7f800000u;
                v[i] = {b, i};
            }
            std::partial_sort(v.begin(), v.begin() + 512, v.end(),
                              [](const std::pair<uint32_t, int>& a,
                                 const std::pair<uint32_t, int>& b2) {
                                  if (a.first != b2.first) return a.first > b2.first;
                                  return a.second < b2.second;
                              });
            std::vector<int32_t> pools(512);
            for (int i = 0; i < 512; ++i) pools[i] = v[i].second;
            std::sort(pools.begin(), pools.end());
            esel = pools;
            for (int i = 0; i < 2048; ++i) ekept.push_back(pools[i / 4] * 4 + (i % 4));
            for (int i = 0; i < tail; ++i) ekept.push_back(n_vis * 4 + i);
        }
        if (selc_a[t] != int32_t(esel.size()) || kn_a[t] != int32_t(ekept.size()))
            ++ref_cnt_diff;
        for (size_t i = 0; i < esel.size(); ++i)
            if (sel_a[size_t(t) * 512 + i] != esel[i]) ++ref_sel_diff;
        for (size_t i = 0; i < ekept.size(); ++i)
            if (kc_a[size_t(t) * 2052 + i] != ekept[i]) ++ref_kept_diff;
    }

    const int n_vis0 = (cs.pos0 + 1) >> 2;
    const bool ok = (score_diff == 0 && kept_diff == 0 && sel_diff == 0 && count_diff == 0 &&
                     ref_sel_diff == 0 && ref_kept_diff == 0 && ref_cnt_diff == 0);
    std::printf(
        "[%s] %-8s %-16s T=%-2d pos0=%-6d n_vis0=%-5d max_pools=%-6d "
        "pool_score diff=%zu max_abs=%.6g | select kept_diff=%zu kept_max_abs=%d "
        "sel_diff=%zu count_diff=%zu | ref sel=%zu kept=%zu cnt=%zu\n",
        ok ? "PASS" : "FAIL", kv_name(kv_mode), cs.name, T, cs.pos0, n_vis0, mp,
        score_diff, double(score_max_abs), kept_diff, kept_max_abs, sel_diff, count_diff,
        ref_sel_diff, ref_kept_diff, ref_cnt_diff);

    T_CUDA_TRY(cudaFree(d_q));
    T_CUDA_TRY(cudaFree(d_pool));
    T_CUDA_TRY(cudaFree(d_scale));
    T_CUDA_TRY(cudaFree(d_sa));
    T_CUDA_TRY(cudaFree(d_sb));
    T_CUDA_TRY(cudaFree(d_pos));
    T_CUDA_TRY(cudaFree(d_sel_a));
    T_CUDA_TRY(cudaFree(d_sel_b));
    T_CUDA_TRY(cudaFree(d_selc_a));
    T_CUDA_TRY(cudaFree(d_selc_b));
    T_CUDA_TRY(cudaFree(d_kc_a));
    T_CUDA_TRY(cudaFree(d_kc_b));
    T_CUDA_TRY(cudaFree(d_kn_a));
    T_CUDA_TRY(cudaFree(d_kn_b));
    return ok;
}

// C1: tree-verify pool-score parity. Builds a T-node tree (linear chain plus a
// side branch at depth 2), fills synthetic pooled keys/scale/tree buffers and
// checks the 576-CTA balanced multi-token tree dispatch is bit-identical to
// the legacy per-token qsa_pool_score_tree_q4_kernel at T=4/8/16.
bool run_tree_case(int kv_mode, int start, int T) {
    constexpr int kSlots = 4;
    constexpr int kSlot = 1;
    const int pb = pool_bytes(kv_mode);
    // Max cell count = max pos + 1 = start + max_depth + 1 <= start + T.
    const int max_cells = start + T;
    const int mp = ((max_cells / 4 + 2 + 3) / 4) * 4;
    TreeMeta meta{};
    meta.start = start;
    meta.T = T;
    // nodes 0..T-2: linear chain depths 0..T-2; node T-1: second child of
    // node 1 at depth 2 (exercises branching / ancestors).
    for (int i = 0; i < T; ++i) {
        int depth = i;
        int parent = (i == 0) ? 0xFF : uint8_t(i - 1);
        if (i == T - 1) {
            depth = 2;
            parent = 1;
        }
        meta.depth[i] = uint8_t(depth);
        meta.parent[i] = uint8_t(parent);
        meta.pos[i] = start + depth;
        meta.mask[i] = uint16_t(i < 15 ? ((1u << (i + 1)) - 1u) : 0xFFFFu);
    }
    Rng rng(0xC0FFEE1234ULL ^ (uint64_t(kv_mode) << 40) ^
            (uint64_t(start) * 1000003ULL) ^ uint64_t(T));
    std::vector<float> h_q(size_t(T) * 4 * 128);
    for (auto& v : h_q) v = (rng.unit() * 2.0f - 1.0f) * 0.75f;
    std::vector<int8_t> h_pool(size_t(mp) * pb);
    for (auto& v : h_pool) v = int8_t(uint8_t(rng.next() & 0xFFu));
    std::vector<uint16_t> h_scale(size_t(mp) * 4);
    for (auto& v : h_scale) {
        const float f = 0.001f + rng.unit() * 0.05f;
        __half h = __float2half_rn(f);
        v = *reinterpret_cast<uint16_t*>(&h);
    }
    std::vector<int8_t> h_tree(size_t(kSlots) * 16 * pb);
    for (auto& v : h_tree) v = int8_t(uint8_t(rng.next() & 0xFFu));
    std::vector<uint16_t> h_tree_sc(size_t(kSlots) * 16 * 4);
    for (auto& v : h_tree_sc) {
        const float f = 0.001f + rng.unit() * 0.05f;
        __half h = __float2half_rn(f);
        v = *reinterpret_cast<uint16_t*>(&h);
    }
    const size_t scores_n = size_t(T) * mp;
    std::vector<float> h_scores_a(scores_n), h_scores_b(scores_n);
    const uint32_t kSentinel = 0x7fc00001u;
    for (size_t i = 0; i < scores_n; ++i) {
        std::memcpy(&h_scores_a[i], &kSentinel, 4);
        std::memcpy(&h_scores_b[i], &kSentinel, 4);
    }
    float *d_q = nullptr, *d_sa = nullptr, *d_sb = nullptr;
    int8_t *d_pool = nullptr, *d_tree = nullptr;
    uint16_t *d_scale = nullptr, *d_tree_sc = nullptr;
    TreeMeta* d_meta = nullptr;
    T_CUDA_TRY(cudaMalloc(&d_q, h_q.size() * 4));
    T_CUDA_TRY(cudaMalloc(&d_pool, h_pool.size()));
    T_CUDA_TRY(cudaMalloc(&d_scale, h_scale.size() * 2));
    T_CUDA_TRY(cudaMalloc(&d_tree, h_tree.size()));
    T_CUDA_TRY(cudaMalloc(&d_tree_sc, h_tree_sc.size() * 2));
    T_CUDA_TRY(cudaMalloc(&d_sa, scores_n * 4));
    T_CUDA_TRY(cudaMalloc(&d_sb, scores_n * 4));
    T_CUDA_TRY(cudaMalloc(&d_meta, sizeof(TreeMeta)));
    T_CUDA_TRY(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice));
    T_CUDA_TRY(cudaMemcpy(d_pool, h_pool.data(), h_pool.size(), cudaMemcpyHostToDevice));
    T_CUDA_TRY(cudaMemcpy(d_scale, h_scale.data(), h_scale.size() * 2,
                          cudaMemcpyHostToDevice));
    T_CUDA_TRY(cudaMemcpy(d_tree, h_tree.data(), h_tree.size(), cudaMemcpyHostToDevice));
    T_CUDA_TRY(cudaMemcpy(d_tree_sc, h_tree_sc.data(), h_tree_sc.size() * 2,
                          cudaMemcpyHostToDevice));
    T_CUDA_TRY(cudaMemcpy(d_sa, h_scores_a.data(), scores_n * 4, cudaMemcpyHostToDevice));
    T_CUDA_TRY(cudaMemcpy(d_sb, h_scores_b.data(), scores_n * 4, cudaMemcpyHostToDevice));
    T_CUDA_TRY(cudaMemcpy(d_meta, &meta, sizeof(TreeMeta), cudaMemcpyHostToDevice));
    qsa_pool_score_tree_legacy_test(kv_mode, d_q, d_pool, d_scale, d_tree, d_tree_sc, d_sa,
                                    mp, d_meta, kSlot, T, nullptr);
    qsa_pool_score_tree_multi_test(kv_mode, d_q, d_pool, d_scale, d_tree, d_tree_sc, d_sb, mp,
                                   d_meta, kSlot, T, nullptr);
    T_CUDA_TRY(cudaMemcpy(h_scores_a.data(), d_sa, scores_n * 4, cudaMemcpyDeviceToHost));
    T_CUDA_TRY(cudaMemcpy(h_scores_b.data(), d_sb, scores_n * 4, cudaMemcpyDeviceToHost));
    size_t diff = 0, valid = 0, valid_diff = 0;
    float max_abs = 0.0f;
    for (int t = 0; t < T; ++t) {
        const int nvis_t = (meta.pos[t] + 1) >> 2;
        for (int j = 0; j < mp; ++j) {
            const size_t i = size_t(t) * mp + size_t(j);
            uint32_t ba, bb;
            std::memcpy(&ba, &h_scores_a[i], 4);
            std::memcpy(&bb, &h_scores_b[i], 4);
            const bool is_valid = j < nvis_t && nvis_t > 512;
            if (is_valid) ++valid;
            if (ba != bb) {
                ++diff;
                if (is_valid) ++valid_diff;
                if (!std::isnan(h_scores_a[i]) && !std::isnan(h_scores_b[i]))
                    max_abs = std::max(max_abs, std::fabs(h_scores_a[i] - h_scores_b[i]));
            }
        }
    }
    const bool ok = (diff == 0);
    std::printf("[%s] %-8s tree_T=%-2d start=%-6d valid=%-6zu pool_score diff=%zu "
                "valid_diff=%zu max_abs=%.6g\n",
                ok ? "PASS" : "FAIL", kv_name(kv_mode), T, start, valid, diff, valid_diff,
                double(max_abs));
    T_CUDA_TRY(cudaFree(d_q));
    T_CUDA_TRY(cudaFree(d_pool));
    T_CUDA_TRY(cudaFree(d_scale));
    T_CUDA_TRY(cudaFree(d_tree));
    T_CUDA_TRY(cudaFree(d_tree_sc));
    T_CUDA_TRY(cudaFree(d_sa));
    T_CUDA_TRY(cudaFree(d_sb));
    T_CUDA_TRY(cudaFree(d_meta));
    return ok;
}

}  // namespace

int main() {
    const Case cases[] = {
        {"edge_2047", 2047, 1},
        {"edge_2048", 2048, 1},
        {"edge_2051", 2051, 1},
        {"8k_T1", 8191, 1},
        {"8k_T4", 8188, 4},
        {"64k_T1", 65535, 1},
        {"64k_T8", 65528, 8},
        {"128k_T1", 131071, 1},
        {"128k_T8", 131064, 8},
    };
    const int modes[] = {kQsaKvK6V4Rot, kQsaKvK6V2Rot, kQsaKvInt8};
    int fail = 0;
    for (int m : modes) {
        for (const Case& cs : cases) {
            if (!run_case(m, cs)) ++fail;
        }
    }
    // C1 tree-verify parity at T=4/8/16 (q4-family tree dispatch).
    for (int m : {kQsaKvK6V4Rot, kQsaKvK6V2Rot}) {
        for (int T : {4, 8, 16}) {
            if (!run_tree_case(m, 131041, T)) ++fail;
        }
        if (!run_tree_case(m, 65539, 16)) ++fail;
    }
    std::printf("CITRUS_QSA_G1: %s (%d failures)\n", fail == 0 ? "PASS" : "FAIL", fail);
    return fail == 0 ? 0 : 1;
}
