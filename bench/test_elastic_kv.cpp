// Phase 8E O2 unit test: ElasticKvAllocator (CUDA VMM KV + lendable hot
// expert tail) and elastic planner invariants.
//
// Exercises:
//   1. Planner: legacy vs elastic budgets (EXL3 128K, GGUF 128K/256K).
//   2. Allocator: VA reservation, incremental 2 MiB mapping, tail-slot
//      eviction into the cold pool, data integrity, reset reclaim, repeated
//      grow/reclaim cycle, zero chunk/VRAM leak on teardown.
//   3. Mapped pools are visible to cudaMemGetInfo and zero_mapped_pools works.

#include "memory/elastic_kv.h"
#include "memory/vram_planner.h"
#include "kernels/cuda/qsa.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace q4;

namespace {

int g_fail = 0;
int g_checks = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fail;
        std::printf("[FAIL] %s\n", what.c_str());
    } else {
        std::printf("[ ok ] %s\n", what.c_str());
    }
}

size_t free_bytes() {
    size_t f = 0, t = 0;
    cudaMemGetInfo(&f, &t);
    return f;
}

bool cuda_ok(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::printf("[FAIL] %s: %s\n", what, cudaGetErrorString(e));
    ++g_fail;
    return false;
}

void fill_pattern(void* dptr, size_t bytes, uint8_t seed) {
    std::vector<uint8_t> h(bytes);
    for (size_t i = 0; i < bytes; ++i) h[i] = uint8_t((i * 131u + seed * 17u) & 0xFFu);
    cudaMemcpy(dptr, h.data(), bytes, cudaMemcpyHostToDevice);
}

bool verify_pattern(const void* dptr, size_t bytes, uint8_t seed, size_t sample_off = 0) {
    std::vector<uint8_t> h(bytes);
    if (cudaMemcpy(h.data(), static_cast<const uint8_t*>(dptr) + sample_off, bytes,
                   cudaMemcpyDeviceToHost) != cudaSuccess)
        return false;
    for (size_t i = 0; i < bytes; ++i) {
        if (h[i] != uint8_t(((i + sample_off) * 131u + seed * 17u) & 0xFFu)) return false;
    }
    return true;
}

void test_planner() {
    std::printf("== planner checks ==\n");
    // EXL3 128K (locked 4565 dense layout, spec auto cap 256 via engine, sim
    // with 221 cap like the legacy planner resolution path).
    VramPlanConfig base;
    base.max_ctx_tokens = 131072;
    base.kv_page_size = 128;
    base.max_seqs = 1;
    base.max_T = 16;
    base.hot_experts_per_layer_cap = 256;
    base.enforce_headroom = true;
    base.reserve_bytes = 512ull << 20;
    base.usable_vram_bytes = 15970ull << 20;
    base.kv_mode = 3;
    VramPlan leg = plan_vram(base);
    VramPlanConfig elc = base;
    elc.elastic_kv = true;
    elc.elastic_initial_tokens = 16384;
    VramPlan el = plan_vram(elc);
    std::printf("EXL3 128K: legacy hot=%d kv=%.1fMiB | elastic hot=%d init_hot_floor=%d "
                "cold_cap=%d kv_init=%.1fMiB kv_full=%.1fMiB\n",
                leg.hot_per_layer, double(leg.kv_cache_bytes) / 1048576.0, el.hot_per_layer,
                el.elastic_hot_floor, el.elastic_cold_cap,
                double(el.elastic_kv_initial_bytes) / 1048576.0,
                double(el.kv_cache_bytes) / 1048576.0);
    check(el.elastic_kv, "EXL3 128K elastic active");
    check(el.hot_per_layer > leg.hot_per_layer, "EXL3 128K elastic raises hot count");
    check(el.hot_per_layer % 4 == 0, "EXL3 128K elastic hot multiple of 4");
    check(el.elastic_hot_floor <= el.hot_per_layer, "elastic hot_floor <= hot");
    check(el.elastic_cold_cap >= 256 - el.hot_per_layer, "elastic cold_cap covers initial cold");
    check(el.elastic_cold_cap <= 256, "elastic cold_cap <= 256");
    check(el.elastic_kv_initial_bytes < leg.kv_cache_bytes / 2, "elastic initial KV << full KV");
    // Legacy plan bit-identical with elastic_kv=false (regression guard).
    VramPlan leg2 = plan_vram(base);
    check(leg2.hot_per_layer == leg.hot_per_layer &&
              leg2.kv_cache_bytes == leg.kv_cache_bytes,
          "legacy plan unchanged");

    // GGUF 128K: 256 hot already fits; no eviction capacity needed.
    uint64_t gstrides[40][3];
    for (int l = 0; l < 40; ++l)
        for (int m = 0; m < 3; ++m) gstrides[l][m] = 450560ull;  // Q3_K expert stride
    VramPlanConfig g;
    g.max_ctx_tokens = 131072;
    g.kv_page_size = 128;
    g.max_seqs = 1;
    g.max_T = 16;
    g.hot_experts_per_layer_cap = 256;
    g.enforce_headroom = true;
    g.reserve_bytes = 488ull << 20;
    g.usable_vram_bytes = 15802ull << 20;
    g.kv_mode = 3;
    g.gguf_format = true;
    g.gguf_lm_head_bytes = 417177600ull;
    g.gguf_expert_strides = gstrides;
    VramPlan g128l = plan_vram(g);
    VramPlanConfig g128e = g;
    g128e.elastic_kv = true;
    VramPlan g128el = plan_vram(g128e);
    std::printf("GGUF 128K: legacy hot=%d cold=%d | elastic hot=%d floor=%d cold_cap=%d "
                "kv_init=%.1fMiB\n",
                g128l.hot_per_layer, g128l.cold_per_layer, g128el.hot_per_layer,
                g128el.elastic_hot_floor, g128el.elastic_cold_cap,
                double(g128el.elastic_kv_initial_bytes) / 1048576.0);
    check(g128el.elastic_kv && g128el.hot_per_layer == 256, "GGUF 128K elastic hot 256");
    check(g128el.elastic_hot_floor + g128el.elastic_cold_cap == 256,
          "GGUF 128K floor + cold_cap == 256");
    if (g128l.hot_per_layer == 256)
        check(g128el.elastic_cold_cap == 0, "GGUF 128K (legacy 256 hot) needs no cold capacity");
    else
        check(g128el.elastic_cold_cap > 256 - g128el.hot_per_layer,
              "GGUF 128K (legacy<256) reserves lendable cold capacity");

    // GGUF 256K: elastic lifts hot 247 -> 256 and reserves lendable cold cap.
    VramPlanConfig g256 = g;
    g256.max_ctx_tokens = 262144;
    VramPlan g256l = plan_vram(g256);
    VramPlanConfig g256e = g256;
    g256e.elastic_kv = true;
    VramPlan g256el = plan_vram(g256e);
    std::printf("GGUF 256K: legacy hot=%d cold=%d | elastic hot=%d floor=%d cold_cap=%d "
                "kv_init=%.1fMiB\n",
                g256l.hot_per_layer, g256l.cold_per_layer, g256el.hot_per_layer,
                g256el.elastic_hot_floor, g256el.elastic_cold_cap,
                double(g256el.elastic_kv_initial_bytes) / 1048576.0);
    check(g256el.elastic_kv && g256el.hot_per_layer == 256, "GGUF 256K elastic hot 256");
    check(g256el.elastic_cold_cap > 0, "GGUF 256K reserved lendable cold capacity");
    check(g256el.elastic_hot_floor + g256el.elastic_cold_cap == 256,
          "GGUF 256K floor + cold_cap == 256");
}

struct EvRec {
    int layer = 0, slot = 0, expert = 0, cold_slot = 0;
};

void test_allocator() {
    std::printf("== allocator checks ==\n");
    const size_t free0 = free_bytes();
    const int kLayers = 2;
    const int kHot = 24;
    const int kFloor = 8;
    const int kColdInit = 256 - kHot;
    const int kColdCap = 256 - kFloor;

    // ---- probe pass: measure post-allocation free VRAM so the real pass can
    // configure a tight 80 MiB fresh-chunk budget (forces lending) ----
    size_t free_after_alloc = 0;
    {
        ElasticKvAllocator probe;
        std::string err;
        ElasticKvConfig cfg;
        cfg.kv_mode = 3;  // k6v4rot
        cfg.max_ctx_tokens = 131072;
        cfg.initial_tokens = 16384;
        cfg.kv_page_size = 128;
        cfg.n_qsa_layers = kLayers;
        cfg.device = 0;
        check(probe.init(cfg, err), "probe init: " + err);
        ElasticExpertConfig xc;
        xc.n_layers = kLayers;
        xc.n_hot = kHot;
        xc.hot_floor = kFloor;
        xc.cold_cap = kColdCap;
        xc.cold_init = kColdInit;
        xc.strides.assign(size_t(kLayers) * 3, 1024ull * 1024ull);
        xc.base_hot_ids.assign(size_t(kLayers) * kHot, 0);
        for (int l = 0; l < kLayers; ++l)
            for (int s = 0; s < kHot; ++s)
                xc.base_hot_ids[size_t(l) * kHot + s] = int16_t((l * 64 + s) % 256);
        check(probe.configure_experts(xc, err), "probe configure_experts: " + err);
        std::vector<ElasticKvLayerPools> pools(kLayers);
        for (int l = 0; l < kLayers; ++l)
            check(probe.alloc_kv_layer(pools[size_t(l)], err), "probe alloc_kv_layer");
        for (int l = 0; l < kLayers; ++l)
            for (int w = 0; w < 3; ++w) {
                void* p = nullptr;
                check(probe.alloc_expert_array(&p, l, w, err), "probe alloc_expert_array");
            }
        free_after_alloc = free_bytes();
        const size_t alloc_drop = free0 > free_after_alloc ? free0 - free_after_alloc : 0;
        std::printf("[info] free drop after init allocs = %.1f MiB\n",
                    double(alloc_drop) / 1048576.0);
        check(alloc_drop >= size_t(150) << 20, "VMM chunks visible to cudaMemGetInfo");
    }

    // ---- real pass ----
    std::vector<EvRec> evicted;
    std::vector<EvRec> restored;
    {
        ElasticKvAllocator alloc;
        std::string err;
        ElasticKvConfig cfg;
        cfg.kv_mode = 3;  // k6v4rot
        cfg.max_ctx_tokens = 131072;
        cfg.initial_tokens = 16384;
        cfg.kv_page_size = 128;
        cfg.n_qsa_layers = kLayers;
        cfg.device = 0;
        const size_t fresh_budget = size_t(80) << 20;
        cfg.headroom_bytes = free_after_alloc > fresh_budget ? free_after_alloc - fresh_budget : 0;
        check(alloc.init(cfg, err), "alloc.init: " + err);

        ElasticExpertConfig xc;
        xc.n_layers = kLayers;
        xc.n_hot = kHot;
        xc.hot_floor = kFloor;
        xc.cold_cap = kColdCap;
        xc.cold_init = kColdInit;
        xc.strides.assign(size_t(kLayers) * 3, 1024ull * 1024ull);
        xc.base_hot_ids.assign(size_t(kLayers) * kHot, 0);
        for (int l = 0; l < kLayers; ++l)
            for (int s = 0; s < kHot; ++s)
                xc.base_hot_ids[size_t(l) * kHot + s] = int16_t((l * 64 + s) % 256);
        check(alloc.configure_experts(xc, err), "configure_experts: " + err);

        // Allocate KV layers and expert arrays.
        std::vector<ElasticKvLayerPools> pools(kLayers);
        for (int l = 0; l < kLayers; ++l)
            check(alloc.alloc_kv_layer(pools[size_t(l)], err),
                  "alloc_kv_layer " + std::to_string(l) + ": " + err);
        std::vector<std::vector<uint8_t*>> experts(size_t(kLayers),
                                                   std::vector<uint8_t*>(3, nullptr));
        for (int l = 0; l < kLayers; ++l) {
            for (int w = 0; w < 3; ++w) {
                void* p = nullptr;
                check(alloc.alloc_expert_array(&p, l, w, err),
                      "alloc_expert_array l" + std::to_string(l) + " w" + std::to_string(w) +
                          ": " + err);
                experts[size_t(l)][size_t(w)] = reinterpret_cast<uint8_t*>(p);
            }
        }
        const ElasticKvStats st0 = alloc.stats();
        check(st0.kv_initial_chunks == uint64_t(kLayers) * 7, "kv initial chunks == 7/layer");
        check(st0.kv_full_chunks == uint64_t(kLayers) * 44, "kv full chunks == 44/layer");
        check(st0.expert_mapped_chunks == uint64_t(kLayers) * 3 * 12,
              "expert mapped chunks == 12/matrix");
        check(alloc.mapped_tokens() == 16384, "mapped_tokens == initial 16384");
        check(!alloc.needs_mapping(16384), "no growth needed at initial slice");
        check(alloc.needs_mapping(16385), "growth needed past initial slice");
        check(alloc.needs_mapping(65536), "growth needed at 64K");
        check(!alloc.needs_reclaim(), "fresh allocator needs no reclaim");

        ElasticKvCallbacks cb;
        cb.slot_expert = [xc](int l, int s) -> int {
            return int(xc.base_hot_ids[size_t(l) * kHot + size_t(s)]);
        };
        cb.on_evict = [&](int l, int s, int e, int cs, std::string& e2) -> bool {
            (void)e2;
            evicted.push_back(EvRec{l, s, e, cs});
            return true;
        };
        cb.on_restore = [&](int l, int s, int e, std::string& e2) -> bool {
            (void)e2;
            restored.push_back(EvRec{l, s, e, -1});
            return true;
        };
        alloc.set_callbacks(cb);

        // Write patterns into initial KV pools and expert slot 0.
        uint8_t* kp0 = reinterpret_cast<uint8_t*>(pools[0].k_pool);
        fill_pattern(kp0, 1 << 20, 7);
        fill_pattern(reinterpret_cast<uint8_t*>(pools[0].idx_pool), 4096, 9);
        fill_pattern(experts[0][0], 1 << 20, 11);
        const size_t free_after_alloc2 = free_bytes();
        (void)free_after_alloc2;

        // Grow to the full 128K context: 74 chunks of growth with only ~40
        // fresh chunks available -> forces tail-slot eviction/lending.
        check(alloc.ensure_tokens(131072, err), "ensure_tokens(131072): " + err);
        check(alloc.mapped_tokens() == 131072, "mapped_tokens == 131072");
        const ElasticKvStats& st1 = alloc.stats();
        std::printf("[info] grow: fresh=%llu lent=%llu evicted_slots=%llu kv_mapped=%llu\n",
                    (unsigned long long)st1.fresh_chunks_created,
                    (unsigned long long)st1.chunks_lent_from_experts,
                    (unsigned long long)st1.evicted_slots,
                    (unsigned long long)st1.kv_mapped_chunks);
        check(st1.evicted_slots > 0, "growth evicted tail hot slots");
        check(st1.chunks_lent_from_experts > 0, "growth lent expert chunks to KV");
        check(st1.fresh_chunks_created > 0, "growth also allocated fresh chunks");
        check(st1.kv_mapped_chunks == st1.kv_full_chunks, "KV fully backed at 128K");
        check(alloc.hot_limit(0) >= kFloor && alloc.hot_limit(1) >= kFloor,
              "hot_limit stayed >= hot_floor");
        check(alloc.hot_limit(0) < kHot || alloc.hot_limit(1) < kHot,
              "some layer hot_limit shrank");
        check(int(evicted.size()) == int(st1.evicted_slots), "on_evict count matches");
        // Verify base expert ids and unique cold slots per layer.
        {
            bool ids_ok = true;
            std::vector<std::vector<int>> cs_seen(2);
            for (const auto& r : evicted) {
                if (r.expert != int(xc.base_hot_ids[size_t(r.layer) * kHot + size_t(r.slot)]))
                    ids_ok = false;
                for (int prev : cs_seen[size_t(r.layer)])
                    if (prev == r.cold_slot) ids_ok = false;
                cs_seen[size_t(r.layer)].push_back(r.cold_slot);
            }
            check(ids_ok, "evicted experts/cold slots valid");
        }
        check(alloc.hot_limit(0) == 12 && alloc.hot_limit(1) == 12,
              "expected 6 groups/layer -> hot_limit 12");
        // Data integrity: old mapped prefix survives, new tail is writable.
        check(verify_pattern(kp0, 1 << 20, 7), "KV k_pool pattern survives growth");
        check(verify_pattern(reinterpret_cast<uint8_t*>(pools[0].idx_pool), 4096, 9),
              "plain idx_pool pattern survives growth");
        check(verify_pattern(experts[0][0], 1 << 20, 11),
              "mapped expert prefix pattern survives eviction");
        {
            // Write/read at the far end of the full 128K v_pool.
            auto* vp = reinterpret_cast<uint8_t*>(pools[0].v_pool);
            const size_t off = size_t(131072ull * qsa_kv_v_bytes(3)) - 4096ull;
            fill_pattern(vp + off, 4096, 23);
            check(verify_pattern(vp + off, 4096, 23), "new KV tail writable/readable");
        }
        // zero_mapped_pools zeroes backed bytes.
        check(alloc.zero_mapped_pools(nullptr, err), "zero_mapped_pools: " + err);
        cuda_ok(cudaDeviceSynchronize(), "sync after zero");
        {
            std::vector<uint8_t> h(4096);
            cudaMemcpy(h.data(), kp0, 4096, cudaMemcpyDeviceToHost);
            bool all_zero = true;
            for (uint8_t b : h)
                if (b) { all_zero = false; break; }
            check(all_zero, "zero_mapped_pools cleared KV");
        }
        check(alloc.needs_reclaim(), "grown allocator needs reclaim");

        // Reclaim on reset: shrinks KV, remaps expert tails, restores slots.
        restored.clear();
        check(alloc.reclaim(err), "reclaim: " + err);
        const ElasticKvStats& st2 = alloc.stats();
        check(alloc.mapped_tokens() == 16384, "reclaim mapped_tokens == 16384");
        check(int(restored.size()) == int(st1.evicted_slots), "on_restore count matches");
        check(st2.reclaimed_slots == st1.evicted_slots, "reclaimed_slots matches");
        check(alloc.hot_limit(0) == kHot && alloc.hot_limit(1) == kHot,
              "reclaim restores hot_limit");
        check(st2.expert_mapped_chunks == st0.expert_mapped_chunks,
              "reclaim remaps all expert chunks");
        check(st2.kv_mapped_chunks == st2.kv_initial_chunks, "KV chunks back to initial");
        check(!alloc.needs_reclaim(), "no reclaim needed after reclaim");
        check(alloc.needs_mapping(16384) == false && alloc.needs_mapping(16385) == true,
              "capacity renewed after reclaim");
        {
            bool rest_ok = true;
            for (const auto& r : restored) {
                const int want = ((r.layer * 64 + r.slot) % 256);
                if (r.expert != want) rest_ok = false;
            }
            check(rest_ok, "restored experts are base slot ids");
            // Check all evicted slots were restored.
            std::vector<int> seen(size_t(kLayers) * kHot, 0);
            for (const auto& r : restored) seen[size_t(r.layer) * kHot + size_t(r.slot)] = 1;
            for (const auto& r : evicted)
                if (!seen[size_t(r.layer) * kHot + size_t(r.slot)]) rest_ok = false;
            check(rest_ok, "all evicted slots restored");
        }
        const size_t free_after_reclaim = free_bytes();
        std::printf("[info] free: baseline=%.1f MiB alloc=%.1f MiB reclaim=%.1f MiB\n",
                    double(free0) / 1048576.0, double(free_after_alloc2) / 1048576.0,
                    double(free_after_reclaim) / 1048576.0);
        check(free_after_reclaim + (size_t(2) << 20) >= free_after_alloc2,
              "reclaim releases fresh chunks (free VRAM restored)");
        // Re-growth after reclaim: no leak, same behavior.
        evicted.clear();
        restored.clear();
        check(alloc.ensure_tokens(131072, err), "ensure_tokens #2: " + err);
        check(alloc.hot_limit(0) <= kHot && alloc.hot_limit(0) >= kFloor,
              "second growth hot_limit sane");
        check(alloc.reclaim(err), "reclaim #2: " + err);
        check(alloc.hot_limit(0) == kHot && alloc.hot_limit(1) == kHot,
              "second reclaim restores hot_limit");
        check(!alloc.needs_reclaim(), "second reclaim clean");
    }
    const size_t free_end = free_bytes();
    std::printf("[info] free after destructor = %.1f MiB (baseline %.1f MiB)\n",
                double(free_end) / 1048576.0, double(free0) / 1048576.0);
    check(free_end + (size_t(16) << 20) >= free0, "no VRAM leak after allocator teardown");
}

}  // namespace

int main() {
    cudaError_t e = cudaFree(nullptr);
    if (e != cudaSuccess) {
        std::printf("CUDA init failed: %s\n", cudaGetErrorString(e));
        return 1;
    }
    test_planner();
    test_allocator();
    std::printf("ELASTIC_KV_UNIT: %s (%d/%d checks)\n", g_fail == 0 ? "PASS" : "FAIL",
                g_checks - g_fail, g_checks);
    return g_fail == 0 ? 0 : 1;
}
