#include "memory/elastic_kv.h"

#include "kernels/cuda/qsa.h"

#include <cuda.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace q4 {
namespace {

constexpr uint8_t kKindFresh = 0;   // cuMemCreate'd at KV growth time
constexpr uint8_t kKindExpert = 1;  // created at load for a hot expert array
constexpr uint8_t kKindKvInit = 2;  // created at load for the initial KV slice

struct HandleRef {
    CUmemGenericAllocationHandle h = 0;
    uint8_t kind = 0;
};

bool cu_ok(CUresult r, const char* what, std::string& err) {
    if (r == CUDA_SUCCESS) return true;
    const char* s = nullptr;
    cuGetErrorString(r, &s);
    err = std::string("elastic_kv: ") + what + ": " + (s ? s : "unknown") +
          " (CUresult=" + std::to_string(int(r)) + ")";
    return false;
}

uint64_t align_up_u64(uint64_t v, uint64_t a) {
    if (a == 0) return v;
    return ((v + a - 1) / a) * a;
}

struct KvArray {
    int layer = 0;
    int which = 0;  // 0 k_pool, 1 k_scale, 2 v_pool, 3 v_scale
    CUdeviceptr va = 0;
    uint64_t va_bytes = 0;
    uint64_t full_linear_bytes = 0;
    int init_chunks = 0;
    int mapped = 0;
    std::vector<CUmemGenericAllocationHandle> handles;
    std::vector<uint8_t> kinds;
};

struct ExpertArray {
    int layer = 0;
    int which = 0;
    uint64_t stride = 0;
    int init_slots = 0;
    int init_chunks = 0;
    int mapped = 0;
    CUdeviceptr va = 0;
    uint64_t va_bytes = 0;
    std::vector<CUmemGenericAllocationHandle> handles;
    std::vector<uint8_t> kinds;
};

struct PlainArray {
    void* ptr = nullptr;
    uint64_t bytes = 0;
};

}  // namespace

struct ElasticKvAllocator::Impl {
    ElasticKvConfig cfg;
    CUmemAllocationProp prop{};
    uint64_t granularity = 0;
    uint64_t chunk = kElasticKvChunkBytes;
    int max_ctx = 0;
    int init_tokens = 0;
    int mapped_tokens = 0;
    bool driver_ready = false;
    bool expert_configured = false;
    bool expert_ready = false;

    std::vector<KvArray> kv;              // [n_qsa_layers][4]
    std::vector<PlainArray> plain;        // idx_pool/idx_scale/rings
    std::vector<ExpertArray> expert;      // [n_layers*3]
    int kv_layers_allocated = 0;

    ElasticExpertConfig ecfg;
    ElasticKvCallbacks cb;
    std::vector<int> hot_limit;
    std::vector<std::vector<int>> free_cold;
    std::vector<HandleRef> free_handles;
    uint64_t evict_cursor = 0;
    uint64_t yield_cursor = 0;
    ElasticKvStats stats;
    // Transient vision-yield transaction baseline (captured on the first
    // yield_vram_until() of a borrow, consumed by restore_yielded()). Only
    // chunks/slots released inside this borrow are restored, so lent KV
    // chunks and existing cold evictions stay intact across vision encodes.
    bool yield_active = false;
    std::vector<int> yield_base_mapped;              // [expert.size()] chunks
    std::vector<int> yield_base_hot;                 // [n_layers] hot_limit
    std::vector<std::vector<int>> yield_base_cold;   // [n_layers] free_cold

    // ---- helpers ----
    uint64_t kv_linear_bytes(int layer, int which, int tokens) const {
        (void)layer;
        const auto sz = qsa_kv_array_sizes(cfg.kv_mode, uint64_t(tokens));
        switch (which) {
            case 0: return sz.k_pool;
            case 1: return sz.k_scale;
            case 2: return sz.v_pool;
            default: return sz.v_scale;
        }
    }

    int chunks_for_linear(uint64_t bytes) const {
        if (bytes == 0) return 0;
        return int((bytes + chunk - 1) / chunk);
    }

    static uint64_t expert_linear_for_slots(const ExpertArray& a, int slots) {
        return uint64_t(slots) * a.stride;
    }

    int expert_layer_mapped_chunks(int layer) const {
        int n = 0;
        for (int w = 0; w < 3; ++w) n += expert[size_t(layer) * 3 + size_t(w)].mapped;
        return n;
    }

    int expert_layer_chunks_required(int layer, int hot_slots) const {
        int n = 0;
        for (int w = 0; w < 3; ++w) {
            const ExpertArray& a = expert[size_t(layer) * 3 + size_t(w)];
            n += chunks_for_linear(expert_linear_for_slots(a, hot_slots));
        }
        return n;
    }

    bool map_chunk(CUdeviceptr va, CUmemGenericAllocationHandle h, std::string& err) {
        if (!cu_ok(cuMemMap(va, size_t(chunk), 0, h, 0), "cuMemMap", err)) return false;
        CUmemAccessDesc desc{};
        desc.location = prop.location;
        desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        if (!cu_ok(cuMemSetAccess(va, size_t(chunk), &desc, 1), "cuMemSetAccess", err)) {
            cuMemUnmap(va, size_t(chunk));
            return false;
        }
        return true;
    }

    bool release_handle(CUmemGenericAllocationHandle h, std::string& err) {
        return cu_ok(cuMemRelease(h), "cuMemRelease", err);
    }

    bool create_chunk(CUmemGenericAllocationHandle& h, std::string& err) {
        return cu_ok(cuMemCreate(&h, size_t(chunk), &prop, 0), "cuMemCreate", err);
    }

    void refresh_stats() {
        stats.chunk_bytes = chunk;
        stats.kv_mapped_chunks = 0;
        stats.expert_mapped_chunks = 0;
        stats.expert_mapped_bytes = 0;
        stats.expert_linear_bytes = 0;
        stats.kv_vmm_linear_initial = 0;
        stats.kv_vmm_linear_full = 0;
        stats.kv_full_chunks = 0;
        stats.kv_initial_chunks = 0;
        uint64_t lin_now = 0;
        for (const auto& a : kv) {
            stats.kv_mapped_chunks += uint64_t(a.mapped);
            stats.kv_vmm_linear_initial += kv_linear_bytes(a.layer, a.which, init_tokens);
            stats.kv_vmm_linear_full += kv_linear_bytes(a.layer, a.which, max_ctx);
            stats.kv_full_chunks +=
                uint64_t(chunks_for_linear(kv_linear_bytes(a.layer, a.which, max_ctx)));
            stats.kv_initial_chunks += uint64_t(a.init_chunks);
            lin_now += kv_linear_bytes(a.layer, a.which, mapped_tokens);
        }
        uint64_t pl = 0;
        for (const auto& p : plain) pl += p.bytes;
        stats.kv_plain_bytes = pl;
        const uint64_t kv_mapped_bytes = stats.kv_mapped_chunks * chunk;
        stats.kv_slack_bytes = kv_mapped_bytes > lin_now ? (kv_mapped_bytes - lin_now) : 0;
        for (const auto& a : expert) {
            stats.expert_mapped_chunks += uint64_t(a.mapped);
            stats.expert_mapped_bytes += uint64_t(a.mapped) * chunk;
            stats.expert_linear_bytes += expert_linear_for_slots(a, ecfg.n_hot);
        }
        stats.expert_slack_bytes = stats.expert_mapped_bytes > stats.expert_linear_bytes
                                       ? (stats.expert_mapped_bytes - stats.expert_linear_bytes)
                                       : 0;
    }

    bool evict_one_chunk(std::string& err) {
        if (!expert_configured || !expert_ready) {
            err = "elastic_kv: no expert arrays configured for eviction";
            return false;
        }
        const int L = ecfg.n_layers;
        for (int tries = 0; tries < L; ++tries) {
            const int l = int((evict_cursor + uint64_t(tries)) % uint64_t(L));
            const int h = hot_limit[size_t(l)];
            if (h <= ecfg.hot_floor) continue;
            const int mapped_chunks = expert_layer_mapped_chunks(l);
            int h_new = h - 1;
            int freed = 0;
            while (h_new >= ecfg.hot_floor) {
                const int need = expert_layer_chunks_required(l, h_new);
                freed = mapped_chunks - need;
                if (freed >= 1) break;
                --h_new;
            }
            if (h_new < ecfg.hot_floor || freed < 1) continue;
            const int n_ev = h - h_new;
            if (int(free_cold[size_t(l)].size()) < n_ev) {
                err = "elastic_kv: cold-slot capacity exhausted (layer " + std::to_string(l) +
                      ", need " + std::to_string(n_ev) + ", free " +
                      std::to_string(free_cold[size_t(l)].size()) + ")";
                return false;
            }
            if (!cb.on_evict) {
                err = "elastic_kv: on_evict callback missing";
                return false;
            }
            int popped = 0;
            std::vector<int> popped_cs;
            popped_cs.reserve(size_t(n_ev));
            for (int s = h_new; s < h; ++s) {
                const int e = cb.slot_expert
                                  ? cb.slot_expert(l, s)
                                  : int(ecfg.base_hot_ids[size_t(l) * size_t(ecfg.n_hot) +
                                                          size_t(s)]);
                if (e < 0 || e >= 256) {
                    err = "elastic_kv: invalid slot occupant for layer " + std::to_string(l) +
                          " slot " + std::to_string(s);
                    for (int i = popped - 1; i >= 0; --i)
                        free_cold[size_t(l)].push_back(popped_cs[size_t(i)]);
                    return false;
                }
                const int cs = free_cold[size_t(l)].back();
                free_cold[size_t(l)].pop_back();
                popped_cs.push_back(cs);
                ++popped;
                if (!cb.on_evict(l, s, e, cs, err)) {
                    if (err.empty()) err = "elastic_kv: on_evict reported failure";
                    // best-effort rollback of popped cold slots
                    for (int i = popped - 1; i >= 0; --i)
                        free_cold[size_t(l)].push_back(popped_cs[size_t(i)]);
                    return false;
                }
            }
            // Unmap tail expert chunks: they become free handles for KV.
            int unmapped = 0;
            for (int w = 0; w < 3; ++w) {
                ExpertArray& a = expert[size_t(l) * 3 + size_t(w)];
                const int target = chunks_for_linear(expert_linear_for_slots(a, h_new));
                while (a.mapped > target) {
                    const int idx = a.mapped - 1;
                    if (!cu_ok(cuMemUnmap(a.va + uint64_t(idx) * chunk, size_t(chunk)),
                               "cuMemUnmap(expert)", err))
                        return false;
                    HandleRef ref{a.handles.back(), a.kinds.back()};
                    a.handles.pop_back();
                    a.kinds.pop_back();
                    --a.mapped;
                    free_handles.push_back(ref);
                    ++unmapped;
                }
            }
            if (unmapped < 1) {
                err = "elastic_kv: expert eviction freed no chunk";
                return false;
            }
            hot_limit[size_t(l)] = h_new;
            stats.evicted_slots += uint64_t(n_ev);
            ++stats.evict_events;
            evict_cursor = uint64_t(l + 1) % uint64_t(L);
            refresh_stats();
            return true;
        }
        err = "elastic_kv: tail hot-expert eviction capacity exhausted (hot_floor=" +
              std::to_string(ecfg.hot_floor) + ")";
        return false;
    }

    void snapshot_yield_baseline() {
        if (yield_active) return;
        yield_base_mapped.resize(expert.size());
        for (size_t i = 0; i < expert.size(); ++i)
            yield_base_mapped[i] = expert[i].mapped;
        yield_base_hot = hot_limit;
        yield_base_cold = free_cold;
        yield_active = true;
    }

    // Phase 12C: evict tail slots on one layer down to `min_hot` and UNMAP +
    // RELEASE (not recycle) the freed expert chunks so physical VRAM actually
    // returns to the driver's free pool. Returns the number of released 2 MiB
    // chunks. When cb.on_yield is set the cold pool is not touched (the slots
    // are restored from base_hot_ids by restore_yielded()).
    bool yield_one_step(int& released, int min_hot, std::string& err) {
        released = 0;
        if (!expert_configured || !expert_ready) {
            err = "elastic_kv: no expert arrays configured for yield";
            return false;
        }
        const int L = ecfg.n_layers;
        for (int tries = 0; tries < L; ++tries) {
            const int l = int((yield_cursor + uint64_t(tries)) % uint64_t(L));
            const int h = hot_limit[size_t(l)];
            if (h <= min_hot) continue;
            const int mapped_chunks = expert_layer_mapped_chunks(l);
            int h_new = h - 1;
            int freed = 0;
            while (h_new >= min_hot) {
                const int need = expert_layer_chunks_required(l, h_new);
                freed = mapped_chunks - need;
                if (freed >= 1) break;
                --h_new;
            }
            if (h_new < min_hot || freed < 1) continue;
            const int n_ev = h - h_new;
            if (cb.on_yield) {
                // Validate all occupants before touching any state. The
                // on_yield hook only clears host slot maps; the base experts
                // come back via on_restore when restore_yielded() runs.
                int ids[256];
                for (int s = h_new; s < h; ++s) {
                    const int e =
                        cb.slot_expert ? cb.slot_expert(l, s)
                                       : int(ecfg.base_hot_ids[size_t(l) * size_t(ecfg.n_hot) +
                                                               size_t(s)]);
                    if (e < 0 || e >= 256) {
                        err = "elastic_kv: invalid slot occupant during yield (layer " +
                              std::to_string(l) + " slot " + std::to_string(s) + ")";
                        return false;
                    }
                    ids[s - h_new] = e;
                }
                for (int s = h_new; s < h; ++s) {
                    if (!cb.on_yield(l, s, ids[s - h_new], err)) {
                        if (err.empty()) err = "elastic_kv: on_yield reported failure";
                        return false;
                    }
                }
            } else {
                if (int(free_cold[size_t(l)].size()) < n_ev) {
                    err = "elastic_kv: cold-slot capacity exhausted during yield (layer " +
                          std::to_string(l) + ", need " + std::to_string(n_ev) + ", free " +
                          std::to_string(free_cold[size_t(l)].size()) + ")";
                    return false;
                }
                if (!cb.on_evict) {
                    err = "elastic_kv: on_evict callback missing";
                    return false;
                }
                std::vector<int> popped_cs;
                popped_cs.reserve(size_t(n_ev));
                for (int s = h_new; s < h; ++s) {
                    const int e =
                        cb.slot_expert ? cb.slot_expert(l, s)
                                       : int(ecfg.base_hot_ids[size_t(l) * size_t(ecfg.n_hot) +
                                                               size_t(s)]);
                    if (e < 0 || e >= 256) {
                        err = "elastic_kv: invalid slot occupant during yield (layer " +
                              std::to_string(l) + " slot " + std::to_string(s) + ")";
                        for (size_t i = popped_cs.size(); i > 0; --i)
                            free_cold[size_t(l)].push_back(popped_cs[i - 1]);
                        return false;
                    }
                    if (free_cold[size_t(l)].empty()) {
                        err = "elastic_kv: cold pool empty during yield";
                        for (size_t i = popped_cs.size(); i > 0; --i)
                            free_cold[size_t(l)].push_back(popped_cs[i - 1]);
                        return false;
                    }
                    const int cs = free_cold[size_t(l)].back();
                    free_cold[size_t(l)].pop_back();
                    popped_cs.push_back(cs);
                    if (!cb.on_evict(l, s, e, cs, err)) {
                        if (err.empty()) err = "elastic_kv: on_evict reported failure";
                        for (size_t i = popped_cs.size(); i > 0; --i)
                            free_cold[size_t(l)].push_back(popped_cs[i - 1]);
                        return false;
                    }
                }
            }
            int rel = 0;
            for (int w = 0; w < 3; ++w) {
                ExpertArray& a = expert[size_t(l) * 3 + size_t(w)];
                const int target =
                    chunks_for_linear(expert_linear_for_slots(a, h_new));
                while (a.mapped > target) {
                    const int idx = a.mapped - 1;
                    if (!cu_ok(cuMemUnmap(a.va + uint64_t(idx) * chunk, size_t(chunk)),
                               "cuMemUnmap(expert-yield)", err))
                        return false;
                    const CUmemGenericAllocationHandle hd = a.handles.back();
                    a.handles.pop_back();
                    a.kinds.pop_back();
                    --a.mapped;
                    if (!cu_ok(cuMemRelease(hd), "cuMemRelease(expert-yield)", err))
                        return false;
                    ++rel;
                }
            }
            if (rel < 1) {
                err = "elastic_kv: yield freed no chunk";
                return false;
            }
            hot_limit[size_t(l)] = h_new;
            stats.evicted_slots += uint64_t(n_ev);
            ++stats.evict_events;
            yield_cursor = uint64_t(l + 1) % uint64_t(L);
            refresh_stats();
            released = rel;
            return true;
        }
        err = "elastic_kv: tail hot-expert yield capacity exhausted (min_hot=" +
              std::to_string(min_hot) + ", hot_floor=" +
              std::to_string(ecfg.hot_floor) + ")";
        return false;
    }

    bool acquire_chunk(HandleRef& out, std::string& err) {
        if (!free_handles.empty()) {
            out = free_handles.back();
            free_handles.pop_back();
            return true;
        }
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            err = "elastic_kv: cudaMemGetInfo failed";
            return false;
        }
        stats.last_free_bytes = free_b;
        if (free_b < stats.min_free_bytes) stats.min_free_bytes = free_b;
        if (uint64_t(free_b) >= cfg.headroom_bytes + chunk) {
            CUmemGenericAllocationHandle h = 0;
            if (cuMemCreate(&h, size_t(chunk), &prop, 0) == CUDA_SUCCESS) {
                ++stats.fresh_chunks_created;
                out = HandleRef{h, kKindFresh};
                return true;
            }
            // Fall through to eviction when cuMemCreate fails (OOM/fragmented).
        }
        if (!cb.on_evict) {
            err = "elastic_kv: free VRAM " + std::to_string(free_b >> 20) +
                  " MiB below headroom and no eviction callback";
            return false;
        }
        if (!evict_one_chunk(err)) return false;
        if (free_handles.empty()) {
            err = "elastic_kv: eviction produced no free chunk";
            return false;
        }
        out = free_handles.back();
        free_handles.pop_back();
        return true;
    }
};

ElasticKvAllocator::ElasticKvAllocator() : impl_(std::make_unique<Impl>()) {}
ElasticKvAllocator::~ElasticKvAllocator() {
    if (!impl_) return;
    Impl& I = *impl_;
    // Release all mapped chunks and reserved VA. Driver errors are ignored
    // during teardown (context may already be shutting down).
    for (auto& a : I.kv) {
        for (int i = 0; i < a.mapped && i < int(a.handles.size()); ++i) {
            cuMemUnmap(a.va + uint64_t(i) * I.chunk, size_t(I.chunk));
            cuMemRelease(a.handles[size_t(i)]);
        }
        a.handles.clear();
        a.kinds.clear();
        if (a.va) cuMemAddressFree(a.va, size_t(a.va_bytes));
        a.va = 0;
    }
    I.kv.clear();
    for (auto& a : I.expert) {
        for (int i = 0; i < a.mapped && i < int(a.handles.size()); ++i) {
            cuMemUnmap(a.va + uint64_t(i) * I.chunk, size_t(I.chunk));
            cuMemRelease(a.handles[size_t(i)]);
        }
        a.handles.clear();
        a.kinds.clear();
        if (a.va) cuMemAddressFree(a.va, size_t(a.va_bytes));
        a.va = 0;
    }
    I.expert.clear();
    for (const auto& ref : I.free_handles) cuMemRelease(ref.h);
    I.free_handles.clear();
    for (const auto& p : I.plain) {
        if (p.ptr) cudaFree(p.ptr);
    }
    I.plain.clear();
}

bool ElasticKvAllocator::init(const ElasticKvConfig& cfg, std::string& err) {
    Impl& I = *impl_;
    if (I.driver_ready) {
        err = "elastic_kv: init called twice";
        return false;
    }
    if (cfg.kv_mode < kQsaKvInt8 || cfg.kv_mode > kQsaKvK5V3Rot) {
        err = "elastic_kv: unsupported kv_mode " + std::to_string(cfg.kv_mode);
        return false;
    }
    if (cfg.kv_page_size <= 0 || cfg.max_ctx_tokens <= 0 || cfg.initial_tokens <= 0) {
        err = "elastic_kv: invalid config";
        return false;
    }
    I.cfg = cfg;
    // Wave 4A: the 64 MiB headroom reserve kept EXL3 at a 12-slot eviction even
    // at 32K (exact 2 MiB chunk boundaries need 70 fresh chunks = 140 MiB vs
    // 124 MiB usable). 48 MiB still keeps a large free-VRAM safety margin while
    // letting the 32K prompt+headroom map with zero hot-expert evictions.
    if (I.cfg.headroom_bytes > (48ull << 20)) I.cfg.headroom_bytes = 48ull << 20;
    I.max_ctx = (cfg.max_ctx_tokens / cfg.kv_page_size) * cfg.kv_page_size;
    I.init_tokens = std::min(I.max_ctx, cfg.initial_tokens);
    I.init_tokens = std::max(cfg.kv_page_size, (I.init_tokens / cfg.kv_page_size) * cfg.kv_page_size);
    I.mapped_tokens = 0;
    I.prop = CUmemAllocationProp{};
    I.prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    I.prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    I.prop.location.id = cfg.device;

    CUresult r = cuInit(0);
    if (!cu_ok(r, "cuInit", err)) return false;
    CUcontext cur = nullptr;
    r = cuCtxGetCurrent(&cur);
    if (!cu_ok(r, "cuCtxGetCurrent", err)) return false;
    if (!cur) {
        err = "elastic_kv: no current CUDA context";
        return false;
    }
    r = cuMemGetAllocationGranularity(&I.granularity, &I.prop,
                                      CU_MEM_ALLOC_GRANULARITY_MINIMUM);
    if (!cu_ok(r, "cuMemGetAllocationGranularity", err)) return false;
    if (I.granularity == 0 || (I.chunk % I.granularity) != 0) {
        err = "elastic_kv: driver granularity " + std::to_string(I.granularity) +
              " does not divide chunk size " + std::to_string(I.chunk);
        return false;
    }
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        err = "elastic_kv: cudaMemGetInfo failed at init";
        return false;
    }
    I.stats.last_free_bytes = free_b;
    I.stats.min_free_bytes = free_b;
    I.driver_ready = true;
    return true;
}

bool ElasticKvAllocator::alloc_kv_layer(ElasticKvLayerPools& out, std::string& err) {
    Impl& I = *impl_;
    out = ElasticKvLayerPools{};
    if (!I.driver_ready) {
        err = "elastic_kv: alloc_kv_layer before init";
        return false;
    }
    const int layer = I.kv_layers_allocated;
    if (layer >= I.cfg.n_qsa_layers) {
        err = "elastic_kv: too many KV layers";
        return false;
    }
    const uint64_t chunk = I.chunk;
    // Reserve VA for the 4 large arrays; map only the initial slice.
    for (int w = 0; w < 4; ++w) {
        KvArray a;
        a.layer = layer;
        a.which = w;
        const uint64_t full_b = I.kv_linear_bytes(layer, w, I.max_ctx);
        const uint64_t init_b = I.kv_linear_bytes(layer, w, I.init_tokens);
        a.full_linear_bytes = full_b;
        a.va_bytes = std::max<uint64_t>(chunk, align_up_u64(full_b, chunk));
        a.init_chunks = I.chunks_for_linear(init_b);
        a.mapped = a.init_chunks;
        if (!cu_ok(cuMemAddressReserve(&a.va, size_t(a.va_bytes), size_t(chunk), 0, 0),
                   "cuMemAddressReserve(kv)", err))
            return false;
        a.handles.reserve(size_t(a.init_chunks));
        a.kinds.reserve(size_t(a.init_chunks));
        for (int i = 0; i < a.init_chunks; ++i) {
            CUmemGenericAllocationHandle h = 0;
            if (!cu_ok(cuMemCreate(&h, size_t(chunk), &I.prop, 0), "cuMemCreate(kv-init)",
                       err)) {
                cuMemAddressFree(a.va, size_t(a.va_bytes));
                return false;
            }
            if (!I.map_chunk(a.va + uint64_t(i) * chunk, h, err)) {
                cuMemRelease(h);
                for (int j = 0; j < i; ++j) {
                    cuMemUnmap(a.va + uint64_t(j) * chunk, size_t(chunk));
                    cuMemRelease(a.handles[size_t(j)]);
                }
                cuMemAddressFree(a.va, size_t(a.va_bytes));
                return false;
            }
            a.handles.push_back(h);
            a.kinds.push_back(kKindKvInit);
        }
        I.kv.push_back(std::move(a));
    }
    // Plain full-size arrays: compact pooled indexer key/scale + raw ring.
    const uint64_t pool_slots = uint64_t(I.max_ctx) / 4ull + 2ull;
    const uint64_t plain_sizes[4] = {
        pool_slots * qsa_kv_idx_pool_key_bytes(I.cfg.kv_mode),
        pool_slots * 8ull,
        uint64_t(kQsaRawRing) * qsa_kv_idx_raw_bytes(I.cfg.kv_mode),
        uint64_t(kQsaRawRing) * 8ull,
    };
    void* plain_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
    for (int i = 0; i < 4; ++i) {
        if (plain_sizes[i] == 0) continue;
        if (cudaMalloc(&plain_ptrs[i], size_t(plain_sizes[i])) != cudaSuccess) {
            err = "elastic_kv: cudaMalloc plain KV array failed (" +
                  std::to_string(plain_sizes[i]) + " B)";
            for (int j = 0; j < i; ++j) {
                if (plain_ptrs[j]) cudaFree(plain_ptrs[j]);
            }
            return false;
        }
        I.plain.push_back(PlainArray{plain_ptrs[i], plain_sizes[i]});
    }
    // Locate this layer's 4 VMM arrays (they are contiguous, appended in order).
    const size_t base = size_t(layer) * 4;
    out.k_pool = reinterpret_cast<int8_t*>(I.kv[base + 0].va);
    out.k_scale = reinterpret_cast<uint16_t*>(I.kv[base + 1].va);
    out.v_pool = reinterpret_cast<int8_t*>(I.kv[base + 2].va);
    out.v_scale = reinterpret_cast<uint16_t*>(I.kv[base + 3].va);
    out.idx_pool = reinterpret_cast<int8_t*>(plain_ptrs[0]);
    out.idx_scale = reinterpret_cast<uint16_t*>(plain_ptrs[1]);
    out.idx_ring = reinterpret_cast<int8_t*>(plain_ptrs[2]);
    out.idx_ring_sc = reinterpret_cast<uint16_t*>(plain_ptrs[3]);
    ++I.kv_layers_allocated;
    I.mapped_tokens = std::max(I.mapped_tokens, I.init_tokens);
    I.refresh_stats();
    return true;
}

bool ElasticKvAllocator::configure_experts(const ElasticExpertConfig& ecfg, std::string& err) {
    Impl& I = *impl_;
    if (ecfg.n_layers <= 0 || ecfg.n_hot <= 0 || ecfg.n_hot > 256) {
        err = "elastic_kv: invalid expert config";
        return false;
    }
    if (ecfg.hot_floor < 0 || ecfg.hot_floor > ecfg.n_hot || ecfg.cold_init < 0 ||
        ecfg.cold_cap < ecfg.cold_init || ecfg.cold_cap > 256) {
        err = "elastic_kv: invalid expert floor/cold capacity";
        return false;
    }
    if (int(ecfg.strides.size()) != ecfg.n_layers * 3) {
        err = "elastic_kv: strides must be [n_layers*3]";
        return false;
    }
    for (uint64_t s : ecfg.strides) {
        if (s == 0 || s > (1ull << 30)) {
            err = "elastic_kv: invalid expert stride";
            return false;
        }
    }
    if (int(ecfg.base_hot_ids.size()) != ecfg.n_layers * ecfg.n_hot) {
        err = "elastic_kv: base_hot_ids size mismatch";
        return false;
    }
    I.ecfg = ecfg;
    I.hot_limit.assign(size_t(ecfg.n_layers), ecfg.n_hot);
    I.free_cold.assign(size_t(ecfg.n_layers), {});
    for (int l = 0; l < ecfg.n_layers; ++l) {
        auto& st = I.free_cold[size_t(l)];
        st.clear();
        for (int cs = ecfg.cold_cap - 1; cs >= ecfg.cold_init; --cs) st.push_back(cs);
    }
    I.expert.assign(size_t(ecfg.n_layers) * 3, ExpertArray{});
    for (int l = 0; l < ecfg.n_layers; ++l) {
        for (int w = 0; w < 3; ++w) {
            ExpertArray& a = I.expert[size_t(l) * 3 + size_t(w)];
            a.layer = l;
            a.which = w;
            a.stride = ecfg.strides[size_t(l) * 3 + size_t(w)];
            a.init_slots = ecfg.n_hot;
        }
    }
    I.expert_configured = true;
    I.expert_ready = false;
    I.evict_cursor = 0;
    return true;
}

bool ElasticKvAllocator::alloc_expert_array(void** out, int layer, int which,
                                            std::string& err) {
    Impl& I = *impl_;
    if (!out) {
        err = "elastic_kv: null out pointer";
        return false;
    }
    *out = nullptr;
    if (!I.expert_configured) {
        err = "elastic_kv: configure_experts must precede alloc_expert_array";
        return false;
    }
    if (layer < 0 || layer >= I.ecfg.n_layers || which < 0 || which >= 3) {
        err = "elastic_kv: expert array index out of range";
        return false;
    }
    ExpertArray& a = I.expert[size_t(layer) * 3 + size_t(which)];
    if (a.va != 0) {
        err = "elastic_kv: expert array already allocated";
        return false;
    }
    const uint64_t chunk = I.chunk;
    const uint64_t linear = uint64_t(a.init_slots) * a.stride;
    a.init_chunks = I.chunks_for_linear(linear);
    a.va_bytes = std::max<uint64_t>(chunk, align_up_u64(linear, chunk));
    a.mapped = 0;
    if (!cu_ok(cuMemAddressReserve(&a.va, size_t(a.va_bytes), size_t(chunk), 0, 0),
               "cuMemAddressReserve(expert)", err))
        return false;
    a.handles.reserve(size_t(a.init_chunks));
    a.kinds.reserve(size_t(a.init_chunks));
    for (int i = 0; i < a.init_chunks; ++i) {
        CUmemGenericAllocationHandle h = 0;
        if (!cu_ok(cuMemCreate(&h, size_t(chunk), &I.prop, 0), "cuMemCreate(expert)",
                   err)) {
            for (int j = 0; j < a.mapped; ++j) {
                cuMemUnmap(a.va + uint64_t(j) * chunk, size_t(chunk));
                cuMemRelease(a.handles[size_t(j)]);
            }
            cuMemAddressFree(a.va, size_t(a.va_bytes));
            a.va = 0;
            a.handles.clear();
            a.kinds.clear();
            a.mapped = 0;
            return false;
        }
        if (!I.map_chunk(a.va + uint64_t(i) * chunk, h, err)) {
            cuMemRelease(h);
            for (int j = 0; j < a.mapped; ++j) {
                cuMemUnmap(a.va + uint64_t(j) * chunk, size_t(chunk));
                cuMemRelease(a.handles[size_t(j)]);
            }
            cuMemAddressFree(a.va, size_t(a.va_bytes));
            a.va = 0;
            a.handles.clear();
            a.kinds.clear();
            a.mapped = 0;
            return false;
        }
        a.handles.push_back(h);
        a.kinds.push_back(kKindExpert);
        ++a.mapped;
    }
    bool all = true;
    for (const auto& x : I.expert) {
        if (x.va == 0) {
            all = false;
            break;
        }
    }
    I.expert_ready = all;
    I.refresh_stats();
    *out = reinterpret_cast<void*>(a.va);
    return true;
}

void ElasticKvAllocator::set_callbacks(ElasticKvCallbacks cb) { impl_->cb = std::move(cb); }

bool ElasticKvAllocator::needs_mapping(int needed_tokens) const {
    const Impl& I = *impl_;
    if (needed_tokens <= 0) return false;
    for (const auto& a : I.kv) {
        const uint64_t lin = I.kv_linear_bytes(a.layer, a.which, needed_tokens);
        if (I.chunks_for_linear(lin) > a.mapped) return true;
    }
    return false;
}

int ElasticKvAllocator::chunks_to_map(int needed_tokens) const {
    const Impl& I = *impl_;
    if (needed_tokens <= 0) return 0;
    int total = 0;
    for (const auto& a : I.kv) {
        const uint64_t lin = I.kv_linear_bytes(a.layer, a.which, needed_tokens);
        const int target = I.chunks_for_linear(lin);
        if (target > a.mapped) total += target - a.mapped;
    }
    return total;
}
int ElasticKvAllocator::fresh_token_ceiling(int64_t free_bytes, uint64_t reserve_bytes,
                                            int upper_tokens) const {
    const Impl& I = *impl_;
    if (upper_tokens <= 0) return 0;
    if (upper_tokens > I.max_ctx) upper_tokens = I.max_ctx;
    if (free_bytes <= int64_t(reserve_bytes)) return 0;
    const int64_t budget = free_bytes - int64_t(reserve_bytes);
    const int64_t max_chunks = budget / int64_t(I.chunk);
    if (max_chunks <= 0) return 0;
    if (int64_t(chunks_to_map(upper_tokens)) <= max_chunks) return upper_tokens;
    int lo = 0, hi = upper_tokens;
    while (lo < hi) {
        const int mid = lo + (hi - lo + 1) / 2;
        if (mid <= 0 || int64_t(chunks_to_map(mid)) <= max_chunks) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

uint64_t ElasticKvAllocator::headroom_bytes() const { return impl_->cfg.headroom_bytes; }

bool ElasticKvAllocator::ensure_tokens(int needed_tokens, std::string& err) {
    Impl& I = *impl_;
    if (needed_tokens <= 0) return true;
    if (needed_tokens > I.max_ctx) {
        err = "elastic_kv: needed_tokens " + std::to_string(needed_tokens) +
              " exceeds max_ctx_tokens " + std::to_string(I.max_ctx);
        return false;
    }
    if (I.kv.empty()) {
        err = "elastic_kv: KV not allocated";
        return false;
    }
    bool any = false;
    const uint64_t chunk = I.chunk;
    for (auto& a : I.kv) {
        const uint64_t lin = I.kv_linear_bytes(a.layer, a.which, needed_tokens);
        const int target = I.chunks_for_linear(lin);
        while (a.mapped < target) {
            HandleRef ref;
            if (!I.acquire_chunk(ref, err)) return false;
            if (!I.map_chunk(a.va + uint64_t(a.mapped) * chunk, ref.h, err)) {
                I.free_handles.push_back(ref);
                return false;
            }
            a.handles.push_back(ref.h);
            a.kinds.push_back(ref.kind);
            ++a.mapped;
            if (ref.kind == kKindExpert) ++I.stats.chunks_lent_from_experts;
            any = true;
        }
    }
    if (any) {
        ++I.stats.growth_events;
        if (needed_tokens > I.mapped_tokens) I.mapped_tokens = needed_tokens;
        I.refresh_stats();
    }
    return true;
}

bool ElasticKvAllocator::needs_reclaim() const {
    const Impl& I = *impl_;
    for (const auto& a : I.kv) {
        if (a.mapped > a.init_chunks) return true;
    }
    for (int h : I.hot_limit) {
        if (h < I.ecfg.n_hot) return true;
    }
    if (!I.free_handles.empty()) return true;
    return I.mapped_tokens > I.init_tokens;
}

bool ElasticKvAllocator::reclaim(std::string& err) {
    Impl& I = *impl_;
    if (I.kv.empty()) return true;
    if (I.yield_active) {
        std::string ye;
        if (!restore_yielded(ye)) {
            err = "elastic_kv: reclaim during active yield: " + ye;
            return false;
        }
    }
    const bool any_growth = [&] {
        for (const auto& a : I.kv) {
            if (a.mapped > a.init_chunks) return true;
        }
        return false;
    }();
    bool any_evict = false;
    if (I.expert_configured) {
        for (int l = 0; l < I.ecfg.n_layers; ++l) {
            if (I.hot_limit[size_t(l)] < I.ecfg.n_hot) {
                any_evict = true;
                break;
            }
        }
    }
    if (!any_growth && !any_evict && I.free_handles.empty()) {
        I.mapped_tokens = std::min(I.mapped_tokens, I.init_tokens);
        // Deterministic sequence reset: restart the eviction round-robin so a
        // repeated sequence evicts the same layers/slots as the first pass.
        I.evict_cursor = 0;
        I.yield_cursor = 0;
        I.refresh_stats();
        return true;
    }
    const uint64_t chunk = I.chunk;
    std::vector<HandleRef> expert_returns;
    // 1) Unmap KV chunks above the initial slice. Expert-origin handles are
    //    collected for expert remap; fresh handles are released to the driver.
    for (auto& a : I.kv) {
        while (a.mapped > a.init_chunks) {
            const int idx = a.mapped - 1;
            if (!cu_ok(cuMemUnmap(a.va + uint64_t(idx) * chunk, size_t(chunk)),
                       "cuMemUnmap(kv-reclaim)", err))
                return false;
            HandleRef ref{a.handles.back(), a.kinds.back()};
            a.handles.pop_back();
            a.kinds.pop_back();
            --a.mapped;
            if (ref.kind == kKindFresh) {
                if (!I.release_handle(ref.h, err)) return false;
                ++I.stats.fresh_chunks_released;
            } else {
                if (ref.kind == kKindExpert && I.stats.chunks_lent_from_experts > 0)
                    --I.stats.chunks_lent_from_experts;
                expert_returns.push_back(ref);
            }
        }
    }
    for (const auto& ref : I.free_handles) {
        if (ref.kind == kKindFresh) {
            if (!I.release_handle(ref.h, err)) return false;
            ++I.stats.fresh_chunks_released;
        } else {
            if (ref.kind == kKindExpert && I.stats.chunks_lent_from_experts > 0)
                --I.stats.chunks_lent_from_experts;
            expert_returns.push_back(ref);
        }
    }
    I.free_handles.clear();
    // 2) Remap expert VA tails up to the load-time chunk counts.
    if (!I.expert.empty()) {
        for (auto& a : I.expert) {
            while (a.mapped < a.init_chunks) {
                if (expert_returns.empty()) {
                    err = "elastic_kv: reclaim handle count mismatch (short " +
                          std::to_string(a.init_chunks - a.mapped) + " for layer " +
                          std::to_string(a.layer) + " array " + std::to_string(a.which) + ")";
                    return false;
                }
                HandleRef ref = expert_returns.back();
                expert_returns.pop_back();
                if (ref.kind != kKindExpert) {
                    err = "elastic_kv: reclaim returned non-expert chunk handle";
                    return false;
                }
                if (!I.map_chunk(a.va + uint64_t(a.mapped) * chunk, ref.h, err)) return false;
                a.handles.push_back(ref.h);
                a.kinds.push_back(ref.kind);
                ++a.mapped;
                ++I.stats.chunks_returned_to_experts;
            }
        }
    }
    if (!expert_returns.empty()) {
        err = "elastic_kv: reclaim handle leak (" + std::to_string(expert_returns.size()) +
              " unused expert chunks)";
        return false;
    }
    // 3) Restore evicted hot slots (re-upload base weights / reset maps).
    if (any_evict) {
        if (!I.cb.on_restore) {
            err = "elastic_kv: on_restore callback missing";
            return false;
        }
        for (int l = 0; l < I.ecfg.n_layers; ++l) {
            const int h = I.hot_limit[size_t(l)];
            for (int s = h; s < I.ecfg.n_hot; ++s) {
                const int e = int(I.ecfg.base_hot_ids[size_t(l) * size_t(I.ecfg.n_hot) +
                                                      size_t(s)]);
                if (!I.cb.on_restore(l, s, e, err)) return false;
                ++I.stats.reclaimed_slots;
            }
            I.hot_limit[size_t(l)] = I.ecfg.n_hot;
            auto& st = I.free_cold[size_t(l)];
            st.clear();
            for (int cs = I.ecfg.cold_cap - 1; cs >= I.ecfg.cold_init; --cs) st.push_back(cs);
        }
    }
    I.mapped_tokens = I.init_tokens;
    // Deterministic sequence reset: after reclaim restores every hot slot and
    // the cold free lists, restart the eviction round-robin so the next
    // sequence produces the identical hot/cold expert mapping as the first.
    I.evict_cursor = 0;
    I.yield_cursor = 0;
    I.refresh_stats();
    return true;
}

bool ElasticKvAllocator::yield_vram_until(uint64_t target_free_bytes,
                                          int& chunks_released, std::string& err,
                                          int min_hot_slots) {
    Impl& I = *impl_;
    chunks_released = 0;
    err.clear();
    if (!I.driver_ready) {
        err = "elastic_kv: yield_vram_until before init";
        return false;
    }
    int min_hot = min_hot_slots;
    if (min_hot < 0) min_hot = I.ecfg.hot_floor;
    if (I.ecfg.n_layers > 0)
        min_hot = std::max(0, std::min(min_hot, I.ecfg.n_hot));
    I.snapshot_yield_baseline();
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        err = "elastic_kv: cudaMemGetInfo failed";
        return false;
    }
    I.stats.last_free_bytes = free_b;
    if (free_b < I.stats.min_free_bytes) I.stats.min_free_bytes = free_b;
    while (uint64_t(free_b) < target_free_bytes) {
        int rel = 0;
        if (!I.yield_one_step(rel, min_hot, err)) {
            I.refresh_stats();
            return false;
        }
        chunks_released += rel;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            err = "elastic_kv: cudaMemGetInfo failed after yield";
            I.refresh_stats();
            return false;
        }
        I.stats.last_free_bytes = free_b;
        if (free_b < I.stats.min_free_bytes) I.stats.min_free_bytes = free_b;
    }
    return true;
}

bool ElasticKvAllocator::restore_yielded(std::string& err) {
    Impl& I = *impl_;
    err.clear();
    if (!I.yield_active) return true;
    // 1) Re-create and re-map exactly the chunks released by this borrow at
    //    their original VA offsets (per-array pre-yield chunk watermark; KV
    //    lent chunks are never touched).
    for (size_t i = 0; i < I.expert.size(); ++i) {
        ExpertArray& a = I.expert[i];
        const int target = i < I.yield_base_mapped.size()
                               ? I.yield_base_mapped[i]
                               : a.init_chunks;
        while (a.mapped < target) {
            CUmemGenericAllocationHandle h = 0;
            if (!I.create_chunk(h, err)) return false;
            if (!I.map_chunk(a.va + uint64_t(a.mapped) * I.chunk, h, err)) {
                std::string ignore;
                I.release_handle(h, ignore);
                return false;
            }
            a.handles.push_back(h);
            a.kinds.push_back(kKindExpert);
            ++a.mapped;
        }
    }
    // 2) Restore only the slots yielded in this borrow (from base_hot_ids via
    //    the same on_restore path as reclaim step 3). Slots that were already
    //    evicted to the cold pool before the borrow remain evicted.
    if (I.expert_configured) {
        bool any = false;
        for (int l = 0; l < I.ecfg.n_layers; ++l)
            if (I.hot_limit[size_t(l)] < I.yield_base_hot[size_t(l)]) {
                any = true;
                break;
            }
        if (any) {
            if (!I.cb.on_restore) {
                err = "elastic_kv: on_restore callback missing";
                return false;
            }
            for (int l = 0; l < I.ecfg.n_layers; ++l) {
                const int h = I.hot_limit[size_t(l)];
                const int base_h = I.yield_base_hot[size_t(l)];
                for (int s = h; s < base_h; ++s) {
                    const int e = int(
                        I.ecfg.base_hot_ids[size_t(l) * size_t(I.ecfg.n_hot) + size_t(s)]);
                    if (!I.cb.on_restore(l, s, e, err)) return false;
                    ++I.stats.reclaimed_slots;
                }
                I.hot_limit[size_t(l)] = base_h;
            }
        }
    }
    // 3) Restore the cold-slot free list baseline (only the legacy cold-backed
    //    yield path mutates it; the on_yield path leaves it untouched).
    if (I.yield_base_cold.size() == I.free_cold.size())
        I.free_cold = I.yield_base_cold;
    I.yield_active = false;
    I.yield_base_mapped.clear();
    I.yield_base_hot.clear();
    I.yield_base_cold.clear();
    I.refresh_stats();
    return true;
}

bool ElasticKvAllocator::has_yielded() const {
    return impl_->yield_active;
}

bool ElasticKvAllocator::zero_mapped_pools(cudaStream_t stream, std::string& err) {
    Impl& I = *impl_;
    for (const auto& a : I.kv) {
        const uint64_t bytes = I.kv_linear_bytes(a.layer, a.which, I.mapped_tokens);
        if (bytes == 0) continue;
        const uint64_t mapped_bytes = uint64_t(a.mapped) * I.chunk;
        const size_t n = size_t(std::min(bytes, mapped_bytes));
        if (cudaMemsetAsync(reinterpret_cast<void*>(a.va), 0, n, stream) != cudaSuccess) {
            err = "elastic_kv: cudaMemsetAsync(kv pool) failed";
            return false;
        }
    }
    for (const auto& p : I.plain) {
        if (!p.ptr || p.bytes == 0) continue;
        if (cudaMemsetAsync(p.ptr, 0, size_t(p.bytes), stream) != cudaSuccess) {
            err = "elastic_kv: cudaMemsetAsync(plain pool) failed";
            return false;
        }
    }
    return true;
}

int ElasticKvAllocator::mapped_tokens() const { return impl_->mapped_tokens; }
int ElasticKvAllocator::initial_tokens() const { return impl_->init_tokens; }
int ElasticKvAllocator::max_ctx_tokens() const { return impl_->max_ctx; }
int ElasticKvAllocator::hot_limit(int layer) const {
    const Impl& I = *impl_;
    if (layer < 0 || layer >= int(I.hot_limit.size())) return 0;
    return I.hot_limit[size_t(layer)];
}
int ElasticKvAllocator::mapped_kv_chunks() const {
    int n = 0;
    for (const auto& a : impl_->kv) n += a.mapped;
    return n;
}
int ElasticKvAllocator::initial_kv_chunks() const {
    int n = 0;
    for (const auto& a : impl_->kv) n += a.init_chunks;
    return n;
}
bool ElasticKvAllocator::kv_vmm_enabled() const { return !impl_->kv.empty(); }
const ElasticKvStats& ElasticKvAllocator::stats() const { return impl_->stats; }
uint64_t ElasticKvAllocator::kv_bytes_at(int tokens, int which) const {
    return impl_->kv_linear_bytes(0, which, tokens);
}
int ElasticKvAllocator::free_handle_count() const { return int(impl_->free_handles.size()); }

}  // namespace q4
