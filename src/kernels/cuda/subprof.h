#pragma once
// Lightweight env-gated (Q4_SUB_PROFILE=1) CUDA event sub-op profiler used
// during P2d tuning. Disabled entirely unless Q4_SUB_PROFILE is set.
// P8D: events are created lazily and destroyed after each dump so the full
// 64K prefill (~600k event pairs at chunk 512) is covered without truncation.
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <vector>

namespace q4 {

class SubProf {
public:
    static constexpr size_t kMaxEvents = 1u << 20;
    bool enabled = false;
    cudaEvent_t pool[kMaxEvents] = {};
    size_t used = 0;
    struct Rec { std::string name; size_t e0, e1; };
    std::vector<Rec> recs;
    std::unordered_map<std::string, size_t> open;

    static SubProf& global() {
        static SubProf inst;
        return inst;
    }
    void init_once() {
        static bool inited = false;
        if (inited) return;
        inited = true;
        const char* e = std::getenv("Q4_SUB_PROFILE");
        enabled = (e && e[0] == '1');
    }
    inline cudaEvent_t ev_at(size_t idx) {
        if (!pool[idx]) {
            if (cudaEventCreate(&pool[idx]) != cudaSuccess) pool[idx] = nullptr;
        }
        return pool[idx];
    }
    void begin(const char* name, cudaStream_t stream) {
        if (!enabled) return;
        if (used + 2 > kMaxEvents) return;
        auto it = open.find(name);
        if (it != open.end()) return;
        const size_t e0 = used++;
        cudaEvent_t ev = ev_at(e0);
        if (ev) cudaEventRecord(ev, stream);
        open.emplace(name, e0);
    }
    void end(const char* name, cudaStream_t stream) {
        if (!enabled) return;
        auto it = open.find(name);
        if (it == open.end()) return;
        if (used >= kMaxEvents) { open.erase(it); return; }
        const size_t e1 = used++;
        cudaEvent_t ev = ev_at(e1);
        if (ev) cudaEventRecord(ev, stream);
        recs.push_back({name, it->second, e1});
        open.erase(it);
    }
    void release_events(size_t n) {
        for (size_t i = 0; i < n; ++i) {
            if (pool[i]) {
                cudaEventDestroy(pool[i]);
                pool[i] = nullptr;
            }
        }
    }
    void dump(const char* tag) {
        if (!enabled) return;
        cudaDeviceSynchronize();
        std::unordered_map<std::string, double> acc;
        std::unordered_map<std::string, int> cnt;
        for (const auto& r : recs) {
            float ms = 0.0f;
            if (pool[r.e0] && pool[r.e1] &&
                cudaEventElapsedTime(&ms, pool[r.e0], pool[r.e1]) == cudaSuccess) {
                acc[r.name] += double(ms);
                cnt[r.name] += 1;
            }
        }
        std::printf("SUBPROF %s\n", tag);
        for (const auto& kv : acc) {
            std::printf("  %-24s total=%9.3f ms  calls=%d  avg=%.4f ms\n",
                        kv.first.c_str(), kv.second, cnt[kv.first],
                        kv.second / double(cnt[kv.first] ? cnt[kv.first] : 1));
        }
        std::fflush(stdout);
        recs.clear();
        open.clear();
        release_events(used);
        used = 0;
    }
};

inline void subprof_begin(const char* name, cudaStream_t stream) {
    SubProf::global().init_once();
    SubProf::global().begin(name, stream);
}
inline void subprof_end(const char* name, cudaStream_t stream) {
    SubProf::global().end(name, stream);
}
inline void subprof_reset() {
    if (!SubProf::global().enabled) return;
    SubProf::global().recs.clear();
    SubProf::global().open.clear();
    SubProf::global().release_events(SubProf::global().used);
    SubProf::global().used = 0;
}

}  // namespace q4
