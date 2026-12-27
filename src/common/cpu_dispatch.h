#pragma once
// Phase 8F portability layer: runtime CPUID ISA detection, env override
// (Q4_CPU_ISA=auto|avx512|avx2|scalar), nproc-aware worker-thread helpers and
// Linux sysfs CPU topology helpers.
//
// All hot host kernels are compiled baseline (AVX2+FMA+F16C) and dispatch to
// dedicated AVX-512 / AVX2 / scalar backends selected at runtime here. This
// header itself is pure scalar/baseline code and never emits AVX-512.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif
#if defined(__linux__)
#include <dirent.h>
#include <sys/types.h>
#endif

namespace q4 {

// Detected / selected host instruction set level.
//   kScalar       : scalar fallback backends
//   kAvx2         : AVX2 + FMA + F16C backends (Intel 12-14th gen, AMD Zen 3)
//   kAvx512       : AVX-512 F/BW/VL/DQ backends (no VNNI)
//   kAvx512Vnni   : AVX-512 F/BW/VL/DQ + VNNI backends (Xeon W-11955M)
enum class CpuIsa : int { kScalar = 0, kAvx2 = 1, kAvx512 = 2, kAvx512Vnni = 3 };

inline const char* cpu_isa_name(CpuIsa isa) {
    switch (isa) {
        case CpuIsa::kScalar: return "scalar";
        case CpuIsa::kAvx2: return "avx2";
        case CpuIsa::kAvx512: return "avx512";
        case CpuIsa::kAvx512Vnni: return "avx512vnni";
    }
    return "scalar";
}

namespace cpu_detail {

inline uint64_t xgetbv0() {
#if defined(__x86_64__) || defined(__i386__)
    uint32_t lo = 0, hi = 0;
    __asm__ __volatile__("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return (uint64_t(hi) << 32) | uint64_t(lo);
#else
    return 0;
#endif
}

inline CpuIsa detect_host_isa() {
#if defined(__x86_64__) || defined(__i386__)
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return CpuIsa::kScalar;
    const bool osxsave = ((ecx >> 27) & 1u) != 0;
    const bool avx = ((ecx >> 28) & 1u) != 0;
    const bool fma = ((ecx >> 12) & 1u) != 0;
    const bool f16c = ((ecx >> 29) & 1u) != 0;
    if (!osxsave || !avx || !fma || !f16c) return CpuIsa::kScalar;
    const uint64_t xcr0 = xgetbv0();
    if ((xcr0 & 0x6ull) != 0x6ull) return CpuIsa::kScalar;  // XMM+YMM OS state
    if (__get_cpuid_max(0, nullptr) < 7) return CpuIsa::kScalar;
    unsigned a = 0, b = 0, c = 0, d = 0;
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d)) return CpuIsa::kScalar;
    const bool avx2 = ((b >> 5) & 1u) != 0;
    if (!(avx2 && fma && f16c)) return CpuIsa::kScalar;
    const bool avx512f = ((b >> 16) & 1u) != 0;
    const bool avx512dq = ((b >> 17) & 1u) != 0;
    const bool avx512bw = ((b >> 30) & 1u) != 0;
    const bool avx512vl = ((b >> 31) & 1u) != 0;
    const bool avx512vnni = ((c >> 11) & 1u) != 0;
    const bool zmm_os = (xcr0 & 0xE6ull) == 0xE6ull;  // opmask + ZMM states
    if (avx512f && avx512dq && avx512bw && avx512vl && zmm_os) {
        return avx512vnni ? CpuIsa::kAvx512Vnni : CpuIsa::kAvx512;
    }
    return CpuIsa::kAvx2;
#else
    return CpuIsa::kScalar;
#endif
}

inline CpuIsa resolve_isa() {
    const CpuIsa hw = detect_host_isa();
    const char* env = std::getenv("Q4_CPU_ISA");
    if (!env || !env[0] || std::strcmp(env, "auto") == 0) return hw;
    if (std::strcmp(env, "scalar") == 0) return CpuIsa::kScalar;
    if (std::strcmp(env, "avx2") == 0)
        return hw >= CpuIsa::kAvx2 ? CpuIsa::kAvx2 : hw;
    if (std::strcmp(env, "avx512") == 0 || std::strcmp(env, "avx512vnni") == 0)
        return hw >= CpuIsa::kAvx512 ? hw : hw;  // capped by hardware support
    return hw;  // unknown token: behave like auto
}

inline int env_threads_override() {
    const char* e = std::getenv("Q4_THREADS");
    if (!e || !e[0]) return 0;
    char* end = nullptr;
    const long v = std::strtol(e, &end, 10);
    if (end == e || v <= 0) return 0;
    if (v > 1024) return 1024;
    return int(v);
}

inline int logical_cpus() {
    unsigned hc = std::thread::hardware_concurrency();
    int n = int(hc);
    if (n <= 0) {
        long sc = 1;
#if defined(_SC_NPROCESSORS_ONLN)
        sc = sysconf(_SC_NPROCESSORS_ONLN);
#endif
        n = sc > 0 ? int(sc) : 1;
    }
    return n < 1 ? 1 : n;
}

// Returns the first (lowest-numbered) logical CPU of each physical core,
// ordered by (physical_package_id, core_id). Empty when sysfs is unavailable.
inline const std::vector<int>& physical_core_first_cpus() {
    static const std::vector<int> cpus = []() {
        std::vector<int> out;
#if defined(__linux__)
        DIR* d = opendir("/sys/devices/system/cpu");
        if (!d) return out;
        std::vector<std::pair<uint64_t, int>> keys;  // ((pkg<<32)|core, cpu)
        while (dirent* ent = readdir(d)) {
            const char* name = ent->d_name;
            if (std::strncmp(name, "cpu", 3) != 0) continue;
            const char* p = name + 3;
            if (*p < '0' || *p > '9') continue;
            char* end = nullptr;
            const long cpu = std::strtol(p, &end, 10);
            if (end == p || *end != '\0' || cpu < 0 || cpu > 4095) continue;
            char path[256];
            int pkg = -1, core = -1;
            std::snprintf(path, sizeof(path),
                          "/sys/devices/system/cpu/cpu%ld/topology/physical_package_id", cpu);
            if (FILE* f = std::fopen(path, "r")) {
                if (std::fscanf(f, "%d", &pkg) != 1) pkg = -1;
                std::fclose(f);
            }
            std::snprintf(path, sizeof(path),
                          "/sys/devices/system/cpu/cpu%ld/topology/core_id", cpu);
            if (FILE* f = std::fopen(path, "r")) {
                if (std::fscanf(f, "%d", &core) != 1) core = -1;
                std::fclose(f);
            }
            if (pkg < 0) pkg = 0;
            if (core < 0) core = int(cpu);  // no topology: one "core" per CPU
            keys.emplace_back((uint64_t(uint32_t(pkg)) << 32) | uint32_t(core), int(cpu));
        }
        closedir(d);
        std::sort(keys.begin(), keys.end());
        uint64_t prev = ~0ull;
        for (const auto& k : keys) {
            if (k.first == prev) continue;
            prev = k.first;
            out.push_back(k.second);
        }
#endif
        return out;
    }();
    return cpus;
}

}  // namespace cpu_detail

// Resolved host ISA (cached; honours Q4_CPU_ISA override).
inline CpuIsa cpu_isa() {
    static const CpuIsa isa = cpu_detail::resolve_isa();
    return isa;
}

inline bool cpu_isa_at_least(CpuIsa want) {
    return int(cpu_isa()) >= int(want);
}

// Number of physical cores (falls back to logical count when sysfs is absent).
inline int cpu_physical_count() {
    const auto& cpus = cpu_detail::physical_core_first_cpus();
    if (!cpus.empty()) return int(cpus.size());
    return cpu_detail::logical_cpus();
}

// Generic worker-thread count helper.
//   - honours Q4_THREADS=<n> override (n >= 1)
//   - otherwise std::thread::hardware_concurrency() (logical CPUs, nproc-like)
//   - optional cap: result is clamped to [1, cap] when cap > 0
inline int auto_worker_threads(int cap = 0) {
    int n = cpu_detail::env_threads_override();
    if (n <= 0) n = cpu_detail::logical_cpus();
    if (cap > 0 && n > cap) n = cap;
    return n < 1 ? 1 : n;
}

// Cold-expert-engine worker count: nproc-aware, reserving physical core 0 for
// the GPU/CUDA runtime. On the 8-physical-core reference host this yields exactly 7
// (unchanged from P8E); on a 4-core laptop it yields 3, etc.
// An explicit Q4_THREADS override is honoured directly (no core-1..N pinning
// is applied when the requested count exceeds the physical-core budget).
inline int auto_cold_worker_threads(int max_workers) {
    const int override = cpu_detail::env_threads_override();
    if (override > 0) {
        int n = override;
        if (max_workers > 0 && n > max_workers) n = max_workers;
        return n < 1 ? 1 : n;
    }
    const int hw = auto_worker_threads();
    const int phys = cpu_physical_count();
    const int core_cap = phys > 1 ? (phys - 1) : 1;
    int n = std::min(hw, core_cap);
    if (max_workers > 0 && n > max_workers) n = max_workers;
    return n < 1 ? 1 : n;
}

// Logical CPU ids for cold workers 0..n-1: worker i maps to the first logical
// CPU of physical core i+1 (core 0 stays free for the CUDA runtime). Mirrors
// the previous reference host behaviour (workers pinned to CPUs 1..7) while degrading
// gracefully when fewer cores are present. Returns empty vector when pinning
// would be unsafe (n > phys-1 or no sysfs topology).
inline std::vector<int> auto_cold_worker_cpus(int n_workers) {
    std::vector<int> out;
    if (n_workers <= 0) return out;
    const auto& cpus = cpu_detail::physical_core_first_cpus();
    if (cpus.empty()) return out;
    // cpus[k] is the first logical CPU of physical core k (ordered by core id).
    if (n_workers <= int(cpus.size()) - 1) {
        for (int i = 0; i < n_workers; ++i) out.push_back(cpus[size_t(i + 1)]);
    }
    return out;
}

}  // namespace q4
