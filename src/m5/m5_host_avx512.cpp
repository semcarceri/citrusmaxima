// AVX-512 host expert matvec for IQ2_XXS / IQ2_S / IQ3_XXS / IQ3_S.
//
// Design notes (see experiments/mistral5/CPU_EXPERT_KERNEL.md):
//  - Element-major 64-element chunks keep x contiguous (no x preprocessing).
//  - IQ3_S / IQ3_XXS use AVX-512 VBMI byte-permute grid lookups (vpermi2b) plus a
//    byte transpose so no gathers are issued. IQ2_XXS / IQ2_S gather 8-byte grid
//    entries directly (8 values per qword gather lane).
//  - Weights are decoded once per row and shared across all tokens that route to
//    the same expert (grouped jobs), preserving per-token FP32 accumulation order.
//  - Compiled with AVX-512 flags; entry points are guarded by runtime CPUID in
//    host_avx512_available(); non-VBMI / unsupported types fall back to matvec_ref.
#include "m5/m5_host_avx512.h"

#include "m5/m5_quant.h"

#include <immintrin.h>
#include <omp.h>

#include <sched.h>
#include <pthread.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <cerrno>
#include <sys/syscall.h>
#include <linux/futex.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace m5 {

static void build_active_lists_mt(int mt, int nb, int64_t N,
                                  const int16_t* const* qxptrs, uint16_t* active,
                                  int* lane_off);
template <uint32_t TYPE>
static void packed_down_integrated_group(int mt, const uint8_t* packed, int64_t K, int64_t N,
                                         const int16_t* const* qx, const float* const* sx,
                                         const uint16_t* active_cols, const int* lane_off,
                                         float* const* ys, int ch0, int ch1);

namespace {

constexpr int kMaxGroupMT = 8;

// ---------------------------------------------------------------------------
// Scalar helpers / fallbacks
// ---------------------------------------------------------------------------
inline float ld_fp16(const uint8_t* p) {
    uint16_t u;
    std::memcpy(&u, p, 2);
    return _cvtsh_ss(u);
}

inline float clamp_relu2_s(float x) {
    float c = 16.0f * std::tanh(x / 16.0f);
    if (c < 0.f) c = 0.f;
    return c * c;
}

inline __m512 clamp_relu2_vec(__m512 x) {
    const __m512 zero = _mm512_setzero_ps();
    const __mmask16 pos = _mm512_cmp_ps_mask(x, zero, _CMP_GT_OQ);
    __m512 z = _mm512_mul_ps(x, _mm512_set1_ps(0.125f));
    z = _mm512_max_ps(z, zero);
    z = _mm512_min_ps(z, _mm512_set1_ps(18.0f));
    const __m512 log2e = _mm512_set1_ps(1.44269504088896341f);
    const __m512 ln2 = _mm512_set1_ps(0.693147180559945309f);
    const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(z, log2e),
                                          _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512 r = _mm512_fnmadd_ps(n, ln2, z);
    __m512 p = _mm512_set1_ps(-1.f / 5040.f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.f / 720.f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(-1.f / 120.f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.f / 24.f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(-1.f / 6.f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(-1.f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.f));
    const __m512i ni = _mm512_cvtps_epi32(n);
    const __m512 scale = _mm512_castsi512_ps(
        _mm512_slli_epi32(_mm512_sub_epi32(_mm512_set1_epi32(127), ni), 23));
    const __m512 e = _mm512_mul_ps(p, scale);
    const __m512 one = _mm512_set1_ps(1.f);
    const __m512 t = _mm512_div_ps(_mm512_sub_ps(one, e), _mm512_add_ps(one, e));
    const __m512 res = _mm512_mul_ps(_mm512_set1_ps(256.f), _mm512_mul_ps(t, t));
    return _mm512_maskz_mov_ps(pos, res);
}

inline bool cpu_tile_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("M5_CPU_TILE");
        return e && !(std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0);
    }();
    return on;
}

inline int default_cpu_threads() {
    const char* e = std::getenv("M5_CPU_THREADS");
    if (e) {
        const int v = std::atoi(e);
        if (v > 0) return v;
    }
    const int m = omp_get_max_threads();
    return m > 8 ? 8 : m;
}

// ---------------------------------------------------------------------------
// Spin barrier + persistent spin/futex thread pool for host_experts_layer.
// ---------------------------------------------------------------------------
struct SpinBarrier {
    alignas(64) std::atomic<int> count{0};
    alignas(64) std::atomic<uint32_t> gen{0};
    inline void wait(int nthr) {
        if (nthr <= 1) return;
        const uint32_t g = gen.load(std::memory_order_relaxed);
        if (count.fetch_add(1, std::memory_order_acq_rel) == nthr - 1) {
            count.store(0, std::memory_order_relaxed);
            gen.store(g + 1, std::memory_order_release);
        } else {
            while (gen.load(std::memory_order_acquire) == g) _mm_pause();
        }
    }
};

static inline int env_int_default(const char* name, int def) {
    const char* e = std::getenv(name);
    if (!e || !*e) return def;
    return std::atoi(e);
}

static void pin_thread_to_cpu(int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

// Allowed CPUs ordered physical-core-first, then SMT siblings.
static std::vector<int> ordered_allowed_cpus() {
    std::vector<int> allowed;
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        for (int c = 0; c < CPU_SETSIZE; ++c)
            if (CPU_ISSET(c, &set)) allowed.push_back(c);
    }
    if (allowed.empty()) {
        const int n = int(sysconf(_SC_NPROCESSORS_ONLN));
        for (int c = 0; c < n; ++c) allowed.push_back(c);
    }
    std::vector<std::pair<int, int>> info;  // (core_id, cpu)
    std::vector<int> unknown;
    for (int c : allowed) {
        char path[128];
        std::snprintf(path, sizeof(path),
                      "/sys/devices/system/cpu/cpu%d/topology/core_id", c);
        FILE* f = std::fopen(path, "r");
        if (!f) {
            unknown.push_back(c);
            continue;
        }
        int core = -1;
        if (std::fscanf(f, "%d", &core) != 1) core = -1;
        std::fclose(f);
        if (core < 0) unknown.push_back(c);
        else info.push_back({core, c});
    }
    std::sort(info.begin(), info.end());
    std::vector<int> out, seen_core;
    std::vector<int> second;
    for (const auto& p : info) {
        if (std::find(seen_core.begin(), seen_core.end(), p.first) == seen_core.end()) {
            seen_core.push_back(p.first);
            out.push_back(p.second);
        } else {
            second.push_back(p.second);
        }
    }
    for (int c : second) out.push_back(c);
    for (int c : unknown) out.push_back(c);
    return out;
}

using PoolTaskFn = void (*)(void*, int, int);

struct HostThreadPool {
    int nthr = 0;
    std::vector<std::thread> workers;
    PoolTaskFn fn = nullptr;
    void* arg = nullptr;
    alignas(64) std::atomic<uint32_t> epoch{0};
    alignas(64) std::atomic<int> done{0};
    alignas(64) std::atomic<int> parked{0};
    alignas(64) std::atomic<bool> stop{false};
    alignas(64) std::atomic<bool> busy{false};
    int spin_cycles = 260000;  // ~100 us at 2.6 GHz TSC
    bool pin = false;
    std::vector<int> cpus;

    HostThreadPool(int n, int spin_us, bool do_pin) : nthr(n), pin(do_pin) {
        if (spin_us < 0) spin_us = 0;
        spin_cycles = spin_us * 2600;
        if (pin) {
            cpus = ordered_allowed_cpus();
            if (!cpus.empty()) pin_thread_to_cpu(cpus[0]);
        }
        workers.reserve(size_t(nthr - 1));
        for (int t = 1; t < nthr; ++t)
            workers.emplace_back([this, t]() { worker_loop(t); });
    }
    ~HostThreadPool() {
        stop.store(true, std::memory_order_seq_cst);
        epoch.fetch_add(1, std::memory_order_seq_cst);
        futex_wake();
        for (auto& th : workers) {
            if (th.joinable()) th.join();
        }
    }
    HostThreadPool(const HostThreadPool&) = delete;
    HostThreadPool& operator=(const HostThreadPool&) = delete;

    static void futex_wait(std::atomic<uint32_t>* addr, uint32_t val) {
        syscall(SYS_futex, reinterpret_cast<uint32_t*>(addr), FUTEX_WAIT_PRIVATE, val,
                nullptr, nullptr, 0);
    }
    void futex_wake() {
        syscall(SYS_futex, reinterpret_cast<uint32_t*>(&epoch), FUTEX_WAKE_PRIVATE,
                INT32_MAX, nullptr, nullptr, 0);
    }

    void worker_loop(int tid) {
        if (pin && tid < int(cpus.size())) pin_thread_to_cpu(cpus[size_t(tid)]);
        uint32_t seen = 0;
        for (;;) {
            uint32_t cur = epoch.load(std::memory_order_acquire);
            if (cur == seen) {
                // Spin for spin_cycles TSC ticks (~spin_us), then park on futex.
                // spin_us <= 0 parks immediately.
                if (spin_cycles > 0) {
                    const uint64_t start = __rdtsc();
                    uint32_t spins = 0;
                    while ((cur = epoch.load(std::memory_order_acquire)) == seen &&
                           !stop.load(std::memory_order_relaxed)) {
                        _mm_pause();
                        if ((++spins & 63u) == 0 &&
                            int64_t(__rdtsc() - start) > spin_cycles)
                            break;
                    }
                }
                if (cur == seen && !stop.load(std::memory_order_acquire)) {
                    parked.fetch_add(1, std::memory_order_seq_cst);
                    if (epoch.load(std::memory_order_seq_cst) == seen &&
                        !stop.load(std::memory_order_seq_cst))
                        futex_wait(&epoch, seen);
                    parked.fetch_sub(1, std::memory_order_seq_cst);
                    continue;
                }
            }
            if (stop.load(std::memory_order_acquire)) return;
            if (cur != seen) {
                seen = cur;
                PoolTaskFn f = fn;
                void* a = arg;
                f(a, tid, nthr);
                done.fetch_add(1, std::memory_order_release);
            }
        }
    }

    bool try_dispatch(PoolTaskFn f, void* a) {
        if (busy.exchange(true, std::memory_order_acq_rel)) return false;
        fn = f;
        arg = a;
        done.store(0, std::memory_order_relaxed);
        epoch.fetch_add(1, std::memory_order_seq_cst);
        if (parked.load(std::memory_order_seq_cst) > 0) futex_wake();
        f(a, 0, nthr);
        while (done.load(std::memory_order_acquire) != nthr - 1) _mm_pause();
        busy.store(false, std::memory_order_release);
        return true;
    }
};

// Serialises pool dispatch and recreates the pool when the requested thread
// count changes (a previous dispatch has always completed before this lock is
// released, so the old workers are idle when destroyed).
static bool dispatch_pool(int nt, PoolTaskFn f, void* a) {
    static const bool enabled = env_int_default("M5_HOST_POOL", 1) != 0;
    if (!enabled || nt <= 1) return false;
    static std::mutex m;
    static std::unique_ptr<HostThreadPool> pool;
    std::lock_guard<std::mutex> lk(m);
    if (!pool || pool->nthr != nt) {
        const int spin_us = env_int_default("M5_HOST_SPIN_US", 0);
        const bool pin = env_int_default("M5_HOST_PIN", 1) != 0;
        pool.reset();
        pool.reset(new HostThreadPool(nt, spin_us, pin));
    }
    return pool->try_dispatch(f, a);
}

// ---------------------------------------------------------------------------
// Constant tables (built at compile time, 64-byte aligned)
// ---------------------------------------------------------------------------
struct TransposeConsts {
    alignas(64) uint8_t p01lo[64];
    alignas(64) uint8_t p01hi[64];
    alignas(64) uint8_t e0[64];
    alignas(64) uint8_t e1[64];
};

constexpr TransposeConsts make_tc() {
    TransposeConsts c{};
    for (int t = 0; t < 32; ++t) {
        c.p01lo[2 * t] = uint8_t(t);
        c.p01lo[2 * t + 1] = uint8_t(64 + t);
        c.p01hi[2 * t] = uint8_t(32 + t);
        c.p01hi[2 * t + 1] = uint8_t(96 + t);
    }
    for (int t = 0; t < 16; ++t) {
        c.e0[4 * t + 0] = uint8_t(2 * t);
        c.e0[4 * t + 1] = uint8_t(2 * t + 1);
        c.e0[4 * t + 2] = uint8_t(64 + 2 * t);
        c.e0[4 * t + 3] = uint8_t(64 + 2 * t + 1);
        c.e1[4 * t + 0] = uint8_t(32 + 2 * t);
        c.e1[4 * t + 1] = uint8_t(32 + 2 * t + 1);
        c.e1[4 * t + 2] = uint8_t(96 + 2 * t);
        c.e1[4 * t + 3] = uint8_t(96 + 2 * t + 1);
    }
    return c;
}

struct MiscConsts {
    alignas(64) uint8_t shift_ctrl[64];   // multishift offsets for 4x7-bit sign codes
    alignas(64) uint8_t aux2xxs_idx[64];  // IQ2_XXS qs -> 8 aux dwords
    alignas(16) uint8_t s4_dup_idx[16];   // pshufb: [s0,s0,s1,s1,s2,s2,s3,s3]
    alignas(16) uint8_t p8_dup_idx[16];   // pshufb: [s0,s0,s1,s1,...,s7,s7]
    alignas(16) uint8_t qh_dup_shuf[16];  // pshufb: [qa x4, qb x4]
    alignas(64) int32_t iq3s_sh[8];       // [0,4,0,4,0,4,0,4]
    alignas(64) int32_t qh_sh[8];         // [0,2,4,6,0,2,4,6]
    alignas(64) int32_t iq2s_sh[16];      // [0,4,0,4,...]
    alignas(16) uint8_t iq2_xxs_shuf[16]; // [0,1,2,3,8,9,10,11]
};

constexpr MiscConsts make_misc() {
    MiscConsts m{};
    for (int q = 0; q < 8; ++q) {
        m.shift_ctrl[8 * q + 0] = 0;
        m.shift_ctrl[8 * q + 1] = 7;
        m.shift_ctrl[8 * q + 2] = 14;
        m.shift_ctrl[8 * q + 3] = 21;
        m.shift_ctrl[8 * q + 4] = 32;
        m.shift_ctrl[8 * q + 5] = 39;
        m.shift_ctrl[8 * q + 6] = 46;
        m.shift_ctrl[8 * q + 7] = 53;
    }
    for (int i = 0; i < 64; ++i)
        m.aux2xxs_idx[i] = (i < 32) ? uint8_t(8 * (i / 4) + 4 + (i % 4)) : uint8_t(0);
    for (int i = 0; i < 16; ++i) {
        m.s4_dup_idx[i] = uint8_t(i / 2);
        m.p8_dup_idx[i] = uint8_t(i / 2);
        m.qh_dup_shuf[i] = uint8_t(i / 4);
        m.iq2_xxs_shuf[i] = (i < 8) ? uint8_t((i < 4) ? i : (i + 4)) : 0x80;
    }
    for (int i = 0; i < 8; ++i) {
        m.iq3s_sh[i] = (i & 1) ? 4 : 0;
        m.qh_sh[i] = 2 * (i & 3);
    }
    for (int i = 0; i < 16; ++i) m.iq2s_sh[i] = (i & 1) ? 4 : 0;
    return m;
}

struct HostTables {
    alignas(64) int16_t odd2[256][32];  // [hi_nibble:lo_nibble] -> first 16 o0, next 16 o1
};

HostTables* get_tables() {
    static HostTables* inst = []() {
        HostTables* t = new HostTables();
        for (int idx = 0; idx < 256; ++idx) {
            const int n0 = idx & 15;
            const int n1 = idx >> 4;
            for (int i = 0; i < 16; ++i) t->odd2[idx][i] = int16_t(1 + 2 * n0);
            for (int i = 16; i < 32; ++i) t->odd2[idx][i] = int16_t(1 + 2 * n1);
        }
        return t;
    }();
    return inst;
}

constexpr TransposeConsts kTC = make_tc();
constexpr MiscConsts kMC = make_misc();

struct OddBc {
    alignas(64) int16_t v[16][32];
};
constexpr OddBc make_obc() {
    OddBc o{};
    for (int k = 0; k < 16; ++k)
        for (int i = 0; i < 32; ++i) o.v[k][i] = int16_t(1 + 2 * k);
    return o;
}
constexpr OddBc kOBC = make_obc();

static inline __m512i mullo_odd(__m512i w, int nib) {
    return _mm512_mullo_epi16(w, _mm512_load_si512((const void*)kOBC.v[nib & 15]));
}

#define M5_TARGET_PACKED __attribute__((target("avx512vnni,avx512bitalg,avx512vbmi")))
alignas(64) static const int8_t kDownLutIq3S[64] = {
    1, 3, 5, 7, 9, 11, 13, 15, -1, -3, -5, -7, -9, -11, -13, -15, 0
};
alignas(64) static const int8_t kDownLutIq3XXS[64] = {
    4, 12, 20, 28, 36, 44, 52, 62, -4, -12, -20, -28, -36, -44, -52, -62, 0
};
alignas(64) static const int8_t kDownLutIq2S[64] = {
    8, 25, 43, 0, 0, 0, 0, 0, -8, -25, -43, 0, 0, 0, 0, 0, 0
};

M5_TARGET_PACKED static inline __m512i packed_odd16(__m256i nibbles) {
    __m512i n = _mm512_cvtepu8_epi16(nibbles);
    return _mm512_add_epi16(_mm512_slli_epi16(n, 1), _mm512_set1_epi16(1));
}

M5_TARGET_PACKED static inline __m512i packed_decode_col(const uint8_t* cp, __m512i lut,
                                                          __m512i odd16) {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cp));
    const __m128i m0f = _mm_set1_epi8(0x0f);
    const __m128i lo = _mm_and_si128(raw, m0f);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m0f);
    const __m128i a = _mm_unpacklo_epi8(lo, hi);
    const __m128i b = _mm_unpackhi_epi8(lo, hi);
    const __m256i codes = _mm256_set_m128i(b, a);
    const __m512i idx = _mm512_zextsi256_si512(codes);
    const __m512i g8 = _mm512_permutexvar_epi8(idx, lut);
    const __m512i g16 = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(g8));
    return _mm512_mullo_epi16(g16, odd16);
}

// ---------------------------------------------------------------------------
// VNNI int16 quantization helpers (per 256-element block)
// ---------------------------------------------------------------------------
#define M5_TARGET_VNNI __attribute__((target("avx512vnni,avx512bitalg,avx512vbmi")))

struct AlignedInt16 {
    std::vector<int16_t> storage;
    int16_t* ptr = nullptr;
    void ensure(size_t n) {
        storage.resize(n + 32);
        uintptr_t a = reinterpret_cast<uintptr_t>(storage.data());
        uintptr_t b = (a + 63u) & ~uintptr_t(63u);
        ptr = reinterpret_cast<int16_t*>(b);
    }
};

struct AlignedFloat {
    std::vector<float> storage;
    float* ptr = nullptr;
    void ensure(size_t n) {
        storage.resize(n + 16);
        uintptr_t a = reinterpret_cast<uintptr_t>(storage.data());
        uintptr_t b = (a + 63u) & ~uintptr_t(63u);
        ptr = reinterpret_cast<float*>(b);
    }
};

template <bool LANE>
static inline void quantize_block(const float* xb, int16_t* qb, float* sxout) {
    const __m512 absmask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7fffffff));
    const __m512i vmax = _mm512_set1_epi32(32767);
    const __m512i vmin = _mm512_set1_epi32(-32767);
    alignas(64) int16_t tmp[256];
    __m512 am = _mm512_setzero_ps();
    for (int i = 0; i < 16; ++i) {
        __m512 v = _mm512_loadu_ps(xb + 16 * i);
        am = _mm512_max_ps(am, _mm512_and_ps(v, absmask));
    }
    const float amax = _mm512_reduce_max_ps(am);
    if (!(amax > 0.f)) {
        std::memset(qb, 0, 256 * sizeof(int16_t));
        *sxout = 0.f;
        return;
    }
    const float inv = 32767.0f / amax;
    const __m512 vinv = _mm512_set1_ps(inv);
    for (int i = 0; i < 8; ++i) {
        __m512i a = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(xb + 32 * i + 0), vinv));
        __m512i c = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(xb + 32 * i + 16), vinv));
        a = _mm512_min_epi32(_mm512_max_epi32(a, vmin), vmax);
        c = _mm512_min_epi32(_mm512_max_epi32(c, vmin), vmax);
        _mm256_store_si256((__m256i*)(tmp + 32 * i), _mm512_cvtepi32_epi16(a));
        _mm256_store_si256((__m256i*)(tmp + 32 * i + 16), _mm512_cvtepi32_epi16(c));
    }
    if constexpr (LANE) {
        for (int g = 0; g < 64; ++g) {
            qb[0 * 64 + g] = tmp[4 * g + 0];
            qb[1 * 64 + g] = tmp[4 * g + 1];
            qb[2 * 64 + g] = tmp[4 * g + 2];
            qb[3 * 64 + g] = tmp[4 * g + 3];
        }
    } else {
        std::memcpy(qb, tmp, 256 * sizeof(int16_t));
    }
    *sxout = amax * (1.0f / 32767.0f);
}

template <bool LANE>
static void quantize_x_blocks(const float* x, int nb, int16_t* qout, float* sxout) {
    for (int b = 0; b < nb; ++b)
        quantize_block<LANE>(x + int64_t(b) * 256, qout + int64_t(b) * 256, &sxout[b]);
}

struct QScratch {
    AlignedInt16 qu, qd;
    AlignedFloat su, sd;
};

QScratch& thread_scratch() {
    thread_local QScratch s;
    return s;
}

inline bool vnni_available() {
    return __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512bitalg");
}



template <int MT, int NACC>
struct Acc {
    __m512 v[MT][NACC];
    inline void zero() {
        const __m512 z = _mm512_setzero_ps();
        for (int t = 0; t < MT; ++t)
            for (int a = 0; a < NACC; ++a) v[t][a] = z;
    }
};

template <int MT, int NACC, bool SCALE_PAIR>
static inline void chunk_accum(__m512i vals, __mmask64 sgnmask, float s0, float s1,
                               float s2, float s3, const float* const (&xs)[MT],
                               int64_t xbase, int cbase, Acc<MT, NACC>& acc) {
    const __m512i zero = _mm512_setzero_si512();
    vals = _mm512_mask_sub_epi8(vals, sgnmask, zero, vals);
    __m128i q[4];
    q[0] = _mm512_castsi512_si128(vals);
    q[1] = _mm512_extracti32x4_epi32(vals, 1);
    q[2] = _mm512_extracti32x4_epi32(vals, 2);
    q[3] = _mm512_extracti32x4_epi32(vals, 3);
    __m512 scv[4];
    if constexpr (SCALE_PAIR) {
        const __m512 a = _mm512_set1_ps(s0);
        const __m512 b = _mm512_set1_ps(s1);
        scv[0] = a; scv[1] = a; scv[2] = b; scv[3] = b;
    } else {
        scv[0] = _mm512_set1_ps(s0);
        scv[1] = _mm512_set1_ps(s1);
        scv[2] = _mm512_set1_ps(s2);
        scv[3] = _mm512_set1_ps(s3);
    }
    for (int i = 0; i < 4; ++i) {
        __m512 f = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q[i]));
        f = _mm512_mul_ps(f, scv[i]);
        const int64_t xoff = xbase + 16 * i;
        const int slot = (cbase + i) & (NACC - 1);
        for (int t = 0; t < MT; ++t) {
            acc.v[t][slot] =
                _mm512_fmadd_ps(f, _mm512_loadu_ps(xs[t] + xoff), acc.v[t][slot]);
        }
    }
}

template <int MT, int NACC>
static inline void finish_acc(const Acc<MT, NACC>& acc, float (&out)[MT]) {
    for (int t = 0; t < MT; ++t) {
        __m512 s = acc.v[t][0];
        for (int a = 1; a < NACC; ++a) s = _mm512_add_ps(s, acc.v[t][a]);
        out[t] = _mm512_reduce_add_ps(s);
    }
}

static inline __m512i decode_signs_vec(__m256i aux) {
    __m512i data = _mm512_castsi256_si512(aux);
    __m512i ctrl = _mm512_load_si512((const void*)kMC.shift_ctrl);
    __m512i codes = _mm512_multishift_epi64_epi8(ctrl, data);
    codes = _mm512_and_si512(codes, _mm512_set1_epi8(0x7f));
    __m512i klo = _mm512_loadu_si512((const void*)&ksigns_iq2xs[0]);
    __m512i khi = _mm512_loadu_si512((const void*)&ksigns_iq2xs[64]);
    return _mm512_permutex2var_epi8(klo, codes, khi);
}

static inline void decode_signs32(__m256i aux, uint8_t* sbytes) {
    __m512i sb = decode_signs_vec(aux);
    _mm256_storeu_si256((__m256i*)sbytes, _mm512_castsi512_si256(sb));
}

// ---------------------------------------------------------------------------
// IQ3_S: VBMI 4-lane byte-permute lookup + transpose
// ---------------------------------------------------------------------------
static inline void scales_iq3s(const uint8_t* sp, float d, float* out) {
    uint32_t w;
    std::memcpy(&w, sp, 4);
    __m128i v = _mm_cvtsi32_si128((int)w);
    __m128i dup = _mm_shuffle_epi8(v, _mm_load_si128((const __m128i*)kMC.s4_dup_idx));
    __m256i e = _mm256_cvtepu8_epi32(dup);
    __m256i sh = _mm256_load_si256((const __m256i*)kMC.iq3s_sh);
    __m256i nib = _mm256_and_si256(_mm256_srlv_epi32(e, sh), _mm256_set1_epi32(0xf));
    __m256 f = _mm256_fmadd_ps(_mm256_cvtepi32_ps(nib), _mm256_set1_ps(2.f),
                               _mm256_set1_ps(1.f));
    f = _mm256_mul_ps(f, _mm256_set1_ps(d));
    _mm256_storeu_ps(out, f);
}

template <int MT>
static inline void row_iq2xxs(const uint8_t* row, int nb, const float* const (&xs)[MT],
                              float (&out)[MT]) {
    constexpr int NACC = (MT == 1) ? 4 : ((MT == 2) ? 2 : 1);
    Acc<MT, NACC> acc;
    acc.zero();
    const __m512i aux_idx = _mm512_load_si512((const void*)kMC.aux2xxs_idx);
    const __m128i shuf_idx = _mm_load_si128((const __m128i*)kMC.iq2_xxs_shuf);
    const uint64_t* grid = iq2xxs_grid;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row + int64_t(b) * 66;
        _mm_prefetch((const char*)(p + 16 * 66), _MM_HINT_T0);
        _mm_prefetch((const char*)(p + 16 * 66 + 64), _MM_HINT_T0);
        _mm_prefetch((const char*)(p + 16 * 66 + 128), _MM_HINT_T0);
        const float d = ld_fp16(p);
        __m512i qsz = _mm512_loadu_si512((const void*)(p + 2));
        __m512i auxz = _mm512_permutexvar_epi8(aux_idx, qsz);
        __m256i aux = _mm512_castsi512_si256(auxz);
        uint8_t sbytes[32];
        decode_signs32(aux, sbytes);
        float sc[8];
        {
            __m256i nib = _mm256_srli_epi32(aux, 28);
            __m256 f = _mm256_fmadd_ps(_mm256_cvtepi32_ps(nib), _mm256_set1_ps(0.25f),
                                       _mm256_set1_ps(0.125f));
            f = _mm256_mul_ps(f, _mm256_set1_ps(d));
            _mm256_storeu_ps(sc, f);
        }
        uint64_t sgn[4];
        std::memcpy(sgn, sbytes, 32);
        const int64_t xb = int64_t(b) * 256;
        for (int k = 0; k < 4; ++k) {
            __m128i raw = _mm_loadu_si128((const __m128i*)(p + 2 + 16 * k));
            __m128i sl = _mm_shuffle_epi8(raw, shuf_idx);
            __m256i idx = _mm256_cvtepu8_epi32(sl);
            __m512i G = _mm512_i32gather_epi64(idx, (const void*)grid, 8);
            chunk_accum<MT, NACC, true>(G, (__mmask64)sgn[k], sc[2 * k],
                                        sc[2 * k + 1], 0.f, 0.f, xs, xb + 64 * k, 4 * k,
                                        acc);
        }
    }
    finish_acc<MT, NACC>(acc, out);
}

// ---------------------------------------------------------------------------
// IQ2_S: qword gather of 8-byte grid entries (10-bit index) + 16 scales/block
// ---------------------------------------------------------------------------
template <int MT>
static inline void row_iq2s(const uint8_t* row, int nb, const float* const (&xs)[MT],
                            float (&out)[MT]) {
    constexpr int NACC = (MT == 1) ? 4 : ((MT == 2) ? 2 : 1);
    Acc<MT, NACC> acc;
    acc.zero();
    const __m128i qh_dup = _mm_load_si128((const __m128i*)kMC.qh_dup_shuf);
    const __m256i qh_sh = _mm256_load_si256((const __m256i*)kMC.qh_sh);
    const __m512i sc_sh = _mm512_load_si512((const void*)kMC.iq2s_sh);
    const uint64_t* grid = iq2s_grid;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row + int64_t(b) * 82;
        _mm_prefetch((const char*)(p + 16 * 82), _MM_HINT_T0);
        _mm_prefetch((const char*)(p + 16 * 82 + 64), _MM_HINT_T0);
        _mm_prefetch((const char*)(p + 16 * 82 + 128), _MM_HINT_T0);
        const float d = ld_fp16(p);
        float sc[16];
        {
            uint64_t sw;
            std::memcpy(&sw, p + 74, 8);
            __m128i v = _mm_cvtsi64_si128((long long)sw);
            __m128i dup = _mm_shuffle_epi8(v, _mm_load_si128((const __m128i*)kMC.p8_dup_idx));
            __m512i e = _mm512_cvtepu8_epi32(dup);
            __m512i nib = _mm512_and_si512(_mm512_srlv_epi32(e, sc_sh),
                                           _mm512_set1_epi32(0xf));
            __m512 f = _mm512_fmadd_ps(_mm512_cvtepi32_ps(nib), _mm512_set1_ps(0.25f),
                                       _mm512_set1_ps(0.125f));
            f = _mm512_mul_ps(f, _mm512_set1_ps(d));
            _mm512_storeu_ps(sc, f);
        }
        const int64_t xb = int64_t(b) * 256;
        for (int k = 0; k < 4; ++k) {
            uint64_t qs8;
            std::memcpy(&qs8, p + 2 + 8 * k, 8);
            __m128i qv = _mm_cvtsi64_si128((long long)qs8);
            __m256i lo = _mm256_cvtepu8_epi32(qv);
            uint16_t qh2;
            std::memcpy(&qh2, p + 66 + 2 * k, 2);
            __m128i q2 = _mm_cvtsi32_si128((int)qh2);
            __m128i dup = _mm_shuffle_epi8(q2, qh_dup);
            __m256i qd = _mm256_cvtepu8_epi32(dup);
            __m256i hi = _mm256_srlv_epi32(qd, qh_sh);
            hi = _mm256_and_si256(hi, _mm256_set1_epi32(3));
            hi = _mm256_slli_epi32(hi, 8);
            __m256i idx = _mm256_or_si256(lo, hi);
            __m512i G = _mm512_i32gather_epi64(idx, (const void*)grid, 8);
            uint64_t sm;
            std::memcpy(&sm, p + 34 + 8 * k, 8);
            chunk_accum<MT, NACC, false>(G, (__mmask64)sm, sc[4 * k], sc[4 * k + 1],
                                         sc[4 * k + 2], sc[4 * k + 3], xs, xb + 64 * k,
                                         4 * k, acc);
        }
    }
    finish_acc<MT, NACC>(acc, out);
}

// ---------------------------------------------------------------------------
// IQ2_XS: qword gather of 8-byte grid entries (9-bit index + 7-bit sign code)
// with 16 scales per 256-element block.
// ---------------------------------------------------------------------------
template <int MT>
static inline void row_iq2xs(const uint8_t* row, int nb, const float* const (&xs)[MT],
                             float (&out)[MT]) {
    constexpr int NACC = (MT == 1) ? 4 : ((MT == 2) ? 2 : 1);
    Acc<MT, NACC> acc;
    acc.zero();
    const __m512i sc_sh = _mm512_load_si512((const void*)kMC.iq2s_sh);
    const uint64_t* grid = iq2xs_grid;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row + int64_t(b) * 74;
        _mm_prefetch((const char*)(p + 16 * 74), _MM_HINT_T0);
        _mm_prefetch((const char*)(p + 16 * 74 + 64), _MM_HINT_T0);
        _mm_prefetch((const char*)(p + 16 * 74 + 128), _MM_HINT_T0);
        const float d = ld_fp16(p);
        float sc[16];
        {
            uint64_t sw;
            std::memcpy(&sw, p + 66, 8);
            __m128i v = _mm_cvtsi64_si128((long long)sw);
            __m128i dup = _mm_shuffle_epi8(v, _mm_load_si128((const __m128i*)kMC.p8_dup_idx));
            __m512i e = _mm512_cvtepu8_epi32(dup);
            __m512i nib = _mm512_and_si512(_mm512_srlv_epi32(e, sc_sh),
                                           _mm512_set1_epi32(0xf));
            __m512 f = _mm512_fmadd_ps(_mm512_cvtepi32_ps(nib), _mm512_set1_ps(0.25f),
                                       _mm512_set1_ps(0.125f));
            f = _mm512_mul_ps(f, _mm512_set1_ps(d));
            _mm512_storeu_ps(sc, f);
        }
        const int64_t xb = int64_t(b) * 256;
        for (int k = 0; k < 4; ++k) {
            __m128i q16 = _mm_loadu_si128((const __m128i*)(p + 2 + 16 * k));
            __m256i q32 = _mm256_cvtepu16_epi32(q16);
            __m256i idx = _mm256_and_si256(q32, _mm256_set1_epi32(511));
            __m256i sidx =
                _mm256_and_si256(_mm256_srli_epi32(q32, 9), _mm256_set1_epi32(127));
            alignas(32) int32_t sarr[8];
            _mm256_store_si256((__m256i*)sarr, sidx);
            uint8_t sb[8];
            for (int j = 0; j < 8; ++j) sb[j] = ksigns_iq2xs[sarr[j]];
            uint64_t sm;
            std::memcpy(&sm, sb, 8);
            __m512i G = _mm512_i32gather_epi64(idx, (const void*)grid, 8);
            chunk_accum<MT, NACC, false>(G, (__mmask64)sm, sc[4 * k], sc[4 * k + 1],
                                         sc[4 * k + 2], sc[4 * k + 3], xs, xb + 64 * k,
                                         4 * k, acc);
        }
    }
    finish_acc<MT, NACC>(acc, out);
}

// ---------------------------------------------------------------------------
// IQ3_S: zmm dword gather variant (16 grid entries per gather, 4 gathers/block)
// ---------------------------------------------------------------------------
template <int MT>
static inline void row_iq3s_gather(const uint8_t* row, int nb, const float* const (&xs)[MT],
                                   float (&out)[MT]) {
    constexpr int NACC = (MT == 1) ? 4 : ((MT == 2) ? 2 : 1);
    Acc<MT, NACC> acc;
    acc.zero();
    const __m512i v256 = _mm512_set1_epi32(256);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row + int64_t(b) * 110;
        const float d = ld_fp16(p);
        float sc[8];
        scales_iq3s(p + 106, d, sc);
        uint64_t qh;
        std::memcpy(&qh, p + 66, 8);
        uint64_t sgn[4];
        std::memcpy(sgn, p + 74, 32);
        const int64_t xb = int64_t(b) * 256;
        for (int k = 0; k < 4; ++k) {
            __m128i q16 = _mm_loadu_si128((const __m128i*)(p + 2 + 16 * k));
            __m512i idx = _mm512_cvtepu8_epi32(q16);
            __mmask16 m = (__mmask16)((qh >> (16 * k)) & 0xffffu);
            idx = _mm512_mask_add_epi32(idx, m, idx, v256);
            __m512i G = _mm512_i32gather_epi32(idx, (const void*)iq3s_grid, 4);
            chunk_accum<MT, NACC, true>(G, (__mmask64)sgn[k], sc[2 * k],
                                        sc[2 * k + 1], 0.f, 0.f, xs, xb + 64 * k, 4 * k,
                                        acc);
        }
    }
    finish_acc<MT, NACC>(acc, out);
}

// ---------------------------------------------------------------------------
// IQ3_XXS: zmm dword gather variant (16 grid entries per gather)
// ---------------------------------------------------------------------------
template <int MT>
static inline void row_iq3xxs_gather(const uint8_t* row, int nb,
                                     const float* const (&xs)[MT], float (&out)[MT]) {
    constexpr int NACC = (MT == 1) ? 4 : ((MT == 2) ? 2 : 1);
    Acc<MT, NACC> acc;
    acc.zero();
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row + int64_t(b) * 98;
        const float d = ld_fp16(p);
        __m256i aux = _mm256_loadu_si256((const __m256i*)(p + 66));
        uint8_t sbytes[32];
        decode_signs32(aux, sbytes);
        uint64_t sgn[4];
        std::memcpy(sgn, sbytes, 32);
        float sc[8];
        {
            __m256i nib = _mm256_srli_epi32(aux, 28);
            __m256 f = _mm256_fmadd_ps(_mm256_cvtepi32_ps(nib), _mm256_set1_ps(0.5f),
                                       _mm256_set1_ps(0.25f));
            f = _mm256_mul_ps(f, _mm256_set1_ps(d));
            _mm256_storeu_ps(sc, f);
        }
        const int64_t xb = int64_t(b) * 256;
        for (int k = 0; k < 4; ++k) {
            __m128i q16 = _mm_loadu_si128((const __m128i*)(p + 2 + 16 * k));
            __m512i idx = _mm512_cvtepu8_epi32(q16);
            __m512i G = _mm512_i32gather_epi32(idx, (const void*)iq3xxs_grid, 4);
            chunk_accum<MT, NACC, true>(G, (__mmask64)sgn[k], sc[2 * k],
                                        sc[2 * k + 1], 0.f, 0.f, xs, xb + 64 * k, 4 * k,
                                        acc);
        }
    }
    finish_acc<MT, NACC>(acc, out);
}

// ---------------------------------------------------------------------------
// VNNI int16 row kernels: weights = signed_grid * odd_scale (int16), x is
// quantized per 256-element block to int16, dot_block = (c*d*sx) * sum(w*x).
// ---------------------------------------------------------------------------
template <int MT, int NACC2>
M5_TARGET_VNNI static inline __m512i vnni_dot_wx(__m512i (&w16)[8],
                                                 const int16_t* xq) {
    if constexpr (NACC2 == 1) {
        __m512i a0 = _mm512_setzero_si512();
        for (int ib = 0; ib < 8; ++ib)
            a0 = _mm512_dpwssd_epi32(a0, w16[ib], _mm512_load_si512(xq + ib * 32));
        return a0;
    } else if constexpr (NACC2 == 2) {
        __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
        for (int ib = 0; ib < 8; ib += 2) {
            a0 = _mm512_dpwssd_epi32(a0, w16[ib], _mm512_load_si512(xq + ib * 32));
            a1 = _mm512_dpwssd_epi32(a1, w16[ib + 1],
                                     _mm512_load_si512(xq + (ib + 1) * 32));
        }
        return _mm512_add_epi32(a0, a1);
    } else {
        __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
        __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
        for (int ib = 0; ib < 8; ib += 4) {
            a0 = _mm512_dpwssd_epi32(a0, w16[ib], _mm512_load_si512(xq + ib * 32));
            a1 = _mm512_dpwssd_epi32(a1, w16[ib + 1],
                                     _mm512_load_si512(xq + (ib + 1) * 32));
            a2 = _mm512_dpwssd_epi32(a2, w16[ib + 2],
                                     _mm512_load_si512(xq + (ib + 2) * 32));
            a3 = _mm512_dpwssd_epi32(a3, w16[ib + 3],
                                     _mm512_load_si512(xq + (ib + 3) * 32));
        }
        return _mm512_add_epi32(_mm512_add_epi32(a0, a1), _mm512_add_epi32(a2, a3));
    }
}

template <int MT>
M5_TARGET_VNNI static inline void row_iq3s_vnni_gather(const uint8_t* row, int nb,
                                                       const int16_t* const (&qx)[MT],
                                                       const float* const (&sx)[MT],
                                                       float (&out)[MT]) {
    constexpr int NACC2 = (MT == 1) ? 4 : ((MT == 2) ? 2 : 1);
    __m512 racc[MT];
    for (int t = 0; t < MT; ++t) racc[t] = _mm512_setzero_ps();
    const __m512i v256 = _mm512_set1_epi32(256);
    const __m512i zero8 = _mm512_setzero_si512();
    const uint32_t* grid = iq3s_grid;
    __m512i qsz = _mm512_loadu_si512((const void*)(row + 2));
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row + int64_t(b) * 110;
        _mm_prefetch((const char*)(p + 16 * 110), _MM_HINT_T0);
        _mm_prefetch((const char*)(p + 16 * 110 + 64), _MM_HINT_T0);
        _mm_prefetch((const char*)(p + 16 * 110 + 128), _MM_HINT_T0);
        const float d = ld_fp16(p);
        uint32_t sw;
        std::memcpy(&sw, p + 106, 4);
        uint64_t sgn[4];
        std::memcpy(sgn, p + 74, 32);
        __m128i q16[4];
        q16[0] = _mm512_castsi512_si128(qsz);
        q16[1] = _mm512_extracti32x4_epi32(qsz, 1);
        q16[2] = _mm512_extracti32x4_epi32(qsz, 2);
        q16[3] = _mm512_extracti32x4_epi32(qsz, 3);
        if (b + 1 < nb)
            qsz = _mm512_loadu_si512((const void*)(p + 110 + 2));
        __m512i G[4];
        for (int k = 0; k < 4; ++k) {
            __m512i idx = _mm512_cvtepu8_epi32(q16[k]);
            uint16_t qm;
            std::memcpy(&qm, p + 66 + 2 * k, 2);
            __mmask16 m = (__mmask16)qm;
            idx = _mm512_mask_add_epi32(idx, m, idx, v256);
            G[k] = _mm512_i32gather_epi32(idx, (const void*)grid, 4);
        }
        __m512i w16[8];
        for (int k = 0; k < 4; ++k) {
            __m512i Gk = _mm512_mask_sub_epi8(G[k], (__mmask64)sgn[k], zero8, G[k]);
            __m256i lo = _mm512_castsi512_si256(Gk);
            __m256i hi = _mm512_extracti64x4_epi64(Gk, 1);
            const int n0 = int((sw >> (8 * k)) & 15u);
            const int n1 = int((sw >> (8 * k + 4)) & 15u);
            w16[2 * k] = mullo_odd(_mm512_cvtepi8_epi16(lo), n0);
            w16[2 * k + 1] = mullo_odd(_mm512_cvtepi8_epi16(hi), n1);
        }
        const int64_t qbase = int64_t(b) * 256;
        for (int t = 0; t < MT; ++t) {
            __m512i acci = vnni_dot_wx<MT, NACC2>(w16, qx[t] + qbase);
            const float factor = d * sx[t][b];
            racc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acci),
                                      _mm512_set1_ps(factor), racc[t]);
        }
    }
    for (int t = 0; t < MT; ++t) out[t] = _mm512_reduce_add_ps(racc[t]);
}

template <int MT>
M5_TARGET_VNNI static inline void row_iq3xxs_vnni_gather(const uint8_t* row, int nb,
                                                         const int16_t* const (&qx)[MT],
                                                         const float* const (&sx)[MT],
                                                         float (&out)[MT]) {
    constexpr int NACC2 = (MT == 1) ? 4 : ((MT == 2) ? 2 : 1);
    __m512 racc[MT];
    for (int t = 0; t < MT; ++t) racc[t] = _mm512_setzero_ps();
    const __m512i zero8 = _mm512_setzero_si512();
    const uint32_t* grid = iq3xxs_grid;
    __m512i qsz = _mm512_loadu_si512((const void*)(row + 2));
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row + int64_t(b) * 98;
        _mm_prefetch((const char*)(p + 16 * 98), _MM_HINT_T0);
        _mm_prefetch((const char*)(p + 16 * 98 + 64), _MM_HINT_T0);
        _mm_prefetch((const char*)(p + 16 * 98 + 128), _MM_HINT_T0);
        const float d = ld_fp16(p);
        __m256i aux = _mm256_loadu_si256((const __m256i*)(p + 66));
        __m512i sb = decode_signs_vec(aux);
        alignas(32) uint8_t sbytes[32];
        _mm256_storeu_si256((__m256i*)sbytes, _mm512_castsi512_si256(sb));
        __m128i q16[4];
        q16[0] = _mm512_castsi512_si128(qsz);
        q16[1] = _mm512_extracti32x4_epi32(qsz, 1);
        q16[2] = _mm512_extracti32x4_epi32(qsz, 2);
        q16[3] = _mm512_extracti32x4_epi32(qsz, 3);
        if (b + 1 < nb)
            qsz = _mm512_loadu_si512((const void*)(p + 98 + 2));
        __m512i G[4];
        for (int k = 0; k < 4; ++k) {
            __m512i idx = _mm512_cvtepu8_epi32(q16[k]);
            G[k] = _mm512_i32gather_epi32(idx, (const void*)grid, 4);
        }
        __m512i w16[8];
        for (int k = 0; k < 4; ++k) {
            uint64_t sm;
            std::memcpy(&sm, sbytes + 8 * k, 8);
            __m512i Gk = _mm512_mask_sub_epi8(G[k], (__mmask64)sm, zero8, G[k]);
            __m256i lo = _mm512_castsi512_si256(Gk);
            __m256i hi = _mm512_extracti64x4_epi64(Gk, 1);
            uint32_t a0, a1;
            std::memcpy(&a0, p + 66 + 4 * (2 * k), 4);
            std::memcpy(&a1, p + 66 + 4 * (2 * k + 1), 4);
            w16[2 * k] = mullo_odd(_mm512_cvtepi8_epi16(lo), int((a0 >> 28) & 15u));
            w16[2 * k + 1] =
                mullo_odd(_mm512_cvtepi8_epi16(hi), int((a1 >> 28) & 15u));
        }
        const int64_t qbase = int64_t(b) * 256;
        for (int t = 0; t < MT; ++t) {
            __m512i acci = vnni_dot_wx<MT, NACC2>(w16, qx[t] + qbase);
            const float factor = 0.25f * d * sx[t][b];
            racc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acci),
                                      _mm512_set1_ps(factor), racc[t]);
        }
    }
    for (int t = 0; t < MT; ++t) out[t] = _mm512_reduce_add_ps(racc[t]);
}

template <int MT>
M5_TARGET_VNNI static inline void row_iq2xxs_vnni(const uint8_t* row, int nb,
                                                  const int16_t* const (&qx)[MT],
                                                  const float* const (&sx)[MT],
                                                  float (&out)[MT]) {
    constexpr int NACC2 = (MT == 1) ? 4 : ((MT == 2) ? 2 : 1);
    __m512 racc[MT];
    for (int t = 0; t < MT; ++t) racc[t] = _mm512_setzero_ps();
    const __m512i zero8 = _mm512_setzero_si512();
    const uint64_t* grid = iq2xxs_grid;
    const __m512i aux_idx = _mm512_load_si512((const void*)kMC.aux2xxs_idx);
    const __m128i shuf_idx = _mm_load_si128((const __m128i*)kMC.iq2_xxs_shuf);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row + int64_t(b) * 66;
        const float d = ld_fp16(p);
        __m512i qsz = _mm512_loadu_si512((const void*)(p + 2));
        __m512i auxz = _mm512_permutexvar_epi8(aux_idx, qsz);
        __m256i aux = _mm512_castsi512_si256(auxz);
        __m512i sb = decode_signs_vec(aux);
        alignas(32) uint8_t sbytes[32];
        _mm256_storeu_si256((__m256i*)sbytes, _mm512_castsi512_si256(sb));
        __m512i G[4];
        for (int k = 0; k < 4; ++k) {
            __m128i raw = _mm_loadu_si128((const __m128i*)(p + 2 + 16 * k));
            __m128i sl = _mm_shuffle_epi8(raw, shuf_idx);
            __m256i idx = _mm256_cvtepu8_epi32(sl);
            G[k] = _mm512_i32gather_epi64(idx, (const void*)grid, 8);
        }
        __m512i w16[8];
        for (int k = 0; k < 4; ++k) {
            uint64_t sm;
            std::memcpy(&sm, sbytes + 8 * k, 8);
            __m512i Gk = _mm512_mask_sub_epi8(G[k], (__mmask64)sm, zero8, G[k]);
            __m256i lo = _mm512_castsi512_si256(Gk);
            __m256i hi = _mm512_extracti64x4_epi64(Gk, 1);
            uint32_t a0, a1;
            std::memcpy(&a0, p + 2 + 16 * k + 4, 4);
            std::memcpy(&a1, p + 2 + 16 * k + 12, 4);
            w16[2 * k] = mullo_odd(_mm512_cvtepi8_epi16(lo), int((a0 >> 28) & 15u));
            w16[2 * k + 1] = mullo_odd(_mm512_cvtepi8_epi16(hi), int((a1 >> 28) & 15u));
        }
        const int64_t qbase = int64_t(b) * 256;
        for (int t = 0; t < MT; ++t) {
            __m512i acci = vnni_dot_wx<MT, NACC2>(w16, qx[t] + qbase);
            const float factor = 0.125f * d * sx[t][b];
            racc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acci),
                                      _mm512_set1_ps(factor), racc[t]);
        }
    }
    for (int t = 0; t < MT; ++t) out[t] = _mm512_reduce_add_ps(racc[t]);
}

template <int MT>
M5_TARGET_VNNI static inline void row_iq2s_vnni(const uint8_t* row, int nb,
                                                const int16_t* const (&qx)[MT],
                                                const float* const (&sx)[MT],
                                                float (&out)[MT]) {
    constexpr int NACC2 = (MT == 1) ? 4 : ((MT == 2) ? 2 : 1);
    __m512 racc[MT];
    for (int t = 0; t < MT; ++t) racc[t] = _mm512_setzero_ps();
    const HostTables* T = get_tables();
    const __m128i qh_dup = _mm_load_si128((const __m128i*)kMC.qh_dup_shuf);
    const __m256i qh_sh = _mm256_load_si256((const __m256i*)kMC.qh_sh);
    const __m512i zero8 = _mm512_setzero_si512();
    const uint64_t* grid = iq2s_grid;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row + int64_t(b) * 82;
        const float d = ld_fp16(p);
        uint64_t sw;
        std::memcpy(&sw, p + 74, 8);
        __m512i G[4];
        for (int k = 0; k < 4; ++k) {
            uint64_t qs8;
            std::memcpy(&qs8, p + 2 + 8 * k, 8);
            __m128i qv = _mm_cvtsi64_si128((long long)qs8);
            __m256i lo = _mm256_cvtepu8_epi32(qv);
            uint16_t qh2;
            std::memcpy(&qh2, p + 66 + 2 * k, 2);
            __m128i q2 = _mm_cvtsi32_si128((int)qh2);
            __m128i dup = _mm_shuffle_epi8(q2, qh_dup);
            __m256i qd = _mm256_cvtepu8_epi32(dup);
            __m256i hi = _mm256_srlv_epi32(qd, qh_sh);
            hi = _mm256_and_si256(hi, _mm256_set1_epi32(3));
            hi = _mm256_slli_epi32(hi, 8);
            __m256i idx = _mm256_or_si256(lo, hi);
            G[k] = _mm512_i32gather_epi64(idx, (const void*)grid, 8);
        }
        __m512i w16[8];
        for (int k = 0; k < 4; ++k) {
            uint64_t sm;
            std::memcpy(&sm, p + 34 + 8 * k, 8);
            __m512i Gk = _mm512_mask_sub_epi8(G[k], (__mmask64)sm, zero8, G[k]);
            __m256i glo = _mm512_castsi512_si256(Gk);
            __m256i ghi = _mm512_extracti64x4_epi64(Gk, 1);
            const int s0 = int((sw >> (8 * (2 * k))) & 0xffu);
            const int s1 = int((sw >> (8 * (2 * k + 1))) & 0xffu);
            w16[2 * k] = _mm512_mullo_epi16(
                _mm512_cvtepi8_epi16(glo),
                _mm512_load_si512((const void*)T->odd2[s0]));
            w16[2 * k + 1] = _mm512_mullo_epi16(
                _mm512_cvtepi8_epi16(ghi),
                _mm512_load_si512((const void*)T->odd2[s1]));
        }
        const int64_t qbase = int64_t(b) * 256;
        for (int t = 0; t < MT; ++t) {
            __m512i acci = vnni_dot_wx<MT, NACC2>(w16, qx[t] + qbase);
            const float factor = 0.125f * d * sx[t][b];
            racc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acci),
                                      _mm512_set1_ps(factor), racc[t]);
        }
    }
    for (int t = 0; t < MT; ++t) out[t] = _mm512_reduce_add_ps(racc[t]);
}

template <int MT>
M5_TARGET_VNNI static inline void row_iq2xs_vnni(const uint8_t* row, int nb,
                                                 const int16_t* const (&qx)[MT],
                                                 const float* const (&sx)[MT],
                                                 float (&out)[MT]) {
    constexpr int NACC2 = (MT == 1) ? 4 : ((MT == 2) ? 2 : 1);
    __m512 racc[MT];
    for (int t = 0; t < MT; ++t) racc[t] = _mm512_setzero_ps();
    const HostTables* T = get_tables();
    const __m512i zero8 = _mm512_setzero_si512();
    const uint64_t* grid = iq2xs_grid;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row + int64_t(b) * 74;
        const float d = ld_fp16(p);
        __m512i G[4];
        uint64_t smask[4];
        for (int k = 0; k < 4; ++k) {
            __m128i q16 = _mm_loadu_si128((const __m128i*)(p + 2 + 16 * k));
            __m256i q32 = _mm256_cvtepu16_epi32(q16);
            __m256i idx = _mm256_and_si256(q32, _mm256_set1_epi32(511));
            __m256i sidx =
                _mm256_and_si256(_mm256_srli_epi32(q32, 9), _mm256_set1_epi32(127));
            alignas(32) int32_t sarr[8];
            _mm256_store_si256((__m256i*)sarr, sidx);
            uint8_t sb[8];
            for (int j = 0; j < 8; ++j) sb[j] = ksigns_iq2xs[sarr[j]];
            std::memcpy(&smask[k], sb, 8);
            G[k] = _mm512_i32gather_epi64(idx, (const void*)grid, 8);
        }
        __m512i w16[8];
        for (int k = 0; k < 4; ++k) {
            __m512i Gk = _mm512_mask_sub_epi8(G[k], (__mmask64)smask[k], zero8, G[k]);
            __m256i glo = _mm512_castsi512_si256(Gk);
            __m256i ghi = _mm512_extracti64x4_epi64(Gk, 1);
            const int s0 = int(p[66 + 2 * k]);
            const int s1 = int(p[66 + 2 * k + 1]);
            w16[2 * k] = _mm512_mullo_epi16(
                _mm512_cvtepi8_epi16(glo),
                _mm512_load_si512((const void*)T->odd2[s0]));
            w16[2 * k + 1] = _mm512_mullo_epi16(
                _mm512_cvtepi8_epi16(ghi),
                _mm512_load_si512((const void*)T->odd2[s1]));
        }
        const int64_t qbase = int64_t(b) * 256;
        for (int t = 0; t < MT; ++t) {
            __m512i acci = vnni_dot_wx<MT, NACC2>(w16, qx[t] + qbase);
            const float factor = 0.125f * d * sx[t][b];
            racc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acci),
                                      _mm512_set1_ps(factor), racc[t]);
        }
    }
    for (int t = 0; t < MT; ++t) out[t] = _mm512_reduce_add_ps(racc[t]);
}

template <int TYPE, int MT>
static inline void dot_row_fp32(const uint8_t* row, int nb, const float* const (&xs)[MT],
                                float (&out)[MT]) {
    if constexpr (TYPE == T_IQ3_S)
        row_iq3s_gather<MT>(row, nb, xs, out);
    else if constexpr (TYPE == T_IQ3_XXS)
        row_iq3xxs_gather<MT>(row, nb, xs, out);
    else if constexpr (TYPE == T_IQ2_XXS)
        row_iq2xxs<MT>(row, nb, xs, out);
    else if constexpr (TYPE == T_IQ2_XS)
        row_iq2xs<MT>(row, nb, xs, out);
    else
        row_iq2s<MT>(row, nb, xs, out);
}

template <int TYPE, int MT>
M5_TARGET_VNNI static inline void dot_row_vnni(const uint8_t* row, int nb,
                                               const int16_t* const (&qx)[MT],
                                               const float* const (&sx)[MT],
                                               float (&out)[MT]) {
    if constexpr (TYPE == T_IQ3_S)
        row_iq3s_vnni_gather<MT>(row, nb, qx, sx, out);
    else if constexpr (TYPE == T_IQ3_XXS)
        row_iq3xxs_vnni_gather<MT>(row, nb, qx, sx, out);
    else if constexpr (TYPE == T_IQ2_XXS)
        row_iq2xxs_vnni<MT>(row, nb, qx, sx, out);
    else if constexpr (TYPE == T_IQ2_XS)
        row_iq2xs_vnni<MT>(row, nb, qx, sx, out);
    else
        row_iq2s_vnni<MT>(row, nb, qx, sx, out);
}

// Decode one packed M5UPSC01 256-weight chunk (d2 + scale nibbles4 + 128B
// 4-bit signed-level codes) into 8 int16 weight vectors.  Values are
// bit-identical to decode_block_iq3x_vnni on the raw GGUF block.
template <uint32_t TYPE>
M5_TARGET_VNNI static inline float decode_block_packed_iq3x(const uint8_t* p,
                                                            __m512i (&w16)[8]) {
    const float d = ld_fp16(p);
    uint32_t sw;
    std::memcpy(&sw, p + 2, 4);
    const __m512i lut = _mm512_load_si512(
        reinterpret_cast<const void*>((TYPE == T_IQ3_S) ? kDownLutIq3S : kDownLutIq3XXS));
    const uint8_t* cp = p + 6;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        w16[2 * k] = packed_decode_col(
            cp + k * 32, lut,
            _mm512_load_si512(reinterpret_cast<const void*>(kOBC.v[(sw >> (8 * k)) & 15u])));
        w16[2 * k + 1] = packed_decode_col(
            cp + k * 32 + 16, lut,
            _mm512_load_si512(
                reinterpret_cast<const void*>(kOBC.v[(sw >> (8 * k + 4)) & 15u])));
    }
    return d;
}

template <uint32_t TYPE, int MT, int RT>
M5_TARGET_VNNI static inline void up_tile_packed_vnni(
    const uint8_t* row0, uint64_t row_bytes, int nb, const int16_t* const (&qx)[MT],
    const float* const (&sx)[MT], float (&out)[RT][MT]) {
    constexpr int NACC2 = (MT == 1) ? 4 : ((MT == 2) ? 2 : 1);
    constexpr float kScale = (TYPE == T_IQ3_S) ? 1.0f : 0.25f;
    __m512 racc[RT][MT];
#pragma unroll
    for (int i = 0; i < RT; ++i)
#pragma unroll
        for (int t = 0; t < MT; ++t) racc[i][t] = _mm512_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        __m512i w16[RT][8];
        float dp[RT];
#pragma unroll
        for (int i = 0; i < RT; ++i)
            dp[i] = decode_block_packed_iq3x<TYPE>(
                row0 + uint64_t(i) * row_bytes + int64_t(b) * kHostUpChunkBytes, w16[i]);
#pragma unroll
        for (int i = 0; i < RT; ++i) {
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                const __m512i acci = vnni_dot_wx<MT, NACC2>(w16[i], qx[t] + int64_t(b) * 256);
                const float factor = kScale * dp[i] * sx[t][b];
                racc[i][t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acci),
                                             _mm512_set1_ps(factor), racc[i][t]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < RT; ++i)
#pragma unroll
        for (int t = 0; t < MT; ++t) out[i][t] = _mm512_reduce_add_ps(racc[i][t]);
}

// Decode one 256-weight IQ3 block into 8 int16 weight vectors (same exact
// arithmetic as the row kernels) and return the block fp16 scale.  Used by the
// multi-row tiled kernels below to interleave independent rows and hide the
// table-gather latency while preserving each row's accumulation order.
template <int TYPE>
M5_TARGET_VNNI static inline float decode_block_iq3x_vnni(const uint8_t* p,
                                                          __m512i (&w16)[8]) {
    const float d = ld_fp16(p);
    const __m512i zero8 = _mm512_setzero_si512();
    {
        constexpr int kB = (TYPE == T_IQ3_S) ? 110 : 98;
        const char* pf = reinterpret_cast<const char*>(p + 16 * kB);
        _mm_prefetch(pf, _MM_HINT_T0);
        _mm_prefetch(pf + 64, _MM_HINT_T0);
        _mm_prefetch(pf + 128, _MM_HINT_T0);
    }
    if constexpr (TYPE == T_IQ3_S) {
        const __m512i qsz = _mm512_loadu_si512(reinterpret_cast<const void*>(p + 2));
        uint32_t sw;
        std::memcpy(&sw, p + 106, 4);
        uint64_t sgn[4];
        std::memcpy(sgn, p + 74, 32);
        __m128i q16[4];
        q16[0] = _mm512_castsi512_si128(qsz);
        q16[1] = _mm512_extracti32x4_epi32(qsz, 1);
        q16[2] = _mm512_extracti32x4_epi32(qsz, 2);
        q16[3] = _mm512_extracti32x4_epi32(qsz, 3);
        const __m512i v256 = _mm512_set1_epi32(256);
        __m512i G[4];
        for (int k = 0; k < 4; ++k) {
            __m512i idx = _mm512_cvtepu8_epi32(q16[k]);
            uint16_t qm;
            std::memcpy(&qm, p + 66 + 2 * k, 2);
            idx = _mm512_mask_add_epi32(idx, (__mmask16)qm, idx, v256);
            G[k] = _mm512_i32gather_epi32(idx, (const void*)iq3s_grid, 4);
        }
        for (int k = 0; k < 4; ++k) {
            __m512i Gk = _mm512_mask_sub_epi8(G[k], (__mmask64)sgn[k], zero8, G[k]);
            __m256i lo = _mm512_castsi512_si256(Gk);
            __m256i hi = _mm512_extracti64x4_epi64(Gk, 1);
            const int n0 = int((sw >> (8 * k)) & 15u);
            const int n1 = int((sw >> (8 * k + 4)) & 15u);
            w16[2 * k] = mullo_odd(_mm512_cvtepi8_epi16(lo), n0);
            w16[2 * k + 1] = mullo_odd(_mm512_cvtepi8_epi16(hi), n1);
        }
    } else {  // T_IQ3_XXS
        __m256i aux = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 66));
        __m512i sb = decode_signs_vec(aux);
        alignas(32) uint8_t sbytes[32];
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(sbytes),
                            _mm512_castsi512_si256(sb));
        const __m512i qsz = _mm512_loadu_si512(reinterpret_cast<const void*>(p + 2));
        __m128i q16[4];
        q16[0] = _mm512_castsi512_si128(qsz);
        q16[1] = _mm512_extracti32x4_epi32(qsz, 1);
        q16[2] = _mm512_extracti32x4_epi32(qsz, 2);
        q16[3] = _mm512_extracti32x4_epi32(qsz, 3);
        __m512i G[4];
        for (int k = 0; k < 4; ++k) {
            __m512i idx = _mm512_cvtepu8_epi32(q16[k]);
            G[k] = _mm512_i32gather_epi32(idx, (const void*)iq3xxs_grid, 4);
        }
        for (int k = 0; k < 4; ++k) {
            uint64_t sm;
            std::memcpy(&sm, sbytes + 8 * k, 8);
            __m512i Gk = _mm512_mask_sub_epi8(G[k], (__mmask64)sm, zero8, G[k]);
            __m256i lo = _mm512_castsi512_si256(Gk);
            __m256i hi = _mm512_extracti64x4_epi64(Gk, 1);
            uint32_t a0, a1;
            std::memcpy(&a0, p + 66 + 4 * (2 * k), 4);
            std::memcpy(&a1, p + 66 + 4 * (2 * k + 1), 4);
            w16[2 * k] = mullo_odd(_mm512_cvtepi8_epi16(lo), int((a0 >> 28) & 15u));
            w16[2 * k + 1] = mullo_odd(_mm512_cvtepi8_epi16(hi), int((a1 >> 28) & 15u));
        }
    }
    return d;
}

// Compute RT consecutive rows of the same matrix against MT token vectors.
// Per row, block b accumulates in exactly the same order as dot_row_vnni, so
// outputs are bit-identical to the one-row-at-a-time kernel.
template <int TYPE, int MT, int RT>
M5_TARGET_VNNI static inline void up_tile_iq3x_vnni(const uint8_t* row0, uint64_t row_bytes,
                                                    int nb, const int16_t* const (&qx)[MT],
                                                    const float* const (&sx)[MT],
                                                    float (&out)[RT][MT]) {
    constexpr int kBlockB = (TYPE == T_IQ3_S) ? 110 : 98;
    constexpr int NACC2 = (MT == 1) ? 4 : ((MT == 2) ? 2 : 1);
    constexpr float kScale = (TYPE == T_IQ3_S) ? 1.0f : 0.25f;
    __m512 racc[RT][MT];
#pragma unroll
    for (int i = 0; i < RT; ++i)
#pragma unroll
        for (int t = 0; t < MT; ++t) racc[i][t] = _mm512_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        __m512i w16[RT][8];
        float dp[RT];
#pragma unroll
        for (int i = 0; i < RT; ++i)
            dp[i] = decode_block_iq3x_vnni<TYPE>(
                row0 + uint64_t(i) * row_bytes + int64_t(b) * kBlockB, w16[i]);
#pragma unroll
        for (int i = 0; i < RT; ++i) {
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                const __m512i acci = vnni_dot_wx<MT, NACC2>(w16[i], qx[t] + int64_t(b) * 256);
                const float factor = kScale * dp[i] * sx[t][b];
                racc[i][t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acci),
                                             _mm512_set1_ps(factor), racc[i][t]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < RT; ++i)
#pragma unroll
        for (int t = 0; t < MT; ++t) out[i][t] = _mm512_reduce_add_ps(racc[i][t]);
}

// ---------------------------------------------------------------------------
// Group dispatch over rows
// ---------------------------------------------------------------------------
template <int TYPE, int MT>
static void run_rows_up(const uint8_t* W, uint64_t row_bytes, int nb, int r_begin, int r_end,
                        const int* jobs, const float* const* xs_all, float* eup_batch,
                        int64_t N) {
    const float* xp[MT];
    for (int t = 0; t < MT; ++t) xp[t] = xs_all[jobs[t]];
    int r = r_begin;
    for (; r + 16 <= r_end; r += 16) {
        alignas(64) float buf[MT][16];
        for (int i = 0; i < 16; ++i) {
            float out[MT];
            dot_row_fp32<TYPE, MT>(W + int64_t(r + i) * row_bytes, nb, xp, out);
            for (int t = 0; t < MT; ++t) buf[t][i] = out[t];
        }
        for (int t = 0; t < MT; ++t) {
            __m512 v = clamp_relu2_vec(_mm512_load_ps(buf[t]));
            _mm512_storeu_ps(eup_batch + int64_t(jobs[t]) * N + r, v);
        }
    }
    for (; r < r_end; ++r) {
        float out[MT];
        dot_row_fp32<TYPE, MT>(W + int64_t(r) * row_bytes, nb, xp, out);
        for (int t = 0; t < MT; ++t)
            eup_batch[int64_t(jobs[t]) * N + r] = clamp_relu2_s(out[t]);
    }
}

template <int TYPE, int MT>
static void run_rows_down(const uint8_t* W, uint64_t row_bytes, int nb, int r_begin, int r_end,
                          const int* jobs, const float* eup_batch, int64_t N,
                          const float* wts, float* edown_batch, int64_t K) {
    const float* xp[MT];
    for (int t = 0; t < MT; ++t) xp[t] = eup_batch + int64_t(jobs[t]) * N;
    for (int r = r_begin; r < r_end; ++r) {
        float out[MT];
        dot_row_fp32<TYPE, MT>(W + int64_t(r) * row_bytes, nb, xp, out);
        for (int t = 0; t < MT; ++t)
            edown_batch[int64_t(jobs[t]) * K + r] = wts[jobs[t]] * out[t];
    }
}

template <int TYPE, int MT>
M5_TARGET_VNNI static void run_rows_up_vnni(const uint8_t* W, uint64_t row_bytes, int nb,
                                            int r_begin, int r_end, const int* jobs,
                                            const int16_t* const* qx_all,
                                            const float* const* sx_all, float* eup_batch,
                                            int64_t N) {
    const int16_t* qx[MT];
    const float* sx[MT];
    for (int t = 0; t < MT; ++t) {
        qx[t] = qx_all[jobs[t]];
        sx[t] = sx_all[jobs[t]];
    }
    int r = r_begin;
    for (; r + 16 <= r_end; r += 16) {
        alignas(64) float buf[MT][16];
        if constexpr (TYPE == T_IQ3_S || TYPE == T_IQ3_XXS) {
            if (cpu_tile_enabled()) {
                for (int i = 0; i < 16; i += 2) {
                    float o[2][MT];
                    up_tile_iq3x_vnni<TYPE, MT, 2>(W + int64_t(r + i) * row_bytes,
                                                   row_bytes, nb, qx, sx, o);
                    for (int t = 0; t < MT; ++t) {
                        buf[t][i] = o[0][t];
                        buf[t][i + 1] = o[1][t];
                    }
                }
            } else {
                for (int i = 0; i < 16; ++i) {
                    float out[MT];
                    dot_row_vnni<TYPE, MT>(W + int64_t(r + i) * row_bytes, nb, qx, sx,
                                           out);
                    for (int t = 0; t < MT; ++t) buf[t][i] = out[t];
                }
            }
        } else {
            for (int i = 0; i < 16; ++i) {
                float out[MT];
                dot_row_vnni<TYPE, MT>(W + int64_t(r + i) * row_bytes, nb, qx, sx, out);
                for (int t = 0; t < MT; ++t) buf[t][i] = out[t];
            }
        }
        for (int t = 0; t < MT; ++t) {
            __m512 v = clamp_relu2_vec(_mm512_load_ps(buf[t]));
            _mm512_storeu_ps(eup_batch + int64_t(jobs[t]) * N + r, v);
        }
    }
    for (; r < r_end; ++r) {
        float out[MT];
        dot_row_vnni<TYPE, MT>(W + int64_t(r) * row_bytes, nb, qx, sx, out);
        for (int t = 0; t < MT; ++t)
            eup_batch[int64_t(jobs[t]) * N + r] = clamp_relu2_s(out[t]);
    }
}

template <int TYPE, int MT>
M5_TARGET_VNNI static void run_rows_down_vnni(const uint8_t* W, uint64_t row_bytes, int nb,
                                              int r_begin, int r_end, const int* jobs,
                                              const int16_t* const* qx_all,
                                              const float* const* sx_all, int64_t N,
                                              const float* wts, float* edown_batch,
                                              int64_t K) {
    (void)N;
    const int16_t* qx[MT];
    const float* sx[MT];
    for (int t = 0; t < MT; ++t) {
        qx[t] = qx_all[jobs[t]];
        sx[t] = sx_all[jobs[t]];
    }
    for (int r = r_begin; r < r_end; ++r) {
        float out[MT];
        dot_row_vnni<TYPE, MT>(W + int64_t(r) * row_bytes, nb, qx, sx, out);
        for (int t = 0; t < MT; ++t)
            edown_batch[int64_t(jobs[t]) * K + r] = wts[jobs[t]] * out[t];
    }
}

// Packed-up (M5UPSC01) row-major kernel: 134 B per 256-weight chunk, no
// gathers.  Bit-identical outputs/clamp to run_rows_up_vnni (same arithmetic
// order per row/block and same 16-row clamp_relu2_vec grouping).
template <uint32_t TYPE, int MT>
M5_TARGET_VNNI static void run_rows_up_vnni_packed(const uint8_t* W, uint64_t row_bytes,
                                                   int nb, int r_begin, int r_end,
                                                   const int* jobs,
                                                   const int16_t* const* qx_all,
                                                   const float* const* sx_all,
                                                   float* eup_batch, int64_t N) {
    const int16_t* qx[MT];
    const float* sx[MT];
    for (int t = 0; t < MT; ++t) {
        qx[t] = qx_all[jobs[t]];
        sx[t] = sx_all[jobs[t]];
    }
    int r = r_begin;
    for (; r + 16 <= r_end; r += 16) {
        alignas(64) float buf[MT][16];
        for (int i = 0; i < 16; i += 2) {
            float o[2][MT];
            up_tile_packed_vnni<TYPE, MT, 2>(W + int64_t(r + i) * row_bytes, row_bytes, nb,
                                             qx, sx, o);
            for (int t = 0; t < MT; ++t) {
                buf[t][i] = o[0][t];
                buf[t][i + 1] = o[1][t];
            }
        }
        for (int t = 0; t < MT; ++t) {
            __m512 v = clamp_relu2_vec(_mm512_load_ps(buf[t]));
            _mm512_storeu_ps(eup_batch + int64_t(jobs[t]) * N + r, v);
        }
    }
    for (; r < r_end; ++r) {
        float o[1][MT];
        const int16_t* qx1[MT];
        const float* sx1[MT];
        for (int t = 0; t < MT; ++t) { qx1[t] = qx[t]; sx1[t] = sx[t]; }
        up_tile_packed_vnni<TYPE, MT, 1>(W + int64_t(r) * row_bytes, row_bytes, nb, qx1,
                                         sx1, o);
        for (int t = 0; t < MT; ++t)
            eup_batch[int64_t(jobs[t]) * N + r] = clamp_relu2_s(o[0][t]);
    }
}

template <int TYPE>
static void run_group_up_packed(const uint8_t* W, uint64_t row_bytes, int nb, int r_begin,
                                int r_end, int mt, const int* jobs,
                                const int16_t* const* qx_all, const float* const* sx_all,
                                float* eup_batch, int64_t N) {
#define M5_RGUP(K) \
    run_rows_up_vnni_packed<TYPE, K>(W, row_bytes, nb, r_begin, r_end, jobs, qx_all, sx_all, \
                                     eup_batch, N)
    switch (mt) {
        case 1: M5_RGUP(1); break;
        case 2: M5_RGUP(2); break;
        case 3: M5_RGUP(3); break;
        case 4: M5_RGUP(4); break;
        case 5: M5_RGUP(5); break;
        case 6: M5_RGUP(6); break;
        case 7: M5_RGUP(7); break;
        case 8: M5_RGUP(8); break;
        default: break;
    }
#undef M5_RGUP
}

template <int TYPE>
static void run_group_up(const uint8_t* W, uint64_t row_bytes, int nb, int r_begin, int r_end,
                         int mt, const int* jobs, const float* const* xs_all,
                         const int16_t* const* qx_all, const float* const* sx_all,
                         bool use_vnni, float* eup_batch, int64_t N) {
#define M5_RGU(K)                                                                              \
    do {                                                                                       \
        if (use_vnni)                                                       \
            run_rows_up_vnni<TYPE, K>(W, row_bytes, nb, r_begin, r_end, jobs, qx_all, sx_all,  \
                                      eup_batch, N);                                           \
        else                                                                                   \
            run_rows_up<TYPE, K>(W, row_bytes, nb, r_begin, r_end, jobs, xs_all, eup_batch, N);\
    } while (0)
    switch (mt) {
        case 1: M5_RGU(1); break;
        case 2: M5_RGU(2); break;
        case 3: M5_RGU(3); break;
        case 4: M5_RGU(4); break;
        case 5: M5_RGU(5); break;
        case 6: M5_RGU(6); break;
        case 7: M5_RGU(7); break;
        case 8: M5_RGU(8); break;
        default: break;
    }
#undef M5_RGU
}

template <int TYPE>
static void run_group_down(const uint8_t* W, uint64_t row_bytes, int nb, int r_begin,
                           int r_end, int mt, const int* jobs, const float* eup_batch,
                           const int16_t* const* qx_all, const float* const* sx_all,
                           bool use_vnni, int64_t N, const float* wts, float* edown_batch,
                           int64_t K) {
#define M5_RGD(Km)                                                                             \
    do {                                                                                       \
        if (use_vnni)                                                       \
            run_rows_down_vnni<TYPE, Km>(W, row_bytes, nb, r_begin, r_end, jobs, qx_all,       \
                                         sx_all, N, wts, edown_batch, K);                      \
        else                                                                                   \
            run_rows_down<TYPE, Km>(W, row_bytes, nb, r_begin, r_end, jobs, eup_batch, N, wts, \
                                    edown_batch, K);                                           \
    } while (0)
    switch (mt) {
        case 1: M5_RGD(1); break;
        case 2: M5_RGD(2); break;
        case 3: M5_RGD(3); break;
        case 4: M5_RGD(4); break;
        case 5: M5_RGD(5); break;
        case 6: M5_RGD(6); break;
        case 7: M5_RGD(7); break;
        case 8: M5_RGD(8); break;
        default: break;
    }
#undef M5_RGD
}

// ---------------------------------------------------------------------------
// Single-matrix matvec (all rows), MT = 1.
// ---------------------------------------------------------------------------
template <int TYPE>
static void matvec_type(const uint8_t* W, uint64_t row_bytes, int64_t K, int64_t N,
                        const float* x, float* y, float alpha, bool act, int nt) {
    const int nb = int(K / 256);
    const float* xs[1] = {x};
    if (nt <= 1 || N < 64) {
        for (int64_t r = 0; r < N; ++r) {
            float out[1];
            dot_row_fp32<TYPE, 1>(W + uint64_t(r) * row_bytes, nb, xs, out);
            y[r] = alpha * (act ? clamp_relu2_s(out[0]) : out[0]);
        }
        return;
    }
#pragma omp parallel num_threads(nt)
    {
        const int tid = omp_get_thread_num();
        const int nthr = omp_get_num_threads();
        const int64_t r0 = N * tid / nthr;
        const int64_t r1 = N * (tid + 1) / nthr;
        for (int64_t r = r0; r < r1; ++r) {
            float out[1];
            dot_row_fp32<TYPE, 1>(W + uint64_t(r) * row_bytes, nb, xs, out);
            y[r] = alpha * (act ? clamp_relu2_s(out[0]) : out[0]);
        }
    }
}

template <int TYPE>
M5_TARGET_VNNI static void matvec_vnni_type(const uint8_t* W, uint64_t row_bytes, int64_t K,
                                            int64_t N, const float* x, float* y, float alpha,
                                            bool act, int nt, int16_t* qbuf, float* sxbuf) {
    const int nb = int(K / 256);
    quantize_x_blocks<false>(x, nb, qbuf, sxbuf);
    const int16_t* qx[1] = {qbuf};
    const float* sx[1] = {sxbuf};
    if (nt <= 1 || N < 64) {
        for (int64_t r = 0; r < N; ++r) {
            float out[1];
            dot_row_vnni<TYPE, 1>(W + uint64_t(r) * row_bytes, nb, qx, sx, out);
            y[r] = alpha * (act ? clamp_relu2_s(out[0]) : out[0]);
        }
        return;
    }
#pragma omp parallel num_threads(nt)
    {
        const int tid = omp_get_thread_num();
        const int nthr = omp_get_num_threads();
        const int64_t r0 = N * tid / nthr;
        const int64_t r1 = N * (tid + 1) / nthr;
        if constexpr (TYPE == T_IQ3_S || TYPE == T_IQ3_XXS) {
            int64_t r = r0;
            if (cpu_tile_enabled()) {
                for (; r + 2 <= r1; r += 2) {
                    float o[2][1];
                    up_tile_iq3x_vnni<TYPE, 1, 2>(W + uint64_t(r) * row_bytes, row_bytes,
                                                  nb, qx, sx, o);
                    y[r] = alpha * (act ? clamp_relu2_s(o[0][0]) : o[0][0]);
                    y[r + 1] = alpha * (act ? clamp_relu2_s(o[1][0]) : o[1][0]);
                }
            }
            for (; r < r1; ++r) {
                float out[1];
                dot_row_vnni<TYPE, 1>(W + uint64_t(r) * row_bytes, nb, qx, sx, out);
                y[r] = alpha * (act ? clamp_relu2_s(out[0]) : out[0]);
            }
        } else {
            for (int64_t r = r0; r < r1; ++r) {
                float out[1];
                dot_row_vnni<TYPE, 1>(W + uint64_t(r) * row_bytes, nb, qx, sx, out);
                y[r] = alpha * (act ? clamp_relu2_s(out[0]) : out[0]);
            }
        }
    }
}

// Group jobs (indices 0..njobs-1) by equal weight pointer, preserving first
// occurrence order and ascending job order within each group.
constexpr int kMaxJobsChunk = 256;

struct Groups {
    int ng = 0;
    int gstart[kMaxJobsChunk + 1];
    int jobs[kMaxJobsChunk];
};

static void build_groups(const uint8_t* const* ptrs, int njobs, Groups& G) {
    int gid[kMaxJobsChunk];
    const uint8_t* gptr[kMaxJobsChunk];
    int ng = 0;
    for (int j = 0; j < njobs; ++j) {
        int g = -1;
        for (int k = 0; k < ng; ++k)
            if (gptr[k] == ptrs[j]) {
                g = k;
                break;
            }
        if (g < 0) {
            g = ng;
            gptr[ng++] = ptrs[j];
        }
        gid[j] = g;
    }
    G.ng = ng;
    for (int g = 0; g <= ng; ++g) G.gstart[g] = 0;
    for (int j = 0; j < njobs; ++j) G.gstart[gid[j] + 1]++;
    for (int g = 0; g < ng; ++g) G.gstart[g + 1] += G.gstart[g];
    int cur[kMaxJobsChunk];
    for (int g = 0; g < ng; ++g) cur[g] = G.gstart[g];
    for (int j = 0; j < njobs; ++j) G.jobs[cur[gid[j]]++] = j;
}

struct LayerContext {
    int64_t K = 0, N = 0;
    uint64_t up_row_bytes = 0, down_row_bytes = 0;
    int M = 0, njobs = 0;
    const uint8_t* const* up_ptrs = nullptr;
    const uint8_t* const* down_ptrs = nullptr;
    const uint8_t* const* down_packed_ptrs = nullptr;
    const uint8_t* const* up_packed_ptrs = nullptr;
    uint16_t* pack_active = nullptr;
    int* pack_lane_off = nullptr;
    const float* const* xs = nullptr;
    const float* wts = nullptr;
    const int* job_tok = nullptr;
    float* acc_flat = nullptr;
    float* eup_batch = nullptr;
    float* edown_batch = nullptr;
    bool use_vnni_u = false, use_vnni_d = false;
    Groups gu, gd;
    const int16_t* qp_u[kMaxJobsChunk];
    const int16_t* qp_d[kMaxJobsChunk];
    const float* sp_u[kMaxJobsChunk];
    const float* sp_d[kMaxJobsChunk];
    SpinBarrier bar;
};

template <int UT, int DT>
static void layer_body(LayerContext& c, int tid, int nthr) {
    const int nbu = int(c.K / 256);
    const int nbd = int(c.N / 256);
    const int njobs = c.njobs;
    if (c.use_vnni_u) {
        const int total = njobs * nbu;
        for (int idx = tid; idx < total; idx += nthr) {
            const int j = idx / nbu;
            const int b = idx - j * nbu;
            int16_t* qd = const_cast<int16_t*>(c.qp_u[j]) + int64_t(b) * 256;
            float* sd = const_cast<float*>(c.sp_u[j]) + b;
            quantize_block<false>(c.xs[j] + int64_t(b) * 256, qd, sd);
        }
        c.bar.wait(nthr);
    }
    // Up phase: equal row slice of every expert group per thread.
    for (int g = 0; g < c.gu.ng; ++g) {
        const int r0 = int(c.N * tid / nthr);
        const int r1 = int(c.N * (tid + 1) / nthr);
        if (r0 >= r1) continue;
        const int js = c.gu.gstart[g];
        const int je = c.gu.gstart[g + 1];
        const int mt = je - js;
        const bool up_pack_ok =
            c.up_packed_ptrs && c.use_vnni_u && (UT == T_IQ3_S || UT == T_IQ3_XXS) &&
            mt >= 1 && mt <= kMaxGroupMT && c.up_packed_ptrs[c.gu.jobs[js]] != nullptr;
        if (up_pack_ok) {
            const uint8_t* pk = c.up_packed_ptrs[c.gu.jobs[js]];
            bool same = true;
            for (int p = js + 1; p < je; ++p)
                if (c.up_packed_ptrs[c.gu.jobs[p]] != pk) same = false;
            if (same) {
                run_group_up_packed<UT>(pk, uint64_t(nbu) * kHostUpChunkBytes, nbu, r0, r1,
                                        mt, &c.gu.jobs[js], c.qp_u, c.sp_u, c.eup_batch,
                                        c.N);
                continue;
            }
        }
        if (mt > kMaxGroupMT) {
            for (int p = js; p < je; ++p) {
                const int one[1] = {c.gu.jobs[p]};
                run_group_up<UT>(c.up_ptrs[c.gu.jobs[p]], c.up_row_bytes, nbu, r0, r1, 1, one,
                                 c.xs, c.qp_u, c.sp_u, c.use_vnni_u, c.eup_batch, c.N);
            }
        } else if (mt > 0) {
            run_group_up<UT>(c.up_ptrs[c.gu.jobs[js]], c.up_row_bytes, nbu, r0, r1, mt,
                             &c.gu.jobs[js], c.xs, c.qp_u, c.sp_u, c.use_vnni_u,
                             c.eup_batch, c.N);
        }
    }
    c.bar.wait(nthr);
    if (c.use_vnni_d) {
        const int total = njobs * nbd;
        for (int idx = tid; idx < total; idx += nthr) {
            const int j = idx / nbd;
            const int b = idx - j * nbd;
            int16_t* qd = const_cast<int16_t*>(c.qp_d[j]) + int64_t(b) * 256;
            float* sd = const_cast<float*>(c.sp_d[j]) + b;
            quantize_block<false>(c.eup_batch + int64_t(j) * c.N + int64_t(b) * 256, qd, sd);
        }
        c.bar.wait(nthr);
    }
    // Build union active-column lists for groups served by the repacked down sidecar.
    if (c.use_vnni_d && c.down_packed_ptrs && c.pack_active && c.pack_lane_off &&
        (DT == T_IQ3_S || DT == T_IQ3_XXS || DT == T_IQ2_S || DT == T_IQ2_XS ||
         DT == T_IQ2_XXS)) {
        for (int g = tid; g < c.gd.ng; g += nthr) {
            const int js = c.gd.gstart[g];
            const int je = c.gd.gstart[g + 1];
            const int mt = je - js;
            if (mt < 1 || mt > 4) continue;
            const uint8_t* pk = c.down_packed_ptrs[c.gd.jobs[js]];
            if (!pk) continue;
            bool same = true;
            for (int p = js + 1; p < je; ++p)
                if (c.down_packed_ptrs[c.gd.jobs[p]] != pk) same = false;
            if (!same) continue;
            const int16_t* qp[4] = {nullptr, nullptr, nullptr, nullptr};
            for (int q = 0; q < mt; ++q) qp[q] = c.qp_d[c.gd.jobs[js + q]];
            build_active_lists_mt(mt, nbd, c.N, qp,
                                  c.pack_active + size_t(g) * size_t(nbd) * 256,
                                  c.pack_lane_off + size_t(g) * size_t(nbd) * 17);
        }
        c.bar.wait(nthr);
    }
    // Down phase.
    for (int g = 0; g < c.gd.ng; ++g) {
        const int js = c.gd.gstart[g];
        const int je = c.gd.gstart[g + 1];
        const int mt = je - js;
        if (mt >= 1 && mt <= 4 && c.use_vnni_d && c.down_packed_ptrs && c.pack_active &&
            c.pack_lane_off &&
            (DT == T_IQ3_S || DT == T_IQ3_XXS || DT == T_IQ2_S || DT == T_IQ2_XS ||
             DT == T_IQ2_XXS)) {
            const uint8_t* pk = c.down_packed_ptrs[c.gd.jobs[js]];
            bool same = pk != nullptr;
            for (int p = js + 1; p < je && same; ++p)
                if (c.down_packed_ptrs[c.gd.jobs[p]] != pk) same = false;
            if (same) {
                const int nchunks = int(c.K / 32);
                const int ch0 = nchunks * tid / nthr;
                const int ch1 = nchunks * (tid + 1) / nthr;
                if (ch0 < ch1) {
                    static thread_local std::vector<float> tmp;
                    if (tmp.size() < size_t(mt) * size_t(c.K))
                        tmp.resize(size_t(mt) * size_t(c.K));
                    const int16_t* qp[4] = {nullptr, nullptr, nullptr, nullptr};
                    const float* sp[4] = {nullptr, nullptr, nullptr, nullptr};
                    float* yp[4] = {nullptr, nullptr, nullptr, nullptr};
                    for (int q = 0; q < mt; ++q) {
                        const int job = c.gd.jobs[js + q];
                        qp[q] = c.qp_d[job];
                        sp[q] = c.sp_d[job];
                        yp[q] = tmp.data() + size_t(q) * size_t(c.K);
                    }
                    const uint16_t* act = c.pack_active + size_t(g) * size_t(nbd) * 256;
                    const int* loff = c.pack_lane_off + size_t(g) * size_t(nbd) * 17;
                    packed_down_integrated_group<DT>(mt, pk, c.K, c.N, qp, sp, act, loff, yp,
                                                     ch0, ch1);
                    for (int q = 0; q < mt; ++q) {
                        const int job = c.gd.jobs[js + q];
                        const float wv = c.wts[job];
                        float* dst = c.edown_batch + int64_t(job) * c.K;
                        const float* src = tmp.data() + size_t(q) * size_t(c.K);
                        for (int r = ch0 * 32; r < ch1 * 32; ++r) dst[r] = wv * src[r];
                    }
                }
                continue;
            }
        }
        const int r0 = int(c.K * tid / nthr);
        const int r1 = int(c.K * (tid + 1) / nthr);
        if (r0 >= r1) continue;
        if (mt > kMaxGroupMT) {
            for (int p = js; p < je; ++p) {
                const int one[1] = {c.gd.jobs[p]};
                run_group_down<DT>(c.down_ptrs[c.gd.jobs[p]], c.down_row_bytes, nbd, r0, r1, 1,
                                   one, c.eup_batch, c.qp_d, c.sp_d, c.use_vnni_d, c.N, c.wts,
                                   c.edown_batch, c.K);
            }
        } else if (mt > 0) {
            run_group_down<DT>(c.down_ptrs[c.gd.jobs[js]], c.down_row_bytes, nbd, r0, r1, mt,
                               &c.gd.jobs[js], c.eup_batch, c.qp_d, c.sp_d, c.use_vnni_d,
                               c.N, c.wts, c.edown_batch, c.K);
        }
    }
    c.bar.wait(nthr);
    // Deterministic per-token accumulate in ascending job order.
    {
        const int64_t out_total = int64_t(c.M) * c.K;
        const int64_t o0 = out_total * tid / nthr;
        const int64_t o1 = out_total * (tid + 1) / nthr;
        for (int64_t idx = o0; idx < o1; ++idx) {
            const int t = int(idx / c.K);
            const int64_t r = idx - int64_t(t) * c.K;
            float s = c.acc_flat[idx];
            for (int j = 0; j < njobs; ++j)
                if (c.job_tok[j] == t) s += c.edown_batch[int64_t(j) * c.K + r];
            c.acc_flat[idx] = s;
        }
    }
}

template <int UT, int DT>
static void layer_pool_task(void* raw, int tid, int nthr) {
    LayerContext* c = static_cast<LayerContext*>(raw);
    layer_body<UT, DT>(*c, tid, nthr);
}

template <int UT, int DT>
static void layer_impl(LayerContext& c, int nt) {
    if (nt <= 1) {
        layer_body<UT, DT>(c, 0, 1);
        return;
    }
    if (dispatch_pool(nt, &layer_pool_task<UT, DT>, &c)) return;
#pragma omp parallel num_threads(nt)
    {
        const int tid = omp_get_thread_num();
        const int nthr = omp_get_num_threads();
        layer_body<UT, DT>(c, tid, nthr);
    }
}

template <int UT>
static void layer_dispatch_down(uint32_t down_type, LayerContext& c, int nt) {
    if (down_type == T_IQ3_S)
        layer_impl<UT, T_IQ3_S>(c, nt);
    else if (down_type == T_IQ3_XXS)
        layer_impl<UT, T_IQ3_XXS>(c, nt);
    else if (down_type == T_IQ2_XXS)
        layer_impl<UT, T_IQ2_XXS>(c, nt);
    else if (down_type == T_IQ2_XS)
        layer_impl<UT, T_IQ2_XS>(c, nt);
    else
        layer_impl<UT, T_IQ2_S>(c, nt);
}

// Single-expert forward, templated on up/down types.
template <int UT, int DT>
static void expert_forward_impl(const uint8_t* up_w, uint64_t up_row_bytes,
                                const uint8_t* down_w, uint64_t down_row_bytes, int64_t K,
                                int64_t N, const float* x, float* eup, float* edown,
                                float* acc, float w, int nt) {
    const int nbu = int(K / 256);
    const int nbd = int(N / 256);
    const bool use_vnni_u = vnni_available();
    const bool use_vnni_d = vnni_available();
    QScratch& S = thread_scratch();
    const int16_t* qp_u[1] = {S.qu.ptr};
    const float* sp_u[1] = {S.su.ptr};
    const int16_t* qp_d[1] = {S.qd.ptr};
    const float* sp_d[1] = {S.sd.ptr};
    if (use_vnni_u) {
        S.qu.ensure(size_t(K));
        S.su.ensure(size_t(nbu));
        qp_u[0] = S.qu.ptr;
        sp_u[0] = S.su.ptr;
    }
    if (use_vnni_d) {
        S.qd.ensure(size_t(N));
        S.sd.ensure(size_t(nbd));
        qp_d[0] = S.qd.ptr;
        sp_d[0] = S.sd.ptr;
    }
    const float* xp[1] = {x};
    const float* ep[1] = {eup};
#pragma omp parallel num_threads(nt)
    {
        const int tid = omp_get_thread_num();
        const int nthr = omp_get_num_threads();
        if (use_vnni_u) {
            for (int b = tid; b < nbu; b += nthr)
                quantize_block<false>(x + int64_t(b) * 256,
                                      const_cast<int16_t*>(qp_u[0]) + int64_t(b) * 256,
                                      const_cast<float*>(sp_u[0]) + b);
#pragma omp barrier
        }
        {
            const int64_t r0 = N * tid / nthr;
            const int64_t r1 = N * (tid + 1) / nthr;
            int64_t r = r0;
            for (; r + 16 <= r1; r += 16) {
                alignas(64) float buf[16];
                for (int i = 0; i < 16; ++i) {
                    float out[1];
                    if (use_vnni_u)
                        dot_row_vnni<UT, 1>(up_w + uint64_t(r + i) * up_row_bytes, nbu,
                                            qp_u, sp_u, out);
                    else
                        dot_row_fp32<UT, 1>(up_w + uint64_t(r + i) * up_row_bytes, nbu, xp,
                                            out);
                    buf[i] = out[0];
                }
                _mm512_storeu_ps(eup + r, clamp_relu2_vec(_mm512_load_ps(buf)));
            }
            for (; r < r1; ++r) {
                float out[1];
                if (use_vnni_u)
                    dot_row_vnni<UT, 1>(up_w + uint64_t(r) * up_row_bytes, nbu, qp_u, sp_u,
                                        out);
                else
                    dot_row_fp32<UT, 1>(up_w + uint64_t(r) * up_row_bytes, nbu, xp, out);
                eup[r] = clamp_relu2_s(out[0]);
            }
        }
#pragma omp barrier
        if (use_vnni_d) {
            for (int b = tid; b < nbd; b += nthr)
                quantize_block<false>(eup + int64_t(b) * 256,
                                      const_cast<int16_t*>(qp_d[0]) + int64_t(b) * 256,
                                      const_cast<float*>(sp_d[0]) + b);
#pragma omp barrier
        }
        {
            const int64_t r0 = K * tid / nthr;
            const int64_t r1 = K * (tid + 1) / nthr;
            if (use_vnni_d) {
                for (int64_t r = r0; r < r1; ++r) {
                    float out[1];
                    dot_row_vnni<DT, 1>(down_w + uint64_t(r) * down_row_bytes, nbd, qp_d,
                                        sp_d, out);
                    edown[r] = out[0];
                }
            } else {
                for (int64_t r = r0; r < r1; ++r) {
                    float out[1];
                    dot_row_fp32<DT, 1>(down_w + uint64_t(r) * down_row_bytes, nbd, ep, out);
                    edown[r] = out[0];
                }
            }
        }
#pragma omp barrier
        {
            const int64_t r0 = K * tid / nthr;
            const int64_t r1 = K * (tid + 1) / nthr;
            for (int64_t r = r0; r < r1; ++r) acc[r] += w * edown[r];
        }
    }
}

// Portable scalar fallbacks ------------------------------------------------
bool vbmi_available() {
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512dq") &&
           __builtin_cpu_supports("avx512vbmi");
}

void matvec_scalar_fallback(uint32_t type, const uint8_t* W, int64_t K, int64_t N,
                            const float* x, float* y, float alpha, bool act) {
    std::vector<float> tmp(static_cast<size_t>(N));
    matvec_ref(type, W, K, N, x, tmp.data(), 1.f, 0.f);
    for (int64_t r = 0; r < N; ++r)
        y[r] = alpha * (act ? clamp_relu2_s(tmp[size_t(r)]) : tmp[size_t(r)]);
}

}  // namespace

bool host_avx512_available() { return vbmi_available(); }

void host_matvec_avx512(uint32_t type, const uint8_t* W, uint64_t row_bytes, int64_t K,
                        int64_t N, const float* x, float* y, float alpha, bool act) {
    const bool supported = (type == T_IQ3_S || type == T_IQ3_XXS || type == T_IQ2_XXS ||
                            type == T_IQ2_XS || type == T_IQ2_S);
    if (!vbmi_available() || !supported || (K % 256) != 0) {
        matvec_scalar_fallback(type, W, K, N, x, y, alpha, act);
        return;
    }
    const int nt = default_cpu_threads();
    if (vnni_available()) {
        const int nb = int(K / 256);
        QScratch& S = thread_scratch();
        S.qu.ensure(size_t(K));
        S.su.ensure(size_t(nb));
        switch (type) {
            case T_IQ3_S:
                matvec_vnni_type<T_IQ3_S>(W, row_bytes, K, N, x, y, alpha, act, nt, S.qu.ptr,
                                          S.su.ptr);
                break;
            case T_IQ3_XXS:
                matvec_vnni_type<T_IQ3_XXS>(W, row_bytes, K, N, x, y, alpha, act, nt, S.qu.ptr,
                                            S.su.ptr);
                break;
            case T_IQ2_XXS:
                matvec_vnni_type<T_IQ2_XXS>(W, row_bytes, K, N, x, y, alpha, act, nt, S.qu.ptr,
                                            S.su.ptr);
                break;
            case T_IQ2_XS:
                matvec_vnni_type<T_IQ2_XS>(W, row_bytes, K, N, x, y, alpha, act, nt, S.qu.ptr,
                                           S.su.ptr);
                break;
            case T_IQ2_S:
                matvec_vnni_type<T_IQ2_S>(W, row_bytes, K, N, x, y, alpha, act, nt, S.qu.ptr,
                                          S.su.ptr);
                break;
            default:
                break;
        }
        return;
    }
    switch (type) {
        case T_IQ3_S: matvec_type<T_IQ3_S>(W, row_bytes, K, N, x, y, alpha, act, nt); break;
        case T_IQ3_XXS: matvec_type<T_IQ3_XXS>(W, row_bytes, K, N, x, y, alpha, act, nt); break;
        case T_IQ2_XXS: matvec_type<T_IQ2_XXS>(W, row_bytes, K, N, x, y, alpha, act, nt); break;
        case T_IQ2_XS: matvec_type<T_IQ2_XS>(W, row_bytes, K, N, x, y, alpha, act, nt); break;
        default: matvec_type<T_IQ2_S>(W, row_bytes, K, N, x, y, alpha, act, nt); break;
    }
}

void host_expert_forward(uint32_t up_type, const uint8_t* up_w, uint64_t up_row_bytes,
                         uint32_t down_type, const uint8_t* down_w, uint64_t down_row_bytes,
                         int64_t K, int64_t N, const float* x, float* eup, float* edown,
                         float* acc, float w, int nthreads) {
    const int nt = nthreads > 0 ? nthreads : default_cpu_threads();
    const bool supported = (up_type == T_IQ3_S || up_type == T_IQ3_XXS ||
                            up_type == T_IQ2_XXS || up_type == T_IQ2_XS ||
                            up_type == T_IQ2_S) &&
                           (down_type == T_IQ3_S || down_type == T_IQ3_XXS ||
                            down_type == T_IQ2_XXS || down_type == T_IQ2_XS ||
                            down_type == T_IQ2_S);
    if (!vbmi_available() || !supported || (K % 256) != 0 || (N % 256) != 0) {
        matvec_scalar_fallback(up_type, up_w, K, N, x, eup, 1.f, true);
        matvec_scalar_fallback(down_type, down_w, N, K, eup, edown, 1.f, false);
#pragma omp parallel for num_threads(nt) schedule(static)
        for (int64_t i = 0; i < K; ++i) acc[i] += w * edown[i];
        return;
    }
#define M5_DISPATCH_FWD(UT, DT)                                                    \
    expert_forward_impl<UT, DT>(up_w, up_row_bytes, down_w, down_row_bytes, K, N,  \
                                x, eup, edown, acc, w, nt)
    if (up_type == T_IQ3_S) {
        if (down_type == T_IQ3_S) M5_DISPATCH_FWD(T_IQ3_S, T_IQ3_S);
        else if (down_type == T_IQ3_XXS) M5_DISPATCH_FWD(T_IQ3_S, T_IQ3_XXS);
        else if (down_type == T_IQ2_XXS) M5_DISPATCH_FWD(T_IQ3_S, T_IQ2_XXS);
        else if (down_type == T_IQ2_XS) M5_DISPATCH_FWD(T_IQ3_S, T_IQ2_XS);
        else M5_DISPATCH_FWD(T_IQ3_S, T_IQ2_S);
    } else if (up_type == T_IQ3_XXS) {
        if (down_type == T_IQ3_S) M5_DISPATCH_FWD(T_IQ3_XXS, T_IQ3_S);
        else if (down_type == T_IQ3_XXS) M5_DISPATCH_FWD(T_IQ3_XXS, T_IQ3_XXS);
        else if (down_type == T_IQ2_XXS) M5_DISPATCH_FWD(T_IQ3_XXS, T_IQ2_XXS);
        else if (down_type == T_IQ2_XS) M5_DISPATCH_FWD(T_IQ3_XXS, T_IQ2_XS);
        else M5_DISPATCH_FWD(T_IQ3_XXS, T_IQ2_S);
    } else if (up_type == T_IQ2_XXS) {
        if (down_type == T_IQ3_S) M5_DISPATCH_FWD(T_IQ2_XXS, T_IQ3_S);
        else if (down_type == T_IQ3_XXS) M5_DISPATCH_FWD(T_IQ2_XXS, T_IQ3_XXS);
        else if (down_type == T_IQ2_XXS) M5_DISPATCH_FWD(T_IQ2_XXS, T_IQ2_XXS);
        else if (down_type == T_IQ2_XS) M5_DISPATCH_FWD(T_IQ2_XXS, T_IQ2_XS);
        else M5_DISPATCH_FWD(T_IQ2_XXS, T_IQ2_S);
    } else if (up_type == T_IQ2_XS) {
        if (down_type == T_IQ3_S) M5_DISPATCH_FWD(T_IQ2_XS, T_IQ3_S);
        else if (down_type == T_IQ3_XXS) M5_DISPATCH_FWD(T_IQ2_XS, T_IQ3_XXS);
        else if (down_type == T_IQ2_XXS) M5_DISPATCH_FWD(T_IQ2_XS, T_IQ2_XXS);
        else if (down_type == T_IQ2_XS) M5_DISPATCH_FWD(T_IQ2_XS, T_IQ2_XS);
        else M5_DISPATCH_FWD(T_IQ2_XS, T_IQ2_S);
    } else {
        if (down_type == T_IQ3_S) M5_DISPATCH_FWD(T_IQ2_S, T_IQ3_S);
        else if (down_type == T_IQ3_XXS) M5_DISPATCH_FWD(T_IQ2_S, T_IQ3_XXS);
        else if (down_type == T_IQ2_XXS) M5_DISPATCH_FWD(T_IQ2_S, T_IQ2_XXS);
        else if (down_type == T_IQ2_XS) M5_DISPATCH_FWD(T_IQ2_S, T_IQ2_XS);
        else M5_DISPATCH_FWD(T_IQ2_S, T_IQ2_S);
    }
#undef M5_DISPATCH_FWD
}

static void host_experts_layer_impl(uint32_t up_type, uint64_t up_row_bytes,
                                    uint32_t down_type, uint64_t down_row_bytes, int64_t K,
                                    int64_t N, int M, int njobs, const uint8_t* const* up_ptrs,
                                    const uint8_t* const* down_ptrs, const float* const* xs,
                                    const float* wts, const int* job_tok, float* acc_flat,
                                    float* eup_batch, float* edown_batch, int nthreads,
                                    const uint8_t* const* down_packed_ptrs,
                                    const uint8_t* const* up_packed_ptrs = nullptr) {
    if (njobs <= 0) return;
    const bool ok = (up_type == T_IQ3_S || up_type == T_IQ3_XXS || up_type == T_IQ2_XXS ||
                     up_type == T_IQ2_XS || up_type == T_IQ2_S) &&
                    (down_type == T_IQ3_S || down_type == T_IQ3_XXS ||
                     down_type == T_IQ2_XXS || down_type == T_IQ2_XS ||
                     down_type == T_IQ2_S) &&
                    (K % 256) == 0 && (N % 256) == 0;
    if (!vbmi_available() || !ok) {
        // Portable fallback: per-job reference matvec (same accumulation order).
        for (int j = 0; j < njobs; ++j) {
            matvec_scalar_fallback(up_type, up_ptrs[j], K, N, xs[j],
                                   eup_batch + int64_t(j) * N, 1.f, true);
            matvec_scalar_fallback(down_type, down_ptrs[j], N, K,
                                   eup_batch + int64_t(j) * N, edown_batch + int64_t(j) * K,
                                   1.f, false);
            float* dst = acc_flat + int64_t(job_tok[j]) * K;
            const float* src = edown_batch + int64_t(j) * K;
            for (int64_t r = 0; r < K; ++r) dst[r] += wts[j] * src[r];
        }
        (void)M;
        (void)up_row_bytes;
        (void)down_row_bytes;
        return;
    }
    const int nt = nthreads > 0 ? nthreads : default_cpu_threads();
    const bool use_vnni = vnni_available();
    const int nbu = int(K / 256);
    const int nbd = int(N / 256);
    QScratch& S = thread_scratch();
    static thread_local std::vector<uint16_t> pack_active_tls;
    static thread_local std::vector<int> pack_lane_off_tls;
    const bool down_repack_type = (down_type == T_IQ3_S || down_type == T_IQ3_XXS ||
                                   down_type == T_IQ2_S || down_type == T_IQ2_XS ||
                                   down_type == T_IQ2_XXS);
    for (int j0 = 0; j0 < njobs; j0 += kMaxJobsChunk) {
        const int nj = std::min(kMaxJobsChunk, njobs - j0);
        LayerContext c;
        c.K = K;
        c.N = N;
        c.up_row_bytes = up_row_bytes;
        c.down_row_bytes = down_row_bytes;
        c.M = M;
        c.njobs = nj;
        c.up_ptrs = up_ptrs + j0;
        c.down_ptrs = down_ptrs + j0;
        c.xs = xs + j0;
        c.wts = wts + j0;
        c.job_tok = job_tok + j0;
        c.acc_flat = acc_flat;
        c.eup_batch = eup_batch;
        c.edown_batch = edown_batch;
        c.use_vnni_u = use_vnni;
        c.use_vnni_d = use_vnni;
        if (use_vnni) {
            S.qu.ensure(size_t(nj) * size_t(K));
            S.su.ensure(size_t(nj) * size_t(nbu));
            S.qd.ensure(size_t(nj) * size_t(N));
            S.sd.ensure(size_t(nj) * size_t(nbd));
            for (int j = 0; j < nj; ++j) {
                c.qp_u[j] = S.qu.ptr + int64_t(j) * K;
                c.sp_u[j] = S.su.ptr + int64_t(j) * nbu;
                c.qp_d[j] = S.qd.ptr + int64_t(j) * N;
                c.sp_d[j] = S.sd.ptr + int64_t(j) * nbd;
            }
        } else {
            for (int j = 0; j < nj; ++j) {
                c.qp_u[j] = nullptr;
                c.sp_u[j] = nullptr;
                c.qp_d[j] = nullptr;
                c.sp_d[j] = nullptr;
            }
        }
        build_groups(c.up_ptrs, nj, c.gu);
        build_groups(c.down_ptrs, nj, c.gd);
        if (down_packed_ptrs && use_vnni && down_repack_type) {
            c.down_packed_ptrs = down_packed_ptrs + j0;
            const size_t act_n = size_t(c.gd.ng) * size_t(nbd) * 256;
            const size_t off_n = size_t(c.gd.ng) * size_t(nbd) * 17;
            if (pack_active_tls.size() < act_n) pack_active_tls.resize(act_n);
            if (pack_lane_off_tls.size() < off_n) pack_lane_off_tls.resize(off_n);
            c.pack_active = pack_active_tls.data();
            c.pack_lane_off = pack_lane_off_tls.data();
        } else {
            c.down_packed_ptrs = nullptr;
            c.pack_active = nullptr;
            c.pack_lane_off = nullptr;
        }
        c.up_packed_ptrs = up_packed_ptrs ? up_packed_ptrs + j0 : nullptr;
        if (up_type == T_IQ3_S)
            layer_dispatch_down<T_IQ3_S>(down_type, c, nt);
        else if (up_type == T_IQ3_XXS)
            layer_dispatch_down<T_IQ3_XXS>(down_type, c, nt);
        else if (up_type == T_IQ2_XXS)
            layer_dispatch_down<T_IQ2_XXS>(down_type, c, nt);
        else if (up_type == T_IQ2_XS)
            layer_dispatch_down<T_IQ2_XS>(down_type, c, nt);
        else
            layer_dispatch_down<T_IQ2_S>(down_type, c, nt);
    }
}


void host_experts_layer(uint32_t up_type, uint64_t up_row_bytes, uint32_t down_type,
                        uint64_t down_row_bytes, int64_t K, int64_t N, int M, int njobs,
                        const uint8_t* const* up_ptrs, const uint8_t* const* down_ptrs,
                        const float* const* xs, const float* wts, const int* job_tok,
                        float* acc_flat, float* eup_batch, float* edown_batch,
                        int nthreads) {
    host_experts_layer_impl(up_type, up_row_bytes, down_type, down_row_bytes, K, N, M, njobs,
                            up_ptrs, down_ptrs, xs, wts, job_tok, acc_flat, eup_batch,
                            edown_batch, nthreads, nullptr, nullptr);
}

void host_experts_layer_down_repacked(
    uint32_t up_type, uint64_t up_row_bytes, uint32_t down_type, uint64_t down_row_bytes,
    int64_t K, int64_t N, int M, int njobs, const uint8_t* const* up_ptrs,
    const uint8_t* const* down_ptrs, const float* const* xs, const float* wts,
    const int* job_tok, const int* job_expert_ids, int layer_index,
    const HostDownSidecar* sidecar, float* acc_flat, float* eup_batch, float* edown_batch,
    int nthreads, const HostUpSidecar* up_sidecar) {
    if (njobs <= 0) return;
    if ((!sidecar && !up_sidecar) || !job_expert_ids) {
        host_experts_layer_impl(up_type, up_row_bytes, down_type, down_row_bytes, K, N, M, njobs,
                                up_ptrs, down_ptrs, xs, wts, job_tok, acc_flat, eup_batch,
                                edown_batch, nthreads, nullptr, nullptr);
        return;
    }
    static thread_local std::vector<const uint8_t*> packed_ptrs_tls;
    static thread_local std::vector<const uint8_t*> up_packed_tls;
    if (packed_ptrs_tls.size() < size_t(njobs)) packed_ptrs_tls.resize(size_t(njobs));
    if (up_packed_tls.size() < size_t(njobs)) up_packed_tls.resize(size_t(njobs));
    bool any_d = false, any_u = false;
    for (int j = 0; j < njobs; ++j) {
        const uint8_t* pk = sidecar
                                ? host_down_sidecar_lookup(sidecar, layer_index,
                                                           job_expert_ids[j], down_type, K, N)
                                : nullptr;
        packed_ptrs_tls[size_t(j)] = pk;
        any_d = any_d || (pk != nullptr);
        const uint8_t* upk = up_sidecar
                                 ? host_up_sidecar_lookup(up_sidecar, layer_index,
                                                          job_expert_ids[j], up_type, K, N)
                                 : nullptr;
        up_packed_tls[size_t(j)] = upk;
        any_u = any_u || (upk != nullptr);
    }
    host_experts_layer_impl(up_type, up_row_bytes, down_type, down_row_bytes, K, N, M, njobs,
                            up_ptrs, down_ptrs, xs, wts, job_tok, acc_flat, eup_batch, edown_batch,
                            nthreads, any_d ? packed_ptrs_tls.data() : nullptr,
                            any_u ? up_packed_tls.data() : nullptr);
}

// Batched single-expert compute: M tokens all hit the same expert weights.
// Weight decode is shared across tokens (MT=M grouping inside host_experts_layer).
void host_expert_batch(uint32_t up_type, const uint8_t* up_w, uint64_t up_row_bytes,
                       uint32_t down_type, const uint8_t* down_w, uint64_t down_row_bytes,
                       int64_t K, int64_t N, int M, const float* const* xs, const float* wts,
                       float* acc_flat, float* eup_scratch, float* edown_scratch,
                       int nthreads) {
    if (M <= 0) return;
    thread_local std::vector<float> eup_tls, edown_tls;
    if (!eup_scratch) {
        eup_tls.resize(size_t(M) * size_t(N));
        eup_scratch = eup_tls.data();
    }
    if (!edown_scratch) {
        edown_tls.resize(size_t(M) * size_t(K));
        edown_scratch = edown_tls.data();
    }
    std::vector<const uint8_t*> up_ptrs(static_cast<size_t>(M), up_w);
    std::vector<const uint8_t*> down_ptrs(static_cast<size_t>(M), down_w);
    std::vector<int> job_tok(static_cast<size_t>(M));
    for (int t = 0; t < M; ++t) job_tok[size_t(t)] = t;
    host_experts_layer(up_type, up_row_bytes, down_type, down_row_bytes, K, N, M, M,
                       up_ptrs.data(), down_ptrs.data(), xs, wts, job_tok.data(), acc_flat,
                       eup_scratch, edown_scratch, nthreads);
}


static void build_active_lists_mt(int mt, int nb, int64_t N,
                                  const int16_t* const* qxptrs, uint16_t* active,
                                  int* lane_off) {
    (void)N;
    const __m512i zero16 = _mm512_setzero_si512();
    for (int b = 0; b < nb; ++b) {
        uint32_t slab_or[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int t = 0; t < mt; ++t) {
            const int16_t* qb = qxptrs[t] + size_t(b) * 256;
            for (int s = 0; s < 8; ++s) {
                const __m512i v = _mm512_loadu_si512(
                    reinterpret_cast<const void*>(qb + s * 32));
                const __mmask32 nz = _mm512_cmpneq_epi16_mask(v, zero16);
                slab_or[s] |= uint32_t(nz);
            }
        }
        int pos = 0;
        uint16_t* list = active + size_t(b) * 256;
        int* loff = lane_off + size_t(b) * 17;
        for (int lane = 0; lane < 16; ++lane) {
            loff[lane] = pos;
            const int sh = 2 * lane;
            for (int s = 0; s < 8; ++s) {
                const uint32_t m = (slab_or[s] >> sh) & 3u;
                if (m & 1u) list[pos++] = uint16_t(s * 32 + sh);
                if (m & 2u) list[pos++] = uint16_t(s * 32 + sh + 1);
            }
        }
        loff[16] = pos;
    }
}
M5_TARGET_PACKED static inline void packed_accum_col(__m512i w16, int qxv, int32_t* p) {
    const __m256i lo16 = _mm512_castsi512_si256(w16);
    const __m256i hi16 = _mm512_extracti64x4_epi64(w16, 1);
    const __m512i qv = _mm512_set1_epi32(qxv);
    const __m512i p0 = _mm512_load_si512(reinterpret_cast<const void*>(p));
    const __m512i p1 = _mm512_load_si512(reinterpret_cast<const void*>(p + 16));
    const __m512i r0 =
        _mm512_add_epi32(p0, _mm512_mullo_epi32(_mm512_cvtepi16_epi32(lo16), qv));
    const __m512i r1 =
        _mm512_add_epi32(p1, _mm512_mullo_epi32(_mm512_cvtepi16_epi32(hi16), qv));
    _mm512_store_si512(reinterpret_cast<void*>(p), r0);
    _mm512_store_si512(reinterpret_cast<void*>(p + 16), r1);
}

template <uint32_t TYPE, int MT, int NC>
M5_TARGET_PACKED static void packed_down_group(const uint8_t* packed, int64_t K, int64_t N,
                                               int ch0, const int16_t* const* qx,
                                               const float* const* sx,
                                               const uint16_t* active_cols, const int* lane_off,
                                               float* const* ys, __m512i lut) {
    const int nb = int(N / 256);
    const size_t code_col_bytes = size_t(K / 2);
    const size_t codes_total = size_t(256) * code_col_bytes;
    const size_t block_bytes = size_t(138) * size_t(K);
    const int r0 = ch0 * 32;
    alignas(64) float racc[MT][16][NC][32];
    std::memset(racc, 0, sizeof(racc));
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bb = packed + size_t(b) * block_bytes;
        alignas(64) __m512 fac0[MT][NC], fac1[MT][NC];
        alignas(64) __m512i odd_a[NC][8], odd_b[NC][8];
        for (int ci = 0; ci < NC; ++ci) {
            const int rr = r0 + ci * 32;
            const uint8_t* dptr = bb + codes_total + size_t(8) * size_t(K) + size_t(rr) * 2;
            const __m512 d0 = _mm512_cvtph_ps(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dptr)));
            const __m512 d1 = _mm512_cvtph_ps(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dptr + 32)));
            const __m512i even_idx = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14,
                                                       16, 18, 20, 22, 24, 26, 28, 30);
            const __m512i odd_idx = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15,
                                                      17, 19, 21, 23, 25, 27, 29, 31);
            __m512 de = _mm512_permutex2var_ps(d0, even_idx, d1);
            __m512 do_ = _mm512_permutex2var_ps(d0, odd_idx, d1);
            if (TYPE == T_IQ3_XXS) {
                const __m512 c = _mm512_set1_ps(0.25f);
                de = _mm512_mul_ps(de, c);
                do_ = _mm512_mul_ps(do_, c);
            } else if (TYPE == T_IQ2_S || TYPE == T_IQ2_XS || TYPE == T_IQ2_XXS) {
                const __m512 c = _mm512_set1_ps(0.125f);
                de = _mm512_mul_ps(de, c);
                do_ = _mm512_mul_ps(do_, c);
            }
            for (int q = 0; q < MT; ++q) {
                const __m512 sv = _mm512_set1_ps(sx[q][b]);
                fac0[q][ci] = _mm512_mul_ps(de, sv);
                fac1[q][ci] = _mm512_mul_ps(do_, sv);
            }
            for (int t = 0; t < 8; ++t) {
                const uint8_t* op = bb + codes_total + size_t(t) * size_t(K) + rr;
                const __m256i sb =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(op));
                if (TYPE != T_IQ2_S && TYPE != T_IQ2_XS) {
                    odd_a[ci][t] = _mm512_cvtepu8_epi16(sb);
                } else {
                    const __m256i m0f = _mm256_set1_epi8(0x0f);
                    const __m256i lon = _mm256_and_si256(sb, m0f);
                    const __m256i hin =
                        _mm256_and_si256(_mm256_srli_epi16(sb, 4), m0f);
                    odd_a[ci][t] = packed_odd16(lon);
                    odd_b[ci][t] = packed_odd16(hin);
                }
            }
        }
        const uint16_t* blist = active_cols + size_t(b) * 256;
        const int* loff = lane_off + size_t(b) * 17;
        const int total = loff[16];
        constexpr int PF = 8;
        auto prefetch_idx = [&](int idx) {
            if (idx >= total) return;
            const int j = int(blist[idx]);
            const uint8_t* np =
                bb + size_t((j >> 5) * 32 + (j & 31)) * code_col_bytes +
                size_t(ch0) * 16;
            _mm_prefetch(reinterpret_cast<const char*>(np), _MM_HINT_T0);
            if (((reinterpret_cast<uintptr_t>(np) & 63u) + size_t(NC) * 16) > 64)
                _mm_prefetch(reinterpret_cast<const char*>(np + size_t(NC) * 16 - 1),
                             _MM_HINT_T0);
        };
        for (int i = 0; i < PF; ++i) prefetch_idx(i);
        for (int lane = 0; lane < 16; ++lane) {
            const int k0 = loff[lane];
            const int k1 = loff[lane + 1];
            if (k0 == k1) continue;
            __m512i alo[MT][NC], ahi[MT][NC];
            for (int q = 0; q < MT; ++q)
                for (int ci = 0; ci < NC; ++ci) {
                    alo[q][ci] = _mm512_setzero_si512();
                    ahi[q][ci] = _mm512_setzero_si512();
                }
            for (int k = k0; k < k1; ++k) {
                prefetch_idx(k + PF);
                const int jloc = int(blist[k]);
                const int tile = jloc >> 5;
                const int c = jloc & 31;
                const size_t col_index = size_t(tile * 32 + c);
                const uint8_t* cp =
                    bb + col_index * code_col_bytes + size_t(ch0) * 16;
                __m512i w[NC];
                for (int ci = 0; ci < NC; ++ci) {
                    __m512i odd16;
                    if (TYPE != T_IQ2_S && TYPE != T_IQ2_XS)
                        odd16 = odd_a[ci][tile];
                    else
                        odd16 = (c < 16) ? odd_a[ci][tile] : odd_b[ci][tile];
                    w[ci] = packed_decode_col(cp + ci * 16, lut, odd16);
                }
                const int jglobal = b * 256 + jloc;
                for (int q = 0; q < MT; ++q) {
                    const int qxv = int(qx[q][jglobal]);
                    if (qxv == 0) continue;
                    const uint32_t ux = uint32_t(uint16_t(qxv));
                    const __m512i ve = _mm512_set1_epi32(int(ux));
                    const __m512i vo = _mm512_set1_epi32(int(ux << 16));
                    for (int ci = 0; ci < NC; ++ci) {
                        alo[q][ci] = _mm512_dpwssd_epi32(alo[q][ci], w[ci], ve);
                        ahi[q][ci] = _mm512_dpwssd_epi32(ahi[q][ci], w[ci], vo);
                    }
                }
            }
            for (int q = 0; q < MT; ++q) {
                for (int ci = 0; ci < NC; ++ci) {
                    float* rp = &racc[q][lane][ci][0];
                    const __m512 plo = _mm512_cvtepi32_ps(alo[q][ci]);
                    const __m512 phi = _mm512_cvtepi32_ps(ahi[q][ci]);
                    __m512 rlo = _mm512_load_ps(rp);
                    __m512 rhi = _mm512_load_ps(rp + 16);
                    rlo = _mm512_fmadd_ps(plo, fac0[q][ci], rlo);
                    rhi = _mm512_fmadd_ps(phi, fac1[q][ci], rhi);
                    _mm512_store_ps(rp, rlo);
                    _mm512_store_ps(rp + 16, rhi);
                }
            }
        }
    }
    for (int q = 0; q < MT; ++q) {
        for (int ci = 0; ci < NC; ++ci) {
            for (int half = 0; half < 2; ++half) {
                for (int i = 0; i < 16; ++i) {
                    const int ri = half * 16 + i;
                    const __m512 v = _mm512_set_ps(
                        racc[q][15][ci][ri], racc[q][14][ci][ri], racc[q][13][ci][ri],
                        racc[q][12][ci][ri], racc[q][11][ci][ri], racc[q][10][ci][ri],
                        racc[q][9][ci][ri], racc[q][8][ci][ri], racc[q][7][ci][ri],
                        racc[q][6][ci][ri], racc[q][5][ci][ri], racc[q][4][ci][ri],
                        racc[q][3][ci][ri], racc[q][2][ci][ri], racc[q][1][ci][ri],
                        racc[q][0][ci][ri]);
                    ys[q][(ch0 + ci) * 32 + 2 * i + half] = _mm512_reduce_add_ps(v);
                }
            }
        }
    }
}

template <uint32_t TYPE, int MT>
M5_TARGET_PACKED static void packed_down_group_range(const uint8_t* packed, int64_t K, int64_t N,
                                                     const int16_t* const* qx,
                                                     const float* const* sx,
                                                     const uint16_t* active_cols,
                                                     const int* lane_off, float* const* ys,
                                                     int ch0, int ch1) {
    const __m512i lut = _mm512_load_si512(
        reinterpret_cast<const void*>((TYPE == T_IQ3_S) ? kDownLutIq3S
                                      : (TYPE == T_IQ3_XXS) ? kDownLutIq3XXS : kDownLutIq2S));
    int ch = ch0;
    while (ch < ch1) {
        const int rem = ch1 - ch;
        if (rem >= 3) {
            packed_down_group<TYPE, MT, 3>(packed, K, N, ch, qx, sx, active_cols, lane_off,
                                           ys, lut);
            ch += 3;
        } else if (rem == 2) {
            packed_down_group<TYPE, MT, 2>(packed, K, N, ch, qx, sx, active_cols, lane_off,
                                           ys, lut);
            ch += 2;
        } else {
            packed_down_group<TYPE, MT, 1>(packed, K, N, ch, qx, sx, active_cols, lane_off,
                                           ys, lut);
            ch += 1;
        }
    }
}

template <uint32_t TYPE>
static void packed_down_integrated_group(int mt, const uint8_t* packed, int64_t K, int64_t N,
                                         const int16_t* const* qx, const float* const* sx,
                                         const uint16_t* active_cols, const int* lane_off,
                                         float* const* ys, int ch0, int ch1) {
    switch (mt) {
        case 1:
            packed_down_group_range<TYPE, 1>(packed, K, N, qx, sx, active_cols, lane_off, ys,
                                             ch0, ch1);
            break;
        case 2:
            packed_down_group_range<TYPE, 2>(packed, K, N, qx, sx, active_cols, lane_off, ys,
                                             ch0, ch1);
            break;
        case 3:
            packed_down_group_range<TYPE, 3>(packed, K, N, qx, sx, active_cols, lane_off, ys,
                                             ch0, ch1);
            break;
        default:
            packed_down_group_range<TYPE, 4>(packed, K, N, qx, sx, active_cols, lane_off, ys,
                                             ch0, ch1);
            break;
    }
}

template <uint32_t TYPE, int MT>
M5_TARGET_PACKED static void packed_down_rows2(const uint8_t* packed, int64_t K, int64_t N,
                                               const int16_t* const* qx,
                                               const float* const* sx,
                                               const uint16_t* active_cols,
                                               const int* lane_off, float* const* ys,
                                               int nthreads) {
    const int nchunks = int(K / 32);
#pragma omp parallel num_threads(nthreads)
    {
        const int tid = omp_get_thread_num();
        const int nthr = omp_get_num_threads();
        const int ch0 = nchunks * tid / nthr;
        const int ch1 = nchunks * (tid + 1) / nthr;
        if (ch0 < ch1)
            packed_down_group_range<TYPE, MT>(packed, K, N, qx, sx, active_cols, lane_off, ys,
                                              ch0, ch1);
    }
}


template <uint32_t TYPE, int MT>
M5_TARGET_VNNI static void dense_down_rows(const uint8_t* W, uint64_t row_bytes, int64_t K,
                                           int64_t N, const int16_t* qx,
                                           const float* sx, float* const* ys, int nthreads) {
    const int nb = int(N / 256);
    const int16_t* qp[MT];
    const float* sp[MT];
    for (int t = 0; t < MT; ++t) {
        qp[t] = qx + size_t(t) * size_t(N);
        sp[t] = sx + size_t(t) * size_t(nb);
    }
#pragma omp parallel num_threads(nthreads)
    {
        const int tid = omp_get_thread_num();
        const int nthr = omp_get_num_threads();
        const int64_t r0 = K * tid / nthr;
        const int64_t r1 = K * (tid + 1) / nthr;
        for (int64_t r = r0; r < r1; ++r) {
            float out[MT];
            dot_row_vnni<TYPE, MT>(W + uint64_t(r) * row_bytes, nb, qp, sp, out);
            for (int t = 0; t < MT; ++t) ys[t][r] = out[t];
        }
    }
}

template <uint32_t TYPE>
static void dense_down_mt_dispatch(const uint8_t* W, uint64_t row_bytes, int64_t K, int64_t N,
                                   int mt, const int16_t* qx, const float* sx,
                                   float* const* ys, int nthreads) {
    switch (mt) {
        case 1: dense_down_rows<TYPE, 1>(W, row_bytes, K, N, qx, sx, ys, nthreads); break;
        case 2: dense_down_rows<TYPE, 2>(W, row_bytes, K, N, qx, sx, ys, nthreads); break;
        case 3: dense_down_rows<TYPE, 3>(W, row_bytes, K, N, qx, sx, ys, nthreads); break;
        default: dense_down_rows<TYPE, 4>(W, row_bytes, K, N, qx, sx, ys, nthreads); break;
    }
}

template <uint32_t TYPE>
static void packed_down_mt_dispatch2(const uint8_t* packed, int64_t K, int64_t N, int mt,
                                     const int16_t* const* qx, const float* const* sx,
                                     const uint16_t* active_cols, const int* lane_cnt,
                                     float* const* ys, int nthreads) {
    switch (mt) {
        case 1:
            packed_down_rows2<TYPE, 1>(packed, K, N, qx, sx, active_cols, lane_cnt, ys,
                                       nthreads);
            break;
        case 2:
            packed_down_rows2<TYPE, 2>(packed, K, N, qx, sx, active_cols, lane_cnt, ys,
                                       nthreads);
            break;
        case 3:
            packed_down_rows2<TYPE, 3>(packed, K, N, qx, sx, active_cols, lane_cnt, ys,
                                       nthreads);
            break;
        default:
            packed_down_rows2<TYPE, 4>(packed, K, N, qx, sx, active_cols, lane_cnt, ys,
                                       nthreads);
            break;
    }
}

void host_down_dense_mt(uint32_t down_type, const uint8_t* W, uint64_t row_bytes, int64_t K,
                        int64_t N, int mt, const float* const* xs, float* const* ys,
                        int nthreads) {
    if (mt <= 0 || K <= 0 || N <= 0 || (N % 256) != 0) return;
    if (mt > 4) {
        for (int off = 0; off < mt; off += 4)
            host_down_dense_mt(down_type, W, row_bytes, K, N, std::min(4, mt - off),
                               xs + off, ys + off, nthreads);
        return;
    }
    const int nb = int(N / 256);
    static thread_local std::vector<int16_t> qx;
    static thread_local std::vector<float> sx;
    qx.resize(size_t(mt) * size_t(N));
    sx.resize(size_t(mt) * size_t(nb));
    for (int t = 0; t < mt; ++t)
        quantize_x_blocks<false>(xs[t], nb, qx.data() + size_t(t) * size_t(N),
                                 sx.data() + size_t(t) * size_t(nb));
    const int nt = nthreads > 0 ? nthreads : default_cpu_threads();
    if (!vbmi_available() || !vnni_available()) {
        for (int t = 0; t < mt; ++t)
            host_matvec_avx512(down_type, W, row_bytes, N, K, xs[t], ys[t], 1.f, false);
        return;
    }
    switch (down_type) {
        case T_IQ3_S:
            dense_down_mt_dispatch<T_IQ3_S>(W, row_bytes, K, N, mt, qx.data(), sx.data(), ys,
                                            nt);
            break;
        case T_IQ3_XXS:
            dense_down_mt_dispatch<T_IQ3_XXS>(W, row_bytes, K, N, mt, qx.data(), sx.data(),
                                              ys, nt);
            break;
        case T_IQ2_S:
            dense_down_mt_dispatch<T_IQ2_S>(W, row_bytes, K, N, mt, qx.data(), sx.data(), ys,
                                            nt);
            break;
        case T_IQ2_XS:
            dense_down_mt_dispatch<T_IQ2_XS>(W, row_bytes, K, N, mt, qx.data(), sx.data(), ys,
                                             nt);
            break;
        case T_IQ2_XXS:
            dense_down_mt_dispatch<T_IQ2_XXS>(W, row_bytes, K, N, mt, qx.data(), sx.data(), ys,
                                              nt);
            break;
        default: break;
    }
}

void host_down_repack_mt(uint32_t down_type, const uint8_t* packed, int64_t K, int64_t N,
                         int mt, const float* const* xs, float* const* ys, int nthreads) {
    if (!packed || mt <= 0 || K <= 0 || N <= 0 || (K % 32) != 0 || (N % 256) != 0) return;
    if (!vbmi_available() || !vnni_available()) return;
    if (mt > 4) {
        for (int off = 0; off < mt; off += 4)
            host_down_repack_mt(down_type, packed, K, N, std::min(4, mt - off), xs + off,
                                ys + off, nthreads);
        return;
    }
    const int nb = int(N / 256);
    static thread_local std::vector<int16_t> qx;
    static thread_local std::vector<float> sx;
    static thread_local std::vector<uint16_t> active;
    static thread_local std::vector<int> acnt;
    qx.resize(size_t(mt) * size_t(N));
    sx.resize(size_t(mt) * size_t(nb));
    active.resize(size_t(nb) * 256);
    acnt.resize(size_t(nb) * 17);
    for (int t = 0; t < mt; ++t)
        quantize_x_blocks<false>(xs[t], nb, qx.data() + size_t(t) * size_t(N),
                                 sx.data() + size_t(t) * size_t(nb));
    const int16_t* qptrs[4];
    const float* sptrs[4];
    for (int t = 0; t < 4; ++t) {
        qptrs[t] = qx.data() + size_t(t % mt) * size_t(N);
        sptrs[t] = sx.data() + size_t(t % mt) * size_t(nb);
    }
    // build active lists per block over mt qx pointers
    {
        const int16_t* qp[4] = {nullptr, nullptr, nullptr, nullptr};
        for (int t = 0; t < mt; ++t) qp[t] = qx.data() + size_t(t) * size_t(N);
        build_active_lists_mt(mt, nb, N, qp, active.data(), acnt.data());
    }
    const int nt = nthreads > 0 ? nthreads : default_cpu_threads();
    switch (down_type) {
        case T_IQ3_S:
            packed_down_mt_dispatch2<T_IQ3_S>(packed, K, N, mt, qptrs, sptrs,
                                              active.data(), acnt.data(), ys, nt);
            break;
        case T_IQ3_XXS:
            packed_down_mt_dispatch2<T_IQ3_XXS>(packed, K, N, mt, qptrs, sptrs,
                                                active.data(), acnt.data(), ys, nt);
            break;
        case T_IQ2_S:
            packed_down_mt_dispatch2<T_IQ2_S>(packed, K, N, mt, qptrs, sptrs,
                                              active.data(), acnt.data(), ys, nt);
            break;
        case T_IQ2_XS:
            packed_down_mt_dispatch2<T_IQ2_XS>(packed, K, N, mt, qptrs, sptrs,
                                               active.data(), acnt.data(), ys, nt);
            break;
        case T_IQ2_XXS:
            packed_down_mt_dispatch2<T_IQ2_XXS>(packed, K, N, mt, qptrs, sptrs,
                                                active.data(), acnt.data(), ys, nt);
            break;
        default: break;
    }
}


// ---------------------------------------------------------------------------
// Repacked-up sidecar ("M5UPSC01"): host-miss up projection via 4-bit nibble
// codes (no 512-entry table gathers).  Same 134 B/chunk layout for IQ3_S and
// IQ3_XXS (d2 + scale nibbles4 + codes128); bit-identical weights/arithmetic
// to the raw GGUF row kernel.
// ---------------------------------------------------------------------------
struct HostUpSidecar {
    int fd = -1;
    size_t file_size = 0;
    size_t map_bytes = 0;
    const uint8_t* base = nullptr;
    HostUpSidecarHeader hdr{};
    const HostUpSidecarEntry* entries = nullptr;
};

size_t host_up_pack_bytes(uint32_t up_type, int64_t K, int64_t N) {
    if (!(up_type == T_IQ3_S || up_type == T_IQ3_XXS)) return 0;
    if (K <= 0 || N <= 0 || (K % 256) != 0) return 0;
    return size_t(N) * size_t(K / 256) * size_t(kHostUpChunkBytes);
}

bool host_up_pack_record(uint32_t up_type, const uint8_t* W, uint64_t row_bytes, int64_t K,
                         int64_t N, uint8_t* out, size_t out_bytes) {
    const size_t need = host_up_pack_bytes(up_type, K, N);
    if (!need || !W || !out || out_bytes < need) return false;
    if (row_bytes < size_t(K / 256) * ((up_type == T_IQ3_S) ? 110 : 98)) return false;
    const int nb = int(K / 256);
    const int raw_b = (up_type == T_IQ3_S) ? 110 : 98;
    for (int64_t r = 0; r < N; ++r) {
        const uint8_t* rp = W + size_t(r) * row_bytes;
        uint8_t* qrow = out + (size_t(r) * size_t(nb)) * kHostUpChunkBytes;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = rp + size_t(b) * raw_b;
            uint8_t* q = qrow + size_t(b) * kHostUpChunkBytes;
            q[0] = p[0];
            q[1] = p[1];
            std::memset(q + 2, 0, 4);
            std::memset(q + 6, 0, 128);
            if (up_type == T_IQ3_S) {
                for (int i = 0; i < 4; ++i) q[2 + i] = p[106 + i];
                uint64_t sgn[4];
                std::memcpy(sgn, p + 74, 32);
                for (int j = 0; j < 64; ++j) {
                    const int qhb = (p[66 + (j >> 3)] >> (j & 7)) & 1;
                    const int idx = int(p[2 + j]) | (qhb << 8);
                    const uint32_t g = iq3s_grid[idx];
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const int w = 4 * j + l;
                        const uint8_t mag = uint8_t((g >> (8 * l)) & 0xffu);
                        const int level = (int(mag) - 1) >> 1;
                        const int neg = int((sgn[w >> 6] >> (w & 63)) & 1);
                        const uint8_t nib = uint8_t(level | (neg << 3));
                        if (w & 1)
                            q[6 + (w >> 1)] |= uint8_t(nib << 4);
                        else
                            q[6 + (w >> 1)] |= nib;
                    }
                }
            } else {  // T_IQ3_XXS
                for (int g = 0; g < 8; ++g) {
                    uint32_t a;
                    std::memcpy(&a, p + 66 + 4 * g, 4);
                    const uint8_t nib = uint8_t((a >> 28) & 15u);
                    if (g & 1)
                        q[2 + (g >> 1)] |= uint8_t(nib << 4);
                    else
                        q[2 + (g >> 1)] |= nib;
                }
                for (int j = 0; j < 64; ++j) {
                    const uint32_t gv = iq3xxs_grid[p[2 + j]];
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const int w = 4 * j + l;
                        const int gg = w >> 5;
                        const int loc = w & 31;
                        uint32_t a;
                        std::memcpy(&a, p + 66 + 4 * gg, 4);
                        const uint8_t sb = ksigns_iq2xs[(a >> (7 * (loc >> 3))) & 127];
                        const int neg = (sb >> (loc & 7)) & 1;
                        const uint8_t mag = uint8_t((gv >> (8 * l)) & 0xffu);
                        const int level = (int(mag) - 4) >> 3;
                        const uint8_t nib = uint8_t((level & 7) | (neg << 3));
                        if (w & 1)
                            q[6 + (w >> 1)] |= uint8_t(nib << 4);
                        else
                            q[6 + (w >> 1)] |= nib;
                    }
                }
            }
        }
    }
    return true;
}

HostUpSidecar* host_up_sidecar_open(const char* path, int verify_manifest) {
    if (!path || !*path) return nullptr;
    const int fd = ::open(path, O_RDONLY);
    if (fd < 0) return nullptr;
    struct stat st;
    if (::fstat(fd, &st) != 0 || st.st_size < off_t(sizeof(HostUpSidecarHeader))) {
        ::close(fd);
        return nullptr;
    }
    const size_t fsize = size_t(st.st_size);
    void* map = ::mmap(nullptr, fsize, PROT_READ, MAP_SHARED, fd, 0);
    if (map == MAP_FAILED) {
        ::close(fd);
        return nullptr;
    }
    const char* hpe = std::getenv("M5_HUGEPAGE");
    const bool hp_on = !(hpe && (std::strcmp(hpe, "0") == 0 || std::strcmp(hpe, "off") == 0));
    if (hp_on) (void)::madvise(map, fsize, MADV_HUGEPAGE);
    const uint8_t* base = reinterpret_cast<const uint8_t*>(map);
    HostUpSidecarHeader hdr{};
    std::memcpy(&hdr, base, sizeof(hdr));
    auto fail = [&]() -> HostUpSidecar* {
        ::munmap(map, fsize);
        ::close(fd);
        return nullptr;
    };
    if (std::memcmp(hdr.magic, "M5UPSC01", 8) != 0) return fail();
    if (hdr.version != kHostUpSidecarVersion) return fail();
    if (hdr.header_bytes != sizeof(HostUpSidecarHeader)) return fail();
    if (hdr.chunk_bytes != kHostUpChunkBytes) return fail();
    if (hdr.K <= 0 || hdr.N <= 0 || (hdr.K % 256) != 0) return fail();
    if (hdr.num_layers == 0 || hdr.num_layers > 4096 || hdr.num_experts == 0 ||
        hdr.num_experts > 100000)
        return fail();
    const uint64_t entries64 = uint64_t(hdr.num_layers) * uint64_t(hdr.num_experts);
    if (hdr.table_entries != entries64) return fail();
    if (hdr.table_offset != sizeof(HostUpSidecarHeader)) return fail();
    if (hdr.data_offset < hdr.table_offset + entries64 * sizeof(HostUpSidecarEntry) ||
        (hdr.data_offset % 4096) != 0 || hdr.total_bytes != fsize || hdr.data_offset > fsize)
        return fail();
    const size_t rec_bytes = size_t(hdr.N) * size_t(hdr.K / 256) * kHostUpChunkBytes;
    const HostUpSidecarEntry* table = reinterpret_cast<const HostUpSidecarEntry*>(
        base + hdr.table_offset);
    if (verify_manifest) {
        const uint64_t tc = host_down_sidecar_checksum(
            base + hdr.table_offset, size_t(entries64 * sizeof(HostUpSidecarEntry)));
        if (tc != hdr.table_checksum) return fail();
    }
    for (uint64_t i = 0; i < entries64; ++i) {
        const HostUpSidecarEntry& e = table[i];
        if (e.offset == 0) {
            if (e.up_type != 0 || e.flags != 0) return fail();
            continue;
        }
        if (e.up_type != T_IQ3_S && e.up_type != T_IQ3_XXS) return fail();
        if (e.flags != 1u) return fail();
        if ((e.offset % 4096) != 0 || e.offset < hdr.data_offset || e.offset > fsize ||
            fsize - e.offset < rec_bytes)
            return fail();
    }
    HostUpSidecar* sc = new HostUpSidecar();
    sc->fd = fd;
    sc->file_size = fsize;
    sc->map_bytes = fsize;
    sc->base = base;
    sc->hdr = hdr;
    sc->entries = table;
    return sc;
}

void host_up_sidecar_close(HostUpSidecar* sc) {
    if (!sc) return;
    if (sc->base && sc->map_bytes) ::munmap(const_cast<uint8_t*>(sc->base), sc->map_bytes);
    if (sc->fd >= 0) ::close(sc->fd);
    delete sc;
}

const HostUpSidecarHeader* host_up_sidecar_header(const HostUpSidecar* sc) {
    return sc ? &sc->hdr : nullptr;
}

const uint8_t* host_up_sidecar_lookup(const HostUpSidecar* sc, int layer, int expert,
                                      uint32_t up_type, int64_t K, int64_t N) {
    if (!sc || !sc->base || layer < 0 || expert < 0 || layer >= int(sc->hdr.num_layers) ||
        expert >= int(sc->hdr.num_experts))
        return nullptr;
    if (sc->hdr.K != K || sc->hdr.N != N) return nullptr;
    const HostUpSidecarEntry& e =
        sc->entries[size_t(layer) * sc->hdr.num_experts + size_t(expert)];
    if (e.offset == 0 || e.up_type != up_type || (e.flags & 1u) == 0) return nullptr;
    return sc->base + e.offset;
}

bool host_up_sidecar_verify_checksums(const HostUpSidecar* sc) {
    if (!sc || !sc->base) return false;
    const size_t rec_bytes = size_t(sc->hdr.N) * size_t(sc->hdr.K / 256) * kHostUpChunkBytes;
    for (uint64_t i = 0; i < sc->hdr.table_entries; ++i) {
        const HostUpSidecarEntry& e = sc->entries[i];
        if (e.offset == 0) continue;
        if (e.reserved && host_down_sidecar_checksum(sc->base + e.offset, rec_bytes) != e.reserved)
            return false;
    }
    return true;
}

void host_up_packed_mt(uint32_t up_type, const uint8_t* packed, int64_t K, int64_t N, int mt,
                       const float* const* xs, float* const* ys, int nthreads) {
    if (!packed || mt <= 0 || mt > 8 || !(up_type == T_IQ3_S || up_type == T_IQ3_XXS)) return;
    if (!vbmi_available() || !vnni_available()) return;
    const int nb = int(K / 256);
    const int16_t* qptrs[8];
    const float* sptrs[8];
    static thread_local std::vector<int16_t> qbuf;
    static thread_local std::vector<float> sbuf;
    static thread_local std::vector<float> tmp;
    qbuf.resize(size_t(mt) * size_t(K));
    sbuf.resize(size_t(mt) * size_t(nb));
    for (int t = 0; t < mt; ++t) {
        quantize_x_blocks<false>(xs[t], nb, qbuf.data() + size_t(t) * size_t(K),
                                 sbuf.data() + size_t(t) * size_t(nb));
        qptrs[t] = qbuf.data() + size_t(t) * size_t(K);
        sptrs[t] = sbuf.data() + size_t(t) * size_t(nb);
    }
    tmp.resize(size_t(mt) * size_t(N));
    int jobs[8];
    for (int t = 0; t < mt; ++t) jobs[t] = t;
    const int nt = nthreads > 0 ? nthreads : default_cpu_threads();
    const uint64_t rb = uint64_t(nb) * kHostUpChunkBytes;
    // Parallel execution via OpenMP over row slices is inside run_rows? No: the
    // runner is serial over rows; parallelize by calling on disjoint ranges.
#pragma omp parallel num_threads(nt)
    {
        const int tid = omp_get_thread_num();
        const int nthr = omp_get_num_threads();
        const int r0 = int(N * tid / nthr);
        const int r1 = int(N * (tid + 1) / nthr);
        if (r0 < r1) {
            if (mt == 1)
                up_type == T_IQ3_S
                    ? run_rows_up_vnni_packed<T_IQ3_S, 1>(packed, rb, nb, r0, r1, jobs, qptrs,
                                                          sptrs, tmp.data(), N)
                    : run_rows_up_vnni_packed<T_IQ3_XXS, 1>(packed, rb, nb, r0, r1, jobs,
                                                            qptrs, sptrs, tmp.data(), N);
            else if (mt == 2)
                up_type == T_IQ3_S
                    ? run_rows_up_vnni_packed<T_IQ3_S, 2>(packed, rb, nb, r0, r1, jobs, qptrs,
                                                          sptrs, tmp.data(), N)
                    : run_rows_up_vnni_packed<T_IQ3_XXS, 2>(packed, rb, nb, r0, r1, jobs,
                                                            qptrs, sptrs, tmp.data(), N);
            else if (mt == 3)
                up_type == T_IQ3_S
                    ? run_rows_up_vnni_packed<T_IQ3_S, 3>(packed, rb, nb, r0, r1, jobs, qptrs,
                                                          sptrs, tmp.data(), N)
                    : run_rows_up_vnni_packed<T_IQ3_XXS, 3>(packed, rb, nb, r0, r1, jobs,
                                                            qptrs, sptrs, tmp.data(), N);
            else
                up_type == T_IQ3_S
                    ? run_rows_up_vnni_packed<T_IQ3_S, 4>(packed, rb, nb, r0, r1, jobs, qptrs,
                                                          sptrs, tmp.data(), N)
                    : run_rows_up_vnni_packed<T_IQ3_XXS, 4>(packed, rb, nb, r0, r1, jobs,
                                                            qptrs, sptrs, tmp.data(), N);
        }
    }
    for (int t = 0; t < mt; ++t)
        std::memcpy(ys[t], tmp.data() + size_t(t) * size_t(N), size_t(N) * sizeof(float));
}

}  // namespace m5
