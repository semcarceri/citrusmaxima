#include "kernels/cpu/ple_engram.h"

#include "common/cpu_dispatch.h"
#include "common/half.h"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>
#include <type_traits>

namespace q4 {
namespace {

constexpr int kE = 2048;
constexpr int kS = 8192;
constexpr int kHc = 4;
constexpr int kConvK = 4;
constexpr int kDilation = 3;
constexpr int kHist = (kConvK - 1) * kDilation;  // 9
constexpr float kEps = 1e-6f;
constexpr int kTotalRows = kS + kE;  // 10240

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

void rmsnorm_row(const float* x, int n, const float* gamma, float* out) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) {
        const float sq = x[i] * x[i];
        ss += double(sq);
    }
    const float m = float(ss / double(n));
    const float r = 1.0f / sqrtf(m + kEps);
    for (int i = 0; i < n; ++i) out[i] = (x[i] * r) * gamma[i];
}

// Exact match for _mm512_reduce_add_ps over 16 lanes (shared by AVX2/scalar).
static inline float reduce16_lanes(const float* v) {
    const float t0 = v[0] + v[8], t1 = v[1] + v[9], t2 = v[2] + v[10], t3 = v[3] + v[11];
    const float t4 = v[4] + v[12], t5 = v[5] + v[13], t6 = v[6] + v[14], t7 = v[7] + v[15];
    const float u0 = t0 + t4, u1 = t1 + t5, u2 = t2 + t6, u3 = t3 + t7;
    return (u0 + u2) + (u1 + u3);
}

// AVX-512 projection kernel (selected when cpu_isa() >= kAvx512).
#pragma GCC push_options
#pragma GCC target("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c")
template <int TT>
void project_rows_block_avx512(const PleContext& c, int r0, int r1) {
    constexpr int R = (TT <= 4) ? 4 : (TT <= 8 ? 2 : 1);
    const uint16_t* kp = c.ple.key_proj;
    const uint16_t* vp = c.ple.value_proj;
    const float* z = c.z_emb.data();
    float* kappa = const_cast<float*>(c.kappa.data());
    float* val = const_cast<float*>(c.val.data());
    for (int o0 = r0; o0 < r1; o0 += R) {
        const bool is_key = o0 < kS;
        const uint16_t* wrow[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int o = o0 + r;
            wrow[r] = is_key ? (kp + size_t(o) * kE) : (vp + size_t(o - kS) * kE);
        }
        __m512 acc[R][TT];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int t = 0; t < TT; ++t) acc[r][t] = _mm512_setzero_ps();
        for (int i = 0; i < kE; i += 16) {
            __m512 wv[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const __m256i wh = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(wrow[r] + i));
                wv[r] = _mm512_cvtph_ps(wh);
            }
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const __m512 zx = _mm512_loadu_ps(z + size_t(t) * kE + i);
#pragma unroll
                for (int r = 0; r < R; ++r)
                    acc[r][t] = _mm512_fmadd_ps(wv[r], zx, acc[r][t]);
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int o = o0 + r;
            if (is_key) {
                for (int t = 0; t < TT; ++t)
                    kappa[size_t(t) * kS + size_t(o)] = _mm512_reduce_add_ps(acc[r][t]);
            } else {
                for (int t = 0; t < TT; ++t)
                    val[size_t(t) * kE + size_t(o - kS)] = _mm512_reduce_add_ps(acc[r][t]);
            }
        }
    }
}
#pragma GCC pop_options

// AVX2+FMA+F16C projection kernel: identical per-lane accumulation order and
// 16-lane reduction tree to the AVX-512 kernel (bit-identical outputs).
template <int TT>
void project_rows_block_avx2(const PleContext& c, int r0, int r1) {
    constexpr int R = (TT <= 4) ? 2 : 1;
    constexpr int TB = (TT <= 8) ? TT : 8;
    const uint16_t* kp = c.ple.key_proj;
    const uint16_t* vp = c.ple.value_proj;
    const float* z = c.z_emb.data();
    float* kappa = const_cast<float*>(c.kappa.data());
    float* val = const_cast<float*>(c.val.data());
    for (int o0 = r0; o0 < r1; o0 += R) {
        const bool is_key = o0 < kS;
        const uint16_t* wrow[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int o = o0 + r;
            wrow[r] = is_key ? (kp + size_t(o) * kE) : (vp + size_t(o - kS) * kE);
        }
        for (int t0 = 0; t0 < TT; t0 += TB) {
            __m256 acc_lo[R][TB], acc_hi[R][TB];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    acc_lo[r][t] = _mm256_setzero_ps();
                    acc_hi[r][t] = _mm256_setzero_ps();
                }
            for (int i = 0; i < kE; i += 16) {
                __m256 wl[R], wh[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    wl[r] = _mm256_cvtph_ps(_mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(wrow[r] + i)));
                    wh[r] = _mm256_cvtph_ps(_mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(wrow[r] + i + 8)));
                }
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    const __m256 zlo =
                        _mm256_loadu_ps(z + size_t(t0 + t) * kE + i);
                    const __m256 zhi =
                        _mm256_loadu_ps(z + size_t(t0 + t) * kE + i + 8);
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        acc_lo[r][t] = _mm256_fmadd_ps(wl[r], zlo, acc_lo[r][t]);
                        acc_hi[r][t] = _mm256_fmadd_ps(wh[r], zhi, acc_hi[r][t]);
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int o = o0 + r;
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    alignas(32) float lanes[16];
                    _mm256_store_ps(lanes, acc_lo[r][t]);
                    _mm256_store_ps(lanes + 8, acc_hi[r][t]);
                    const float v = reduce16_lanes(lanes);
                    if (is_key)
                        kappa[size_t(t0 + t) * kS + size_t(o)] = v;
                    else
                        val[size_t(t0 + t) * kE + size_t(o - kS)] = v;
                }
            }
        }
    }
}

// Scalar projection kernel: same 16-lane FMA accumulation + reduction tree.
template <int TT>
void project_rows_block_scalar(const PleContext& c, int r0, int r1) {
    const uint16_t* kp = c.ple.key_proj;
    const uint16_t* vp = c.ple.value_proj;
    const float* z = c.z_emb.data();
    float* kappa = const_cast<float*>(c.kappa.data());
    float* val = const_cast<float*>(c.val.data());
    for (int o = r0; o < r1; ++o) {
        const bool is_key = o < kS;
        const uint16_t* wrow = is_key ? (kp + size_t(o) * kE) : (vp + size_t(o - kS) * kE);
        for (int t = 0; t < TT; ++t) {
            float acc[16];
            for (int j = 0; j < 16; ++j) acc[j] = 0.0f;
            for (int i = 0; i < kE; i += 16) {
                for (int j = 0; j < 16; ++j) {
                    const float w = half_to_float(wrow[i + j]);
                    acc[j] = std::fmaf(w, z[size_t(t) * kE + i + j], acc[j]);
                }
            }
            const float v = reduce16_lanes(acc);
            if (is_key)
                kappa[size_t(t) * kS + size_t(o)] = v;
            else
                val[size_t(t) * kE + size_t(o - kS)] = v;
        }
    }
}

template <int TT>
void project_rows_block(const PleContext& c, int r0, int r1) {
    const CpuIsa isa = cpu_isa();
    if (isa >= CpuIsa::kAvx512) project_rows_block_avx512<TT>(c, r0, r1);
    else if (isa >= CpuIsa::kAvx2) project_rows_block_avx2<TT>(c, r0, r1);
    else project_rows_block_scalar<TT>(c, r0, r1);
}

template <int TT>
void project_rows_impl(int row_begin, int row_end, const uint16_t* kp, const uint16_t* vp,
                       const float* z, float* kappa, float* val) {
    // Legacy signature kept for reference (blocked pool version used instead).
    (void)row_begin; (void)row_end; (void)kp; (void)vp; (void)z; (void)kappa; (void)val;
}

void project_job_range(PleContext* c, int r0, int r1) {
    switch (c->job_tt) {
        case 1: project_rows_block<1>(*c, r0, r1); break;
        case 2: project_rows_block<2>(*c, r0, r1); break;
        case 4: project_rows_block<4>(*c, r0, r1); break;
        case 8: project_rows_block<8>(*c, r0, r1); break;
        case 16: project_rows_block<16>(*c, r0, r1); break;
        default: break;
    }
}

void ple_worker_main(PleContext* c) {
    int local_gen = 0;
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(c->mu);
            c->cv.wait(lk, [&] { return c->quit || c->gen != local_gen; });
            if (c->quit) return;
            local_gen = c->gen;
        }
        if (c->job_kind == 1) {
            for (;;) {
                const int j = c->next_row.fetch_add(1, std::memory_order_relaxed);
                if (j >= c->total_rows) break;
                const int raw = c->gather_idx[j];
                const int t = raw >> 4;
                const int h = raw & 15;
                ngram_decode_row(c->ngram, c->gather_rows[raw], h,
                                 c->gather_out + size_t(t) * kE +
                                     size_t(h) * Qwen4Config::kNgramDim);
            }
        } else {
            for (;;) {
                const int r0 = c->next_row.fetch_add(c->job_step, std::memory_order_relaxed);
                if (r0 >= c->total_rows) break;
                const int r1 = std::min(r0 + c->job_step, c->total_rows);
                project_job_range(c, r0, r1);
            }
        }
        {
            std::lock_guard<std::mutex> lk(c->mu);
            if (++c->done_workers >= int(c->pool.size())) c->cv_done.notify_one();
        }
    }
}

// P7C-5A: decode a batch of ngram rows into z_out[t][h] using the worker pool
// for cache misses and a direct-mapped decoded-row cache for repeats. The
// cached 128-float payload is bit-identical to ngram_decode_row().
void gather_rows_pool(PleContext* c, const int64_t* rows, const int* heads,
                      int n_tokens, int n_rows, float* z_out) {
    constexpr size_t kCacheSlots = 16384;
    constexpr size_t kCacheMask = kCacheSlots - 1;
    std::vector<int> miss_idx;
    miss_idx.reserve(size_t(n_rows));
    const bool use_cache = c->ngram_cache.size() == kCacheSlots;
    for (int j = 0; j < n_rows; ++j) {
        const int t = j >> 4;
        const int h = j & 15;
        float* dst = z_out + size_t(t) * kE + size_t(h) * Qwen4Config::kNgramDim;
        if (use_cache) {
            const int64_t key = (rows[j] << 4) | int64_t(h & 15);
            const size_t slot =
                size_t((uint64_t(key) * 11400714819323198485ull) >> (64 - 14));
            auto& e = c->ngram_cache[slot & kCacheMask];
            if (e.key == key) {
                std::memcpy(dst, e.v, size_t(Qwen4Config::kNgramDim) * sizeof(float));
                continue;
            }
        }
        miss_idx.push_back(j);
    }
    const int n_miss = int(miss_idx.size());
    if (n_miss == 0) return;
    (void)heads;
    if (n_miss >= 12 && c->pool.size() >= 2) {
        {
            std::lock_guard<std::mutex> lk(c->mu);
            c->job_kind = 1;
            c->gather_rows = rows;
            c->gather_idx = miss_idx.data();
            c->gather_out = z_out;
            c->total_rows = n_miss;
            c->next_row.store(0, std::memory_order_relaxed);
            c->done_workers = 0;
            ++c->gen;
            c->cv.notify_all();
        }
        {
            std::unique_lock<std::mutex> lk(c->mu);
            c->cv_done.wait(lk, [&] { return c->done_workers >= int(c->pool.size()); });
        }
    } else {
        for (int mi = 0; mi < n_miss; ++mi) {
            const int j = miss_idx[size_t(mi)];
            const int t = j >> 4;
            const int h = j & 15;
            ngram_decode_row(c->ngram, rows[j], h,
                             z_out + size_t(t) * kE + size_t(h) * Qwen4Config::kNgramDim);
        }
    }
    if (use_cache) {
        for (int mi = 0; mi < n_miss; ++mi) {
            const int j = miss_idx[size_t(mi)];
            const int t = j >> 4;
            const int h = j & 15;
            const int64_t key = (rows[j] << 4) | int64_t(h & 15);
            const size_t slot =
                size_t((uint64_t(key) * 11400714819323198485ull) >> (64 - 14));
            auto& e = c->ngram_cache[slot & kCacheMask];
            e.key = key;
            std::memcpy(e.v, z_out + size_t(t) * kE + size_t(h) * Qwen4Config::kNgramDim,
                        size_t(Qwen4Config::kNgramDim) * sizeof(float));
        }
    }
    (void)n_tokens;
}

void run_projection_pool(PleContext* c, int tt) {
    {
        std::lock_guard<std::mutex> lk(c->mu);
        c->job_kind = 0;  // Phase 8F: projection job (gather may have run earlier)
        c->job_tt = tt;
        c->job_step = (tt <= 8) ? 32 : 8;
        c->total_rows = kTotalRows;
        c->next_row.store(0, std::memory_order_relaxed);
        c->done_workers = 0;
        ++c->gen;
        c->cv.notify_all();
    }
    {
        std::unique_lock<std::mutex> lk(c->mu);
        c->cv_done.wait(lk, [&] { return c->done_workers >= int(c->pool.size()); });
    }
}

}  // namespace

PleContext::~PleContext() { ple_context_free(*this); }

void ple_context_free(PleContext& c) {
    if (c.pool.empty()) return;
    {
        std::lock_guard<std::mutex> lk(c.mu);
        c.quit = true;
        c.gen++;
    }
    c.cv.notify_all();
    for (auto& th : c.pool) {
        if (th.joinable()) th.join();
    }
    c.pool.clear();
    c.quit = false;
    c.done_workers = 0;
    c.gen = 0;
}

bool ple_context_init(PleContext& c, const Qwen4Model& model, int max_T, int nthreads,
                      std::string& err) {
    if (!c.pool.empty()) ple_context_free(c);
    c.max_T = max_T;
    // Phase 8F: nproc-aware worker pool. The default (nthreads <= 0) keeps 8
    // threads on 16-logical-CPU hosts (unchanged on reference host) and scales down on
    // smaller laptops; explicit --ple-threads values are clamped to online CPUs.
    {
        const int hw = auto_worker_threads();
        int want = nthreads > 0 ? nthreads : auto_worker_threads(8);
        if (want > hw) want = hw;
        if (want < 1) want = 1;
        c.nthreads = want;
    }
    c.ple = model.ple;
    c.ngram = model.ngram;
    c.quit = false;
    c.gen = 0;
    c.done_workers = 0;
    c.next_row.store(0);
    c.pending_T = 0;
    c.pending_pos = -1;
    c.job_kind = 0;
    if (c.ngram_cache.empty()) {
        c.ngram_cache.resize(16384);
        for (auto& e : c.ngram_cache) e.key = -1;
    }
    if (!c.ple.key_proj || !c.ple.value_proj || !c.ple.conv1d ||
        (!c.ngram.head_bias && !c.ngram.q8_rows)) {
        err = "PLE init: missing model PLE/ngram pointers";
        return false;
    }
    for (int h = 0; h < 16; ++h) {
        std::memcpy(&c.head_offsets[h], model.ngram.head_offsets + h, sizeof(int64_t));
        std::memcpy(&c.head_vocab_sizes[h], model.ngram.head_vocab_sizes + h, sizeof(int64_t));
    }
    for (int j = 0; j < 3; ++j)
        std::memcpy(&c.multipliers[j], model.ngram.layer_multipliers + j, sizeof(uint64_t));
    c.gamma_key.resize(kS);
    c.gamma_query.resize(kS);
    c.gamma_conv.resize(kS);
    for (int i = 0; i < kS; ++i) {
        c.gamma_key[i] = 1.0f + bf16_to_f32(c.ple.norm_key[i]);
        c.gamma_query[i] = 1.0f + bf16_to_f32(c.ple.norm_query[i]);
        c.gamma_conv[i] = 1.0f + bf16_to_f32(c.ple.norm_conv[i]);
    }
    c.conv_w.resize(size_t(kS) * kConvK);
    for (int i = 0; i < kS * kConvK; ++i) c.conv_w[i] = half_to_float(c.ple.conv1d ? c.ple.conv1d[i] : 0);
    c.history.assign(size_t(kS) * kHist, 0.0f);
    c.z_emb.assign(size_t(max_T) * kE, 0.0f);
    c.kappa.assign(size_t(max_T) * kS, 0.0f);
    c.val.assign(size_t(max_T) * kE, 0.0f);
    c.u.assign(size_t(max_T) * kS, 0.0f);
    c.nvec.assign(size_t(max_T) * kS, 0.0f);
    c.khat.resize(kE);
    c.qhat.resize(kE);
    c.khat_all.assign(size_t(max_T) * kHc * kE, 0.0f);
    ple_context_reset(c);
    c.history.assign(size_t(kS) * kHist, 0.0f);
    c.last_tokens[0] = c.last_tokens[1] = -1;
    c.seq_len = 0;
    for (int i = 0; i < c.nthreads; ++i)
        c.pool.emplace_back(ple_worker_main, &c);
    return true;
}

void ple_context_reset(PleContext& c) {
    std::fill(c.history.begin(), c.history.end(), 0.0f);
    c.last_tokens[0] = c.last_tokens[1] = -1;
    c.seq_len = 0;
    c.pending_T = 0;
    c.pending_pos = -1;
}

bool ple_build_embeddings(PleContext& c, const int* token_ids, int T, int pos0,
                          std::string& err) {
    if (pos0 != c.seq_len) {
        err = "PLE: non-contiguous pos0=" + std::to_string(pos0) + " expected " +
              std::to_string(c.seq_len);
        return false;
    }
    if (T < 1 || T > c.max_T) {
        err = "PLE: T out of range";
        return false;
    }
    const int64_t eos = Qwen4Config::kEosTokenId;
    std::vector<int64_t> ext(size_t(T) + 2, -1);
    if (pos0 >= 2) ext[0] = c.last_tokens[0];
    if (pos0 >= 1) ext[1] = c.last_tokens[1];
    for (int t = 0; t < T; ++t) ext[2 + t] = token_ids[t];
    for (int t = 0; t < T; ++t) {
        uint64_t c_tok[3];
        c_tok[0] = uint64_t(token_ids[t]);
        bool cut = false;
        for (int s = 1; s <= 2; ++s) {
            if (cut) {
                c_tok[s] = uint64_t(eos);
                continue;
            }
            const int idx = 2 + t - s;
            const int64_t v = (idx >= 0) ? ext[size_t(idx)] : -1;
            if (v < 0 || v == eos) {
                c_tok[s] = uint64_t(eos);
                cut = true;
            } else {
                c_tok[s] = uint64_t(v);
            }
        }
        const uint64_t z2 = (c_tok[0] * c.multipliers[0]) ^ (c_tok[1] * c.multipliers[1]);
        const uint64_t z3 = z2 ^ (c_tok[2] * c.multipliers[2]);
        for (int h = 0; h < Qwen4Config::kNgramHeads; ++h) {
            const int bn = (h < Qwen4Config::kHeadsPerNgram) ? 2 : 3;
            const uint64_t z = (bn == 2) ? z2 : z3;
            const uint64_t vh = uint64_t(c.head_vocab_sizes[h]);
            const uint64_t oh = uint64_t(c.head_offsets[h]);
            const int64_t row = int64_t((z % vh) + oh);
            ngram_decode_row(c.ngram, row, h, &c.z_emb[size_t(t) * kE + h * Qwen4Config::kNgramDim]);
        }
    }
    if (T >= 2) {
        c.last_tokens[0] = token_ids[T - 2];
        c.last_tokens[1] = token_ids[T - 1];
    } else {
        c.last_tokens[0] = c.last_tokens[1];
        c.last_tokens[1] = token_ids[0];
    }
    c.seq_len += T;
    return true;
}

bool ple_gather_z_host(PleContext& c, const int* token_ids, int T, int pos0,
                       float* z_out, int pad_to, std::string& err) {
    if (pos0 != c.seq_len) {
        err = "PLE: non-contiguous pos0=" + std::to_string(pos0) + " expected " +
              std::to_string(c.seq_len);
        return false;
    }
    if (T < 1 || T > c.max_T) {
        err = "PLE: T out of range";
        return false;
    }
    const int64_t eos = Qwen4Config::kEosTokenId;
    std::vector<int64_t> ext(size_t(T) + 2, -1);
    if (pos0 >= 2) ext[0] = c.last_tokens[0];
    if (pos0 >= 1) ext[1] = c.last_tokens[1];
    for (int t = 0; t < T; ++t) ext[2 + t] = token_ids[t];
    std::vector<int64_t> rows_q(size_t(T) * 16);
    for (int t = 0; t < T; ++t) {
        uint64_t c_tok[3];
        c_tok[0] = uint64_t(token_ids[t]);
        bool cut = false;
        for (int s = 1; s <= 2; ++s) {
            if (cut) {
                c_tok[s] = uint64_t(eos);
                continue;
            }
            const int idx = 2 + t - s;
            const int64_t v = (idx >= 0) ? ext[size_t(idx)] : -1;
            if (v < 0 || v == eos) {
                c_tok[s] = uint64_t(eos);
                cut = true;
            } else {
                c_tok[s] = uint64_t(v);
            }
        }
        const uint64_t z2 = (c_tok[0] * c.multipliers[0]) ^ (c_tok[1] * c.multipliers[1]);
        const uint64_t z3 = z2 ^ (c_tok[2] * c.multipliers[2]);
        for (int h = 0; h < Qwen4Config::kNgramHeads; ++h) {
            const int bn = (h < Qwen4Config::kHeadsPerNgram) ? 2 : 3;
            const uint64_t z = (bn == 2) ? z2 : z3;
            const uint64_t vh = uint64_t(c.head_vocab_sizes[h]);
            const uint64_t oh = uint64_t(c.head_offsets[h]);
            rows_q[t * 16 + h] = int64_t((z % vh) + oh);
        }
    }
    gather_rows_pool(&c, rows_q.data(), nullptr, T, T * 16, z_out);
    if (pad_to > T)
        std::memset(z_out + size_t(T) * kE, 0, size_t(pad_to - T) * kE * sizeof(float));
    if (T >= 2) {
        c.last_tokens[0] = token_ids[T - 2];
        c.last_tokens[1] = token_ids[T - 1];
    } else {
        c.last_tokens[0] = c.last_tokens[1];
        c.last_tokens[1] = token_ids[0];
    }
    c.seq_len += T;
    return true;
}

bool ple_gather_z_tree_host(PleContext& c, const int* token_ids, const TreeMeta& meta,
                            int pos0, float* z_out, int pad_to, std::string& err) {
    if (pos0 != c.seq_len) {
        err = "PLE tree gather: pos0 mismatch expected " + std::to_string(c.seq_len) +
              " got " + std::to_string(pos0);
        return false;
    }
    const int T = int(meta.T);
    if (T < 1 || T > c.max_T) {
        err = "PLE tree gather: T out of range";
        return false;
    }
    const int64_t eos = Qwen4Config::kEosTokenId;
    auto ancestor_at = [&](int node, int td) {
        int u = node;
        while (int(meta.depth[u]) > td) {
            const int p = int(meta.parent[u]);
            if (p == 255 || p < 0) break;
            u = p;
        }
        return u;
    };
    std::vector<int64_t> rows_q(size_t(T) * 16);
    for (int t = 0; t < T; ++t) {
        const int d = int(meta.depth[t]);
        int64_t prev1, prev2;
        if (d >= 1) {
            prev1 = token_ids[ancestor_at(t, d - 1)];
            prev2 = (d >= 2) ? int64_t(token_ids[ancestor_at(t, d - 2)])
                             : (pos0 >= 1 ? int64_t(c.last_tokens[1]) : -1);
        } else {
            prev1 = pos0 >= 1 ? int64_t(c.last_tokens[1]) : -1;
            prev2 = pos0 >= 2 ? int64_t(c.last_tokens[0]) : -1;
        }
        uint64_t c_tok[3];
        c_tok[0] = uint64_t(token_ids[t]);
        bool cut = false;
        for (int s = 1; s <= 2; ++s) {
            if (cut) {
                c_tok[s] = uint64_t(eos);
                continue;
            }
            const int64_t v = (s == 1) ? prev1 : prev2;
            if (v < 0 || v == eos) {
                c_tok[s] = uint64_t(eos);
                cut = true;
            } else {
                c_tok[s] = uint64_t(v);
            }
        }
        const uint64_t z2 = (c_tok[0] * c.multipliers[0]) ^ (c_tok[1] * c.multipliers[1]);
        const uint64_t z3 = z2 ^ (c_tok[2] * c.multipliers[2]);
        for (int h = 0; h < Qwen4Config::kNgramHeads; ++h) {
            const int bn = (h < Qwen4Config::kHeadsPerNgram) ? 2 : 3;
            const uint64_t z = (bn == 2) ? z2 : z3;
            const uint64_t vh = uint64_t(c.head_vocab_sizes[h]);
            const uint64_t oh = uint64_t(c.head_offsets[h]);
            rows_q[t * 16 + h] = int64_t((z % vh) + oh);
        }
    }
    gather_rows_pool(&c, rows_q.data(), nullptr, T, T * 16, z_out);
    if (pad_to > T)
        std::memset(z_out + size_t(T) * kE, 0, size_t(pad_to - T) * kE * sizeof(float));
    return true;
}

bool ple_prepare(PleContext& c, const int* token_ids, int T, int pos0, std::string& err) {
    if (!ple_build_embeddings(c, token_ids, T, pos0, err)) return false;
    const int TTmax = (T <= 1) ? 1 : (T <= 2) ? 2 : (T <= 4) ? 4 : (T <= 8) ? 8 : 16;
    for (int t = T; t < TTmax; ++t)
        std::memset(&c.z_emb[size_t(t) * kE], 0, size_t(kE) * sizeof(float));
    run_projection_pool(&c, TTmax);
    for (int t = 0; t < T; ++t) {
        for (int s = 0; s < kHc; ++s) {
            const float* ks = c.kappa.data() + size_t(t) * kS + size_t(s) * kE;
            const float* gk = c.gamma_key.data() + size_t(s) * kE;
            float* dst = c.khat_all.data() + (size_t(t) * kHc + size_t(s)) * kE;
            rmsnorm_row(ks, kE, gk, dst);
        }
    }
    c.pending_T = T;
    c.pending_pos = pos0;
    return true;
}

bool ple_finish(PleContext& c, int T, const float* h_in, float* h_out, std::string& err) {
    if (c.pending_T != T) {
        err = "PLE finish: pending T mismatch";
        return false;
    }
    const float c_E = 1.0f / sqrtf(float(kE));
    for (int t = 0; t < T; ++t) {
        const float* hrow = h_in + size_t(t) * kS;
        const float* vrow = c.val.data() + size_t(t) * kE;
        float* urow = c.u.data() + size_t(t) * kS;
        float* nrow = c.nvec.data() + size_t(t) * kS;
        for (int s = 0; s < kHc; ++s) {
            const float* khat = c.khat_all.data() + (size_t(t) * kHc + size_t(s)) * kE;
            const float* hs = hrow + size_t(s) * kE;
            const float* gq = c.gamma_query.data() + size_t(s) * kE;
            rmsnorm_row(hs, kE, gq, c.qhat.data());
            double sum = 0.0;
            for (int e = 0; e < kE; ++e) {
                const float prod = khat[e] * c.qhat[e];
                sum += double(prod);
            }
            const float a = float(sum) * c_E;
            const float mag = sqrtf(fmaxf(fabsf(a), 1e-6f));
            const float signed_m = (a > 0.0f) ? mag : (a < 0.0f ? -mag : 0.0f);
            const float gate = 1.0f / (1.0f + expf(-signed_m));
            float* us = urow + size_t(s) * kE;
            for (int e = 0; e < kE; ++e) us[e] = vrow[e] * gate;
            float* ns = nrow + size_t(s) * kE;
            rmsnorm_row(us, kE, c.gamma_conv.data() + size_t(s) * kE, ns);
        }
        float* hout = h_out + size_t(t) * kS;
        for (int cch = 0; cch < kS; ++cch) {
            float* hc = &c.history[size_t(cch) * kHist];
            const float* w = &c.conv_w[size_t(cch) * kConvK];
            float y = w[0] * hc[0];
            y += w[1] * hc[3];
            y += w[2] * hc[6];
            y = fmaf(w[3], nrow[cch], y);
            const float o = y / (1.0f + expf(-y));
            const float uval = urow[cch];
            hout[cch] = hrow[cch] + (uval + o);
            for (int k = 0; k < kHist - 1; ++k) hc[k] = hc[k + 1];
            hc[kHist - 1] = nrow[cch];
        }
    }
    c.pending_T = 0;
    c.pending_pos = -1;
    return true;
}

bool ple_forward(PleContext& c, const int* token_ids, int T, const float* h_in, float* h_out,
                 int pos0, std::string& err) {
    if (!ple_prepare(c, token_ids, T, pos0, err)) return false;
    return ple_finish(c, T, h_in, h_out, err);
}

// Keep an explicit reference for the legacy template so old debug symbol names
// stay visible if referenced by downstream diagnostics.
template void project_rows_impl<1>(int, int, const uint16_t*, const uint16_t*, const float*,
                                   float*, float*);
template void project_rows_impl<8>(int, int, const uint16_t*, const uint16_t*, const float*,
                                   float*, float*);
template void project_rows_impl<16>(int, int, const uint16_t*, const uint16_t*, const float*,
                                    float*, float*);

}  // namespace q4
