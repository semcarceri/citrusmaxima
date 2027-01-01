// CitrusMaxima Milestone P2a-Part 3: full 40-layer load/VRAM audit,
// unit parity + 2x bit-determinism vs FP64 reference, and per-op GPU timings.
#include "common/half.h"
#include "format/qwen4_model.h"
#include "kernels/cpu/cold_expert_avx512.h"
#include "kernels/cpu/ple_engram.h"
#include "kernels/cuda/dense_ops.h"
#include "kernels/cuda/gdn.h"
#include "kernels/cuda/hc_norm.h"
#include "kernels/cuda/qsa.h"
#include "kernels/cuda/moe_exl3.h"
#include "reference/exl3_ref.h"
#include "reference/qwen4_ref.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

using namespace q4;

namespace q4 {
// P5L-2 test hooks implemented in src/kernels/cuda/qsa.cu.
void qsa_pool_score_tiled_test(int kv_mode, const float* qidx, const int32_t* pt,
                               const int8_t* idx_pool, const uint16_t* idx_scale,
                               float* pool_scores, int max_pools, int tb, int pool_base,
                               int n_vis_max, const int32_t* pos_dev, cudaStream_t stream);
void qsa_pool_score_tiled_legacy_test(const float* qidx, const int32_t* pt,
                                      const int8_t* idx_pool, const uint16_t* idx_scale,
                                      float* pool_scores, int max_pools, int tb, int pool_base,
                                      int n_vis_max, const int32_t* pos_dev,
                                      cudaStream_t stream);
}  // namespace q4

// P5A Q8 precision gate (Branch A, clean single-pass Q8_0):
// The standalone P5A packed-Q8_0 GEMM diagnostic (512x2048, T=8,
// mma.sync.m16n8k32.s8) measured GPU vs independent CPU two-sided Q8
// reference relL2 = 8.45497e-08 (GPU vs exact FP64 = 6.82e-3; weight-only Q8
// = 4.98e-3), i.e. the kernel matches exact Q8 math. The remaining unit cos
// values vs FP64 (GDN 0.99984, QSA dense_T8 0.99989, router+shared 0.99986)
// are intrinsic two-sided Q8 activation+weight rounding, not kernel error.
// Only the Q8-vs-FP64 output cos gates in GDN/QSA/router+shared use 0.9998;
// weight cos (>0.9999), determinism, state parity, and GDN T=4+T=4
// chunk-invariance relL2 < 1e-4 remain strict.
constexpr double kQ8CosGate = 0.9998;

namespace {

#define P2_CUDA_TRY(expr)                                                                     \
    do {                                                                                      \
        cudaError_t p2_err__ = (expr);                                                        \
        if (p2_err__ != cudaSuccess)                                                          \
            throw std::runtime_error(std::string(#expr " failed: ") + cudaGetErrorString(p2_err__)); \
    } while (0)

struct Stat {
    double mean_us = 0, min_us = 0, p50_us = 0, max_us = 0;
};
struct Parity {
    double rel_l2 = 0, max_abs = 0, cos = 1.0;
};

std::string jnum(double v) {
    if (!std::isfinite(v)) return "null";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.9g", v);
    return buf;
}
std::string jstat(const Stat& s) {
    std::ostringstream o;
    o << "{\"mean_us\":" << jnum(s.mean_us) << ",\"min_us\":" << jnum(s.min_us)
      << ",\"p50_us\":" << jnum(s.p50_us) << ",\"max_us\":" << jnum(s.max_us) << "}";
    return o.str();
}
std::string jpar(const Parity& p) {
    std::ostringstream o;
    o << "{\"rel_l2\":" << jnum(p.rel_l2) << ",\"max_abs\":" << jnum(p.max_abs)
      << ",\"cos\":" << jnum(p.cos) << "}";
    return o.str();
}

template <class F>
Stat time_gpu(int warmup, int iters, cudaStream_t stream, F fn) {
    for (int i = 0; i < warmup; ++i) fn();
    P2_CUDA_TRY(cudaStreamSynchronize(stream));
    cudaEvent_t a, b;
    P2_CUDA_TRY(cudaEventCreate(&a));
    P2_CUDA_TRY(cudaEventCreate(&b));
    std::vector<double> ts;
    ts.reserve(size_t(iters));
    for (int i = 0; i < iters; ++i) {
        P2_CUDA_TRY(cudaEventRecord(a, stream));
        fn();
        P2_CUDA_TRY(cudaEventRecord(b, stream));
        P2_CUDA_TRY(cudaEventSynchronize(b));
        float ms = 0.0f;
        P2_CUDA_TRY(cudaEventElapsedTime(&ms, a, b));
        ts.push_back(double(ms) * 1000.0);
    }
    P2_CUDA_TRY(cudaEventDestroy(a));
    P2_CUDA_TRY(cudaEventDestroy(b));
    std::sort(ts.begin(), ts.end());
    Stat s;
    double sum = 0.0;
    for (double v : ts) sum += v;
    s.mean_us = sum / double(ts.size());
    s.min_us = ts.front();
    s.p50_us = ts[ts.size() / 2];
    s.max_us = ts.back();
    return s;
}

template <class F>
Stat time_cpu(int warmup, int iters, F fn) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> ts;
    ts.reserve(size_t(iters));
    for (int i = 0; i < iters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        const auto t1 = std::chrono::steady_clock::now();
        ts.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    std::sort(ts.begin(), ts.end());
    Stat s;
    double sum = 0.0;
    for (double v : ts) sum += v;
    s.mean_us = sum / double(ts.size());
    s.min_us = ts.front();
    s.p50_us = ts[ts.size() / 2];
    s.max_us = ts.back();
    return s;
}

Parity compare_f64_f32(const double* ref, const float* got, size_t n) {
    double diff2 = 0, ref2 = 0, norm2 = 0, dot = 0, maxabs = 0;
    for (size_t i = 0; i < n; ++i) {
        const double r = ref[i];
        const double g = double(got[i]);
        if (!std::isfinite(r) || !std::isfinite(g)) return {INFINITY, INFINITY, 0.0};
        const double d = g - r;
        diff2 += d * d;
        ref2 += r * r;
        norm2 += g * g;
        dot += g * r;
        const double ad = std::fabs(d);
        if (ad > maxabs) maxabs = ad;
    }
    Parity p;
    p.rel_l2 = ref2 > 0 ? std::sqrt(diff2 / ref2) : std::sqrt(diff2);
    p.max_abs = maxabs;
    p.cos = (norm2 > 0 && ref2 > 0) ? dot / std::sqrt(norm2 * ref2) : (ref2 == 0 && norm2 == 0 ? 1.0 : 0.0);
    return p;
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// P5B-4: reproduce the GPU dense weight grid (per-row, per-32-block symmetric
// quantization with the exact half scale used by reconstruct_exl3_k8) on an
// FP64 reference matrix. With the reference on the same weight grid as the GPU,
// the strict 0.9998 cosine gates still measure only kernel + Q8 activation
// rounding even when the deployed dense layout uses Q4/Q5/Q6 weights.
void apply_dense_ref_quant(RefMatrix& m, DenseQuant q) {
    if (q == Q8) {
        // GPU default clean Q8 path; still apply the Q8 grid so the reference
        // matches the deployed weights exactly (P5B-4).
    }
    const int fdiv = q == Q4 ? 7 : (q == Q5 ? 15 : (q == Q6 ? 31 : 127));
    const int lim = fdiv;
    const int nb = m.I / 32;
    for (int o = 0; o < m.O; ++o) {
        double* row = m.w.data() + size_t(o) * size_t(m.I);
        for (int b = 0; b < nb; ++b) {
            float bmax = 0.0f;
            for (int k = 0; k < 32; ++k)
                bmax = std::max(bmax, std::fabs(float(row[b * 32 + k])));
            const uint16_t scb = float_to_half_bits(bmax / float(fdiv));
            const float sc = half_to_float(scb);
            const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
            for (int k = 0; k < 32; ++k) {
                long qi = std::lrintf(float(row[b * 32 + k]) * inv);
                if (qi > lim) qi = lim;
                if (qi < -lim) qi = -lim;
                row[b * 32 + k] = double(qi) * double(sc);
            }
        }
    }
}

// P5B-4: decode a packed GPU dense matrix (device pointers) into FP64 using the
// exact kernel pack/unpack layout, to verify reconstruct_exl3_k8 packing matches
// the reference weight grid.
std::vector<double> decode_gpu_dense(const Q8MatrixGpu& W, const char* name) {
    const int O = W.O, I = W.I, nb = I / 32;
    const size_t wbytes = W.quant == Q8 ? size_t(O) * size_t(I) : size_t(O) * size_t(I) / 2;
    const size_t scbytes = size_t(O) * size_t(nb) * 2;
    const size_t hbytes = W.quant == Q5 ? size_t(O) * size_t(I) / 8
                                        : (W.quant == Q6 ? size_t(O) * size_t(I) / 4 : 0);
    std::vector<uint8_t> w(wbytes), sc(scbytes), hi(hbytes);
    P2_CUDA_TRY(cudaMemcpy(w.data(), W.w, wbytes, cudaMemcpyDeviceToHost));
    P2_CUDA_TRY(cudaMemcpy(sc.data(), W.scale, scbytes, cudaMemcpyDeviceToHost));
    if (hbytes) P2_CUDA_TRY(cudaMemcpy(hi.data(), W.hi, hbytes, cudaMemcpyDeviceToHost));
    std::vector<double> out(size_t(O) * size_t(I));
    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(w.data());
    const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(sc.data());
    const uint16_t* hi16 = reinterpret_cast<const uint16_t*>(hi.data());
    const uint32_t* hi32 = reinterpret_cast<const uint32_t*>(hi.data());
    for (int o = 0; o < O; ++o) {
        const int tile = o >> 4, rin = o & 15, g = rin & 7, half = rin >> 3;
        for (int kb = 0; kb < nb; ++kb) {
            const size_t key = size_t(tile) * size_t(nb) + size_t(kb);
            const double s = double(half_to_float(sc16[(key * 8 + size_t(g)) * 2 + size_t(half)]));
            for (int t = 0; t < 4; ++t) {
                const size_t idx = key * 32 + size_t(g * 4 + t);
                if (W.quant == Q8) {
                    const uint32_t* u4 = w32 + idx * 4;
                    const uint32_t w0 = u4[half];
                    const uint32_t w1 = u4[2 + half];
                    for (int j = 0; j < 4; ++j) {
                        const int8_t v0 = int8_t((w0 >> (8 * j)) & 0xFF);
                        const int8_t v1 = int8_t((w1 >> (8 * j)) & 0xFF);
                        out[size_t(o) * I + kb * 32 + t * 4 + j] = double(v0) * s;
                        out[size_t(o) * I + kb * 32 + 16 + t * 4 + j] = double(v1) * s;
                    }
                } else {
                    const uint32_t p0 = w32[idx * 2], p1 = w32[idx * 2 + 1];
                    uint32_t n0 = (half == 0) ? p0 : (p0 >> 4);
                    uint32_t n1 = (half == 0) ? p1 : (p1 >> 4);
                    n0 &= 0x0f0f0f0fu;
                    n1 &= 0x0f0f0f0fu;
                    uint32_t h0 = 0, h1 = 0;
                    if (W.quant == Q4) {
                        for (int j = 0; j < 4; ++j) {
                            uint32_t a = (n0 >> (8 * j)) & 0xFu;
                            uint32_t b = (n1 >> (8 * j)) & 0xFu;
                            if (a & 8u) a |= 0xF0u;
                            if (b & 8u) b |= 0xF0u;
                            h0 |= (a & 0xFFu) << (8 * j);
                            h1 |= (b & 0xFFu) << (8 * j);
                        }
                    } else if (W.quant == Q5) {
                        const uint32_t h = uint32_t(hi16[idx]);
                        const uint32_t sg0 = half == 0 ? (h & 0xFu) : ((h >> 4) & 0xFu);
                        const uint32_t sg1 = half == 0 ? ((h >> 8) & 0xFu) : ((h >> 12) & 0xFu);
                        for (int j = 0; j < 4; ++j) {
                            uint32_t a = (n0 >> (8 * j)) & 0xFu;
                            uint32_t b = (n1 >> (8 * j)) & 0xFu;
                            if ((sg0 >> j) & 1u) a |= 0xF0u;
                            if ((sg1 >> j) & 1u) b |= 0xF0u;
                            h0 |= (a & 0xFFu) << (8 * j);
                            h1 |= (b & 0xFFu) << (8 * j);
                        }
                    } else {  // Q6
                        const uint32_t h = hi32[idx];
                        const uint32_t hb0 = half == 0 ? (h & 0xFFu) : ((h >> 8) & 0xFFu);
                        const uint32_t hb1 = half == 0 ? ((h >> 16) & 0xFFu) : ((h >> 24) & 0xFFu);
                        for (int j = 0; j < 4; ++j) {
                            const uint32_t a2 = (hb0 >> (2 * j)) & 3u;
                            const uint32_t b2 = (hb1 >> (2 * j)) & 3u;
                            uint32_t a = ((n0 >> (8 * j)) & 0xFu) | (a2 << 4) | (a2 >= 2 ? 0xC0u : 0u);
                            uint32_t b = ((n1 >> (8 * j)) & 0xFu) | (b2 << 4) | (b2 >= 2 ? 0xC0u : 0u);
                            h0 |= (a & 0xFFu) << (8 * j);
                            h1 |= (b & 0xFFu) << (8 * j);
                        }
                    }
                    for (int j = 0; j < 4; ++j) {
                        out[size_t(o) * I + kb * 32 + t * 4 + j] = double(int8_t((h0 >> (8 * j)) & 0xFF)) * s;
                        out[size_t(o) * I + kb * 32 + 16 + t * 4 + j] = double(int8_t((h1 >> (8 * j)) & 0xFF)) * s;
                    }
                }
            }
        }
    }
    (void)name;
    return out;
}

double check_gpu_dense_pack(const char* name, const Q8MatrixGpu& W, const RefMatrix& ref) {
    const std::vector<double> got = decode_gpu_dense(W, name);
    const size_t n = got.size();
    double diff2 = 0, ref2 = 0, maxabs = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = got[i] - ref.w[i];
        diff2 += d * d;
        ref2 += ref.w[i] * ref.w[i];
        maxabs = std::max(maxabs, std::fabs(d));
    }
    const double rel = std::sqrt(diff2 / (ref2 > 0 ? ref2 : 1.0));
    std::printf("UNIT dense pack %-12s quant=%d O=%d I=%d relL2=%.3g maxabs=%.3g\n",
                name, int(W.quant), W.O, W.I, rel, maxabs);
    return rel;
}

uint64_t splitmix64(uint64_t& s) {
    uint64_t z = (s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
float urand(uint64_t& s) {
    return float((splitmix64(s) >> 11) * (1.0 / 9007199254740992.0));
}
float det_normalish(uint64_t& s) {
    return (urand(s) + urand(s) + urand(s) - 1.5f) * 1.2f;
}

int read_int_file(const char* path) {
    FILE* f = std::fopen(path, "r");
    if (!f) return -999;
    int v = -999;
    if (std::fscanf(f, "%d", &v) != 1) v = -999;
    std::fclose(f);
    return v;
}
std::string read_first_line(const char* path) {
    std::ifstream in(path);
    std::string line;
    if (in) std::getline(in, line);
    return line;
}
std::string cpu_model_name() {
    std::ifstream in("/proc/cpuinfo");
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("model name", 0) == 0) {
            auto pos = line.find(':');
            if (pos != std::string::npos) {
                std::string v = line.substr(pos + 1);
                while (!v.empty() && v[0] == ' ') v.erase(v.begin());
                return v;
            }
        }
    }
    return "unknown";
}

struct MemInfo {
    long rss_kb = -1, hwm_kb = -1;
};
MemInfo read_mem_info() {
    MemInfo m;
    std::ifstream in("/proc/self/status");
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("VmRSS:", 0) == 0) m.rss_kb = std::atol(line.c_str() + 6);
        else if (line.rfind("VmHWM:", 0) == 0) m.hwm_kb = std::atol(line.c_str() + 6);
    }
    return m;
}

std::vector<uint32_t> load_tokens(const char* path, size_t n) {
    std::vector<uint32_t> toks = {2u, 387u, 15u, 12u, 5619u, 220u, 16u, 14241u};  // eval corpus fallback
    std::ifstream in(path, std::ios::binary);
    if (!in) return toks;
    std::vector<uint32_t> file_toks;
    uint32_t v = 0;
    while (in.read(reinterpret_cast<char*>(&v), 4)) {
        if (v >= uint32_t(Qwen4Config::kVocab)) return toks;
        file_toks.push_back(v);
        if (file_toks.size() >= n) break;
    }
    if (file_toks.size() >= n) return file_toks;
    return toks;
}

// ---- QSA synthetic cache (shared by GPU pool copy and FP64 reference) ----
void rope_syn(double* v, int pos) {
    static const float stepf = float(std::pow(1e7f, -2.0f / 64.0f));
    for (int i = 0; i < 32; ++i) {
        float phi = float(pos);
        for (int j = 0; j < i; ++j) phi *= stepf;
        const double cs = std::cos(double(phi));
        const double sn = std::sin(double(phi));
        const double x0 = v[i], x1 = v[i + 32];
        v[i] = x0 * cs - x1 * sn;
        v[i + 32] = x0 * sn + x1 * cs;
    }
}

struct QsaCache {
    int n_cells = 0;
    // P5C-1 INT8 paged cache master (symmetric per-32 int8 + f16 scales).
    std::vector<int8_t> k, v, idx;
    std::vector<uint16_t> k_sc, v_sc, idx_sc;  // [cells][16], [cells][16], [cells][8]
};

void build_master_cache(int n_cells, const Qwen4Model& model, QsaCache& out) {
    const int layer = 3;
    out.n_cells = n_cells;
    out.k.resize(size_t(n_cells) * 512);
    out.v.resize(size_t(n_cells) * 512);
    out.idx.assign(size_t(n_cells) * 256, 0);
    out.k_sc.resize(size_t(n_cells) * 16);
    out.v_sc.resize(size_t(n_cells) * 16);
    out.idx_sc.assign(size_t(n_cells) * 8, 0);
    uint64_t rng = 0x515a2ca7e5eedull;
    std::vector<float> tf(512);
    for (int c = 0; c < n_cells; ++c) {
        for (int i = 0; i < 512; ++i) tf[i] = det_normalish(rng) * 0.7f;
        qsa_q8_32_quantize_f32(tf.data(), 512, &out.k[size_t(c) * 512],
                               &out.k_sc[size_t(c) * 16]);
        for (int i = 0; i < 512; ++i) tf[i] = det_normalish(rng) * 0.7f;
        qsa_q8_32_quantize_f32(tf.data(), 512, &out.v[size_t(c) * 512],
                               &out.v_sc[size_t(c) * 16]);
        for (int i = 0; i < 128; ++i) tf[i] = det_normalish(rng) * 0.7f;
        qsa_q8_32_quantize_f32(tf.data(), 128, &out.idx[size_t(c) * 256],
                               &out.idx_sc[size_t(c) * 8]);
    }
    const uint16_t* ik_raw = model.layers[layer].qsa.ik_norm;
    double gamma[128];
    for (int i = 0; i < 128; ++i) gamma[i] = 1.0 + double(bf16_to_f32(ik_raw[i]));
    for (int c = 3; c < n_cells; c += 4) {
        // Pooled key computed from the exact dequantized INT8 raw keys of the
        // pool's 4 cells (matches qsa_pool_kernel dequant math), then quantized
        // per-32 to the same INT8+scale storage.
        double avg[128] = {};
        for (int m = 0; m < 4; ++m) {
            const size_t cell = size_t(c - 3 + m);
            const int8_t* raw = &out.idx[cell * 256];
            const uint16_t* sc = &out.idx_sc[cell * 8];
            for (int i = 0; i < 128; ++i)
                avg[i] += double(raw[i]) * double(half_to_float(sc[i >> 5]));
        }
        for (int i = 0; i < 128; ++i) avg[i] *= 0.25;
        double ss = 0.0;
        for (int i = 0; i < 128; ++i) ss += avg[i] * avg[i];
        const double inv = 1.0 / std::sqrt(ss / 128.0 + 1e-6);
        for (int i = 0; i < 128; ++i) avg[i] = (avg[i] * inv) * gamma[i];
        rope_syn(avg, c - 3);
        float af[128];
        for (int i = 0; i < 128; ++i) af[i] = float(avg[i]);
        qsa_q8_32_quantize_f32(af, 128, &out.idx[size_t(c) * 256 + 128],
                               &out.idx_sc[size_t(c) * 8 + 4]);
    }
}

// Phase 7C-5B compact indexer layout helpers: the GPU caches keep K/V paged
// per cell, the pooled indexer key densely per pool (j = pos>>2, key bytes +
// 4 f16 scales) and raw indexer keys in a 32-cell ring. The host master
// caches still store raw+pooled per cell (legacy layout); these helpers copy
// the relevant slices into the new device layout.
void qsa_compact_zero_impl(const QsaLayerGpu& Q, const VramPlan& plan, int k_bytes,
                           int v_bytes, int key_bytes, cudaStream_t stream) {
    const size_t cells = size_t(plan.kv_pages_per_layer) * 128;
    const size_t pools = size_t(plan.kv_pages_per_layer) * 32 + 2;
    P2_CUDA_TRY(cudaMemsetAsync(Q.k_pool, 0, cells * size_t(k_bytes), stream));
    P2_CUDA_TRY(cudaMemsetAsync(Q.k_scale, 0, cells * 16 * 2, stream));
    P2_CUDA_TRY(cudaMemsetAsync(Q.v_pool, 0, cells * size_t(v_bytes), stream));
    P2_CUDA_TRY(cudaMemsetAsync(Q.v_scale, 0, cells * 16 * 2, stream));
    P2_CUDA_TRY(cudaMemsetAsync(Q.idx_pool, 0, pools * size_t(key_bytes), stream));
    P2_CUDA_TRY(cudaMemsetAsync(Q.idx_scale, 0, pools * 8, stream));
    P2_CUDA_TRY(cudaMemsetAsync(Q.idx_ring, 0, size_t(kQsaRawRing) * size_t(key_bytes),
                                stream));
    P2_CUDA_TRY(cudaMemsetAsync(Q.idx_ring_sc, 0, size_t(kQsaRawRing) * 8, stream));
    P2_CUDA_TRY(cudaStreamSynchronize(stream));
}

void qsa_compact_prefill_impl(const QsaLayerGpu& Q, const uint8_t* k, const uint16_t* k_sc,
                              int k_bytes, const uint8_t* v, const uint16_t* v_sc,
                              int v_bytes, const uint8_t* idx, const uint16_t* idx_sc,
                              int idx_stride, int pool_off, int key_bytes, int n_cells,
                              cudaStream_t stream) {
    const size_t nc = size_t(n_cells);
    P2_CUDA_TRY(cudaMemcpyAsync(Q.k_pool, k, nc * size_t(k_bytes),
                                cudaMemcpyHostToDevice, stream));
    P2_CUDA_TRY(cudaMemcpyAsync(Q.k_scale, k_sc, nc * 16 * 2, cudaMemcpyHostToDevice,
                                stream));
    P2_CUDA_TRY(cudaMemcpyAsync(Q.v_pool, v, nc * size_t(v_bytes),
                                cudaMemcpyHostToDevice, stream));
    P2_CUDA_TRY(cudaMemcpyAsync(Q.v_scale, v_sc, nc * 16 * 2, cudaMemcpyHostToDevice,
                                stream));
    const size_t npools = nc / 4;  // complete pools ending at cell 4j+3 < n_cells
    std::vector<uint8_t> pk(npools * size_t(key_bytes), 0);
    std::vector<uint16_t> ps(npools * 4, 0);
    for (size_t j = 0; j < npools; ++j) {
        const size_t cell = 4 * j + 3;
        std::memcpy(pk.data() + j * size_t(key_bytes),
                    idx + cell * size_t(idx_stride) + pool_off, size_t(key_bytes));
        for (int g = 0; g < 4; ++g) ps[j * 4 + g] = idx_sc[cell * 8 + 4 + g];
    }
    if (npools > 0) {
        P2_CUDA_TRY(cudaMemcpyAsync(Q.idx_pool, pk.data(), npools * size_t(key_bytes),
                                    cudaMemcpyHostToDevice, stream));
        P2_CUDA_TRY(cudaMemcpyAsync(Q.idx_scale, ps.data(), npools * 8,
                                    cudaMemcpyHostToDevice, stream));
    }
    // Raw ring: last up to kQsaRawRing committed cells (pos & (ring-1)).
    std::vector<uint8_t> rk(size_t(kQsaRawRing) * size_t(key_bytes), 0);
    std::vector<uint16_t> rs(size_t(kQsaRawRing) * 4, 0);
    const size_t c0 = nc > size_t(kQsaRawRing) ? nc - size_t(kQsaRawRing) : 0;
    for (size_t c = c0; c < nc; ++c) {
        const size_t sl = c & size_t(kQsaRawRing - 1);
        std::memcpy(rk.data() + sl * size_t(key_bytes), idx + c * size_t(idx_stride),
                    size_t(key_bytes));
        for (int g = 0; g < 4; ++g) rs[sl * 4 + g] = idx_sc[c * 8 + g];
    }
    P2_CUDA_TRY(cudaMemcpyAsync(Q.idx_ring, rk.data(), rk.size(), cudaMemcpyHostToDevice,
                                stream));
    P2_CUDA_TRY(cudaMemcpyAsync(Q.idx_ring_sc, rs.data(), rs.size() * 2,
                                cudaMemcpyHostToDevice, stream));
    P2_CUDA_TRY(cudaStreamSynchronize(stream));
}

void zero_qsa_pools(const QsaLayerGpu& Q, const VramPlan& plan, cudaStream_t stream) {
    qsa_compact_zero_impl(Q, plan, 512, 512, 128, stream);
}

void prefill_qsa_pools(const QsaLayerGpu& Q, const QsaCache& mc, int n_cells, cudaStream_t stream) {
    qsa_compact_prefill_impl(Q, reinterpret_cast<const uint8_t*>(mc.k.data()),
                             mc.k_sc.data(), 512,
                             reinterpret_cast<const uint8_t*>(mc.v.data()), mc.v_sc.data(),
                             512, reinterpret_cast<const uint8_t*>(mc.idx.data()),
                             mc.idx_sc.data(), 256, 128, 128, n_cells, stream);
}

// ---- P5F-1 Q4Rot (FWHT128 + per-32 symmetric Q4) host master cache ----
// Host-side reference encoding that mirrors the GPU Q4Rot kernel arithmetic:
// normalized Sylvester FWHT128 per 128-dim block, per-32 amax/7 f16 scale,
// offset-binary nibbles (q+8), and dequantized+un-rotated FP16 cache views for
// the FP64 QsaRef (reference on the same Q4 dequantization grid, matching the
// dense-weight reference convention).
constexpr float kQ4HadScale = 0.08838834764831845f;

void fwht128_host(float* v) {
    for (int b = 0; b < 7; ++b) {
        const int bit = 1 << b;
        for (int i = 0; i < 128; ++i) {
            if (i & bit) continue;
            const float a = v[i], c = v[i | bit];
            v[i] = a + c;
            v[i | bit] = a - c;
        }
    }
    for (int i = 0; i < 128; ++i) v[i] *= kQ4HadScale;
}

void q4_encode_block_host(const float* src128, uint8_t* dst64, uint16_t* sc4,
                          float* deq_rot128) {
    float t[128];
    std::memcpy(t, src128, sizeof(t));
    fwht128_host(t);
    for (int g = 0; g < 4; ++g) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(t[g * 32 + i]));
        const uint16_t sb = float_to_half_bits(amax * (1.0f / 7.0f));
        sc4[g] = sb;
        const float s = half_to_float(sb);
        const float inv = s > 0.0f ? 1.0f / s : 0.0f;
        int nib[32];
        for (int i = 0; i < 32; ++i) {
            int q = 0;
            if (s > 0.0f) {
                q = int(std::lrintf(t[g * 32 + i] * inv));
                q = std::max(-7, std::min(7, q));
            }
            nib[i] = q + 8;
            if (deq_rot128) deq_rot128[g * 32 + i] = float(q) * s;
        }
        for (int j = 0; j < 16; ++j)
            dst64[g * 16 + j] = uint8_t(nib[2 * j] | (nib[2 * j + 1] << 4));
    }
}

struct Q4MasterCache {
    int n_cells = 0;
    // Rotated Q4 cache bytes matching the GPU paged layout for a QSA layer.
    std::vector<uint8_t> k, v, idx;       // [cells][256], [cells][256], [cells][128]
    std::vector<uint16_t> k_sc, v_sc;     // [cells][16]
    std::vector<uint16_t> idx_sc;         // [cells][8]
    // Dequantized, un-rotated FP16 cache views for qsa_ref_set_cache.
    std::vector<uint16_t> k_f16, v_f16;   // [cells][512]
    std::vector<uint16_t> idx_f16;        // [cells][256]
};

void build_q4_master_cache(int n_cells, const Qwen4Model& model, Q4MasterCache& out) {
    const int layer = 3;
    out.n_cells = n_cells;
    out.k.resize(size_t(n_cells) * 256);
    out.v.resize(size_t(n_cells) * 256);
    out.idx.resize(size_t(n_cells) * 128);
    out.k_sc.resize(size_t(n_cells) * 16);
    out.v_sc.resize(size_t(n_cells) * 16);
    out.idx_sc.resize(size_t(n_cells) * 8);
    out.k_f16.resize(size_t(n_cells) * 512);
    out.v_f16.resize(size_t(n_cells) * 512);
    out.idx_f16.resize(size_t(n_cells) * 256);
    uint64_t rng = 0x515a2ca7e5eed123ull;
    std::vector<float> kr(512), vr(512), ir(128);
    std::vector<float> deq(512);
    for (int c = 0; c < n_cells; ++c) {
        for (int i = 0; i < 512; ++i) kr[i] = det_normalish(rng) * 0.7f;
        for (int i = 0; i < 512; ++i) vr[i] = det_normalish(rng) * 0.7f;
        for (int i = 0; i < 128; ++i) ir[i] = det_normalish(rng) * 0.7f;
        for (int g = 0; g < 2; ++g) {
            for (int b = 0; b < 2; ++b) {
                const size_t kd = size_t(c) * 256 + g * 128 + b * 64;
                const size_t ks = size_t(c) * 16 + g * 8 + b * 4;
                q4_encode_block_host(&kr[g * 256 + b * 128], &out.k[kd], &out.k_sc[ks],
                                     &deq[g * 256 + b * 128]);
                float tmp[128];
                for (int i = 0; i < 128; ++i) tmp[i] = deq[g * 256 + b * 128 + i];
                fwht128_host(tmp);  // H (H x) = x: recover original-space dequant values
                for (int i = 0; i < 128; ++i)
                    out.k_f16[size_t(c) * 512 + g * 256 + b * 128 + i] =
                        float_to_half_bits(tmp[i]);
            }
        }
        for (int g = 0; g < 2; ++g) {
            for (int b = 0; b < 2; ++b) {
                const size_t kd = size_t(c) * 256 + g * 128 + b * 64;
                const size_t ks = size_t(c) * 16 + g * 8 + b * 4;
                q4_encode_block_host(&vr[g * 256 + b * 128], &out.v[kd], &out.v_sc[ks],
                                     &deq[g * 256 + b * 128]);
                float tmp[128];
                for (int i = 0; i < 128; ++i) tmp[i] = deq[g * 256 + b * 128 + i];
                fwht128_host(tmp);
                for (int i = 0; i < 128; ++i)
                    out.v_f16[size_t(c) * 512 + g * 256 + b * 128 + i] =
                        float_to_half_bits(tmp[i]);
            }
        }
        {
            q4_encode_block_host(ir.data(), &out.idx[size_t(c) * 128],
                                 &out.idx_sc[size_t(c) * 8], deq.data());
            float tmp[128];
            for (int i = 0; i < 128; ++i) tmp[i] = deq[i];
            fwht128_host(tmp);
            for (int i = 0; i < 128; ++i)
                out.idx_f16[size_t(c) * 256 + i] = float_to_half_bits(tmp[i]);
        }
    }
    // Pooled keys from the exact Q4-decoded raw keys of each pool's 4 cells.
    const uint16_t* ik_raw = model.layers[layer].qsa.ik_norm;
    float gamma[128];
    for (int i = 0; i < 128; ++i) gamma[i] = 1.0f + bf16_to_f32(ik_raw[i]);
    for (int c = 3; c < n_cells; c += 4) {
        float avg[128] = {};
        for (int m = 0; m < 4; ++m) {
            const size_t cell = size_t(c - 3 + m);
            float f[128];
            const uint8_t* p = &out.idx[cell * 128];
            const uint16_t* sc = &out.idx_sc[cell * 8];
            for (int g = 0; g < 4; ++g) {
                const float s = half_to_float(sc[g]);
                for (int j = 0; j < 16; ++j) {
                    const uint8_t byte = p[g * 16 + j];
                    f[g * 32 + 2 * j] = float(int(byte & 0xF) - 8) * s;
                    f[g * 32 + 2 * j + 1] = float(int((byte >> 4) & 0xF) - 8) * s;
                }
            }
            fwht128_host(f);  // un-rotate decoded raw key
            for (int i = 0; i < 128; ++i) avg[i] += f[i];
        }
        for (int i = 0; i < 128; ++i) avg[i] *= 0.25f;
        float ss = 0.0f;
        for (int i = 0; i < 128; ++i) ss += avg[i] * avg[i];
        const float inv = 1.0f / std::sqrt(ss / 128.0f + 1e-6f);
        for (int i = 0; i < 128; ++i) avg[i] = (avg[i] * inv) * gamma[i];
        {
            static const float stepf = float(std::pow(1e7f, -2.0f / 64.0f));
            for (int i = 0; i < 32; ++i) {
                float phi = float(c - 3);
                for (int j = 0; j < i; ++j) phi *= stepf;
                const float cs = std::cos(phi);
                const float sn = std::sin(phi);
                const float x0 = avg[i], x1 = avg[i + 32];
                avg[i] = x0 * cs - x1 * sn;
                avg[i + 32] = x0 * sn + x1 * cs;
            }
        }
        float deq[128];
        const size_t cell = size_t(c);
        q4_encode_block_host(avg, &out.idx[cell * 128 + 64], &out.idx_sc[cell * 8 + 4], deq);
        float tmp[128];
        for (int i = 0; i < 128; ++i) tmp[i] = deq[i];
        fwht128_host(tmp);
        for (int i = 0; i < 128; ++i)
            out.idx_f16[cell * 256 + 128 + i] = float_to_half_bits(tmp[i]);
    }
}

void zero_qsa_q4_pools(const QsaLayerGpu& Q, const VramPlan& plan, cudaStream_t stream) {
    qsa_compact_zero_impl(Q, plan, 256, 256, 64, stream);
}

void prefill_qsa_q4_pools(const QsaLayerGpu& Q, const Q4MasterCache& mc, int n_cells,
                          cudaStream_t stream) {
    qsa_compact_prefill_impl(Q, mc.k.data(), mc.k_sc.data(), 256, mc.v.data(), mc.v_sc.data(),
                             256, mc.idx.data(), mc.idx_sc.data(), 128, 64, 64, n_cells,
                             stream);
}

// ---- P5K-2B K6V4Rot master cache (K Q6Rot 384B + 16 f16 scales, V/idx Q4Rot) ----
// Host encoder mirroring qsa_q6rot_store_block4: per-128-block FWHT then
// per-32 offset-binary Q6 (u=q+32 in [1..63], scale amax/31): 16 B low
// nibbles + 8 B high 2 bits per group.
struct K6V4MasterCache {
    int n_cells = 0;
    std::vector<uint8_t> k, v, idx;       // [cells][384], [cells][256], [cells][128]
    std::vector<uint16_t> k_sc, v_sc;     // [cells][16]
    std::vector<uint16_t> idx_sc;         // [cells][8]
};

void q6_encode_block_host(const float* src128, uint8_t* dst_lo64, uint8_t* dst_hi32,
                          uint16_t* sc4, float* deq_rot128 = nullptr) {
    float t[128];
    std::memcpy(t, src128, sizeof(t));
    fwht128_host(t);
    std::memset(dst_lo64, 0, 64);
    std::memset(dst_hi32, 0, 32);
    for (int g = 0; g < 4; ++g) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(t[g * 32 + i]));
        const uint16_t sb = float_to_half_bits(amax * (1.0f / 31.0f));
        sc4[g] = sb;
        const float s = half_to_float(sb);
        const float inv = s > 0.0f ? 1.0f / s : 0.0f;
        uint8_t* lo = dst_lo64 + g * 16;
        uint8_t* hi = dst_hi32 + g * 8;
        for (int i = 0; i < 32; ++i) {
            int q = 0;
            if (s > 0.0f) {
                q = int(std::lrintf(t[g * 32 + i] * inv));
                q = std::max(-31, std::min(31, q));
            }
            if (deq_rot128) deq_rot128[g * 32 + i] = float(q) * s;
            const uint32_t u = uint32_t(q + 32);
            lo[i >> 1] |= uint8_t((u & 0xFu) << (4 * (i & 1)));
            hi[i >> 2] |= uint8_t((u >> 4) << (2 * (i & 3)));
        }
    }
}

void build_k6v4_master_cache(int n_cells, const Q4MasterCache& q4m, K6V4MasterCache& out) {
    out.n_cells = n_cells;
    out.k.assign(size_t(n_cells) * 384, 0);
    out.k_sc.assign(size_t(n_cells) * 16, 0);
    out.v.assign(q4m.v.begin(), q4m.v.begin() + size_t(n_cells) * 256);
    out.v_sc.assign(q4m.v_sc.begin(), q4m.v_sc.begin() + size_t(n_cells) * 16);
    out.idx.assign(q4m.idx.begin(), q4m.idx.begin() + size_t(n_cells) * 128);
    out.idx_sc.assign(q4m.idx_sc.begin(), q4m.idx_sc.begin() + size_t(n_cells) * 8);
    uint64_t rng = 0x616b3476a11ce5ull;
    std::vector<float> kr(512);
    for (int c = 0; c < n_cells; ++c) {
        for (int i = 0; i < 512; ++i) kr[i] = det_normalish(rng) * 0.7f;
        for (int g = 0; g < 2; ++g) {
            for (int b = 0; b < 2; ++b) {
                const size_t kb = size_t(c) * 384 + g * 192;
                q6_encode_block_host(&kr[g * 256 + b * 128], &out.k[kb + b * 64],
                                     &out.k[kb + 128 + b * 32],
                                     &out.k_sc[size_t(c) * 16 + g * 8 + b * 4]);
            }
        }
    }
}

void zero_qsa_k6v4_pools(const QsaLayerGpu& Q, const VramPlan& plan, cudaStream_t stream) {
    qsa_compact_zero_impl(Q, plan, 384, 256, 64, stream);
}

void prefill_qsa_k6v4_pools(const QsaLayerGpu& Q, const K6V4MasterCache& mc, int n_cells,
                            cudaStream_t stream) {
    qsa_compact_prefill_impl(Q, mc.k.data(), mc.k_sc.data(), 384, mc.v.data(), mc.v_sc.data(),
                             256, mc.idx.data(), mc.idx_sc.data(), 128, 64, 64, n_cells,
                             stream);
}

// ===== P5K-2C-2: Q3Rot V and Q5Rot K host encoders (mirror GPU stores) =====
float q3_level_host(int c) {
    static const float mag[4] = {0.245094f, 0.756005f, 1.343909f, 2.151946f};
    return (c & 4) ? mag[c & 3] : -mag[c & 3];
}

// Per-128-block Q3Rot encode: per-32 Lloyd-Max 3-bit Gaussian, 32 B low
// 2-bit codes + 16 B high sign words (4 B/group).
void q3_encode_block_host(const float* src128, uint8_t* dst_lo32, uint8_t* dst_hi16,
                          uint16_t* sc4, float* deq_rot128 = nullptr) {
    float t[128];
    std::memcpy(t, src128, sizeof(t));
    fwht128_host(t);
    std::memset(dst_lo32, 0, 32);
    std::memset(dst_hi16, 0, 16);
    for (int g = 0; g < 4; ++g) {
        float sq = 0.0f;
        for (int i = 0; i < 32; ++i) sq += t[g * 32 + i] * t[g * 32 + i];
        const uint16_t sb = float_to_half_bits(std::sqrt(std::max(sq * (1.0f / 32.0f), 0.0f)));
        sc4[g] = sb;
        const float s = half_to_float(sb);
        const float t0 = 0.500550f * s;
        const float t1 = 1.049957f * s;
        const float t2 = 1.747928f * s;
        uint32_t hw = 0u;
        for (int i = 0; i < 32; ++i) {
            const float x = t[g * 32 + i];
            const float a = std::fabs(x);
            const int m = int(a >= t0) + int(a >= t1) + int(a >= t2);
            const int c = m | (x >= 0.0f ? 4 : 0);
            if (deq_rot128) deq_rot128[g * 32 + i] = q3_level_host(c) * s;
            dst_lo32[g * 8 + (i >> 2)] |= uint8_t((c & 3) << (2 * (i & 3)));
            hw |= uint32_t((c >> 2) & 1) << i;
        }
        for (int b = 0; b < 4; ++b)
            dst_hi16[g * 4 + b] = uint8_t((hw >> (8 * b)) & 0xFFu);
    }
}

// Per-128-block Q5Rot encode: per-32 symmetric uniform u=q+16, 64 B low
// nibbles + 16 B high 1-bit words (4 B/group).
void q5_encode_block_host(const float* src128, uint8_t* dst_lo64, uint8_t* dst_hi16,
                          uint16_t* sc4, float* deq_rot128 = nullptr) {
    float t[128];
    std::memcpy(t, src128, sizeof(t));
    fwht128_host(t);
    std::memset(dst_lo64, 0, 64);
    std::memset(dst_hi16, 0, 16);
    for (int g = 0; g < 4; ++g) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(t[g * 32 + i]));
        const uint16_t sb = float_to_half_bits(amax * (1.0f / 15.0f));
        sc4[g] = sb;
        const float s = half_to_float(sb);
        const float inv = s > 0.0f ? 1.0f / s : 0.0f;
        uint32_t hw = 0u;
        for (int i = 0; i < 32; ++i) {
            int q = 0;
            if (s > 0.0f) {
                q = int(std::lrintf(t[g * 32 + i] * inv));
                q = std::max(-15, std::min(15, q));
            }
            if (deq_rot128) deq_rot128[g * 32 + i] = float(q) * s;
            const uint32_t u = uint32_t(q + 16);
            dst_lo64[g * 16 + (i >> 1)] |= uint8_t((u & 0xFu) << (4 * (i & 1)));
            hw |= ((u >> 4) & 1u) << i;
        }
        for (int b = 0; b < 4; ++b)
            dst_hi16[g * 4 + b] = uint8_t((hw >> (8 * b)) & 0xFFu);
    }
}

// Compact 3-bit Lloyd-Max master cache for k6v3rot (K Q6Rot 384 B) or k5v3rot
// (K Q5Rot 320 B), V Q3Rot 192 B, idx Q4Rot 128 B (reused from q4m).
struct CompactV3MasterCache {
    int n_cells = 0;
    int k_bytes = 384;
    std::vector<uint8_t> k, v, idx;       // [cells][k_bytes], [cells][192], [cells][128]
    std::vector<uint16_t> k_sc, v_sc;     // [cells][16]
    std::vector<uint16_t> idx_sc;         // [cells][8]
    std::vector<uint16_t> k_f16, v_f16;   // [cells][512] un-rotated dequant
    std::vector<uint16_t> idx_f16;        // [cells][256] un-rotated dequant
};

void build_compact_v3_master_cache(int n_cells, int k_bits, const Q4MasterCache& q4m,
                                   CompactV3MasterCache& out) {
    out.n_cells = n_cells;
    out.k_bytes = k_bits == 5 ? 320 : 384;
    const int k_head = out.k_bytes / 2;
    const int k_hi_block = (k_head - 128) / 2;  // 16 B (Q5) or 32 B (Q6)
    out.k.assign(size_t(n_cells) * out.k_bytes, 0);
    out.k_sc.assign(size_t(n_cells) * 16, 0);
    out.k_f16.assign(size_t(n_cells) * 512, 0);
    out.v.assign(size_t(n_cells) * 192, 0);
    out.v_sc.assign(size_t(n_cells) * 16, 0);
    out.v_f16.assign(size_t(n_cells) * 512, 0);
    out.idx.assign(q4m.idx.begin(), q4m.idx.begin() + size_t(n_cells) * 128);
    out.idx_sc.assign(q4m.idx_sc.begin(), q4m.idx_sc.begin() + size_t(n_cells) * 8);
    out.idx_f16.assign(q4m.idx_f16.begin(), q4m.idx_f16.begin() + size_t(n_cells) * 256);
    uint64_t rng = k_bits == 5 ? 0x65b3f1a7c2d4e690ull : 0x66b3f1a7c2d4e690ull;
    std::vector<float> kr(512), vr(512), deq(128), tmp(128);
    for (int c = 0; c < n_cells; ++c) {
        for (int i = 0; i < 512; ++i) kr[i] = det_normalish(rng) * 0.7f;
        for (int i = 0; i < 512; ++i) vr[i] = det_normalish(rng) * 0.7f;
        for (int g = 0; g < 2; ++g) {
            for (int b = 0; b < 2; ++b) {
                const size_t gbase = size_t(c) * out.k_bytes + size_t(g) * k_head;
                uint16_t* ksc = &out.k_sc[size_t(c) * 16 + g * 8 + b * 4];
                if (k_bits == 6)
                    q6_encode_block_host(&kr[g * 256 + b * 128], &out.k[gbase + b * 64],
                                         &out.k[gbase + 128 + b * k_hi_block], ksc,
                                         deq.data());
                else
                    q5_encode_block_host(&kr[g * 256 + b * 128], &out.k[gbase + b * 64],
                                         &out.k[gbase + 128 + b * k_hi_block], ksc,
                                         deq.data());
                for (int i = 0; i < 128; ++i) tmp[i] = deq[i];
                fwht128_host(tmp.data());
                for (int i = 0; i < 128; ++i)
                    out.k_f16[size_t(c) * 512 + g * 256 + b * 128 + i] =
                        float_to_half_bits(tmp[i]);
            }
            for (int b = 0; b < 2; ++b) {
                const size_t vbase = size_t(c) * 192 + size_t(g) * 96;
                q3_encode_block_host(&vr[g * 256 + b * 128], &out.v[vbase + b * 32],
                                     &out.v[vbase + 64 + b * 16],
                                     &out.v_sc[size_t(c) * 16 + g * 8 + b * 4], deq.data());
                for (int i = 0; i < 128; ++i) tmp[i] = deq[i];
                fwht128_host(tmp.data());
                for (int i = 0; i < 128; ++i)
                    out.v_f16[size_t(c) * 512 + g * 256 + b * 128 + i] =
                        float_to_half_bits(tmp[i]);
            }
        }
    }
}

void zero_qsa_compact_pools(const QsaLayerGpu& Q, const VramPlan& plan, int k_bytes,
                            cudaStream_t stream) {
    qsa_compact_zero_impl(Q, plan, k_bytes, 192, 64, stream);
}

void prefill_qsa_compact_pools(const QsaLayerGpu& Q, const CompactV3MasterCache& mc,
                               int n_cells, cudaStream_t stream) {
    qsa_compact_prefill_impl(Q, mc.k.data(), mc.k_sc.data(), mc.k_bytes, mc.v.data(),
                             mc.v_sc.data(), 192, mc.idx.data(), mc.idx_sc.data(), 128, 64,
                             64, n_cells, stream);
}

int compact_cell_stride(int k_bytes) {
    // K + Ksc + V192 + Vsc + [ring raw 64 + ring sc 8] + [pool key 64 + pool sc 8]
    return k_bytes + 32 + 192 + 32 + 72 + 72;
}

// Phase 7C-5B snapshot layout (same total stride per cell as the legacy
// per-cell layout, so existing size gates hold):
//   K | Ksc | V | Vsc | ring_raw(key) | ring_sc(8) | pool_(pos>>2) key | pool_sc
std::vector<uint8_t> snap_compact_cells(const QsaLayerGpu& Q, int k_bytes, int start, int n,
                                        cudaStream_t stream) {
    P2_CUDA_TRY(cudaStreamSynchronize(stream));
    std::vector<uint8_t> out;
    out.reserve(size_t(n) * size_t(compact_cell_stride(k_bytes)));
    auto grab = [&](const void* src, size_t bytes) {
        const size_t old = out.size();
        out.resize(old + bytes);
        P2_CUDA_TRY(cudaMemcpy(out.data() + old, src, bytes, cudaMemcpyDeviceToHost));
    };
    for (int i = 0; i < n; ++i) {
        const size_t pos = size_t(start + i);
        const size_t slot = pos & size_t(kQsaRawRing - 1);
        const size_t pool = pos >> 2;
        grab(Q.k_pool + pos * size_t(k_bytes), size_t(k_bytes));
        grab(Q.k_scale + pos * 16, 32);
        grab(Q.v_pool + pos * 192, 192);
        grab(Q.v_scale + pos * 16, 32);
        grab(Q.idx_ring + slot * 64, 64);
        grab(Q.idx_ring_sc + slot * 4, 8);
        grab(Q.idx_pool + pool * 64, 64);
        grab(Q.idx_scale + pool * 4, 8);
    }
    return out;
}

std::vector<uint8_t> snap_q4_cells(const QsaLayerGpu& Q, int start, int n,
                                   cudaStream_t stream) {
    P2_CUDA_TRY(cudaStreamSynchronize(stream));
    std::vector<uint8_t> out;
    out.reserve(size_t(n) * 720);
    auto grab = [&](const void* src, size_t bytes) {
        const size_t old = out.size();
        out.resize(old + bytes);
        P2_CUDA_TRY(cudaMemcpy(out.data() + old, src, bytes, cudaMemcpyDeviceToHost));
    };
    for (int i = 0; i < n; ++i) {
        const size_t pos = size_t(start + i);
        const size_t slot = pos & size_t(kQsaRawRing - 1);
        const size_t pool = pos >> 2;
        grab(Q.k_pool + pos * 256, 256);
        grab(Q.k_scale + pos * 16, 32);
        grab(Q.v_pool + pos * 256, 256);
        grab(Q.v_scale + pos * 16, 32);
        grab(Q.idx_ring + slot * 64, 64);
        grab(Q.idx_ring_sc + slot * 4, 8);
        grab(Q.idx_pool + pool * 64, 64);
        grab(Q.idx_scale + pool * 4, 8);
    }
    return out;
}

struct DenseEntry {
    std::string name;
    Stat t1, t8;
    double bytes = 0;
};

}  // namespace

int main(int argc, char** argv) {
    std::string model_dir = "models/qwen4-exl3-4.17bpw";
    if (const char* env = std::getenv("Q4_MODEL_DIR")) model_dir = env;
    std::string json_path = "p2a_units.json";
    int iters = 100, warmup = 10;
    bool gdn_only = false;
    const int nthreads = 8;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--json" && i + 1 < argc) json_path = argv[++i];
        else if (a == "--model" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (a == "--warmup" && i + 1 < argc) warmup = std::atoi(argv[++i]);
        else if (a == "--gdn-only") gdn_only = true;
    }

    bool gate_ok = true;
    auto require_gate = [&](const char* what, bool ok) {
        if (!ok) {
            gate_ok = false;
            std::printf("  [GATE FAIL] %s\n", what);
        }
    };

    try {
        // =====================================================================
        // Environment + model schema + full 40-layer GPU load
        // =====================================================================
        int dev = 0;
        cudaDeviceProp prop{};
        P2_CUDA_TRY(cudaGetDeviceProperties(&prop, dev));
        int drv_ver = 0, rt_ver = 0;
        cudaDriverGetVersion(&drv_ver);
        cudaRuntimeGetVersion(&rt_ver);
        std::printf("CitrusMaxima P2a-Part3: host=%s gpu=%s sm_%d%d SMs=%d no_turbo=%d\n",
                    cpu_model_name().c_str(), prop.name, prop.major, prop.minor,
                    prop.multiProcessorCount, read_int_file("/sys/devices/system/cpu/intel_pstate/no_turbo"));
        std::fflush(stdout);

        cudaStream_t stream = nullptr;
        P2_CUDA_TRY(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

        MemInfo mem_before_schema = read_mem_info();
        size_t free_before = 0, total_mem = 0;
        P2_CUDA_TRY(cudaMemGetInfo(&free_before, &total_mem));

        const auto t_schema0 = std::chrono::steady_clock::now();
        Qwen4Model model;
        std::string err;
        if (!load_qwen4_schema(model_dir, model, err)) {
            std::fprintf(stderr, "load_qwen4_schema failed: %s\n", err.c_str());
            return 1;
        }
        const double schema_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_schema0).count();
        MemInfo mem_after_schema = read_mem_info();

        VramPlanConfig vcfg;
        // P5C-1: size the unit-test plan for the full 64K INT8 paged KV cache
        // (512 pages/layer, 1360 B/cell/layer) so the high-offset QSA cases and
        // the planner sizing are exercised directly. hot cap 204 fits cleanly
        // (~0.8 GiB free after load) inside 15.6 GiB.
        vcfg.max_ctx_tokens = 65536;
        vcfg.kv_page_size = 128;
        vcfg.max_seqs = 1;
        vcfg.max_T = 16;
        vcfg.hot_experts_per_layer_cap = 204;
        vcfg.reserve_bytes = 512ull << 20;
        vcfg.usable_vram_bytes = 0;  // use measured free VRAM
        // P5L-3B: model-derived schema fields (4.17bpw: lm_head K=5, EXL3
        // embed; 4.00bpw-sc: lm_head K=6, BF16 embed).
        vcfg.lm_head_bits = model.lm_head.bits;
        vcfg.embed_bf16 = (model.embed.weight_bf16 != nullptr);
        // P5B-4: VramPlanConfig defaults carry the locked dense layout
        // (GDN qkvz Q4_0, GDN out Q5_0, QSA q/k/v Q6_0, QSA o Q5_0), so the
        // unit parity checks exercise the production dense kernels. The FP64
        // references below are put on the same per-32-block weight grid.

        Qwen4Gpu gpu;
        Qwen4LoadStats lstats;
        const auto t_load0 = std::chrono::steady_clock::now();
        if (!load_qwen4_gpu(model, vcfg, gpu, &lstats, err)) {
            std::fprintf(stderr, "load_qwen4_gpu failed: %s\n", err.c_str());
            return 1;
        }
        const double load_wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
        const VramPlan& plan = gpu.plan;
        size_t free_after_load = 0, total_after = 0;
        P2_CUDA_TRY(cudaMemGetInfo(&free_after_load, &total_after));
        MemInfo mem_after_load = read_mem_info();

        bool hot_ok = true;
        for (int il = 0; il < Qwen4Config::kLayers; ++il) {
            const Qwen4LayerGpu& G = gpu.layers[il];
            if (G.hot_count != plan.hot_per_layer || G.cold_count != plan.cold_per_layer) hot_ok = false;
            if (!G.is_gdn) {
                if (G.qsa.slot < 0 || G.qsa.slot >= 10) hot_ok = false;
            }
        }
        require_gate("40-layer hot/cold expert layout", hot_ok);
        require_gate("n_gdn/n_qsa = 30/10", model.n_gdn == 30 && model.n_qsa == 10);
        // P5C-1: 64K INT8 paged KV+indexer + page tables (10 layers x 65536
        // cells x 1360 B + 10 x 512 x 4 B page tables = 891,310,080 B).
        require_gate("planner 64K ctx (65536 tokens, 512 pages)",
                     plan.ctx_tokens == 65536 && plan.kv_pages_per_layer == 512);
        require_gate("planner INT8 KV arena 64K bytes",
                     plan.kv_cache_bytes == 10ull * qsa_layer_kv_bytes(kQsaKvInt8, 65536ull) +
                                            10ull * 512ull * 4ull);

        const uint64_t arenas_alloc = plan.dense_total_bytes + plan.lm_head_bytes + plan.kv_cache_bytes +
                                      plan.gdn_state_bytes + plan.hot_experts_bytes;
        std::printf("Load: schema=%.2fs wall=%.2fs stats.total=%.2fs tensors=%llu dense_K=%d embed=%s lm_head_K=%d hot=%d/%d/layer (%.2f%%) cold=%d/layer\n",
                    schema_s, load_wall_s, lstats.total_s,
                    (unsigned long long)model.total_tensors, model.dense_bits,
                    model.embed.weight_bf16 != nullptr ? "bf16" : "exl3",
                    model.lm_head.bits,
                    plan.hot_per_layer, Qwen4Config::kExperts,
                    100.0 * double(plan.hot_per_layer) / double(Qwen4Config::kExperts),
                    plan.cold_per_layer);
        std::printf("Load breakdown s: plan=%.3f alloc=%.3f dense_pack=%.3f dense_up=%.3f lm_up=%.3f hot_up=%.3f cold_alloc=%.3f cold_pack=%.3f\n",
                    lstats.plan_s, lstats.alloc_s, lstats.dense_pack_s, lstats.dense_upload_s,
                    lstats.lm_upload_s, lstats.hot_upload_s, lstats.cold_alloc_s, lstats.cold_pack_s);
        std::printf("VRAM MiB: free_before=%.1f free_after_load=%.1f delta=%.1f arenas=%.1f (dense=%.1f gdn=%.1f qsa=%.1f shared=%.1f hc=%.1f router=%.1f ple=%.1f lm=%.1f kv=%.1f gdn_state=%.1f hot=%.1f)\n",
                    double(free_before) / 1048576.0, double(free_after_load) / 1048576.0,
                    double(free_before - free_after_load) / 1048576.0, double(arenas_alloc) / 1048576.0,
                    double(plan.dense_total_bytes) / 1048576.0, double(plan.dense_gdn_bytes) / 1048576.0,
                    double(plan.dense_qsa_bytes) / 1048576.0, double(plan.dense_shared_bytes) / 1048576.0,
                    double(plan.dense_hc_bytes) / 1048576.0, double(plan.dense_router_bytes) / 1048576.0,
                    double(plan.dense_ple_bytes) / 1048576.0, double(plan.lm_head_bytes) / 1048576.0,
                    double(plan.kv_cache_bytes) / 1048576.0, double(plan.gdn_state_bytes) / 1048576.0,
                    double(plan.hot_experts_bytes) / 1048576.0);
        std::printf("Host: cold_int8=%.2f GiB pinned=%d ngram_mmap=%.2f GiB embed_mmap=%.1f MiB RSS(after_load)=%.2f GiB VmHWM=%.2f GiB\n",
                    double(gpu.cold_bytes) / 1073741824.0, gpu.cold_pinned ? 1 : 0,
                    double(plan.host_ngram_mmap_bytes) / 1073741824.0,
                    double(plan.host_embed_mmap_bytes) / 1048576.0,
                    double(mem_after_load.rss_kb) / 1048576.0, double(mem_after_load.hwm_kb) / 1048576.0);
        std::fflush(stdout);

        // Host RAM breakdown values
        uint64_t model_shards_bytes = 0;
        for (const auto& f : model.ckpt.files()) model_shards_bytes += f->file_size();
        const uint64_t ngram_file_bytes = model.ngram_file ? model.ngram_file->file_size() : 0;
        const uint64_t ple_weights_mmap_bytes =
            uint64_t(8192) * 2048 * 2 + uint64_t(2048) * 2048 * 2 + uint64_t(8192) * 4 * 2 +
            uint64_t(3) * 8192 * 2;

        // Contexts + test buffers
        DenseScratch dense;
        LmHeadContext lhc;
        RouterSharedScratch rss;
        GdnContext gctx;
        QsaContext qctx;
        QsaContext q4ctx;  // P5F-1: Q4Rot decode/tree/prefill unit-test context
        if (!dense_scratch_init(dense, 16, 4096, stream, err)) throw std::runtime_error(err);
        if (!lm_head_context_init(lhc, 16, stream, err)) throw std::runtime_error(err);
        if (!router_shared_scratch_init(rss, 16, stream, err)) throw std::runtime_error(err);
        if (!gdn_context_init(gctx, 16, stream, err)) throw std::runtime_error(err);
        if (!qsa_context_init(qctx, 16, plan.ctx_tokens, stream, err)) throw std::runtime_error(err);
        if (!qsa_context_init(q4ctx, 16, plan.ctx_tokens, stream, err)) throw std::runtime_error(err);
        q4ctx.kv_mode = kQsaKvQ4Rot;

        float *d_x = nullptr, *d_y = nullptr, *d_proj = nullptr;
        P2_CUDA_TRY(cudaMalloc(&d_x, size_t(16) * 2048 * 4));
        P2_CUDA_TRY(cudaMalloc(&d_y, size_t(16) * 8192 * 4));
        P2_CUDA_TRY(cudaMalloc(&d_proj, size_t(16) * 8192 * 4));
        size_t free_after_ctx = 0;
        P2_CUDA_TRY(cudaMemGetInfo(&free_after_ctx, nullptr));

        // Deterministic inputs, real token IDs
        std::vector<uint32_t> toks_u = load_tokens(
            "bench/eval_corpus.tokens.u32", 16);
        std::vector<int> tok8(toks_u.begin(), toks_u.begin() + 8);
        std::printf("Tokens[8]:");
        for (int t : tok8) std::printf(" %d", t);
        std::printf("\n");

        uint64_t rng = 0x123456789abcdefull;
        std::vector<float> x_host(size_t(16) * 2048);
        for (float& v : x_host) v = det_normalish(rng) * 0.5f;
        P2_CUDA_TRY(cudaMemcpy(d_x, x_host.data(), x_host.size() * 4, cudaMemcpyHostToDevice));
        std::vector<float> h_in(size_t(8) * 8192);
        for (float& v : h_in) v = det_normalish(rng) * 0.5f;
        P2_CUDA_TRY(cudaStreamSynchronize(stream));

        // =====================================================================
        // a) embed_tokens
        // =====================================================================
        std::vector<int> embed_tokens = {tok8[0], tok8[1], tok8[2], tok8[3], tok8[4], 248044, 0, 1};
        std::vector<float> emb_a(size_t(embed_tokens.size()) * 2048);
        std::vector<float> emb_b(size_t(embed_tokens.size()) * 2048);
        std::vector<double> emb_ref(size_t(embed_tokens.size()) * 2048);
        for (size_t k = 0; k < embed_tokens.size(); ++k) {
            const int tok = embed_tokens[k];
            embed_decode_row(model.embed, tok, &emb_a[k * 2048]);
            embed_decode_row(model.embed, tok, &emb_b[k * 2048]);
            ref_embed_decode_row(model, tok, &emb_ref[k * 2048]);
        }
        const Parity emb_par = compare_f64_f32(emb_ref.data(), emb_a.data(), emb_a.size());
        const bool emb_det = std::memcmp(emb_a.data(), emb_b.data(), emb_a.size() * 4) == 0;
        std::vector<float> emb_tmp(2048);
        const Stat emb_cpu = time_cpu(5, 50, [&] { embed_decode_row(model.embed, embed_tokens[0], emb_tmp.data()); });
        require_gate("embed parity cos>0.9999", emb_par.cos > 0.9999);
        require_gate("embed det_2x", emb_det);
        std::printf("UNIT embed_tokens: relL2=%.3g maxabs=%.3g cos=%.9f det=%d cpu=%.2f us\n",
                    emb_par.rel_l2, emb_par.max_abs, emb_par.cos, emb_det ? 1 : 0, emb_cpu.mean_us);

        // =====================================================================
        // b) PLE (hash + ngram decode + projection + conv1d)
        // =====================================================================
        PleContext pc;
        if (!ple_context_init(pc, model, 16, nthreads, err)) throw std::runtime_error(err);
        PleRef pr;
        if (!ple_ref_init(pr, model)) throw std::runtime_error("ple_ref_init failed");
        std::vector<float> ple_a(size_t(8) * 8192), ple_b(size_t(8) * 8192);
        std::vector<double> ple_ref_out(size_t(8) * 8192);
        {
            ple_context_reset(pc);
        }
        const auto t_ple0 = std::chrono::steady_clock::now();
        if (!ple_forward(pc, tok8.data(), 8, h_in.data(), ple_a.data(), 0, err))
            throw std::runtime_error("ple_forward: " + err);
        const double ple_first_call_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ple0).count();
        ple_context_reset(pc);
        if (!ple_forward(pc, tok8.data(), 8, h_in.data(), ple_b.data(), 0, err))
            throw std::runtime_error("ple_forward: " + err);
        if (!ple_ref_forward(pr, tok8.data(), 8, h_in.data(), ple_ref_out.data(), 0, err))
            throw std::runtime_error("ple_ref_forward: " + err);
        const Parity ple_par = compare_f64_f32(ple_ref_out.data(), ple_a.data(), ple_a.size());
        const bool ple_det = std::memcmp(ple_a.data(), ple_b.data(), ple_a.size() * 4) == 0;
        // Delta (u + silu(conv)) parity to ensure the PLE contribution itself matches.
        std::vector<float> ple_delta_got(ple_a.size());
        std::vector<double> ple_delta_ref(ple_a.size());
        for (size_t i = 0; i < ple_a.size(); ++i) {
            ple_delta_got[i] = ple_a[i] - h_in[i];
            ple_delta_ref[i] = ple_ref_out[i] - double(h_in[i]);
        }
        const Parity ple_delta_par = compare_f64_f32(ple_delta_ref.data(), ple_delta_got.data(), ple_delta_got.size());

        // T=2 prefix then T=1 continuation (chunked state/history check).
        std::vector<float> ple_pref_a(size_t(2) * 8192), ple_pref_b(size_t(2) * 8192);
        std::vector<double> ple_pref_ref(size_t(2) * 8192);
        std::vector<float> ple_t1_a(8192), ple_t1_b(8192);
        std::vector<double> ple_t1_ref(8192);
        {
            ple_context_reset(pc);
            if (!ple_forward(pc, tok8.data(), 2, h_in.data(), ple_pref_a.data(), 0, err))
                throw std::runtime_error("ple_forward prefix: " + err);
            if (!ple_forward(pc, &tok8[2], 1, &h_in[2 * 8192], ple_t1_a.data(), 2, err))
                throw std::runtime_error("ple_forward t1: " + err);
            ple_context_reset(pc);
            if (!ple_forward(pc, tok8.data(), 2, h_in.data(), ple_pref_b.data(), 0, err))
                throw std::runtime_error("ple_forward prefix: " + err);
            if (!ple_forward(pc, &tok8[2], 1, &h_in[2 * 8192], ple_t1_b.data(), 2, err))
                throw std::runtime_error("ple_forward t1: " + err);
            ple_ref_reset(pr);
            if (!ple_ref_forward(pr, tok8.data(), 2, h_in.data(), ple_pref_ref.data(), 0, err))
                throw std::runtime_error("ple_ref prefix: " + err);
            if (!ple_ref_forward(pr, &tok8[2], 1, &h_in[2 * 8192], ple_t1_ref.data(), 2, err))
                throw std::runtime_error("ple_ref t1: " + err);
        }
        const Parity ple_t1_par = compare_f64_f32(ple_t1_ref.data(), ple_t1_a.data(), 8192);
        const bool ple_t1_det = std::memcmp(ple_t1_a.data(), ple_t1_b.data(), 8192 * 4) == 0;
        require_gate("PLE T=8 cos>0.9999", ple_par.cos > 0.9999);
        require_gate("PLE delta cos>0.9999", ple_delta_par.cos > 0.9999);
        require_gate("PLE det_2x", ple_det);
        require_gate("PLE T=1 continuation cos>0.9999", ple_t1_par.cos > 0.9999);
        require_gate("PLE T=1 det_2x", ple_t1_det);
        std::printf("UNIT PLE T=8: relL2=%.3g cos=%.9f delta_cos=%.9f det=%d first=%.1f ms; T=1cont relL2=%.3g cos=%.9f det=%d\n",
                    ple_par.rel_l2, ple_par.cos, ple_delta_par.cos, ple_det ? 1 : 0, ple_first_call_ms,
                    ple_t1_par.rel_l2, ple_t1_par.cos, ple_t1_det ? 1 : 0);
        // PLE CPU timings (warm; cache state evolves but cost is steady).
        ple_context_reset(pc);
        std::vector<float> ple_tmp(16 * 8192);
        const Stat ple_cpu_t8 = time_cpu(2, 10, [&] {
            int pos = int(pc.seq_len);
            ple_forward(pc, tok8.data(), 8, h_in.data(), ple_tmp.data(), pos, err);
        });
        ple_context_reset(pc);
        const Stat ple_cpu_t1 = time_cpu(2, 10, [&] {
            int pos = int(pc.seq_len);
            ple_forward(pc, tok8.data(), 1, h_in.data(), ple_tmp.data(), pos, err);
        });
        std::printf("PLE CPU warm: T=1 %.1f us, T=8 %.1f us\n", ple_cpu_t1.mean_us, ple_cpu_t8.mean_us);
        std::fflush(stdout);

        // =====================================================================
        // c) GDN layer 0 (T=1, T=8, T=4+T=4, FP32 recurrent state)
        // =====================================================================
        GdnRef gref;
        if (!gdn_ref_load(model, 0, gref, nthreads, err)) throw std::runtime_error(err);
        GdnLayerGpu& G0 = gpu.layers[0].gdn;
        // P5B-4: match the deployed dense weight grid (qkv+z share qkvz.quant).
        apply_dense_ref_quant(gref.qkv, G0.qkvz.quant);
        apply_dense_ref_quant(gref.z, G0.qkvz.quant);
        apply_dense_ref_quant(gref.out, G0.out.quant);
        require_gate("dense packed reconstruct gdn_qkv matches ref grid",
                     check_gpu_dense_pack("gdn_qkv", G0.qkv, gref.qkv) < 1e-3);
        require_gate("dense packed reconstruct gdn_z matches ref grid",
                     check_gpu_dense_pack("gdn_z", G0.z, gref.z) < 1e-3);
        require_gate("dense packed reconstruct gdn_out matches ref grid",
                     check_gpu_dense_pack("gdn_out", G0.out, gref.out) < 1e-3);
        auto zero_gdn = [&] {
            P2_CUDA_TRY(cudaMemset(G0.rec_state, 0, size_t(32) * 128 * 128 * 4));
            P2_CUDA_TRY(cudaMemset(G0.conv_state, 0, size_t(3) * 8192 * 4));
        };
        struct GdnRun {
            std::vector<float> y;
            std::vector<float> rec;
            std::vector<float> conv;
        };
        auto run_gdn = [&](int T, const float* x_dev) {
            zero_gdn();
            gdn_forward_launch(G0, x_dev, T, gctx, dense, d_y, stream);
            P2_CUDA_TRY(cudaStreamSynchronize(stream));
            GdnRun r;
            r.y.resize(size_t(T) * 2048);
            r.rec.resize(size_t(32) * 128 * 128);
            r.conv.resize(size_t(3) * 8192);
            P2_CUDA_TRY(cudaMemcpy(r.y.data(), d_y, r.y.size() * 4, cudaMemcpyDeviceToHost));
            P2_CUDA_TRY(cudaMemcpy(r.rec.data(), G0.rec_state, r.rec.size() * 4, cudaMemcpyDeviceToHost));
            P2_CUDA_TRY(cudaMemcpy(r.conv.data(), G0.conv_state, r.conv.size() * 4, cudaMemcpyDeviceToHost));
            return r;
        };
        const GdnRun gdn_t1a = run_gdn(1, d_x);
        const GdnRun gdn_t1b = run_gdn(1, d_x);
        gdn_ref_reset(gref);
        std::vector<double> gdn_yref_t1(2048);
        gdn_ref_forward(gref, x_host.data(), 1, gdn_yref_t1.data(), nthreads);
        const Parity gdn_par_t1 = compare_f64_f32(gdn_yref_t1.data(), gdn_t1a.y.data(), 2048);
        const bool gdn_det_t1 = std::memcmp(gdn_t1a.y.data(), gdn_t1b.y.data(), 2048 * 4) == 0 &&
                                std::memcmp(gdn_t1a.rec.data(), gdn_t1b.rec.data(), gdn_t1a.rec.size() * 4) == 0 &&
                                std::memcmp(gdn_t1a.conv.data(), gdn_t1b.conv.data(), gdn_t1a.conv.size() * 4) == 0;
        const Parity gdn_state_rec_t1 = compare_f64_f32(gref.rec_state.data(), gdn_t1a.rec.data(), gdn_t1a.rec.size());
        const Parity gdn_state_conv_t1 = compare_f64_f32(gref.conv_state.data(), gdn_t1a.conv.data(), gdn_t1a.conv.size());

        const GdnRun gdn_t8a = run_gdn(8, d_x);
        const GdnRun gdn_t8b = run_gdn(8, d_x);
        gdn_ref_reset(gref);
        std::vector<double> gdn_yref_t8(size_t(8) * 2048);
        gdn_ref_forward(gref, x_host.data(), 8, gdn_yref_t8.data(), nthreads);
        const Parity gdn_par_t8 = compare_f64_f32(gdn_yref_t8.data(), gdn_t8a.y.data(), gdn_yref_t8.size());
        const bool gdn_det_t8 = std::memcmp(gdn_t8a.y.data(), gdn_t8b.y.data(), gdn_t8a.y.size() * 4) == 0 &&
                                std::memcmp(gdn_t8a.rec.data(), gdn_t8b.rec.data(), gdn_t8a.rec.size() * 4) == 0 &&
                                std::memcmp(gdn_t8a.conv.data(), gdn_t8b.conv.data(), gdn_t8a.conv.size() * 4) == 0;
        const Parity gdn_state_rec_t8 = compare_f64_f32(gref.rec_state.data(), gdn_t8a.rec.data(), gdn_t8a.rec.size());
        const Parity gdn_state_conv_t8 = compare_f64_f32(gref.conv_state.data(), gdn_t8a.conv.data(), gdn_t8a.conv.size());

        // T=4+T=4 chunked recurrence continuity.
        auto run_gdn_t4t4 = [&]() {
            zero_gdn();
            gdn_forward_launch(G0, d_x, 4, gctx, dense, d_y, stream);
            gdn_forward_launch(G0, d_x + size_t(4) * 2048, 4, gctx, dense, d_y, stream);
            P2_CUDA_TRY(cudaStreamSynchronize(stream));
            std::vector<float> y(size_t(4) * 2048);
            P2_CUDA_TRY(cudaMemcpy(y.data(), d_y, y.size() * 4, cudaMemcpyDeviceToHost));
            return y;
        };
        const std::vector<float> gdn_44a = run_gdn_t4t4();
        const std::vector<float> gdn_44b = run_gdn_t4t4();
        gdn_ref_reset(gref);
        std::vector<double> gdn_44ref(8 * 2048);
        gdn_ref_forward(gref, x_host.data(), 4, gdn_44ref.data(), nthreads);
        gdn_ref_forward(gref, x_host.data() + 4 * 2048, 4, gdn_44ref.data() + 4 * 2048, nthreads);
        const Parity gdn_par_44 = compare_f64_f32(gdn_44ref.data() + 4 * 2048, gdn_44a.data(), gdn_44a.size());
        const bool gdn_det_44 = std::memcmp(gdn_44a.data(), gdn_44b.data(), gdn_44a.size() * 4) == 0;
        // P5A-Core chunk invariance: GDN split across T=1/2/4 calls must match
        // the single T=8 call (relL2 < 1e-4), including recurrent + conv state.
        double gdn_chunk_max_rel = 0.0;
        {
            auto run_chunked = [&](int C) {
                zero_gdn();
                std::vector<float> yall(size_t(8) * 2048);
                for (int s = 0; s < 8; s += C) {
                    gdn_forward_launch(G0, d_x + size_t(s) * 2048, C, gctx, dense, d_y, stream);
                    P2_CUDA_TRY(cudaStreamSynchronize(stream));
                    P2_CUDA_TRY(cudaMemcpy(yall.data() + size_t(s) * 2048, d_y,
                                           size_t(C) * 2048 * 4, cudaMemcpyDeviceToHost));
                }
                return yall;
            };
            std::vector<double> ref8(gdn_t8a.y.begin(), gdn_t8a.y.end());
            for (int C : {1, 2, 4}) {
                const std::vector<float> yc = run_chunked(C);
                const Parity p = compare_f64_f32(ref8.data(), yc.data(), yc.size());
                gdn_chunk_max_rel = std::max(gdn_chunk_max_rel, p.rel_l2);
            }
            zero_gdn();
            gdn_forward_launch(G0, d_x, 4, gctx, dense, d_y, stream);
            gdn_forward_launch(G0, d_x + size_t(4) * 2048, 4, gctx, dense, d_y, stream);
            P2_CUDA_TRY(cudaStreamSynchronize(stream));
            std::vector<float> y44(size_t(4) * 2048), rec44(size_t(32) * 128 * 128),
                conv44(size_t(3) * 8192);
            P2_CUDA_TRY(cudaMemcpy(y44.data(), d_y, y44.size() * 4, cudaMemcpyDeviceToHost));
            P2_CUDA_TRY(cudaMemcpy(rec44.data(), G0.rec_state, rec44.size() * 4, cudaMemcpyDeviceToHost));
            P2_CUDA_TRY(cudaMemcpy(conv44.data(), G0.conv_state, conv44.size() * 4, cudaMemcpyDeviceToHost));
            std::vector<double> rec8(gdn_t8a.rec.begin(), gdn_t8a.rec.end());
            std::vector<double> conv8(gdn_t8a.conv.begin(), gdn_t8a.conv.end());
            std::vector<double> y8tail(gdn_t8a.y.begin() + 4 * 2048, gdn_t8a.y.end());
            const Parity py = compare_f64_f32(y8tail.data(), y44.data(), y44.size());
            const Parity pr = compare_f64_f32(rec8.data(), rec44.data(), rec44.size());
            const Parity pc = compare_f64_f32(conv8.data(), conv44.data(), conv44.size());
            gdn_chunk_max_rel = std::max(gdn_chunk_max_rel, py.rel_l2);
            gdn_chunk_max_rel = std::max(gdn_chunk_max_rel, pr.rel_l2);
            gdn_chunk_max_rel = std::max(gdn_chunk_max_rel, pc.rel_l2);
            std::printf("UNIT GDN T4+T4 vs T8: y relL2=%.3g | rec relL2=%.3g | conv relL2=%.3g\n",
                        py.rel_l2, pr.rel_l2, pc.rel_l2);
        }
        require_gate("GDN T=1 cos>0.9998", gdn_par_t1.cos > kQ8CosGate);
        require_gate("GDN chunk invariance relL2<1e-4", gdn_chunk_max_rel < 1e-4);
        require_gate("GDN T=1 det_2x", gdn_det_t1);
        require_gate("GDN T=8 cos>0.9998", gdn_par_t8.cos > kQ8CosGate);
        require_gate("GDN T=8 det_2x", gdn_det_t8);
        require_gate("GDN T=4+T=4 cos>0.9998", gdn_par_44.cos > kQ8CosGate);
        require_gate("GDN state rec cos>0.9999", gdn_state_rec_t8.cos > 0.9999);
        require_gate("GDN state conv cos>0.9999", gdn_state_conv_t8.cos > 0.9999);
        std::printf("UNIT GDN0 T=1: relL2=%.3g cos=%.9f det=%d | T=8: relL2=%.3g cos=%.9f det=%d | T4+T4 relL2=%.3g det=%d\n",
                    gdn_par_t1.rel_l2, gdn_par_t1.cos, gdn_det_t1 ? 1 : 0,
                    gdn_par_t8.rel_l2, gdn_par_t8.cos, gdn_det_t8 ? 1 : 0,
                    gdn_par_44.rel_l2, gdn_det_44 ? 1 : 0);
        std::printf("UNIT GDN0 state T=8: rec relL2=%.3g cos=%.9f | conv relL2=%.3g cos=%.9f\n",
                    gdn_state_rec_t8.rel_l2, gdn_state_rec_t8.cos,
                    gdn_state_conv_t8.rel_l2, gdn_state_conv_t8.cos);
        std::fflush(stdout);
        // P5B-3A/5 0-ULP GDN tree forward vs root-commit rollback regression.
        {
            // T=8 DFS-preorder tree, 5-node winning path [0,1,2,3,4] (depth
            // 0..4), sibling loser node 5 (child of 3) and loser branch 6->7
            // (child of 1): exercises both branch save slots and load slots.
            //  (a) one branching tree forward + gdn_rollback_restore_tree_launch
            //      (produced = 1, 2, 4, 5) must be 0-ULP bit-identical
            //      (memcmp == 0) to a contiguous linear T=produced forward on
            //      the winning tokens, for both rec_state and conv_state from
            //      a non-zero state. produced == 1 is the k_acc == 0 root-only
            //      path (restore launches nothing; root commit must be exact);
            //  (a2) chain T=8 (produced == 8 == full acceptance) replays nodes
            //      1..7 from the root-committed state;
            //  (b) split rounds 2 + 3: linear T=2 commit, then branching tree
            //      forward (winning path 0..2) + tree rollback restore must
            //      match the same T=5 linear reference state bit-exactly;
            //  (c) linear rollback path: T=5 forward with rollback_save +
            //      snapshot, then gdn_rollback_restore_launch(3) must match a
            //      contiguous linear T=3 forward bit-exactly.
            TreeMeta tm{};
            tm.start = 128;
            tm.T = 8;
            const int parent[8] = {-1, 0, 1, 2, 3, 3, 1, 6};
            const uint8_t depth[8] = {0, 1, 2, 3, 4, 4, 2, 3};
            const int8_t save_slot[8] = {-1, 0, -1, 1, -1, -1, -1, -1};
            const int8_t load_slot[8] = {-1, -1, -1, -1, -1, 1, 0, -1};
            for (int t = 0; t < 8; ++t) {
                tm.pos[t] = tm.start + int(depth[t]);
                tm.depth[t] = depth[t];
                tm.parent[t] = parent[t] < 0 ? uint8_t(255) : uint8_t(parent[t]);
                tm.save_slot[t] = save_slot[t];
                tm.load_slot[t] = load_slot[t];
                int m = 0, u = t;
                while (u >= 0) { m |= (1 << u); u = parent[u]; }
                tm.mask[t] = uint16_t(m);
            }
            // Chain T=8 tree for produced == 8 (full acceptance): node t has
            // depth t, parent t-1, no branch slots.
            TreeMeta ctm{};
            ctm.start = 192;
            ctm.T = 8;
            for (int t = 0; t < 8; ++t) {
                ctm.pos[t] = ctm.start + t;
                ctm.depth[t] = uint8_t(t);
                ctm.parent[t] = t == 0 ? uint8_t(255) : uint8_t(t - 1);
                ctm.save_slot[t] = -1;
                ctm.load_slot[t] = -1;
                ctm.mask[t] = uint16_t((1u << (t + 1)) - 1u);
            }
            TreeMeta* d_tm = nullptr;
            TreeMeta* d_ctm = nullptr;
            P2_CUDA_TRY(cudaMalloc(&d_tm, sizeof(TreeMeta)));
            P2_CUDA_TRY(cudaMalloc(&d_ctm, sizeof(TreeMeta)));
            P2_CUDA_TRY(cudaMemcpy(d_tm, &tm, sizeof(TreeMeta), cudaMemcpyHostToDevice));
            P2_CUDA_TRY(cudaMemcpy(d_ctm, &ctm, sizeof(TreeMeta), cudaMemcpyHostToDevice));

            std::vector<float> rec_init(size_t(32) * 128 * 128), conv_init(size_t(3) * 8192);
            {
                uint64_t rng = 0x5eed1234abcdefull;
                for (float& v : rec_init) v = det_normalish(rng) * 0.05f;
                for (float& v : conv_init) v = det_normalish(rng) * 0.25f;
            }
            auto set_state = [&](const std::vector<float>& rec, const std::vector<float>& conv) {
                P2_CUDA_TRY(cudaMemcpy(G0.rec_state, rec.data(), rec.size() * 4,
                                       cudaMemcpyHostToDevice));
                P2_CUDA_TRY(cudaMemcpy(G0.conv_state, conv.data(), conv.size() * 4,
                                       cudaMemcpyHostToDevice));
            };
            auto get_state = [&](std::vector<float>& rec, std::vector<float>& conv) {
                P2_CUDA_TRY(cudaStreamSynchronize(stream));
                rec.resize(rec_init.size());
                conv.resize(conv_init.size());
                P2_CUDA_TRY(cudaMemcpy(rec.data(), G0.rec_state, rec.size() * 4,
                                       cudaMemcpyDeviceToHost));
                P2_CUDA_TRY(cudaMemcpy(conv.data(), G0.conv_state, conv.size() * 4,
                                       cudaMemcpyDeviceToHost));
            };
            auto max_abs_ff = [](const std::vector<float>& a, const std::vector<float>& b) {
                float mx = 0.0f;
                for (size_t i = 0; i < a.size(); ++i) {
                    const float d = std::fabs(a[i] - b[i]);
                    if (d > mx) mx = d;
                }
                return mx;
            };
            // Tree row 0..4 = winning tokens x_host[0..4]; rows 5..7 = loser
            // branch tokens x_host[5..7].
            std::vector<float> tree_a_x(x_host.begin(), x_host.begin() + size_t(8) * 2048);
            // Split-round tree for tokens 2..4 on winning path 0..2; branches
            // 3..7 perturbed with other tokens (x5, x6, x7, x0, x1).
            std::vector<float> tree_b_x(size_t(8) * 2048);
            for (int t = 0; t < 3; ++t)
                std::memcpy(tree_b_x.data() + size_t(t) * 2048,
                            x_host.data() + size_t(2 + t) * 2048, 2048 * 4);
            {
                const int src_rows[5] = {5, 6, 7, 0, 1};
                for (int t = 3; t < 8; ++t)
                    std::memcpy(tree_b_x.data() + size_t(t) * 2048,
                                x_host.data() + size_t(src_rows[t - 3]) * 2048, 2048 * 4);
            }
            float* d_tree_a_x = nullptr;
            float* d_tree_b_x = nullptr;
            P2_CUDA_TRY(cudaMalloc(&d_tree_a_x, tree_a_x.size() * 4));
            P2_CUDA_TRY(cudaMalloc(&d_tree_b_x, tree_b_x.size() * 4));
            P2_CUDA_TRY(cudaMemcpy(d_tree_a_x, tree_a_x.data(), tree_a_x.size() * 4,
                                   cudaMemcpyHostToDevice));
            P2_CUDA_TRY(cudaMemcpy(d_tree_b_x, tree_b_x.data(), tree_b_x.size() * 4,
                                   cudaMemcpyHostToDevice));

            // Linear references from the same non-zero initial state.
            std::vector<float> rec_ref1, conv_ref1, rec_ref2, conv_ref2;
            std::vector<float> rec_ref3, conv_ref3, rec_ref4, conv_ref4;
            std::vector<float> rec_ref5, conv_ref5, rec_ref8, conv_ref8;
            auto linear_ref = [&](int T, std::vector<float>& rec, std::vector<float>& conv) {
                set_state(rec_init, conv_init);
                gdn_forward_launch(G0, d_x, T, gctx, dense, d_y, stream);
                get_state(rec, conv);
            };
            linear_ref(1, rec_ref1, conv_ref1);
            linear_ref(2, rec_ref2, conv_ref2);
            linear_ref(3, rec_ref3, conv_ref3);
            linear_ref(4, rec_ref4, conv_ref4);
            linear_ref(5, rec_ref5, conv_ref5);
            linear_ref(8, rec_ref8, conv_ref8);

            // P5B-5 tree rollback state: tree mode allocates NO rec/conv
            // snapshot buffers (62.8 MiB freed); legacy linear gets its own.
            GdnRollbackState rb;
            if (!gdn_rollback_init(rb, gpu, stream, err, 0, 8))
                throw std::runtime_error(err);
            const bool tree_no_snap = (rb.rec_snap == nullptr && rb.conv_snap == nullptr);
            require_gate("GDN tree rollback no snapshot buffers", tree_no_snap);
            float* tree_save = rb.token_save;  // layer 0 slot = first stride

            struct TreeCheck {
                bool rec = false, conv = false;
                float rec_mx = 0.0f, conv_mx = 0.0f;
            };
            auto run_tree_path = [&](const TreeMeta* d_meta, const float* d_xin,
                                     int produced, const std::vector<float>& rec_ref,
                                     const std::vector<float>& conv_ref) -> TreeCheck {
                set_state(rec_init, conv_init);
                gdn_forward_tree_launch(G0, d_xin, 8, gctx, dense, d_y, stream, d_meta,
                                        tree_save);
                RollbackPath win;
                win.produced = produced;
                for (int i = 0; i < produced; ++i) win.node[i] = i;
                gdn_rollback_restore_tree_launch(rb, win, stream);
                std::vector<float> rec, conv;
                get_state(rec, conv);
                TreeCheck c;
                c.rec = std::memcmp(rec.data(), rec_ref.data(), rec.size() * 4) == 0;
                c.conv = std::memcmp(conv.data(), conv_ref.data(), conv.size() * 4) == 0;
                c.rec_mx = max_abs_ff(rec, rec_ref);
                c.conv_mx = max_abs_ff(conv, conv_ref);
                return c;
            };
            // (a) produced = 1 (root-only, k_acc == 0), 2, 4, 5 on the
            // branching tree; (a2) produced = 8 on the chain tree.
            const TreeCheck tchk1 = run_tree_path(d_tm, d_tree_a_x, 1, rec_ref1, conv_ref1);
            const TreeCheck tchk2 = run_tree_path(d_tm, d_tree_a_x, 2, rec_ref2, conv_ref2);
            const TreeCheck tchk4 = run_tree_path(d_tm, d_tree_a_x, 4, rec_ref4, conv_ref4);
            const TreeCheck tchk5 = run_tree_path(d_tm, d_tree_a_x, 5, rec_ref5, conv_ref5);
            const TreeCheck tchk8 = run_tree_path(d_ctm, d_tree_a_x, 8, rec_ref8, conv_ref8);

            // (b) Split rounds 2 + 3: linear T=2 commit, then branching tree
            // T=8 forward + rollback to 3-node path 0..2.
            set_state(rec_init, conv_init);
            gdn_forward_launch(G0, d_x, 2, gctx, dense, d_y, stream);
            gdn_forward_tree_launch(G0, d_tree_b_x, 8, gctx, dense, d_y, stream, d_tm,
                                    tree_save);
            RollbackPath win3;
            win3.produced = 3;
            for (int i = 0; i < 3; ++i) win3.node[i] = i;
            gdn_rollback_restore_tree_launch(rb, win3, stream);
            std::vector<float> rec_b, conv_b;
            get_state(rec_b, conv_b);
            const bool tree_b_rec =
                std::memcmp(rec_b.data(), rec_ref5.data(), rec_b.size() * 4) == 0;
            const bool tree_b_conv =
                std::memcmp(conv_b.data(), conv_ref5.data(), conv_b.size() * 4) == 0;
            const float tree_b_rec_mx = max_abs_ff(rec_b, rec_ref5);
            const float tree_b_conv_mx = max_abs_ff(conv_b, conv_ref5);

            gdn_rollback_free(rb);

            // (c) Linear rollback path (legacy chain mode): T=5 forward with
            // rollback_save + snapshot, then restore(3) vs linear T=3 ref.
            GdnRollbackState rb_lin;
            if (!gdn_rollback_init(rb_lin, gpu, stream, err)) throw std::runtime_error(err);
            float* lin_save = rb_lin.token_save;
            set_state(rec_init, conv_init);
            gdn_rollback_snapshot_launch(rb_lin, stream);
            gdn_forward_launch(G0, d_x, 5, gctx, dense, d_y, stream, lin_save, 5);
            gdn_rollback_restore_launch(rb_lin, 3, stream);
            std::vector<float> rec_c, conv_c;
            get_state(rec_c, conv_c);
            const bool lin_rec =
                std::memcmp(rec_c.data(), rec_ref3.data(), rec_c.size() * 4) == 0;
            const bool lin_conv =
                std::memcmp(conv_c.data(), conv_ref3.data(), conv_c.size() * 4) == 0;
            const float lin_rec_mx = max_abs_ff(rec_c, rec_ref3);
            const float lin_conv_mx = max_abs_ff(conv_c, conv_ref3);
            gdn_rollback_free(rb_lin);

            // P5H-1: WY compact-factor tree output parity vs serial linear
            // forward (equivalent to the tree's winning path). Compare both
            // raw pre-out_proj gctx.outv and post-out_proj y for chain8 and
            // branch5; every device->host copy is preceded by a stream sync.
            {
                auto load_buf = [&](const float* dev, size_t n) {
                    P2_CUDA_TRY(cudaStreamSynchronize(stream));
                    std::vector<float> h(n);
                    P2_CUDA_TRY(cudaMemcpy(h.data(), dev, n * 4, cudaMemcpyDeviceToHost));
                    return h;
                };
                auto parvec = [](const std::vector<float>& a, const std::vector<float>& b) {
                    double diff2 = 0, ref2 = 0, n2 = 0, dot = 0, mx = 0;
                    for (size_t i = 0; i < a.size(); ++i) {
                        double r = double(a[i]), g = double(b[i]);
                        double d = g - r;
                        diff2 += d * d; ref2 += r * r; n2 += g * g; dot += g * r;
                        mx = std::max(mx, std::fabs(d));
                    }
                    Parity p;
                    p.rel_l2 = ref2 > 0 ? std::sqrt(diff2 / ref2) : std::sqrt(diff2);
                    p.max_abs = mx;
                    p.cos = (n2 > 0 && ref2 > 0) ? dot / std::sqrt(n2 * ref2) : 1.0;
                    return p;
                };
                auto run_serial = [&](int T) {
                    set_state(rec_init, conv_init);
                    gdn_forward_launch(G0, d_x, T, gctx, dense, d_y, stream);
                    std::vector<float> y = load_buf(d_y, size_t(T) * 2048);
                    std::vector<float> ov = load_buf(gctx.outv, size_t(T) * 4096);
                    return std::make_pair(std::move(ov), std::move(y));
                };
                auto run_tree = [&](const TreeMeta* meta, int T) {
                    set_state(rec_init, conv_init);
                    gdn_forward_tree_launch(G0, d_tree_a_x, 8, gctx, dense, d_y, stream, meta,
                                            nullptr);
                    std::vector<float> y = load_buf(d_y, size_t(T) * 2048);
                    std::vector<float> ov = load_buf(gctx.outv, size_t(T) * 4096);
                    return std::make_pair(std::move(ov), std::move(y));
                };
                const auto c_ser = run_serial(8);
                const auto c_tree = run_tree(d_ctm, 8);
                const auto b_ser = run_serial(5);
                const auto b_tree = run_tree(d_tm, 5);
                const Parity c_ov = parvec(c_ser.first, c_tree.first);
                const Parity c_y = parvec(c_ser.second, c_tree.second);
                const Parity b_ov = parvec(b_ser.first, b_tree.first);
                const Parity b_y = parvec(b_ser.second, b_tree.second);
                std::printf("UNIT P5H1 WY tree parity: chain8 outv relL2=%.6g cos=%.9f maxabs=%.3g | "
                            "chain8 y relL2=%.6g cos=%.9f maxabs=%.3g | branch5 outv relL2=%.6g "
                            "cos=%.9f maxabs=%.3g | branch5 y relL2=%.6g cos=%.9f maxabs=%.3g\n",
                            c_ov.rel_l2, c_ov.cos, c_ov.max_abs, c_y.rel_l2, c_y.cos,
                            c_y.max_abs, b_ov.rel_l2, b_ov.cos, b_ov.max_abs, b_y.rel_l2,
                            b_y.cos, b_y.max_abs);
                require_gate("P5H1 chain8 outv relL2<1e-4", c_ov.rel_l2 < 1e-4);
                require_gate("P5H1 chain8 outv cos>0.999999", c_ov.cos > 0.999999);
                require_gate("P5H1 chain8 y relL2<1e-4", c_y.rel_l2 < 1e-4);
                require_gate("P5H1 chain8 y cos>0.999999", c_y.cos > 0.999999);
                require_gate("P5H1 branch5 outv relL2<1e-4", b_ov.rel_l2 < 1e-4);
                require_gate("P5H1 branch5 outv cos>0.999999", b_ov.cos > 0.999999);
                require_gate("P5H1 branch5 y relL2<1e-4", b_y.rel_l2 < 1e-4);
                require_gate("P5H1 branch5 y cos>0.999999", b_y.cos > 0.999999);
            }
            cudaFree(d_tm);
            cudaFree(d_ctm);
            cudaFree(d_tree_a_x);
            cudaFree(d_tree_b_x);

            require_gate("GDN tree rollback 0-ULP rec_state", tchk5.rec);
            require_gate("GDN tree rollback 0-ULP conv_state", tchk5.conv);
            require_gate("GDN tree root-only produced=1 0-ULP rec_state", tchk1.rec);
            require_gate("GDN tree root-only produced=1 0-ULP conv_state", tchk1.conv);
            require_gate("GDN tree produced=2 0-ULP rec_state", tchk2.rec);
            require_gate("GDN tree produced=2 0-ULP conv_state", tchk2.conv);
            require_gate("GDN tree produced=4 0-ULP rec_state", tchk4.rec);
            require_gate("GDN tree produced=4 0-ULP conv_state", tchk4.conv);
            require_gate("GDN tree produced=8 0-ULP rec_state", tchk8.rec);
            require_gate("GDN tree produced=8 0-ULP conv_state", tchk8.conv);
            require_gate("GDN tree 2+3 split rollback 0-ULP rec_state", tree_b_rec);
            require_gate("GDN tree 2+3 split rollback 0-ULP conv_state", tree_b_conv);
            require_gate("GDN linear rollback 0-ULP rec_state", lin_rec);
            require_gate("GDN linear rollback 0-ULP conv_state", lin_conv);
            std::printf("UNIT GDN 0-ULP rollback: p1 rec=%d(%.3g) conv=%d(%.3g) | "
                        "p2 rec=%d(%.3g) conv=%d(%.3g) | p4 rec=%d(%.3g) conv=%d(%.3g) | "
                        "p5 rec=%d(%.3g) conv=%d(%.3g) | p8 rec=%d(%.3g) conv=%d(%.3g) | "
                        "split2+3 rec=%d(%.3g) conv=%d(%.3g) | linear3 rec=%d(%.3g) "
                        "conv=%d(%.3g) | no_snap=%d\n",
                        tchk1.rec ? 1 : 0, tchk1.rec_mx, tchk1.conv ? 1 : 0, tchk1.conv_mx,
                        tchk2.rec ? 1 : 0, tchk2.rec_mx, tchk2.conv ? 1 : 0, tchk2.conv_mx,
                        tchk4.rec ? 1 : 0, tchk4.rec_mx, tchk4.conv ? 1 : 0, tchk4.conv_mx,
                        tchk5.rec ? 1 : 0, tchk5.rec_mx, tchk5.conv ? 1 : 0, tchk5.conv_mx,
                        tchk8.rec ? 1 : 0, tchk8.rec_mx, tchk8.conv ? 1 : 0, tchk8.conv_mx,
                        tree_b_rec ? 1 : 0, tree_b_rec_mx,
                        tree_b_conv ? 1 : 0, tree_b_conv_mx, lin_rec ? 1 : 0,
                        lin_rec_mx, lin_conv ? 1 : 0, lin_conv_mx, tree_no_snap ? 1 : 0);
            std::fflush(stdout);
        }
        // P5B-3B-1: fused GDN qkvz packed GEMM parity vs two separate qkv/z
        // packed GEMMs over the contiguous [12288,2048] layout (bit-exact).
        {
            bool qkvz_ok[3] = {false, false, false};
            const int Ts[3] = {1, 8, 16};
            std::vector<float> ref_qkv, ref_z, got_qkv, got_z;
            for (int ti = 0; ti < 3; ++ti) {
                const int T = Ts[ti];
                q8_quantize_launch(d_x, T, Qwen4Config::kHidden, dense, stream);
                q8_gemm_launch(G0.qkv, T, dense, d_y, stream);
                q8_gemm_launch(G0.z, T, dense, d_proj, stream);
                P2_CUDA_TRY(cudaStreamSynchronize(stream));
                ref_qkv.resize(size_t(T) * Qwen4Config::kGdnConvDim);
                ref_z.resize(size_t(T) * Qwen4Config::kGdnValueDim);
                P2_CUDA_TRY(cudaMemcpy(ref_qkv.data(), d_y, ref_qkv.size() * 4,
                                       cudaMemcpyDeviceToHost));
                P2_CUDA_TRY(cudaMemcpy(ref_z.data(), d_proj, ref_z.size() * 4,
                                       cudaMemcpyDeviceToHost));
                q8_gemm_packed_qkvz_launch(G0.qkvz, Qwen4Config::kGdnConvDim,
                                           Qwen4Config::kGdnValueDim, gctx.qkv, gctx.z, T,
                                           dense, stream);
                P2_CUDA_TRY(cudaStreamSynchronize(stream));
                got_qkv.resize(ref_qkv.size());
                got_z.resize(ref_z.size());
                P2_CUDA_TRY(cudaMemcpy(got_qkv.data(), gctx.qkv, got_qkv.size() * 4,
                                       cudaMemcpyDeviceToHost));
                P2_CUDA_TRY(cudaMemcpy(got_z.data(), gctx.z, got_z.size() * 4,
                                       cudaMemcpyDeviceToHost));
                qkvz_ok[ti] = std::memcmp(ref_qkv.data(), got_qkv.data(), ref_qkv.size() * 4) == 0 &&
                              std::memcmp(ref_z.data(), got_z.data(), ref_z.size() * 4) == 0;
            }
            require_gate("qkvz T=1 packed GEMM parity bit-exact", qkvz_ok[0]);
            require_gate("qkvz T=8 packed GEMM parity bit-exact", qkvz_ok[1]);
            require_gate("qkvz T=16 packed GEMM parity bit-exact", qkvz_ok[2]);
            std::printf("UNIT qkvz parity: T1=%d T8=%d T16=%d (bit-exact vs qkv+z GEMMs)\n",
                        qkvz_ok[0] ? 1 : 0, qkvz_ok[1] ? 1 : 0, qkvz_ok[2] ? 1 : 0);
            std::fflush(stdout);
        }
        // P5B-4: bit-exact packed sub-8-bit unpack sanity. For each Q4/Q5/Q6
        // matrix built with the same small integer weights + identical f16
        // scales as a Q8 matrix, q8_gemm_launch must reproduce the Q8 output
        // bit-for-bit (proves lo4 + hi-plane pack/unpack signed math exact).
        {
            const int O = 128, I = 2048, T = 8, nb = I / 32;
            const int nw = (O / 16) * nb * 32;
            const int nsc = (O / 16) * nb * 8;  // half2 entries
            uint64_t sr = 0x9e3779b97f4a7c15ull;
            auto nextr = [&]() {
                sr = sr * 6364136223846793005ull + 1442695040888963407ull;
                return uint32_t(sr >> 32);
            };
            std::vector<uint16_t> sc_h(nsc * 2);
            std::vector<int8_t> qv(size_t(O) * I);
            for (int o = 0; o < O; ++o) {
                const int tile = o >> 4, rin = o & 15, g = rin & 7, half = rin >> 3;
                for (int b = 0; b < nb; ++b) {
                    const uint16_t scb = float_to_half_bits(0.02f + 0.001f * float(b % 7));
                    sc_h[((tile * nb + b) * 8 + g) * 2 + half] = scb;
                    for (int k = 0; k < 32; ++k)
                        qv[size_t(o) * I + b * 32 + k] = int8_t(int(nextr() % 15) - 7);
                }
            }
            auto make_host = [&](DenseQuant q) {
                std::vector<uint8_t> w(q == Q8 ? size_t(O) * I : size_t(O) * I / 2, 0);
                std::vector<uint8_t> hi(q == Q5 ? size_t(O) * I / 8
                                         : (q == Q6 ? size_t(O) * I / 4 : 0), 0);
                for (int tile = 0; tile < O / 16; ++tile) {
                    for (int b = 0; b < nb; ++b) {
                        const size_t key = size_t(tile) * nb + b;
                        for (int g = 0; g < 8; ++g) {
                            for (int t = 0; t < 4; ++t) {
                                const int lane = g * 4 + t;
                                const size_t idx = key * 32 + lane;
                                const int r0 = tile * 16 + g, r1 = r0 + 8;
                                const int k0 = b * 32 + t * 4, k1 = k0 + 16;
                                auto val = [&](int r, int k) {
                                    return qv[size_t(r) * I + k];
                                };
                                if (q == Q8) {
                                    uint32_t a[4] = {0, 0, 0, 0};
                                    for (int j = 0; j < 4; ++j) {
                                        a[0] |= uint32_t(uint8_t(val(r0, k0 + j))) << (8 * j);
                                        a[1] |= uint32_t(uint8_t(val(r1, k0 + j))) << (8 * j);
                                        a[2] |= uint32_t(uint8_t(val(r0, k1 + j))) << (8 * j);
                                        a[3] |= uint32_t(uint8_t(val(r1, k1 + j))) << (8 * j);
                                    }
                                    uint32_t* u = reinterpret_cast<uint32_t*>(w.data()) + idx * 4;
                                    for (int k = 0; k < 4; ++k) u[k] = a[k];
                                } else {
                                    uint32_t p0 = 0, p1 = 0;
                                    for (int j = 0; j < 4; ++j) {
                                        p0 |= (uint32_t(uint8_t(val(r0, k0 + j)) & 0xF) |
                                               (uint32_t(uint8_t(val(r1, k0 + j)) & 0xF) << 4))
                                              << (8 * j);
                                        p1 |= (uint32_t(uint8_t(val(r0, k1 + j)) & 0xF) |
                                               (uint32_t(uint8_t(val(r1, k1 + j)) & 0xF) << 4))
                                              << (8 * j);
                                    }
                                    uint32_t* u = reinterpret_cast<uint32_t*>(w.data()) + idx * 2;
                                    u[0] = p0; u[1] = p1;
                                    if (q == Q5) {
                                        uint32_t h = 0;
                                        const int rr[4] = {r0, r1, r0, r1};
                                        const int kk[4] = {k0, k0, k1, k1};
                                        for (int part = 0; part < 4; ++part)
                                            for (int j = 0; j < 4; ++j)
                                                if (val(rr[part], kk[part] + j) < 0)
                                                    h |= 1u << (part * 4 + j);
                                        reinterpret_cast<uint16_t*>(hi.data())[idx] = uint16_t(h);
                                    } else if (q == Q6) {
                                        uint32_t h = 0;
                                        const int rr[4] = {r0, r1, r0, r1};
                                        const int kk[4] = {k0, k0, k1, k1};
                                        for (int part = 0; part < 4; ++part)
                                            for (int j = 0; j < 4; ++j) {
                                                const uint32_t hb = uint32_t(uint8_t(val(rr[part], kk[part] + j)));
                                                h |= ((hb >> 4) & 3u) << (part * 8 + 2 * j);
                                            }
                                        reinterpret_cast<uint32_t*>(hi.data())[idx] = h;
                                    }
                                }
                            }
                        }
                    }
                }
                return std::make_pair(std::move(w), std::move(hi));
            };
            q8_quantize_launch(d_x, T, I, dense, stream);
            auto run_mode = [&](DenseQuant q) {
                auto [hw, hhi] = make_host(q);
                Q8MatrixGpu W;
                W.O = O; W.I = I; W.packed = true; W.quant = q;
                P2_CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&W.w), hw.size()));
                P2_CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&W.scale), sc_h.size() * 2));
                P2_CUDA_TRY(cudaMemcpy(W.w, hw.data(), hw.size(), cudaMemcpyHostToDevice));
                P2_CUDA_TRY(cudaMemcpy(W.scale, sc_h.data(), sc_h.size() * 2, cudaMemcpyHostToDevice));
                if (!hhi.empty()) {
                    P2_CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&W.hi), hhi.size()));
                    P2_CUDA_TRY(cudaMemcpy(W.hi, hhi.data(), hhi.size(), cudaMemcpyHostToDevice));
                }
                q8_gemm_launch(W, T, dense, d_y, stream);
                P2_CUDA_TRY(cudaStreamSynchronize(stream));
                std::vector<float> out(size_t(T) * O);
                P2_CUDA_TRY(cudaMemcpy(out.data(), d_y, out.size() * 4, cudaMemcpyDeviceToHost));
                cudaFree(W.w); cudaFree(W.scale);
                if (W.hi) cudaFree(W.hi);
                return out;
            };
            const std::vector<float> ref8 = run_mode(Q8);
            const std::vector<float> o4 = run_mode(Q4);
            const std::vector<float> o5 = run_mode(Q5);
            const std::vector<float> o6 = run_mode(Q6);
            const bool eq4 = std::memcmp(ref8.data(), o4.data(), ref8.size() * 4) == 0;
            const bool eq5 = std::memcmp(ref8.data(), o5.data(), ref8.size() * 4) == 0;
            const bool eq6 = std::memcmp(ref8.data(), o6.data(), ref8.size() * 4) == 0;
            require_gate("dense packed Q4 unpack bit-exact vs Q8", eq4);
            require_gate("dense packed Q5 unpack bit-exact vs Q8", eq5);
            require_gate("dense packed Q6 unpack bit-exact vs Q8", eq6);
            std::printf("UNIT dense packed Q4/Q5/Q6 vs Q8 same-int bit-exact: %d/%d/%d\n",
                        eq4 ? 1 : 0, eq5 ? 1 : 0, eq6 ? 1 : 0);
            std::fflush(stdout);
        }
        if (gdn_only) {
            std::printf("GDN_ONLY gate_ok=%d\n", gate_ok ? 1 : 0);
            return gate_ok ? 0 : 2;
        }

        // =====================================================================
        // d) QSA layer 3: dense (pos<2048) + sparse top-512 (seq=4096)
        // =====================================================================
        QsaRef qref;
        if (!qsa_ref_load(model, 3, plan.ctx_tokens, qref, nthreads, err)) throw std::runtime_error(err);
        QsaLayerGpu& Q3 = gpu.layers[3].qsa;
        apply_dense_ref_quant(qref.q, Q3.q.quant);
        apply_dense_ref_quant(qref.k, Q3.k.quant);
        apply_dense_ref_quant(qref.v, Q3.v.quant);
        apply_dense_ref_quant(qref.o, Q3.o.quant);
        require_gate("dense packed reconstruct qsa_q matches ref grid",
                     check_gpu_dense_pack("qsa_q", Q3.q, qref.q) < 1e-3);
        require_gate("dense packed reconstruct qsa_k matches ref grid",
                     check_gpu_dense_pack("qsa_k", Q3.k, qref.k) < 1e-3);
        require_gate("dense packed reconstruct qsa_v matches ref grid",
                     check_gpu_dense_pack("qsa_v", Q3.v, qref.v) < 1e-3);
        require_gate("dense packed reconstruct qsa_o matches ref grid",
                     check_gpu_dense_pack("qsa_o", Q3.o, qref.o) < 1e-3);
        const int32_t* qpt = gpu.page_table + size_t(Q3.slot) * size_t(plan.kv_pages_per_layer);
        QsaCache master;
        build_master_cache(plan.ctx_tokens, model, master);
        std::printf("QSA master cache built: cells=%d\n", master.n_cells);
        Q4MasterCache q4m;
        build_q4_master_cache(4096, model, q4m);
        std::printf("QSA Q4Rot master cache built: cells=%d (720 B/cell)\n", q4m.n_cells);
        std::fflush(stdout);

        struct QsaCaseRes {
            std::string name;
            int pos0 = 0, T = 0;
            Parity par;
            bool det = false, kept_ok = false, sel_self_ok = false;
            bool has_indexer = false;
            Parity idx_par, qidx_par;
            int kept_min = 0, kept_max = 0;
            int idx_pools = 0;
        };
        auto run_qsa_case = [&](const std::string& name, int pos0, int T, bool zero_pools, int prefill_cells) {
            QsaCaseRes res;
            res.name = name;
            res.pos0 = pos0;
            res.T = T;
            if (zero_pools) {
                zero_qsa_pools(Q3, plan, stream);
                qsa_ref_reset(qref);
            } else {
                prefill_qsa_pools(Q3, master, prefill_cells, stream);
                if (!qsa_ref_set_cache_q8(qref, prefill_cells, master.k.data(), master.k_sc.data(),
                                          master.v.data(), master.v_sc.data(), master.idx.data(),
                                          master.idx_sc.data()))
                    throw std::runtime_error("qsa_ref_set_cache_q8 failed");
            }
            qsa_forward_launch(Q3, qpt, plan.kv_pages_per_layer, d_x, T, pos0, qctx, dense, d_y, stream);
            P2_CUDA_TRY(cudaStreamSynchronize(stream));
            std::vector<float> y1(size_t(T) * 2048), y2(size_t(T) * 2048);
            P2_CUDA_TRY(cudaMemcpy(y1.data(), d_y, y1.size() * 4, cudaMemcpyDeviceToHost));
            std::vector<float> qidx_got(size_t(T) * 4 * 128);
            P2_CUDA_TRY(cudaMemcpy(qidx_got.data(), qctx.qidx, qidx_got.size() * 4,
                                   cudaMemcpyDeviceToHost));
            std::vector<int32_t> kept_cnt(T);
            P2_CUDA_TRY(cudaMemcpy(kept_cnt.data(), qctx.kept_count, size_t(T) * 4, cudaMemcpyDeviceToHost));
            std::vector<int32_t> kept_cells(size_t(T) * 2052);
            P2_CUDA_TRY(cudaMemcpy(kept_cells.data(), qctx.kept_cells, kept_cells.size() * 4, cudaMemcpyDeviceToHost));
            std::vector<int32_t> sel_cnt(T), sel_pools(size_t(T) * 512);
            P2_CUDA_TRY(cudaMemcpy(sel_cnt.data(), qctx.sel_count, size_t(T) * 4, cudaMemcpyDeviceToHost));
            P2_CUDA_TRY(cudaMemcpy(sel_pools.data(), qctx.sel_pools, sel_pools.size() * 4, cudaMemcpyDeviceToHost));
            const int max_pools = qctx.max_pools;
            std::vector<float> pscores(size_t(T) * max_pools);
            P2_CUDA_TRY(cudaMemcpy(pscores.data(), qctx.pool_scores, pscores.size() * 4, cudaMemcpyDeviceToHost));
            // second launch (determinism)
            qsa_forward_launch(Q3, qpt, plan.kv_pages_per_layer, d_x, T, pos0, qctx, dense, d_y, stream);
            P2_CUDA_TRY(cudaStreamSynchronize(stream));
            P2_CUDA_TRY(cudaMemcpy(y2.data(), d_y, y2.size() * 4, cudaMemcpyDeviceToHost));
            res.det = std::memcmp(y1.data(), y2.data(), y1.size() * 4) == 0;
            if (!res.det) {
                double md = 0; size_t cnt = 0;
                for (size_t i = 0; i < y1.size(); ++i) {
                    const double d = std::fabs(double(y1[i]) - double(y2[i]));
                    if (d > 0) { ++cnt; if (d > md) md = d; }
                }
                std::printf("  [det mismatch] name=%s differing=%zu maxdiff=%.4g y1[0..3]=%.4g,%.4g,%.4g,%.4g y2[0..3]=%.4g,%.4g,%.4g,%.4g\n",
                            name.c_str(), cnt, md, y1[0], y1[1], y1[2], y1[3], y2[0], y2[1], y2[2], y2[3]);
            }
            std::vector<double> yref(size_t(T) * 2048), ref_qidx;
            std::vector<std::vector<double>> ref_scores;
            if (!qsa_ref_forward(qref, x_host.data(), T, pos0, yref.data(), nthreads, err,
                                 &ref_qidx, &ref_scores))
                throw std::runtime_error("qsa_ref_forward(" + name + "): " + err);
            res.par = compare_f64_f32(yref.data(), y1.data(), yref.size());
            // Explicit Lightning Indexer parity: normed+RoPE'd query heads and
            // the sparse-mode pool score vector (GPU pool_scores vs FP64 ref).
            res.qidx_par = compare_f64_f32(ref_qidx.data(), qidx_got.data(), ref_qidx.size());
            {
                std::vector<double> rsc;
                std::vector<float> gsc;
                int npools = 0;
                for (int t = 0; t < T; ++t) {
                    const int nv = int(ref_scores[size_t(t)].size());
                    if (nv <= 0) continue;
                    const int n_vis_exp = (pos0 + t + 1) >> 2;
                    if (nv != n_vis_exp)
                        throw std::runtime_error("qsa_ref_forward score length mismatch");
                    rsc.insert(rsc.end(), ref_scores[size_t(t)].begin(), ref_scores[size_t(t)].end());
                    gsc.insert(gsc.end(), pscores.begin() + size_t(t) * max_pools,
                               pscores.begin() + size_t(t) * max_pools + nv);
                    npools += nv;
                }
                if (!rsc.empty()) {
                    res.has_indexer = true;
                    res.idx_pools = npools;
                    res.idx_par = compare_f64_f32(rsc.data(), gsc.data(), rsc.size());
                }
            }
            bool kept_ok = true;
            bool sel_ok = true;
            int kmin = 1 << 30, kmax = 0;
            int dbg_kept_cnt = 0;
            for (int t = 0; t < T; ++t) {
                const int n_cells = pos0 + t + 1;
                const int n_vis = n_cells / 4;
                const int tail = n_cells & 3;
                const int expected = (n_vis <= 512) ? n_cells : (2048 + tail);
                if (kept_cnt[t] != expected) { kept_ok = false; dbg_kept_cnt = t; }
                kmin = std::min(kmin, int(kept_cnt[t]));
                kmax = std::max(kmax, int(kept_cnt[t]));
                int prev = -1;
                int bad_i = -1, bad_c = 0;
                for (int i = 0; i < kept_cnt[t]; ++i) {
                    const int c = kept_cells[size_t(t) * 2052 + i];
                    if (c < 0 || c >= n_cells || c <= prev) {
                        if (kept_ok) { bad_i = i; bad_c = c; }
                        kept_ok = false;
                        dbg_kept_cnt = t;
                    }
                    prev = c;
                }
                if (bad_i >= 0) {
                    std::printf("  [kept violation] name=%s t=%d i=%d c=%d n_cells=%d cnt=%d prev=%d\n",
                                name.c_str(), t, bad_i, bad_c, n_cells, kept_cnt[t], prev);
                }
                // Check selection against the GPU's own pool_scores.
                std::vector<int> exp_pools;
                if (n_vis <= 512) {
                    exp_pools.resize(n_vis);
                    std::iota(exp_pools.begin(), exp_pools.end(), 0);
                } else {
                    std::vector<int> ord(n_vis);
                    std::iota(ord.begin(), ord.end(), 0);
                    std::sort(ord.begin(), ord.end(), [&](int a, int b) {
                        const float sa = pscores[size_t(t) * max_pools + a];
                        const float sb = pscores[size_t(t) * max_pools + b];
                        if (sa != sb) return sa > sb;
                        return a < b;
                    });
                    ord.resize(512);
                    std::sort(ord.begin(), ord.end());
                    exp_pools = std::move(ord);
                }
                if (sel_cnt[t] != int(exp_pools.size())) sel_ok = false;
                for (size_t i = 0; i < exp_pools.size() && int(i) < sel_cnt[t]; ++i)
                    if (sel_pools[size_t(t) * 512 + i] != exp_pools[i]) sel_ok = false;
                if (!sel_ok) {
                    std::printf("  [sel mismatch] t=%d n_vis=%d sel_cnt=%d exp_pools=%zu\n",
                                t, n_vis, sel_cnt[t], exp_pools.size());
                    for (int i = 0; i < 8 && i < sel_cnt[t]; ++i)
                        std::printf("    sel[%d]=%d exp=%d\n", i, sel_pools[size_t(t) * 512 + i],
                                    i < int(exp_pools.size()) ? exp_pools[i] : -1);
                    for (int i = 0; i < 8 && i < kept_cnt[t]; ++i)
                        std::printf("    kept[%d]=%d\n", i, kept_cells[size_t(t) * 2052 + i]);
                    break;
                }
            }
            if (!kept_ok) {
                std::printf("  [kept_ok false] t=%d cnt=%d pos0=%d T=%d\n", dbg_kept_cnt,
                            dbg_kept_cnt < T ? kept_cnt[dbg_kept_cnt] : -1, pos0, T);
                for (int i = 0; i < 16; ++i)
                    std::printf("    kept[%d]=%d\n", i, kept_cells[size_t(dbg_kept_cnt) * 2052 + i]);
            }
            res.kept_ok = kept_ok;
            res.sel_self_ok = sel_ok;
            res.kept_min = kmin;
            res.kept_max = kmax;
            require_gate((name + " cos>0.9998").c_str(), res.par.cos > kQ8CosGate);
            require_gate((name + " det_2x").c_str(), res.det);
            require_gate((name + " kept-count/list").c_str(), kept_ok);
            require_gate((name + " sel_self").c_str(), sel_ok);
            // P5C-1 Lightning Indexer parity gates (qidx heads + sparse pool scores).
            require_gate((name + " qidx cos>0.999").c_str(), res.qidx_par.cos > 0.999);
            if (res.has_indexer)
                require_gate((name + " idx_score cos>0.999").c_str(), res.idx_par.cos > 0.999);
            std::printf("UNIT QSA3 %-12s pos0=%5d T=%d kept=[%d..%d] relL2=%.3g maxabs=%.3g cos=%.9f det=%d kept_ok=%d sel_ok=%d qidx_cos=%.9f idx_pools=%d idx_cos=%.9f idx_relL2=%.3g\n",
                        name.c_str(), pos0, T, kmin, kmax, res.par.rel_l2, res.par.max_abs,
                        res.par.cos, res.det ? 1 : 0, kept_ok ? 1 : 0, sel_ok ? 1 : 0,
                        res.qidx_par.cos, res.idx_pools, res.idx_par.cos, res.idx_par.rel_l2);
            std::fflush(stdout);
            return res;
        };

        std::vector<QsaCaseRes> qsa_cases;
        qsa_cases.push_back(run_qsa_case("dense_T1", 0, 1, true, 0));
        qsa_cases.push_back(run_qsa_case("dense_T8", 0, 8, true, 0));
        qsa_cases.push_back(run_qsa_case("dense_hist_T8", 1020, 8, false, 1020));
        qsa_cases.push_back(run_qsa_case("sparse_T1", 4095, 1, false, 4095));
        qsa_cases.push_back(run_qsa_case("sparse_T8", 4088, 8, false, 4088));
        // P5C-1 high-offset 64K INT8 paged-cache cases (last token of the 65536
        // capacity and a T=8 chunk ending at pos 65535).
        qsa_cases.push_back(run_qsa_case("hi64k_T1", 65535, 1, false, 65535));
        qsa_cases.push_back(run_qsa_case("hi64k_T8", 65528, 8, false, 65528));

        // =====================================================================
        // d2) P5C-1 QSA tree T=8 winning-path commit cache exactness.
        // DFS-preorder branching tree (same topology as the GDN tree test):
        // node depths [0,1,2,3,4,4,2,3], winning path nodes 0..4 (produced=5)
        // at start=2047 -> positions 2047..2051. Node 0 (pos 2047) and node 4
        // (pos 2051) complete pools from mixed paged+tree / tree ancestors;
        // node 4 crosses n_vis 512->513 into sparse indexer selection.
        // Commit writes the winning path into the INT8 paged cache; it must
        // be byte-identical to the linear T=5 forward over the same tokens,
        // deterministic across repeats, and tree winning-node outputs must
        // match the linear outputs.
        // =====================================================================
        struct QsaTreeRes {
            bool commit_exact = false, commit_det = false, pooled_nonzero = false;
            bool out_bitexact = false;
            Parity out_par;
            int cells = 5;
            int bytes = 0;
        };
        QsaTreeRes qtree;
        {
            require_gate("QSA layer 3 is slot 0", Q3.slot == 0);
            const int t_start = 2047;
            TreeMeta tm{};
            tm.start = t_start;
            tm.T = 8;
            const int parent[8] = {-1, 0, 1, 2, 3, 3, 1, 6};
            const uint8_t depth[8] = {0, 1, 2, 3, 4, 4, 2, 3};
            for (int t = 0; t < 8; ++t) {
                tm.pos[t] = t_start + int(depth[t]);
                tm.depth[t] = depth[t];
                tm.parent[t] = parent[t] < 0 ? uint8_t(255) : uint8_t(parent[t]);
                tm.save_slot[t] = -1;
                tm.load_slot[t] = -1;
                int m = 0, u = t;
                while (u >= 0) { m |= (1 << u); u = parent[u]; }
                tm.mask[t] = uint16_t(m);
            }
            TreeMeta* d_tm = nullptr;
            P2_CUDA_TRY(cudaMalloc(&d_tm, sizeof(TreeMeta)));
            P2_CUDA_TRY(cudaMemcpy(d_tm, &tm, sizeof(TreeMeta), cudaMemcpyHostToDevice));
            std::vector<float> tree_x(size_t(8) * 2048), win_x(size_t(5) * 2048);
            std::memcpy(tree_x.data(), x_host.data(), tree_x.size() * 4);
            std::memcpy(win_x.data(), x_host.data(), win_x.size() * 4);
            float *d_tree_x = nullptr, *d_win_x = nullptr;
            P2_CUDA_TRY(cudaMalloc(&d_tree_x, tree_x.size() * 4));
            P2_CUDA_TRY(cudaMalloc(&d_win_x, win_x.size() * 4));
            P2_CUDA_TRY(cudaMemcpy(d_tree_x, tree_x.data(), tree_x.size() * 4,
                                   cudaMemcpyHostToDevice));
            P2_CUDA_TRY(cudaMemcpy(d_win_x, win_x.data(), win_x.size() * 4,
                                   cudaMemcpyHostToDevice));

            auto snap_cells = [&](int start, int n, std::vector<uint8_t>& out) {
                out.clear();
                out.reserve(size_t(n) * 1360);
                auto grab = [&](const void* src, size_t bytes) {
                    const size_t old = out.size();
                    out.resize(old + bytes);
                    P2_CUDA_TRY(cudaMemcpy(out.data() + old, src, bytes,
                                           cudaMemcpyDeviceToHost));
                };
                for (int i = 0; i < n; ++i) {
                    const size_t pos = size_t(start + i);
                    const size_t slot = pos & size_t(kQsaRawRing - 1);
                    const size_t pool = pos >> 2;
                    grab(Q3.k_pool + pos * 512, 512);
                    grab(Q3.k_scale + pos * 16, 32);
                    grab(Q3.v_pool + pos * 512, 512);
                    grab(Q3.v_scale + pos * 16, 32);
                    grab(Q3.idx_ring + slot * 128, 128);
                    grab(Q3.idx_ring_sc + slot * 4, 8);
                    grab(Q3.idx_pool + pool * 128, 128);
                    grab(Q3.idx_scale + pool * 4, 8);
                }
                P2_CUDA_TRY(cudaStreamSynchronize(stream));
            };
            auto build_commit = [&](int start, int produced) {
                QsaCommitDesc cd{};
                cd.nlayers = 1;  // QSA layer 3 -> slot 0
                cd.start = start;
                cd.path.produced = produced;
                for (int i = 0; i < produced; ++i) cd.path.node[i] = i;
                cd.k_tree = qctx.k_tree;
                cd.k_tree_sc = qctx.k_tree_sc;
                cd.v_tree = qctx.v_tree;
                cd.v_tree_sc = qctx.v_tree_sc;
                cd.idx_tree = qctx.idx_tree;
                cd.idx_tree_sc = qctx.idx_tree_sc;
                cd.pool_tree = qctx.pool_tree;
                cd.pool_tree_sc = qctx.pool_tree_sc;
                cd.k_pool[0] = Q3.k_pool;
                cd.k_scale[0] = Q3.k_scale;
                cd.v_pool[0] = Q3.v_pool;
                cd.v_scale[0] = Q3.v_scale;
                cd.idx_pool[0] = Q3.idx_pool;
                cd.idx_scale[0] = Q3.idx_scale;
                cd.idx_ring[0] = Q3.idx_ring;
                cd.idx_ring_sc[0] = Q3.idx_ring_sc;
                cd.page_table[0] = qpt;
                return cd;
            };
            std::vector<uint8_t> committed_a, committed_b, linear_cells;
            std::vector<float> ty1(size_t(8) * 2048), ty2(size_t(8) * 2048);
            for (int rep = 0; rep < 2; ++rep) {
                zero_qsa_pools(Q3, plan, stream);
                prefill_qsa_pools(Q3, master, t_start, stream);
                qsa_forward_tree_launch_dev(Q3, qpt, plan.kv_pages_per_layer, d_tree_x, 8,
                                            qctx, dense, d_y, true, d_tm, stream);
                const QsaCommitDesc cd = build_commit(t_start, 5);
                qsa_tree_commit_launch(cd, stream);
                P2_CUDA_TRY(cudaStreamSynchronize(stream));
                std::vector<float>& ty = (rep == 0) ? ty1 : ty2;
                P2_CUDA_TRY(cudaMemcpy(ty.data(), d_y, ty.size() * 4,
                                       cudaMemcpyDeviceToHost));
                snap_cells(t_start, 5, rep == 0 ? committed_a : committed_b);
            }
            // Linear baseline over the same 5 winning tokens.
            zero_qsa_pools(Q3, plan, stream);
            prefill_qsa_pools(Q3, master, t_start, stream);
            qsa_forward_launch(Q3, qpt, plan.kv_pages_per_layer, d_win_x, 5, t_start,
                               qctx, dense, d_y, stream);
            P2_CUDA_TRY(cudaStreamSynchronize(stream));
            std::vector<float> lin_y(size_t(5) * 2048);
            P2_CUDA_TRY(cudaMemcpy(lin_y.data(), d_y, lin_y.size() * 4,
                                   cudaMemcpyDeviceToHost));
            snap_cells(t_start, 5, linear_cells);

            qtree.commit_exact = committed_a.size() == linear_cells.size() &&
                                 committed_a == linear_cells;
            qtree.commit_det = committed_a == committed_b &&
                               std::memcmp(ty1.data(), ty2.data(), ty1.size() * 4) == 0;
            // Pooled key + pooled scales stored for cells 2047 (idx 0) and 2051
            // (idx 4; pool completes at pos 2051 -> (pos+1)%4==0).
            auto pooled_present = [&](const std::vector<uint8_t>& buf, int cell_i) {
                const size_t base = size_t(cell_i) * 1360;
                for (size_t k = base + 1224; k < base + 1352; ++k)
                    if (buf[k] != 0) return true;
                for (size_t k = base + 1352; k < base + 1360; ++k)
                    if (buf[k] != 0) return true;
                return false;
            };
            qtree.pooled_nonzero =
                committed_a.size() == size_t(5 * 1360) &&
                pooled_present(committed_a, 0) && pooled_present(committed_a, 4);
            std::vector<float> tree_win(size_t(5) * 2048);
            std::memcpy(tree_win.data(), ty1.data(), tree_win.size() * 4);
            qtree.out_bitexact = std::memcmp(tree_win.data(), lin_y.data(),
                                             lin_y.size() * 4) == 0;
            {
                double diff2 = 0, ref2 = 0, norm2 = 0, dot = 0, maxabs = 0;
                for (size_t i = 0; i < lin_y.size(); ++i) {
                    const double r = double(lin_y[i]), g = double(tree_win[i]);
                    const double d = g - r;
                    diff2 += d * d;
                    ref2 += r * r;
                    norm2 += g * g;
                    dot += g * r;
                    if (std::fabs(d) > maxabs) maxabs = std::fabs(d);
                }
                qtree.out_par.rel_l2 = ref2 > 0 ? std::sqrt(diff2 / ref2) : 0.0;
                qtree.out_par.max_abs = maxabs;
                qtree.out_par.cos = (norm2 > 0 && ref2 > 0)
                                        ? dot / std::sqrt(norm2 * ref2)
                                        : 1.0;
            }
            qtree.cells = 5;
            qtree.bytes = int(committed_a.size());
            require_gate("QSA tree T=8 commit cache bit-exact vs linear", qtree.commit_exact);
            require_gate("QSA tree T=8 commit determinism", qtree.commit_det);
            require_gate("QSA tree T=8 pooled cells committed (2047,2051)",
                         qtree.pooled_nonzero);
            require_gate("QSA tree T=8 winning-path output cos>0.9999",
                         qtree.out_par.cos > 0.9999);
            std::printf("UNIT QSA tree T=8 commit: cells=%d bytes=%d exact=%d det=%d pooled=%d out_bitexact=%d out_cos=%.9f out_relL2=%.3g out_maxabs=%.3g\n",
                        qtree.cells, qtree.bytes, qtree.commit_exact ? 1 : 0,
                        qtree.commit_det ? 1 : 0, qtree.pooled_nonzero ? 1 : 0,
                        qtree.out_bitexact ? 1 : 0, qtree.out_par.cos,
                        qtree.out_par.rel_l2, qtree.out_par.max_abs);
            std::fflush(stdout);
            cudaFree(d_tm);
            cudaFree(d_tree_x);
            cudaFree(d_win_x);
        }

        // =====================================================================
        // P5F-1: Q4Rot (FWHT128 + per-32 symmetric Q4) paged KV + indexer
        //   (a) decode T=1 dense (2048 cells) + sparse (4096 cells), T=8 sparse
        //   (b) tree T=8 rollback/commit vs sequential Q4Rot decode + FP64 ref
        //   (d) planner INT8 vs Q4Rot vs K8V4Rot at 8K / 64K / 128K
        // =====================================================================
        {
            auto run_q4_case = [&](const std::string& name, int pos0, int T,
                                   bool gate_overlap) {
                Parity par{};
                bool det = false, kept_ok = true, idx_ok = true;
                int sel_total = 0, sel_overlap = 0;
                Parity idx_par{};
                zero_qsa_q4_pools(Q3, plan, stream);
                prefill_qsa_q4_pools(Q3, q4m, pos0, stream);
                qsa_forward_launch(Q3, qpt, plan.kv_pages_per_layer, d_x, T, pos0, q4ctx,
                                   dense, d_y, stream);
                P2_CUDA_TRY(cudaStreamSynchronize(stream));
                std::vector<float> y1(size_t(T) * 2048), y2(size_t(T) * 2048);
                P2_CUDA_TRY(cudaMemcpy(y1.data(), d_y, y1.size() * 4, cudaMemcpyDeviceToHost));
                std::vector<int32_t> kept_cnt(T), sel_cnt(T);
                std::vector<int32_t> kept_cells(size_t(T) * 2052), sel_pools(size_t(T) * 512);
                P2_CUDA_TRY(cudaMemcpy(kept_cnt.data(), q4ctx.kept_count, size_t(T) * 4,
                                       cudaMemcpyDeviceToHost));
                P2_CUDA_TRY(cudaMemcpy(kept_cells.data(), q4ctx.kept_cells,
                                       kept_cells.size() * 4, cudaMemcpyDeviceToHost));
                P2_CUDA_TRY(cudaMemcpy(sel_cnt.data(), q4ctx.sel_count, size_t(T) * 4,
                                       cudaMemcpyDeviceToHost));
                P2_CUDA_TRY(cudaMemcpy(sel_pools.data(), q4ctx.sel_pools, sel_pools.size() * 4,
                                       cudaMemcpyDeviceToHost));
                const int max_pools = q4ctx.max_pools;
                std::vector<float> pscores(size_t(T) * max_pools);
                P2_CUDA_TRY(cudaMemcpy(pscores.data(), q4ctx.pool_scores, pscores.size() * 4,
                                       cudaMemcpyDeviceToHost));
                // determinism: reset cache to prefill state, rerun.
                zero_qsa_q4_pools(Q3, plan, stream);
                prefill_qsa_q4_pools(Q3, q4m, pos0, stream);
                qsa_forward_launch(Q3, qpt, plan.kv_pages_per_layer, d_x, T, pos0, q4ctx,
                                   dense, d_y, stream);
                P2_CUDA_TRY(cudaStreamSynchronize(stream));
                P2_CUDA_TRY(cudaMemcpy(y2.data(), d_y, y2.size() * 4, cudaMemcpyDeviceToHost));
                det = std::memcmp(y1.data(), y2.data(), y1.size() * 4) == 0;
                // FP64 reference on the same Q4-dequantized cached-cell grid.
                if (!qsa_ref_set_cache(qref, pos0, q4m.k_f16.data(), q4m.v_f16.data(),
                                       q4m.idx_f16.data()))
                    throw std::runtime_error("qsa_ref_set_cache failed");
                std::vector<double> yref(size_t(T) * 2048);
                std::vector<std::vector<double>> ref_scores;
                if (!qsa_ref_forward(qref, x_host.data(), T, pos0, yref.data(), nthreads, err,
                                     nullptr, &ref_scores))
                    throw std::runtime_error("qsa_ref_forward(" + name + "): " + err);
                par = compare_f64_f32(yref.data(), y1.data(), yref.size());
                std::vector<double> rsc;
                std::vector<float> gsc;
                int npools = 0;
                for (int t = 0; t < T; ++t) {
                    const int n_cells = pos0 + t + 1;
                    const int n_vis = n_cells >> 2;
                    const int tail = n_cells & 3;
                    const int expected = (n_vis <= 512) ? n_cells : (2048 + tail);
                    if (kept_cnt[t] != expected) kept_ok = false;
                    int prev = -1;
                    for (int i = 0; i < kept_cnt[t]; ++i) {
                        const int c = kept_cells[size_t(t) * 2052 + i];
                        if (c < 0 || c >= n_cells || c <= prev) kept_ok = false;
                        prev = c;
                    }
                    const int nv = int(ref_scores[size_t(t)].size());
                    if (nv > 0) {
                        if (nv != n_vis) idx_ok = false;
                        rsc.insert(rsc.end(), ref_scores[size_t(t)].begin(),
                                   ref_scores[size_t(t)].end());
                        gsc.insert(gsc.end(), pscores.begin() + size_t(t) * max_pools,
                                   pscores.begin() + size_t(t) * max_pools + nv);
                        npools += nv;
                        std::vector<int> ord(n_vis);
                        std::iota(ord.begin(), ord.end(), 0);
                        std::sort(ord.begin(), ord.end(), [&](int a, int b) {
                            const double sa = ref_scores[size_t(t)][a];
                            const double sb = ref_scores[size_t(t)][b];
                            if (sa != sb) return sa > sb;
                            return a < b;
                        });
                        std::vector<char> ref_sel(n_vis, 0);
                        for (int k = 0; k < 512; ++k) ref_sel[ord[k]] = 1;
                        int got = 0, hit = 0;
                        const int lim = sel_cnt[t] < 512 ? sel_cnt[t] : 512;
                        for (int k = 0; k < lim; ++k) {
                            const int pl = sel_pools[size_t(t) * 512 + k];
                            if (pl >= 0 && pl < n_vis && ref_sel[pl]) ++hit;
                            ++got;
                        }
                        sel_total += 512;
                        sel_overlap += hit;
                        if (got != 512) idx_ok = false;
                    }
                }
                idx_par = compare_f64_f32(rsc.data(), gsc.data(), rsc.size());
                // P5F-2: exact theoretical 4-bit symmetric [-7,+7] Gaussian
                // SQNR is relL2 ~0.10 / cos ~0.9948; gate the measured
                // Q4Rot-vs-FP64 QsaRef envelope (cos>0.992, relL2<0.12).
                require_gate((name + " Q4Rot cos>0.992").c_str(), par.cos > 0.992);
                require_gate((name + " Q4Rot relL2<0.12").c_str(), par.rel_l2 < 0.12);
                require_gate((name + " Q4Rot det_2x").c_str(), det);
                require_gate((name + " Q4Rot kept list").c_str(), kept_ok);
                require_gate((name + " Q4Rot sel/idx consistency").c_str(), idx_ok);
                if (npools > 0) {
                    require_gate((name + " Q4Rot idx scores relL2<1e-2").c_str(),
                                 idx_par.rel_l2 < 1e-2);
                    require_gate((name + " Q4Rot idx_cos>0.999").c_str(),
                                 idx_par.cos > 0.999);
                    if (gate_overlap) {
                        const double ov = double(sel_overlap) / double(sel_total);
                        require_gate((name + " Q4Rot indexer top512 overlap>=99%").c_str(),
                                     ov >= 0.99);
                        std::printf("UNIT P5F1 Q4Rot %-10s pos0=%5d T=%d cos=%.9f relL2=%.3g det=%d kept_ok=%d idxScoreRelL2=%.3g idx_cos=%.9f top512_overlap=%.4f (%d/%d)\n",
                                    name.c_str(), pos0, T, par.cos, par.rel_l2, det ? 1 : 0,
                                    kept_ok ? 1 : 0, idx_par.rel_l2, idx_par.cos, ov,
                                    sel_overlap, sel_total);
                    } else {
                        std::printf("UNIT P5F1 Q4Rot %-10s pos0=%5d T=%d cos=%.9f relL2=%.3g det=%d kept_ok=%d idxScoreRelL2=%.3g idx_cos=%.9f\n",
                                    name.c_str(), pos0, T, par.cos, par.rel_l2, det ? 1 : 0,
                                    kept_ok ? 1 : 0, idx_par.rel_l2, idx_par.cos);
                    }
                } else {
                    std::printf("UNIT P5F1 Q4Rot %-10s pos0=%5d T=%d cos=%.9f relL2=%.3g det=%d kept_ok=%d (dense)\n",
                                name.c_str(), pos0, T, par.cos, par.rel_l2, det ? 1 : 0,
                                kept_ok ? 1 : 0);
                }
                std::fflush(stdout);
            };
            run_q4_case("dense_T1", 2047, 1, false);
            run_q4_case("sparse_T1", 4095, 1, true);
            run_q4_case("sparse_T8", 4088, 8, true);

            // ---- (b) Q4Rot tree T=8 rollback/commit parity ----
            const int t_start = 2047;
            TreeMeta tm{};
            tm.start = t_start;
            tm.T = 8;
            const int parent[8] = {-1, 0, 1, 2, 3, 3, 1, 6};
            const uint8_t depth[8] = {0, 1, 2, 3, 4, 4, 2, 3};
            for (int t = 0; t < 8; ++t) {
                tm.pos[t] = t_start + int(depth[t]);
                tm.depth[t] = depth[t];
                tm.parent[t] = parent[t] < 0 ? uint8_t(255) : uint8_t(parent[t]);
                tm.save_slot[t] = -1;
                tm.load_slot[t] = -1;
                int m = 0, u = t;
                while (u >= 0) { m |= (1 << u); u = parent[u]; }
                tm.mask[t] = uint16_t(m);
            }
            TreeMeta* d_tm = nullptr;
            P2_CUDA_TRY(cudaMalloc(&d_tm, sizeof(TreeMeta)));
            P2_CUDA_TRY(cudaMemcpy(d_tm, &tm, sizeof(TreeMeta), cudaMemcpyHostToDevice));
            std::vector<float> tree_x(x_host.begin(), x_host.begin() + size_t(8) * 2048);
            std::vector<float> win_x(x_host.begin(), x_host.begin() + size_t(5) * 2048);
            float *d_tree_x = nullptr, *d_win_x = nullptr;
            P2_CUDA_TRY(cudaMalloc(&d_tree_x, tree_x.size() * 4));
            P2_CUDA_TRY(cudaMalloc(&d_win_x, win_x.size() * 4));
            P2_CUDA_TRY(cudaMemcpy(d_tree_x, tree_x.data(), tree_x.size() * 4,
                                   cudaMemcpyHostToDevice));
            P2_CUDA_TRY(cudaMemcpy(d_win_x, win_x.data(), win_x.size() * 4,
                                   cudaMemcpyHostToDevice));
            auto build_commit_q4 = [&](int start, int produced) {
                QsaCommitDesc cd{};
                cd.nlayers = 1;  // QSA layer 3 -> slot 0
                cd.start = start;
                cd.kv_mode = kQsaKvQ4Rot;
                cd.path.produced = produced;
                for (int i = 0; i < produced; ++i) cd.path.node[i] = i;
                cd.k_tree = q4ctx.k_tree;
                cd.k_tree_sc = q4ctx.k_tree_sc;
                cd.v_tree = q4ctx.v_tree;
                cd.v_tree_sc = q4ctx.v_tree_sc;
                cd.idx_tree = q4ctx.idx_tree;
                cd.idx_tree_sc = q4ctx.idx_tree_sc;
                cd.pool_tree = q4ctx.pool_tree;
                cd.pool_tree_sc = q4ctx.pool_tree_sc;
                cd.k_pool[0] = Q3.k_pool;
                cd.k_scale[0] = Q3.k_scale;
                cd.v_pool[0] = Q3.v_pool;
                cd.v_scale[0] = Q3.v_scale;
                cd.idx_pool[0] = Q3.idx_pool;
                cd.idx_scale[0] = Q3.idx_scale;
                cd.idx_ring[0] = Q3.idx_ring;
                cd.idx_ring_sc[0] = Q3.idx_ring_sc;
                cd.page_table[0] = qpt;
                return cd;
            };
            std::vector<uint8_t> committed_a, committed_b, linear_cells;
            std::vector<float> ty1(size_t(8) * 2048), ty2(size_t(8) * 2048);
            for (int rep = 0; rep < 2; ++rep) {
                zero_qsa_q4_pools(Q3, plan, stream);
                prefill_qsa_q4_pools(Q3, q4m, t_start, stream);
                qsa_forward_tree_launch_dev(Q3, qpt, plan.kv_pages_per_layer, d_tree_x, 8,
                                            q4ctx, dense, d_y, true, d_tm, stream);
                const QsaCommitDesc cd = build_commit_q4(t_start, 5);
                qsa_tree_commit_launch(cd, stream);
                P2_CUDA_TRY(cudaStreamSynchronize(stream));
                std::vector<float>& ty = (rep == 0) ? ty1 : ty2;
                P2_CUDA_TRY(cudaMemcpy(ty.data(), d_y, ty.size() * 4, cudaMemcpyDeviceToHost));
                const std::vector<uint8_t> snap = snap_q4_cells(Q3, t_start, 5, stream);
                if (rep == 0) committed_a = snap; else committed_b = snap;
            }
            // Linear winning-path baseline.
            zero_qsa_q4_pools(Q3, plan, stream);
            prefill_qsa_q4_pools(Q3, q4m, t_start, stream);
            qsa_forward_launch(Q3, qpt, plan.kv_pages_per_layer, d_win_x, 5, t_start, q4ctx,
                               dense, d_y, stream);
            P2_CUDA_TRY(cudaStreamSynchronize(stream));
            std::vector<float> lin_y(size_t(5) * 2048);
            P2_CUDA_TRY(cudaMemcpy(lin_y.data(), d_y, lin_y.size() * 4, cudaMemcpyDeviceToHost));
            linear_cells = snap_q4_cells(Q3, t_start, 5, stream);
            const bool commit_exact = committed_a == linear_cells;
            const bool commit_det = committed_a == committed_b &&
                                    std::memcmp(ty1.data(), ty2.data(), ty1.size() * 4) == 0;
            auto pooled_present_q4 = [&](const std::vector<uint8_t>& buf, int ci) {
                const size_t base = size_t(ci) * 720;
                for (size_t k = base + 648; k < base + 712; ++k)
                    if (buf[k] != 0) return true;
                for (size_t k = base + 712; k < base + 720; ++k)
                    if (buf[k] != 0) return true;
                return false;
            };
            const bool pooled_ok = committed_a.size() == size_t(5 * 720) &&
                                   pooled_present_q4(committed_a, 0) &&
                                   pooled_present_q4(committed_a, 4);
            // Winning-path tree rows vs linear rows.
            std::vector<double> lin_d(lin_y.begin(), lin_y.end());
            const Parity win_par = compare_f64_f32(lin_d.data(), ty1.data(), lin_d.size());
            // Per-node sequential Q4Rot decode along each node's ancestor path.
            float* d_q4in = nullptr;
            P2_CUDA_TRY(cudaMalloc(&d_q4in, size_t(8) * 2048 * 4));
            std::vector<float> node_seq(size_t(8) * 2048);
            for (int t = 0; t < 8; ++t) {
                int path[16];
                const int d = depth[t];
                int u = t;
                for (int k = d; k >= 0; --k) { path[k] = u; u = parent[u]; }
                const int Tp = d + 1;
                std::vector<float> pin(size_t(Tp) * 2048);
                for (int k = 0; k < Tp; ++k)
                    std::memcpy(&pin[size_t(k) * 2048], &x_host[size_t(path[k]) * 2048],
                                2048 * 4);
                P2_CUDA_TRY(cudaMemcpy(d_q4in, pin.data(), pin.size() * 4,
                                       cudaMemcpyHostToDevice));
                zero_qsa_q4_pools(Q3, plan, stream);
                prefill_qsa_q4_pools(Q3, q4m, t_start, stream);
                qsa_forward_launch(Q3, qpt, plan.kv_pages_per_layer, d_q4in, Tp, t_start,
                                   q4ctx, dense, d_y, stream);
                P2_CUDA_TRY(cudaStreamSynchronize(stream));
                P2_CUDA_TRY(cudaMemcpy(&node_seq[size_t(t) * 2048],
                                       d_y + size_t(d) * 2048, 2048 * 4,
                                       cudaMemcpyDeviceToHost));
            }
            P2_CUDA_TRY(cudaFree(d_q4in));
            std::vector<double> seq_d(node_seq.begin(), node_seq.end());
            const Parity node_par = compare_f64_f32(seq_d.data(), ty1.data(), seq_d.size());
            const bool node_bitexact =
                std::memcmp(node_seq.data(), ty1.data(), node_seq.size() * 4) == 0;
            // FP64 reference for the winning 5-token path.
            if (!qsa_ref_set_cache(qref, t_start, q4m.k_f16.data(), q4m.v_f16.data(),
                                   q4m.idx_f16.data()))
                throw std::runtime_error("qsa_ref_set_cache tree failed");
            std::vector<double> yref(size_t(5) * 2048);
            if (!qsa_ref_forward(qref, win_x.data(), 5, t_start, yref.data(), nthreads, err))
                throw std::runtime_error("qsa_ref_forward q4 tree: " + err);
            const Parity ref_par = compare_f64_f32(yref.data(), ty1.data(), yref.size());
            const bool win_bitexact =
                std::memcmp(lin_y.data(), ty1.data(), lin_y.size() * 4) == 0;
            require_gate("P5F1 QSA Q4Rot tree commit bit-exact vs linear", commit_exact);
            require_gate("P5F1 QSA Q4Rot tree commit determinism", commit_det);
            require_gate("P5F1 QSA Q4Rot tree pooled cells committed (2047,2051)", pooled_ok);
            require_gate("P5F1 QSA Q4Rot tree winning path relL2<1e-5", win_par.rel_l2 < 1e-5);
            require_gate("P5F1 QSA Q4Rot tree winning path bitexact", win_bitexact);
            require_gate("P5F1 QSA Q4Rot tree nodes vs sequential relL2<1e-5",
                         node_par.rel_l2 < 1e-5);
            require_gate("P5F1 QSA Q4Rot tree nodes bitexact", node_bitexact);
            require_gate("P5F1 QSA Q4Rot tree cos>0.992 vs FP64 QsaRef", ref_par.cos > 0.992);
            require_gate("P5F1 QSA Q4Rot tree relL2<0.12 vs FP64 QsaRef",
                         ref_par.rel_l2 < 0.12);
            std::printf("UNIT P5F1 QSA tree T=8 Q4Rot: cells=5 bytes=%zu commit_exact=%d det=%d pooled=%d win_relL2=%.3g win_bitexact=%d nodes_relL2=%.3g nodes_bitexact=%d nodes_maxabs=%.3g ref_cos=%.9f ref_relL2=%.3g\n",
                        committed_a.size(), commit_exact ? 1 : 0, commit_det ? 1 : 0,
                        pooled_ok ? 1 : 0, win_par.rel_l2,
                        win_bitexact ? 1 : 0,
                        node_par.rel_l2, node_bitexact ? 1 : 0, node_par.max_abs,
                        ref_par.cos, ref_par.rel_l2);
            std::fflush(stdout);
            cudaFree(d_tm);
            cudaFree(d_tree_x);
            cudaFree(d_win_x);
        }

        // ---- (d) P5F-1 planner check: INT8 vs Q4Rot vs K8V4Rot ----
        {
            for (int ctx : {8192, 65536, 131072}) {
                const uint64_t pt_bytes = 10ull * uint64_t(ctx / 128) * 4ull;
                VramPlanConfig c = vcfg;
                c.max_ctx_tokens = ctx;
                c.hot_experts_per_layer_cap = 256;  // auto mode hot-cap resolution
                c.usable_vram_bytes = 0;
                VramPlan p[3];
                for (int m = 0; m < 3; ++m) {
                    c.kv_mode = m;
                    p[m] = plan_vram(c);
                }
                const uint64_t bpc[3] = {
                    qsa_kv_bytes_per_cell(kQsaKvInt8), qsa_kv_bytes_per_cell(kQsaKvQ4Rot),
                    qsa_kv_bytes_per_cell(kQsaKvK8V4Rot)};
                for (int m = 0; m < 3; ++m)
                    require_gate("P5F1 planner KV bytes exact",
                                 p[m].kv_cache_bytes ==
                                     10ull * qsa_layer_kv_bytes(m, uint64_t(ctx)) + pt_bytes);
                require_gate("P5F1 planner Q4Rot hot_cap >= INT8 hot_cap",
                             p[1].hot_per_layer >= p[0].hot_per_layer);
                std::printf("UNIT P5F1 planner ctx=%6d INT8 kv=%.2f MiB hot=%d | Q4Rot kv=%.2f MiB hot=%d | K8V4Rot kv=%.2f MiB hot=%d\n",
                            ctx, double(p[0].kv_cache_bytes) / 1048576.0, p[0].hot_per_layer,
                            double(p[1].kv_cache_bytes) / 1048576.0, p[1].hot_per_layer,
                            double(p[2].kv_cache_bytes) / 1048576.0, p[2].hot_per_layer);
            }
            std::fflush(stdout);
        }

        // =====================================================================
        // P5K-2C-2: compact 3-bit Lloyd-Max V modes k6v3rot / k5v3rot
        //   planner sizes/hot_cap, decode (dense/sparse) vs FP64 ref + det_2x,
        //   tree T=8 commit/rollback parity, prefill T=512 sparse/dense parity.
        // =====================================================================
        {
            CompactV3MasterCache m6, m5;
            build_compact_v3_master_cache(4096, 6, q4m, m6);
            build_compact_v3_master_cache(4096, 5, q4m, m5);
            std::printf("QSA compact V3 master caches built: k6v3=%d B/cell k5v3=%d B/cell\n",
                        compact_cell_stride(m6.k_bytes), compact_cell_stride(m5.k_bytes));
            for (int ctx : {8192, 65536, 131072}) {
                const uint64_t pt_bytes = 10ull * uint64_t(ctx / 128) * 4ull;
                VramPlanConfig c = vcfg;
                c.max_ctx_tokens = ctx;
                c.hot_experts_per_layer_cap = 256;
                c.usable_vram_bytes = 0;
                VramPlan p6v4{}, p6v3{}, p5v3{};
                c.kv_mode = kQsaKvK6V4Rot; p6v4 = plan_vram(c);
                c.kv_mode = kQsaKvK6V3Rot; p6v3 = plan_vram(c);
                c.kv_mode = kQsaKvK5V3Rot; p5v3 = plan_vram(c);
                require_gate("P5K2C2 planner k6v3rot KV bytes exact",
                             p6v3.kv_cache_bytes ==
                                 10ull * qsa_layer_kv_bytes(kQsaKvK6V3Rot, uint64_t(ctx)) +
                                     pt_bytes);
                require_gate("P5K2C2 planner k5v3rot KV bytes exact",
                             p5v3.kv_cache_bytes ==
                                 10ull * qsa_layer_kv_bytes(kQsaKvK5V3Rot, uint64_t(ctx)) +
                                     pt_bytes);
                require_gate("P5K2C2 planner k6v3rot 658 B/cell",
                             p6v3.kv_bytes_per_cell == 658ull);
                require_gate("P5K2C2 planner k5v3rot 594 B/cell",
                             p5v3.kv_bytes_per_cell == 594ull);
                require_gate("P5K2C2 planner hot_cap k6v3>=k6v4",
                             p6v3.hot_per_layer >= p6v4.hot_per_layer);
                require_gate("P5K2C2 planner hot_cap k5v3>=k6v3",
                             p5v3.hot_per_layer >= p6v3.hot_per_layer);
                std::printf("UNIT P5K2C2 planner ctx=%6d k6v4 kv=%.2f MiB hot=%d | "
                            "k6v3 kv=%.2f MiB hot=%d | k5v3 kv=%.2f MiB hot=%d\n",
                            ctx, double(p6v4.kv_cache_bytes) / 1048576.0, p6v4.hot_per_layer,
                            double(p6v3.kv_cache_bytes) / 1048576.0, p6v3.hot_per_layer,
                            double(p5v3.kv_cache_bytes) / 1048576.0, p5v3.hot_per_layer);
            }
            std::fflush(stdout);

            const int Tsp = 512;
            PrefillDenseScratch pf512;
            if (!prefill_dense_scratch_init(pf512, Tsp, 8192, stream, err))
                throw std::runtime_error(err);
            if (!qsa_prefill_scratch_init(q4ctx, Tsp, stream, err))
                throw std::runtime_error(err);
            const size_t yn = size_t(Tsp) * 2048;
            std::vector<float> xsp(yn);
            uint64_t xrng = 0x6b367653125ull;
            for (float& v : xsp) v = det_normalish(xrng) * 0.5f;
            float *d_xsp = nullptr, *d_ysp = nullptr;
            P2_CUDA_TRY(cudaMalloc(&d_xsp, yn * 4));
            P2_CUDA_TRY(cudaMalloc(&d_ysp, yn * 4));
            P2_CUDA_TRY(cudaMemcpy(d_xsp, xsp.data(), yn * 4, cudaMemcpyHostToDevice));

            for (int mi = 0; mi < 2; ++mi) {
                const int mode = mi == 0 ? kQsaKvK6V3Rot : kQsaKvK5V3Rot;
                const char* label = mi == 0 ? "k6v3rot" : "k5v3rot";
                const CompactV3MasterCache& mc = mi == 0 ? m6 : m5;
                const int k_bytes = mc.k_bytes;
                q4ctx.kv_mode = mode;
                auto gate = [&](const std::string& s, bool ok) {
                    require_gate(s.c_str(), ok);
                };
                auto reset_pools = [&](int n_pre) {
                    zero_qsa_compact_pools(Q3, plan, k_bytes, stream);
                    if (n_pre > 0) prefill_qsa_compact_pools(Q3, mc, n_pre, stream);
                };

                // ---- (a) decode T=1/T=8 dense+sparse vs FP64 ref + det_2x ----
                auto run_dec = [&](const std::string& name, int pos0, int T) {
                    std::vector<float> y1(size_t(T) * 2048), y2(size_t(T) * 2048);
                    std::vector<int32_t> kept_cnt(T), sel_cnt(T);
                    std::vector<int32_t> kept_cells(size_t(T) * 2052), sel_pools(size_t(T) * 512);
                    const int max_pools = q4ctx.max_pools;
                    std::vector<float> pscores(size_t(T) * max_pools);
                    for (int rep = 0; rep < 2; ++rep) {
                        reset_pools(pos0);
                        qsa_forward_launch(Q3, qpt, plan.kv_pages_per_layer, d_x, T, pos0,
                                           q4ctx, dense, d_y, stream);
                        P2_CUDA_TRY(cudaStreamSynchronize(stream));
                        P2_CUDA_TRY(cudaMemcpy((rep ? y2 : y1).data(), d_y,
                                               size_t(T) * 2048 * 4, cudaMemcpyDeviceToHost));
                        if (rep == 0) {
                            P2_CUDA_TRY(cudaMemcpy(kept_cnt.data(), q4ctx.kept_count,
                                                   size_t(T) * 4, cudaMemcpyDeviceToHost));
                            P2_CUDA_TRY(cudaMemcpy(kept_cells.data(), q4ctx.kept_cells,
                                                   kept_cells.size() * 4, cudaMemcpyDeviceToHost));
                            P2_CUDA_TRY(cudaMemcpy(sel_cnt.data(), q4ctx.sel_count,
                                                   size_t(T) * 4, cudaMemcpyDeviceToHost));
                            P2_CUDA_TRY(cudaMemcpy(sel_pools.data(), q4ctx.sel_pools,
                                                   sel_pools.size() * 4, cudaMemcpyDeviceToHost));
                            P2_CUDA_TRY(cudaMemcpy(pscores.data(), q4ctx.pool_scores,
                                                   pscores.size() * 4, cudaMemcpyDeviceToHost));
                        }
                    }
                    const bool det = std::memcmp(y1.data(), y2.data(), y1.size() * 4) == 0;
                    if (!qsa_ref_set_cache(qref, pos0, mc.k_f16.data(), mc.v_f16.data(),
                                           mc.idx_f16.data()))
                        throw std::runtime_error("qsa_ref_set_cache compact failed");
                    std::vector<double> yref(size_t(T) * 2048);
                    std::vector<std::vector<double>> ref_scores;
                    if (!qsa_ref_forward(qref, x_host.data(), T, pos0, yref.data(), nthreads,
                                         err, nullptr, &ref_scores))
                        throw std::runtime_error("qsa_ref_forward compact: " + err);
                    const Parity par = compare_f64_f32(yref.data(), y1.data(), yref.size());
                    bool kept_ok = true, idx_ok = true;
                    int sel_total = 0, sel_overlap = 0;
                    std::vector<double> rsc;
                    std::vector<float> gsc;
                    for (int t = 0; t < T; ++t) {
                        const int n_cells = pos0 + t + 1;
                        const int n_vis = n_cells >> 2;
                        const int tail = n_cells & 3;
                        const int expected =
                            (n_vis <= 512) ? n_cells : (2048 + tail);
                        if (kept_cnt[t] != expected) kept_ok = false;
                        int prev = -1;
                        for (int i = 0; i < kept_cnt[t]; ++i) {
                            const int c = kept_cells[size_t(t) * 2052 + i];
                            if (c < 0 || c >= n_cells || c <= prev) kept_ok = false;
                            prev = c;
                        }
                        const int nv = int(ref_scores[size_t(t)].size());
                        if (nv > 0) {
                            if (nv != n_vis) idx_ok = false;
                            rsc.insert(rsc.end(), ref_scores[size_t(t)].begin(),
                                       ref_scores[size_t(t)].end());
                            gsc.insert(gsc.end(), pscores.begin() + size_t(t) * max_pools,
                                       pscores.begin() + size_t(t) * max_pools + nv);
                            std::vector<int> ord(n_vis);
                            std::iota(ord.begin(), ord.end(), 0);
                            std::sort(ord.begin(), ord.end(), [&](int a, int b) {
                                const double sa = ref_scores[size_t(t)][a];
                                const double sb = ref_scores[size_t(t)][b];
                                if (sa != sb) return sa > sb;
                                return a < b;
                            });
                            std::vector<char> ref_sel(n_vis, 0);
                            for (int k = 0; k < 512; ++k) ref_sel[ord[k]] = 1;
                            int got = 0, hit = 0;
                            const int lim = sel_cnt[t] < 512 ? sel_cnt[t] : 512;
                            for (int k = 0; k < lim; ++k) {
                                const int pl = sel_pools[size_t(t) * 512 + k];
                                if (pl >= 0 && pl < n_vis && ref_sel[pl]) ++hit;
                                ++got;
                            }
                            sel_total += 512;
                            sel_overlap += hit;
                            if (got != 512) idx_ok = false;
                        }
                    }
                    const Parity idx_par = compare_f64_f32(rsc.data(), gsc.data(), rsc.size());
                    gate(std::string("P5K2C2 ") + label + " decode " + name + " det_2x", det);
                    gate(std::string("P5K2C2 ") + label + " decode " + name + " kept list",
                         kept_ok);
                    gate(std::string("P5K2C2 ") + label + " decode " + name + " sel/idx consistency",
                         idx_ok);
                    gate(std::string("P5K2C2 ") + label + " decode " + name + " cos>0.96",
                         par.cos > 0.96);
                    gate(std::string("P5K2C2 ") + label + " decode " + name + " relL2<0.25",
                         par.rel_l2 < 0.25);
                    double ov = 0.0;
                    if (sel_total > 0) {
                        gate(std::string("P5K2C2 ") + label + " decode " + name +
                                 " idx scores relL2<1e-2",
                             idx_par.rel_l2 < 1e-2);
                        gate(std::string("P5K2C2 ") + label + " decode " + name +
                                 " idx_cos>0.999",
                             idx_par.cos > 0.999);
                        ov = double(sel_overlap) / double(sel_total);
                        gate(std::string("P5K2C2 ") + label + " decode " + name +
                                 " top512 overlap>=99%",
                             ov >= 0.99);
                    }
                    std::printf("UNIT P5K2C2 %s decode %-9s pos0=%5d T=%d cos=%.9f relL2=%.3g "
                                "det=%d kept_ok=%d idx_cos=%.9f idx_relL2=%.3g overlap=%.4f\n",
                                label, name.c_str(), pos0, T, par.cos, par.rel_l2,
                                det ? 1 : 0, kept_ok ? 1 : 0, idx_par.cos, idx_par.rel_l2, ov);
                    std::fflush(stdout);
                };
                run_dec("dense_T1", 2047, 1);
                run_dec("sparse_T1", 4095, 1);
                run_dec("sparse_T8", 4088, 8);

                // ---- (b) tree T=8 commit/rollback parity ----
                {
                    const int t_start = 2047;
                    TreeMeta tm{};
                    tm.start = t_start;
                    tm.T = 8;
                    const int parent[8] = {-1, 0, 1, 2, 3, 3, 1, 6};
                    const uint8_t depth[8] = {0, 1, 2, 3, 4, 4, 2, 3};
                    for (int t = 0; t < 8; ++t) {
                        tm.pos[t] = t_start + int(depth[t]);
                        tm.depth[t] = depth[t];
                        tm.parent[t] = parent[t] < 0 ? uint8_t(255) : uint8_t(parent[t]);
                        tm.save_slot[t] = -1;
                        tm.load_slot[t] = -1;
                        int m = 0, u = t;
                        while (u >= 0) { m |= (1 << u); u = parent[u]; }
                        tm.mask[t] = uint16_t(m);
                    }
                    TreeMeta* d_tm = nullptr;
                    P2_CUDA_TRY(cudaMalloc(&d_tm, sizeof(TreeMeta)));
                    P2_CUDA_TRY(cudaMemcpy(d_tm, &tm, sizeof(TreeMeta),
                                           cudaMemcpyHostToDevice));
                    std::vector<float> tree_x(x_host.begin(), x_host.begin() + size_t(8) * 2048);
                    std::vector<float> win_x(x_host.begin(), x_host.begin() + size_t(5) * 2048);
                    float *d_tree_x = nullptr, *d_win_x = nullptr;
                    P2_CUDA_TRY(cudaMalloc(&d_tree_x, tree_x.size() * 4));
                    P2_CUDA_TRY(cudaMalloc(&d_win_x, win_x.size() * 4));
                    P2_CUDA_TRY(cudaMemcpy(d_tree_x, tree_x.data(), tree_x.size() * 4,
                                           cudaMemcpyHostToDevice));
                    P2_CUDA_TRY(cudaMemcpy(d_win_x, win_x.data(), win_x.size() * 4,
                                           cudaMemcpyHostToDevice));
                    auto build_commit = [&](int start, int produced) {
                        QsaCommitDesc cd{};
                        cd.nlayers = 1;
                        cd.start = start;
                        cd.kv_mode = mode;
                        cd.path.produced = produced;
                        for (int i = 0; i < produced; ++i) cd.path.node[i] = i;
                        cd.k_tree = q4ctx.k_tree;
                        cd.k_tree_sc = q4ctx.k_tree_sc;
                        cd.v_tree = q4ctx.v_tree;
                        cd.v_tree_sc = q4ctx.v_tree_sc;
                        cd.idx_tree = q4ctx.idx_tree;
                        cd.idx_tree_sc = q4ctx.idx_tree_sc;
                        cd.pool_tree = q4ctx.pool_tree;
                        cd.pool_tree_sc = q4ctx.pool_tree_sc;
                        cd.k_pool[0] = Q3.k_pool;
                        cd.k_scale[0] = Q3.k_scale;
                        cd.v_pool[0] = Q3.v_pool;
                        cd.v_scale[0] = Q3.v_scale;
                        cd.idx_pool[0] = Q3.idx_pool;
                        cd.idx_scale[0] = Q3.idx_scale;
                        cd.idx_ring[0] = Q3.idx_ring;
                        cd.idx_ring_sc[0] = Q3.idx_ring_sc;
                        cd.page_table[0] = qpt;
                        return cd;
                    };
                    std::vector<uint8_t> committed_a, committed_b, linear_cells;
                    std::vector<float> ty1(size_t(8) * 2048), ty2(size_t(8) * 2048);
                    for (int rep = 0; rep < 2; ++rep) {
                        reset_pools(t_start);
                        qsa_forward_tree_launch_dev(Q3, qpt, plan.kv_pages_per_layer, d_tree_x,
                                                    8, q4ctx, dense, d_y, true, d_tm, stream);
                        const QsaCommitDesc cd = build_commit(t_start, 5);
                        qsa_tree_commit_launch(cd, stream);
                        P2_CUDA_TRY(cudaStreamSynchronize(stream));
                        P2_CUDA_TRY(cudaMemcpy((rep ? ty2 : ty1).data(), d_y,
                                               ty1.size() * 4, cudaMemcpyDeviceToHost));
                        const std::vector<uint8_t> snap =
                            snap_compact_cells(Q3, k_bytes, t_start, 5, stream);
                        if (rep == 0) committed_a = snap; else committed_b = snap;
                    }
                    reset_pools(t_start);
                    qsa_forward_launch(Q3, qpt, plan.kv_pages_per_layer, d_win_x, 5, t_start,
                                       q4ctx, dense, d_y, stream);
                    P2_CUDA_TRY(cudaStreamSynchronize(stream));
                    std::vector<float> lin_y(size_t(5) * 2048);
                    P2_CUDA_TRY(cudaMemcpy(lin_y.data(), d_y, lin_y.size() * 4,
                                           cudaMemcpyDeviceToHost));
                    linear_cells = snap_compact_cells(Q3, k_bytes, t_start, 5, stream);
                    const bool commit_exact = committed_a == linear_cells;
                    const bool commit_det = committed_a == committed_b &&
                                            std::memcmp(ty1.data(), ty2.data(), ty1.size() * 4) == 0;
                    const int stride = compact_cell_stride(k_bytes);
                    const size_t idx_off = size_t(k_bytes) + 32 + 192 + 32;
                    auto pooled_present = [&](const std::vector<uint8_t>& buf, int ci) {
                        const size_t base = size_t(ci) * size_t(stride);
                        for (size_t k = idx_off + 72; k < idx_off + 136; ++k)
                            if (buf[base + k] != 0) return true;
                        for (size_t k = idx_off + 136; k < idx_off + 144; ++k)
                            if (buf[base + k] != 0) return true;
                        return false;
                    };
                    const bool pooled_ok = committed_a.size() == size_t(5) * size_t(stride) &&
                                           pooled_present(committed_a, 0) &&
                                           pooled_present(committed_a, 4);
                    std::vector<double> lin_d(lin_y.begin(), lin_y.end());
                    const Parity win_par = compare_f64_f32(lin_d.data(), ty1.data(), lin_d.size());
                    float* d_tin = nullptr;
                    P2_CUDA_TRY(cudaMalloc(&d_tin, size_t(8) * 2048 * 4));
                    std::vector<float> node_seq(size_t(8) * 2048);
                    for (int t = 0; t < 8; ++t) {
                        int path[16];
                        const int d = depth[t];
                        int u = t;
                        for (int k = d; k >= 0; --k) { path[k] = u; u = parent[u]; }
                        const int Tp = d + 1;
                        std::vector<float> pin(size_t(Tp) * 2048);
                        for (int k = 0; k < Tp; ++k)
                            std::memcpy(&pin[size_t(k) * 2048],
                                        &x_host[size_t(path[k]) * 2048], 2048 * 4);
                        P2_CUDA_TRY(cudaMemcpy(d_tin, pin.data(), pin.size() * 4,
                                               cudaMemcpyHostToDevice));
                        reset_pools(t_start);
                        qsa_forward_launch(Q3, qpt, plan.kv_pages_per_layer, d_tin, Tp,
                                           t_start, q4ctx, dense, d_y, stream);
                        P2_CUDA_TRY(cudaStreamSynchronize(stream));
                        P2_CUDA_TRY(cudaMemcpy(&node_seq[size_t(t) * 2048],
                                               d_y + size_t(d) * 2048, 2048 * 4,
                                               cudaMemcpyDeviceToHost));
                    }
                    P2_CUDA_TRY(cudaFree(d_tin));
                    std::vector<double> seq_d(node_seq.begin(), node_seq.end());
                    const Parity node_par = compare_f64_f32(seq_d.data(), ty1.data(), seq_d.size());
                    const bool node_bitexact =
                        std::memcmp(node_seq.data(), ty1.data(), node_seq.size() * 4) == 0;
                    const bool win_bitexact =
                        std::memcmp(lin_y.data(), ty1.data(), lin_y.size() * 4) == 0;
                    if (!qsa_ref_set_cache(qref, t_start, mc.k_f16.data(), mc.v_f16.data(),
                                           mc.idx_f16.data()))
                        throw std::runtime_error("qsa_ref_set_cache compact tree failed");
                    std::vector<double> yref(size_t(5) * 2048);
                    if (!qsa_ref_forward(qref, win_x.data(), 5, t_start, yref.data(), nthreads,
                                         err))
                        throw std::runtime_error("qsa_ref_forward compact tree: " + err);
                    const Parity ref_par = compare_f64_f32(yref.data(), ty1.data(), yref.size());
                    gate(std::string("P5K2C2 ") + label + " tree commit bit-exact vs linear",
                         commit_exact);
                    gate(std::string("P5K2C2 ") + label + " tree commit determinism", commit_det);
                    gate(std::string("P5K2C2 ") + label + " tree pooled cells committed",
                         pooled_ok);
                    gate(std::string("P5K2C2 ") + label + " tree win relL2<1e-5",
                         win_par.rel_l2 < 1e-5);
                    gate(std::string("P5K2C2 ") + label + " tree win bitexact", win_bitexact);
                    gate(std::string("P5K2C2 ") + label + " tree nodes relL2<1e-5",
                         node_par.rel_l2 < 1e-5);
                    gate(std::string("P5K2C2 ") + label + " tree nodes bitexact", node_bitexact);
                    gate(std::string("P5K2C2 ") + label + " tree cos>0.96", ref_par.cos > 0.96);
                    gate(std::string("P5K2C2 ") + label + " tree relL2<0.25",
                         ref_par.rel_l2 < 0.25);
                    std::printf("UNIT P5K2C2 %s tree T=8: cells=5 bytes=%zu commit_exact=%d "
                                "det=%d pooled=%d win_relL2=%.3g win_bitexact=%d "
                                "nodes_relL2=%.3g nodes_bitexact=%d ref_cos=%.9f ref_relL2=%.3g\n",
                                label, committed_a.size(), commit_exact ? 1 : 0,
                                commit_det ? 1 : 0, pooled_ok ? 1 : 0, win_par.rel_l2,
                                win_bitexact ? 1 : 0, node_par.rel_l2, node_bitexact ? 1 : 0,
                                ref_par.cos, ref_par.rel_l2);
                    std::fflush(stdout);
                    cudaFree(d_tm);
                    cudaFree(d_tree_x);
                    cudaFree(d_win_x);
                }

                // ---- (c) prefill T=512 sparse + dense parity + det_2x ----
                {
                    const int p0 = 2048;
                    const int maxp = q4ctx.max_pools;
                    auto run_pf = [&](std::vector<float>& out, int pos0, int n_pre,
                                      bool compute_scores) {
                        reset_pools(n_pre);
                        if (!compute_scores)
                            P2_CUDA_TRY(cudaMemsetAsync(
                                q4ctx.pool_scores_l, 0,
                                size_t(q4ctx.pool_scores_rows) * size_t(maxp) * 4, stream));
                        int pv = pos0;
                        P2_CUDA_TRY(cudaMemcpyAsync(q4ctx.pos_dev, &pv, 4,
                                                    cudaMemcpyHostToDevice, stream));
                        qsa_forward_prefill_launch_dev(Q3, qpt, plan.kv_pages_per_layer, d_xsp,
                                                       Tsp, pos0, q4ctx, pf512, d_ysp,
                                                       compute_scores, stream);
                        P2_CUDA_TRY(cudaStreamSynchronize(stream));
                        P2_CUDA_TRY(cudaMemcpy(out.data(), d_ysp, yn * 4,
                                               cudaMemcpyDeviceToHost));
                    };
                    // Sparse prefill (pos0=2048 > 2047).
                    std::vector<float> got(yn), got2(yn), gotf(yn), gotc(yn);
                    run_pf(got, p0, p0, true);
                    run_pf(got2, p0, p0, true);
                    const bool det = std::memcmp(got.data(), got2.data(), yn * 4) == 0;
                    run_pf(gotf, p0, p0, false);
                    reset_pools(p0);
                    P2_CUDA_TRY(cudaMemsetAsync(q4ctx.pool_scores, 0,
                                                size_t(16) * size_t(maxp) * 4, stream));
                    for (int c = 0; c < Tsp / 16; ++c) {
                        const int pc = p0 + c * 16;
                        P2_CUDA_TRY(cudaMemcpyAsync(q4ctx.pos_dev, &pc, 4,
                                                    cudaMemcpyHostToDevice, stream));
                        qsa_forward_launch_dev(Q3, qpt, plan.kv_pages_per_layer,
                                               d_xsp + size_t(c) * 16 * 2048, 16, q4ctx,
                                               dense, d_ysp, false, stream);
                        P2_CUDA_TRY(cudaStreamSynchronize(stream));
                        P2_CUDA_TRY(cudaMemcpy(gotc.data() + size_t(c) * 16 * 2048, d_ysp,
                                               size_t(16) * 2048 * 4, cudaMemcpyDeviceToHost));
                    }
                    std::vector<double> gotcd(gotc.begin(), gotc.end());
                    const Parity pfseq = compare_f64_f32(gotcd.data(), gotf.data(), yn);
                    std::vector<float> gotc2(yn);
                    reset_pools(p0);
                    for (int c = 0; c < Tsp / 16; ++c) {
                        const int pc = p0 + c * 16;
                        P2_CUDA_TRY(cudaMemcpyAsync(q4ctx.pos_dev, &pc, 4,
                                                    cudaMemcpyHostToDevice, stream));
                        qsa_forward_launch_dev(Q3, qpt, plan.kv_pages_per_layer,
                                               d_xsp + size_t(c) * 16 * 2048, 16, q4ctx,
                                               dense, d_ysp, true, stream);
                        P2_CUDA_TRY(cudaStreamSynchronize(stream));
                        P2_CUDA_TRY(cudaMemcpy(gotc2.data() + size_t(c) * 16 * 2048, d_ysp,
                                               size_t(16) * 2048 * 4, cudaMemcpyDeviceToHost));
                    }
                    std::vector<double> gotc2d(gotc2.begin(), gotc2.end());
                    const Parity pfull = compare_f64_f32(gotc2d.data(), got.data(), yn);
                    gate(std::string("P5K2C2 ") + label + " sparse prefill T512 det_2x", det);
                    gate(std::string("P5K2C2 ") + label + " sparse prefill T512 vs decode cos",
                         pfseq.cos > 0.999995);
                    gate(std::string("P5K2C2 ") + label + " sparse prefill T512 vs decode relL2",
                         pfseq.rel_l2 < 2.5e-3);
                    gate(std::string("P5K2C2 ") + label + " sparse prefill T512 full-path cos",
                         pfull.cos > 0.999);
                    gate(std::string("P5K2C2 ") + label + " sparse prefill T512 full-path relL2",
                         pfull.rel_l2 < 2e-2);
                    std::printf("UNIT P5K2C2 %s sparse prefill T=512 pos0=2048: vs decode(forced sel) "
                                "relL2=%.3g cos=%.9f det=%d | full-path vs decode relL2=%.3g "
                                "cos=%.9f\n",
                                label, pfseq.rel_l2, pfseq.cos, det ? 1 : 0, pfull.rel_l2,
                                pfull.cos);
                    std::fflush(stdout);

                    // Dense causal prefill (pos0=0, T=512).
                    {
                        const int pzero = 0;
                        std::vector<float> dgot(yn), dgot2(yn), dgotc(yn);
                        run_pf(dgot, pzero, Tsp, false);
                        run_pf(dgot2, pzero, Tsp, false);
                        const bool ddet = std::memcmp(dgot.data(), dgot2.data(), yn * 4) == 0;
                        reset_pools(Tsp);
                        for (int c = 0; c < Tsp / 16; ++c) {
                            const int pc = c * 16;
                            P2_CUDA_TRY(cudaMemcpyAsync(q4ctx.pos_dev, &pc, 4,
                                                        cudaMemcpyHostToDevice, stream));
                            qsa_forward_launch_dev(Q3, qpt, plan.kv_pages_per_layer,
                                                   d_xsp + size_t(c) * 16 * 2048, 16, q4ctx,
                                                   dense, d_ysp, false, stream);
                            P2_CUDA_TRY(cudaStreamSynchronize(stream));
                            P2_CUDA_TRY(cudaMemcpy(dgotc.data() + size_t(c) * 16 * 2048,
                                                   d_ysp, size_t(16) * 2048 * 4,
                                                   cudaMemcpyDeviceToHost));
                        }
                        std::vector<double> dgotcd(dgotc.begin(), dgotc.end());
                        const Parity pdense =
                            compare_f64_f32(dgotcd.data(), dgot.data(), yn);
                        gate(std::string("P5K2C2 ") + label + " dense prefill T512 det_2x",
                             ddet);
                        gate(std::string("P5K2C2 ") + label +
                                 " dense prefill T512 vs decode cos>0.999995",
                             pdense.cos > 0.999995);
                        gate(std::string("P5K2C2 ") + label +
                                 " dense prefill T512 vs decode relL2<2.5e-3",
                             pdense.rel_l2 < 2.5e-3);
                        std::printf("UNIT P5K2C2 %s dense prefill T=512 pos0=0: vs decode "
                                    "relL2=%.3g cos=%.9f det=%d\n",
                                    label, pdense.rel_l2, pdense.cos, ddet ? 1 : 0);
                        std::fflush(stdout);
                    }
                }
            }
            P2_CUDA_TRY(cudaFree(d_xsp));
            P2_CUDA_TRY(cudaFree(d_ysp));
            qsa_prefill_scratch_free(q4ctx);
            prefill_dense_scratch_free(pf512);
            q4ctx.kv_mode = kQsaKvQ4Rot;
        }

        // =====================================================================
        // e) router + shared_expert layer 0
        // =====================================================================
        RouterSharedRef rsref;
        if (!router_shared_ref_load(model, 0, rsref, nthreads, err)) throw std::runtime_error(err);
        // P5B-4b: deploy shared gate/up/down on the same dense weight grid as
        // the GPU (Q8/Q4/Q5/Q6) and verify the packed layout decode.
        {
            const SharedGpu& SW = gpu.layers[0].shared;
            apply_dense_ref_quant(rsref.gate, SW.gate.quant);
            apply_dense_ref_quant(rsref.up, SW.up.quant);
            apply_dense_ref_quant(rsref.down, SW.down.quant);
            require_gate("dense packed reconstruct shared_gate matches ref grid",
                         check_gpu_dense_pack("shared_gate", SW.gate, rsref.gate) < 1e-3);
            require_gate("dense packed reconstruct shared_up matches ref grid",
                         check_gpu_dense_pack("shared_up", SW.up, rsref.up) < 1e-3);
            require_gate("dense packed reconstruct shared_down matches ref grid",
                         check_gpu_dense_pack("shared_down", SW.down, rsref.down) < 1e-3);
        }
        struct RouterCaseRes {
            int T = 0;
            Parity par_shared, par_weights;
            bool det = false;
            int ids_matches = 0, ids_total = 0;
        };
        std::vector<RouterCaseRes> router_res;
        for (int T : {1, 8}) {
            RouterCaseRes rr;
            rr.T = T;
            std::vector<float> sh1(size_t(T) * 2048), sh2(size_t(T) * 2048);
            std::vector<int32_t> ids1(size_t(T) * 8), ids2(size_t(T) * 8);
            std::vector<float> w1(size_t(T) * 8), w2(size_t(T) * 8);
            router_launch_fused(gpu.layers[0].router, d_x, T, rss, nullptr, nullptr, stream);
            shared_expert_fused_launch(gpu.layers[0].shared, d_x, rss, dense, T, stream);
            P2_CUDA_TRY(cudaStreamSynchronize(stream));
            P2_CUDA_TRY(cudaMemcpy(sh1.data(), rss.sh_gated, sh1.size() * 4, cudaMemcpyDeviceToHost));
            P2_CUDA_TRY(cudaMemcpy(ids1.data(), rss.top_ids, ids1.size() * 4, cudaMemcpyDeviceToHost));
            P2_CUDA_TRY(cudaMemcpy(w1.data(), rss.top_weights, w1.size() * 4, cudaMemcpyDeviceToHost));
            router_launch_fused(gpu.layers[0].router, d_x, T, rss, nullptr, nullptr, stream);
            shared_expert_fused_launch(gpu.layers[0].shared, d_x, rss, dense, T, stream);
            P2_CUDA_TRY(cudaStreamSynchronize(stream));
            P2_CUDA_TRY(cudaMemcpy(sh2.data(), rss.sh_gated, sh2.size() * 4, cudaMemcpyDeviceToHost));
            P2_CUDA_TRY(cudaMemcpy(ids2.data(), rss.top_ids, ids2.size() * 4, cudaMemcpyDeviceToHost));
            P2_CUDA_TRY(cudaMemcpy(w2.data(), rss.top_weights, w2.size() * 4, cudaMemcpyDeviceToHost));
            rr.det = std::memcmp(sh1.data(), sh2.data(), sh1.size() * 4) == 0 &&
                     std::memcmp(ids1.data(), ids2.data(), ids1.size() * 4) == 0 &&
                     std::memcmp(w1.data(), w2.data(), w1.size() * 4) == 0;
            std::vector<double> shref, wref;
            std::vector<int> idsref;
            if (!router_shared_ref_forward(rsref, x_host.data(), T, shref, idsref, wref, nthreads))
                throw std::runtime_error("router_shared_ref_forward failed");
            rr.par_shared = compare_f64_f32(shref.data(), sh1.data(), shref.size());
            rr.par_weights = compare_f64_f32(wref.data(), w1.data(), wref.size());
            rr.ids_total = T * 8;
            rr.ids_matches = 0;
            for (int i = 0; i < rr.ids_total; ++i)
                if (int(ids1[i]) == idsref[size_t(i)]) ++rr.ids_matches;
            require_gate(T == 1 ? "router_shared T=1 shared cos>0.9998" : "router_shared T=8 shared cos>0.9998",
                         rr.par_shared.cos > kQ8CosGate);
            require_gate(T == 1 ? "router_shared T=1 weights cos>0.9999" : "router_shared T=8 weights cos>0.9999",
                         rr.par_weights.cos > 0.9999);
            require_gate(T == 1 ? "router_shared T=1 top8 ids exact" : "router_shared T=8 top8 ids exact",
                         rr.ids_matches == rr.ids_total);
            require_gate(T == 1 ? "router_shared T=1 det_2x" : "router_shared T=8 det_2x", rr.det);
            std::printf("UNIT router+shared T=%d: shared relL2=%.3g cos=%.9f | weights relL2=%.3g cos=%.9f | ids %d/%d | det=%d\n",
                        T, rr.par_shared.rel_l2, rr.par_shared.cos, rr.par_weights.rel_l2,
                        rr.par_weights.cos, rr.ids_matches, rr.ids_total, rr.det ? 1 : 0);
            std::fflush(stdout);
            router_res.push_back(rr);
        }

        // =====================================================================
        // e2) HC mixer layer 0 (packed Q8/Q4/Q5/Q6 down/up mma + inject Q8)
        // vs FP64 oracle on the same dense weight grids
        // =====================================================================
        {
            GpuHcContext hcctx;
            if (!hc_gpu_scratch_init(hcctx, 16, stream, err)) throw std::runtime_error(err);
            const HcGpu& hw = gpu.layers[0].hc_mlp;
            hcctx.down_w = hw.down.w; hcctx.down_sc = hw.down.scale;
            hcctx.up_w = hw.up.w; hcctx.up_sc = hw.up.scale;
            hcctx.inject_w = hw.inject.w; hcctx.inject_sc = hw.inject.scale;
            hcctx.norm = reinterpret_cast<const __half*>(hw.norm);
            for (int T : {1, 8}) {
                const size_t nres = size_t(T) * 8192;
                std::vector<float> res_in(nres), mixed_host(size_t(T) * 2048), inj_host(size_t(T) * 4);
                std::vector<double> res_d(nres), mixed_ref(size_t(T) * 2048), inj_ref(size_t(T) * 4);
                for (size_t i = 0; i < nres; ++i) {
                    res_in[i] = det_normalish(rng) * 0.5f;
                    res_d[i] = res_in[i];
                }
                float *d_res = nullptr, *d_mix = nullptr;
                P2_CUDA_TRY(cudaMalloc(&d_res, nres * 4));
                P2_CUDA_TRY(cudaMalloc(&d_mix, size_t(T) * 2048 * 4));
                bool det = false;
                Parity pmix{}, pinj{};
                for (int rep = 0; rep < 2; ++rep) {
                    P2_CUDA_TRY(cudaMemcpy(d_res, res_in.data(), nres * 4, cudaMemcpyHostToDevice));
                    hc_gpu_mix_combine_launch(hcctx, d_res, nullptr, nullptr, T, d_mix, stream);
                    P2_CUDA_TRY(cudaStreamSynchronize(stream));
                    std::vector<float> m2(size_t(T) * 2048), j2(size_t(T) * 4);
                    P2_CUDA_TRY(cudaMemcpy(m2.data(), d_mix, m2.size() * 4, cudaMemcpyDeviceToHost));
                    P2_CUDA_TRY(cudaMemcpy(j2.data(), hcctx.inj, j2.size() * 4, cudaMemcpyDeviceToHost));
                    if (rep == 0) {
                        mixed_host = m2;
                        inj_host = j2;
                        hc_mix_combine_oracle(model.layers[0].hc_mlp, res_d.data(), nullptr, T,
                                              mixed_ref.data(), nullptr, inj_ref.data(), nullptr);
                        pmix = compare_f64_f32(mixed_ref.data(), mixed_host.data(), mixed_ref.size());
                        pinj = compare_f64_f32(inj_ref.data(), inj_host.data(), inj_ref.size());
                    } else {
                        det = std::memcmp(mixed_host.data(), m2.data(), m2.size() * 4) == 0 &&
                              std::memcmp(inj_host.data(), j2.data(), j2.size() * 4) == 0;
                    }
                }
                P2_CUDA_TRY(cudaFree(d_res));
                P2_CUDA_TRY(cudaFree(d_mix));
                require_gate(T == 1 ? "HC Q8 T=1 mixed cos>0.999" : "HC Q8 T=8 mixed cos>0.999",
                             pmix.cos > 0.999);
                require_gate(T == 1 ? "HC Q8 T=1 inj cos>0.999" : "HC Q8 T=8 inj cos>0.999",
                             pinj.cos > 0.999);
                require_gate(T == 1 ? "HC Q8 T=1 det_2x" : "HC Q8 T=8 det_2x", det);
                std::printf("UNIT HC Q8 T=%d: mixed relL2=%.3g cos=%.9f | inj relL2=%.3g cos=%.9f det=%d\n",
                            T, pmix.rel_l2, pmix.cos, pinj.rel_l2, pinj.cos, det ? 1 : 0);
                std::fflush(stdout);
            }
            // HC Q8 mixer timing (per mixer, T=1 and T=8).
            float *hres = nullptr, *hmix = nullptr;
            P2_CUDA_TRY(cudaMalloc(&hres, size_t(8) * 8192 * 4));
            P2_CUDA_TRY(cudaMalloc(&hmix, size_t(8) * 2048 * 4));
            P2_CUDA_TRY(cudaMemset(hres, 0, size_t(8) * 8192 * 4));
            const Stat hc_q8_t1 = time_gpu(warmup, iters, stream, [&] {
                hc_gpu_mix_combine_launch(hcctx, hres, nullptr, nullptr, 1, hmix, stream);
            });
            const Stat hc_q8_t8 = time_gpu(warmup, iters, stream, [&] {
                hc_gpu_mix_combine_launch(hcctx, hres, nullptr, nullptr, 8, hmix, stream);
            });
            std::printf("TIME HC Q8 mixer: T1=%.2f us T8=%.2f us\n", hc_q8_t1.mean_us, hc_q8_t8.mean_us);
            std::fflush(stdout);
            P2_CUDA_TRY(cudaFree(hres));
            P2_CUDA_TRY(cudaFree(hmix));
            hc_gpu_scratch_free(hcctx);
        }

        // =====================================================================
        // f) lm_head native 5-bit EXL3 [248320,2048]
        // =====================================================================
        const int V = Qwen4Config::kVocab;
        std::vector<float> lm1a(V), lm1b(V), lm8a(size_t(8) * V), lm8b(size_t(8) * V);
        int32_t am1a = -1, am1b = -1;
        std::vector<int32_t> am8a(8), am8b(8);
        lm_head_forward_launch(gpu.lm_head, d_x, 1, lhc, stream);
        lm_head_argmax_launch(lhc.logits, 1, V, lhc.argmax, stream);
        P2_CUDA_TRY(cudaStreamSynchronize(stream));
        P2_CUDA_TRY(cudaMemcpy(lm1a.data(), lhc.logits, size_t(V) * 4, cudaMemcpyDeviceToHost));
        P2_CUDA_TRY(cudaMemcpy(&am1a, lhc.argmax, 4, cudaMemcpyDeviceToHost));
        lm_head_forward_launch(gpu.lm_head, d_x, 1, lhc, stream);
        lm_head_argmax_launch(lhc.logits, 1, V, lhc.argmax, stream);
        P2_CUDA_TRY(cudaStreamSynchronize(stream));
        P2_CUDA_TRY(cudaMemcpy(lm1b.data(), lhc.logits, size_t(V) * 4, cudaMemcpyDeviceToHost));
        P2_CUDA_TRY(cudaMemcpy(&am1b, lhc.argmax, 4, cudaMemcpyDeviceToHost));

        lm_head_forward_launch(gpu.lm_head, d_x, 8, lhc, stream);
        lm_head_argmax_launch(lhc.logits, 8, V, lhc.argmax, stream);
        P2_CUDA_TRY(cudaStreamSynchronize(stream));
        P2_CUDA_TRY(cudaMemcpy(lm8a.data(), lhc.logits, lm8a.size() * 4, cudaMemcpyDeviceToHost));
        P2_CUDA_TRY(cudaMemcpy(am8a.data(), lhc.argmax, size_t(8) * 4, cudaMemcpyDeviceToHost));
        lm_head_forward_launch(gpu.lm_head, d_x, 8, lhc, stream);
        lm_head_argmax_launch(lhc.logits, 8, V, lhc.argmax, stream);
        P2_CUDA_TRY(cudaStreamSynchronize(stream));
        P2_CUDA_TRY(cudaMemcpy(lm8b.data(), lhc.logits, lm8b.size() * 4, cudaMemcpyDeviceToHost));
        P2_CUDA_TRY(cudaMemcpy(am8b.data(), lhc.argmax, size_t(8) * 4, cudaMemcpyDeviceToHost));

        const bool lm_det_t1 = std::memcmp(lm1a.data(), lm1b.data(), lm1a.size() * 4) == 0 && am1a == am1b;
        const bool lm_det_t8 = std::memcmp(lm8a.data(), lm8b.data(), lm8a.size() * 4) == 0 &&
                               std::memcmp(am8a.data(), am8b.data(), 8 * 4) == 0;

        std::vector<double> lm_ref;
        std::printf("lm_head: running FP64 reference on T=8 ...\n");
        std::fflush(stdout);
        const auto t_lmref0 = std::chrono::steady_clock::now();
        if (!ref_lm_head_logits(model, x_host.data(), 8, lm_ref, nthreads, err))
            throw std::runtime_error("ref_lm_head_logits: " + err);
        const double lm_ref_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_lmref0).count();
        const Parity lm_par_t1 = compare_f64_f32(lm_ref.data(), lm1a.data(), size_t(V));
        const Parity lm_par_t8 = compare_f64_f32(lm_ref.data(), lm8a.data(), lm8a.size());
        auto ref_argmax = [&](int t) {
            int best = 0;
            double bv = -INFINITY;
            const double* row = lm_ref.data() + size_t(t) * V;
            for (int i = 0; i < V; ++i) {
                if (row[i] > bv) { bv = row[i]; best = i; }
            }
            return best;
        };
        const int am1_ref = ref_argmax(0);
        int am8_match = 0;
        for (int t = 0; t < 8; ++t)
            if (am8a[t] == ref_argmax(t)) ++am8_match;

        // P5D fused lm_head forward+argmax: bit-exact argmax match vs
        // full-logits path (T=1, T=8 PACKED, T=16 unpacked) + determinism.
        int32_t fa1a = -1, fa1b = -1;
        std::vector<int32_t> fa8a(8), fa8b(8), fa16a(16), fa16b(16);
        lm_head_forward_argmax_launch(gpu.lm_head, d_x, 1, lhc, lhc.argmax, stream);
        P2_CUDA_TRY(cudaStreamSynchronize(stream));
        P2_CUDA_TRY(cudaMemcpy(&fa1a, lhc.argmax, 4, cudaMemcpyDeviceToHost));
        lm_head_forward_argmax_launch(gpu.lm_head, d_x, 1, lhc, lhc.argmax, stream);
        P2_CUDA_TRY(cudaStreamSynchronize(stream));
        P2_CUDA_TRY(cudaMemcpy(&fa1b, lhc.argmax, 4, cudaMemcpyDeviceToHost));
        lm_head_forward_argmax_launch(gpu.lm_head, d_x, 8, lhc, lhc.argmax, stream);
        P2_CUDA_TRY(cudaStreamSynchronize(stream));
        P2_CUDA_TRY(cudaMemcpy(fa8a.data(), lhc.argmax, size_t(8) * 4, cudaMemcpyDeviceToHost));
        lm_head_forward_argmax_launch(gpu.lm_head, d_x, 8, lhc, lhc.argmax, stream);
        P2_CUDA_TRY(cudaStreamSynchronize(stream));
        P2_CUDA_TRY(cudaMemcpy(fa8b.data(), lhc.argmax, size_t(8) * 4, cudaMemcpyDeviceToHost));
        lm_head_forward_launch(gpu.lm_head, d_x, 16, lhc, stream);
        lm_head_argmax_launch(lhc.logits, 16, V, lhc.argmax, stream);
        P2_CUDA_TRY(cudaStreamSynchronize(stream));
        P2_CUDA_TRY(cudaMemcpy(fa16a.data(), lhc.argmax, size_t(16) * 4,
                               cudaMemcpyDeviceToHost));
        lm_head_forward_argmax_launch(gpu.lm_head, d_x, 16, lhc, lhc.argmax, stream);
        P2_CUDA_TRY(cudaStreamSynchronize(stream));
        P2_CUDA_TRY(cudaMemcpy(fa16b.data(), lhc.argmax, size_t(16) * 4,
                               cudaMemcpyDeviceToHost));
        int match8 = 0, match16 = 0;
        for (int t = 0; t < 8; ++t)
            if (fa8a[t] == am8a[t] && fa8b[t] == am8a[t]) ++match8;
        for (int t = 0; t < 16; ++t)
            if (fa16b[t] == fa16a[t]) ++match16;
        require_gate("lm_head fused argmax T=1 exact match",
                     fa1a == am1a && fa1b == am1a);
        require_gate("lm_head fused argmax T=8 exact match", match8 == 8);
        require_gate("lm_head fused argmax T=16 exact match", match16 == 16);
        std::printf("UNIT lm_head fused argmax: T1=%d/%d T8=%d/8 T16=%d/16\n", fa1a,
                    am1_ref, match8, match16);
        std::fflush(stdout);

        require_gate("lm_head T=1 cos>0.9999", lm_par_t1.cos > 0.9999);
        require_gate("lm_head T=8 cos>0.9999", lm_par_t8.cos > 0.9999);
        require_gate("lm_head T=1 det_2x", lm_det_t1);
        require_gate("lm_head T=8 det_2x", lm_det_t8);
        require_gate("lm_head T=1 argmax match", am1a == am1_ref);
        require_gate("lm_head T=8 argmax match", am8_match == 8);
        std::printf("UNIT lm_head T=1: relL2=%.3g maxabs=%.3g cos=%.9f det=%d argmax=%d/%d\n",
                    lm_par_t1.rel_l2, lm_par_t1.max_abs, lm_par_t1.cos, lm_det_t1 ? 1 : 0, am1a,
                    am1_ref);
        std::printf("UNIT lm_head T=8: relL2=%.3g maxabs=%.3g cos=%.9f det=%d argmax=%d/8 (ref %.1fs)\n",
                    lm_par_t8.rel_l2, lm_par_t8.max_abs, lm_par_t8.cos, lm_det_t8 ? 1 : 0,
                    am8_match, lm_ref_s);
        std::fflush(stdout);

        // =====================================================================
        // P5C-2B: large-M (M=128) prefill unit parity
        //   dense prefill GEMM (+qkvz split) vs 8 x T=16 packed path,
        //   F16 Tensor-Core prefill (router 257x2048 tail + in_b/in_a pair),
        //   QSA M=128 (dense vs FP64 ref; sparse pos 2048 vs T=16 path),
        //   GDN prefill vs FP64 ref + T=16 chunk invariance,
        //   MoE prefill schedule/grouped hot GEMM vs 8 x T=16 path.
        // =====================================================================
        {
            PrefillDenseScratch pf_dense;
            GdnPrefillContext gdn_pf;
            if (!prefill_dense_scratch_init(pf_dense, 128, 8192, stream, err))
                throw std::runtime_error(err);
            if (!gdn_prefill_context_init(gdn_pf, 128, stream, err))
                throw std::runtime_error(err);
            if (!qsa_prefill_scratch_init(qctx, 128, stream, err))
                throw std::runtime_error(err);
            const int M128 = 128;
            std::vector<float> x128(size_t(M128) * 2048);
            for (float& v : x128) v = det_normalish(rng) * 0.5f;
            float *d_x128 = nullptr, *d_y128 = nullptr, *d_big = nullptr, *d_b2 = nullptr,
                  *d_tmp = nullptr;
            P2_CUDA_TRY(cudaMalloc(&d_x128, x128.size() * 4));
            P2_CUDA_TRY(cudaMalloc(&d_y128, size_t(M128) * 2048 * 4));
            P2_CUDA_TRY(cudaMalloc(&d_big, size_t(M128) * 8192 * 4));
            P2_CUDA_TRY(cudaMalloc(&d_b2, size_t(M128) * 4096 * 4));
            P2_CUDA_TRY(cudaMalloc(&d_tmp, size_t(16) * 8192 * 4));
            P2_CUDA_TRY(cudaMemcpy(d_x128, x128.data(), x128.size() * 4, cudaMemcpyHostToDevice));

            // a) dense prefill GEMM: M=128 vs 8 x T=16 packed path.
            {
                auto check_dense = [&](const char* nm, const Q8MatrixGpu& W) {
                    const size_t out_n = size_t(M128) * size_t(W.O);
                    std::vector<float> got(out_n), got2(out_n), ref(out_n);
                    for (int rep = 0; rep < 2; ++rep) {
                        q8_quantize_prefill_launch(d_x128, M128, W.I, pf_dense, stream);
                        q8_gemm_prefill_launch(W, M128, pf_dense, d_big, kPrefillEpiNone,
                                               stream);
                        P2_CUDA_TRY(cudaStreamSynchronize(stream));
                        P2_CUDA_TRY(cudaMemcpy((rep ? got2 : got).data(), d_big, out_n * 4,
                                               cudaMemcpyDeviceToHost));
                    }
                    for (int c = 0; c < 8; ++c) {
                        q8_linear_launch(W, d_x128 + size_t(c) * 16 * W.I, 16, d_tmp, dense,
                                         stream);
                        P2_CUDA_TRY(cudaStreamSynchronize(stream));
                        P2_CUDA_TRY(cudaMemcpy(ref.data() + size_t(c) * 16 * W.O, d_tmp,
                                               size_t(16) * W.O * 4, cudaMemcpyDeviceToHost));
                    }
                    std::vector<double> refd(ref.begin(), ref.end());
                    const Parity par = compare_f64_f32(refd.data(), got.data(), got.size());
                    const bool det = std::memcmp(got.data(), got2.data(), out_n * 4) == 0;
                    require_gate((std::string("P5C2B dense prefill ") + nm +
                                  " M128 relL2<1e-4").c_str(), par.rel_l2 < 1e-4);
                    require_gate((std::string("P5C2B dense prefill ") + nm +
                                  " M128 det_2x").c_str(), det);
                    std::printf("UNIT P5C2B dense %-12s M=128 O=%d I=%d q=%d relL2=%.3g cos=%.9f det=%d\n",
                                nm, W.O, W.I, int(W.quant), par.rel_l2, par.cos,
                                det ? 1 : 0);
                    std::fflush(stdout);
                };
                check_dense("gdn_qkv", G0.qkv);
                check_dense("qsa_q", Q3.q);
                check_dense("shared_gate", gpu.layers[0].shared.gate);
                // fused qkv+z split prefill vs 8 x T=16 qkvz.
                q8_quantize_prefill_launch(d_x128, M128, 2048, pf_dense, stream);
                q8_gemm_prefill_qkvz_launch(G0.qkvz, 8192, 4096, d_big, d_b2, M128, pf_dense,
                                            stream);
                P2_CUDA_TRY(cudaStreamSynchronize(stream));
                std::vector<float> got_qkv(size_t(M128) * 8192), got_z(size_t(M128) * 4096);
                P2_CUDA_TRY(cudaMemcpy(got_qkv.data(), d_big, got_qkv.size() * 4,
                                       cudaMemcpyDeviceToHost));
                P2_CUDA_TRY(cudaMemcpy(got_z.data(), d_b2, got_z.size() * 4,
                                       cudaMemcpyDeviceToHost));
                std::vector<float> ref_qkv(got_qkv.size()), ref_z(got_z.size());
                for (int c = 0; c < 8; ++c) {
                    q8_quantize_launch(d_x128 + size_t(c) * 16 * 2048, 16, 2048, dense, stream);
                    q8_gemm_packed_qkvz_launch(G0.qkvz, 8192, 4096, gctx.qkv, gctx.z, 16,
                                               dense, stream);
                    P2_CUDA_TRY(cudaStreamSynchronize(stream));
                    P2_CUDA_TRY(cudaMemcpy(ref_qkv.data() + size_t(c) * 16 * 8192, gctx.qkv,
                                           size_t(16) * 8192 * 4, cudaMemcpyDeviceToHost));
                    P2_CUDA_TRY(cudaMemcpy(ref_z.data() + size_t(c) * 16 * 4096, gctx.z,
                                           size_t(16) * 4096 * 4, cudaMemcpyDeviceToHost));
                }
                std::vector<double> rq(ref_qkv.begin(), ref_qkv.end()), rz(ref_z.begin(), ref_z.end());
                const Parity pq = compare_f64_f32(rq.data(), got_qkv.data(), got_qkv.size());
                const Parity pz = compare_f64_f32(rz.data(), got_z.data(), got_z.size());
                require_gate("P5C2B dense prefill qkvz M128 qkv relL2<1e-4", pq.rel_l2 < 1e-4);
                require_gate("P5C2B dense prefill qkvz M128 z relL2<1e-4", pz.rel_l2 < 1e-4);
                std::printf("UNIT P5C2B dense qkvz_split   M=128 relL2 qkv=%.3g z=%.3g cos=%.9f/%.9f\n",
                            pq.rel_l2, pz.rel_l2, pq.cos, pz.cos);
                std::fflush(stdout);
            }

            // b) F16 Tensor-Core prefill: router 257x2048 (tail) + in_b/in_a pair.
            {
                const uint16_t* Wr = gpu.layers[0].router;
                const int Or = 257;
                f16_linear_prefill_launch(Wr, Or, 2048, d_x128, M128, Or, d_tmp, stream);
                P2_CUDA_TRY(cudaStreamSynchronize(stream));
                std::vector<float> got(size_t(M128) * Or), ref(size_t(M128) * Or);
                P2_CUDA_TRY(cudaMemcpy(got.data(), d_tmp, got.size() * 4,
                                       cudaMemcpyDeviceToHost));
                for (int c = 0; c < 8; ++c) {
                    f16_linear_launch(Wr, Or, 2048, d_x128 + size_t(c) * 16 * 2048, 16, d_big,
                                      stream);
                    P2_CUDA_TRY(cudaStreamSynchronize(stream));
                    P2_CUDA_TRY(cudaMemcpy(ref.data() + size_t(c) * 16 * Or, d_big,
                                           size_t(16) * Or * 4, cudaMemcpyDeviceToHost));
                }
                std::vector<double> refd(ref.begin(), ref.end());
                const Parity par = compare_f64_f32(refd.data(), got.data(), got.size());
                require_gate("P5C2B F16 router prefill M128 relL2<1e-3",
                             par.rel_l2 < 1e-3 && par.cos > 0.9999);
                std::printf("UNIT P5C2B F16 router 257x2048 M=128 relL2=%.3g cos=%.9f\n",
                            par.rel_l2, par.cos);
                // paired in_b/in_a (32+32 x 2048)
                f16_linear_pair_prefill_launch(G0.in_b, 32, 2048, d_tmp, 32, G0.in_a, 32,
                                               d_y128, 32, d_x128, M128, stream);
                P2_CUDA_TRY(cudaStreamSynchronize(stream));
                std::vector<float> gb(size_t(M128) * 32), ga(size_t(M128) * 32),
                    rb(gb.size()), ra(gb.size());
                P2_CUDA_TRY(cudaMemcpy(gb.data(), d_tmp, gb.size() * 4, cudaMemcpyDeviceToHost));
                P2_CUDA_TRY(cudaMemcpy(ga.data(), d_y128, ga.size() * 4, cudaMemcpyDeviceToHost));
                for (int c = 0; c < 8; ++c) {
                    f16_linear_launch(G0.in_b, 32, 2048, d_x128 + size_t(c) * 16 * 2048, 16,
                                      d_big, stream);
                    f16_linear_launch(G0.in_a, 32, 2048, d_x128 + size_t(c) * 16 * 2048, 16,
                                      d_b2, stream);
                    P2_CUDA_TRY(cudaStreamSynchronize(stream));
                    P2_CUDA_TRY(cudaMemcpy(rb.data() + size_t(c) * 16 * 32, d_big,
                                           size_t(16) * 32 * 4, cudaMemcpyDeviceToHost));
                    P2_CUDA_TRY(cudaMemcpy(ra.data() + size_t(c) * 16 * 32, d_b2,
                                           size_t(16) * 32 * 4, cudaMemcpyDeviceToHost));
                }
                std::vector<double> rbd(rb.begin(), rb.end()), rad(ra.begin(), ra.end());
                const Parity pb = compare_f64_f32(rbd.data(), gb.data(), gb.size());
                const Parity pa = compare_f64_f32(rad.data(), ga.data(), ga.size());
                require_gate("P5C2B F16 in_b prefill M128 relL2<1e-3",
                             pb.rel_l2 < 1e-3 && pb.cos > 0.9999);
                require_gate("P5C2B F16 in_a prefill M128 relL2<1e-3",
                             pa.rel_l2 < 1e-3 && pa.cos > 0.9999);
                std::printf("UNIT P5C2B F16 in_ab pair 32x2048 M=128 relL2 in_b=%.3g in_a=%.3g cos=%.9f\n",
                            pb.rel_l2, pa.rel_l2, pb.cos);
                std::fflush(stdout);
            }

            // c) QSA M=128 dense vs FP64 ref, sparse pos 2048 vs T=16 path.
            {
                const size_t qn = size_t(M128) * 2048;
                std::vector<float> got(qn), got2(qn), gotc(qn);
                int32_t p0 = 0;
                zero_qsa_pools(Q3, plan, stream);
                qsa_ref_reset(qref);
                P2_CUDA_TRY(cudaMemcpyAsync(qctx.pos_dev, &p0, 4, cudaMemcpyHostToDevice, stream));
                qsa_forward_prefill_launch_dev(Q3, qpt, plan.kv_pages_per_layer, d_x128, M128, 0,
                                               qctx, pf_dense, d_y128, false, stream);
                P2_CUDA_TRY(cudaStreamSynchronize(stream));
                P2_CUDA_TRY(cudaMemcpy(got.data(), d_y128, qn * 4, cudaMemcpyDeviceToHost));
                std::vector<double> yref(qn);
                if (!qsa_ref_forward(qref, x128.data(), M128, 0, yref.data(), nthreads, err))
                    throw std::runtime_error("qsa_ref_forward M128 dense: " + err);
                const Parity pd = compare_f64_f32(yref.data(), got.data(), qn);
                zero_qsa_pools(Q3, plan, stream);
                P2_CUDA_TRY(cudaMemcpyAsync(qctx.pos_dev, &p0, 4, cudaMemcpyHostToDevice, stream));
                qsa_forward_prefill_launch_dev(Q3, qpt, plan.kv_pages_per_layer, d_x128, M128, 0,
                                               qctx, pf_dense, d_y128, false, stream);
                P2_CUDA_TRY(cudaStreamSynchronize(stream));
                P2_CUDA_TRY(cudaMemcpy(got2.data(), d_y128, qn * 4, cudaMemcpyDeviceToHost));
                const bool qdet = std::memcmp(got.data(), got2.data(), qn * 4) == 0;
                require_gate("P5C2B QSA prefill dense M128 cos>0.9998", pd.cos > kQ8CosGate);
                require_gate("P5C2B QSA prefill dense M128 det_2x", qdet);
                std::printf("UNIT P5C2B QSA dense M=128 pos0=0 relL2=%.3g cos=%.9f det=%d\n",
                            pd.rel_l2, pd.cos, qdet ? 1 : 0);
                // sparse pos0=2048: prefill M=128 vs 8 x T=16 validated path.
                p0 = 2048;
                prefill_qsa_pools(Q3, master, p0, stream);
                P2_CUDA_TRY(cudaMemcpyAsync(qctx.pos_dev, &p0, 4, cudaMemcpyHostToDevice, stream));
                qsa_forward_prefill_launch_dev(Q3, qpt, plan.kv_pages_per_layer, d_x128, M128, p0,
                                               qctx, pf_dense, d_y128, true, stream);
                P2_CUDA_TRY(cudaStreamSynchronize(stream));
                P2_CUDA_TRY(cudaMemcpy(got.data(), d_y128, qn * 4, cudaMemcpyDeviceToHost));
                prefill_qsa_pools(Q3, master, p0, stream);
                P2_CUDA_TRY(cudaMemcpyAsync(qctx.pos_dev, &p0, 4, cudaMemcpyHostToDevice, stream));
                qsa_forward_prefill_launch_dev(Q3, qpt, plan.kv_pages_per_layer, d_x128, M128, p0,
                                               qctx, pf_dense, d_y128, true, stream);
                P2_CUDA_TRY(cudaStreamSynchronize(stream));
                P2_CUDA_TRY(cudaMemcpy(got2.data(), d_y128, qn * 4, cudaMemcpyDeviceToHost));
                const bool sdet = std::memcmp(got.data(), got2.data(), qn * 4) == 0;
                prefill_qsa_pools(Q3, master, p0, stream);
                for (int c = 0; c < 8; ++c) {
                    qsa_forward_launch(Q3, qpt, plan.kv_pages_per_layer,
                                       d_x128 + size_t(c) * 16 * 2048, 16, p0 + c * 16, qctx,
                                       dense, d_tmp, stream);
                    P2_CUDA_TRY(cudaStreamSynchronize(stream));
                    P2_CUDA_TRY(cudaMemcpy(gotc.data() + size_t(c) * 16 * 2048, d_tmp,
                                           size_t(16) * 2048 * 4, cudaMemcpyDeviceToHost));
                }
                std::vector<double> gotcd(gotc.begin(), gotc.end());
                const Parity ps = compare_f64_f32(gotcd.data(), got.data(), qn);
                require_gate("P5C2B QSA prefill sparse M128 relL2<2e-3",
                             ps.rel_l2 < 2e-3 && ps.cos > 0.99999);
                require_gate("P5C2B QSA prefill sparse M128 det_2x", sdet);
                std::printf("UNIT P5C2B QSA sparse M=128 pos0=2048 vs T16: relL2=%.3g cos=%.9f det=%d\n",
                            ps.rel_l2, ps.cos, sdet ? 1 : 0);
                std::fflush(stdout);
            }

            // P5F-1 c2) QSA prefill M=128 Q4Rot at pos0=2048: vs sequential
            // Q4Rot decode (8 x T=16) and FP64 QsaRef on the Q4-dequantized
            // cached-cell grid, plus M=128 prefill latency vs INT8.
            {
                const size_t qn = size_t(M128) * 2048;
                const int p0 = 2048;
                if (!qsa_prefill_scratch_init(q4ctx, M128, stream, err))
                    throw std::runtime_error(err);
                std::vector<float> got(qn), got2(qn), gotc(qn);
                auto run_pf = [&](std::vector<float>& out) {
                    zero_qsa_q4_pools(Q3, plan, stream);
                    prefill_qsa_q4_pools(Q3, q4m, p0, stream);
                    P2_CUDA_TRY(cudaMemcpyAsync(q4ctx.pos_dev, &p0, 4,
                                                cudaMemcpyHostToDevice, stream));
                    qsa_forward_prefill_launch_dev(Q3, qpt, plan.kv_pages_per_layer, d_x128,
                                                   M128, p0, q4ctx, pf_dense, d_y128, true,
                                                   stream);
                    P2_CUDA_TRY(cudaStreamSynchronize(stream));
                    P2_CUDA_TRY(cudaMemcpy(out.data(), d_y128, qn * 4,
                                           cudaMemcpyDeviceToHost));
                };
                run_pf(got);
                run_pf(got2);
                const bool det = std::memcmp(got.data(), got2.data(), qn * 4) == 0;
                zero_qsa_q4_pools(Q3, plan, stream);
                prefill_qsa_q4_pools(Q3, q4m, p0, stream);
                for (int c = 0; c < 8; ++c) {
                    qsa_forward_launch(Q3, qpt, plan.kv_pages_per_layer,
                                       d_x128 + size_t(c) * 16 * 2048, 16, p0 + c * 16,
                                       q4ctx, dense, d_tmp, stream);
                    P2_CUDA_TRY(cudaStreamSynchronize(stream));
                    P2_CUDA_TRY(cudaMemcpy(gotc.data() + size_t(c) * 16 * 2048, d_tmp,
                                           size_t(16) * 2048 * 4, cudaMemcpyDeviceToHost));
                }
                std::vector<double> gotcd(gotc.begin(), gotc.end());
                const Parity pseq = compare_f64_f32(gotcd.data(), got.data(), qn);
                if (!qsa_ref_set_cache(qref, p0, q4m.k_f16.data(), q4m.v_f16.data(),
                                       q4m.idx_f16.data()))
                    throw std::runtime_error("qsa_ref_set_cache prefill q4 failed");
                std::vector<double> yref(qn);
                if (!qsa_ref_forward(qref, x128.data(), M128, p0, yref.data(), nthreads, err))
                    throw std::runtime_error("qsa_ref_forward q4 M128: " + err);
                const Parity pref = compare_f64_f32(yref.data(), got.data(), qn);
                require_gate("P5F1 QSA Q4Rot prefill M128 det_2x", det);
                require_gate("P5F1 QSA Q4Rot prefill M128 vs sequential cos>0.9999",
                             pseq.cos > 0.9999);
                require_gate("P5F1 QSA Q4Rot prefill M128 vs FP64 ref cos>0.992",
                             pref.cos > 0.992);
                require_gate("P5F1 QSA Q4Rot prefill M128 vs FP64 ref relL2<0.12",
                             pref.rel_l2 < 0.12);
                std::printf("UNIT P5F1 QSA prefill M=128 pos0=2048 Q4Rot: vs T16 relL2=%.3g cos=%.9f det=%d | vs FP64 ref relL2=%.3g cos=%.9f\n",
                            pseq.rel_l2, pseq.cos, det ? 1 : 0, pref.rel_l2, pref.cos);
                int32_t pv = p0;
                zero_qsa_pools(Q3, plan, stream);
                prefill_qsa_pools(Q3, master, p0, stream);
                qctx.kv_mode = kQsaKvInt8;
                P2_CUDA_TRY(cudaMemcpyAsync(qctx.pos_dev, &pv, 4, cudaMemcpyHostToDevice,
                                            stream));
                const Stat t_int8 = time_gpu(warmup, iters, stream, [&] {
                    qsa_forward_prefill_launch_dev(Q3, qpt, plan.kv_pages_per_layer, d_x128,
                                                   M128, p0, qctx, pf_dense, d_y128, true,
                                                   stream);
                });
                zero_qsa_q4_pools(Q3, plan, stream);
                prefill_qsa_q4_pools(Q3, q4m, p0, stream);
                P2_CUDA_TRY(cudaMemcpyAsync(q4ctx.pos_dev, &pv, 4, cudaMemcpyHostToDevice,
                                            stream));
                const Stat t_q4 = time_gpu(warmup, iters, stream, [&] {
                    qsa_forward_prefill_launch_dev(Q3, qpt, plan.kv_pages_per_layer, d_x128,
                                                   M128, p0, q4ctx, pf_dense, d_y128, true,
                                                   stream);
                });
                std::printf("TIME P5F1 QSA prefill M=128 pos0=2048: INT8=%.2f us Q4Rot=%.2f us (ratio %.3f)\n",
                            t_int8.mean_us, t_q4.mean_us, t_q4.mean_us / t_int8.mean_us);
                std::fflush(stdout);
                qsa_prefill_scratch_free(q4ctx);
            }

            // P5K-2B c3) QSA sparse prefill pos0=2048, T=512, k6v4rot: exact
            // determinism on the full path + accuracy vs 32 x T=16 sequential
            // decode with identical (forced-zero pool score) selection.
            {
                const int Tsp = 512;
                const int p0 = 2048;
                K6V4MasterCache k6m;
                build_k6v4_master_cache(4096, q4m, k6m);
                PrefillDenseScratch pf512;
                if (!prefill_dense_scratch_init(pf512, Tsp, 8192, stream, err))
                    throw std::runtime_error(err);
                if (!qsa_prefill_scratch_init(q4ctx, Tsp, stream, err))
                    throw std::runtime_error(err);
                q4ctx.kv_mode = kQsaKvK6V4Rot;
                const int maxp = q4ctx.max_pools;
                const size_t yn = size_t(Tsp) * 2048;
                std::vector<float> xsp(yn);
                uint64_t xrng = 0x6b367653125ull;
                for (float& v : xsp) v = det_normalish(xrng) * 0.5f;
                float *d_xsp = nullptr, *d_ysp = nullptr;
                P2_CUDA_TRY(cudaMalloc(&d_xsp, yn * 4));
                P2_CUDA_TRY(cudaMalloc(&d_ysp, yn * 4));
                P2_CUDA_TRY(cudaMemcpy(d_xsp, xsp.data(), yn * 4, cudaMemcpyHostToDevice));
                auto reset_k6 = [&] {
                    zero_qsa_k6v4_pools(Q3, plan, stream);
                    prefill_qsa_k6v4_pools(Q3, k6m, p0, stream);
                };
                auto run_pf_k6 = [&](std::vector<float>& out, bool compute_scores) {
                    reset_k6();
                    if (!compute_scores)
                        P2_CUDA_TRY(cudaMemsetAsync(
                            q4ctx.pool_scores_l, 0,
                            size_t(q4ctx.pool_scores_rows) * size_t(maxp) * 4, stream));
                    P2_CUDA_TRY(cudaMemcpyAsync(q4ctx.pos_dev, &p0, 4,
                                                cudaMemcpyHostToDevice, stream));
                    qsa_forward_prefill_launch_dev(Q3, qpt, plan.kv_pages_per_layer, d_xsp,
                                                   Tsp, p0, q4ctx, pf512, d_ysp,
                                                   compute_scores, stream);
                    P2_CUDA_TRY(cudaStreamSynchronize(stream));
                    P2_CUDA_TRY(cudaMemcpy(out.data(), d_ysp, yn * 4,
                                           cudaMemcpyDeviceToHost));
                };
                std::vector<float> got(yn), got2(yn), gotf(yn), gotc(yn);
                run_pf_k6(got, true);
                run_pf_k6(got2, true);
                const bool det = std::memcmp(got.data(), got2.data(), yn * 4) == 0;
                run_pf_k6(gotf, false);
                // Sequential T=16 decode path with the same forced selection.
                reset_k6();
                P2_CUDA_TRY(cudaMemsetAsync(q4ctx.pool_scores, 0,
                                            size_t(16) * size_t(maxp) * 4, stream));
                for (int c = 0; c < Tsp / 16; ++c) {
                    const int pc = p0 + c * 16;
                    P2_CUDA_TRY(cudaMemcpyAsync(q4ctx.pos_dev, &pc, 4,
                                                cudaMemcpyHostToDevice, stream));
                    qsa_forward_launch_dev(Q3, qpt, plan.kv_pages_per_layer,
                                           d_xsp + size_t(c) * 16 * 2048, 16, q4ctx,
                                           dense, d_ysp, false, stream);
                    P2_CUDA_TRY(cudaStreamSynchronize(stream));
                    P2_CUDA_TRY(cudaMemcpy(gotc.data() + size_t(c) * 16 * 2048, d_ysp,
                                           size_t(16) * 2048 * 4, cudaMemcpyDeviceToHost));
                }
                std::vector<double> gotcd(gotc.begin(), gotc.end());
                const Parity pfseq = compare_f64_f32(gotcd.data(), gotf.data(), yn);
                // Full path (tiled pool score + select) vs decode path; tiny
                // f16 index_qk prefill/decode rounding can flip rare top-512
                // selection ties, so this gate is selection-tolerant.
                std::vector<float> gotc2(yn);
                reset_k6();
                for (int c = 0; c < Tsp / 16; ++c) {
                    const int pc = p0 + c * 16;
                    P2_CUDA_TRY(cudaMemcpyAsync(q4ctx.pos_dev, &pc, 4,
                                                cudaMemcpyHostToDevice, stream));
                    qsa_forward_launch_dev(Q3, qpt, plan.kv_pages_per_layer,
                                           d_xsp + size_t(c) * 16 * 2048, 16, q4ctx,
                                           dense, d_ysp, true, stream);
                    P2_CUDA_TRY(cudaStreamSynchronize(stream));
                    P2_CUDA_TRY(cudaMemcpy(gotc2.data() + size_t(c) * 16 * 2048, d_ysp,
                                           size_t(16) * 2048 * 4, cudaMemcpyDeviceToHost));
                }
                std::vector<double> gotc2d(gotc2.begin(), gotc2.end());
                const Parity pfull = compare_f64_f32(gotc2d.data(), got.data(), yn);
                require_gate("P5K2B QSA sparse prefill T512 k6v4rot det_2x", det);
                require_gate("P5K2B QSA sparse prefill T512 k6v4rot vs decode cos>0.999999",
                             pfseq.cos > 0.999999);
                require_gate("P5K2B QSA sparse prefill T512 k6v4rot vs decode relL2<5e-4",
                             pfseq.rel_l2 < 5e-4);
                require_gate("P5K2B QSA sparse prefill T512 k6v4rot full-path cos>0.999",
                             pfull.cos > 0.999);
                require_gate("P5K2B QSA sparse prefill T512 k6v4rot full-path relL2<2e-2",
                             pfull.rel_l2 < 2e-2);
                std::printf("UNIT P5K2B QSA sparse prefill T=512 pos0=2048 k6v4rot: "
                            "vs decode(forced sel) relL2=%.3g cos=%.9f det=%d | "
                            "full-path vs decode relL2=%.3g cos=%.9f\n",
                            pfseq.rel_l2, pfseq.cos, det ? 1 : 0, pfull.rel_l2, pfull.cos);
                std::fflush(stdout);
                // Dense causal prefill (pos0=0, T=512 -> pos0+T<=2048) uses the
                // same MMA kernel with DENSE=true; compare vs sequential T=16.
                {
                    const int pzero = 0;
                    std::vector<float> dgot(yn), dgot2(yn), dgotc(yn);
                    zero_qsa_k6v4_pools(Q3, plan, stream);
                    prefill_qsa_k6v4_pools(Q3, k6m, Tsp, stream);
                    P2_CUDA_TRY(cudaMemcpyAsync(q4ctx.pos_dev, &pzero, 4,
                                                cudaMemcpyHostToDevice, stream));
                    qsa_forward_prefill_launch_dev(Q3, qpt, plan.kv_pages_per_layer, d_xsp,
                                                   Tsp, 0, q4ctx, pf512, d_ysp, false,
                                                   stream);
                    P2_CUDA_TRY(cudaStreamSynchronize(stream));
                    P2_CUDA_TRY(cudaMemcpy(dgot.data(), d_ysp, yn * 4,
                                           cudaMemcpyDeviceToHost));
                    zero_qsa_k6v4_pools(Q3, plan, stream);
                    prefill_qsa_k6v4_pools(Q3, k6m, Tsp, stream);
                    P2_CUDA_TRY(cudaMemcpyAsync(q4ctx.pos_dev, &pzero, 4,
                                                cudaMemcpyHostToDevice, stream));
                    qsa_forward_prefill_launch_dev(Q3, qpt, plan.kv_pages_per_layer, d_xsp,
                                                   Tsp, 0, q4ctx, pf512, d_ysp, false,
                                                   stream);
                    P2_CUDA_TRY(cudaStreamSynchronize(stream));
                    P2_CUDA_TRY(cudaMemcpy(dgot2.data(), d_ysp, yn * 4,
                                           cudaMemcpyDeviceToHost));
                    const bool ddet = std::memcmp(dgot.data(), dgot2.data(), yn * 4) == 0;
                    zero_qsa_k6v4_pools(Q3, plan, stream);
                    prefill_qsa_k6v4_pools(Q3, k6m, Tsp, stream);
                    for (int c = 0; c < Tsp / 16; ++c) {
                        const int pc = c * 16;
                        P2_CUDA_TRY(cudaMemcpyAsync(q4ctx.pos_dev, &pc, 4,
                                                    cudaMemcpyHostToDevice, stream));
                        qsa_forward_launch_dev(Q3, qpt, plan.kv_pages_per_layer,
                                               d_xsp + size_t(c) * 16 * 2048, 16, q4ctx,
                                               dense, d_ysp, false, stream);
                        P2_CUDA_TRY(cudaStreamSynchronize(stream));
                        P2_CUDA_TRY(cudaMemcpy(dgotc.data() + size_t(c) * 16 * 2048,
                                               d_ysp, size_t(16) * 2048 * 4,
                                               cudaMemcpyDeviceToHost));
                    }
                    std::vector<double> dgotcd(dgotc.begin(), dgotc.end());
                    const Parity pdense = compare_f64_f32(dgotcd.data(), dgot.data(), yn);
                    require_gate("P5K2B QSA dense prefill T512 k6v4rot det_2x", ddet);
                    require_gate("P5K2B QSA dense prefill T512 k6v4rot vs decode cos>0.999999",
                                 pdense.cos > 0.999999);
                    require_gate("P5K2B QSA dense prefill T512 k6v4rot vs decode relL2<5e-4",
                                 pdense.rel_l2 < 5e-4);
                    std::printf("UNIT P5K2B QSA dense prefill T=512 pos0=0 k6v4rot: "
                                "vs decode relL2=%.3g cos=%.9f det=%d\n",
                                pdense.rel_l2, pdense.cos, ddet ? 1 : 0);
                    std::fflush(stdout);
                }
                P2_CUDA_TRY(cudaFree(d_xsp));
                P2_CUDA_TRY(cudaFree(d_ysp));
                qsa_prefill_scratch_free(q4ctx);
                prefill_dense_scratch_free(pf512);
                q4ctx.kv_mode = kQsaKvQ4Rot;
            }

            // d) GDN prefill M=128 vs FP64 ref + state parity + T=16 chunk invariance.
            {
                const size_t yn = size_t(M128) * 2048;
                std::vector<float> got(yn), got2(yn), gotc(yn);
                std::vector<float> rec(size_t(32) * 128 * 128), conv(size_t(3) * 8192);
                auto run_pf = [&](std::vector<float>& out) {
                    zero_gdn();
                    gdn_prefill_forward_launch(G0, d_x128, M128, gdn_pf, pf_dense, d_y128,
                                               stream);
                    P2_CUDA_TRY(cudaStreamSynchronize(stream));
                    P2_CUDA_TRY(cudaMemcpy(out.data(), d_y128, yn * 4, cudaMemcpyDeviceToHost));
                };
                run_pf(got);
                P2_CUDA_TRY(cudaMemcpy(rec.data(), G0.rec_state, rec.size() * 4,
                                       cudaMemcpyDeviceToHost));
                P2_CUDA_TRY(cudaMemcpy(conv.data(), G0.conv_state, conv.size() * 4,
                                       cudaMemcpyDeviceToHost));
                run_pf(got2);
                const bool gdet = std::memcmp(got.data(), got2.data(), yn * 4) == 0;
                gdn_ref_reset(gref);
                std::vector<double> yref(yn);
                gdn_ref_forward(gref, x128.data(), M128, yref.data(), nthreads);
                const Parity py = compare_f64_f32(yref.data(), got.data(), yn);
                const Parity pr = compare_f64_f32(gref.rec_state.data(), rec.data(), rec.size());
                const Parity pcv = compare_f64_f32(gref.conv_state.data(), conv.data(), conv.size());
                zero_gdn();
                for (int c = 0; c < 8; ++c) {
                    gdn_forward_launch(G0, d_x128 + size_t(c) * 16 * 2048, 16, gctx, dense,
                                       d_tmp, stream);
                    P2_CUDA_TRY(cudaStreamSynchronize(stream));
                    P2_CUDA_TRY(cudaMemcpy(gotc.data() + size_t(c) * 16 * 2048, d_tmp,
                                           size_t(16) * 2048 * 4, cudaMemcpyDeviceToHost));
                }
                std::vector<double> gotcd(gotc.begin(), gotc.end());
                const Parity pchunk = compare_f64_f32(gotcd.data(), got.data(), yn);
                require_gate("P5C2B GDN prefill M128 cos>0.9998", py.cos > kQ8CosGate);
                require_gate("P5C2B GDN prefill M128 rec_state cos>0.9999",
                             pr.cos > 0.9999);
                require_gate("P5C2B GDN prefill M128 conv_state cos>0.9999",
                             pcv.cos > 0.9999);
                require_gate("P5C2B GDN prefill M128 det_2x", gdet);
                require_gate("P5C2B GDN prefill M128 vs T16 relL2<2e-3",
                             pchunk.rel_l2 < 2e-3 && pchunk.cos > 0.99999);
                std::printf("UNIT P5C2B GDN M=128: out relL2=%.3g cos=%.9f det=%d | rec cos=%.9f conv cos=%.9f | vs T16 relL2=%.3g cos=%.9f\n",
                            py.rel_l2, py.cos, gdet ? 1 : 0, pr.cos, pcv.cos, pchunk.rel_l2,
                            pchunk.cos);
                std::fflush(stdout);
            }

            // e) MoE prefill M=128 (1024 routes, hot grouped + multi-group per
            // expert) vs 8 x T=16 validated device-scheduled path.
            {
                if (plan.hot_per_layer < 100)
                    throw std::runtime_error("P5C2B MoE unit needs hot_per_layer >= 100");
                GpuMoeContext moe_test;
                if (!gpu_moe_workspace_init(moe_test, stream, err))
                    throw std::runtime_error(err);
                moe_test.w = gpu.layers[0].hot_moe;
                const int nr = M128 * 8;
                // P5J: bind explicit prefill scratch (engine normally uses arena)
                uint32_t* pf_proj = nullptr;
                float *pf_yg = nullptr, *pf_yu = nullptr, *pf_sh = nullptr;
                P2_CUDA_TRY(cudaMalloc(&pf_proj,
                                       size_t(nr + 1) * 2048 * sizeof(uint32_t)));
                P2_CUDA_TRY(cudaMalloc(&pf_yg, size_t(nr + 1) * 512 * sizeof(float)));
                P2_CUDA_TRY(cudaMalloc(&pf_yu, size_t(nr) * 512 * sizeof(float)));
                P2_CUDA_TRY(cudaMalloc(&pf_sh, size_t(M128) * 2048 * sizeof(float)));
                P2_CUDA_TRY(cudaMemset(pf_sh, 0, size_t(M128) * 2048 * sizeof(float)));
                {
                    MoePrefillScratch mps;
                    mps.proj_hilo = pf_proj;
                    mps.y_gate = pf_yg;
                    mps.y_up = pf_yu;
                    mps.partial = reinterpret_cast<float*>(pf_proj);
                    mps.max_routes = nr;
                    gpu_moe_bind_prefill_scratch(moe_test, mps);
                }
                std::vector<int32_t> ids(nr);
                std::vector<int16_t> hs(nr), cs(nr, int16_t(-1));
                std::vector<float> tw(nr);
                for (int t = 0; t < M128; ++t) {
                    for (int k = 0; k < 8; ++k) {
                        const int r = t * 8 + k;
                        const int id = int((k * 11 + 11 * (t % 3)) % 99);
                        ids[r] = id;
                        hs[r] = int16_t(id);
                        tw[r] = 0.1f + 0.01f * float((t * 5 + k * 7) % 11);
                    }
                }
                int32_t* d_ids = nullptr;
                int16_t *d_hs = nullptr, *d_cs = nullptr;
                float* d_tw = nullptr;
                P2_CUDA_TRY(cudaMalloc(&d_ids, size_t(nr) * 4));
                P2_CUDA_TRY(cudaMalloc(&d_hs, size_t(nr) * 2));
                P2_CUDA_TRY(cudaMalloc(&d_cs, size_t(nr) * 2));
                P2_CUDA_TRY(cudaMalloc(&d_tw, size_t(nr) * 4));
                P2_CUDA_TRY(cudaMemcpy(d_ids, ids.data(), size_t(nr) * 4, cudaMemcpyHostToDevice));
                P2_CUDA_TRY(cudaMemcpy(d_hs, hs.data(), size_t(nr) * 2, cudaMemcpyHostToDevice));
                P2_CUDA_TRY(cudaMemcpy(d_cs, cs.data(), size_t(nr) * 2, cudaMemcpyHostToDevice));
                P2_CUDA_TRY(cudaMemcpy(d_tw, tw.data(), size_t(nr) * 4, cudaMemcpyHostToDevice));
                const size_t yn = size_t(M128) * 2048;
                std::vector<float> got(yn), got2(yn), gotc(yn);
                auto run_moe_pf = [&](std::vector<float>& out) {
                    gpu_moe_build_schedule_prefill_launch(
                        moe_test, d_tw, d_hs, d_cs, d_ids, M128, 0, 0, nullptr, d_x128,
                        stream);
                    gpu_moe_launch_prefill_dev(moe_test, d_x128, M128, stream);
                    gpu_moe_combine_add_wait_prefill_launch(
                        moe_test, nullptr, gpu_moe_host_mask_dev(moe_test), pf_sh, nullptr,
                        nullptr, kColdModeInt8Vnni, M128, d_y128, stream);
                    P2_CUDA_TRY(cudaStreamSynchronize(stream));
                    P2_CUDA_TRY(cudaMemcpy(out.data(), d_y128, yn * 4,
                                           cudaMemcpyDeviceToHost));
                };
                run_moe_pf(got);
                run_moe_pf(got2);
                const bool mdet = std::memcmp(got.data(), got2.data(), yn * 4) == 0;
                std::vector<uint8_t> hmask(static_cast<size_t>(nr));
                P2_CUDA_TRY(cudaMemcpy(hmask.data(), gpu_moe_host_mask_dev(moe_test), nr,
                                       cudaMemcpyDeviceToHost));
                bool hmask_zero = true;
                for (uint8_t h : hmask) if (h) hmask_zero = false;
                for (int c = 0; c < 8; ++c) {
                    gpu_moe_build_schedule_launch(
                        moe_test, d_tw + size_t(c) * 128, d_hs + size_t(c) * 128,
                        d_cs + size_t(c) * 128, d_ids + size_t(c) * 128, 16, 0, 0, nullptr,
                        d_x128 + size_t(c) * 16 * 2048, kColdModeInt8Vnni, stream);
                    gpu_moe_launch_compute_dev(moe_test, d_x128 + size_t(c) * 16 * 2048, 16,
                                               stream);
                    gpu_moe_combine_launch(gpu_moe_partial_dev(moe_test), nullptr,
                                           gpu_moe_host_mask_dev(moe_test), 16, d_tmp, stream);
                    P2_CUDA_TRY(cudaStreamSynchronize(stream));
                    P2_CUDA_TRY(cudaMemcpy(gotc.data() + size_t(c) * 16 * 2048, d_tmp,
                                           size_t(16) * 2048 * 4, cudaMemcpyDeviceToHost));
                }
                std::vector<double> gotcd(gotc.begin(), gotc.end());
                const Parity pm = compare_f64_f32(gotcd.data(), got.data(), yn);
                require_gate("P5C2B MoE prefill M128 all-hot host_mask=0", hmask_zero);
                require_gate("P5C2B MoE prefill M128 det_2x", mdet);
                require_gate("P5C2B MoE prefill M128 vs T16 relL2<1e-4", pm.rel_l2 < 1e-4);
                std::printf("UNIT P5C2B MoE M=128 routes=%d hot-only: vs T16 relL2=%.3g cos=%.9f det=%d hmask0=%d\n",
                            nr, pm.rel_l2, pm.cos, mdet ? 1 : 0, hmask_zero ? 1 : 0);
                std::fflush(stdout);
                P2_CUDA_TRY(cudaFree(d_ids));
                P2_CUDA_TRY(cudaFree(d_hs));
                P2_CUDA_TRY(cudaFree(d_cs));
                P2_CUDA_TRY(cudaFree(d_tw));
                P2_CUDA_TRY(cudaFree(pf_proj));
                P2_CUDA_TRY(cudaFree(pf_yg));
                P2_CUDA_TRY(cudaFree(pf_yu));
                P2_CUDA_TRY(cudaFree(pf_sh));
                gpu_moe_workspace_free(moe_test);
            }

            // P5J: hybrid hot+cold MoE prefill M=128 and M=512 with real cold
            // routes (ColdExpertEngine doorbell) vs the validated T<=16
            // device-scheduled hybrid path.
            {
                const int hot_n = plan.hot_per_layer;
                const int cold_n = plan.cold_per_layer;
                if (cold_n <= 0)
                    throw std::runtime_error("P5J hybrid MoE needs cold_per_layer > 0");
                const int n_cold_total = 40 * cold_n;
                std::vector<ExpertHost> cold_experts(static_cast<size_t>(n_cold_total));
                for (int il = 0; il < 40; ++il) {
                    for (int orig = 0; orig < 256; ++orig) {
                        const int16_t cs =
                            gpu.cold_slot_map_host[size_t(il) * 256 + size_t(orig)];
                        if (cs >= 0 && cs < cold_n)
                            cold_experts[size_t(il * cold_n) + size_t(cs)] =
                                model.experts[size_t(il) * 256 + size_t(orig)];
                    }
                }
                ColdExpertEngine* cold = nullptr;
                if (!cold_engine_init_pool_ext(
                        cold, cold_experts.data(), n_cold_total,
                        reinterpret_cast<const int8_t*>(gpu.cold_w), gpu.cold_scales,
                        gpu.cold_rowsums, true, n_cold_total, 0, err))
                    throw std::runtime_error("P5J hybrid cold_engine_init_pool_ext: " + err);
                cold_engine_arm(cold);
                ColdDoorbell* ring_dev = cold_engine_doorbell_dev(cold);
                float* cold_partial_dev = cold_engine_partial_dev(cold);
                std::vector<int16_t> l0_hot(gpu.hot_slot_map_host.begin(),
                                            gpu.hot_slot_map_host.begin() + 256);
                std::vector<int16_t> l0_cold(gpu.cold_slot_map_host.begin(),
                                             gpu.cold_slot_map_host.begin() + 256);
                const int l0_cold_base = gpu.layers[0].cold_base;

                GpuMoeContext moe_h;
                if (!gpu_moe_workspace_init(moe_h, stream, err))
                    throw std::runtime_error(err);
                moe_h.w = gpu.layers[0].hot_moe;

                for (int MH : {128, 512}) {
                    const int nr = MH * 8;
                    std::vector<int32_t> ids(nr);
                    std::vector<int16_t> hs(nr), cs(nr);
                    std::vector<float> tw(nr);
                    int cold_routes = 0, hot_routes = 0;
                    for (int t = 0; t < MH; ++t) {
                        for (int k = 0; k < 8; ++k) {
                            const int r = t * 8 + k;
                            const int id = int((k * 37 + 53 * (t % 5)) % 256);
                            ids[r] = id;
                            hs[r] = l0_hot[size_t(id)];
                            cs[r] = l0_cold[size_t(id)];
                            if (hs[r] >= 0) ++hot_routes;
                            else ++cold_routes;
                            tw[r] = 0.1f + 0.01f * float((r * 7) % 11);
                        }
                    }
                    require_gate("P5J hybrid MoE routing hot+cold",
                                 hot_routes > 0 && cold_routes > 0);
                    std::vector<float> xh(size_t(MH) * 2048);
                    for (float& v : xh) v = det_normalish(rng) * 0.5f;
                    float *d_xh = nullptr, *d_yh = nullptr, *d_tmph = nullptr,
                          *d_sh = nullptr;
                    uint32_t* pf_proj = nullptr;
                    float *pf_yg = nullptr, *pf_yu = nullptr;
                    int32_t* d_ids = nullptr;
                    int16_t *d_hs = nullptr, *d_cs = nullptr;
                    float* d_tw = nullptr;
                    P2_CUDA_TRY(cudaMalloc(&d_xh, xh.size() * 4));
                    P2_CUDA_TRY(cudaMalloc(&d_yh, size_t(MH) * 2048 * 4));
                    P2_CUDA_TRY(cudaMalloc(&d_tmph, size_t(16) * 2048 * 4));
                    P2_CUDA_TRY(cudaMalloc(&d_sh, size_t(MH) * 2048 * 4));
                    P2_CUDA_TRY(cudaMemset(d_sh, 0, size_t(MH) * 2048 * 4));
                    P2_CUDA_TRY(cudaMalloc(&pf_proj,
                                           size_t(nr + 1) * 2048 * sizeof(uint32_t)));
                    P2_CUDA_TRY(cudaMalloc(&pf_yg, size_t(nr + 1) * 512 * sizeof(float)));
                    P2_CUDA_TRY(cudaMalloc(&pf_yu, size_t(nr) * 512 * sizeof(float)));
                    P2_CUDA_TRY(cudaMalloc(&d_ids, size_t(nr) * 4));
                    P2_CUDA_TRY(cudaMalloc(&d_hs, size_t(nr) * 2));
                    P2_CUDA_TRY(cudaMalloc(&d_cs, size_t(nr) * 2));
                    P2_CUDA_TRY(cudaMalloc(&d_tw, size_t(nr) * 4));
                    P2_CUDA_TRY(cudaMemcpy(d_xh, xh.data(), xh.size() * 4,
                                           cudaMemcpyHostToDevice));
                    P2_CUDA_TRY(cudaMemcpy(d_ids, ids.data(), size_t(nr) * 4,
                                           cudaMemcpyHostToDevice));
                    P2_CUDA_TRY(cudaMemcpy(d_hs, hs.data(), size_t(nr) * 2,
                                           cudaMemcpyHostToDevice));
                    P2_CUDA_TRY(cudaMemcpy(d_cs, cs.data(), size_t(nr) * 2,
                                           cudaMemcpyHostToDevice));
                    P2_CUDA_TRY(cudaMemcpy(d_tw, tw.data(), size_t(nr) * 4,
                                           cudaMemcpyHostToDevice));
                    MoePrefillScratch mps;
                    mps.proj_hilo = pf_proj;
                    mps.y_gate = pf_yg;
                    mps.y_up = pf_yu;
                    mps.partial = reinterpret_cast<float*>(pf_proj);
                    mps.max_routes = nr;
                    gpu_moe_bind_prefill_scratch(moe_h, mps);

                    const size_t yn = size_t(MH) * 2048;
                    std::vector<float> got(yn), got2(yn), gotc(yn);
                    auto run_prefill = [&](std::vector<float>& out) {
                        gpu_moe_build_schedule_prefill_launch(
                            moe_h, d_tw, d_hs, d_cs, d_ids, MH, 0, l0_cold_base,
                            ring_dev, d_xh, stream);
                        const GpuMoeColdView cvp = gpu_moe_cold_view(moe_h);
                        gpu_moe_launch_prefill_dev(moe_h, d_xh, MH, stream);
                        gpu_moe_combine_add_wait_prefill_launch(
                            moe_h, cold_partial_dev, gpu_moe_host_mask_dev(moe_h), d_sh,
                            ring_dev, cvp.n_cold, kColdModeInt8Vnni, MH, d_yh, stream);
                        P2_CUDA_TRY(cudaStreamSynchronize(stream));
                        P2_CUDA_TRY(cudaMemcpy(out.data(), d_yh, yn * 4,
                                               cudaMemcpyDeviceToHost));
                    };
                    run_prefill(got);
                    run_prefill(got2);
                    const bool hdet = std::memcmp(got.data(), got2.data(), yn * 4) == 0;
                    std::vector<uint8_t> hmask(static_cast<size_t>(nr));
                    P2_CUDA_TRY(cudaMemcpy(hmask.data(), gpu_moe_host_mask_dev(moe_h),
                                           size_t(nr), cudaMemcpyDeviceToHost));
                    int hmask_cold = 0;
                    for (uint8_t h : hmask) if (h) ++hmask_cold;
                    const bool hmask_mixed = hmask_cold > 0 && hmask_cold < nr;

                    for (int c = 0; c < MH / 16; ++c) {
                        gpu_moe_build_schedule_launch(
                            moe_h, d_tw + size_t(c) * 128, d_hs + size_t(c) * 128,
                            d_cs + size_t(c) * 128, d_ids + size_t(c) * 128, 16, 0,
                            l0_cold_base, ring_dev,
                            d_xh + size_t(c) * 16 * 2048, kColdModeInt8VnniSplit, stream);
                        const GpuMoeColdView cvs = gpu_moe_cold_view(moe_h);
                        gpu_moe_launch_compute_dev(moe_h, d_xh + size_t(c) * 16 * 2048, 16,
                                                   stream);
                        gpu_moe_combine_add_wait_launch(
                            gpu_moe_partial_dev(moe_h), cold_partial_dev,
                            gpu_moe_host_mask_dev(moe_h),
                            d_sh + size_t(c) * 16 * 2048, ring_dev, cvs.n_cold,
                            kColdModeInt8VnniSplit, 16, d_tmph, stream);
                        P2_CUDA_TRY(cudaStreamSynchronize(stream));
                        P2_CUDA_TRY(cudaMemcpy(gotc.data() + size_t(c) * 16 * 2048, d_tmph,
                                               size_t(16) * 2048 * 4,
                                               cudaMemcpyDeviceToHost));
                    }
                    std::vector<double> gotcd(gotc.begin(), gotc.end());
                    const Parity ph = compare_f64_f32(gotcd.data(), got.data(), yn);
                    char gname[128];
                    std::snprintf(gname, sizeof(gname),
                                  "P5J MoE hybrid prefill M%d det_2x", MH);
                    require_gate(gname, hdet);
                    std::snprintf(gname, sizeof(gname),
                                  "P5J MoE hybrid prefill M%d host_mask mixed", MH);
                    require_gate(gname, hmask_mixed);
                    std::snprintf(gname, sizeof(gname),
                                  "P5J MoE hybrid prefill M%d vs T16 relL2<1e-4", MH);
                    require_gate(gname, ph.rel_l2 < 1e-4);
                    std::printf("UNIT P5J MoE hybrid M=%d routes=%d hot=%d cold=%d hmask_cold=%d: vs T16 relL2=%.3g cos=%.9f det=%d\n",
                                MH, nr, hot_routes, cold_routes, hmask_cold, ph.rel_l2,
                                ph.cos, hdet ? 1 : 0);
                    std::fflush(stdout);

                    P2_CUDA_TRY(cudaFree(d_ids));
                    P2_CUDA_TRY(cudaFree(d_hs));
                    P2_CUDA_TRY(cudaFree(d_cs));
                    P2_CUDA_TRY(cudaFree(d_tw));
                    P2_CUDA_TRY(cudaFree(pf_proj));
                    P2_CUDA_TRY(cudaFree(pf_yg));
                    P2_CUDA_TRY(cudaFree(pf_yu));
                    P2_CUDA_TRY(cudaFree(d_sh));
                    P2_CUDA_TRY(cudaFree(d_tmph));
                    P2_CUDA_TRY(cudaFree(d_yh));
                    P2_CUDA_TRY(cudaFree(d_xh));
                }

                // P5L-4: M=1000 / M=1024 multi-pass hybrid MoE parity.
                // Same real cold engine + route pattern, max_routes=4096
                // (pm_sub=512 * top-8) so >4096 hot routes force >=2 passes.
                // Compares the multi-pass plan/pass/combine path against both
                // the T=16 decode hybrid path and the M<=512 single-pass
                // prefill path; requires det_2x and relL2 <= 1e-5.
                {
                    const int max_routes_mp = 4096;
                    uint32_t* pf_proj_mp = nullptr;
                    float *pf_yg_mp = nullptr, *pf_yu_mp = nullptr;
                    P2_CUDA_TRY(cudaMalloc(
                        &pf_proj_mp, size_t(max_routes_mp + 1) * 2048 * sizeof(uint32_t)));
                    P2_CUDA_TRY(cudaMalloc(
                        &pf_yg_mp, size_t(max_routes_mp + 1) * 512 * sizeof(float)));
                    P2_CUDA_TRY(cudaMalloc(
                        &pf_yu_mp, size_t(max_routes_mp) * 512 * sizeof(float)));
                    // P5L-4 bit-exact large scratch: phase-A gate/up buffers
                    // and the phase-B column-block partial share one 32 MiB
                    // buffer; the orig-indexed hilo_down buffer follows.
                    uint8_t* lp_buf = nullptr;
                    uint32_t* hilo_down_buf = nullptr;
                    P2_CUDA_TRY(cudaMalloc(&lp_buf, kMoeLargeHiloDownOff));
                    P2_CUDA_TRY(cudaMalloc(&hilo_down_buf, kMoeLargeHiloDownBytes));
                    MoePrefillScratch mps;
                    mps.proj_hilo = pf_proj_mp;
                    mps.y_gate = pf_yg_mp;
                    mps.y_up = pf_yu_mp;
                    mps.partial = reinterpret_cast<float*>(pf_proj_mp);
                    mps.max_routes = max_routes_mp;
                    mps.lp_proj_hilo = reinterpret_cast<uint32_t*>(lp_buf);
                    mps.lp_y_gate = reinterpret_cast<float*>(lp_buf + kMoeLargeProjBytes);
                    mps.lp_y_up = reinterpret_cast<float*>(
                        lp_buf + kMoeLargeProjBytes + kMoeLargeYGateBytes);
                    mps.lp_partial = reinterpret_cast<float*>(lp_buf);
                    mps.lp_hilo_down = hilo_down_buf;
                    mps.lp_max_routes = kMoeLargePassRoutes;
                    mps.lp_max_nall = kMoeLargeMaxRoutes;
                    mps.lp_col_block = kMoeLargeColBlock;
                    gpu_moe_bind_prefill_scratch(moe_h, mps);

                    for (int MH : {1000, 1024}) {
                        const int nr = MH * 8;
                        std::vector<int32_t> ids(nr);
                        std::vector<int16_t> hs(nr), cs(nr);
                        std::vector<float> tw(nr);
                        int cold_routes = 0, hot_routes = 0;
                        for (int t = 0; t < MH; ++t) {
                            for (int k = 0; k < 8; ++k) {
                                const int r = t * 8 + k;
                                const int id = int((k * 37 + 53 * (t % 5)) % 256);
                                ids[r] = id;
                                hs[r] = l0_hot[size_t(id)];
                                cs[r] = l0_cold[size_t(id)];
                                if (hs[r] >= 0) ++hot_routes;
                                else ++cold_routes;
                                tw[r] = 0.1f + 0.01f * float((r * 7) % 11);
                            }
                        }
                        require_gate("P5L4 hybrid MoE multi-pass >4096 hot routes",
                                     hot_routes > max_routes_mp);
                        require_gate("P5L4 hybrid MoE cold routes present", cold_routes > 0);
                        const size_t yn = size_t(MH) * 2048;
                        std::vector<float> xh(yn), shd(yn);
                        for (float& v : xh) v = det_normalish(rng) * 0.5f;
                        for (float& v : shd) v = det_normalish(rng) * 0.25f;
                        float *d_xh = nullptr, *d_yh = nullptr, *d_tmph = nullptr,
                              *d_sh = nullptr, *d_yb = nullptr;
                        int32_t* d_ids = nullptr;
                        int16_t *d_hs = nullptr, *d_cs = nullptr;
                        float* d_tw = nullptr;
                        P2_CUDA_TRY(cudaMalloc(&d_xh, yn * 4));
                        P2_CUDA_TRY(cudaMalloc(&d_yh, yn * 4));
                        P2_CUDA_TRY(cudaMalloc(&d_yb, yn * 4));
                        P2_CUDA_TRY(cudaMalloc(&d_sh, yn * 4));
                        P2_CUDA_TRY(cudaMalloc(&d_tmph, size_t(16) * 2048 * 4));
                        P2_CUDA_TRY(cudaMalloc(&d_ids, size_t(nr) * 4));
                        P2_CUDA_TRY(cudaMalloc(&d_hs, size_t(nr) * 2));
                        P2_CUDA_TRY(cudaMalloc(&d_cs, size_t(nr) * 2));
                        P2_CUDA_TRY(cudaMalloc(&d_tw, size_t(nr) * 4));
                        P2_CUDA_TRY(cudaMemcpy(d_xh, xh.data(), yn * 4,
                                               cudaMemcpyHostToDevice));
                        P2_CUDA_TRY(cudaMemcpy(d_sh, shd.data(), yn * 4,
                                               cudaMemcpyHostToDevice));
                        P2_CUDA_TRY(cudaMemcpy(d_ids, ids.data(), size_t(nr) * 4,
                                               cudaMemcpyHostToDevice));
                        P2_CUDA_TRY(cudaMemcpy(d_hs, hs.data(), size_t(nr) * 2,
                                               cudaMemcpyHostToDevice));
                        P2_CUDA_TRY(cudaMemcpy(d_cs, cs.data(), size_t(nr) * 2,
                                               cudaMemcpyHostToDevice));
                        P2_CUDA_TRY(cudaMemcpy(d_tw, tw.data(), size_t(nr) * 4,
                                               cudaMemcpyHostToDevice));

                        std::vector<float> got(yn), got2(yn), gotc(yn), got512(yn);
                        auto run_mp = [&](std::vector<float>& out) {
                            P2_CUDA_TRY(cudaMemcpyAsync(d_yh, d_sh, yn * 4,
                                                        cudaMemcpyDeviceToDevice, stream));
                            gpu_moe_build_schedule_prefill_plan_launch(
                                moe_h, d_tw, d_hs, d_cs, d_ids, MH, 0, l0_cold_base,
                                ring_dev, d_xh, stream);
                            const GpuMoeColdView cvp = gpu_moe_cold_view(moe_h);
                            for (int pass = 0; pass < kMoePrefillMaxPasses; ++pass) {
                                if (pass > 0)
                                    gpu_moe_build_schedule_prefill_pass_launch(
                                        moe_h, d_tw, d_hs, d_cs, d_ids, MH, pass, stream);
                                gpu_moe_launch_prefill_pass_dev(moe_h, d_xh, MH, stream);
                            }
                            gpu_moe_launch_prefill_down_dev(moe_h, MH, 0, stream);
                            gpu_moe_wait_cold_prefill_dev(moe_h, ring_dev, cvp.n_cold,
                                                          kColdModeInt8Vnni, stream);
                            for (int cb = 0; cb < kMoeLargeColBlocks; ++cb) {
                                if (cb > 0)
                                    gpu_moe_launch_prefill_down_dev(moe_h, MH, cb, stream);
                                gpu_moe_combine_large_block_dev(
                                    moe_h, cold_partial_dev, gpu_moe_host_mask_dev(moe_h),
                                    d_sh, MH, cb, d_yh, stream);
                            }
                            P2_CUDA_TRY(cudaStreamSynchronize(stream));
                            P2_CUDA_TRY(cudaMemcpy(out.data(), d_yh, yn * 4,
                                                   cudaMemcpyDeviceToHost));
                        };
                        auto run_m512 = [&](std::vector<float>& out) {
                            for (int t0 = 0; t0 < MH; t0 += 512) {
                                const int tc = std::min(512, MH - t0);
                                gpu_moe_build_schedule_prefill_launch(
                                    moe_h, d_tw + size_t(t0) * 8, d_hs + size_t(t0) * 8,
                                    d_cs + size_t(t0) * 8, d_ids + size_t(t0) * 8, tc, 0,
                                    l0_cold_base, ring_dev, d_xh + size_t(t0) * 2048,
                                    stream);
                                const GpuMoeColdView cvp = gpu_moe_cold_view(moe_h);
                                gpu_moe_launch_prefill_dev(moe_h, d_xh + size_t(t0) * 2048,
                                                           tc, stream);
                                gpu_moe_combine_add_wait_prefill_launch(
                                    moe_h, cold_partial_dev, gpu_moe_host_mask_dev(moe_h),
                                    d_sh + size_t(t0) * 2048, ring_dev, cvp.n_cold,
                                    kColdModeInt8Vnni, tc, d_yb + size_t(t0) * 2048,
                                    stream);
                            }
                            P2_CUDA_TRY(cudaStreamSynchronize(stream));
                            P2_CUDA_TRY(cudaMemcpy(out.data(), d_yb, yn * 4,
                                                   cudaMemcpyDeviceToHost));
                        };
                        auto run_t16 = [&](std::vector<float>& out) {
                            for (int t0 = 0; t0 < MH; t0 += 16) {
                                const int tc = std::min(16, MH - t0);
                                gpu_moe_build_schedule_launch(
                                    moe_h, d_tw + size_t(t0) * 8, d_hs + size_t(t0) * 8,
                                    d_cs + size_t(t0) * 8, d_ids + size_t(t0) * 8, tc, 0,
                                    l0_cold_base, ring_dev,
                                    d_xh + size_t(t0) * 2048, kColdModeInt8VnniSplit,
                                    stream);
                                const GpuMoeColdView cvs = gpu_moe_cold_view(moe_h);
                                gpu_moe_launch_compute_dev(
                                    moe_h, d_xh + size_t(t0) * 2048, tc, stream);
                                gpu_moe_combine_add_wait_launch(
                                    gpu_moe_partial_dev(moe_h), cold_partial_dev,
                                    gpu_moe_host_mask_dev(moe_h),
                                    d_sh + size_t(t0) * 2048, ring_dev, cvs.n_cold,
                                    kColdModeInt8VnniSplit, tc, d_tmph, stream);
                                P2_CUDA_TRY(cudaStreamSynchronize(stream));
                                P2_CUDA_TRY(cudaMemcpy(out.data() + size_t(t0) * 2048,
                                                       d_tmph, size_t(tc) * 2048 * 4,
                                                       cudaMemcpyDeviceToHost));
                            }
                        };
                        run_mp(got);
                        run_mp(got2);
                        run_m512(got512);
                        run_t16(gotc);
                        const bool mdet =
                            std::memcmp(got.data(), got2.data(), yn * 4) == 0;
                        const bool b512 =
                            std::memcmp(got.data(), got512.data(), yn * 4) == 0;
                        const bool b16 =
                            std::memcmp(got.data(), gotc.data(), yn * 4) == 0;
                        std::vector<double> refc(gotc.begin(), gotc.end());
                        std::vector<double> ref512(got512.begin(), got512.end());
                        const Parity pc = compare_f64_f32(refc.data(), got.data(), yn);
                        const Parity p512 = compare_f64_f32(ref512.data(), got.data(), yn);
                        char gname[128];
                        std::snprintf(gname, sizeof(gname),
                                      "P5L4 MoE hybrid M%d det_2x", MH);
                        require_gate(gname, mdet);
                        std::snprintf(gname, sizeof(gname),
                                      "P5L4 MoE hybrid M%d bit-exact vs T16", MH);
                        require_gate(gname, b16 && pc.rel_l2 == 0.0);
                        std::snprintf(gname, sizeof(gname),
                                      "P5L4 MoE hybrid M%d bit-exact vs M512", MH);
                        require_gate(gname, b512 && p512.rel_l2 == 0.0);
                        std::printf("UNIT P5L4 MoE hybrid M=%d routes=%d hot=%d cold=%d: "
                                    "vsT16 bit_exact=%d relL2=%.3g vsM512 bit_exact=%d "
                                    "relL2=%.3g det=%d\n",
                                    MH, nr, hot_routes, cold_routes, b16 ? 1 : 0,
                                    pc.rel_l2, b512 ? 1 : 0, p512.rel_l2, mdet ? 1 : 0);
                        std::fflush(stdout);
                        P2_CUDA_TRY(cudaFree(d_ids));
                        P2_CUDA_TRY(cudaFree(d_hs));
                        P2_CUDA_TRY(cudaFree(d_cs));
                        P2_CUDA_TRY(cudaFree(d_tw));
                        P2_CUDA_TRY(cudaFree(d_sh));
                        P2_CUDA_TRY(cudaFree(d_tmph));
                        P2_CUDA_TRY(cudaFree(d_yb));
                        P2_CUDA_TRY(cudaFree(d_yh));
                        P2_CUDA_TRY(cudaFree(d_xh));
                    }
                    P2_CUDA_TRY(cudaFree(pf_proj_mp));
                    P2_CUDA_TRY(cudaFree(pf_yg_mp));
                    P2_CUDA_TRY(cudaFree(pf_yu_mp));
                    P2_CUDA_TRY(cudaFree(lp_buf));
                    P2_CUDA_TRY(cudaFree(hilo_down_buf));
                }
                gpu_moe_workspace_free(moe_h);
                cold_engine_disarm(cold);
                cold_engine_free(cold);
            }

            qsa_prefill_scratch_free(qctx);
            gdn_prefill_context_free(gdn_pf);
            prefill_dense_scratch_free(pf_dense);
            P2_CUDA_TRY(cudaFree(d_x128));
            P2_CUDA_TRY(cudaFree(d_y128));
            P2_CUDA_TRY(cudaFree(d_big));
            P2_CUDA_TRY(cudaFree(d_b2));
            P2_CUDA_TRY(cudaFree(d_tmp));
        }

        // =====================================================================
        // P5L-2: Tensor Core tiled pool_score vs FP32 tiled reference (T=512,
        // n_vis = 4096 / 16384): relL2 < 5e-4, top-512 recall > 99.9%, det_2x.
        // =====================================================================
        {
            const int Tp = 512;
            const int nvis_list[2] = {4096, 16384};
            const int max_nvis = 16384;
            const int max_pools = max_nvis + 4;
            const int pages = (max_nvis * 4 + 127) / 128;
            std::vector<int32_t> h_pt(pages);
            for (int i = 0; i < pages; ++i) h_pt[i] = i;
            // Phase 7C-5B: compact contiguous per-pool pooled keys (64 B) +
            // 4 f16 scales (8 B) indexed by pool j.
            std::vector<int8_t> h_pool(size_t(max_pools) * 64, 0);
            std::vector<uint16_t> h_scale(size_t(max_pools) * 4, 0);
            std::vector<float> h_q(size_t(Tp) * 512);
            uint64_t rng = 0x5b2a9871c0de1234ull;
            for (int t = 0; t < Tp; ++t) {
                for (int h = 0; h < 4; ++h) {
                    float* r = &h_q[(size_t(t) * 4 + h) * 128];
                    float ss = 0.f;
                    for (int d = 0; d < 128; ++d) {
                        r[d] = det_normalish(rng);
                        ss += r[d] * r[d];
                    }
                    const float inv = 1.f / std::sqrt(ss / 128.f + 1e-6f);
                    for (int d = 0; d < 128; ++d) r[d] *= inv;
                }
            }
            for (int j = 0; j < max_nvis; ++j) {
                int8_t* kd = &h_pool[size_t(j) * 64];
                uint16_t* sc = &h_scale[size_t(j) * 4];
                for (int g = 0; g < 4; ++g) {
                    float blk[32], amax = 0.f;
                    for (int i = 0; i < 32; ++i) {
                        blk[i] = det_normalish(rng) * 0.7f;
                        amax = std::max(amax, std::fabs(blk[i]));
                    }
                    sc[g] = float_to_half_bits(amax / 7.f);
                    const float s = half_to_float(sc[g]);
                    for (int i = 0; i < 32; ++i) {
                        int q = s > 0.f ? int(std::lrintf(blk[i] / s)) : 0;
                        q = std::max(-8, std::min(7, q));
                        const int nib = q + 8;
                        kd[g * 16 + (i >> 1)] |= int8_t((nib & 0xF) << (4 * (i & 1)));
                    }
                }
            }
            float *d_q, *d_ref, *d_got, *d_got2;
            int32_t *d_pt, *d_pos;
            int8_t* d_pool;
            uint16_t* d_sc;
            P2_CUDA_TRY(cudaMalloc(&d_q, h_q.size() * 4));
            P2_CUDA_TRY(cudaMalloc(&d_pt, h_pt.size() * 4));
            P2_CUDA_TRY(cudaMalloc(&d_pool, h_pool.size()));
            P2_CUDA_TRY(cudaMalloc(&d_sc, h_scale.size() * 2));
            P2_CUDA_TRY(cudaMalloc(&d_pos, 4));
            P2_CUDA_TRY(cudaMalloc(&d_ref, size_t(Tp) * max_pools * 4));
            P2_CUDA_TRY(cudaMalloc(&d_got, size_t(Tp) * max_pools * 4));
            P2_CUDA_TRY(cudaMalloc(&d_got2, size_t(Tp) * max_pools * 4));
            P2_CUDA_TRY(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice));
            P2_CUDA_TRY(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * 4, cudaMemcpyHostToDevice));
            P2_CUDA_TRY(cudaMemcpy(d_pool, h_pool.data(), h_pool.size(), cudaMemcpyHostToDevice));
            P2_CUDA_TRY(cudaMemcpy(d_sc, h_scale.data(), h_scale.size() * 2,
                                   cudaMemcpyHostToDevice));
            for (int nv : nvis_list) {
                const int pos0 = 4 * nv - Tp;
                P2_CUDA_TRY(cudaMemcpyAsync(d_pos, &pos0, 4, cudaMemcpyHostToDevice, stream));
                P2_CUDA_TRY(cudaMemsetAsync(d_ref, 0, size_t(Tp) * max_pools * 4, stream));
                P2_CUDA_TRY(cudaMemsetAsync(d_got, 0, size_t(Tp) * max_pools * 4, stream));
                P2_CUDA_TRY(cudaMemsetAsync(d_got2, 0, size_t(Tp) * max_pools * 4, stream));
                qsa_pool_score_tiled_legacy_test(d_q, d_pt, d_pool, d_sc, d_ref, max_pools,
                                                 Tp, 0, nv, d_pos, stream);
                qsa_pool_score_tiled_test(kQsaKvK6V4Rot, d_q, d_pt, d_pool, d_sc, d_got,
                                          max_pools, Tp, 0, nv, d_pos, stream);
                qsa_pool_score_tiled_test(kQsaKvK6V4Rot, d_q, d_pt, d_pool, d_sc, d_got2,
                                          max_pools, Tp, 0, nv, d_pos, stream);
                P2_CUDA_TRY(cudaStreamSynchronize(stream));
                std::vector<float> href(size_t(Tp) * max_pools), hgot(href.size()),
                    hgot2(href.size());
                P2_CUDA_TRY(cudaMemcpy(href.data(), d_ref, href.size() * 4,
                                       cudaMemcpyDeviceToHost));
                P2_CUDA_TRY(cudaMemcpy(hgot.data(), d_got, hgot.size() * 4,
                                       cudaMemcpyDeviceToHost));
                P2_CUDA_TRY(cudaMemcpy(hgot2.data(), d_got2, hgot2.size() * 4,
                                       cudaMemcpyDeviceToHost));
                const bool det = std::memcmp(hgot.data(), hgot2.data(), hgot.size() * 4) == 0;
                double se = 0.0, sr = 0.0, mx = 0.0;
                long long hits = 0, tot = 0;
                std::vector<int> idx;
                for (int t = 0; t < Tp; ++t) {
                    const int nvis_t = (pos0 + t + 1) >> 2;
                    const float* ro = &href[size_t(t) * max_pools];
                    const float* rn = &hgot[size_t(t) * max_pools];
                    for (int j = 0; j < nvis_t; ++j) {
                        const double d = double(rn[j]) - double(ro[j]);
                        se += d * d;
                        sr += double(ro[j]) * double(ro[j]);
                        mx = std::max(mx, std::fabs(d));
                    }
                    idx.resize(nvis_t);
                    std::iota(idx.begin(), idx.end(), 0);
                    auto cmp_o = [&](int a, int b) {
                        if (ro[a] != ro[b]) return ro[a] > ro[b];
                        return a < b;
                    };
                    auto cmp_n = [&](int a, int b) {
                        if (rn[a] != rn[b]) return rn[a] > rn[b];
                        return a < b;
                    };
                    std::nth_element(idx.begin(), idx.begin() + 512, idx.end(), cmp_o);
                    std::vector<char> sel(nvis_t, 0);
                    for (int k = 0; k < 512; ++k) sel[size_t(idx[k])] = 1;
                    std::iota(idx.begin(), idx.end(), 0);
                    std::nth_element(idx.begin(), idx.begin() + 512, idx.end(), cmp_n);
                    for (int k = 0; k < 512; ++k) {
                        if (sel[size_t(idx[k])]) ++hits;
                        ++tot;
                    }
                }
                const double rel = std::sqrt(se / std::max(1e-30, sr));
                const double rec = double(hits) / double(tot);
                char tag[96];
                std::snprintf(tag, sizeof(tag), "P5L2 pool_score T512 nvis=%d", nv);
                require_gate((std::string(tag) + " det_2x").c_str(), det);
                require_gate((std::string(tag) + " vs FP32 relL2<5e-4").c_str(), rel < 5e-4);
                require_gate((std::string(tag) + " top512 recall>99.9%").c_str(), rec > 0.999);
                std::printf("UNIT %s: relL2=%.3e maxabs=%.2e top512_recall=%.5f det=%d\n",
                            tag, rel, mx, rec, det ? 1 : 0);
                std::fflush(stdout);
            }
            P2_CUDA_TRY(cudaFree(d_q));
            P2_CUDA_TRY(cudaFree(d_pt));
            P2_CUDA_TRY(cudaFree(d_pool));
            P2_CUDA_TRY(cudaFree(d_sc));
            P2_CUDA_TRY(cudaFree(d_pos));
            P2_CUDA_TRY(cudaFree(d_ref));
            P2_CUDA_TRY(cudaFree(d_got));
            P2_CUDA_TRY(cudaFree(d_got2));
        }

        // =====================================================================
        // P5L-3A: GDN prefill hybrid chunk-16 recurrence accuracy + conv
        // exactness. T=512, non-multiple-of-16 T=500, and multi-chunk T=2048
        // (4 x M=512 calls carrying rec_state) vs the exact FP32 T=16 decode
        // recurrence path. Gates for T=512/T=500: outv/rec_state relL2
        // <= 1e-5, det_2x, conv/xbar/qn/kn/conv_state bit-exact vs T=16 path.
        // =====================================================================
        {
            const int kTg = 2048;
            PrefillDenseScratch pf_g;
            GdnPrefillContext gdn_g;
            if (!prefill_dense_scratch_init(pf_g, 512, 8192, stream, err))
                throw std::runtime_error(err);
            if (!gdn_prefill_context_init(gdn_g, 512, stream, err))
                throw std::runtime_error(err);
            std::vector<float> xg(size_t(kTg) * 2048);
            uint64_t rngg = 0x9e3779b97f4a7c15ull;
            for (float& v : xg) v = det_normalish(rngg) * 0.5f;
            float *d_xg = nullptr, *d_yg = nullptr, *d_y16 = nullptr;
            P2_CUDA_TRY(cudaMalloc(&d_xg, xg.size() * 4));
            P2_CUDA_TRY(cudaMalloc(&d_yg, size_t(512) * 2048 * 4));
            P2_CUDA_TRY(cudaMalloc(&d_y16, size_t(16) * 2048 * 4));
            P2_CUDA_TRY(cudaMemcpy(d_xg, xg.data(), xg.size() * 4, cudaMemcpyHostToDevice));
            auto gzero = [&] {
                P2_CUDA_TRY(cudaMemset(G0.rec_state, 0, size_t(32) * 128 * 128 * 4));
                P2_CUDA_TRY(cudaMemset(G0.conv_state, 0, size_t(3) * 8192 * 4));
            };
            auto parity_f32 = [](const std::vector<float>& ref, const std::vector<float>& got) {
                double d2 = 0, r2 = 0, n2 = 0, dot = 0, mx = 0;
                for (size_t i = 0; i < ref.size(); ++i) {
                    const double r = double(ref[i]), g = double(got[i]);
                    if (!std::isfinite(r) || !std::isfinite(g)) return Parity{INFINITY, INFINITY, 0.0};
                    const double d = g - r;
                    d2 += d * d;
                    r2 += r * r;
                    n2 += g * g;
                    dot += g * r;
                    mx = std::max(mx, std::fabs(d));
                }
                Parity p;
                p.rel_l2 = r2 > 0 ? std::sqrt(d2 / r2) : std::sqrt(d2);
                p.max_abs = mx;
                p.cos = (n2 > 0 && r2 > 0) ? dot / std::sqrt(n2 * r2) : 1.0;
                return p;
            };
            auto run_pf_g = [&](int Ttot, std::vector<float>& yout, std::vector<float>& ovout) {
                yout.assign(size_t(Ttot) * 2048, 0.f);
                ovout.assign(size_t(Ttot) * 4096, 0.f);
                for (int base = 0; base < Ttot; base += 512) {
                    const int m = std::min(512, Ttot - base);
                    gdn_prefill_forward_launch(G0, d_xg + size_t(base) * 2048, m, gdn_g, pf_g,
                                               d_yg, stream);
                    P2_CUDA_TRY(cudaStreamSynchronize(stream));
                    P2_CUDA_TRY(cudaMemcpy(yout.data() + size_t(base) * 2048, d_yg,
                                           size_t(m) * 2048 * 4, cudaMemcpyDeviceToHost));
                    P2_CUDA_TRY(cudaMemcpy(ovout.data() + size_t(base) * 4096, gdn_g.outv,
                                           size_t(m) * 4096 * 4, cudaMemcpyDeviceToHost));
                }
            };
            auto run_ref_g = [&](int Ttot, std::vector<float>& yout, std::vector<float>& ovout,
                                 std::vector<float>* xbout = nullptr,
                                 std::vector<float>* qnout = nullptr,
                                 std::vector<float>* knout = nullptr) {
                yout.assign(size_t(Ttot) * 2048, 0.f);
                ovout.assign(size_t(Ttot) * 4096, 0.f);
                if (xbout) xbout->assign(size_t(Ttot) * 8192, 0.f);
                if (qnout) qnout->assign(size_t(Ttot) * 2048, 0.f);
                if (knout) knout->assign(size_t(Ttot) * 2048, 0.f);
                for (int base = 0; base < Ttot; base += 16) {
                    const int m = std::min(16, Ttot - base);
                    gdn_forward_launch(G0, d_xg + size_t(base) * 2048, m, gctx, dense, d_y16,
                                       stream);
                    P2_CUDA_TRY(cudaStreamSynchronize(stream));
                    P2_CUDA_TRY(cudaMemcpy(yout.data() + size_t(base) * 2048, d_y16,
                                           size_t(m) * 2048 * 4, cudaMemcpyDeviceToHost));
                    P2_CUDA_TRY(cudaMemcpy(ovout.data() + size_t(base) * 4096, gctx.outv,
                                           size_t(m) * 4096 * 4, cudaMemcpyDeviceToHost));
                    if (xbout)
                        P2_CUDA_TRY(cudaMemcpy(xbout->data() + size_t(base) * 8192, gctx.xbar,
                                               size_t(m) * 8192 * 4, cudaMemcpyDeviceToHost));
                    if (qnout)
                        P2_CUDA_TRY(cudaMemcpy(qnout->data() + size_t(base) * 2048, gctx.qn,
                                               size_t(m) * 2048 * 4, cudaMemcpyDeviceToHost));
                    if (knout)
                        P2_CUDA_TRY(cudaMemcpy(knout->data() + size_t(base) * 2048, gctx.kn,
                                               size_t(m) * 2048 * 4, cudaMemcpyDeviceToHost));
                }
            };
            const size_t nrec = size_t(32) * 128 * 128, nconv = size_t(3) * 8192;
            std::vector<float> rec_pf(nrec), rec_rf(nrec), conv_pf(nconv), conv_rf(nconv);

            // ---- T=512: accuracy + det + conv/l2norm bit-exactness ----
            {
                const int Tg = 512;
                std::vector<float> ypf, ovpf, yrf, ovrf;
                gzero();
                run_pf_g(Tg, ypf, ovpf);
                P2_CUDA_TRY(cudaMemcpy(rec_pf.data(), G0.rec_state, nrec * 4,
                                       cudaMemcpyDeviceToHost));
                P2_CUDA_TRY(cudaMemcpy(conv_pf.data(), G0.conv_state, nconv * 4,
                                       cudaMemcpyDeviceToHost));
                std::vector<float> xb_pf(size_t(Tg) * 8192), qn_pf(size_t(Tg) * 2048),
                    kn_pf(size_t(Tg) * 2048);
                P2_CUDA_TRY(cudaMemcpy(xb_pf.data(), gdn_g.xbar, xb_pf.size() * 4,
                                       cudaMemcpyDeviceToHost));
                P2_CUDA_TRY(cudaMemcpy(qn_pf.data(), gdn_g.qn, qn_pf.size() * 4,
                                       cudaMemcpyDeviceToHost));
                P2_CUDA_TRY(cudaMemcpy(kn_pf.data(), gdn_g.kn, kn_pf.size() * 4,
                                       cudaMemcpyDeviceToHost));
                // det_2x
                std::vector<float> ypf2, ovpf2;
                gzero();
                run_pf_g(Tg, ypf2, ovpf2);
                std::vector<float> rec_pf2(nrec);
                P2_CUDA_TRY(cudaMemcpy(rec_pf2.data(), G0.rec_state, nrec * 4,
                                       cudaMemcpyDeviceToHost));
                const bool gdet = (std::memcmp(ypf.data(), ypf2.data(), ypf.size() * 4) == 0) &&
                                  (std::memcmp(ovpf.data(), ovpf2.data(), ovpf.size() * 4) == 0) &&
                                  (std::memcmp(rec_pf.data(), rec_pf2.data(), nrec * 4) == 0);
                // decode path + conv/l2norm capture
                std::vector<float> xb_rf(size_t(Tg) * 8192), qn_rf(size_t(Tg) * 2048),
                    kn_rf(size_t(Tg) * 2048);
                gzero();
                yrf.assign(size_t(Tg) * 2048, 0.f);
                ovrf.assign(size_t(Tg) * 4096, 0.f);
                for (int base = 0; base < Tg; base += 16) {
                    gdn_forward_launch(G0, d_xg + size_t(base) * 2048, 16, gctx, dense, d_y16,
                                       stream);
                    P2_CUDA_TRY(cudaStreamSynchronize(stream));
                    P2_CUDA_TRY(cudaMemcpy(yrf.data() + size_t(base) * 2048, d_y16,
                                           size_t(16) * 2048 * 4, cudaMemcpyDeviceToHost));
                    P2_CUDA_TRY(cudaMemcpy(ovrf.data() + size_t(base) * 4096, gctx.outv,
                                           size_t(16) * 4096 * 4, cudaMemcpyDeviceToHost));
                    P2_CUDA_TRY(cudaMemcpy(xb_rf.data() + size_t(base) * 8192, gctx.xbar,
                                           size_t(16) * 8192 * 4, cudaMemcpyDeviceToHost));
                    P2_CUDA_TRY(cudaMemcpy(qn_rf.data() + size_t(base) * 2048, gctx.qn,
                                           size_t(16) * 2048 * 4, cudaMemcpyDeviceToHost));
                    P2_CUDA_TRY(cudaMemcpy(kn_rf.data() + size_t(base) * 2048, gctx.kn,
                                           size_t(16) * 2048 * 4, cudaMemcpyDeviceToHost));
                }
                P2_CUDA_TRY(cudaMemcpy(rec_rf.data(), G0.rec_state, nrec * 4,
                                       cudaMemcpyDeviceToHost));
                P2_CUDA_TRY(cudaMemcpy(conv_rf.data(), G0.conv_state, nconv * 4,
                                       cudaMemcpyDeviceToHost));
                const bool conv_exact =
                    std::memcmp(xb_pf.data(), xb_rf.data(), xb_pf.size() * 4) == 0 &&
                    std::memcmp(qn_pf.data(), qn_rf.data(), qn_pf.size() * 4) == 0 &&
                    std::memcmp(kn_pf.data(), kn_rf.data(), kn_pf.size() * 4) == 0 &&
                    std::memcmp(conv_pf.data(), conv_rf.data(), nconv * 4) == 0;
                const Parity p_ov = parity_f32(ovrf, ovpf);
                const Parity p_y = parity_f32(yrf, ypf);
                const Parity p_rec = parity_f32(rec_rf, rec_pf);
                const Parity p_conv = parity_f32(conv_rf, conv_pf);
                require_gate("P5L3A GDN prefill T512 det_2x", gdet);
                require_gate("P5L3A GDN conv/l2norm T512 bit-exact", conv_exact);
                require_gate("P5L3A GDN prefill T512 outv relL2<=1e-5", p_ov.rel_l2 <= 1e-5);
                require_gate("P5L3A GDN prefill T512 outv cos>0.9999999", p_ov.cos > 0.9999999);
                require_gate("P5L3A GDN prefill T512 rec_state relL2<=1e-5",
                             p_rec.rel_l2 <= 1e-5);
                // y passes through quantize_out + Q8 out_proj: a ~4e-6 outv
                // perturbation can flip rare Q8 quantize-out rounding
                // boundaries (same effect as P5K2B QSA prefill vs decode),
                // so y is gated at 1e-3 while outv/rec_state hold 1e-4.
                require_gate("P5L3A GDN prefill T512 y relL2<1e-3", p_y.rel_l2 < 1e-3);
                require_gate("P5L3A GDN prefill T512 y cos>0.999999", p_y.cos > 0.999999);
                std::printf("UNIT P5L3A GDN T=512: outv relL2=%.3g cos=%.10f | y relL2=%.3g cos=%.10f | rec relL2=%.3g cos=%.10f | conv exact=%d relL2=%.3g | det=%d\n",
                            p_ov.rel_l2, p_ov.cos, p_y.rel_l2, p_y.cos, p_rec.rel_l2,
                            p_rec.cos, conv_exact ? 1 : 0, p_conv.rel_l2, gdet ? 1 : 0);
                std::fflush(stdout);
            }

            // ---- T=500 (non-multiple-of-16 tail chunk): same tight gates ----
            {
                const int Tg = 500;
                std::vector<float> ypf, ovpf, yrf, ovrf;
                gzero();
                run_pf_g(Tg, ypf, ovpf);
                P2_CUDA_TRY(cudaMemcpy(rec_pf.data(), G0.rec_state, nrec * 4,
                                       cudaMemcpyDeviceToHost));
                P2_CUDA_TRY(cudaMemcpy(conv_pf.data(), G0.conv_state, nconv * 4,
                                       cudaMemcpyDeviceToHost));
                std::vector<float> xb_pf(size_t(Tg) * 8192), qn_pf(size_t(Tg) * 2048),
                    kn_pf(size_t(Tg) * 2048);
                P2_CUDA_TRY(cudaMemcpy(xb_pf.data(), gdn_g.xbar, xb_pf.size() * 4,
                                       cudaMemcpyDeviceToHost));
                P2_CUDA_TRY(cudaMemcpy(qn_pf.data(), gdn_g.qn, qn_pf.size() * 4,
                                       cudaMemcpyDeviceToHost));
                P2_CUDA_TRY(cudaMemcpy(kn_pf.data(), gdn_g.kn, kn_pf.size() * 4,
                                       cudaMemcpyDeviceToHost));
                // det_2x
                std::vector<float> ypf2, ovpf2;
                gzero();
                run_pf_g(Tg, ypf2, ovpf2);
                std::vector<float> rec_pf2(nrec);
                P2_CUDA_TRY(cudaMemcpy(rec_pf2.data(), G0.rec_state, nrec * 4,
                                       cudaMemcpyDeviceToHost));
                const bool gdet = (std::memcmp(ypf.data(), ypf2.data(), ypf.size() * 4) == 0) &&
                                  (std::memcmp(ovpf.data(), ovpf2.data(), ovpf.size() * 4) == 0) &&
                                  (std::memcmp(rec_pf.data(), rec_pf2.data(), nrec * 4) == 0);
                // decode path + conv/l2norm capture (last chunk has 4 tokens)
                std::vector<float> xb_rf(size_t(Tg) * 8192), qn_rf(size_t(Tg) * 2048),
                    kn_rf(size_t(Tg) * 2048);
                gzero();
                run_ref_g(Tg, yrf, ovrf, &xb_rf, &qn_rf, &kn_rf);
                P2_CUDA_TRY(cudaMemcpy(rec_rf.data(), G0.rec_state, nrec * 4,
                                       cudaMemcpyDeviceToHost));
                P2_CUDA_TRY(cudaMemcpy(conv_rf.data(), G0.conv_state, nconv * 4,
                                       cudaMemcpyDeviceToHost));
                const bool conv_exact =
                    std::memcmp(xb_pf.data(), xb_rf.data(), xb_pf.size() * 4) == 0 &&
                    std::memcmp(qn_pf.data(), qn_rf.data(), qn_pf.size() * 4) == 0 &&
                    std::memcmp(kn_pf.data(), kn_rf.data(), kn_pf.size() * 4) == 0 &&
                    std::memcmp(conv_pf.data(), conv_rf.data(), nconv * 4) == 0;
                const Parity p_ov = parity_f32(ovrf, ovpf);
                const Parity p_y = parity_f32(yrf, ypf);
                const Parity p_rec = parity_f32(rec_rf, rec_pf);
                require_gate("P5L3A GDN prefill T500 det_2x", gdet);
                require_gate("P5L3A GDN conv/l2norm T500 bit-exact", conv_exact);
                require_gate("P5L3A GDN prefill T500 outv relL2<=1e-5", p_ov.rel_l2 <= 1e-5);
                require_gate("P5L3A GDN prefill T500 outv cos>0.9999999", p_ov.cos > 0.9999999);
                require_gate("P5L3A GDN prefill T500 rec_state relL2<=1e-5",
                             p_rec.rel_l2 <= 1e-5);
                require_gate("P5L3A GDN prefill T500 y relL2<1e-3", p_y.rel_l2 < 1e-3);
                require_gate("P5L3A GDN prefill T500 y cos>0.999999", p_y.cos > 0.999999);
                std::printf("UNIT P5L3A GDN T=500: outv relL2=%.3g cos=%.10f | y relL2=%.3g cos=%.10f | rec relL2=%.3g cos=%.10f | conv exact=%d | det=%d\n",
                            p_ov.rel_l2, p_ov.cos, p_y.rel_l2, p_y.cos, p_rec.rel_l2,
                            p_rec.cos, conv_exact ? 1 : 0, gdet ? 1 : 0);
                std::fflush(stdout);
            }

            // ---- multi-chunk T=2048 (4 x M=512, carried state) ----
            {
                const int Tg = 2048;
                std::vector<float> ypf, ovpf, yrf, ovrf;
                gzero();
                run_pf_g(Tg, ypf, ovpf);
                P2_CUDA_TRY(cudaMemcpy(rec_pf.data(), G0.rec_state, nrec * 4,
                                       cudaMemcpyDeviceToHost));
                P2_CUDA_TRY(cudaMemcpy(conv_pf.data(), G0.conv_state, nconv * 4,
                                       cudaMemcpyDeviceToHost));
                std::vector<float> ypf2, ovpf2;
                gzero();
                run_pf_g(Tg, ypf2, ovpf2);
                std::vector<float> rec_pf2(nrec);
                P2_CUDA_TRY(cudaMemcpy(rec_pf2.data(), G0.rec_state, nrec * 4,
                                       cudaMemcpyDeviceToHost));
                const bool gdet = (std::memcmp(ypf.data(), ypf2.data(), ypf.size() * 4) == 0) &&
                                  (std::memcmp(ovpf.data(), ovpf2.data(), ovpf.size() * 4) == 0) &&
                                  (std::memcmp(rec_pf.data(), rec_pf2.data(), nrec * 4) == 0);
                gzero();
                run_ref_g(Tg, yrf, ovrf);
                P2_CUDA_TRY(cudaMemcpy(rec_rf.data(), G0.rec_state, nrec * 4,
                                       cudaMemcpyDeviceToHost));
                P2_CUDA_TRY(cudaMemcpy(conv_rf.data(), G0.conv_state, nconv * 4,
                                       cudaMemcpyDeviceToHost));
                const Parity p_ov = parity_f32(ovrf, ovpf);
                const Parity p_y = parity_f32(yrf, ypf);
                const Parity p_rec = parity_f32(rec_rf, rec_pf);
                const bool conv_exact = std::memcmp(conv_pf.data(), conv_rf.data(), nconv * 4) == 0;
                require_gate("P5L3A GDN prefill T2048 det_2x", gdet);
                require_gate("P5L3A GDN conv_state T2048 bit-exact", conv_exact);
                require_gate("P5L3A GDN prefill T2048 outv relL2<1e-4", p_ov.rel_l2 < 1e-4);
                require_gate("P5L3A GDN prefill T2048 outv cos>0.9999999", p_ov.cos > 0.9999999);
                require_gate("P5L3A GDN prefill T2048 rec_state relL2<1e-4",
                             p_rec.rel_l2 < 1e-4);
                require_gate("P5L3A GDN prefill T2048 y relL2<1e-3", p_y.rel_l2 < 1e-3);
                require_gate("P5L3A GDN prefill T2048 y cos>0.999999", p_y.cos > 0.999999);
                std::printf("UNIT P5L3A GDN T=2048 (4x512): outv relL2=%.3g cos=%.10f | y relL2=%.3g cos=%.10f | rec relL2=%.3g cos=%.10f | conv exact=%d | det=%d\n",
                            p_ov.rel_l2, p_ov.cos, p_y.rel_l2, p_y.cos, p_rec.rel_l2,
                            p_rec.cos, conv_exact ? 1 : 0, gdet ? 1 : 0);
                std::fflush(stdout);
            }
            P2_CUDA_TRY(cudaFree(d_xg));
            P2_CUDA_TRY(cudaFree(d_yg));
            P2_CUDA_TRY(cudaFree(d_y16));
            gdn_prefill_context_free(gdn_g);
            prefill_dense_scratch_free(pf_g);
        }

        // =====================================================================
        // P5L-3B: fused large-M prefill HC parity vs legacy 6-launch prefill
        // path (M=128 and M=512), plus 2x bit determinism.
        // =====================================================================
        {
            PrefillDenseScratch pf_hc;
            if (!prefill_dense_scratch_init(pf_hc, 512, 8192, stream, err))
                throw std::runtime_error(err);
            HcPrefillContext pc_hc;
            if (!hc_prefill_context_init(pc_hc, 512, stream, err))
                throw std::runtime_error(err);
            // L7: production skips the [M][8192] xn write; enable the test
            // emission hook so the xn parity gate stays meaningful.
            pc_hc.emit_xn = true;
            GpuHcContext hcx{};
            const HcGpu& hw = gpu.layers[0].hc_mlp;
            hcx.down_w = hw.down.w;
            hcx.down_sc = hw.down.scale;
            hcx.up_w = hw.up.w;
            hcx.up_sc = hw.up.scale;
            hcx.inject_w = hw.inject.w;
            hcx.inject_sc = hw.inject.scale;
            hcx.norm = reinterpret_cast<const __half*>(hw.norm);
            hcx.R = 256; hcx.E = 2048; hcx.HC = 4; hcx.Tmax = 16;
            uint64_t hrng = 0x70b3c5d7e9f1a245ull;
            auto parity_f32 = [](const std::vector<float>& ref,
                                 const std::vector<float>& got) -> Parity {
                double d2 = 0, r2 = 0, n2 = 0, dot = 0, mx = 0;
                for (size_t i = 0; i < ref.size(); ++i) {
                    const double r = double(ref[i]), g = double(got[i]);
                    if (!std::isfinite(r) || !std::isfinite(g))
                        return Parity{INFINITY, INFINITY, 0.0};
                    const double d = g - r;
                    d2 += d * d; r2 += r * r; n2 += g * g; dot += g * r;
                    mx = std::max(mx, std::fabs(d));
                }
                Parity p;
                p.rel_l2 = r2 > 0 ? std::sqrt(d2 / r2) : std::sqrt(d2);
                p.max_abs = mx;
                p.cos = (n2 > 0 && r2 > 0) ? dot / std::sqrt(n2 * r2) : 1.0;
                return p;
            };
            for (int Mh : {59, 128, 511, 512}) {
                const size_t nres = size_t(Mh) * 8192, nblk = size_t(Mh) * 2048;
                const size_t nmix = size_t(Mh) * 2048, ninj = size_t(Mh) * 4;
                std::vector<float> res_h(nres), blk_h(nblk), pinj_h(ninj);
                for (float& v : res_h) v = det_normalish(hrng) * 0.5f;
                for (float& v : blk_h) v = det_normalish(hrng) * 0.5f;
                for (float& v : pinj_h) v = 0.5f + 0.5f * urand(hrng);
                float *d_r = nullptr, *d_b = nullptr, *d_pi = nullptr, *d_mix = nullptr;
                P2_CUDA_TRY(cudaMalloc(&d_r, nres * 4));
                P2_CUDA_TRY(cudaMalloc(&d_b, nblk * 4));
                P2_CUDA_TRY(cudaMalloc(&d_pi, ninj * 4));
                P2_CUDA_TRY(cudaMalloc(&d_mix, nmix * 4));
                std::vector<float> r_got(nres), r_ref(nres), x_got(nres), x_ref(nres),
                    l_got(size_t(Mh) * 256), l_ref(l_got.size()), m_got(nmix), m_ref(nmix),
                    j_got(ninj), j_ref(ninj), r_got2(nres), x_got2(nres),
                    l_got2(l_got.size()), m_got2(nmix), j_got2(ninj);
                auto upload = [&]() {
                    P2_CUDA_TRY(cudaMemcpy(d_r, res_h.data(), nres * 4, cudaMemcpyHostToDevice));
                    P2_CUDA_TRY(cudaMemcpy(d_b, blk_h.data(), nblk * 4, cudaMemcpyHostToDevice));
                    P2_CUDA_TRY(cudaMemcpy(d_pi, pinj_h.data(), ninj * 4, cudaMemcpyHostToDevice));
                };
                auto download = [&](std::vector<float>& r, std::vector<float>& x,
                                    std::vector<float>& l, std::vector<float>& m,
                                    std::vector<float>& j) {
                    P2_CUDA_TRY(cudaStreamSynchronize(stream));
                    P2_CUDA_TRY(cudaMemcpy(r.data(), d_r, nres * 4, cudaMemcpyDeviceToHost));
                    P2_CUDA_TRY(cudaMemcpy(x.data(), pc_hc.xn, nres * 4, cudaMemcpyDeviceToHost));
                    P2_CUDA_TRY(cudaMemcpy(l.data(), pc_hc.lo, l.size() * 4, cudaMemcpyDeviceToHost));
                    P2_CUDA_TRY(cudaMemcpy(m.data(), d_mix, nmix * 4, cudaMemcpyDeviceToHost));
                    P2_CUDA_TRY(cudaMemcpy(j.data(), pc_hc.inj, ninj * 4, cudaMemcpyDeviceToHost));
                };
                upload();
                hc_prefill_mix_combine_launch(hcx, pc_hc, pf_hc, d_r, d_b, d_pi, Mh, d_mix,
                                              stream);
                download(r_got, x_got, l_got, m_got, j_got);
                upload();
                hc_prefill_mix_combine_launch(hcx, pc_hc, pf_hc, d_r, d_b, d_pi, Mh, d_mix,
                                              stream);
                download(r_got2, x_got2, l_got2, m_got2, j_got2);
                const bool det =
                    std::memcmp(r_got.data(), r_got2.data(), nres * 4) == 0 &&
                    std::memcmp(x_got.data(), x_got2.data(), nres * 4) == 0 &&
                    std::memcmp(l_got.data(), l_got2.data(), l_got.size() * 4) == 0 &&
                    std::memcmp(m_got.data(), m_got2.data(), nmix * 4) == 0 &&
                    std::memcmp(j_got.data(), j_got2.data(), ninj * 4) == 0;
                upload();
                hc_prefill_mix_combine_legacy_launch(hcx, pc_hc, pf_hc, d_r, d_b, d_pi, Mh,
                                                     d_mix, stream);
                download(r_ref, x_ref, l_ref, m_ref, j_ref);
                const Parity px = parity_f32(x_ref, x_got);
                const Parity pl = parity_f32(l_ref, l_got);
                const Parity pm = parity_f32(m_ref, m_got);
                const Parity pj = parity_f32(j_ref, j_got);
                const Parity pr = parity_f32(r_ref, r_got);
                char gn[96];
                std::snprintf(gn, sizeof(gn), "P5L3B HC prefill M=%d det_2x", Mh);
                require_gate(gn, det);
                require_gate("P5L3B HC prefill xn relL2<=1e-5", px.rel_l2 <= 1e-5);
                require_gate("P5L3B HC prefill lo relL2<=1e-5", pl.rel_l2 <= 1e-5);
                require_gate("P5L3B HC prefill mixed relL2<=1e-5", pm.rel_l2 <= 1e-5);
                require_gate("P5L3B HC prefill inj relL2<=1e-5", pj.rel_l2 <= 1e-5);
                require_gate("P5L3B HC prefill res relL2<=1e-5", pr.rel_l2 <= 1e-5);
                std::printf("UNIT P5L3B HC prefill M=%d: xn relL2=%.3g lo relL2=%.3g mixed relL2=%.3g inj relL2=%.3g res relL2=%.3g det=%d\n",
                            Mh, px.rel_l2, pl.rel_l2, pm.rel_l2, pj.rel_l2, pr.rel_l2,
                            det ? 1 : 0);
                std::fflush(stdout);
                P2_CUDA_TRY(cudaFree(d_r));
                P2_CUDA_TRY(cudaFree(d_b));
                P2_CUDA_TRY(cudaFree(d_pi));
                P2_CUDA_TRY(cudaFree(d_mix));
            }
            hc_prefill_context_free(pc_hc);
            prefill_dense_scratch_free(pf_hc);
        }

        // =====================================================================
        // Per-op GPU timing (warmup + iters)
        // =====================================================================
        std::printf("Timing: warmup=%d iters=%d ...\n", warmup, iters);
        std::fflush(stdout);

        const Stat gdn_t1_us = time_gpu(warmup, iters, stream, [&] {
            gdn_forward_launch(G0, d_x, 1, gctx, dense, d_y, stream);
        });
        const Stat gdn_t8_us = time_gpu(warmup, iters, stream, [&] {
            gdn_forward_launch(G0, d_x, 8, gctx, dense, d_y, stream);
        });

        struct QsaTiming {
            std::string name;
            Stat T1, T8;
        };
        std::vector<QsaTiming> qsa_timings;
        for (int ctx : {256, 4096, 8192}) {
            QsaTiming qt;
            qt.name = "ctx" + std::to_string(ctx);
            const int pf1 = ctx - 1;
            prefill_qsa_pools(Q3, master, pf1, stream);
            qt.T1 = time_gpu(warmup, iters, stream, [&] {
                qsa_forward_launch(Q3, qpt, plan.kv_pages_per_layer, d_x, 1, pf1, qctx, dense, d_y, stream);
            });
            const int pf8 = ctx - 8;
            prefill_qsa_pools(Q3, master, pf8, stream);
            qt.T8 = time_gpu(warmup, iters, stream, [&] {
                qsa_forward_launch(Q3, qpt, plan.kv_pages_per_layer, d_x, 8, pf8, qctx, dense, d_y, stream);
            });
            qsa_timings.push_back(qt);
            std::printf("TIME QSA %s: T1=%.2f us T8=%.2f us\n", qt.name.c_str(), qt.T1.mean_us, qt.T8.mean_us);
            std::fflush(stdout);
        }

        const Stat router_t1_us = time_gpu(warmup, iters, stream, [&] {
            router_launch_fused(gpu.layers[0].router, d_x, 1, rss, nullptr, nullptr, stream);
            shared_expert_fused_launch(gpu.layers[0].shared, d_x, rss, dense, 1, stream);
        });
        const Stat router_t8_us = time_gpu(warmup, iters, stream, [&] {
            router_launch_fused(gpu.layers[0].router, d_x, 8, rss, nullptr, nullptr, stream);
            shared_expert_fused_launch(gpu.layers[0].shared, d_x, rss, dense, 8, stream);
        });

        const Stat lm_t1_us = time_gpu(warmup, iters, stream, [&] {
            lm_head_forward_launch(gpu.lm_head, d_x, 1, lhc, stream);
        });
        const Stat lm_t8_us = time_gpu(warmup, iters, stream, [&] {
            lm_head_forward_launch(gpu.lm_head, d_x, 8, lhc, stream);
        });
        const Stat lm_arg_t1_us = time_gpu(warmup, iters, stream, [&] {
            lm_head_argmax_launch(lhc.logits, 1, V, lhc.argmax, stream);
        });
        const Stat lm_arg_t8_us = time_gpu(warmup, iters, stream, [&] {
            lm_head_argmax_launch(lhc.logits, 8, V, lhc.argmax, stream);
        });

        // Dense projection micro-timings (representative Q8 + F16 shapes).
        std::vector<DenseEntry> dense_times;
        auto add_q8 = [&](const std::string& name, const Q8MatrixGpu& W) {
            DenseEntry e;
            e.name = name;
            e.bytes = double(W.O) * W.I + double(W.O) * (W.I / 32) * 2.0;
            if (W.wres) e.bytes += double(W.O) * (W.I / 2) + double(W.O) * (W.I / 32) * 2.0;
            e.t1 = time_gpu(warmup, iters, stream, [&] {
                q8_linear_launch(W, d_x, 1, d_proj, dense, stream);
            });
            e.t8 = time_gpu(warmup, iters, stream, [&] {
                q8_linear_launch(W, d_x, 8, d_proj, dense, stream);
            });
            dense_times.push_back(e);
        };
        auto add_f16 = [&](const std::string& name, const uint16_t* W, int O, int I) {
            DenseEntry e;
            e.name = name;
            e.bytes = double(O) * I * 2.0;
            e.t1 = time_gpu(warmup, iters, stream, [&] {
                f16_linear_launch(W, O, I, d_x, 1, d_proj, stream);
            });
            e.t8 = time_gpu(warmup, iters, stream, [&] {
                f16_linear_launch(W, O, I, d_x, 8, d_proj, stream);
            });
            dense_times.push_back(e);
        };
        add_q8("qkv_8192x2048", gpu.layers[0].gdn.qkv);
        add_q8("z_4096x2048", gpu.layers[0].gdn.z);
        add_q8("out_2048x4096", gpu.layers[0].gdn.out);
        add_q8("shared_gate_q8_512x2048", gpu.layers[0].shared.gate);
        add_q8("shared_down_q8_2048x512", gpu.layers[0].shared.down);
        add_q8("q_proj_8192x2048", gpu.layers[3].qsa.q);
        {
            // P5B-3B-1 fused qkvz GEMM timing (quantize x + one [12288,2048] GEMM).
            DenseEntry e;
            e.name = "qkvz_12288x2048";
            e.bytes = double(Qwen4Config::kGdnConvDim + Qwen4Config::kGdnValueDim) *
                          Qwen4Config::kHidden +
                      double(Qwen4Config::kGdnConvDim + Qwen4Config::kGdnValueDim) *
                          (Qwen4Config::kHidden / 32) * 2.0;
            e.t1 = time_gpu(warmup, iters, stream, [&] {
                q8_quantize_launch(d_x, 1, Qwen4Config::kHidden, dense, stream);
                q8_gemm_packed_qkvz_launch(gpu.layers[0].gdn.qkvz, Qwen4Config::kGdnConvDim,
                                           Qwen4Config::kGdnValueDim, gctx.qkv, gctx.z, 1,
                                           dense, stream);
            });
            e.t8 = time_gpu(warmup, iters, stream, [&] {
                q8_quantize_launch(d_x, 8, Qwen4Config::kHidden, dense, stream);
                q8_gemm_packed_qkvz_launch(gpu.layers[0].gdn.qkvz, Qwen4Config::kGdnConvDim,
                                           Qwen4Config::kGdnValueDim, gctx.qkv, gctx.z, 8,
                                           dense, stream);
            });
            dense_times.push_back(e);
        }
        add_f16("index_qk_f16_640x2048", gpu.layers[3].qsa.index_qk, 640, 2048);
        add_f16("router_f16_256x2048", gpu.layers[0].router, 256, 2048);
        for (const auto& e : dense_times)
            std::printf("TIME dense %-22s T1=%7.2f us T8=%7.2f us\n", e.name.c_str(), e.t1.mean_us, e.t8.mean_us);
        std::fflush(stdout);

        // =====================================================================
        // Projected 40-layer budget [P]
        // =====================================================================
        // P1b measured MoE (hybrid INT8) and fused HC (per mixer) numbers on this
        // same reference RTX A5000 Laptop host; plan hot fraction is
        // 204/256 (79.7%) vs the calibration hybrid baseline 218/256 (85.2%).
        const double moe_t1_us = 139.4;   // P1b hybrid INT8 T=1, 85% hot
        const double moe_t8_us = 298.1;   // P1b hybrid INT8 T=8, 85% hot
        const double hc_t1_us = 35.41;    // P1b fused HC per mixer T=1
        const double hc_t8_us = 44.4;     // P1b fused HC per mixer T=8
        auto find_qsa = [&](const std::string& nm) -> const QsaTiming& {
            for (const auto& q : qsa_timings)
                if (q.name == nm) return q;
            throw std::runtime_error("missing qsa timing " + nm);
        };
        const QsaTiming& qctx256 = find_qsa("ctx256");
        const QsaTiming& qctx4096 = find_qsa("ctx4096");
        const QsaTiming& qctx8192 = find_qsa("ctx8192");
        const double ple_t1_ms = ple_cpu_t1.mean_us / 1000.0;
        const double ple_t8_ms = ple_cpu_t8.mean_us / 1000.0;
        auto budget = [&](const QsaTiming& qt, bool ple_overlap_l0) {
            const double t1 = (30.0 * gdn_t1_us.mean_us + 10.0 * qt.T1.mean_us + 40.0 * router_t1_us.mean_us +
                               40.0 * moe_t1_us + 81.0 * hc_t1_us + lm_t1_us.mean_us) / 1000.0 +
                              emb_cpu.mean_us / 1000.0 +
                              (ple_overlap_l0 ? std::max(0.0, ple_t1_ms - (gdn_t1_us.mean_us + moe_t1_us + 3.0 * hc_t1_us) / 1000.0)
                                              : ple_t1_ms);
            const double t8 = (30.0 * gdn_t8_us.mean_us + 10.0 * qt.T8.mean_us + 40.0 * router_t8_us.mean_us +
                               40.0 * moe_t8_us + 81.0 * hc_t8_us + lm_t8_us.mean_us) / 1000.0 +
                              (ple_overlap_l0 ? std::max(0.0, ple_t8_ms - (gdn_t8_us.mean_us + moe_t8_us + 3.0 * hc_t8_us) / 1000.0)
                                              : ple_t8_ms);
            return std::pair<double, double>(t1, t8);
        };
        const auto b256 = budget(qctx256, false);
        const auto b4096 = budget(qctx4096, false);
        const auto b8192 = budget(qctx8192, false);
        const auto b4096_ov = budget(qctx4096, true);
        std::printf("PROJ [P] 40-layer T=1/T=8 ms: ctx256 %.2f/%.2f (T1 %.1f tok/s) | ctx4096 %.2f/%.2f (T1 %.1f tok/s) | ctx8192 %.2f/%.2f (T1 %.1f tok/s)\n",
                    b256.first, b256.second, 1000.0 / b256.first,
                    b4096.first, b4096.second, 1000.0 / b4096.first,
                    b8192.first, b8192.second, 1000.0 / b8192.first);
        std::printf("PROJ [P] ctx4096 with PLE overlapped on layer0: T1 %.2f ms (%.1f tok/s), T8 %.2f ms\n",
                    b4096_ov.first, 1000.0 / b4096_ov.first, b4096_ov.second);
        std::fflush(stdout);

        // =====================================================================
        // JSON output
        // =====================================================================
        std::filesystem::path jp(json_path);
        if (jp.has_parent_path()) std::filesystem::create_directories(jp.parent_path());
        std::ostringstream o;
        char host[256] = {0};
        gethostname(host, sizeof(host) - 1);
        o << "{\n";
        o << "  \"engine\": \"CitrusMaxima\",\n";
        o << "  \"milestone\": \"P2a-Part3\",\n";
        o << "  \"environment\": {\n";
        o << "    \"hostname\": \"" << host << "\",\n";
        o << "    \"cpu_model\": \"" << cpu_model_name() << "\",\n";
        o << "    \"cpu_no_turbo\": " << read_int_file("/sys/devices/system/cpu/intel_pstate/no_turbo") << ",\n";
        o << "    \"cpu_governor\": \"" << read_first_line("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor") << "\",\n";
        o << "    \"gpu_name\": \"" << prop.name << "\",\n";
        o << "    \"gpu_sm\": \"sm_" << prop.major << prop.minor << "\",\n";
        o << "    \"gpu_sms\": " << prop.multiProcessorCount << ",\n";
        o << "    \"cuda_driver_version\": " << drv_ver << ",\n";
        o << "    \"cuda_runtime_version\": " << rt_ver << ",\n";
        o << "    \"nthreads\": " << nthreads << ", \"iters\": " << iters << ", \"warmup\": " << warmup << "\n";
        o << "  },\n";
        o << "  \"gate_pass\": " << (gate_ok ? "true" : "false") << ",\n";
        o << "  \"load\": {\n";
        o << "    \"model_dir\": \"" << model_dir << "\",\n";
        o << "    \"schema_s\": " << jnum(schema_s) << ",\n";
        o << "    \"wall_s\": " << jnum(load_wall_s) << ",\n";
        o << "    \"stats\": {\"plan_s\":" << jnum(lstats.plan_s)
          << ",\"alloc_s\":" << jnum(lstats.alloc_s)
          << ",\"dense_pack_s\":" << jnum(lstats.dense_pack_s)
          << ",\"dense_upload_s\":" << jnum(lstats.dense_upload_s)
          << ",\"lm_upload_s\":" << jnum(lstats.lm_upload_s)
          << ",\"hot_upload_s\":" << jnum(lstats.hot_upload_s)
          << ",\"cold_alloc_s\":" << jnum(lstats.cold_alloc_s)
          << ",\"cold_pack_s\":" << jnum(lstats.cold_pack_s)
          << ",\"total_s\":" << jnum(lstats.total_s) << "},\n";
        o << "    \"total_tensors\": " << model.total_tensors << ", \"n_gdn\": " << model.n_gdn
          << ", \"n_qsa\": " << model.n_qsa
          << ", \"dense_K\": " << model.dense_bits
          << ", \"embed_bf16\": " << ((model.embed.weight_bf16 != nullptr) ? "true" : "false")
          << ", \"lm_head_K\": " << model.lm_head.bits << ",\n";
        o << "    \"mem_free_before\": " << (unsigned long long)free_before
          << ", \"mem_total\": " << (unsigned long long)total_mem
          << ", \"mem_free_after_load\": " << (unsigned long long)free_after_load
          << ", \"mem_free_after_ctx\": " << (unsigned long long)free_after_ctx << ",\n";
        o << "    \"arenas_alloc_bytes\": " << (unsigned long long)arenas_alloc << ",\n";
        o << "    \"vram_mib\": {\"dense_total\":" << jnum(double(plan.dense_total_bytes) / 1048576.0)
          << ",\"dense_gdn\":" << jnum(double(plan.dense_gdn_bytes) / 1048576.0)
          << ",\"dense_qsa\":" << jnum(double(plan.dense_qsa_bytes) / 1048576.0)
          << ",\"dense_shared\":" << jnum(double(plan.dense_shared_bytes) / 1048576.0)
          << ",\"dense_hc\":" << jnum(double(plan.dense_hc_bytes) / 1048576.0)
          << ",\"dense_router\":" << jnum(double(plan.dense_router_bytes) / 1048576.0)
          << ",\"dense_ple\":" << jnum(double(plan.dense_ple_bytes) / 1048576.0)
          << ",\"lm_head\":" << jnum(double(plan.lm_head_bytes) / 1048576.0)
          << ",\"kv_cache\":" << jnum(double(plan.kv_cache_bytes) / 1048576.0)
          << ",\"gdn_state\":" << jnum(double(plan.gdn_state_bytes) / 1048576.0)
          << ",\"hot_experts\":" << jnum(double(plan.hot_experts_bytes) / 1048576.0)
          << ",\"workspace_planned\":" << jnum(double(plan.workspace_bytes) / 1048576.0)
          << ",\"reserve_planned\":" << jnum(double(plan.reserve_bytes) / 1048576.0)
          << ",\"designed_total\":" << jnum(double(plan.designed_vram_bytes) / 1048576.0)
          << ",\"usable\":" << jnum(double(plan.usable_vram_bytes) / 1048576.0)
          << ",\"headroom\":" << jnum(double(plan.headroom_bytes) / 1048576.0)
          << ",\"ctx_tokens\":" << plan.ctx_tokens
          << ",\"hot_per_layer\":" << plan.hot_per_layer
          << ",\"cold_per_layer\":" << plan.cold_per_layer
          << ",\"hot_total\":" << plan.hot_experts_total
          << ",\"cold_total\":" << plan.cold_experts_total
          << ",\"hot_pct\":" << jnum(100.0 * double(plan.hot_per_layer) / 256.0)
          << ",\"expert_bytes\":" << plan.expert_bytes
          << ",\"cold_int8_expert_bytes\":" << plan.cold_int8_expert_bytes << "},\n";
        o << "    \"host_ram\": {\"cold_int8_bytes\":" << (unsigned long long)gpu.cold_bytes
          << ",\"cold_pinned\":" << (gpu.cold_pinned ? "true" : "false")
          << ",\"ngram_mmap_bytes\":" << (unsigned long long)plan.host_ngram_mmap_bytes
          << ",\"embed_mmap_bytes\":" << (unsigned long long)plan.host_embed_mmap_bytes
          << ",\"ple_weights_mmap_bytes\":" << (unsigned long long)ple_weights_mmap_bytes
          << ",\"model_shards_file_bytes\":" << (unsigned long long)model_shards_bytes
          << ",\"ngram_file_bytes\":" << (unsigned long long)ngram_file_bytes
          << ",\"rss_after_schema_kb\":" << mem_after_schema.rss_kb
          << ",\"hwm_after_schema_kb\":" << mem_after_schema.hwm_kb
          << ",\"rss_after_load_kb\":" << mem_after_load.rss_kb
          << ",\"hwm_after_load_kb\":" << mem_after_load.hwm_kb
          << ",\"rss_before_schema_kb\":" << mem_before_schema.rss_kb << "}\n";
        o << "  },\n";

        o << "  \"units\": {\n";
        o << "    \"embed_tokens\": {\"tokens\": [";
        for (size_t i = 0; i < embed_tokens.size(); ++i) o << (i ? "," : "") << embed_tokens[i];
        o << "], \"parity\": " << jpar(emb_par) << ", \"det_2x\": " << (emb_det ? "true" : "false")
          << ", \"cpu_us\":" << jstat(emb_cpu) << "},\n";
        o << "    \"ple\": {\"T8\": {\"parity\":" << jpar(ple_par) << ",\"delta_parity\":" << jpar(ple_delta_par)
          << ",\"det_2x\":" << (ple_det ? "true" : "false")
          << ",\"first_call_ms\":" << jnum(ple_first_call_ms) << "},"
          << "\"T1_cont\": {\"parity\":" << jpar(ple_t1_par) << ",\"det_2x\":" << (ple_t1_det ? "true" : "false") << "},"
          << "\"cpu_warm_T1_us\":" << jstat(ple_cpu_t1) << ",\"cpu_warm_T8_us\":" << jstat(ple_cpu_t8) << "},\n";
        o << "    \"gdn_layer0\": {\"T1\": {\"parity\":" << jpar(gdn_par_t1)
          << ",\"det_2x\":" << (gdn_det_t1 ? "true" : "false")
          << ",\"state_rec_parity\":" << jpar(gdn_state_rec_t1)
          << ",\"state_conv_parity\":" << jpar(gdn_state_conv_t1) << "},"
          << "\"T8\": {\"parity\":" << jpar(gdn_par_t8)
          << ",\"det_2x\":" << (gdn_det_t8 ? "true" : "false")
          << ",\"state_rec_parity\":" << jpar(gdn_state_rec_t8)
          << ",\"state_conv_parity\":" << jpar(gdn_state_conv_t8) << "},"
          << "\"T4T4\": {\"parity\":" << jpar(gdn_par_44) << ",\"det_2x\":" << (gdn_det_44 ? "true" : "false") << "}},\n";
        o << "    \"qsa_layer3\": {\n";
        for (size_t i = 0; i < qsa_cases.size(); ++i) {
            const auto& q = qsa_cases[i];
            o << "      \"" << q.name << "\": {\"pos0\":" << q.pos0 << ",\"T\":" << q.T
              << ",\"parity\":" << jpar(q.par) << ",\"det_2x\":" << (q.det ? "true" : "false")
              << ",\"kept_ok\":" << (q.kept_ok ? "true" : "false")
              << ",\"sel_self_ok\":" << (q.sel_self_ok ? "true" : "false")
              << ",\"kept_min\":" << q.kept_min << ",\"kept_max\":" << q.kept_max
              << ",\"qidx_parity\":" << jpar(q.qidx_par)
              << ",\"has_indexer\":" << (q.has_indexer ? "true" : "false")
              << ",\"idx_pools\":" << q.idx_pools
              << ",\"idx_score_parity\":" << jpar(q.idx_par) << "}"
              << (i + 1 < qsa_cases.size() ? "," : "") << "\n";
        }
        o << "    },\n";
        o << "    \"qsa_layer3_tree_t8_commit\": {\"cells\":" << qtree.cells
          << ",\"bytes\":" << qtree.bytes
          << ",\"commit_exact\":" << (qtree.commit_exact ? "true" : "false")
          << ",\"commit_det\":" << (qtree.commit_det ? "true" : "false")
          << ",\"pooled_nonzero\":" << (qtree.pooled_nonzero ? "true" : "false")
          << ",\"out_bitexact\":" << (qtree.out_bitexact ? "true" : "false")
          << ",\"out_parity\":" << jpar(qtree.out_par) << "},\n";
        o << "    \"router_shared_layer0\": {\n";
        for (size_t i = 0; i < router_res.size(); ++i) {
            const auto& r = router_res[i];
            o << "      \"T" << r.T << "\": {\"shared_parity\":" << jpar(r.par_shared)
              << ",\"weights_parity\":" << jpar(r.par_weights)
              << ",\"ids_matches\":" << r.ids_matches << ",\"ids_total\":" << r.ids_total
              << ",\"det_2x\":" << (r.det ? "true" : "false") << "}"
              << (i + 1 < router_res.size() ? "," : "") << "\n";
        }
        o << "    },\n";
        o << "    \"lm_head\": {\"T1\": {\"parity\":" << jpar(lm_par_t1)
          << ",\"det_2x\":" << (lm_det_t1 ? "true" : "false") << ",\"argmax\":" << am1a
          << ",\"argmax_ref\":" << am1_ref << "},"
          << "\"T8\": {\"parity\":" << jpar(lm_par_t8)
          << ",\"det_2x\":" << (lm_det_t8 ? "true" : "false") << ",\"argmax_matches\":" << am8_match
          << ",\"argmax_ref_s\":" << jnum(lm_ref_s) << "}}\n";
        o << "  },\n";

        o << "  \"timing_us\": {\n";
        o << "    \"gdn_layer0\": {\"T1\":" << jstat(gdn_t1_us) << ",\"T8\":" << jstat(gdn_t8_us) << "},\n";
        o << "    \"qsa_layer3\": {";
        for (size_t i = 0; i < qsa_timings.size(); ++i) {
            o << "\"" << qsa_timings[i].name << "\": {\"T1\":" << jstat(qsa_timings[i].T1)
              << ",\"T8\":" << jstat(qsa_timings[i].T8) << "}"
              << (i + 1 < qsa_timings.size() ? "," : "");
        }
        o << "},\n";
        o << "    \"router_shared_layer0\": {\"T1\":" << jstat(router_t1_us) << ",\"T8\":" << jstat(router_t8_us) << "},\n";
        o << "    \"lm_head\": {\"T1\":" << jstat(lm_t1_us) << ",\"T8\":" << jstat(lm_t8_us)
          << ",\"argmax_T1\":" << jstat(lm_arg_t1_us) << ",\"argmax_T8\":" << jstat(lm_arg_t8_us) << "},\n";
        o << "    \"dense\": {\n";
        for (size_t i = 0; i < dense_times.size(); ++i) {
            const auto& e = dense_times[i];
            o << "      \"" << e.name << "\": {\"T1\":" << jstat(e.t1) << ",\"T8\":" << jstat(e.t8)
              << ",\"bytes\":" << jnum(e.bytes)
              << ",\"gbs_T1\":" << jnum(e.bytes / (e.t1.mean_us * 1e-6) / 1e9)
              << ",\"gbs_T8\":" << jnum(e.bytes / (e.t8.mean_us * 1e-6) / 1e9) << "}"
              << (i + 1 < dense_times.size() ? "," : "") << "\n";
        }
        o << "    },\n";
        o << "    \"ple_cpu\": {\"T1\":" << jstat(ple_cpu_t1) << ",\"T8\":" << jstat(ple_cpu_t8) << "}\n";
        o << "  },\n";

        o << "  \"projection\": {\n";
        o << "    \"inputs_measured\": {\"gdn_T1_us\":" << jnum(gdn_t1_us.mean_us)
          << ",\"gdn_T8_us\":" << jnum(gdn_t8_us.mean_us)
          << ",\"qsa_ctx256_T1_us\":" << jnum(qctx256.T1.mean_us)
          << ",\"qsa_ctx256_T8_us\":" << jnum(qctx256.T8.mean_us)
          << ",\"qsa_ctx4096_T1_us\":" << jnum(qctx4096.T1.mean_us)
          << ",\"qsa_ctx4096_T8_us\":" << jnum(qctx4096.T8.mean_us)
          << ",\"qsa_ctx8192_T1_us\":" << jnum(qctx8192.T1.mean_us)
          << ",\"qsa_ctx8192_T8_us\":" << jnum(qctx8192.T8.mean_us)
          << ",\"router_shared_T1_us\":" << jnum(router_t1_us.mean_us)
          << ",\"router_shared_T8_us\":" << jnum(router_t8_us.mean_us)
          << ",\"lm_head_T1_us\":" << jnum(lm_t1_us.mean_us)
          << ",\"lm_head_T8_us\":" << jnum(lm_t8_us.mean_us)
          << ",\"ple_cpu_T1_us\":" << jnum(ple_cpu_t1.mean_us)
          << ",\"ple_cpu_T8_us\":" << jnum(ple_cpu_t8.mean_us)
          << ",\"embed_cpu_us\":" << jnum(emb_cpu.mean_us)
          << ",\"p1b_moe_hybrid_int8_T1_us\":" << jnum(moe_t1_us)
          << ",\"p1b_moe_hybrid_int8_T8_us\":" << jnum(moe_t8_us)
          << ",\"p1b_hc_T1_us\":" << jnum(hc_t1_us)
          << ",\"p1b_hc_T8_us\":" << jnum(hc_t8_us)
          << ",\"plan_hot_pct\":" << jnum(100.0 * double(plan.hot_per_layer) / 256.0) << "},\n";
        o << "    \"budget_ms\": {\n";
        auto emit_b = [&](const char* name, const std::pair<double, double>& b, bool comma) {
            o << "      \"" << name << "\":{\"T1_ms\":" << jnum(b.first) << ",\"T8_ms\":" << jnum(b.second)
              << ",\"T1_tok_s\":" << jnum(1000.0 / b.first) << "}" << (comma ? "," : "") << "\n";
        };
        emit_b("ctx256_serial_ple", b256, true);
        emit_b("ctx4096_serial_ple", b4096, true);
        emit_b("ctx8192_serial_ple", b8192, true);
        emit_b("ctx4096_ple_overlap_l0", b4096_ov, false);
        o << "    },\n";
        o << "    \"reference_baseline\": {\"plain_T1_tok_s\": 90.8, \"plain_T1_ms\": 11.01, "
             "\"spec_round_ms_lo\": 23.9, \"spec_round_ms_hi\": 28.6},\n";
        o << "    \"caveats\": [\"MoE and HC per-layer timings are P1b measurements (hybrid INT8 85.2% hot; fused HC 35.41/44.4 us per mixer)\", "
             "\"plan hot fraction is reported above; P1b MoE numbers not adjusted for cold-fraction delta\", "
             "\"PLE CPU timing is warm-page-cache post-warmup\", "
             "\"T=8 budget is a full 8-token round (ms/round), not tok/s\"]\n";
        o << "  }\n";
        o << "}\n";

        std::ofstream out(json_path);
        if (!out) throw std::runtime_error("cannot write " + json_path);
        out << o.str();
        out.close();
        std::printf("JSON written: %s\n", json_path.c_str());
        std::printf("P2A_UNIT_GATE: %s\n", gate_ok ? "PASS" : "FAIL");

        // cleanup contexts
        lm_head_context_free(lhc);
        router_shared_scratch_free(rss);
        gdn_context_free(gctx);
        qsa_context_free(qctx);
        qsa_context_free(q4ctx);
        dense_scratch_free(dense);
        cudaFree(d_x);
        cudaFree(d_y);
        cudaFree(d_proj);
        free_qwen4_gpu(gpu);
        return gate_ok ? 0 : 2;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "P2a fatal: %s\n", ex.what());
        return 1;
    }
}
