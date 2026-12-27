// Phase 7A: GGUF v3 loader + GSQ-RCO Q3_K dequantizer / parity / VRAM test.
//
// Verifies:
//  1. Every GGML dequantizer present in GSQ-RCO Q3_K (Q8_0, Q6_K, Q5_K,
//     Q4_K, Q3_K, Q2_K, Q2_0/42, plus F32/F16/BF16) on real tensors: finite,
//     exact tensor/row byte strides, independent scalar reference formula, and
//     EXL3 4.17bpw correlation for the routed-expert matrices.
//  2. Loaded GGUF Qwen4Gpu outputs on Layer 0 GDN, Layer 3 QSA, Layer 0 HC,
//     Layer 0 Router+Shared, Layer 1 PLE and embed_tokens match EXL3 4.17bpw
//     (cos > 0.999 on real tokens).
//  3. Live VRAM plan + GPU load on GSQ-RCO Q3_K at ctx = 8192, 65536, 131072
//     and 262144 (256K) with hot_cap = 256/256.
// Writes JSON (--json path) and prints log lines for tee.

#include "format/qwen4_model.h"
#include "format/gguf_loader.h"
#include "kernels/cuda/dense_ops.h"
#include "kernels/cuda/gdn.h"
#include "kernels/cuda/qsa.h"
#include "kernels/cuda/hc_norm.h"
#include "kernels/cuda/moe_exl3.h"
#include "kernels/cuda/moe_gguf.h"
#include "kernels/cuda/moe_gguf_layout.h"
#include "kernels/cpu/ple_engram.h"
#include "kernels/cpu/cold_expert_avx512.h"
#include "reference/exl3_ref.h"
#include "common/half.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace q4;

namespace {

#define G_CUDA_TRY(expr)                                                                   \
    do {                                                                                   \
        cudaError_t e__ = (expr);                                                          \
        if (e__ != cudaSuccess)                                                            \
            throw std::runtime_error(std::string(#expr " failed: ") +                      \
                                     cudaGetErrorString(e__));                             \
    } while (0)

struct Parity {
    double rel_l2 = 0.0;
    double max_abs = 0.0;
    double cos = 0.0;
};

Parity compare_f32(const float* a, const float* b, size_t n) {
    Parity p;
    double da = 0, db = 0, dot = 0, dmax = 0;
    for (size_t i = 0; i < n; ++i) {
        const double x = a[i], y = b[i];
        da += x * x;
        db += y * y;
        dot += x * y;
        const double d = std::fabs(x - y);
        if (d > dmax) dmax = d;
        p.rel_l2 += d * d;
    }
    p.rel_l2 = std::sqrt(p.rel_l2) / (std::sqrt(db) + 1e-30);
    p.max_abs = dmax;
    p.cos = dot / (std::sqrt(da * db) + 1e-30);
    return p;
}

struct MemInfo {
    long rss_kb = -1, hwm_kb = -1;
};

MemInfo read_mem_info() {
    MemInfo m;
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmRSS:", 0) == 0) m.rss_kb = std::atol(line.c_str() + 6);
        if (line.rfind("VmHWM:", 0) == 0) m.hwm_kb = std::atol(line.c_str() + 6);
    }
    return m;
}

int read_int_file(const char* path) {
    std::ifstream f(path);
    int v = -1;
    if (f) f >> v;
    return v;
}

std::string cpu_model() {
    std::ifstream f("/proc/cpuinfo");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("model name", 0) == 0) {
            const size_t c = line.find(':');
            if (c != std::string::npos) {
                size_t s = c + 1;
                while (s < line.size() && line[s] == ' ') ++s;
                return line.substr(s);
            }
        }
    }
    return "unknown";
}

std::vector<int> load_tokens_u32(const std::string& path, int n) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    std::vector<uint32_t> buf(static_cast<size_t>(n));
    f.read(reinterpret_cast<char*>(buf.data()), std::streamsize(buf.size() * 4));
    if (size_t(f.gcount()) != buf.size() * 4) return {};
    std::vector<int> out(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) out[i] = int(buf[size_t(i)]);
    return out;
}

inline uint16_t rd16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}
inline uint32_t rd32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
inline float rd_f32(const uint8_t* p) {
    float v;
    std::memcpy(&v, p, 4);
    return v;
}

// Independent scalar reference dequantizer (double accumulation, direct
// element-index addressing) used to cross-check gguf_dequant_row().
void ref_dequant_row(uint32_t type, const uint8_t* src, int64_t n, double* out) {
    switch (type) {
        case q4::GGUF_TYPE_F32:
            for (int64_t i = 0; i < n; ++i) out[i] = double(rd_f32(src + 4 * i));
            return;
        case q4::GGUF_TYPE_F16:
            for (int64_t i = 0; i < n; ++i) out[i] = double(q4::half_to_float(rd16(src + 2 * i)));
            return;
        case q4::GGUF_TYPE_BF16:
            for (int64_t i = 0; i < n; ++i) {
                const uint32_t u = uint32_t(rd16(src + 2 * i)) << 16;
                float f;
                std::memcpy(&f, &u, 4);
                out[i] = double(f);
            }
            return;
        case q4::GGUF_TYPE_Q8_0: {
            for (int64_t i = 0; i < n; ++i) {
                const uint8_t* blk = src + (i / 32) * 34;
                const double d = double(q4::half_to_float(rd16(blk)));
                const int8_t q = int8_t(blk[2 + (i % 32)]);
                out[i] = d * double(q);
            }
            return;
        }
        case q4::GGUF_TYPE_Q2_0: {
            for (int64_t i = 0; i < n; ++i) {
                const uint8_t* blk = src + (i / 64) * 18;
                const double d = double(q4::half_to_float(rd16(blk)));
                const int64_t k = i % 64;
                const int code = (blk[2 + (k >> 2)] >> (2 * (k & 3))) & 3;
                out[i] = double(code - 1) * d;
            }
            return;
        }
        case q4::GGUF_TYPE_Q2_K: {
            for (int64_t i = 0; i < n; ++i) {
                const uint8_t* blk = src + (i / 256) * 84;
                const double d = double(q4::half_to_float(rd16(blk + 80)));
                const double dmin = double(q4::half_to_float(rd16(blk + 82)));
                const int64_t k = i % 256;
                const int64_t c128 = k / 128;
                const int64_t rem = k % 128;
                const int64_t j = rem / 32;
                const int64_t pos = rem % 32;
                const int sb = int(c128 * 8 + j * 2 + (pos >= 16 ? 1 : 0));
                const uint8_t sc = blk[sb];
                const int qi = int((blk[16 + c128 * 32 + pos] >> (2 * j)) & 3);
                const double dl = d * double(sc & 0xFu);
                const double ml = dmin * double(sc >> 4);
                out[i] = dl * double(qi) - ml;
            }
            return;
        }
        case q4::GGUF_TYPE_Q3_K: {
            for (int64_t i = 0; i < n; ++i) {
                const uint8_t* blk = src + (i / 256) * 110;
                const double dall = double(q4::half_to_float(rd16(blk + 108)));
                int sc16[16];
                for (int j = 0; j < 16; ++j) {
                    const uint8_t nib_src = blk[96 + (j & 7)];
                    const int lo = (j < 8) ? (nib_src & 0xF) : (nib_src >> 4);
                    const uint8_t hi_src = blk[96 + 8 + (j & 3)];
                    const int hi = (hi_src >> (2 * (j / 4))) & 3;
                    sc16[j] = lo | (hi << 4);
                }
                const int64_t k = i % 256;
                const int64_t c128 = k / 128;
                const int64_t rem = k % 128;
                const int64_t j = rem / 32;
                const int64_t pos = rem % 32;
                const int sb = int(c128 * 8 + j * 2 + (pos >= 16 ? 1 : 0));
                const int q2 = (blk[32 + c128 * 32 + pos] >> (2 * j)) & 3;
                const int hbit = 1 << int(c128 * 4 + j);
                const int h = (blk[pos] & hbit) ? 0 : -4;
                out[i] = dall * double(sc16[sb] - 32) * double(q2 + h);
            }
            return;
        }
        case q4::GGUF_TYPE_Q4_K: {
            for (int64_t i = 0; i < n; ++i) {
                const uint8_t* blk = src + (i / 256) * 144;
                const double d = double(q4::half_to_float(rd16(blk + 0)));
                const double dmin = double(q4::half_to_float(rd16(blk + 2)));
                const uint8_t* sb = blk + 4;
                const int64_t k = i % 256;
                const int g = int(k / 64);
                const int rem = int(k % 64);
                const int half = rem / 32;
                const int s = g * 2 + half;
                int sc, m;
                if (s < 4) {
                    sc = sb[s] & 63;
                    m = sb[s + 4] & 63;
                } else {
                    sc = (sb[s + 4] & 0xF) | ((sb[s - 4] >> 6) << 4);
                    m = (sb[s + 4] >> 4) | ((sb[s] >> 6) << 4);
                }
                const uint8_t qb = blk[16 + g * 32 + (rem % 32)];
                const int nib = half ? (qb >> 4) : (qb & 0xF);
                out[i] = d * double(sc) * double(nib) - dmin * double(m);
            }
            return;
        }
        case q4::GGUF_TYPE_Q5_K: {
            for (int64_t i = 0; i < n; ++i) {
                const uint8_t* blk = src + (i / 256) * 176;
                const double d = double(q4::half_to_float(rd16(blk + 0)));
                const double dmin = double(q4::half_to_float(rd16(blk + 2)));
                const uint8_t* sb = blk + 4;
                const int64_t k = i % 256;
                const int g = int(k / 64);
                const int rem = int(k % 64);
                const int half = rem / 32;
                const int s = g * 2 + half;
                int sc, m;
                if (s < 4) {
                    sc = sb[s] & 63;
                    m = sb[s + 4] & 63;
                } else {
                    sc = (sb[s + 4] & 0xF) | ((sb[s - 4] >> 6) << 4);
                    m = (sb[s + 4] >> 4) | ((sb[s] >> 6) << 4);
                }
                const uint8_t qb = blk[48 + g * 32 + (rem % 32)];
                const int nib = half ? (qb >> 4) : (qb & 0xF);
                const uint8_t hb = blk[16 + (rem % 32)];
                const int hi = (hb >> s) & 1;
                out[i] = d * double(sc) * double(nib + 16 * hi) - dmin * double(m);
            }
            return;
        }
        case q4::GGUF_TYPE_Q6_K: {
            for (int64_t i = 0; i < n; ++i) {
                const uint8_t* blk = src + (i / 256) * 210;
                const double d = double(q4::half_to_float(rd16(blk + 208)));
                const int64_t k = i % 256;
                const int64_t c128 = k / 128;
                const int64_t rem = k % 128;
                const int l = int(rem % 32);
                const int q = int(rem / 32);
                const uint8_t* ql = blk + c128 * 64;
                const uint8_t* qh = blk + 128 + c128 * 32;
                const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + c128 * 8);
                int v;
                if (q == 0) v = (ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4);
                else if (q == 1) v = (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4);
                else if (q == 2) v = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
                else v = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
                const int sidx = (l >= 16 ? 1 : 0) + 2 * q;
                out[i] = d * double(int(sc[sidx])) * double(v - 32);
            }
            return;
        }
        default:
            throw std::runtime_error("ref_dequant_row: unsupported type");
    }
}

struct TypeCase {
    std::string label;
    uint32_t type;
    std::string tensor_name;
    int64_t expect_ne0;
    int64_t expect_rows_per_expert;  // 0 for 2-D
    int64_t expect_experts;          // 0 for 2-D
    std::vector<int64_t> test_rows;
};

struct TypeResult {
    std::string label;
    uint32_t type;
    std::string tensor;
    uint64_t row_bytes = 0;
    uint64_t nbytes = 0;
    uint64_t rows_total = 0;
    bool stride_ok = false;
    bool finite = false;
    double max_abs_ref_diff = 0.0;
    bool ref_ok = false;
    bool q2_0_exact = false;
    bool nonzero = false;
    double std_val = 0.0;
};

TypeResult run_type_case(const q4::GgufFile& f, const TypeCase& tc) {
    TypeResult r;
    r.label = tc.label;
    r.type = tc.type;
    r.tensor = tc.tensor_name;
    const q4::GgufTensorRef* t = f.find(tc.tensor_name);
    if (!t) throw std::runtime_error("missing tensor " + tc.tensor_name);
    if (t->type != tc.type)
        throw std::runtime_error(tc.tensor_name + ": type mismatch");
    r.row_bytes = t->row_bytes;
    r.nbytes = t->nbytes;
    r.rows_total = t->ne1() * t->ne2();
    const uint64_t want_row = q4::gguf_row_bytes(tc.type, uint64_t(t->ne0()));
    r.stride_ok = (t->ne0() == uint64_t(tc.expect_ne0)) && (t->row_bytes == want_row) &&
                  (t->nbytes == t->row_bytes * r.rows_total);
    if (tc.expect_rows_per_expert > 0) {
        r.stride_ok = r.stride_ok && (int64_t(t->ne1()) == tc.expect_rows_per_expert) &&
                      (int64_t(t->ne2()) == tc.expect_experts) &&
                      (t->expert_bytes == t->row_bytes * uint64_t(tc.expect_rows_per_expert));
    }
    std::vector<float> got(static_cast<size_t>(t->ne0()));
    std::vector<double> ref(static_cast<size_t>(t->ne0()));
    std::vector<int64_t> rows = tc.test_rows;
    rows.push_back(int64_t(r.rows_total) - 1);
    bool all_finite = true;
    bool ref_ok = true;
    bool q20_exact = true;
    double sum = 0, sum2 = 0;
    uint64_t cnt = 0;
    for (int64_t row : rows) {
        if (row < 0 || uint64_t(row) >= r.rows_total)
            throw std::runtime_error("test row out of range");
        const uint8_t* src = t->data + uint64_t(row) * t->row_bytes;
        q4::gguf_dequant_row(t->type, src, int64_t(t->ne0()), got.data());
        ref_dequant_row(t->type, src, int64_t(t->ne0()), ref.data());
        double max_abs_ref = 0.0;
        for (int64_t i = 0; i < int64_t(t->ne0()); ++i) {
            if (!std::isfinite(got[size_t(i)])) all_finite = false;
            const double d = std::fabs(double(got[size_t(i)]) - ref[size_t(i)]);
            if (d > r.max_abs_ref_diff) r.max_abs_ref_diff = d;
            if (std::fabs(ref[size_t(i)]) > max_abs_ref) max_abs_ref = std::fabs(ref[size_t(i)]);
            sum += double(got[size_t(i)]);
            sum2 += double(got[size_t(i)]) * double(got[size_t(i)]);
            ++cnt;
        }
        if (r.max_abs_ref_diff > 1e-5 * std::max(1.0, max_abs_ref)) ref_ok = false;
        if (tc.type == q4::GGUF_TYPE_Q2_0) {
            // Every value must be exactly one of (code-1)*d for the signed fp16 d.
            for (int64_t blk_i = 0; blk_i < int64_t(t->ne0()) / 64; ++blk_i) {
                const double d = double(q4::half_to_float(rd16(src + blk_i * 18)));
                for (int k = 0; k < 64; ++k) {
                    const int code = (src[blk_i * 18 + 2 + (k >> 2)] >> (2 * (k & 3))) & 3;
                    const float want = float(code - 1) * float(d);
                    if (got[size_t(blk_i * 64 + k)] != want) q20_exact = false;
                }
            }
        }
    }
    r.finite = all_finite;
    r.ref_ok = ref_ok;
    r.q2_0_exact = q20_exact;
    const double mean = cnt ? sum / double(cnt) : 0.0;
    const double var = cnt ? sum2 / double(cnt) - mean * mean : 0.0;
    r.std_val = var > 0 ? std::sqrt(var) : 0.0;
    r.nonzero = r.std_val > 1e-8;
    return r;
}

struct CorrResult {
    std::string label;
    double pearson = 0.0;
    double rel_l2 = 0.0;
    double std_gg = 0.0;
    double std_ex = 0.0;
};

CorrResult corr_tensor_expert0(const q4::GgufTensorRef& t, int O, int I, int expert,
                               const std::vector<double>& ex) {
    CorrResult r;
    std::vector<float> row(static_cast<size_t>(I));
    double mom = 0, mnm = 0, mxx = 0, myy = 0, mxy = 0, diff2 = 0, yy = 0;
    const double total = double(O) * double(I);
    const uint8_t* base = t.data + size_t(expert) * size_t(t.expert_bytes);
    for (int o = 0; o < O; ++o) {
        q4::gguf_dequant_row(t.type, base + size_t(o) * size_t(t.row_bytes), I, row.data());
        for (int i = 0; i < I; ++i) {
            const double x = double(row[size_t(i)]);
            const double y = ex[size_t(o) * size_t(I) + size_t(i)];
            mom += x;
            mnm += y;
            mxx += x * x;
            myy += y * y;
            mxy += x * y;
            const double d = x - y;
            diff2 += d * d;
            yy += y * y;
        }
    }
    const double mx = mom / total, my = mnm / total;
    const double cov = mxy / total - mx * my;
    const double vx = mxx / total - mx * mx;
    const double vy = myy / total - my * my;
    r.pearson = cov / (std::sqrt(std::max(0.0, vx) * std::max(0.0, vy)) + 1e-30);
    r.rel_l2 = std::sqrt(diff2) / (std::sqrt(yy) + 1e-30);
    r.std_gg = std::sqrt(std::max(0.0, vx));
    r.std_ex = std::sqrt(std::max(0.0, vy));
    return r;
}

struct Captures {
    std::vector<float> gdn_y;       // [8][2048]
    std::vector<float> qsa_y;       // [8][2048]
    std::vector<float> hca_mixed;   // [8][2048]
    std::vector<float> hca_inj;     // [8][4]
    std::vector<float> hcm_mixed;   // [8][2048]
    std::vector<float> hcm_inj;     // [8][4]
    std::vector<float> sh_gated;    // [8][2048]
    std::vector<float> top_w;       // [8][8]
    std::vector<int32_t> top_ids;   // [8][8]
};

struct ScratchHolder {
    q4::DenseScratch dense;
    q4::RouterSharedScratch rss;
    q4::GdnContext gdn;
    q4::QsaContext qsa;
    q4::GpuHcContext hc;
    bool have_dense = false, have_rss = false, have_gdn = false, have_qsa = false, have_hc = false;
    void free_all() {
        if (have_hc) { q4::hc_gpu_scratch_free(hc); have_hc = false; }
        if (have_qsa) { q4::qsa_context_free(qsa); have_qsa = false; }
        if (have_gdn) { q4::gdn_context_free(gdn); have_gdn = false; }
        if (have_rss) { q4::router_shared_scratch_free(rss); have_rss = false; }
        if (have_dense) { q4::dense_scratch_free(dense); have_dense = false; }
    }
};

void init_scratch(ScratchHolder& s, int ctx_tokens, cudaStream_t stream, std::string& err) {
    if (!q4::dense_scratch_init(s.dense, 16, 4096, stream, err)) throw std::runtime_error(err);
    s.have_dense = true;
    if (!q4::router_shared_scratch_init(s.rss, 16, stream, err)) throw std::runtime_error(err);
    s.have_rss = true;
    if (!q4::gdn_context_init(s.gdn, 16, stream, err)) throw std::runtime_error(err);
    s.have_gdn = true;
    if (!q4::qsa_context_init(s.qsa, 16, ctx_tokens, stream, err)) throw std::runtime_error(err);
    s.have_qsa = true;
    if (!q4::hc_gpu_scratch_init(s.hc, 16, stream, err)) throw std::runtime_error(err);
    s.have_hc = true;
}

void capture_model(q4::Qwen4Gpu& g, ScratchHolder& s, const float* d_x, const float* d_res,
                   float* d_y8, float* d_res_out, cudaStream_t stream, Captures& c) {
    // ---- GDN layer 0 (fresh state) ----
    {
        q4::GdnLayerGpu& D = g.layers[0].gdn;
        G_CUDA_TRY(cudaMemset(D.rec_state, 0, size_t(32) * 128 * 128 * 4));
        G_CUDA_TRY(cudaMemset(D.conv_state, 0, size_t(3) * 8192 * 4));
        q4::gdn_forward_launch(D, d_x, 8, s.gdn, s.dense, d_y8, stream);
        G_CUDA_TRY(cudaStreamSynchronize(stream));
        c.gdn_y.resize(size_t(8) * 2048);
        G_CUDA_TRY(cudaMemcpy(c.gdn_y.data(), d_y8, c.gdn_y.size() * 4, cudaMemcpyDeviceToHost));
    }
    // ---- QSA layer 3 (fresh zeroed pools, pos0=0, T=8) ----
    {
        const VramPlan& plan = g.plan;
        const size_t pt_bytes = size_t(10) * size_t(plan.kv_pages_per_layer) * 4ull;
        G_CUDA_TRY(cudaMemset(g.kv_arena, 0, size_t(plan.kv_cache_bytes) - pt_bytes));
        q4::qsa_forward_launch(g.layers[3].qsa, g.page_table, plan.kv_pages_per_layer, d_x, 8, 0,
                               s.qsa, s.dense, d_y8, stream);
        G_CUDA_TRY(cudaStreamSynchronize(stream));
        c.qsa_y.resize(size_t(8) * 2048);
        G_CUDA_TRY(cudaMemcpy(c.qsa_y.data(), d_y8, c.qsa_y.size() * 4, cudaMemcpyDeviceToHost));
    }
    // ---- HC layer 0: attn + mlp mixers ----
    auto run_hc = [&](const q4::HcGpu& hw, std::vector<float>& mixed_out,
                      std::vector<float>& inj_out) {
        s.hc.down_w = hw.down.w;
        s.hc.down_sc = hw.down.scale;
        s.hc.up_w = hw.up.w;
        s.hc.up_sc = hw.up.scale;
        s.hc.inject_w = hw.inject.w;
        s.hc.inject_sc = hw.inject.scale;
        s.hc.norm = reinterpret_cast<const __half*>(hw.norm);
        q4::hc_gpu_mix_launch(s.hc, d_res, 8, d_y8, stream);
        G_CUDA_TRY(cudaStreamSynchronize(stream));
        mixed_out.resize(size_t(8) * 2048);
        inj_out.resize(size_t(8) * 4);
        G_CUDA_TRY(cudaMemcpy(mixed_out.data(), d_y8, mixed_out.size() * 4,
                              cudaMemcpyDeviceToHost));
        G_CUDA_TRY(cudaMemcpy(inj_out.data(), s.hc.inj, inj_out.size() * 4,
                              cudaMemcpyDeviceToHost));
    };
    run_hc(g.layers[0].hc_attn, c.hca_mixed, c.hca_inj);
    run_hc(g.layers[0].hc_mlp, c.hcm_mixed, c.hcm_inj);
    // ---- Router + shared expert layer 0 ----
    {
        q4::router_launch_fused(g.layers[0].router, d_x, 8, s.rss, nullptr, nullptr, stream);
        q4::shared_expert_fused_launch(g.layers[0].shared, d_x, s.rss, s.dense, 8, stream);
        G_CUDA_TRY(cudaStreamSynchronize(stream));
        c.sh_gated.resize(size_t(8) * 2048);
        c.top_w.resize(size_t(8) * 8);
        c.top_ids.resize(size_t(8) * 8);
        G_CUDA_TRY(cudaMemcpy(c.sh_gated.data(), s.rss.sh_gated, c.sh_gated.size() * 4,
                              cudaMemcpyDeviceToHost));
        G_CUDA_TRY(cudaMemcpy(c.top_w.data(), s.rss.top_weights, c.top_w.size() * 4,
                              cudaMemcpyDeviceToHost));
        G_CUDA_TRY(cudaMemcpy(c.top_ids.data(), s.rss.top_ids, c.top_ids.size() * 4,
                              cudaMemcpyDeviceToHost));
    }
    (void)d_res_out;
}

// ===========================================================================
// Phase 7B-2: CUDA parity helpers (lm_head_q6k / moe_gguf / cold INT8 VNNI)
// ===========================================================================
template <typename Fn>
void p_for(int n, int nthreads, Fn fn) {
    if (n <= 0) return;
    if (nthreads < 1) nthreads = 1;
    if (nthreads > n) nthreads = n;
    std::atomic<int> next{0};
    auto body = [&] {
        for (;;) {
            const int i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= n) return;
            fn(i);
        }
    };
    if (nthreads == 1) {
        body();
        return;
    }
    std::vector<std::thread> th;
    th.reserve(size_t(nthreads));
    for (int t = 0; t < nthreads; ++t) th.emplace_back(body);
    for (auto& x : th) x.join();
}

// Phase 8F: host AVX-512 reference helper (target-tagged; the rest of this
// test TU is baseline AVX2+FMA+F16C).
#pragma GCC push_options
#pragma GCC target("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c")
inline float dot_f32_avx512(const float* __restrict__ a, const float* __restrict__ b, int n) {
    __m512 a0 = _mm512_setzero_ps();
    __m512 a1 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), a0);
        a1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), a1);
    }
    for (; i + 16 <= n; i += 16)
        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), a0);
    float s = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
    for (; i < n; ++i) s = std::fmaf(a[i], b[i], s);
    return s;
}
#pragma GCC pop_options

inline bool ref_key_better(float va, int32_t ia, float vb, int32_t ib) {
    if (va != vb) return va > vb;
    if (ia < 0) return false;
    if (ib < 0) return true;
    return ia < ib;
}

struct LmRef {
    int T = 0, V = 0;
    std::vector<float> logits;  // [T][V]
    std::vector<int32_t> argmax;
};

LmRef lm_head_cpu_ref(const q4::GgufLmHeadHost& m, const float* x, int T, int nthreads) {
    LmRef r;
    r.T = T;
    r.V = m.O;
    r.logits.assign(size_t(T) * size_t(m.O), 0.0f);
    r.argmax.assign(size_t(T), -1);
    const int V = m.O, I = m.I;
    p_for(V, nthreads, [&](int o) {
        // Thread-local row buffer keyed by thread is avoided by using a small
        // stack vector per call; dequant cost is tiny vs the T dot products.
        thread_local std::vector<float> row;
        if (int(row.size()) != I) row.resize(size_t(I));
        q4::gguf_dequant_row(m.ggml_type, m.raw + size_t(o) * size_t(m.row_bytes),
                             int64_t(I), row.data());
        for (int t = 0; t < T; ++t) {
            const float* xt = x + size_t(t) * size_t(I);
            float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            int i = 0;
            for (; i + 4 <= I; i += 4) {
                s0 = std::fmaf(row[size_t(i + 0)], xt[i + 0], s0);
                s1 = std::fmaf(row[size_t(i + 1)], xt[i + 1], s1);
                s2 = std::fmaf(row[size_t(i + 2)], xt[i + 2], s2);
                s3 = std::fmaf(row[size_t(i + 3)], xt[i + 3], s3);
            }
            float s = (s0 + s1) + (s2 + s3);
            for (; i < I; ++i) s = std::fmaf(row[size_t(i)], xt[i], s);
            r.logits[size_t(t) * size_t(V) + size_t(o)] = s;
        }
    });
    for (int t = 0; t < T; ++t) {
        const float* row = r.logits.data() + size_t(t) * size_t(V);
        float bv = -INFINITY;
        int32_t bi = -1;
        for (int o = 0; o < V; ++o) {
            if (ref_key_better(row[o], o, bv, bi)) {
                bv = row[o];
                bi = o;
            }
        }
        r.argmax[size_t(t)] = bi;
    }
    return r;
}

struct Top16Ref {
    std::vector<int32_t> ids;  // [T][16]
    std::vector<float> vals;   // [T][16]
};

Top16Ref topk16_cpu_ref(const std::vector<float>& logits, int T, int V,
                        const std::vector<int32_t>& short_map) {
    Top16Ref r;
    r.ids.assign(size_t(T) * 16, -1);
    r.vals.assign(size_t(T) * 16, -INFINITY);
    const bool use_short = !short_map.empty();
    const int nblocks = V / 128;
    const int scan = use_short ? int(short_map.size()) : nblocks;
    p_for(T, 8, [&](int t) {
        float bv[16];
        int32_t bi[16];
        for (int k = 0; k < 16; ++k) {
            bv[k] = -INFINITY;
            bi[k] = -1;
        }
        auto insert = [&](float v, int32_t id) {
            if (!ref_key_better(v, id, bv[15], bi[15])) return;
            int pos = 15;
            while (pos > 0 && ref_key_better(v, id, bv[pos - 1], bi[pos - 1])) {
                bv[pos] = bv[pos - 1];
                bi[pos] = bi[pos - 1];
                --pos;
            }
            bv[pos] = v;
            bi[pos] = id;
        };
        const float* row = logits.data() + size_t(t) * size_t(V);
        for (int slot = 0; slot < scan; ++slot) {
            const int blk = use_short ? short_map[size_t(slot)] : slot;
            const int base = blk * 128;
            for (int j = 0; j < 128; ++j) {
                const int id = base + j;
                if (id >= V) continue;
                insert(row[id], id);
            }
        }
        for (int k = 0; k < 16; ++k) {
            r.vals[size_t(t) * 16 + k] = bv[k];
            r.ids[size_t(t) * 16 + k] = bi[k];
        }
    });
    return r;
}

struct LayerFloatCache {
    int n_exp = 0;
    std::vector<float> gate;  // [n_exp][512][2048]
    std::vector<float> up;    // [n_exp][512][2048]
    std::vector<float> down;  // [n_exp][2048][512]
};

void build_layer_float_cache(LayerFloatCache& c, uint32_t gt, const uint8_t* graw,
                             uint64_t gstride, uint32_t ut, const uint8_t* uraw,
                             uint64_t ustride, uint32_t dt, const uint8_t* draw,
                             uint64_t dstride, int n_exp, int nthreads = 8) {
    c.n_exp = n_exp;
    c.gate.resize(size_t(n_exp) * 512 * 2048);
    c.up.resize(size_t(n_exp) * 512 * 2048);
    c.down.resize(size_t(n_exp) * 2048 * 512);
    const uint64_t grb = q4::gguf_row_bytes(gt, 2048);
    const uint64_t urb = q4::gguf_row_bytes(ut, 2048);
    const uint64_t drb = q4::gguf_row_bytes(dt, 512);
    p_for(n_exp, nthreads, [&](int e) {
        const uint8_t* gr = graw + size_t(e) * size_t(gstride);
        float* g = c.gate.data() + size_t(e) * 512 * 2048;
        for (int o = 0; o < 512; ++o)
            q4::gguf_dequant_row(gt, gr + uint64_t(o) * grb, 2048, g + size_t(o) * 2048);
        const uint8_t* ur = uraw + size_t(e) * size_t(ustride);
        float* u = c.up.data() + size_t(e) * 512 * 2048;
        for (int o = 0; o < 512; ++o)
            q4::gguf_dequant_row(ut, ur + uint64_t(o) * urb, 2048, u + size_t(o) * 2048);
        const uint8_t* dr = draw + size_t(e) * size_t(dstride);
        float* d = c.down.data() + size_t(e) * 2048 * 512;
        for (int o = 0; o < 2048; ++o)
            q4::gguf_dequant_row(dt, dr + uint64_t(o) * drb, 512, d + size_t(o) * 512);
    });
}

void moe_ref_eval(const LayerFloatCache& c, const float* x, int M, const int32_t* top_ids,
                  const float* top_w, float* out, int nthreads = 8) {
    const int n_routes = M * 8;
    const int ne = c.n_exp;
    std::vector<int> cnt(size_t(ne), 0);
    for (int r = 0; r < n_routes; ++r) ++cnt[size_t(top_ids[r])];
    std::vector<int> off(size_t(ne) + 1, 0);
    for (int e = 0; e < ne; ++e) off[size_t(e) + 1] = off[size_t(e)] + cnt[size_t(e)];
    std::vector<int> cursor(off.begin(), off.end() - 1);
    std::vector<int> by_exp(static_cast<size_t>(n_routes));
    for (int r = 0; r < n_routes; ++r) {
        const int e = top_ids[r];
        by_exp[size_t(cursor[size_t(e)]++)] = r;
    }
    std::vector<float> g_buf(size_t(n_routes) * 512);
    std::vector<float> u_buf(size_t(n_routes) * 512);
    std::vector<float> h_buf(size_t(n_routes) * 512);
    std::vector<float> y_buf(size_t(n_routes) * 2048);
    p_for(ne, nthreads, [&](int e) {
        const int b = off[size_t(e)], en = off[size_t(e) + 1];
        if (b >= en) return;
        const float* gw = c.gate.data() + size_t(e) * 512 * 2048;
        const float* uw = c.up.data() + size_t(e) * 512 * 2048;
        for (int o = 0; o < 512; ++o) {
            const float* gr = gw + size_t(o) * 2048;
            const float* ur = uw + size_t(o) * 2048;
            for (int j = b; j < en; ++j) {
                const int r = by_exp[size_t(j)];
                const int tok = r >> 3;
                const float* xt = x + size_t(tok) * 2048;
                g_buf[size_t(r) * 512 + size_t(o)] = dot_f32_avx512(gr, xt, 2048);
                u_buf[size_t(r) * 512 + size_t(o)] = dot_f32_avx512(ur, xt, 2048);
            }
        }
    });
    p_for(n_routes, nthreads, [&](int r) {
        float* g = g_buf.data() + size_t(r) * 512;
        const float* u = u_buf.data() + size_t(r) * 512;
        float* h = h_buf.data() + size_t(r) * 512;
        for (int i = 0; i < 512; ++i) {
            const float gv = g[i];
            h[i] = (gv / (1.0f + std::exp(-gv))) * u[i];
        }
    });
    p_for(ne, nthreads, [&](int e) {
        const int b = off[size_t(e)], en = off[size_t(e) + 1];
        if (b >= en) return;
        const float* dw = c.down.data() + size_t(e) * 2048 * 512;
        for (int o = 0; o < 2048; ++o) {
            const float* dr = dw + size_t(o) * 512;
            for (int j = b; j < en; ++j) {
                const int r = by_exp[size_t(j)];
                y_buf[size_t(r) * 2048 + size_t(o)] =
                    dot_f32_avx512(dr, h_buf.data() + size_t(r) * 512, 512);
            }
        }
    });
    p_for(M, nthreads, [&](int t) {
        float* o = out + size_t(t) * 2048;
        for (int col = 0; col < 2048; ++col) o[col] = 0.0f;
        for (int k = 0; k < 8; ++k) {
            const int r = t * 8 + k;
            const float w = top_w[r];
            const float* y = y_buf.data() + size_t(r) * 2048;
            for (int col = 0; col < 2048; ++col) o[col] += w * y[col];
        }
    });
}

struct RouteCase {
    int M = 0;
    std::vector<float> x;
    std::vector<int32_t> top_ids;
    std::vector<float> top_w;
    std::vector<int16_t> hot;
    std::vector<int16_t> cold;
};

RouteCase make_route_case(int M, int n_exp_route, uint32_t seed,
                          const std::vector<int16_t>& hot_slot_by_id) {
    RouteCase rc;
    rc.M = M;
    rc.x.resize(size_t(M) * 2048);
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    for (float& v : rc.x) v = nd(rng);
    rc.top_ids.resize(size_t(M) * 8);
    rc.top_w.resize(size_t(M) * 8);
    rc.hot.resize(size_t(M) * 8);
    rc.cold.assign(size_t(M) * 8, int16_t(-1));
    const bool l40 = (n_exp_route == 8);
    for (int t = 0; t < M; ++t) {
        const int start = l40 ? ((t * 3 + 1) & 7) : ((t * 37 + 11) & 255);
        const int step = l40 ? 3 : 17;
        for (int k = 0; k < 8; ++k) {
            const int e = (start + k * step) & (n_exp_route - 1);
            const size_t r = size_t(t) * 8 + size_t(k);
            rc.top_ids[r] = e;
            rc.top_w[r] = float(k + 1) / 36.0f;
            const int16_t hs = hot_slot_by_id[size_t(e)];
            rc.hot[r] = hs;
        }
    }
    return rc;
}

struct MoeTestGpu {
    q4::GpuMoeContext ctx;
    q4::MoePrefillScratch mps;
    uint32_t* pf_proj = nullptr;
    uint32_t* lp_proj = nullptr;
    uint32_t* lp_hilo = nullptr;
    float* pf_yg = nullptr;
    float* pf_yu = nullptr;
    float* pf_part = nullptr;
    float* lp_yg = nullptr;
    float* lp_yu = nullptr;
    float* lp_part = nullptr;
    float* d_x = nullptr;
    float* d_out = nullptr;
    float* d_sh = nullptr;
    float* d_w = nullptr;
    int32_t* d_ids = nullptr;
    int16_t* d_hot = nullptr;
    int16_t* d_cold = nullptr;
    bool ws_inited = false;

    void init(cudaStream_t stream, std::string& err) {
        if (!q4::gpu_moe_workspace_init(ctx, stream, err))
            throw std::runtime_error("gpu_moe_workspace_init: " + err);
        ws_inited = true;
        const int PF_R = 4096;
        G_CUDA_TRY(cudaMalloc(&pf_proj, size_t(PF_R + 1) * 2048 * sizeof(uint32_t)));
        G_CUDA_TRY(cudaMalloc(&pf_yg, size_t(PF_R + 1) * 512 * sizeof(float)));
        G_CUDA_TRY(cudaMalloc(&pf_yu, size_t(PF_R) * 512 * sizeof(float)));
        G_CUDA_TRY(cudaMalloc(&pf_part, size_t(PF_R) * 2048 * sizeof(float)));
        G_CUDA_TRY(cudaMalloc(&lp_proj,
                              size_t(q4::kMoeLargePassRoutes + 1) * 2048 * sizeof(uint32_t)));
        G_CUDA_TRY(cudaMalloc(&lp_yg,
                              size_t(q4::kMoeLargePassRoutes + 1) * 512 * sizeof(float)));
        G_CUDA_TRY(cudaMalloc(&lp_yu,
                              size_t(q4::kMoeLargePassRoutes) * 512 * sizeof(float)));
        G_CUDA_TRY(cudaMalloc(&lp_part,
                              size_t(q4::kMoeLargeMaxRoutes) * q4::kMoeLargeColBlock *
                                  sizeof(float)));
        G_CUDA_TRY(cudaMalloc(&lp_hilo,
                              size_t(q4::kMoeLargeMaxRoutes + 1) * 512 * sizeof(uint32_t)));
        G_CUDA_TRY(cudaMemset(pf_proj, 0, size_t(PF_R + 1) * 2048 * sizeof(uint32_t)));
        G_CUDA_TRY(cudaMemset(lp_proj, 0, size_t(q4::kMoeLargePassRoutes + 1) * 2048 * sizeof(uint32_t)));
        G_CUDA_TRY(cudaMemset(lp_hilo, 0, size_t(q4::kMoeLargeMaxRoutes + 1) * 512 * sizeof(uint32_t)));
        mps = q4::MoePrefillScratch{};
        mps.proj_hilo = pf_proj;
        mps.y_gate = pf_yg;
        mps.y_up = pf_yu;
        mps.partial = pf_part;
        mps.max_routes = PF_R;
        mps.lp_proj_hilo = lp_proj;
        mps.lp_y_gate = lp_yg;
        mps.lp_y_up = lp_yu;
        mps.lp_partial = lp_part;
        mps.lp_hilo_down = lp_hilo;
        mps.lp_max_routes = q4::kMoeLargePassRoutes;
        mps.lp_max_nall = q4::kMoeLargeMaxRoutes;
        mps.lp_col_block = q4::kMoeLargeColBlock;
        q4::gpu_moe_bind_prefill_scratch(ctx, mps);
        const int MAX_M = 1024;
        G_CUDA_TRY(cudaMalloc(&d_x, size_t(MAX_M) * 2048 * sizeof(float)));
        G_CUDA_TRY(cudaMalloc(&d_out, size_t(MAX_M) * 2048 * sizeof(float)));
        G_CUDA_TRY(cudaMalloc(&d_sh, size_t(MAX_M) * 2048 * sizeof(float)));
        G_CUDA_TRY(cudaMemset(d_sh, 0, size_t(MAX_M) * 2048 * sizeof(float)));
        G_CUDA_TRY(cudaMalloc(&d_w, size_t(MAX_M) * 8 * sizeof(float)));
        G_CUDA_TRY(cudaMalloc(&d_ids, size_t(MAX_M) * 8 * sizeof(int32_t)));
        G_CUDA_TRY(cudaMalloc(&d_hot, size_t(MAX_M) * 8 * sizeof(int16_t)));
        G_CUDA_TRY(cudaMalloc(&d_cold, size_t(MAX_M) * 8 * sizeof(int16_t)));
    }

    void free_all() {
        auto cf = [](auto*& p) {
            if (p) {
                cudaFree(p);
                p = nullptr;
            }
        };
        cf(pf_proj); cf(lp_proj); cf(lp_hilo);
        cf(pf_yg); cf(pf_yu); cf(pf_part);
        cf(lp_yg); cf(lp_yu); cf(lp_part);
        cf(d_x); cf(d_out); cf(d_sh); cf(d_w);
        cf(d_ids); cf(d_hot); cf(d_cold);
        if (ws_inited) {
            q4::gpu_moe_workspace_free(ctx);
            ws_inited = false;
        }
    }
};

void run_moe_case_gpu(MoeTestGpu& g, const q4::GgufMoeGpu& W, int layer_sched,
                      const RouteCase& rc, cudaStream_t stream, std::vector<float>& out_host) {
    const int M = rc.M;
    const size_t nr = size_t(M) * 8;
    G_CUDA_TRY(cudaMemcpyAsync(g.d_x, rc.x.data(), rc.x.size() * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    G_CUDA_TRY(cudaMemcpyAsync(g.d_w, rc.top_w.data(), nr * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    G_CUDA_TRY(cudaMemcpyAsync(g.d_ids, rc.top_ids.data(), nr * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
    G_CUDA_TRY(cudaMemcpyAsync(g.d_hot, rc.hot.data(), nr * sizeof(int16_t),
                               cudaMemcpyHostToDevice, stream));
    G_CUDA_TRY(cudaMemcpyAsync(g.d_cold, rc.cold.data(), nr * sizeof(int16_t),
                               cudaMemcpyHostToDevice, stream));
    if (M <= 16) {
        q4::gpu_moe_build_schedule_launch(g.ctx, g.d_w, g.d_hot, g.d_cold, g.d_ids, M,
                                          layer_sched, 0, nullptr, g.d_x,
                                          q4::kColdModeInt8VnniSplit, stream);
        q4::moe_gguf_launch_decode(g.ctx, W, g.d_x, M, stream);
        q4::gpu_moe_combine_launch(q4::gpu_moe_partial_dev(g.ctx), nullptr,
                                   q4::gpu_moe_host_mask_dev(g.ctx), M, g.d_out, stream);
    } else if (M <= 512) {
        q4::gpu_moe_build_schedule_prefill_launch(g.ctx, g.d_w, g.d_hot, g.d_cold,
                                                  g.d_ids, M, layer_sched, 0, nullptr,
                                                  g.d_x, stream);
        q4::moe_gguf_launch_prefill(g.ctx, W, g.d_x, M, stream);
        const q4::GpuMoeColdView cv = q4::gpu_moe_cold_view(g.ctx);
        q4::gpu_moe_combine_add_wait_prefill_launch(
            g.ctx, nullptr, q4::gpu_moe_host_mask_dev(g.ctx), g.d_sh, nullptr,
            cv.n_cold, q4::kColdModeInt8Vnni, M, g.d_out, stream);
    } else {
        q4::gpu_moe_build_schedule_prefill_plan_launch(
            g.ctx, g.d_w, g.d_hot, g.d_cold, g.d_ids, M, layer_sched, 0, nullptr, g.d_x,
            stream);
        for (int pass = 0; pass < q4::kMoePrefillMaxPasses; ++pass) {
            if (pass > 0)
                q4::gpu_moe_build_schedule_prefill_pass_launch(
                    g.ctx, g.d_w, g.d_hot, g.d_cold, g.d_ids, M, pass, stream);
            q4::moe_gguf_launch_prefill_pass(g.ctx, W, g.d_x, M, stream);
        }
        for (int cb = 0; cb < q4::kMoeLargeColBlocks; ++cb) {
            q4::moe_gguf_launch_prefill_down(g.ctx, W, M, cb, stream);
            q4::gpu_moe_combine_large_block_dev(
                g.ctx, nullptr, q4::gpu_moe_host_mask_dev(g.ctx), g.d_sh, M, cb,
                g.d_out, stream);
        }
    }
    G_CUDA_TRY(cudaStreamSynchronize(stream));
    out_host.resize(size_t(M) * 2048);
    G_CUDA_TRY(cudaMemcpy(out_host.data(), g.d_out, out_host.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));
}

// Phase 7B-2c3: mixed hot+cold routing (2 cold + 6 hot per token). Hot slots
// are 0..n_hot-1 (identity), cold slots 0..n_cold-1. Every cold expert is hit
// ~M/8 times so both small M and full M=16 cold batches are exercised.
RouteCase make_mixed_route_case(int M, uint32_t seed, int n_hot, int n_cold) {
    RouteCase rc;
    rc.M = M;
    rc.x.resize(size_t(M) * 2048);
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    for (float& v : rc.x) v = nd(rng);
    rc.top_ids.resize(size_t(M) * 8);
    rc.top_w.resize(size_t(M) * 8);
    rc.hot.assign(size_t(M) * 8, int16_t(-1));
    rc.cold.assign(size_t(M) * 8, int16_t(-1));
    for (int t = 0; t < M; ++t) {
        for (int k = 0; k < 8; ++k) {
            const size_t r = size_t(t) * 8 + size_t(k);
            if (k < 2) {
                const int cs = (t * 7 + k * 5 + int(seed & 15u)) % n_cold;
                rc.top_ids[r] = n_hot + cs;
                rc.cold[r] = int16_t(cs);
                rc.hot[r] = int16_t(-1);
            } else {
                const int e = (t * 37 + (k - 2) * 17 + int(seed % 13u)) % n_hot;
                rc.top_ids[r] = e;
                rc.hot[r] = int16_t(e);
                rc.cold[r] = int16_t(-1);
            }
            rc.top_w[r] = float(k + 1) / 36.0f;
        }
    }
    return rc;
}

// Mixed hot+cold GPU run: prefill (T<=512, kColdModeInt8Vnni) or decode
// (T<=16, kColdModeInt8VnniSplit). `doorbell_dev` / `cold_partial_dev` are the
// mapped-pinned device views of the running CPU cold engine.
void run_moe_mixed_gpu(MoeTestGpu& g, const q4::GgufMoeGpu& W, const RouteCase& rc,
                       bool prefill, const q4::ColdDoorbell* doorbell_dev,
                       const float* cold_partial_dev, int cold_mode, cudaStream_t stream,
                       std::vector<float>& out_host) {
    const int M = rc.M;
    const size_t nr = size_t(M) * 8;
    G_CUDA_TRY(cudaMemcpyAsync(g.d_x, rc.x.data(), rc.x.size() * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    G_CUDA_TRY(cudaMemcpyAsync(g.d_w, rc.top_w.data(), nr * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    G_CUDA_TRY(cudaMemcpyAsync(g.d_ids, rc.top_ids.data(), nr * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
    G_CUDA_TRY(cudaMemcpyAsync(g.d_hot, rc.hot.data(), nr * sizeof(int16_t),
                               cudaMemcpyHostToDevice, stream));
    G_CUDA_TRY(cudaMemcpyAsync(g.d_cold, rc.cold.data(), nr * sizeof(int16_t),
                               cudaMemcpyHostToDevice, stream));
    if (prefill) {
        q4::gpu_moe_build_schedule_prefill_launch(
            g.ctx, g.d_w, g.d_hot, g.d_cold, g.d_ids, M, -1, 0,
            const_cast<q4::ColdDoorbell*>(doorbell_dev), g.d_x, stream, cold_mode);
        q4::moe_gguf_launch_prefill(g.ctx, W, g.d_x, M, stream);
        const q4::GpuMoeColdView cv = q4::gpu_moe_cold_view(g.ctx);
        q4::gpu_moe_combine_add_wait_prefill_launch(
            g.ctx, cold_partial_dev, q4::gpu_moe_host_mask_dev(g.ctx), g.d_sh,
            doorbell_dev, cv.n_cold, cold_mode, M, g.d_out, stream);
    } else {
        q4::gpu_moe_build_schedule_launch(
            g.ctx, g.d_w, g.d_hot, g.d_cold, g.d_ids, M, -1, 0,
            const_cast<q4::ColdDoorbell*>(doorbell_dev), g.d_x, cold_mode, stream);
        q4::moe_gguf_launch_decode(g.ctx, W, g.d_x, M, stream);
        const q4::GpuMoeColdView cv = q4::gpu_moe_cold_view(g.ctx);
        q4::gpu_moe_combine_add_wait_launch(
            q4::gpu_moe_partial_dev(g.ctx), cold_partial_dev,
            q4::gpu_moe_host_mask_dev(g.ctx), g.d_sh, doorbell_dev, cv.n_cold,
            cold_mode, M, g.d_out, stream);
    }
    G_CUDA_TRY(cudaStreamSynchronize(stream));
    out_host.resize(size_t(M) * 2048);
    G_CUDA_TRY(cudaMemcpy(out_host.data(), g.d_out, out_host.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));
}

struct MoeCaseRes {
    int layer = 0;
    std::string label;
    std::string qtypes;
    int M = 0;
    std::string path;
    Parity par;
    bool det = false;
};

struct ColdRes {
    int layer = 0;
    int expert = 0;
    std::string qtypes;
    std::string mode;
    Parity par;
    bool det = false;
};

void dequant_expert_f32(uint32_t gt, const uint8_t* graw, uint32_t ut, const uint8_t* uraw,
                        uint32_t dt, const uint8_t* draw, int O, int I, int OD,
                        std::vector<float>& g, std::vector<float>& u,
                        std::vector<float>& d) {
    // gate/up are [O=512 rows][I=2048 cols]; down is [OD=2048 rows][O=512 cols]
    // (its input dimension equals the gate/up output dimension O).
    const uint64_t grb = q4::gguf_row_bytes(gt, I);
    const uint64_t urb = q4::gguf_row_bytes(ut, I);
    const uint64_t drb = q4::gguf_row_bytes(dt, O);
    g.resize(size_t(O) * I);
    u.resize(size_t(O) * I);
    d.resize(size_t(OD) * O);
    for (int o = 0; o < O; ++o) {
        q4::gguf_dequant_row(gt, graw + uint64_t(o) * grb, I, g.data() + size_t(o) * I);
        q4::gguf_dequant_row(ut, uraw + uint64_t(o) * urb, I, u.data() + size_t(o) * I);
    }
    for (int o = 0; o < OD; ++o)
        q4::gguf_dequant_row(dt, draw + uint64_t(o) * drb, O, d.data() + size_t(o) * O);
}

void cold_ref_forward(const std::vector<float>& g, const std::vector<float>& u,
                      const std::vector<float>& d, const float* x, float* y, float weight) {
    std::vector<float> gv(512), uv(512), h(512);
    for (int o = 0; o < 512; ++o) {
        gv[size_t(o)] = dot_f32_avx512(g.data() + size_t(o) * 2048, x, 2048);
        uv[size_t(o)] = dot_f32_avx512(u.data() + size_t(o) * 2048, x, 2048);
    }
    for (int i = 0; i < 512; ++i) {
        const float a = gv[size_t(i)];
        h[size_t(i)] = (a / (1.0f + std::exp(-a))) * uv[size_t(i)];
    }
    for (int o = 0; o < 2048; ++o)
        y[o] = weight * dot_f32_avx512(d.data() + size_t(o) * 512, h.data(), 512);
}

std::string gtype_name(uint32_t t) {
    switch (t) {
        case q4::GGUF_TYPE_Q2_0: return "Q2_0";
        case q4::GGUF_TYPE_Q2_K: return "Q2_K";
        case q4::GGUF_TYPE_Q3_K: return "Q3_K";
        case q4::GGUF_TYPE_Q4_K: return "Q4_K";
        case q4::GGUF_TYPE_Q5_K: return "Q5_K";
        default: return std::to_string(t);
    }
}

std::string jnum(double v, int prec = 9) {
    if (!std::isfinite(v)) return "null";
    std::ostringstream o;
    if (v != 0.0 && (std::fabs(v) >= 1e6 || std::fabs(v) < 1e-4))
        o << std::scientific << std::setprecision(prec) << v;
    else
        o << std::fixed << std::setprecision(prec) << v;
    return o.str();
}
std::string jstr(const std::string& s) {
    std::string o = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += c; }
        else if (c == '\n') o += "\\n";
        else o += c;
    }
    o += "\"";
    return o;
}

}  // namespace

int main(int argc, char** argv) {
    std::string gguf_path =
        "models/gsq-rco-q3-k/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf";
    std::string exl3_dir = "models/qwen4-exl3-4.17bpw";
    std::string json_path = "gguf_units.json";
    std::string tokens_path = "bench/eval_corpus.tokens.u32";
    if (const char* e = std::getenv("GGUF_MODEL")) gguf_path = e;
    if (const char* e = std::getenv("EXL3_MODEL_DIR")) exl3_dir = e;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--gguf" && i + 1 < argc) gguf_path = argv[++i];
        else if (a == "--exl3" && i + 1 < argc) exl3_dir = argv[++i];
        else if (a == "--json" && i + 1 < argc) json_path = argv[++i];
        else if (a == "--tokens" && i + 1 < argc) tokens_path = argv[++i];
    }

    bool gate_ok = true;
    std::ostringstream gates_detail;
    auto gate = [&](const std::string& name, bool ok) {
        if (!ok) gate_ok = false;
        gates_detail << (gates_detail.tellp() > 0 ? "," : "") << jstr(name) << ":"
                     << (ok ? "true" : "false");
        if (!ok) std::printf("  [GATE FAIL] %s\n", name.c_str());
    };

    try {
        // =====================================================================
        // Environment + schemas
        // =====================================================================
        cudaDeviceProp prop{};
        G_CUDA_TRY(cudaGetDeviceProperties(&prop, 0));
        int drv = 0, rt = 0;
        cudaDriverGetVersion(&drv);
        cudaRuntimeGetVersion(&rt);
        std::printf("CitrusMaxima P7A GGUF test: host=%s gpu=%s sm_%d%d SMs=%d no_turbo=%d\n",
                    cpu_model().c_str(), prop.name, prop.major, prop.minor,
                    prop.multiProcessorCount,
                    read_int_file("/sys/devices/system/cpu/intel_pstate/no_turbo"));
        std::printf("GGUF=%s\nEXL3=%s\n", gguf_path.c_str(), exl3_dir.c_str());
        std::fflush(stdout);

        q4::Qwen4Model ex_model, gg_model;
        std::string err;
        const auto t_schema_ex0 = std::chrono::steady_clock::now();
        if (!q4::load_qwen4_schema(exl3_dir, ex_model, err))
            throw std::runtime_error("EXL3 schema: " + err);
        const double schema_ex_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_schema_ex0).count();
        const auto t_schema_gg0 = std::chrono::steady_clock::now();
        if (!q4::open_qwen4_model(gguf_path, gg_model, err))
            throw std::runtime_error("GGUF schema: " + err);
        const double schema_gg_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_schema_gg0).count();
        if (ex_model.format != q4::ModelFormat::EXL3 || gg_model.format != q4::ModelFormat::GGUF)
            throw std::runtime_error("format auto-detect failed");
        std::printf("Schema: EXL3 %.3fs tensors=%llu (K=%d) | GGUF %.3fs tensors=%llu shards=%d "
                    "consumed=%llu unmapped_mtp=%llu\n",
                    schema_ex_s, (unsigned long long)ex_model.total_tensors, ex_model.dense_bits,
                    schema_gg_s, (unsigned long long)gg_model.total_tensors,
                    gg_model.gguf.file.n_shards(),
                    (unsigned long long)gg_model.gguf.consumed_tensors,
                    (unsigned long long)gg_model.gguf.unmapped_tensors);
        gate("GGUF schema 30 GDN + 10 QSA", gg_model.n_gdn == 30 && gg_model.n_qsa == 10);
        gate("GGUF schema full trunk tensor mapping",
             gg_model.gguf.consumed_tensors + gg_model.gguf.unmapped_tensors ==
                     gg_model.total_tensors &&
                 gg_model.gguf.unmapped_tensors > 0);
        std::printf("GGUF tensors mapped=%llu total=%llu (unmapped blk.40 MTP=%llu)\n",
                    (unsigned long long)gg_model.gguf.consumed_tensors,
                    (unsigned long long)gg_model.total_tensors,
                    (unsigned long long)gg_model.gguf.unmapped_tensors);
        std::fflush(stdout);

        // =====================================================================
        // 1) GGML dequantizer verification on real GSQ-RCO Q3_K blocks
        // =====================================================================
        const q4::GgufFile& gf = gg_model.gguf.file;
        std::vector<TypeCase> type_cases = {
            {"Q8_0", q4::GGUF_TYPE_Q8_0, "blk.0.attn_qkv_gate.weight", 2048, 0, 0, {0, 17, 4096}},
            {"Q6_K", q4::GGUF_TYPE_Q6_K, "output.weight", 2048, 0, 0, {0, 1, 12345}},
            {"Q5_K", q4::GGUF_TYPE_Q5_K, "blk.38.ffn_gate_exps.weight", 2048, 512, 256,
             {0, 511, 255 * 512}},
            {"Q4_K", q4::GGUF_TYPE_Q4_K, "blk.40.ffn_gate_exps.weight", 2048, 512, 256,
             {0, 511, 255 * 512}},
            {"Q3_K", q4::GGUF_TYPE_Q3_K, "blk.0.ffn_down_exps.weight", 512, 2048, 256,
             {0, 2047, 255 * 2048}},
            {"Q2_K", q4::GGUF_TYPE_Q2_K, "blk.1.ffn_down_exps.weight", 512, 2048, 256,
             {0, 2047, 255 * 2048}},
            {"Q2_0", q4::GGUF_TYPE_Q2_0, "blk.0.ffn_gate_exps.weight", 2048, 512, 256,
             {0, 511, 255 * 512}},
        };
        std::vector<TypeResult> type_results;
        for (const auto& tc : type_cases) {
            TypeResult r = run_type_case(gf, tc);
            std::printf("DEQUANT %-5s %-34s row_bytes=%llu nbytes=%llu stride_ok=%d finite=%d "
                        "ref_maxdiff=%.3g ref_ok=%d std=%.5g%s\n",
                        r.label.c_str(), r.tensor.c_str(), (unsigned long long)r.row_bytes,
                        (unsigned long long)r.nbytes, r.stride_ok ? 1 : 0, r.finite ? 1 : 0,
                        r.max_abs_ref_diff, r.ref_ok ? 1 : 0, r.std_val,
                        tc.type == q4::GGUF_TYPE_Q2_0 ? (r.q2_0_exact ? " q2_0_exact=1" : " q2_0_exact=0")
                                                      : "");
            gate("dequant " + r.label + " stride", r.stride_ok);
            gate("dequant " + r.label + " finite", r.finite);
            gate("dequant " + r.label + " ref formula", r.ref_ok);
            gate("dequant " + r.label + " nonzero", r.nonzero);
            if (tc.type == q4::GGUF_TYPE_Q2_0) gate("dequant Q2_0 exact (code-1)*d", r.q2_0_exact);
            type_results.push_back(std::move(r));
        }

        // EXL3 correlation for expert formats present in the EXL3 trunk.
        struct CorrCase {
            std::string label;
            std::string tensor;
            int layer;
            int which;  // 0 gate, 1 up, 2 down
            double min_pearson;
        };
        std::vector<CorrCase> corr_cases = {
            {"Q2_0_L0_gate", "blk.0.ffn_gate_exps.weight", 0, 0, 0.80},
            {"Q2_0_L0_up", "blk.0.ffn_up_exps.weight", 0, 1, 0.80},
            {"Q3_K_L0_down", "blk.0.ffn_down_exps.weight", 0, 2, 0.85},
            {"Q2_K_L1_down", "blk.1.ffn_down_exps.weight", 1, 2, 0.80},
            {"Q2_K_L2_gate", "blk.2.ffn_gate_exps.weight", 2, 0, 0.80},
            {"Q3_K_L15_gate", "blk.15.ffn_gate_exps.weight", 15, 0, 0.85},
            {"Q5_K_L38_gate", "blk.38.ffn_gate_exps.weight", 38, 0, 0.90},
        };
        std::vector<CorrResult> corr_results;
        for (const auto& cc : corr_cases) {
            const q4::GgufTensorRef* t = gf.find(cc.tensor);
            if (!t) throw std::runtime_error("missing expert tensor " + cc.tensor);
            const int O = int(t->ne1());
            const int I = int(t->ne0());
            const q4::Exl3MatrixHost* hm = nullptr;
            const q4::ExpertHost& ex = ex_model.experts[size_t(cc.layer) * 256];
            if (cc.which == 0) hm = &ex.gate;
            else if (cc.which == 1) hm = &ex.up;
            else hm = &ex.down;
            std::vector<double> ex_deq;
            q4::exl3_dequant_host_f64(*hm, true, ex_deq);
            CorrResult cr = corr_tensor_expert0(*t, O, I, 0, ex_deq);
            cr.label = cc.label;
            std::printf("EXL3 CORR %-14s %-32s pearson=%.6f relL2=%.4f std_gg=%.5g std_ex=%.5g\n",
                        cr.label.c_str(), cc.tensor.c_str(), cr.pearson, cr.rel_l2,
                        cr.std_gg, cr.std_ex);
            gate("EXL3 corr " + cr.label + " > " + jnum(cc.min_pearson, 3),
                 cr.pearson > cc.min_pearson);
            corr_results.push_back(std::move(cr));
        }
        // Q4_K (MTP blk.40) vs EXL3 mtp4.safetensors expert 0 gate.
        bool mtp_corr_present = false;
        CorrResult q4_mtp_corr;
        if (std::filesystem::exists(exl3_dir + "/mtp4.safetensors")) {
            q4::MtpModel mtp;
            std::string merr;
            if (q4::load_mtp_schema(exl3_dir, mtp, merr)) {
                const q4::GgufTensorRef* t = gf.find("blk.40.ffn_gate_exps.weight");
                if (t && !mtp.experts.empty()) {
                    std::vector<double> ex_deq;
                    q4::exl3_dequant_host_f64(mtp.experts[0].gate, true, ex_deq);
                    q4_mtp_corr = corr_tensor_expert0(*t, int(t->ne1()), int(t->ne0()), 0, ex_deq);
                    q4_mtp_corr.label = "Q4_K_L40_gate_mtp";
                    mtp_corr_present = true;
                    std::printf("EXL3 CORR %-14s %-32s pearson=%.6f relL2=%.4f std_gg=%.5g std_ex=%.5g\n",
                                q4_mtp_corr.label.c_str(), "blk.40.ffn_gate_exps.weight",
                                q4_mtp_corr.pearson, q4_mtp_corr.rel_l2, q4_mtp_corr.std_gg,
                                q4_mtp_corr.std_ex);
                    gate("EXL3 corr Q4_K_L40_gate_mtp > 0.85", q4_mtp_corr.pearson > 0.85);
                }
            } else {
                std::printf("  [warn] load_mtp_schema failed: %s\n", merr.c_str());
            }
        }
        std::fflush(stdout);

        // =====================================================================
        // 2) Host parity: embed_tokens, ngram Q8_0 row decode, PLE layer 1
        // =====================================================================
        std::vector<int> toks8 = load_tokens_u32(tokens_path, 8);
        if (toks8.empty()) throw std::runtime_error("cannot read tokens from " + tokens_path);
        std::printf("Tokens[8]:");
        for (int t : toks8) std::printf(" %d", t);
        std::printf("\n");

        // embed_tokens
        std::vector<float> emb_ex(static_cast<size_t>(8) * 2048), emb_gg(static_cast<size_t>(8) * 2048);
        for (int k = 0; k < 8; ++k) {
            q4::embed_decode_row(ex_model.embed, toks8[size_t(k)], &emb_ex[size_t(k) * 2048]);
            q4::embed_decode_row(gg_model.embed, toks8[size_t(k)], &emb_gg[size_t(k) * 2048]);
        }
        const Parity emb_par = compare_f32(emb_gg.data(), emb_ex.data(), emb_gg.size());
        std::printf("PARITY embed_tokens: cos=%.9f relL2=%.4g maxabs=%.4g\n", emb_par.cos,
                    emb_par.rel_l2, emb_par.max_abs);
        gate("parity embed_tokens cos > 0.999", emb_par.cos > 0.999);

        // PLE layer 1 (CPU) — includes n-gram Q8_0 decode + conv/projection.
        std::vector<float> h_in_ple(static_cast<size_t>(8) * 8192);
        {
            std::mt19937 rng(0x5EED1234u);
            std::normal_distribution<float> nd(0.0f, 0.5f);
            for (float& v : h_in_ple) v = nd(rng);
        }
        std::vector<float> ple_ex(static_cast<size_t>(8) * 8192), ple_gg(static_cast<size_t>(8) * 8192);
        {
            q4::PleContext pc;
            if (!q4::ple_context_init(pc, ex_model, 16, 8, err))
                throw std::runtime_error("PLE init EXL3: " + err);
            q4::ple_context_reset(pc);
            if (!q4::ple_forward(pc, toks8.data(), 8, h_in_ple.data(), ple_ex.data(), 0, err))
                throw std::runtime_error("PLE forward EXL3: " + err);
            q4::ple_context_free(pc);
        }
        {
            q4::PleContext pc;
            if (!q4::ple_context_init(pc, gg_model, 16, 8, err))
                throw std::runtime_error("PLE init GGUF: " + err);
            q4::ple_context_reset(pc);
            if (!q4::ple_forward(pc, toks8.data(), 8, h_in_ple.data(), ple_gg.data(), 0, err))
                throw std::runtime_error("PLE forward GGUF: " + err);
            q4::ple_context_free(pc);
        }
        const Parity ple_par = compare_f32(ple_gg.data(), ple_ex.data(), ple_gg.size());
        std::printf("PARITY PLE layer1: cos=%.9f relL2=%.4g maxabs=%.4g\n", ple_par.cos,
                    ple_par.rel_l2, ple_par.max_abs);
        gate("parity PLE layer1 cos > 0.999", ple_par.cos > 0.999);

        // Direct n-gram row decode parity (GGUF folded-bias Q8_0 vs EXL3 trellis+bias).
        struct NgramRowRes {
            int head;
            int64_t row;
            double corr;
            double rel_l2;
        };
        std::vector<NgramRowRes> ng_rows;
        {
            const int64_t offs[16] = {
                0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
                80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444,
                150002747};
            const int test_heads[] = {0, 3, 7, 8, 12, 15};
            std::vector<float> a(128), b(128);
            for (int h : test_heads) {
                const int64_t row = offs[h] + 12345 + int64_t(h) * 77;
                q4::ngram_decode_row(ex_model.ngram, row, h, a.data());
                q4::ngram_decode_row(gg_model.ngram, row, h, b.data());
                double dot = 0, na = 0, nb = 0, diff2 = 0;
                for (int i = 0; i < 128; ++i) {
                    dot += double(a[size_t(i)]) * double(b[size_t(i)]);
                    na += double(a[size_t(i)]) * double(a[size_t(i)]);
                    nb += double(b[size_t(i)]) * double(b[size_t(i)]);
                    const double d = double(a[size_t(i)]) - double(b[size_t(i)]);
                    diff2 += d * d;
                }
                NgramRowRes nr;
                nr.head = h;
                nr.row = row;
                nr.corr = dot / (std::sqrt(na * nb) + 1e-30);
                nr.rel_l2 = std::sqrt(diff2) / (std::sqrt(na) + 1e-30);
                ng_rows.push_back(nr);
                gate("ngram row head " + std::to_string(h) + " corr > 0.999", nr.corr > 0.999);
            }
            std::printf("PARITY ngram Q8_0 folded rows: heads=%zu corr_mean=%.6f corr_min=%.6f "
                        "relL2_mean=%.4f\n",
                        ng_rows.size(),
                        [&] {
                            double s = 0; for (auto& r : ng_rows) s += r.corr;
                            return s / double(ng_rows.size());
                        }(),
                        [&] {
                            double m = 1.0; for (auto& r : ng_rows) m = std::min(m, r.corr);
                            return m;
                        }(),
                        [&] {
                            double s = 0; for (auto& r : ng_rows) s += r.rel_l2;
                            return s / double(ng_rows.size());
                        }());
        }
        std::fflush(stdout);

        // =====================================================================
        // 3) GPU parity: EXL3 4.17bpw vs GGUF (Layer 0 GDN, Layer 3 QSA,
        //    Layer 0 HC, Layer 0 Router+Shared) on deterministic inputs.
        // =====================================================================
        cudaStream_t stream = nullptr;
        G_CUDA_TRY(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        std::vector<float> x_host(static_cast<size_t>(8) * 2048), res_host(static_cast<size_t>(8) * 8192);
        {
            std::mt19937 rng(0xC0FFEE42u);
            std::normal_distribution<float> nd(0.0f, 0.5f);
            for (float& v : x_host) v = nd(rng);
            for (float& v : res_host) v = nd(rng);
        }
        float *d_x = nullptr, *d_res = nullptr, *d_y8 = nullptr;
        G_CUDA_TRY(cudaMalloc(&d_x, size_t(8) * 2048 * 4));
        G_CUDA_TRY(cudaMalloc(&d_res, size_t(8) * 8192 * 4));
        G_CUDA_TRY(cudaMalloc(&d_y8, size_t(8) * 8192 * 4));
        G_CUDA_TRY(cudaMemcpy(d_x, x_host.data(), x_host.size() * 4, cudaMemcpyHostToDevice));
        G_CUDA_TRY(cudaMemcpy(d_res, res_host.data(), res_host.size() * 4, cudaMemcpyHostToDevice));

        VramPlanConfig parity_cfg;
        parity_cfg.max_ctx_tokens = 8192;
        parity_cfg.kv_page_size = 128;
        parity_cfg.max_seqs = 1;
        parity_cfg.max_T = 16;
        parity_cfg.hot_experts_per_layer_cap = 220;  // EXL3 parity load headroom for scratch
        parity_cfg.enforce_headroom = false;
        parity_cfg.reserve_bytes = 128ull << 20;
        parity_cfg.usable_vram_bytes = 0;
        parity_cfg.kv_mode = 3;  // K6V4Rot production default
        // Parity runs both checkpoints on the identical all-Q8 dense grid so the
        // comparison isolates loader tensor mapping/permutations/norms from the
        // cross-checkpoint Q4/Q5/Q6 re-quant threshold flips.
        parity_cfg.gdn_qkvz_quant = q4::Q8;
        parity_cfg.gdn_out_quant = q4::Q8;
        parity_cfg.qsa_qkv_quant = q4::Q8;
        parity_cfg.qsa_o_quant = q4::Q8;

        Captures cap_ex, cap_gg;
        {
            q4::Qwen4Gpu gpu_ex;
            q4::Qwen4LoadStats st_ex;
            const auto t0 = std::chrono::steady_clock::now();
            if (!q4::load_qwen4_gpu(ex_model, parity_cfg, gpu_ex, &st_ex, err))
                throw std::runtime_error("EXL3 GPU load: " + err);
            const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("EXL3 parity load (dense all-Q8): wall=%.2fs hot=%d/256 cold=%d "
                        "free_after=%.1f MiB\n",
                        wall, gpu_ex.plan.hot_per_layer, gpu_ex.plan.cold_per_layer,
                        double(st_ex.mem_free_after) / 1048576.0);
            ScratchHolder sh;
            init_scratch(sh, 8192, stream, err);
            capture_model(gpu_ex, sh, d_x, d_res, d_y8, nullptr, stream, cap_ex);
            sh.free_all();
            q4::free_qwen4_gpu(gpu_ex);
            G_CUDA_TRY(cudaDeviceSynchronize());
            size_t f0 = 0;
            cudaMemGetInfo(&f0, nullptr);
            std::printf("EXL3 parity freed: free=%.1f MiB\n", double(f0) / 1048576.0);
        }
        std::fflush(stdout);

        struct CtxRow {
            int ctx = 0;
            int hot = 0, cold = 0;
            double wall_s = 0, schema_s = 0, plan_s = 0, alloc_s = 0, pack_s = 0, dup_s = 0,
                   lm_s = 0, hot_s = 0, total_s = 0;
            double free_before_mib = 0, free_after_mib = 0, rss_mib = 0, hwm_mib = 0;
            uint64_t designed = 0, usable = 0, headroom = 0, kv_bytes = 0, dense_bytes = 0,
                     lm_bytes = 0, hot_bytes = 0, cold_int8_bytes = 0, gdn_state = 0,
                     workspace = 0, reserve = 0;
            uint64_t hot_uploaded = 0;
            int kv_mode = 0;
            uint64_t gguf_expert_bytes_all = 0;
            bool loaded = false;
        };
        std::vector<CtxRow> ctx_rows;

        struct LmCaseJson {
            double fwd_cos = 0.0, fwd_rel_l2 = 0.0, fwd_max_abs = 0.0;
            int argmax_match = 0, argmax_total = 0;
            int fused_argmax_match = 0, fused_argmax_total = 0;
            bool fwd_det = false, fused_det = false;
        };
        struct LmTopkJson {
            int rows = 0, scan_blocks = 0, ids_match = 0, ids_total = 0;
            double cos = 0.0, rel_l2 = 0.0, max_abs = 0.0;
            bool det = false, shortlist = false;
        };
        struct LmHeadJson {
            bool ran = false, arena_ptr_ok = false;
            LmCaseJson t1, t8;
            LmTopkJson topk;
        } lm_json;
        struct MoeCaseJson {
            int layer = 0, M = 0;
            std::string path, qtypes;
            double cos = 0.0, rel_l2 = 0.0, max_abs = 0.0;
            bool det = false, ok = false;
        };
        std::vector<MoeCaseJson> moe_rows;
        struct ColdCaseJson {
            int layer = 0, expert = 0;
            std::string qtypes;
            double cos = 0.0, rel_l2 = 0.0, max_abs = 0.0;
            bool finite = false, ok = false;
        };
        std::vector<ColdCaseJson> cold_rows;
        struct ColdFp16CaseJson {
            int layer = 0, expert = 0;
            std::string qtypes;
            double cos = 0.0, rel_l2 = 0.0, max_abs = 0.0;
            bool det = false, finite = false, ok = false;
        };
        std::vector<ColdFp16CaseJson> cold_fp16_rows;
        struct MixedCaseJson {
            int layer = 0, M = 0, n_hot = 0, n_cold = 0;
            int cold_routes = 0, total_routes = 0;
            std::string path, qtypes;
            double cos = 0.0, rel_l2 = 0.0, max_abs = 0.0;
            bool det = false, ok = false;
        };
        std::vector<MixedCaseJson> mixed_rows;

        struct ParityRes {
            Parity gdn, qsa, hca_m, hca_i, hcm_m, hcm_i, sh, topw;
            int ids_match = 0, ids_total = 0;
            bool hot_bytes_ok = false, lm_bytes_ok = false;
        } pres;
        double parity_gg_wall_s = 0.0, parity_gg_free_mib = 0.0;
        int parity_gg_hot = 0, parity_gg_cold = 0;

        // ---- GGUF parity load at ctx=8192 on the same all-Q8 dense grid ----
        {
            VramPlanConfig gcfg = parity_cfg;
            gcfg.hot_experts_per_layer_cap = 256;
            q4::Qwen4Gpu gpu;
            q4::Qwen4LoadStats st;
            const auto t0 = std::chrono::steady_clock::now();
            if (!q4::load_qwen4_gpu(gg_model, gcfg, gpu, &st, err))
                throw std::runtime_error("GGUF parity GPU load: " + err);
            parity_gg_wall_s =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            parity_gg_hot = gpu.plan.hot_per_layer;
            parity_gg_cold = gpu.plan.cold_per_layer;
            parity_gg_free_mib = double(st.mem_free_after) / 1048576.0;
            std::printf("GGUF parity load (dense all-Q8, ctx=8192): wall=%.2fs hot=%d/256 cold=%d "
                        "free_after=%.1f MiB\n",
                        parity_gg_wall_s, parity_gg_hot, parity_gg_cold, parity_gg_free_mib);
            gate("GGUF parity load hot 256/256", parity_gg_hot == 256 && parity_gg_cold == 0);

            ScratchHolder sh;
            init_scratch(sh, 8192, stream, err);
            capture_model(gpu, sh, d_x, d_res, d_y8, nullptr, stream, cap_gg);
            sh.free_all();

            pres.gdn = compare_f32(cap_gg.gdn_y.data(), cap_ex.gdn_y.data(), cap_ex.gdn_y.size());
            pres.qsa = compare_f32(cap_gg.qsa_y.data(), cap_ex.qsa_y.data(), cap_ex.qsa_y.size());
            pres.hca_m = compare_f32(cap_gg.hca_mixed.data(), cap_ex.hca_mixed.data(),
                                     cap_ex.hca_mixed.size());
            pres.hca_i = compare_f32(cap_gg.hca_inj.data(), cap_ex.hca_inj.data(),
                                     cap_ex.hca_inj.size());
            pres.hcm_m = compare_f32(cap_gg.hcm_mixed.data(), cap_ex.hcm_mixed.data(),
                                     cap_ex.hcm_mixed.size());
            pres.hcm_i = compare_f32(cap_gg.hcm_inj.data(), cap_ex.hcm_inj.data(),
                                     cap_ex.hcm_inj.size());
            pres.sh = compare_f32(cap_gg.sh_gated.data(), cap_ex.sh_gated.data(),
                                  cap_ex.sh_gated.size());
            pres.topw = compare_f32(cap_gg.top_w.data(), cap_ex.top_w.data(),
                                    cap_ex.top_w.size());
            pres.ids_total = int(cap_ex.top_ids.size());
            for (size_t i = 0; i < cap_ex.top_ids.size(); ++i)
                if (cap_ex.top_ids[i] == cap_gg.top_ids[i]) ++pres.ids_match;

            std::printf("PARITY GPU GDN L0:   cos=%.9f relL2=%.4g maxabs=%.4g\n",
                        pres.gdn.cos, pres.gdn.rel_l2, pres.gdn.max_abs);
            std::printf("PARITY GPU QSA L3:   cos=%.9f relL2=%.4g maxabs=%.4g\n",
                        pres.qsa.cos, pres.qsa.rel_l2, pres.qsa.max_abs);
            std::printf("PARITY GPU HC attn:  mixed cos=%.9f relL2=%.4g | inj cos=%.9f "
                        "relL2=%.4g\n",
                        pres.hca_m.cos, pres.hca_m.rel_l2, pres.hca_i.cos, pres.hca_i.rel_l2);
            std::printf("PARITY GPU HC mlp:   mixed cos=%.9f relL2=%.4g | inj cos=%.9f "
                        "relL2=%.4g\n",
                        pres.hcm_m.cos, pres.hcm_m.rel_l2, pres.hcm_i.cos, pres.hcm_i.rel_l2);
            std::printf("PARITY GPU Router+Shared L0: shared_gated cos=%.9f relL2=%.4g | "
                        "top_w cos=%.9f | ids %d/%d\n",
                        pres.sh.cos, pres.sh.rel_l2, pres.topw.cos, pres.ids_match,
                        pres.ids_total);
            gate("parity GPU GDN L0 cos > 0.999", pres.gdn.cos > 0.999);
            gate("parity GPU QSA L3 cos > 0.999", pres.qsa.cos > 0.999);
            gate("parity GPU HC attn mixed cos > 0.999", pres.hca_m.cos > 0.999);
            gate("parity GPU HC attn inj cos > 0.999", pres.hca_i.cos > 0.999);
            gate("parity GPU HC mlp mixed cos > 0.999", pres.hcm_m.cos > 0.999);
            gate("parity GPU HC mlp inj cos > 0.999", pres.hcm_i.cos > 0.999);
            gate("parity GPU Router+Shared cos > 0.999", pres.sh.cos > 0.999);
            gate("parity GPU Router top8 weights cos > 0.999", pres.topw.cos > 0.999);
            gate("parity GPU Router top8 ids 64/64", pres.ids_match == pres.ids_total);

            // ---- Hot expert arena lossless L32 repack check ----
            // Phase 8B (O1): the hot arena holds the in-place 32-row-tile L32
            // SoA permutation. Unrepack the device bytes with the independent
            // host inverse mapping and require an exact byte match with the raw
            // GGUF tensor payload (covers all 4 repacked quant types).
            bool hot_ok = true;
            auto check_hot = [&](int layer, int expert, int which) {
                const q4::GgufLayerHost& HL = gg_model.gguf.layers[size_t(layer)];
                const q4::GgufMoeGpu& M = gpu.layers[size_t(layer)].gguf_moe;
                const q4::GgufExpertGroupHost* src = nullptr;
                const uint8_t* dev = nullptr;
                uint64_t stride = 0;
                uint32_t mask_bit = 0;
                int rows = 0, K = 0;
                if (which == 0) {
                    src = &HL.gate_exps; dev = M.gate; stride = M.gate_stride;
                    mask_bit = 1u; rows = 512; K = 8;
                } else if (which == 1) {
                    src = &HL.up_exps; dev = M.up; stride = M.up_stride;
                    mask_bit = 2u; rows = 512; K = 8;
                } else {
                    src = &HL.down_exps; dev = M.down; stride = M.down_stride;
                    mask_bit = 4u; rows = 2048; K = 2;
                }
                if (M.n_hot <= expert || !dev || stride == 0) { hot_ok = false; return; }
                if (size_t(expert) >= M.hot_ids.size() || M.hot_ids[size_t(expert)] != expert) {
                    hot_ok = false;
                    return;
                }
                std::vector<uint8_t> back(static_cast<size_t>(stride));
                G_CUDA_TRY(cudaMemcpy(back.data(), dev + size_t(expert) * size_t(stride),
                                      size_t(stride), cudaMemcpyDeviceToHost));
                const uint8_t* raw = src->raw_ptr + size_t(expert) * size_t(stride);
                if (M.repack_mask & mask_bit) {
                    const uint32_t type = src->ggml_type;
                    if (!q4::l32::repackable(type)) { hot_ok = false; return; }
                    const q4::l32::TileInfo ti = q4::l32::tile_info(type, K);
                    const int tiles = rows / q4::l32::kRowsPerTile;
                    if (uint64_t(tiles) * uint64_t(ti.tile_bytes) != stride) {
                        hot_ok = false;
                        return;
                    }
                    std::vector<uint8_t> unraw(static_cast<size_t>(stride));
                    for (int t = 0; t < tiles; ++t)
                        q4::l32::unrepack_tile_host(
                            type, K, back.data() + size_t(t) * size_t(ti.tile_bytes),
                            unraw.data() + size_t(t) * size_t(ti.tile_bytes));
                    if (std::memcmp(unraw.data(), raw, size_t(stride)) != 0) hot_ok = false;
                } else {
                    if (std::memcmp(back.data(), raw, size_t(stride)) != 0) hot_ok = false;
                }
            };
            check_hot(0, 0, 0);
            check_hot(0, 0, 1);
            check_hot(0, 0, 2);
            check_hot(0, 255, 0);
            check_hot(0, 255, 2);
            check_hot(38, 0, 0);
            check_hot(37, 0, 2);
            gate("GGUF hot arena lossless L32 repack", hot_ok);
            pres.hot_bytes_ok = hot_ok;

            // ---- lm_head arena exact bytes check ----
            bool lm_ok = true;
            if (!gpu.gguf_lm_head.raw || gpu.gguf_lm_head.bytes != gg_model.gguf.lm_head.bytes) {
                lm_ok = false;
            } else {
                std::vector<uint8_t> head(4096), tail(4096);
                G_CUDA_TRY(cudaMemcpy(head.data(), gpu.gguf_lm_head.raw, 4096,
                                      cudaMemcpyDeviceToHost));
                G_CUDA_TRY(cudaMemcpy(tail.data(),
                                      gpu.gguf_lm_head.raw + gpu.gguf_lm_head.bytes - 4096,
                                      4096, cudaMemcpyDeviceToHost));
                if (std::memcmp(head.data(), gg_model.gguf.lm_head.raw, 4096) != 0) lm_ok = false;
                if (std::memcmp(tail.data(),
                                gg_model.gguf.lm_head.raw + gg_model.gguf.lm_head.bytes - 4096,
                                4096) != 0)
                    lm_ok = false;
                if (gpu.gguf_lm_head.ggml_type != q4::GGUF_TYPE_Q6_K ||
                    gpu.gguf_lm_head.O != 248320 || gpu.gguf_lm_head.I != 2048 ||
                    gpu.gguf_lm_head.row_bytes != 1680)
                    lm_ok = false;
            }
            gate("GGUF lm_head Q6_K arena exact bytes", lm_ok);
            pres.lm_bytes_ok = lm_ok;

            q4::free_qwen4_gpu(gpu);
            G_CUDA_TRY(cudaDeviceSynchronize());
        }
        std::fflush(stdout);

        const int ctxs[4] = {8192, 65536, 131072, 262144};
        for (int ci = 0; ci < 4; ++ci) {
            // Production locked dense layout (VramPlanConfig defaults: GDN qkvz
            // Q4, GDN out Q5, QSA qkv Q6, QSA o Q5) with K6V4Rot KV, 128 MiB
            // plain-auto reserve, hot cap 256.
            VramPlanConfig tcfg;
            tcfg.max_ctx_tokens = ctxs[ci];
            tcfg.kv_page_size = 128;
            tcfg.max_seqs = 1;
            tcfg.max_T = 16;
            tcfg.hot_experts_per_layer_cap = 256;
            tcfg.enforce_headroom = false;
            tcfg.reserve_bytes = 128ull << 20;
            tcfg.usable_vram_bytes = 0;
            tcfg.kv_mode = 3;
            if (!q4::parse_dense_spec(q4::kGgufDenseSpecDefault, tcfg))
                throw std::runtime_error("invalid kGgufDenseSpecDefault");
            q4::Qwen4Gpu gpu;
            q4::Qwen4LoadStats st;
            const MemInfo mem0 = read_mem_info();
            const auto tload0 = std::chrono::steady_clock::now();
            if (!q4::load_qwen4_gpu(gg_model, tcfg, gpu, &st, err))
                throw std::runtime_error("GGUF GPU load ctx=" + std::to_string(ctxs[ci]) + ": " + err);
            const double wall =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - tload0).count();
            const MemInfo mem1 = read_mem_info();
            const q4::VramPlan& pl = gpu.plan;
            CtxRow r;
            r.ctx = pl.ctx_tokens;
            r.hot = pl.hot_per_layer;
            r.cold = pl.cold_per_layer;
            r.wall_s = wall;
            r.schema_s = schema_gg_s;
            r.plan_s = st.plan_s;
            r.alloc_s = st.alloc_s;
            r.pack_s = st.dense_pack_s;
            r.dup_s = st.dense_upload_s;
            r.lm_s = st.lm_upload_s;
            r.hot_s = st.hot_upload_s;
            r.total_s = st.total_s;
            r.free_before_mib = double(st.mem_free_before) / 1048576.0;
            r.free_after_mib = double(st.mem_free_after) / 1048576.0;
            r.rss_mib = double(mem1.rss_kb) / 1024.0;
            r.hwm_mib = double(mem1.hwm_kb) / 1024.0;
            r.designed = pl.designed_vram_bytes;
            r.usable = pl.usable_vram_bytes;
            r.headroom = pl.headroom_bytes;
            r.kv_bytes = pl.kv_cache_bytes;
            r.dense_bytes = pl.dense_total_bytes;
            r.lm_bytes = pl.lm_head_bytes;
            r.hot_bytes = pl.hot_experts_bytes;
            r.cold_int8_bytes = pl.cold_int8_bytes;
            r.gdn_state = pl.gdn_state_bytes;
            r.workspace = pl.workspace_bytes;
            r.reserve = pl.reserve_bytes;
            r.hot_uploaded = st.hot_experts_uploaded;
            r.kv_mode = pl.kv_mode;
            r.gguf_expert_bytes_all = pl.gguf_expert_bytes_all;
            r.loaded = true;
            std::printf("VRAM ctx=%d hot=%d/256 cold=%d free_before=%.1f free_after=%.1f MiB "
                        "wall=%.2fs rss=%.1f MiB hwm=%.1f MiB arenas: dense=%.1f lm=%.1f kv=%.1f "
                        "gdn_state=%.1f ws=%.1f res=%.1f hot=%.1f\n",
                        r.ctx, r.hot, r.cold, r.free_before_mib, r.free_after_mib, r.wall_s,
                        r.rss_mib, r.hwm_mib, double(r.dense_bytes) / 1048576.0,
                        double(r.lm_bytes) / 1048576.0, double(r.kv_bytes) / 1048576.0,
                        double(r.gdn_state) / 1048576.0, double(r.workspace) / 1048576.0,
                        double(r.reserve) / 1048576.0, double(r.hot_bytes) / 1048576.0);
            std::fflush(stdout);
            // Gates for the hot-expert fit table.
            if (ci < 3) {
                gate("ctx " + std::to_string(r.ctx) + " hot 256/256", r.hot == 256 && r.cold == 0);
                gate("ctx " + std::to_string(r.ctx) + " free_after_load > 128 MiB",
                     r.free_after_mib > 128.0);
            } else {
                gate("ctx 262144 hot_cap < 256 with cold raw host pointers",
                     r.hot > 0 && r.hot < 256 && r.cold == 256 - r.hot);
                gate("ctx 262144 free_after_load > 0", r.free_after_mib > 0.0);
            }
            if (r.cold > 0) {
                bool cold_ok = true;
                for (int il = 0; il < 40; ++il) {
                    const q4::GgufMoeGpu& M = gpu.layers[size_t(il)].gguf_moe;
                    if (int(M.cold_ids.size()) != r.cold) cold_ok = false;
                    if (!M.cold_gate.raw_ptr || !M.cold_up.raw_ptr || !M.cold_down.raw_ptr)
                        cold_ok = false;
                    if (M.cold_gate.expert_stride_bytes != M.gate_stride ||
                        M.cold_up.expert_stride_bytes != M.up_stride ||
                        M.cold_down.expert_stride_bytes != M.down_stride)
                        cold_ok = false;
                    for (int cid : M.cold_ids)
                        if (cid < 0 || cid >= 256) cold_ok = false;
                }
                gate("ctx " + std::to_string(r.ctx) + " cold raw host descriptors present",
                     cold_ok);
                // Phase 7B-2d2: cold slot maps must partition 0..255 exactly and
                // the pre-packed host FP16 pool must match a fresh
                // cold_pack_expert_fp16() of the mapped cold expert.
                bool map_ok = gpu.hot_slot_map_host.size() == size_t(40) * 256 &&
                              gpu.cold_slot_map_host.size() == size_t(40) * 256 &&
                              gpu.cold_fp16 && gpu.cold_w == nullptr;
                if (map_ok) {
                    for (int il = 0; il < 40 && map_ok; ++il) {
                        const q4::Qwen4LayerGpu& LG = gpu.layers[size_t(il)];
                        if (LG.cold_base != il * r.cold || LG.cold_count != r.cold ||
                            int(LG.gguf_moe.cold_ids.size()) != r.cold)
                            map_ok = false;
                        int n_hot_seen = 0, n_cold_seen = 0;
                        for (int e = 0; e < 256 && map_ok; ++e) {
                            const int hs =
                                gpu.hot_slot_map_host[size_t(il) * 256 + size_t(e)];
                            const int cs =
                                gpu.cold_slot_map_host[size_t(il) * 256 + size_t(e)];
                            if ((hs >= 0) == (cs >= 0)) map_ok = false;
                            if (hs >= 0) {
                                if (hs >= r.hot || LG.gguf_moe.hot_ids[size_t(hs)] != e)
                                    map_ok = false;
                                ++n_hot_seen;
                            } else if (cs >= 0) {
                                if (cs >= r.cold || LG.gguf_moe.cold_ids[size_t(cs)] != e)
                                    map_ok = false;
                                ++n_cold_seen;
                            }
                        }
                        if (n_hot_seen != r.hot || n_cold_seen != r.cold) map_ok = false;
                    }
                }
                gate("ctx " + std::to_string(r.ctx) + " cold slot map partitions 0..255",
                     map_ok);
                bool pool_ok = map_ok;
                if (pool_ok) {
                    const size_t e_per = size_t(q4::kFp16ExpertElems);
                    std::vector<uint16_t> tf(e_per);
                    const int check_layers[3] = {0, 15, 38};
                    for (int li = 0; li < 3 && pool_ok; ++li) {
                        const int il = check_layers[li];
                        const q4::GgufLayerHost& HL = gg_model.gguf.layers[size_t(il)];
                        const q4::GgufMoeGpu& MG = gpu.layers[size_t(il)].gguf_moe;
                        const int cs_list[2] = {0, r.cold - 1};
                        for (int ci2 = 0; ci2 < 2 && pool_ok; ++ci2) {
                            const int cs = cs_list[ci2];
                            const int e = MG.cold_ids[size_t(cs)];
                            q4::cold_pack_expert_fp16(
                                HL.gate_exps.ggml_type, HL.up_exps.ggml_type,
                                HL.down_exps.ggml_type,
                                HL.gate_exps.raw_ptr +
                                    size_t(e) * size_t(HL.gate_exps.expert_stride_bytes),
                                HL.up_exps.raw_ptr +
                                    size_t(e) * size_t(HL.up_exps.expert_stride_bytes),
                                HL.down_exps.raw_ptr +
                                    size_t(e) * size_t(HL.down_exps.expert_stride_bytes),
                                tf.data());
                            const size_t slot = size_t(il) * size_t(r.cold) + size_t(cs);
                            if (std::memcmp(tf.data(), gpu.cold_fp16 + slot * e_per,
                                            e_per * sizeof(uint16_t)) != 0)
                                pool_ok = false;
                        }
                    }
                }
                gate("ctx " + std::to_string(r.ctx) + " cold pool matches fresh pack", pool_ok);
            }

            // =================================================================
            // Phase 7B-2 parity sections (once, on the ctx=8192 all-hot load)
            // =================================================================
            if (ci == 0) {
                // ---- (a) lm_head Q6_K forward / argmax / topk16 shortlist ----
                {
                    lm_json.ran = true;
                    lm_json.arena_ptr_ok =
                        gpu.lm_head.is_gguf && gpu.lm_head.gguf_raw != nullptr &&
                        gpu.lm_head.gguf_raw == gpu.lm_head_arena;
                    gate("lm_head_q6k gguf_raw == lm_head_arena", lm_json.arena_ptr_ok);
                    const LmRef ref8 =
                        lm_head_cpu_ref(gg_model.gguf.lm_head, x_host.data(), 8, 8);
                    const int V = ref8.V;
                    q4::LmHeadContext lhc;
                    if (!q4::lm_head_context_init(lhc, 16, stream, err))
                        throw std::runtime_error("lm_head_context_init: " + err);
                    int32_t* d_argmax = nullptr;
                    int32_t* d_topk_ids = nullptr;
                    float* d_topk_vals = nullptr;
                    G_CUDA_TRY(cudaMalloc(&d_argmax, size_t(8) * sizeof(int32_t)));
                    G_CUDA_TRY(cudaMalloc(&d_topk_ids, size_t(7) * 16 * sizeof(int32_t)));
                    G_CUDA_TRY(cudaMalloc(&d_topk_vals, size_t(7) * 16 * sizeof(float)));
                    for (int ti = 0; ti < 2; ++ti) {
                        const int T = (ti == 0) ? 1 : 8;
                        const size_t n = size_t(T) * size_t(V);
                        std::vector<float> fa(n), fb(n);
                        q4::lm_head_forward_launch(gpu.lm_head, d_x, T, lhc, stream);
                        G_CUDA_TRY(cudaStreamSynchronize(stream));
                        G_CUDA_TRY(cudaMemcpy(fa.data(), lhc.logits, n * 4,
                                              cudaMemcpyDeviceToHost));
                        q4::lm_head_forward_launch(gpu.lm_head, d_x, T, lhc, stream);
                        G_CUDA_TRY(cudaStreamSynchronize(stream));
                        G_CUDA_TRY(cudaMemcpy(fb.data(), lhc.logits, n * 4,
                                              cudaMemcpyDeviceToHost));
                        const bool fdet = (std::memcmp(fa.data(), fb.data(), n * 4) == 0);
                        const Parity par = compare_f32(fa.data(), ref8.logits.data(), n);
                        // Standard argmax on the materialized logits.
                        q4::lm_head_argmax_launch(lhc.logits, T, lhc.vocab, lhc.argmax,
                                                  stream);
                        G_CUDA_TRY(cudaStreamSynchronize(stream));
                        std::vector<int32_t> am(static_cast<size_t>(T));
                        G_CUDA_TRY(cudaMemcpy(am.data(), lhc.argmax, size_t(T) * 4,
                                              cudaMemcpyDeviceToHost));
                        int am_ok = 0;
                        for (int t = 0; t < T; ++t)
                            if (am[size_t(t)] == ref8.argmax[size_t(t)]) ++am_ok;
                        // Fused forward+argmax (two runs for determinism).
                        std::vector<int32_t> g1(static_cast<size_t>(T)), g2(static_cast<size_t>(T));
                        q4::lm_head_forward_argmax_launch(gpu.lm_head, d_x, T, lhc,
                                                          d_argmax, stream);
                        G_CUDA_TRY(cudaStreamSynchronize(stream));
                        G_CUDA_TRY(cudaMemcpy(g1.data(), d_argmax, size_t(T) * 4,
                                              cudaMemcpyDeviceToHost));
                        q4::lm_head_forward_argmax_launch(gpu.lm_head, d_x, T, lhc,
                                                          d_argmax, stream);
                        G_CUDA_TRY(cudaStreamSynchronize(stream));
                        G_CUDA_TRY(cudaMemcpy(g2.data(), d_argmax, size_t(T) * 4,
                                              cudaMemcpyDeviceToHost));
                        const bool fudet = (std::memcmp(g1.data(), g2.data(),
                                                        size_t(T) * 4) == 0);
                        int fu_ok = 0;
                        for (int t = 0; t < T; ++t)
                            if (g1[size_t(t)] == ref8.argmax[size_t(t)]) ++fu_ok;
                        LmCaseJson& cj = (ti == 0) ? lm_json.t1 : lm_json.t8;
                        cj.fwd_cos = par.cos;
                        cj.fwd_rel_l2 = par.rel_l2;
                        cj.fwd_max_abs = par.max_abs;
                        cj.argmax_match = am_ok;
                        cj.argmax_total = T;
                        cj.fused_argmax_match = fu_ok;
                        cj.fused_argmax_total = T;
                        cj.fwd_det = fdet;
                        cj.fused_det = fudet;
                        const std::string tag =
                            "lm_head_q6k T=" + std::to_string(T);
                        std::printf("LM_HEAD_Q6K T=%d fwd cos=%.9f relL2=%.4g maxabs=%.4g "
                                    "det=%d argmax=%d/%d fused_argmax=%d/%d fused_det=%d\n",
                                    T, par.cos, par.rel_l2, par.max_abs, fdet ? 1 : 0,
                                    am_ok, T, fu_ok, T, fudet ? 1 : 0);
                        gate(tag + " fwd cos >= 0.999999", par.cos >= 0.999999);
                        gate(tag + " fwd relL2 <= 1e-4", par.rel_l2 <= 1e-4);
                        gate(tag + " argmax exact", am_ok == T);
                        gate(tag + " fused argmax exact", fu_ok == T);
                        gate(tag + " fwd det", fdet);
                        gate(tag + " fused argmax det", fudet);
                    }
                    // Top-16 shortlist selector at T=7 (two runs for determinism).
                    {
                        const int T = 7;
                        const size_t n = size_t(T) * 16;
                        std::vector<int32_t> id1(n), id2(n);
                        std::vector<float> v1(n), v2(n);
                        q4::lm_head_topk16_fused_launch(gpu.lm_head, d_x, T, lhc,
                                                        d_topk_ids, d_topk_vals, stream);
                        G_CUDA_TRY(cudaStreamSynchronize(stream));
                        G_CUDA_TRY(cudaMemcpy(id1.data(), d_topk_ids, n * 4,
                                              cudaMemcpyDeviceToHost));
                        G_CUDA_TRY(cudaMemcpy(v1.data(), d_topk_vals, n * 4,
                                              cudaMemcpyDeviceToHost));
                        q4::lm_head_topk16_fused_launch(gpu.lm_head, d_x, T, lhc,
                                                        d_topk_ids, d_topk_vals, stream);
                        G_CUDA_TRY(cudaStreamSynchronize(stream));
                        G_CUDA_TRY(cudaMemcpy(id2.data(), d_topk_ids, n * 4,
                                              cudaMemcpyDeviceToHost));
                        G_CUDA_TRY(cudaMemcpy(v2.data(), d_topk_vals, n * 4,
                                              cudaMemcpyDeviceToHost));
                        const bool det = (std::memcmp(id1.data(), id2.data(), n * 4) == 0 &&
                                          std::memcmp(v1.data(), v2.data(), n * 4) == 0);
                        std::vector<int32_t> short_map_h;
                        if (lhc.short_blocks > 0 && lhc.short_map) {
                            short_map_h.resize(size_t(lhc.short_blocks));
                            G_CUDA_TRY(cudaMemcpy(short_map_h.data(), lhc.short_map,
                                                  size_t(lhc.short_blocks) * 4,
                                                  cudaMemcpyDeviceToHost));
                        }
                        const Top16Ref ref_top =
                            topk16_cpu_ref(ref8.logits, T, V, short_map_h);
                        int ids_ok = 0;
                        for (size_t i = 0; i < n; ++i)
                            if (id1[i] == ref_top.ids[i]) ++ids_ok;
                        const Parity par = compare_f32(v1.data(), ref_top.vals.data(), n);
                        LmTopkJson& tj = lm_json.topk;
                        tj.rows = T;
                        tj.shortlist = !short_map_h.empty();
                        tj.scan_blocks = tj.shortlist ? int(short_map_h.size()) : (V / 128);
                        tj.ids_match = ids_ok;
                        tj.ids_total = int(n);
                        tj.cos = par.cos;
                        tj.rel_l2 = par.rel_l2;
                        tj.max_abs = par.max_abs;
                        tj.det = det;
                        std::printf("LM_HEAD_Q6K T=7 topk16 shortlist=%d scan_blocks=%d "
                                    "ids=%d/%d vals cos=%.9f relL2=%.4g det=%d\n",
                                    tj.shortlist ? 1 : 0, tj.scan_blocks, ids_ok, int(n),
                                    par.cos, par.rel_l2, det ? 1 : 0);
                        gate("lm_head_q6k topk16 T=7 shortlist active", tj.shortlist);
                        gate("lm_head_q6k topk16 T=7 ids exact 112/112", ids_ok == int(n));
                        gate("lm_head_q6k topk16 T=7 vals cos >= 0.999999",
                             par.cos >= 0.999999);
                        gate("lm_head_q6k topk16 T=7 vals relL2 <= 1e-4",
                             par.rel_l2 <= 1e-4);
                        gate("lm_head_q6k topk16 T=7 det", det);
                    }
                    G_CUDA_TRY(cudaFree(d_argmax));
                    G_CUDA_TRY(cudaFree(d_topk_ids));
                    G_CUDA_TRY(cudaFree(d_topk_vals));
                    q4::lm_head_context_free(lhc);
                }
                std::fflush(stdout);

                // ---- (b) GGUF routed-MoE parity: L0/L1/L15/L38 + L40 ----
                {
                    struct LayerSrc {
                        uint32_t gt = 0, ut = 0, dt = 0;
                        const uint8_t *graw = nullptr, *uraw = nullptr, *draw = nullptr;
                        uint64_t gstride = 0, ustride = 0, dstride = 0;
                        int cpu_n_exp = 0;
                    };
                    MoeTestGpu mg;
                    mg.init(stream, err);
                    auto run_moe_cases = [&](int layer_id, const q4::GgufMoeGpu& W,
                                             const LayerSrc& src, int n_exp_route,
                                             const std::vector<int16_t>& hot_slot_by_id,
                                             const std::string& qtypes) {
                        LayerFloatCache cache;
                        build_layer_float_cache(cache, src.gt, src.graw, src.gstride, src.ut,
                                                src.uraw, src.ustride, src.dt, src.draw,
                                                src.dstride, src.cpu_n_exp, 8);
                        const int Ms[5] = {1, 8, 128, 512, 1024};
                        for (int mi = 0; mi < 5; ++mi) {
                            const int M = Ms[mi];
                            const uint32_t seed = 0x7B2C0000u +
                                                  uint32_t(layer_id) * 977u +
                                                  uint32_t(M) * 13u;
                            RouteCase rc =
                                make_route_case(M, n_exp_route, seed, hot_slot_by_id);
                            std::vector<float> out_a, out_b, ref;
                            run_moe_case_gpu(mg, W, -1, rc, stream, out_a);
                            run_moe_case_gpu(mg, W, -1, rc, stream, out_b);
                            const bool det =
                                (out_a.size() == out_b.size() &&
                                 out_a.size() == size_t(M) * 2048 &&
                                 std::memcmp(out_a.data(), out_b.data(),
                                             out_a.size() * 4) == 0);
                            ref.resize(size_t(M) * 2048);
                            moe_ref_eval(cache, rc.x.data(), M, rc.top_ids.data(),
                                         rc.top_w.data(), ref.data(), 8);
                            const Parity par =
                                compare_f32(out_a.data(), ref.data(), out_a.size());
                            MoeCaseJson mj;
                            mj.layer = layer_id;
                            mj.M = M;
                            mj.path = (M <= 16) ? "decode"
                                                : ((M <= 512) ? "prefill" : "large_prefill");
                            mj.qtypes = qtypes;
                            mj.cos = par.cos;
                            mj.rel_l2 = par.rel_l2;
                            mj.max_abs = par.max_abs;
                            mj.det = det;
                            const bool mma_prefill = M >= 128;
                            const bool ok =
                                det && par.cos >= (mma_prefill ? 0.999995 : 0.999999) &&
                                par.rel_l2 <= (mma_prefill ? 1.5e-3 : 1e-4);
                            mj.ok = ok;
                            moe_rows.push_back(mj);
                            std::printf("MOE_GGUF L%-2d M=%-4d %-12s types=%-14s "
                                        "cos=%.9f relL2=%.4g maxabs=%.4g det=%d\n",
                                        layer_id, M, mj.path.c_str(), qtypes.c_str(),
                                        par.cos, par.rel_l2, par.max_abs, det ? 1 : 0);
                            const std::string tag = "moe_gguf L" +
                                                    std::to_string(layer_id) +
                                                    " M=" + std::to_string(M);
                            gate(tag + (mma_prefill ? " cos >= 0.999995"
                                                    : " cos >= 0.999999"),
                                 par.cos >= (mma_prefill ? 0.999995 : 0.999999));
                            gate(tag + (mma_prefill ? " relL2 <= 1.5e-3"
                                                    : " relL2 <= 1e-4"),
                                 par.rel_l2 <= (mma_prefill ? 1.5e-3 : 1e-4));
                            gate(tag + " det", det);
                        }
                    };

                    const int trunk_layers[4] = {0, 1, 15, 38};
                    for (int ti = 0; ti < 4; ++ti) {
                        const int il = trunk_layers[ti];
                        const q4::GgufLayerHost& HL = gg_model.gguf.layers[size_t(il)];
                        LayerSrc src;
                        src.gt = HL.gate_exps.ggml_type;
                        src.ut = HL.up_exps.ggml_type;
                        src.dt = HL.down_exps.ggml_type;
                        src.graw = HL.gate_exps.raw_ptr;
                        src.uraw = HL.up_exps.raw_ptr;
                        src.draw = HL.down_exps.raw_ptr;
                        src.gstride = HL.gate_exps.expert_stride_bytes;
                        src.ustride = HL.up_exps.expert_stride_bytes;
                        src.dstride = HL.down_exps.expert_stride_bytes;
                        src.cpu_n_exp = 256;
                        const q4::GgufMoeGpu& W = gpu.layers[size_t(il)].gguf_moe;
                        if (W.n_hot != 256)
                            throw std::runtime_error(
                                "GGUF parity layer hot count != 256 at ctx=8192");
                        std::vector<int16_t> hot_slot(256, int16_t(-1));
                        for (int slot = 0; slot < W.n_hot; ++slot)
                            hot_slot[size_t(W.hot_ids[size_t(slot)])] = int16_t(slot);
                        const std::string qts = gtype_name(src.gt) + "/" +
                                                gtype_name(src.ut) + "/" +
                                                gtype_name(src.dt);
                        run_moe_cases(il, W, src, 256, hot_slot, qts);
                    }
                    // L40 (MTP block, all Q4_K in GSQ-RCO Q3_K): manually place
                    // experts 0..7 in a small device arena and route all 8.
                    {
                        const q4::GgufTensorRef* tg =
                            gf.find("blk.40.ffn_gate_exps.weight");
                        const q4::GgufTensorRef* tu =
                            gf.find("blk.40.ffn_up_exps.weight");
                        const q4::GgufTensorRef* td =
                            gf.find("blk.40.ffn_down_exps.weight");
                        if (!tg || !tu || !td)
                            throw std::runtime_error("missing blk.40 expert tensors");
                        q4::GgufMoeGpu W40;
                        W40.gate_type = tg->type;
                        W40.up_type = tu->type;
                        W40.down_type = td->type;
                        W40.gate_stride = tg->expert_bytes;
                        W40.up_stride = tu->expert_bytes;
                        W40.down_stride = td->expert_bytes;
                        W40.n_hot = 8;
                        W40.hot_ids.resize(8);
                        for (int e = 0; e < 8; ++e) W40.hot_ids[size_t(e)] = e;
                        const size_t gb = size_t(8) * size_t(W40.gate_stride);
                        const size_t ub = size_t(8) * size_t(W40.up_stride);
                        const size_t db = size_t(8) * size_t(W40.down_stride);
                        G_CUDA_TRY(cudaMalloc(&W40.gate, gb));
                        G_CUDA_TRY(cudaMalloc(&W40.up, ub));
                        G_CUDA_TRY(cudaMalloc(&W40.down, db));
                        G_CUDA_TRY(cudaMemcpyAsync(W40.gate, tg->data, gb,
                                                   cudaMemcpyHostToDevice, stream));
                        G_CUDA_TRY(cudaMemcpyAsync(W40.up, tu->data, ub,
                                                   cudaMemcpyHostToDevice, stream));
                        G_CUDA_TRY(cudaMemcpyAsync(W40.down, td->data, db,
                                                   cudaMemcpyHostToDevice, stream));
                        G_CUDA_TRY(cudaStreamSynchronize(stream));
                        LayerSrc src;
                        src.gt = tg->type;
                        src.ut = tu->type;
                        src.dt = td->type;
                        src.graw = tg->data;
                        src.uraw = tu->data;
                        src.draw = td->data;
                        src.gstride = tg->expert_bytes;
                        src.ustride = tu->expert_bytes;
                        src.dstride = td->expert_bytes;
                        src.cpu_n_exp = 8;
                        std::vector<int16_t> hot_slot(8);
                        for (int e = 0; e < 8; ++e) hot_slot[size_t(e)] = int16_t(e);
                        const std::string qts = gtype_name(src.gt) + "/" +
                                                gtype_name(src.ut) + "/" +
                                                gtype_name(src.dt);
                        run_moe_cases(40, W40, src, 8, hot_slot, qts);
                        G_CUDA_TRY(cudaFree(W40.gate));
                        G_CUDA_TRY(cudaFree(W40.up));
                        G_CUDA_TRY(cudaFree(W40.down));
                    }
                    mg.free_all();
                }
                std::fflush(stdout);

                // ---- (c) cold_pack_expert_fp32_int8: L0 e0 & L38 e0 ----
                {
                    const int cold_layers[2] = {0, 38};
                    const size_t wstride = q4::kInt8WeightBytesPerExpert;
                    const size_t mstride = q4::kInt8MetaEntriesPerExpert;
                    std::vector<int8_t> pool_w(wstride * 2);
                    std::vector<uint16_t> pool_s(mstride * 2);
                    std::vector<int16_t> pool_r(mstride * 2);
                    struct ColdTensors {
                        const q4::GgufTensorRef *tg = nullptr, *tu = nullptr, *td = nullptr;
                    };
                    ColdTensors ct[2];
                    for (int s = 0; s < 2; ++s) {
                        const std::string lp =
                            "blk." + std::to_string(cold_layers[s]) + ".";
                        ct[s].tg = gf.find(lp + "ffn_gate_exps.weight");
                        ct[s].tu = gf.find(lp + "ffn_up_exps.weight");
                        ct[s].td = gf.find(lp + "ffn_down_exps.weight");
                        if (!ct[s].tg || !ct[s].tu || !ct[s].td)
                            throw std::runtime_error(
                                "missing cold parity tensors for layer " +
                                std::to_string(cold_layers[s]));
                        q4::cold_pack_expert_fp32_int8(
                            ct[s].tg->type, ct[s].tu->type, ct[s].td->type,
                            ct[s].tg->data, ct[s].tu->data, ct[s].td->data,
                            pool_w.data() + size_t(s) * wstride,
                            pool_s.data() + size_t(s) * mstride,
                            pool_r.data() + size_t(s) * mstride);
                    }
                    constexpr uint16_t kOneF16 = 0x3C00;
                    std::vector<uint16_t> ones2048(2048, kOneF16);
                    std::vector<uint16_t> ones512(512, kOneF16);
                    std::vector<q4::ExpertHost> cex(2);
                    for (int s = 0; s < 2; ++s) {
                        cex[s].expert_id = s;
                        cex[s].gate.suh = ones2048.data();
                        cex[s].gate.svh = ones512.data();
                        cex[s].gate.I = 2048;
                        cex[s].gate.O = 512;
                        cex[s].up.suh = ones2048.data();
                        cex[s].up.svh = ones512.data();
                        cex[s].up.I = 2048;
                        cex[s].up.O = 512;
                        cex[s].down.suh = ones512.data();
                        cex[s].down.svh = ones2048.data();
                        cex[s].down.I = 512;
                        cex[s].down.O = 2048;
                    }
                    q4::ColdExpertEngine* ce = nullptr;
                    if (!q4::cold_engine_init_pool_ext(ce, cex.data(), 2, pool_w.data(),
                                                       pool_s.data(), pool_r.data(), true, 2,
                                                       0, err))
                        throw std::runtime_error("cold_engine_init_pool_ext: " + err);
                    q4::cold_engine_arm(ce);
                    for (int s = 0; s < 2; ++s) {
                        const int layer = cold_layers[s];
                        std::vector<float> g, u, d, ref(2048), got(2048);
                        dequant_expert_f32(
                            ct[s].tg->type, ct[s].tg->data, ct[s].tu->type,
                            ct[s].tu->data, ct[s].td->type, ct[s].td->data, 512, 2048, 2048,
                            g, u, d);
                        const float* xin = x_host.data() + size_t(s) * 2048;
                        cold_ref_forward(g, u, d, xin, ref.data(), 1.0f);
                        std::vector<int> task_offset = {0, 1};
                        std::vector<int> entry_expert = {s};
                        std::vector<int> entry_token = {0};
                        std::vector<int> entry_orig = {0};
                        std::vector<float> entry_weight = {1.0f};
                        q4::cold_engine_run_host(ce, xin, 1, task_offset, entry_expert,
                                                 entry_token, entry_orig, entry_weight,
                                                 q4::kColdModeInt8VnniSplit);
                        const float* p = q4::cold_engine_partial_host(ce);
                        bool finite = true;
                        for (int i = 0; i < 2048; ++i) {
                            got[size_t(i)] = p[i];
                            if (!std::isfinite(got[size_t(i)])) finite = false;
                        }
                        const Parity par = compare_f32(got.data(), ref.data(), 2048);
                        const std::string qts = gtype_name(ct[s].tg->type) + "/" +
                                                gtype_name(ct[s].tu->type) + "/" +
                                                gtype_name(ct[s].td->type);
                        ColdCaseJson cj;
                        cj.layer = layer;
                        cj.expert = 0;
                        cj.qtypes = qts;
                        cj.cos = par.cos;
                        cj.rel_l2 = par.rel_l2;
                        cj.max_abs = par.max_abs;
                        cj.finite = finite;
                        cj.ok = finite && par.cos > 0.999;
                        cold_rows.push_back(cj);
                        std::printf("COLD_INT8 L%-2d e0 types=%-14s cos=%.9f relL2=%.4g "
                                    "maxabs=%.4g finite=%d\n",
                                    layer, qts.c_str(), par.cos, par.rel_l2, par.max_abs,
                                    finite ? 1 : 0);
                        const std::string tag =
                            "cold_pack_int8 L" + std::to_string(layer) + " e0";
                        gate(tag + " finite", finite);
                        gate(tag + " cos > 0.999", par.cos > 0.999);
                    }
                    q4::cold_engine_disarm(ce);
                    q4::cold_engine_free(ce);
                    ce = nullptr;
                }
                std::fflush(stdout);

                // ---- (c2) Phase 7B-2d2: cold_pack_expert_fp16 + kColdModeFp16:
                //      L0 e0 & L38 e0 against the float32 dequant reference.
                {
                    const int cold_layers[2] = {0, 38};
                    const size_t estr = size_t(q4::kFp16ExpertElems);
                    std::vector<uint16_t> pool_f16(estr * 2);
                    struct ColdTensors {
                        const q4::GgufTensorRef *tg = nullptr, *tu = nullptr, *td = nullptr;
                    };
                    ColdTensors ct[2];
                    for (int s = 0; s < 2; ++s) {
                        const std::string lp =
                            "blk." + std::to_string(cold_layers[s]) + ".";
                        ct[s].tg = gf.find(lp + "ffn_gate_exps.weight");
                        ct[s].tu = gf.find(lp + "ffn_up_exps.weight");
                        ct[s].td = gf.find(lp + "ffn_down_exps.weight");
                        if (!ct[s].tg || !ct[s].tu || !ct[s].td)
                            throw std::runtime_error(
                                "missing cold fp16 parity tensors for layer " +
                                std::to_string(cold_layers[s]));
                        q4::cold_pack_expert_fp16(
                            ct[s].tg->type, ct[s].tu->type, ct[s].td->type,
                            ct[s].tg->data, ct[s].tu->data, ct[s].td->data,
                            pool_f16.data() + size_t(s) * estr);
                    }
                    std::vector<q4::ExpertHost> cex(2);
                    for (int s = 0; s < 2; ++s) cex[size_t(s)].expert_id = s;
                    q4::ColdExpertEngine* ce = nullptr;
                    if (!q4::cold_engine_init_pool_fp16_ext(
                            ce, cex.data(), 2, nullptr, nullptr, nullptr, false,
                            pool_f16.data(), 2, 0, err))
                        throw std::runtime_error("cold_engine_init_pool_fp16_ext: " + err);
                    q4::cold_engine_arm(ce);
                    for (int s = 0; s < 2; ++s) {
                        const int layer = cold_layers[s];
                        std::vector<float> g, u, d, ref(2048), got(2048);
                        dequant_expert_f32(
                            ct[s].tg->type, ct[s].tg->data, ct[s].tu->type,
                            ct[s].tu->data, ct[s].td->type, ct[s].td->data, 512, 2048, 2048,
                            g, u, d);
                        const float* xin = x_host.data() + size_t(s) * 2048;
                        cold_ref_forward(g, u, d, xin, ref.data(), 1.0f);
                        const std::vector<int> task_offset = {0, 1};
                        const std::vector<int> entry_expert = {s};
                        const std::vector<int> entry_token = {0};
                        const std::vector<int> entry_orig = {0};
                        const std::vector<float> entry_weight = {1.0f};
                        q4::cold_engine_run_host(ce, xin, 1, task_offset, entry_expert,
                                                 entry_token, entry_orig, entry_weight,
                                                 q4::kColdModeFp16);
                        const float* p = q4::cold_engine_partial_host(ce);
                        bool finite = true;
                        for (int i = 0; i < 2048; ++i) {
                            got[size_t(i)] = p[i];
                            if (!std::isfinite(got[size_t(i)])) finite = false;
                        }
                        q4::cold_engine_run_host(ce, xin, 1, task_offset, entry_expert,
                                                 entry_token, entry_orig, entry_weight,
                                                 q4::kColdModeFp16);
                        bool det = finite;
                        for (int i = 0; i < 2048 && det; ++i)
                            if (std::memcmp(&got[size_t(i)], &p[i], sizeof(float)) != 0)
                                det = false;
                        const Parity par = compare_f32(got.data(), ref.data(), 2048);
                        const std::string qts = gtype_name(ct[s].tg->type) + "/" +
                                                gtype_name(ct[s].tu->type) + "/" +
                                                gtype_name(ct[s].td->type);
                        ColdFp16CaseJson cj;
                        cj.layer = layer;
                        cj.expert = 0;
                        cj.qtypes = qts;
                        cj.cos = par.cos;
                        cj.rel_l2 = par.rel_l2;
                        cj.max_abs = par.max_abs;
                        cj.finite = finite;
                        cj.det = det;
                        cj.ok = finite && det && par.cos >= 0.999995 && par.rel_l2 <= 1e-3;
                        cold_fp16_rows.push_back(cj);
                        std::printf("COLD_FP16 L%-2d e0 types=%-14s cos=%.9f relL2=%.4g "
                                    "maxabs=%.4g det=%d finite=%d\n",
                                    layer, qts.c_str(), par.cos, par.rel_l2, par.max_abs,
                                    det ? 1 : 0, finite ? 1 : 0);
                        const std::string tag =
                            "cold_pack_fp16 L" + std::to_string(layer) + " e0";
                        gate(tag + " finite", finite);
                        gate(tag + " cos >= 0.999995", par.cos >= 0.999995);
                        gate(tag + " relL2 <= 1e-3", par.rel_l2 <= 1e-3);
                        gate(tag + " det", det);
                    }
                    q4::cold_engine_disarm(ce);
                    q4::cold_engine_free(ce);
                    ce = nullptr;
                }
                std::fflush(stdout);

                // ---- (d) Phase 7B-2d2: mixed hot+cold (240 hot / 16 cold)
                //      moe_gguf + kColdModeFp16 prefill parity. Also covers
                //      decode M=8 with kColdModeFp16 (per-entry FP16 tasks).
                {
                    constexpr int kMixedHot = 240;
                    constexpr int kMixedCold = 16;
                    const size_t estr = size_t(q4::kFp16ExpertElems);
                    const int mixed_layers[2] = {0, 38};
                    MoeTestGpu mgm;
                    mgm.init(stream, err);
                    for (int li = 0; li < 2; ++li) {
                        const int il = mixed_layers[li];
                        const q4::GgufMoeGpu& W = gpu.layers[size_t(il)].gguf_moe;
                        if (W.n_hot != 256 || int(W.hot_ids.size()) != 256)
                            throw std::runtime_error("mixed test requires all-hot load");
                        for (int e = 0; e < 256; ++e)
                            if (W.hot_ids[size_t(e)] != e)
                                throw std::runtime_error("mixed test requires identity hot slots");
                        const q4::GgufLayerHost& HL = gg_model.gguf.layers[size_t(il)];
                        std::vector<uint16_t> pool_f16(estr * kMixedCold);
                        for (int cs = 0; cs < kMixedCold; ++cs) {
                            const int e = kMixedHot + cs;
                            q4::cold_pack_expert_fp16(
                                HL.gate_exps.ggml_type, HL.up_exps.ggml_type,
                                HL.down_exps.ggml_type,
                                HL.gate_exps.raw_ptr +
                                    size_t(e) * size_t(HL.gate_exps.expert_stride_bytes),
                                HL.up_exps.raw_ptr +
                                    size_t(e) * size_t(HL.up_exps.expert_stride_bytes),
                                HL.down_exps.raw_ptr +
                                    size_t(e) * size_t(HL.down_exps.expert_stride_bytes),
                                pool_f16.data() + size_t(cs) * estr);
                        }
                        std::vector<q4::ExpertHost> cex(kMixedCold);
                        for (int cs = 0; cs < kMixedCold; ++cs) {
                            cex[size_t(cs)] = q4::ExpertHost{};
                            cex[size_t(cs)].expert_id = cs;
                        }
                        q4::ColdExpertEngine* ce = nullptr;
                        if (!q4::cold_engine_init_pool_fp16_ext(
                                ce, cex.data(), kMixedCold, nullptr, nullptr, nullptr, false,
                                pool_f16.data(), kMixedCold, 0, err))
                            throw std::runtime_error(
                                "mixed cold_engine_init_pool_fp16_ext: " + err);
                        q4::cold_engine_arm(ce);
                        const q4::ColdDoorbell* dbg = q4::cold_engine_doorbell_dev(ce);
                        const float* partial_dev = q4::cold_engine_partial_dev(ce);
                        LayerFloatCache cache;
                        build_layer_float_cache(cache, HL.gate_exps.ggml_type,
                                                HL.gate_exps.raw_ptr,
                                                HL.gate_exps.expert_stride_bytes,
                                                HL.up_exps.ggml_type, HL.up_exps.raw_ptr,
                                                HL.up_exps.expert_stride_bytes,
                                                HL.down_exps.ggml_type, HL.down_exps.raw_ptr,
                                                HL.down_exps.expert_stride_bytes, 256, 8);
                        const std::string qts = gtype_name(HL.gate_exps.ggml_type) + "/" +
                                                gtype_name(HL.up_exps.ggml_type) + "/" +
                                                gtype_name(HL.down_exps.ggml_type);
                        struct MixedCaseSpec {
                            int M;
                            bool prefill;
                        };
                        const MixedCaseSpec cases[5] = {{8, false}, {32, true}, {64, true},
                                                        {128, true}, {512, true}};
                        for (int mi = 0; mi < 5; ++mi) {
                            const int M = cases[mi].M;
                            const bool prefill = cases[mi].prefill;
                            const uint32_t seed = 0x7B2C5A00u + uint32_t(il) * 131u +
                                                  uint32_t(M) * 17u;
                            const RouteCase rc =
                                make_mixed_route_case(M, seed, kMixedHot, kMixedCold);
                            std::vector<float> out_a, out_b, ref(size_t(M) * 2048);
                            run_moe_mixed_gpu(mgm, W, rc, prefill, dbg, partial_dev,
                                              q4::kColdModeFp16, stream, out_a);
                            run_moe_mixed_gpu(mgm, W, rc, prefill, dbg, partial_dev,
                                              q4::kColdModeFp16, stream, out_b);
                            const bool det =
                                (out_a.size() == out_b.size() &&
                                 std::memcmp(out_a.data(), out_b.data(),
                                             out_a.size() * sizeof(float)) == 0);
                            bool finite = true;
                            for (float v : out_a)
                                if (!std::isfinite(v)) finite = false;
                            moe_ref_eval(cache, rc.x.data(), M, rc.top_ids.data(),
                                         rc.top_w.data(), ref.data(), 8);
                            const Parity par = compare_f32(out_a.data(), ref.data(), ref.size());
                            MixedCaseJson mj;
                            mj.layer = il;
                            mj.M = M;
                            mj.n_hot = kMixedHot;
                            mj.n_cold = kMixedCold;
                            mj.cold_routes = 2 * M;
                            mj.total_routes = 8 * M;
                            mj.path = prefill ? "prefill" : "decode";
                            mj.qtypes = qts;
                            mj.cos = par.cos;
                            mj.rel_l2 = par.rel_l2;
                            mj.max_abs = par.max_abs;
                            mj.det = det;
                            mj.ok = det && finite && par.cos >= 0.999995 &&
                                    par.rel_l2 <= 1e-3;
                            mixed_rows.push_back(mj);
                            std::printf("MOE_MIXED L%-2d M=%-3d %-7s hot=%d cold=%d "
                                        "cold_routes=%d/%d types=%-14s cos=%.9f relL2=%.4g "
                                        "maxabs=%.4g det=%d finite=%d\n",
                                        il, M, mj.path.c_str(), kMixedHot, kMixedCold,
                                        mj.cold_routes, mj.total_routes, qts.c_str(),
                                        par.cos, par.rel_l2, par.max_abs, det ? 1 : 0,
                                        finite ? 1 : 0);
                            const std::string tag = "moe_mixed L" + std::to_string(il) +
                                                    " M=" + std::to_string(M) + " " +
                                                    mj.path;
                            gate(tag + " cos >= 0.999995", par.cos >= 0.999995);
                            gate(tag + " relL2 <= 1e-3", par.rel_l2 <= 1e-3);
                            gate(tag + " det", det);
                            gate(tag + " finite", finite);
                        }
                        q4::cold_engine_disarm(ce);
                        q4::cold_engine_free(ce);
                        ce = nullptr;
                    }
                    mgm.free_all();
                }
                std::fflush(stdout);
            }

            ctx_rows.push_back(r);
            q4::free_qwen4_gpu(gpu);
            G_CUDA_TRY(cudaDeviceSynchronize());
        }
        G_CUDA_TRY(cudaFree(d_x));
        G_CUDA_TRY(cudaFree(d_res));
        G_CUDA_TRY(cudaFree(d_y8));
        G_CUDA_TRY(cudaStreamDestroy(stream));
        std::fflush(stdout);

        // =====================================================================
        // JSON output
        // =====================================================================
        std::filesystem::path jp(json_path);
        if (jp.has_parent_path()) std::filesystem::create_directories(jp.parent_path());
        std::ostringstream o;
        o << "{\n";
        o << "  \"test\": \"citrus_gguf_test\",\n";
        o << "  \"environment\": {\n";
        o << "    \"host_cpu\": " << jstr(cpu_model()) << ",\n";
        o << "    \"gpu\": " << jstr(prop.name) << ",\n";
        o << "    \"sm\": " << prop.major * 10 + prop.minor << ",\n";
        o << "    \"sms\": " << prop.multiProcessorCount << ",\n";
        o << "    \"no_turbo\": " << read_int_file("/sys/devices/system/cpu/intel_pstate/no_turbo") << ",\n";
        o << "    \"cuda_driver\": " << drv << ", \"cuda_runtime\": " << rt << ",\n";
        o << "    \"gguf_path\": " << jstr(gguf_path) << ",\n";
        o << "    \"exl3_dir\": " << jstr(exl3_dir) << "\n";
        o << "  },\n";
        o << "  \"schema\": {\n";
        o << "    \"exl3_s\": " << jnum(schema_ex_s, 6) << ", \"gguf_s\": " << jnum(schema_gg_s, 6) << ",\n";
        o << "    \"exl3_tensors\": " << ex_model.total_tensors << ", \"exl3_dense_K\": " << ex_model.dense_bits << ",\n";
        o << "    \"gguf_tensors\": " << gg_model.total_tensors << ", \"gguf_shards\": " << gg_model.gguf.file.n_shards() << ",\n";
        o << "    \"gguf_consumed\": " << gg_model.gguf.consumed_tensors << ", \"gguf_unmapped_mtp\": " << gg_model.gguf.unmapped_tensors << ",\n";
        o << "    \"n_gdn\": " << gg_model.n_gdn << ", \"n_qsa\": " << gg_model.n_qsa << ",\n";
        o << "    \"gguf_file_bytes\": " << gg_model.gguf.file.file_bytes() << ",\n";
        o << "    \"embed_tensor\": \"BF16 [248320][2048]\", \"lm_head\": \"Q6_K [248320][2048] (397.85 MiB)\",\n";
        o << "    \"norm_shifts\": {\"hc_*/output_hc\": \"gamma-1 (raw F16)\", \"q_norm/k_norm/indexer\": \"gamma raw F32\", \"ple_norm_*\": \"gamma-1 -> BF16 raw\", \"ssm_norm\": \"raw F32 (no +1)\"}\n";
        o << "  },\n";

        o << "  \"dequant\": [\n";
        for (size_t i = 0; i < type_results.size(); ++i) {
            const auto& r = type_results[i];
            o << "    {" << "\"label\":" << jstr(r.label) << ",\"type\":" << r.type
              << ",\"tensor\":" << jstr(r.tensor) << ",\"row_bytes\":" << r.row_bytes
              << ",\"nbytes\":" << r.nbytes << ",\"rows_total\":" << r.rows_total
              << ",\"stride_ok\":" << (r.stride_ok ? "true" : "false")
              << ",\"finite\":" << (r.finite ? "true" : "false")
              << ",\"ref_max_abs_diff\":" << jnum(r.max_abs_ref_diff, 6)
              << ",\"ref_ok\":" << (r.ref_ok ? "true" : "false")
              << ",\"q2_0_exact\":" << (r.q2_0_exact ? "true" : "false")
              << ",\"std\":" << jnum(r.std_val, 6) << "}"
              << (i + 1 < type_results.size() ? "," : "") << "\n";
        }
        o << "  ],\n";
        o << "  \"exl3_expert_corr\": [\n";
        for (size_t i = 0; i < corr_results.size(); ++i) {
            const auto& r = corr_results[i];
            o << "    {\"label\":" << jstr(r.label) << ",\"pearson\":" << jnum(r.pearson, 8)
              << ",\"rel_l2\":" << jnum(r.rel_l2, 6) << ",\"std_gg\":" << jnum(r.std_gg, 6)
              << ",\"std_ex\":" << jnum(r.std_ex, 6) << "}"
              << (i + 1 < corr_results.size() ? "," : "") << "\n";
        }
        if (mtp_corr_present) {
            if (!corr_results.empty()) o << ",\n";
            const auto& r = q4_mtp_corr;
            o << "    {\"label\":" << jstr(r.label) << ",\"pearson\":" << jnum(r.pearson, 8)
              << ",\"rel_l2\":" << jnum(r.rel_l2, 6) << ",\"std_gg\":" << jnum(r.std_gg, 6)
              << ",\"std_ex\":" << jnum(r.std_ex, 6) << "}\n";
        } else {
            o << "\n";
        }
        o << "  ],\n";

        o << "  \"host_parity\": {\n";
        o << "    \"embed_tokens\": {\"cos\":" << jnum(emb_par.cos) << ",\"rel_l2\":" << jnum(emb_par.rel_l2)
          << ",\"max_abs\":" << jnum(emb_par.max_abs, 6) << "},\n";
        o << "    \"ple_layer1\": {\"cos\":" << jnum(ple_par.cos) << ",\"rel_l2\":" << jnum(ple_par.rel_l2)
          << ",\"max_abs\":" << jnum(ple_par.max_abs, 6) << "},\n";
        o << "    \"ngram_rows\": [";
        for (size_t i = 0; i < ng_rows.size(); ++i) {
            const auto& r = ng_rows[i];
            o << "{\"head\":" << r.head << ",\"row\":" << r.row << ",\"corr\":" << jnum(r.corr, 8)
              << ",\"rel_l2\":" << jnum(r.rel_l2, 6) << "}"
              << (i + 1 < ng_rows.size() ? "," : "");
        }
        o << "],\n";
        o << "    \"tokens8\": [";
        for (size_t i = 0; i < toks8.size(); ++i) o << (i ? "," : "") << toks8[i];
        o << "]\n";
        o << "  },\n";

        o << "  \"gpu_parity\": {\n";
        o << "    \"config\": {\"dense_quant\":\"Q8/Q8/Q8/Q8 (parity isolation)\",\"kv_mode\":3,\"ctx_tokens\":8192},\n";
        o << "    \"gguf_load\": {\"hot_per_layer\":" << parity_gg_hot << ",\"cold_per_layer\":" << parity_gg_cold
          << ",\"wall_s\":" << jnum(parity_gg_wall_s, 4) << ",\"free_after_mib\":" << jnum(parity_gg_free_mib, 3) << "},\n";
        o << "    \"gdn_layer0\": {\"cos\":" << jnum(pres.gdn.cos) << ",\"rel_l2\":" << jnum(pres.gdn.rel_l2)
          << ",\"max_abs\":" << jnum(pres.gdn.max_abs, 6) << "},\n";
        o << "    \"qsa_layer3\": {\"cos\":" << jnum(pres.qsa.cos) << ",\"rel_l2\":" << jnum(pres.qsa.rel_l2)
          << ",\"max_abs\":" << jnum(pres.qsa.max_abs, 6) << "},\n";
        o << "    \"hc_layer0\": {\n";
        o << "      \"attn\": {\"mixed\":{\"cos\":" << jnum(pres.hca_m.cos) << ",\"rel_l2\":" << jnum(pres.hca_m.rel_l2)
          << "},\"inj\":{\"cos\":" << jnum(pres.hca_i.cos) << ",\"rel_l2\":" << jnum(pres.hca_i.rel_l2) << "}},\n";
        o << "      \"mlp\": {\"mixed\":{\"cos\":" << jnum(pres.hcm_m.cos) << ",\"rel_l2\":" << jnum(pres.hcm_m.rel_l2)
          << "},\"inj\":{\"cos\":" << jnum(pres.hcm_i.cos) << ",\"rel_l2\":" << jnum(pres.hcm_i.rel_l2) << "}}\n";
        o << "    },\n";
        o << "    \"router_shared_layer0\": {\"shared_gated\":{\"cos\":" << jnum(pres.sh.cos)
          << ",\"rel_l2\":" << jnum(pres.sh.rel_l2) << "},\"top_weights\":{\"cos\":" << jnum(pres.topw.cos)
          << ",\"rel_l2\":" << jnum(pres.topw.rel_l2) << "},\"top_ids_match\":" << pres.ids_match
          << ",\"top_ids_total\":" << pres.ids_total << "},\n";
        o << "    \"hot_arena_exact_bytes\":" << (pres.hot_bytes_ok ? "true" : "false")
          << ", \"lm_head_arena_exact_bytes\":" << (pres.lm_bytes_ok ? "true" : "false") << "\n";
        o << "  },\n";

        // ---- Phase 7B-2 parity JSON: lm_head_q6k / moe_gguf / cold INT8 ----
        o << "  \"lm_head_q6k\": {\n";
        o << "    \"ran\": " << (lm_json.ran ? "true" : "false")
          << ", \"arena_ptr_ok\": " << (lm_json.arena_ptr_ok ? "true" : "false") << ",\n";
        auto emit_lm_case = [&](const char* name, const LmCaseJson& c, bool trailing) {
            o << "    \"" << name << "\": {\"fwd_cos\":" << jnum(c.fwd_cos)
              << ",\"fwd_rel_l2\":" << jnum(c.fwd_rel_l2)
              << ",\"fwd_max_abs\":" << jnum(c.fwd_max_abs, 6)
              << ",\"argmax_match\":" << c.argmax_match
              << ",\"argmax_total\":" << c.argmax_total
              << ",\"fused_argmax_match\":" << c.fused_argmax_match
              << ",\"fused_argmax_total\":" << c.fused_argmax_total
              << ",\"fwd_det\":" << (c.fwd_det ? "true" : "false")
              << ",\"fused_det\":" << (c.fused_det ? "true" : "false") << "}"
              << (trailing ? "," : "") << "\n";
        };
        emit_lm_case("T1", lm_json.t1, true);
        emit_lm_case("T8", lm_json.t8, true);
        o << "    \"topk16\": {\"rows\":" << lm_json.topk.rows
          << ",\"scan_blocks\":" << lm_json.topk.scan_blocks
          << ",\"ids_match\":" << lm_json.topk.ids_match
          << ",\"ids_total\":" << lm_json.topk.ids_total
          << ",\"cos\":" << jnum(lm_json.topk.cos)
          << ",\"rel_l2\":" << jnum(lm_json.topk.rel_l2)
          << ",\"max_abs\":" << jnum(lm_json.topk.max_abs, 6)
          << ",\"det\":" << (lm_json.topk.det ? "true" : "false")
          << ",\"shortlist\":" << (lm_json.topk.shortlist ? "true" : "false") << "}\n";
        o << "  },\n";

        o << "  \"moe_gguf\": [\n";
        for (size_t i = 0; i < moe_rows.size(); ++i) {
            const auto& r = moe_rows[i];
            o << "    {\"layer\":" << r.layer << ",\"M\":" << r.M
              << ",\"path\":" << jstr(r.path) << ",\"qtypes\":" << jstr(r.qtypes)
              << ",\"cos\":" << jnum(r.cos) << ",\"rel_l2\":" << jnum(r.rel_l2)
              << ",\"max_abs\":" << jnum(r.max_abs, 6)
              << ",\"det\":" << (r.det ? "true" : "false")
              << ",\"ok\":" << (r.ok ? "true" : "false") << "}"
              << (i + 1 < moe_rows.size() ? "," : "") << "\n";
        }
        o << "  ],\n";

        o << "  \"cold_pack_expert_fp32_int8\": [\n";
        for (size_t i = 0; i < cold_rows.size(); ++i) {
            const auto& r = cold_rows[i];
            o << "    {\"layer\":" << r.layer << ",\"expert\":" << r.expert
              << ",\"qtypes\":" << jstr(r.qtypes) << ",\"cos\":" << jnum(r.cos)
              << ",\"rel_l2\":" << jnum(r.rel_l2)
              << ",\"max_abs\":" << jnum(r.max_abs, 6)
              << ",\"finite\":" << (r.finite ? "true" : "false")
              << ",\"ok\":" << (r.ok ? "true" : "false") << "}"
              << (i + 1 < cold_rows.size() ? "," : "") << "\n";
        }
        o << "  ],\n";

        o << "  \"cold_pack_expert_fp16\": [\n";
        for (size_t i = 0; i < cold_fp16_rows.size(); ++i) {
            const auto& r = cold_fp16_rows[i];
            o << "    {\"layer\":" << r.layer << ",\"expert\":" << r.expert
              << ",\"qtypes\":" << jstr(r.qtypes) << ",\"cos\":" << jnum(r.cos)
              << ",\"rel_l2\":" << jnum(r.rel_l2)
              << ",\"max_abs\":" << jnum(r.max_abs, 6)
              << ",\"det\":" << (r.det ? "true" : "false")
              << ",\"finite\":" << (r.finite ? "true" : "false")
              << ",\"ok\":" << (r.ok ? "true" : "false") << "}"
              << (i + 1 < cold_fp16_rows.size() ? "," : "") << "\n";
        }
        o << "  ],\n";

        o << "  \"moe_gguf_mixed\": [\n";
        for (size_t i = 0; i < mixed_rows.size(); ++i) {
            const auto& r = mixed_rows[i];
            o << "    {\"layer\":" << r.layer << ",\"M\":" << r.M
              << ",\"hot\":" << r.n_hot << ",\"cold\":" << r.n_cold
              << ",\"cold_routes\":" << r.cold_routes
              << ",\"total_routes\":" << r.total_routes
              << ",\"path\":" << jstr(r.path) << ",\"qtypes\":" << jstr(r.qtypes)
              << ",\"cos\":" << jnum(r.cos) << ",\"rel_l2\":" << jnum(r.rel_l2)
              << ",\"max_abs\":" << jnum(r.max_abs, 6)
              << ",\"det\":" << (r.det ? "true" : "false")
              << ",\"ok\":" << (r.ok ? "true" : "false") << "}"
              << (i + 1 < mixed_rows.size() ? "," : "") << "\n";
        }
        o << "  ],\n";

        o << "  \"vram_table\": [\n";
        for (size_t i = 0; i < ctx_rows.size(); ++i) {
            const auto& r = ctx_rows[i];
            o << "    {\"ctx_tokens\":" << r.ctx << ",\"kv_mode\":" << r.kv_mode
              << ",\"hot_per_layer\":" << r.hot << ",\"cold_per_layer\":" << r.cold
              << ",\"hot_uploaded\":" << r.hot_uploaded
              << ",\"free_before_mib\":" << jnum(r.free_before_mib, 3)
              << ",\"free_after_load_mib\":" << jnum(r.free_after_mib, 3)
              << ",\"load_wall_s\":" << jnum(r.wall_s, 4)
              << ",\"schema_s\":" << jnum(r.schema_s, 4)
              << ",\"plan_s\":" << jnum(r.plan_s, 4)
              << ",\"alloc_s\":" << jnum(r.alloc_s, 4)
              << ",\"dense_pack_s\":" << jnum(r.pack_s, 4)
              << ",\"dense_upload_s\":" << jnum(r.dup_s, 4)
              << ",\"lm_upload_s\":" << jnum(r.lm_s, 4)
              << ",\"hot_upload_s\":" << jnum(r.hot_s, 4)
              << ",\"load_internal_s\":" << jnum(r.total_s, 4)
              << ",\"rss_mib\":" << jnum(r.rss_mib, 2)
              << ",\"hwm_mib\":" << jnum(r.hwm_mib, 2)
              << ",\"designed_vram_bytes\":" << r.designed
              << ",\"usable_vram_bytes\":" << r.usable
              << ",\"headroom_bytes\":" << r.headroom
              << ",\"dense_total_bytes\":" << r.dense_bytes
              << ",\"lm_head_bytes\":" << r.lm_bytes
              << ",\"kv_cache_bytes\":" << r.kv_bytes
              << ",\"gdn_state_bytes\":" << r.gdn_state
              << ",\"workspace_bytes\":" << r.workspace
              << ",\"reserve_bytes\":" << r.reserve
              << ",\"hot_experts_bytes\":" << r.hot_bytes
              << ",\"cold_int8_bytes\":" << r.cold_int8_bytes
              << ",\"gguf_expert_bytes_all\":" << r.gguf_expert_bytes_all << "}"
              << (i + 1 < ctx_rows.size() ? "," : "") << "\n";
        }
        o << "  ],\n";

        o << "  \"gates\": {" << gates_detail.str() << "},\n";
        o << "  \"gate_ok\": " << (gate_ok ? "true" : "false") << "\n";
        o << "}\n";
        std::ofstream ofs(json_path);
        if (!ofs) throw std::runtime_error("cannot write " + json_path);
        ofs << o.str();
        ofs.close();
        std::printf("JSON written: %s\n", json_path.c_str());
        std::printf("CITRUS_GGUF_TEST: %s\n", gate_ok ? "PASS" : "FAIL");
        return gate_ok ? 0 : 2;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "citrus_gguf_test fatal: %s\n", ex.what());
        return 1;
    }
}
