#include "reference/qwen4_ref.h"

#include "common/half.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <functional>
#include <numeric>
#include <thread>

namespace q4 {
namespace {

inline double bf16_d(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return double(f);
}

inline double h16_d(uint16_t h) { return double(half_to_float(h)); }

inline double f16_round_d(double v) {
    const float f = float(v);
    const uint16_t h = float_to_half_bits(f);
    return double(half_to_float(h));
}

const std::vector<double>& lut_d() {
    static const std::vector<double> t = [] {
        const auto& f = mul1_codebook_float();
        std::vector<double> v(65536);
        for (int i = 0; i < 65536; ++i) v[i] = double(f[i]);
        return v;
    }();
    return t;
}

void fwht128_d(double* v) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += len << 1) {
            for (int j = 0; j < len; ++j) {
                const double a = v[i + j];
                const double b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    constexpr double s = 0.08838834764831844055010554526311;
    for (int i = 0; i < 128; ++i) v[i] *= s;
}

void fwht256_d(double* v) {
    for (int len = 1; len < 256; len <<= 1) {
        for (int i = 0; i < 256; i += len << 1) {
            for (int j = 0; j < len; ++j) {
                const double a = v[i + j];
                const double b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    constexpr double s = 0.0625;  // 1/sqrt(256)
    for (int i = 0; i < 256; ++i) v[i] *= s;
}

const int* rmap_table() {
    static const std::vector<int> r = [] {
        std::vector<int> v(256);
        for (int p = 0; p < 256; ++p) {
            const int t = p >> 3, j = p & 7;
            v[p] = 2 * (t & 3) + (j & 1) + 8 * ((j >> 1) & 1);
        }
        return v;
    }();
    return r.data();
}
const int* cmap_table() {
    static const std::vector<int> c = [] {
        std::vector<int> v(256);
        for (int p = 0; p < 256; ++p) {
            const int t = p >> 3, j = p & 7;
            v[p] = (t >> 2) + 8 * ((j >> 2) & 1);
        }
        return v;
    }();
    return c.data();
}

template <class F>
void pfor(int n, int nthreads, F fn) {
    if (n <= 0) return;
    nthreads = std::max(1, std::min(nthreads, n));
    if (nthreads == 1) {
        for (int i = 0; i < n; ++i) fn(i);
        return;
    }
    std::atomic<int> next{0};
    std::vector<std::thread> th;
    th.reserve(nthreads);
    for (int t = 0; t < nthreads; ++t) {
        th.emplace_back([&] {
            for (;;) {
                const int i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= n) return;
                fn(i);
            }
        });
    }
    for (auto& x : th) x.join();
}

// Decode one 128x128 raw tile block into A[out_local][in_local] = W_hat^T (no H/scales).
void decode_block_raw(const Exl3MatrixHost& m, int ob, int ib, double* A) {
    const int bits = m.bits;
    const int tlw = m.tile_words;  // uint16 words per tile
    const int nw32 = tlw / 2;
    const int TO = m.O / 16;
    const double* lut = lut_d().data();
    const int* rmap = rmap_table();
    const int* cmap = cmap_table();
    const int Bbits = 256 * bits;
    uint32_t u[64];
    for (int ot = 0; ot < 8; ++ot) {
        const int tb = ob * 8 + ot;
        for (int it = 0; it < 8; ++it) {
            const int ta = ib * 8 + it;
            const uint16_t* tile = m.trellis + (size_t(ta) * TO + tb) * tlw;
            for (int q = 0; q < nw32; ++q)
                u[q] = uint32_t(tile[2 * q]) | (uint32_t(tile[2 * q + 1]) << 16);
            const int obase = ot * 16;
            const int ibase = it * 16;
            for (int p = 0; p < 256; ++p) {
                const int e = (p + 1) * bits + Bbits;
                const int s = e - 16;
                const int q0 = s >> 5;
                const int q1r = (e - 1) >> 5;
                const int shift = (q1r + 1) * 32 - e;
                const uint64_t merged = (uint64_t(u[q0 % nw32]) << 32) | u[q1r % nw32];
                const uint32_t st = uint32_t((merged >> shift) & 0xFFFFull);
                A[(obase + cmap[p]) * 128 + (ibase + rmap[p])] = lut[st];
            }
        }
    }
}

// Apply block transforms H_I/suh and H_O/svh; M[o][i] = T[i*128+o].
void transform_block(const Exl3MatrixHost& m, int ob, int ib, double* A, double* T) {
    for (int o = 0; o < 128; ++o) {
        double* row = A + o * 128;
        fwht128_d(row);
        for (int i = 0; i < 128; ++i) row[i] *= h16_d(m.suh[ib * 128 + i]);
    }
    for (int o = 0; o < 128; ++o) {
        const double* row = A + o * 128;
        for (int i = 0; i < 128; ++i) T[i * 128 + o] = row[i];
    }
    for (int i = 0; i < 128; ++i) {
        double* row = T + i * 128;
        fwht128_d(row);
        for (int o = 0; o < 128; ++o) row[o] *= h16_d(m.svh[ob * 128 + o]);
    }
}

void matmul_d(const double* W, int O, int I, const double* X, int T, double* Y, int nthreads) {
    pfor(O, nthreads, [&](int o) {
        const double* wrow = W + size_t(o) * I;
        for (int t = 0; t < T; ++t) {
            const double* xr = X + size_t(t) * I;
            double acc = 0.0;
            for (int i = 0; i < I; ++i) acc += wrow[i] * xr[i];
            Y[size_t(t) * O + o] = acc;
        }
    });
}

void matmul_f16_d(const uint16_t* W, int O, int I, const double* X, int T, double* Y,
                  int nthreads) {
    pfor(O, nthreads, [&](int o) {
        const uint16_t* wrow = W + size_t(o) * I;
        for (int t = 0; t < T; ++t) {
            const double* xr = X + size_t(t) * I;
            double acc = 0.0;
            for (int i = 0; i < I; ++i) acc += h16_d(wrow[i]) * xr[i];
            Y[size_t(t) * O + o] = acc;
        }
    });
}

void rmsnorm_d(const double* x, int n, const double* gamma, double* out) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    const double r = 1.0 / std::sqrt(ss / double(n) + 1e-6);
    for (int i = 0; i < n; ++i) out[i] = (x[i] * r) * (gamma ? gamma[i] : 1.0);
}

double rope_step() {
    static const double v = double(std::pow(1e7f, -2.0f / 64.0f));
    return v;
}

void rope_apply_d(double* v, int W, int pos) {
    static const float stepf = std::pow(1e7f, -2.0f / 64.0f);
    const int half = 32;  // n_rot=64
    for (int i = 0; i < half; ++i) {
        float phi = float(pos);
        for (int j = 0; j < i; ++j) phi *= stepf;
        const double cs = std::cos(double(phi));
        const double sn = std::sin(double(phi));
        const double x0 = v[i], x1 = v[i + half];
        v[i] = x0 * cs - x1 * sn;
        v[i + half] = x0 * sn + x1 * cs;
    }
}

inline double sigmoid_d(double x) { return 1.0 / (1.0 + std::exp(-x)); }

}  // namespace

bool ref_decode_matrix(const Exl3MatrixHost& m, RefMatrix& out, int nthreads, std::string& err) {
    if (m.I % 128 != 0 || m.O % 128 != 0) {
        err = "ref_decode_matrix: I/O must be multiples of 128";
        return false;
    }
    out.O = m.O;
    out.I = m.I;
    out.w.assign(size_t(m.O) * m.I, 0.0);
    out.ok = false;
    const int obn = m.O / 128, ibn = m.I / 128;
    pfor(obn * ibn, nthreads, [&](int b) {
        const int ob = b / ibn;
        const int ib = b % ibn;
        std::vector<double> A(128 * 128), T(128 * 128);
        decode_block_raw(m, ob, ib, A.data());
        transform_block(m, ob, ib, A.data(), T.data());
        for (int o = 0; o < 128; ++o) {
            double* dst = out.w.data() + size_t(ob * 128 + o) * m.I + ib * 128;
            for (int i = 0; i < 128; ++i) dst[i] = T[i * 128 + o];
        }
    });
    out.ok = true;
    return true;
}

void ref_embed_decode_row(const Qwen4Model& model, int token, double* out) {
    if (model.embed.weight_bf16 != nullptr) {
        // 4.00bpw-sc plain BF16 [vocab][2048] weight (exact bf16 -> double).
        const uint16_t* src = model.embed.weight_bf16 + size_t(token) * Qwen4Config::kHidden;
        for (int i = 0; i < Qwen4Config::kHidden; ++i) out[i] = bf16_d(src[i]);
        return;
    }
    const double* lut = lut_d().data();
    const uint16_t* row = model.embed.trellis + size_t(token) * Qwen4Config::kEmbedWords;
    for (int g = 0; g < 8; ++g) {
        const uint16_t* blk = row + g * 97;
        const double scale = h16_d(blk[0]);
        const uint16_t* words = blk + 1;
        uint32_t sym[256];
        for (int i = 0; i < 256; ++i) {
            const int bit = i * 6;
            const int w = bit >> 4;
            const int sh = bit & 15;
            const uint32_t win = uint32_t(words[w]) |
                                 (uint32_t(words[w + 1 == 96 ? 0 : w + 1]) << 16);
            sym[i] = (win >> sh) & 63u;
        }
        double* dst = out + g * 256;
        for (int i = 0; i < 256; ++i) {
            const uint32_t st = (sym[i] | (sym[(i + 255) & 255] << 6) |
                                 (sym[(i + 254) & 255] << 12)) & 0xFFFFu;
            dst[i] = lut[st] * scale;
        }
        fwht256_d(dst);
        const uint16_t* sg = model.embed.signs + g * 256;
        for (int i = 0; i < 256; ++i) dst[i] *= h16_d(sg[i]);
    }
}

void ref_ngram_decode_row(const NgramHost& ngram, int64_t row, int head, double* out) {
    if (ngram.q8_rows != nullptr) {
        // GGUF: folded-bias Q8_0 row (4 x 34-byte blocks); no bias add.
        const uint8_t* rec = ngram.q8_rows + size_t(row) * size_t(ngram.q8_row_bytes);
        for (int b = 0; b < 4; ++b) {
            const uint8_t* blk = rec + size_t(b) * 34;
            uint16_t hb = 0;
            std::memcpy(&hb, blk, 2);
            const double d = h16_d(hb);
            const int8_t* q = reinterpret_cast<const int8_t*>(blk + 2);
            for (int i = 0; i < 32; ++i) out[b * 32 + i] = d * double(q[i]);
        }
        return;
    }
    const double* lut = lut_d().data();
    const int64_t shard = row / Qwen4Config::kNgramShardRows;
    const int64_t local = row % Qwen4Config::kNgramShardRows;
    const uint16_t* rec = ngram.shard_rows[size_t(shard)] +
                          size_t(local) * Qwen4Config::kNgramRowWords;
    const double scale = h16_d(rec[0]);
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(rec + 1);
    const uint16_t* bias = ngram.head_bias + size_t(head) * 128;
    uint32_t prev = bytes[127];
    for (int i = 0; i < 128; ++i) {
        const uint32_t cur = bytes[i];
        const uint32_t st = (prev << 8) | cur;
        out[i] = lut[st] * scale + h16_d(bias[i]);
        prev = cur;
    }
}

// ===========================================================================
// PLE reference
// ===========================================================================
bool ple_ref_init(PleRef& r, const Qwen4Model& model) {
    r = PleRef{};
    r.model = &model;
    r.gamma_key.resize(8192);
    r.gamma_query.resize(8192);
    r.gamma_conv.resize(8192);
    r.conv_w.resize(8192 * 4);
    for (int i = 0; i < 8192; ++i) {
        r.gamma_key[i] = 1.0 + bf16_d(model.ple.norm_key[i]);
        r.gamma_query[i] = 1.0 + bf16_d(model.ple.norm_query[i]);
        r.gamma_conv[i] = 1.0 + bf16_d(model.ple.norm_conv[i]);
    }
    for (int i = 0; i < 8192 * 4; ++i) r.conv_w[i] = h16_d(model.ple.conv1d[i]);
    r.history.assign(8192 * 9, 0.0);
    ple_ref_reset(r);
    return true;
}

void ple_ref_reset(PleRef& r) {
    std::fill(r.history.begin(), r.history.end(), 0.0);
    r.last_tokens[0] = r.last_tokens[1] = -1;
    r.seq_len = 0;
}

bool ple_ref_forward(PleRef& r, const int* tokens, int T, const float* h_in, double* h_out,
                     int pos0, std::string& err) {
    if (!r.model) { err = "ple_ref not initialized"; return false; }
    if (pos0 != r.seq_len) { err = "ple_ref: pos0 mismatch"; return false; }
    const Qwen4Model& model = *r.model;
    const int64_t eos = Qwen4Config::kEosTokenId;
    int64_t off[16] = {}, vsz[16] = {};
    uint64_t mul[3] = {};
    for (int h = 0; h < 16; ++h) {
        std::memcpy(&off[h], model.ngram.head_offsets + h, 8);
        std::memcpy(&vsz[h], model.ngram.head_vocab_sizes + h, 8);
    }
    for (int j = 0; j < 3; ++j) std::memcpy(&mul[j], model.ngram.layer_multipliers + j, 8);
    std::vector<int64_t> ext(T + 2, -1);
    if (pos0 >= 2) ext[0] = r.last_tokens[0];
    if (pos0 >= 1) ext[1] = r.last_tokens[1];
    for (int t = 0; t < T; ++t) ext[2 + t] = tokens[t];
    // ngram embeddings z_emb [T][2048]
    std::vector<double> zemb(size_t(T) * 2048, 0.0);
    for (int t = 0; t < T; ++t) {
        uint64_t c[3];
        c[0] = uint64_t(tokens[t]);
        bool cut = false;
        for (int s = 1; s <= 2; ++s) {
            if (cut) { c[s] = uint64_t(eos); continue; }
            const int idx = 2 + t - s;
            const int64_t v = (idx >= 0) ? ext[idx] : -1;
            if (v < 0 || v == eos) { c[s] = uint64_t(eos); cut = true; }
            else c[s] = uint64_t(v);
        }
        const uint64_t z2 = (c[0] * mul[0]) ^ (c[1] * mul[1]);
        const uint64_t z3 = z2 ^ (c[2] * mul[2]);
        for (int h = 0; h < 16; ++h) {
            const uint64_t z = (h < 8) ? z2 : z3;
            const int64_t row = int64_t((z % uint64_t(vsz[h])) + uint64_t(off[h]));
            ref_ngram_decode_row(model.ngram, row, h, &zemb[size_t(t) * 2048 + h * 128]);
        }
    }
    // Projections (F16 weights x double z) single-thread rows; reference speed ok.
    std::vector<double> kappa(size_t(T) * 8192, 0.0), val(size_t(T) * 2048, 0.0);
    for (int t = 0; t < T; ++t) {
        const double* z = &zemb[size_t(t) * 2048];
        for (int o = 0; o < 8192; ++o) {
            const uint16_t* wr = model.ple.key_proj + size_t(o) * 2048;
            double acc = 0.0;
            for (int i = 0; i < 2048; ++i) acc += h16_d(wr[i]) * z[i];
            kappa[size_t(t) * 8192 + o] = acc;
        }
        for (int o = 0; o < 2048; ++o) {
            const uint16_t* wr = model.ple.value_proj + size_t(o) * 2048;
            double acc = 0.0;
            for (int i = 0; i < 2048; ++i) acc += h16_d(wr[i]) * z[i];
            val[size_t(t) * 2048 + o] = acc;
        }
    }
    const double cE = 1.0 / std::sqrt(2048.0);
    std::vector<double> khat(2048), qhat(2048), u(8192), n(8192);
    for (int t = 0; t < T; ++t) {
        const double* hrow = nullptr;
        std::vector<double> hrow_d(8192);
        for (int i = 0; i < 8192; ++i) hrow_d[i] = double(h_in[size_t(t) * 8192 + i]);
        hrow = hrow_d.data();
        const double* krow = &kappa[size_t(t) * 8192];
        const double* vrow = &val[size_t(t) * 2048];
        for (int s = 0; s < 4; ++s) {
            rmsnorm_d(krow + s * 2048, 2048, &r.gamma_key[s * 2048], khat.data());
            rmsnorm_d(hrow + s * 2048, 2048, &r.gamma_query[s * 2048], qhat.data());
            double sum = 0.0;
            for (int e = 0; e < 2048; ++e) sum += khat[e] * qhat[e];
            const double a = sum * cE;
            const double mag = std::sqrt(std::max(std::fabs(a), 1e-6));
            const double sm = (a > 0.0) ? mag : (a < 0.0 ? -mag : 0.0);
            const double gate = sigmoid_d(sm);
            for (int e = 0; e < 2048; ++e) u[s * 2048 + e] = vrow[e] * gate;
            rmsnorm_d(&u[s * 2048], 2048, &r.gamma_conv[s * 2048], &n[s * 2048]);
        }
        for (int c = 0; c < 8192; ++c) {
            double* hc = &r.history[size_t(c) * 9];
            const double* w = &r.conv_w[size_t(c) * 4];
            double y = w[0] * hc[0] + w[1] * hc[3] + w[2] * hc[6] + w[3] * n[c];
            const double o = y / (1.0 + std::exp(-y));
            h_out[size_t(t) * 8192 + c] = hrow[c] + (u[c] + o);
            for (int k = 0; k < 8; ++k) hc[k] = hc[k + 1];
            hc[8] = n[c];
        }
    }
    if (T >= 2) { r.last_tokens[0] = tokens[T - 2]; r.last_tokens[1] = tokens[T - 1]; }
    else { r.last_tokens[0] = r.last_tokens[1]; r.last_tokens[1] = tokens[0]; }
    r.seq_len += T;
    return true;
}

// ===========================================================================
// GDN reference
// ===========================================================================
bool gdn_ref_load(const Qwen4Model& model, int layer, GdnRef& r, int nthreads, std::string& err) {
    const Qwen4LayerHost& L = model.layers[layer];
    if (!L.is_gdn) { err = "gdn_ref_load: not a GDN layer"; return false; }
    r = GdnRef{};
    r.layer = layer;
    if (!ref_decode_matrix(L.gdn.in_proj_qkv, r.qkv, nthreads, err)) return false;
    if (!ref_decode_matrix(L.gdn.in_proj_z, r.z, nthreads, err)) return false;
    if (!ref_decode_matrix(L.gdn.out_proj, r.out, nthreads, err)) return false;
    r.in_a.resize(32 * 2048);
    r.in_b.resize(32 * 2048);
    for (int i = 0; i < 32 * 2048; ++i) {
        r.in_a[i] = h16_d(L.gdn.in_proj_a[i]);
        r.in_b[i] = h16_d(L.gdn.in_proj_b[i]);
    }
    r.conv.resize(8192 * 4);
    for (int i = 0; i < 8192 * 4; ++i) r.conv[i] = bf16_d(L.gdn.conv1d[i]);
    for (int j = 0; j < 32; ++j) {
        r.A[j] = -std::exp(bf16_d(L.gdn.A_log[j]));
        r.dt[j] = bf16_d(L.gdn.dt_bias[j]);
    }
    for (int i = 0; i < 128; ++i) r.norm[i] = bf16_d(L.gdn.norm[i]);
    r.rec_state.assign(32 * 128 * 128, 0.0);
    r.conv_state.assign(8192 * 3, 0.0);
    return true;
}

void gdn_ref_reset(GdnRef& r) {
    std::fill(r.rec_state.begin(), r.rec_state.end(), 0.0);
    std::fill(r.conv_state.begin(), r.conv_state.end(), 0.0);
}

bool gdn_ref_forward(GdnRef& r, const float* x, int T, double* y, int nthreads) {
    const int I = 2048;
    std::vector<double> xd(size_t(T) * I);
    for (size_t i = 0; i < xd.size(); ++i) xd[i] = double(x[i]);
    std::vector<double> qkv(size_t(T) * 8192), z(size_t(T) * 4096);
    std::vector<double> beta_log(size_t(T) * 32), alpha(size_t(T) * 32);
    matmul_d(r.qkv.w.data(), 8192, 2048, xd.data(), T, qkv.data(), nthreads);
    matmul_d(r.z.w.data(), 4096, 2048, xd.data(), T, z.data(), nthreads);
    matmul_d(r.in_b.data(), 32, 2048, xd.data(), T, beta_log.data(), nthreads);
    matmul_d(r.in_a.data(), 32, 2048, xd.data(), T, alpha.data(), nthreads);
    const double cD = 1.0 / std::sqrt(128.0);
    const double epsd = 1e-6 / 128.0;
    std::vector<double> xbar(size_t(T) * 8192);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < 8192; ++c) {
            double* hc = &r.conv_state[size_t(c) * 3];
            const double* w = &r.conv[size_t(c) * 4];
            const double xt = qkv[size_t(t) * 8192 + c];
            double yy = w[0] * hc[0] + w[1] * hc[1] + w[2] * hc[2] + w[3] * xt;
            xbar[size_t(t) * 8192 + c] = yy / (1.0 + std::exp(-yy));
            hc[0] = hc[1]; hc[1] = hc[2]; hc[2] = xt;
        }
    }
    // q/k L2 norms
    std::vector<double> qn(size_t(T) * 2048), kn(size_t(T) * 2048);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < 16; ++h) {
            for (int part = 0; part < 2; ++part) {
                const double* src = &xbar[size_t(t) * 8192 + part * 2048 + h * 128];
                double* dst = (part == 0 ? qn.data() : kn.data()) + size_t(t) * 2048 + h * 128;
                double ss = 0.0;
                for (int i = 0; i < 128; ++i) ss += src[i] * src[i];
                const double rr = 1.0 / std::sqrt(ss / 128.0 + epsd);
                for (int i = 0; i < 128; ++i) dst[i] = (src[i] * rr) * cD;
            }
        }
    }
    std::vector<double> outv(size_t(T) * 4096, 0.0);
    for (int t = 0; t < T; ++t) {
        for (int j = 0; j < 32; ++j) {
            const double bta = sigmoid_d(beta_log[size_t(t) * 32 + j]);
            const double xx = alpha[size_t(t) * 32 + j] + r.dt[j];
            const double sp = xx > 20.0 ? xx : std::log1p(std::exp(xx));
            const double gamma = sp * r.A[j];
            const double dcy = std::exp(gamma);
            const int ihead = j / 2;  // HF grouped order
            const double* qv = &qn[size_t(t) * 2048 + ihead * 128];
            const double* kv = &kn[size_t(t) * 2048 + ihead * 128];
            const double* vv = &xbar[size_t(t) * 8192 + 4096 + j * 128];
            double* S = &r.rec_state[size_t(j) * 128 * 128];
            for (int b = 0; b < 128; ++b) {
                double* row = S + b * 128;
                for (int a = 0; a < 128; ++a) row[a] *= dcy;
                double dot = 0.0;
                for (int a = 0; a < 128; ++a) dot += row[a] * kv[a];
                const double delta = (vv[b] - dot) * bta;
                for (int a = 0; a < 128; ++a) row[a] += kv[a] * delta;
            }
            double ob[128];
            for (int b = 0; b < 128; ++b) {
                const double* row = S + b * 128;
                double dot = 0.0;
                for (int a = 0; a < 128; ++a) dot += row[a] * qv[a];
                ob[b] = dot * cD;
            }
            double ss = 0.0;
            for (int b = 0; b < 128; ++b) ss += ob[b] * ob[b];
            const double inv = 1.0 / std::sqrt(ss / 128.0 + 1e-6);
            for (int b = 0; b < 128; ++b) {
                const double rj = (ob[b] * inv) * r.norm[b];
                const double g = sigmoid_d(z[size_t(t) * 4096 + j * 128 + b]);
                outv[size_t(t) * 4096 + j * 128 + b] = rj * g;
            }
        }
    }
    matmul_d(r.out.w.data(), 2048, 4096, outv.data(), T, y, nthreads);
    return true;
}

// ===========================================================================
// QSA reference
// ===========================================================================
bool qsa_ref_load(const Qwen4Model& model, int layer, int cap_tokens, QsaRef& r, int nthreads,
                  std::string& err) {
    const Qwen4LayerHost& L = model.layers[layer];
    if (L.is_gdn) { err = "qsa_ref_load: not a QSA layer"; return false; }
    r = QsaRef{};
    r.layer = layer;
    r.cap = cap_tokens;
    if (!ref_decode_matrix(L.qsa.q_proj, r.q, nthreads, err)) return false;
    if (!ref_decode_matrix(L.qsa.k_proj, r.k, nthreads, err)) return false;
    if (!ref_decode_matrix(L.qsa.v_proj, r.v, nthreads, err)) return false;
    if (!ref_decode_matrix(L.qsa.o_proj, r.o, nthreads, err)) return false;
    if (!ref_decode_matrix(L.qsa.index_qk_proj, r.idx, nthreads, err)) return false;
    for (int i = 0; i < 256; ++i) {
        r.q_norm[i] = 1.0 + bf16_d(L.qsa.q_norm[i]);
        r.k_norm[i] = 1.0 + bf16_d(L.qsa.k_norm[i]);
    }
    for (int i = 0; i < 128; ++i) {
        r.iq_norm[i] = 1.0 + bf16_d(L.qsa.iq_norm[i]);
        r.ik_norm[i] = 1.0 + bf16_d(L.qsa.ik_norm[i]);
    }
    r.Kc.assign(size_t(cap_tokens) * 512, 0.0);
    r.Vc.assign(size_t(cap_tokens) * 512, 0.0);
    r.Ic.assign(size_t(cap_tokens) * 256, 0.0);
    r.seq_len = 0;
    return true;
}

void qsa_ref_reset(QsaRef& r) {
    std::fill(r.Kc.begin(), r.Kc.end(), 0.0);
    std::fill(r.Vc.begin(), r.Vc.end(), 0.0);
    std::fill(r.Ic.begin(), r.Ic.end(), 0.0);
    r.seq_len = 0;
}

void qsa_q8_32_quantize_f32(const float* in, int W, int8_t* q_out, uint16_t* sc_out) {
    for (int g = 0; g < W / 32; ++g) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(in[g * 32 + i]));
        const uint16_t sb = float_to_half_bits(amax * (1.0f / 127.0f));
        sc_out[g] = sb;
        const float s = half_to_float(sb);
        for (int i = 0; i < 32; ++i) {
            int qi = 0;
            if (s > 0.0f) {
                long r = std::lrintf(in[g * 32 + i] / s);
                qi = int(std::max(-127L, std::min(127L, r)));
            }
            q_out[g * 32 + i] = static_cast<int8_t>(qi);
        }
    }
}

void qsa_q8_32_dequantize_d(const int8_t* q, const uint16_t* sc, int W, double* out) {
    for (int g = 0; g < W / 32; ++g) {
        const double s = double(half_to_float(sc[g]));
        for (int i = 0; i < 32; ++i) out[g * 32 + i] = double(q[g * 32 + i]) * s;
    }
}

void qsa_q8_32_round_d(double* v, int W) {
    for (int g = 0; g < W / 32; ++g) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i)
            amax = std::max(amax, std::fabs(float(v[g * 32 + i])));
        const uint16_t sb = float_to_half_bits(amax * (1.0f / 127.0f));
        const float s = half_to_float(sb);
        for (int i = 0; i < 32; ++i) {
            int qi = 0;
            if (s > 0.0f) {
                long r = std::lrintf(float(v[g * 32 + i]) / s);
                qi = int(std::max(-127L, std::min(127L, r)));
            }
            v[g * 32 + i] = double(qi) * double(s);
        }
    }
}

bool qsa_ref_set_cache_q8(QsaRef& r, int n_cells, const int8_t* kq, const uint16_t* ksc,
                          const int8_t* vq, const uint16_t* vsc, const int8_t* iq,
                          const uint16_t* isc) {
    if (n_cells > r.cap) return false;
    for (int c = 0; c < n_cells; ++c) {
        qsa_q8_32_dequantize_d(kq + size_t(c) * 512, ksc + size_t(c) * 16, 512,
                               &r.Kc[size_t(c) * 512]);
        qsa_q8_32_dequantize_d(vq + size_t(c) * 512, vsc + size_t(c) * 16, 512,
                               &r.Vc[size_t(c) * 512]);
        qsa_q8_32_dequantize_d(iq + size_t(c) * 256, isc + size_t(c) * 8, 256,
                               &r.Ic[size_t(c) * 256]);
    }
    r.seq_len = n_cells;
    return true;
}

bool qsa_ref_set_cache(QsaRef& r, int n_cells, const uint16_t* k_f16, const uint16_t* v_f16,
                       const uint16_t* idx_f16) {
    if (n_cells > r.cap) return false;
    for (int c = 0; c < n_cells; ++c) {
        for (int i = 0; i < 512; ++i) {
            r.Kc[size_t(c) * 512 + i] = h16_d(k_f16[size_t(c) * 512 + i]);
            r.Vc[size_t(c) * 512 + i] = h16_d(v_f16[size_t(c) * 512 + i]);
        }
        for (int i = 0; i < 256; ++i) r.Ic[size_t(c) * 256 + i] = h16_d(idx_f16[size_t(c) * 256 + i]);
    }
    r.seq_len = n_cells;
    return true;
}

bool qsa_ref_forward(QsaRef& r, const float* x, int T, int pos0, double* y, int nthreads,
                     std::string& err, std::vector<double>* qidx_out,
                     std::vector<std::vector<double>>* pool_scores_out) {
    if (pos0 != r.seq_len) { err = "qsa_ref_forward: pos0 mismatch"; return false; }
    if (pos0 + T > r.cap) { err = "qsa_ref_forward: cache overflow"; return false; }
    if (qidx_out) qidx_out->assign(size_t(T) * 4 * 128, 0.0);
    if (pool_scores_out) pool_scores_out->assign(size_t(T), {});
    constexpr double kAttnScale = 0.0625;
    constexpr double kIdxScale = 0.08838834764831845;
    std::vector<double> xd(size_t(T) * 2048);
    for (size_t i = 0; i < xd.size(); ++i) xd[i] = double(x[i]);
    std::vector<double> qg(size_t(T) * 8192), kp(size_t(T) * 512), vp(size_t(T) * 512),
        iqk(size_t(T) * 640);
    matmul_d(r.q.w.data(), 8192, 2048, xd.data(), T, qg.data(), nthreads);
    matmul_d(r.k.w.data(), 512, 2048, xd.data(), T, kp.data(), nthreads);
    matmul_d(r.v.w.data(), 512, 2048, xd.data(), T, vp.data(), nthreads);
    matmul_d(r.idx.w.data(), 640, 2048, xd.data(), T, iqk.data(), nthreads);
    std::vector<double> gated(size_t(T) * 4096, 0.0);
    std::vector<double> qn_t(size_t(T) * 16 * 256), qidx_t(size_t(T) * 4 * 128);
    for (int t = 0; t < T; ++t) {
        const int pos = pos0 + t;
        const double* qrow = &qg[size_t(t) * 8192];
        for (int h = 0; h < 16; ++h) {
            double tmp[256];
            for (int i = 0; i < 256; ++i) tmp[i] = qrow[h * 512 + i];
            rmsnorm_d(tmp, 256, r.q_norm, tmp);
            rope_apply_d(tmp, 256, pos);
            std::memcpy(&qn_t[(size_t(t) * 16 + h) * 256], tmp, sizeof(tmp));
        }
        for (int g = 0; g < 2; ++g) {
            double tmp[256];
            for (int i = 0; i < 256; ++i) tmp[i] = kp[size_t(t) * 512 + g * 256 + i];
            rmsnorm_d(tmp, 256, r.k_norm, tmp);
            rope_apply_d(tmp, 256, pos);
            qsa_q8_32_round_d(tmp, 256);
            for (int i = 0; i < 256; ++i)
                r.Kc[size_t(pos) * 512 + g * 256 + i] = tmp[i];
            for (int i = 0; i < 256; ++i) tmp[i] = vp[size_t(t) * 512 + g * 256 + i];
            qsa_q8_32_round_d(tmp, 256);
            for (int i = 0; i < 256; ++i)
                r.Vc[size_t(pos) * 512 + g * 256 + i] = tmp[i];
        }
        // raw indexer key written to first half (quantized per-32 int8)
        {
            double itmp[128];
            for (int i = 0; i < 128; ++i) itmp[i] = iqk[size_t(t) * 640 + 512 + i];
            qsa_q8_32_round_d(itmp, 128);
            for (int i = 0; i < 128; ++i) r.Ic[size_t(pos) * 256 + i] = itmp[i];
        }
        // indexer query heads
        for (int j = 0; j < 4; ++j) {
            double tmp[128];
            for (int i = 0; i < 128; ++i) tmp[i] = iqk[size_t(t) * 640 + j * 128 + i];
            rmsnorm_d(tmp, 128, r.iq_norm, tmp);
            rope_apply_d(tmp, 128, pos);
            std::memcpy(&qidx_t[(size_t(t) * 4 + j) * 128], tmp, sizeof(tmp));
            if (qidx_out)
                std::memcpy(qidx_out->data() + (size_t(t) * 4 + j) * 128, tmp,
                            sizeof(double) * 128);
        }
        // pooled key on pool completion
        if (((pos + 1) & 3) == 0 && pos >= 3) {
            double pk[128] = {};
            for (int m = 0; m < 4; ++m) {
                const double* raw = &r.Ic[size_t(pos - 3 + m) * 256];
                for (int i = 0; i < 128; ++i) pk[i] += raw[i];
            }
            for (int i = 0; i < 128; ++i) pk[i] *= 0.25;
            rmsnorm_d(pk, 128, r.ik_norm, pk);
            rope_apply_d(pk, 128, pos - 3);
            qsa_q8_32_round_d(pk, 128);
            for (int i = 0; i < 128; ++i)
                r.Ic[size_t(pos) * 256 + 128 + i] = pk[i];
        }
        // kept cells
        const int n_cells = pos + 1;
        const int n_vis = n_cells / 4;
        const int tail = n_cells & 3;
        std::vector<int> kept;
        if (n_vis <= 512) {
            kept.resize(n_cells);
            for (int i = 0; i < n_cells; ++i) kept[i] = i;
        } else {
            std::vector<double> scores(n_vis, 0.0);
            const double* qi = &qidx_t[size_t(t) * 4 * 128];
            for (int j = 0; j < n_vis; ++j) {
                const double* pk = &r.Ic[size_t(4 * j + 3) * 256 + 128];
                double a = 0.0;
                for (int h = 0; h < 4; ++h) {
                    double dot = 0.0;
                    for (int d = 0; d < 128; ++d) dot += qi[h * 128 + d] * pk[d];
                    a += std::max(dot, 0.0) * kIdxScale;
                }
                scores[j] = a;
            }
            if (pool_scores_out) (*pool_scores_out)[size_t(t)] = scores;
            std::vector<int> order(n_vis);
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                if (scores[a] != scores[b]) return scores[a] > scores[b];
                return a < b;
            });
            std::vector<int> sel(order.begin(), order.begin() + 512);
            std::sort(sel.begin(), sel.end());
            kept.reserve(512 * 4 + tail);
            for (int pool : sel)
                for (int m = 0; m < 4; ++m) kept.push_back(pool * 4 + m);
            for (int m = 0; m < tail; ++m) kept.push_back(n_vis * 4 + m);
        }
        // attention
        for (int h = 0; h < 16; ++h) {
            const int g = h / 8;
            const double* qv = &qn_t[(size_t(t) * 16 + h) * 256];
            double sc[2056];
            const int nc = int(kept.size());
            double mx = -1e300;
            for (int ci = 0; ci < nc; ++ci) {
                const int c = kept[ci];
                const double* kv = &r.Kc[size_t(c) * 512 + g * 256];
                double dot = 0.0;
                for (int e = 0; e < 256; ++e) dot += qv[e] * kv[e];
                const double s = dot * kAttnScale;
                sc[ci] = s;
                if (s > mx) mx = s;
            }
            double sum = 0.0;
            for (int ci = 0; ci < nc; ++ci) {
                sc[ci] = std::exp(sc[ci] - mx);
                sum += sc[ci];
            }
            double out[256] = {};
            for (int ci = 0; ci < nc; ++ci) {
                const double p = sc[ci] / sum;
                const double* vv = &r.Vc[size_t(kept[ci]) * 512 + g * 256];
                for (int e = 0; e < 256; ++e) out[e] += p * vv[e];
            }
            const double* gate = qrow + h * 512 + 256;
            double* dst = &gated[size_t(t) * 4096 + h * 256];
            for (int e = 0; e < 256; ++e) dst[e] = out[e] * sigmoid_d(gate[e]);
        }
    }
    matmul_d(r.o.w.data(), 2048, 4096, gated.data(), T, y, nthreads);
    r.seq_len += T;
    return true;
}

// ===========================================================================
// Router + shared expert reference
// ===========================================================================
bool router_shared_ref_load(const Qwen4Model& model, int layer, RouterSharedRef& r,
                            int nthreads, std::string& err) {
    const Qwen4LayerHost& L = model.layers[layer];
    r = RouterSharedRef{};
    if (!ref_decode_matrix(L.shared.gate_proj, r.gate, nthreads, err)) return false;
    if (!ref_decode_matrix(L.shared.up_proj, r.up, nthreads, err)) return false;
    if (!ref_decode_matrix(L.shared.down_proj, r.down, nthreads, err)) return false;
    r.router.resize(256 * 2048);
    for (int i = 0; i < 256 * 2048; ++i) r.router[i] = h16_d(L.router[i]);
    r.gate_w.resize(2048);
    for (int i = 0; i < 2048; ++i) r.gate_w[i] = h16_d(L.shared.gate_weight[i]);
    return true;
}

bool router_shared_ref_forward(const RouterSharedRef& r, const float* x, int T,
                               std::vector<double>& shared_out, std::vector<int>& top_ids,
                               std::vector<double>& top_weights, int nthreads) {
    std::vector<double> xd(size_t(T) * 2048);
    for (size_t i = 0; i < xd.size(); ++i) xd[i] = double(x[i]);
    std::vector<double> logits(size_t(T) * 256);
    matmul_d(r.router.data(), 256, 2048, xd.data(), T, logits.data(), nthreads);
    top_ids.assign(size_t(T) * 8, 0);
    top_weights.assign(size_t(T) * 8, 0.0);
    for (int t = 0; t < T; ++t) {
        double p[256];
        double mx = -1e300;
        for (int i = 0; i < 256; ++i) mx = std::max(mx, logits[size_t(t) * 256 + i]);
        double sum = 0.0;
        for (int i = 0; i < 256; ++i) {
            p[i] = std::exp(logits[size_t(t) * 256 + i] - mx);
            sum += p[i];
        }
        for (int i = 0; i < 256; ++i) p[i] /= sum;
        std::vector<int> ord(256);
        std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](int a, int b) {
            if (p[a] != p[b]) return p[a] > p[b];
            return a < b;
        });
        double S = 0.0;
        for (int k = 0; k < 8; ++k) S += p[ord[k]];
        S = std::max(S, 6.103515625e-5);
        for (int k = 0; k < 8; ++k) {
            top_ids[size_t(t) * 8 + k] = ord[k];
            top_weights[size_t(t) * 8 + k] = p[ord[k]] / S;
        }
    }
    std::vector<double> gate(size_t(T) * 512), up(size_t(T) * 512), hid(size_t(T) * 512);
    matmul_d(r.gate.w.data(), 512, 2048, xd.data(), T, gate.data(), nthreads);
    matmul_d(r.up.w.data(), 512, 2048, xd.data(), T, up.data(), nthreads);
    for (size_t i = 0; i < gate.size(); ++i) {
        const double g = gate[i];
        hid[i] = (g / (1.0 + std::exp(-g))) * up[i];
    }
    shared_out.assign(size_t(T) * 2048, 0.0);
    matmul_d(r.down.w.data(), 2048, 512, hid.data(), T, shared_out.data(), nthreads);
    for (int t = 0; t < T; ++t) {
        double dot = 0.0;
        for (int i = 0; i < 2048; ++i) dot += r.gate_w[i] * xd[size_t(t) * 2048 + i];
        const double g = sigmoid_d(dot);
        for (int o = 0; o < 2048; ++o) shared_out[size_t(t) * 2048 + o] *= g;
    }
    return true;
}

// ===========================================================================
// lm_head reference (native 5-bit EXL3 blockwise)
// ===========================================================================
bool ref_lm_head_logits(const Qwen4Model& model, const float* x, int T,
                        std::vector<double>& logits, int nthreads, std::string& err) {
    (void)err;
    const Exl3MatrixHost& m = model.lm_head;
    const int V = m.O;
    const int I = m.I;
    logits.assign(size_t(T) * V, 0.0);
    std::vector<double> xd(size_t(T) * I);
    for (size_t i = 0; i < xd.size(); ++i) xd[i] = double(x[i]);
    const int obn = V / 128;
    const int ibn = I / 128;
    pfor(obn, nthreads, [&](int ob) {
        std::vector<double> A(128 * 128), Tm(128 * 128);
        double lbuf[16][128];
        for (int t = 0; t < T; ++t)
            for (int o = 0; o < 128; ++o) lbuf[t][o] = 0.0;
        for (int ib = 0; ib < ibn; ++ib) {
            decode_block_raw(m, ob, ib, A.data());
            transform_block(m, ob, ib, A.data(), Tm.data());
            for (int t = 0; t < T; ++t) {
                const double* xt = &xd[size_t(t) * I + ib * 128];
                for (int o = 0; o < 128; ++o) {
                    double acc = 0.0;
                    for (int i = 0; i < 128; ++i) acc += Tm[i * 128 + o] * xt[i];
                    lbuf[t][o] += acc;
                }
            }
        }
        for (int t = 0; t < T; ++t)
            for (int o = 0; o < 128; ++o)
                logits[size_t(t) * V + ob * 128 + o] = lbuf[t][o];
    });
    return true;
}

}  // namespace q4
