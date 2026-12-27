#include "reference/exl3_ref.h"

#include "common/half.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <unordered_map>

namespace q4 {

void fwht128_double(double* v) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const double a = v[i + j];
                const double b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    constexpr double kScale = 0.08838834764831844055010554526311;  // 1/sqrt(128)
    for (int i = 0; i < 128; ++i) v[i] *= kScale;
}

void fwht_rows_double(double* x, int rows, int cols) {
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; c += 128) fwht128_double(x + size_t(r) * cols + c);
    }
}

void rmsnorm_rows_double(const double* x, int rows, int cols, double eps,
                         const double* weight_plus_one, double* out) {
    for (int r = 0; r < rows; ++r) {
        const double* src = x + size_t(r) * cols;
        double* dst = out + size_t(r) * cols;
        double ss = 0.0;
        for (int i = 0; i < cols; ++i) ss += src[i] * src[i];
        const double inv = 1.0 / std::sqrt(ss / double(cols) + eps);
        for (int i = 0; i < cols; ++i) dst[i] = src[i] * inv * weight_plus_one[i];
    }
}

void OracleExl3Matrix::decode() {
    const int I = view.I, O = view.O;
    const int bits = view.bits;
    if (bits < 1 || bits > 8 || view.tile_words != 16 * bits) {
        throw std::runtime_error("OracleExl3Matrix: unsupported EXL3 bits=" + std::to_string(bits) +
                                 " tile_words=" + std::to_string(view.tile_words));
    }
    const int TI = I / 16, TO = O / 16;
    const int W = 8 * bits;  // 32-bit words per 16x16 trellis tile (16*bits uint16)
    const int bytes_per_tile = view.tile_words * 2;
    w_hat_T.assign(size_t(O) * size_t(I), 0.0);
    const float* lut = mul1_codebook_float().data();
    const uint8_t* base = reinterpret_cast<const uint8_t*>(view.trellis);
    for (int ta = 0; ta < TI; ++ta) {
        for (int tb = 0; tb < TO; ++tb) {
            uint32_t w[64];
            std::memcpy(w, base + (size_t(ta) * TO + tb) * size_t(bytes_per_tile),
                        size_t(bytes_per_tile));
            // Tile bitstream is MSB-first within each little-endian uint32 word,
            // circular over the tile: step p's 16-bit state is the window ending
            // at bit (p+1)*bits (one full tile = 256 symbols). Same arithmetic
            // as the standard EXL3 decode-matrix state recurrence.
            for (int p = 0; p < 256; ++p) {
                const int b1 = (p + 1 + 256) * bits;
                const int w1 = ((b1 - 1) >> 5) % W;
                const int w0 = ((b1 - 16) >> 5) % W;
                const int sh = (((b1 - 1) >> 5) + 1) * 32 - b1;
                const uint64_t ab = (uint64_t(w[w0]) << 32) | uint64_t(w[w1]);
                const uint32_t st = uint32_t(ab >> sh) & 0xFFFFu;
                const int t = p >> 3, j = p & 7;
                const int r = 2 * (t & 3) + (j & 1) + 8 * ((j >> 1) & 1);
                const int c = (t >> 2) + 8 * ((j >> 2) & 1);
                w_hat_T[size_t(16 * tb + c) * I + size_t(16 * ta + r)] = double(lut[st]);
            }
        }
    }
}

void exl3_dequant_host_f64(const Exl3MatrixHost& m, bool apply_rotations,
                           std::vector<double>& out_OI) {
    OracleExl3Matrix om;
    om.view = m;
    om.decode();
    if (!apply_rotations) {
        out_OI = om.w_hat_T;
        return;
    }
    const int I = m.I, O = m.O;
    // Right transform: W_hat * H_I * diag(suh) (row blocks of 128).
    // Matches production reconstruct_exl3_k8 and OracleExl3Matrix::forward
    // (x -> diag(suh) -> H_I on the right), i.e. H_I is applied to the input
    // axis BEFORE the per-input suh scale.
    std::vector<double> tmp = om.w_hat_T;
    fwht_rows_double(tmp.data(), O, I);
    for (int o = 0; o < O; ++o) {
        double* row = tmp.data() + size_t(o) * I;
        for (int i = 0; i < I; ++i) row[i] *= double(half_to_float(m.suh[i]));
    }
    // Left transform: diag(svh) * H_O * tmp (per input column).
    out_OI.assign(size_t(O) * size_t(I), 0.0);
    std::vector<double> col;
    col.resize(static_cast<size_t>(O));
    for (int i = 0; i < I; ++i) {
        for (int o = 0; o < O; ++o) col[size_t(o)] = tmp[size_t(o) * I + size_t(i)];
        fwht_rows_double(col.data(), 1, O);
        for (int o = 0; o < O; ++o)
            out_OI[size_t(o) * I + size_t(i)] = col[size_t(o)] * double(half_to_float(m.svh[o]));
    }
}

void OracleExl3Matrix::forward_inner(const double* xh, int T, double* yh) const {
    const int I = view.I, O = view.O;
    for (int t = 0; t < T; ++t) {
        const double* xr = xh + size_t(t) * I;
        double* yr = yh + size_t(t) * O;
        for (int o = 0; o < O; ++o) {
            const double* wr = w_hat_T.data() + size_t(o) * I;
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            int k = 0;
            for (; k + 3 < I; k += 4) {
                s0 += xr[k] * wr[k];
                s1 += xr[k + 1] * wr[k + 1];
                s2 += xr[k + 2] * wr[k + 2];
                s3 += xr[k + 3] * wr[k + 3];
            }
            double s = (s0 + s1) + (s2 + s3);
            for (; k < I; ++k) s += xr[k] * wr[k];
            yr[o] = s;
        }
    }
}

void OracleExl3Matrix::forward(const double* x, int T, double* y) const {
    const int I = view.I, O = view.O;
    std::vector<double> xrot(size_t(T) * I);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < I; ++k) xrot[size_t(t) * I + k] = x[size_t(t) * I + k] * double(half_to_float(view.suh[k]));
    }
    fwht_rows_double(xrot.data(), T, I);
    forward_inner(xrot.data(), T, y);
    fwht_rows_double(y, T, O);
    for (int t = 0; t < T; ++t) {
        for (int o = 0; o < O; ++o) y[size_t(t) * O + o] *= double(half_to_float(view.svh[o]));
    }
}

void OracleExpert::init(const Layer0Model& model, int e) {
    expert_id = e;
    gate.view = model.experts[e].gate;
    up.view = model.experts[e].up;
    down.view = model.experts[e].down;
    gate.decode();
    up.decode();
    down.decode();
}

void OracleExpert::forward(const float* x, int T_r, double* out) const {
    constexpr int I = 2048, F = 512, O = 2048;
    std::vector<double> xrow(I), xr(I), g(F), u(F), h(F), xd(O);
    for (int t = 0; t < T_r; ++t) {
        for (int k = 0; k < I; ++k) xrow[k] = double(x[size_t(t) * I + k]);
        gate.forward(xrow.data(), 1, g.data());
        up.forward(xrow.data(), 1, u.data());
        for (int j = 0; j < F; ++j) {
            const double gj = g[j];
            const double silu = gj / (1.0 + std::exp(-gj));
            h[j] = silu * u[j];
        }
        down.forward(h.data(), 1, xd.data());
        for (int o = 0; o < O; ++o) out[size_t(t) * O + o] = xd[o];
    }
}

void moe_layer_oracle(const Layer0Model& model, const float* x, int T,
                      const std::vector<int>& route_expert,
                      const std::vector<int>& route_token,
                      const std::vector<float>& route_weight,
                      std::vector<double>& out) {
    const int R = int(route_expert.size());
    out.assign(size_t(T) * 2048, 0.0);
    std::vector<double> route_out(size_t(R) * 2048, 0.0);
    std::vector<int> unique = route_expert;
    std::sort(unique.begin(), unique.end());
    unique.erase(std::unique(unique.begin(), unique.end()), unique.end());
    std::vector<double> xin(2048);
    for (int e : unique) {
        OracleExpert oe;
        oe.init(model, e);
        for (int r = 0; r < R; ++r) {
            if (route_expert[r] != e) continue;
            const int tok = route_token[r];
            for (int k = 0; k < 2048; ++k) xin[k] = double(x[size_t(tok) * 2048 + k]);
            // forward() expects float input; call per-row pieces directly to stay FP64.
            std::vector<double> xrow(2048);
            for (int k = 0; k < 2048; ++k) xrow[k] = xin[k];
            std::vector<double> g(512), u(512), h(512), xd(2048);
            oe.gate.forward(xrow.data(), 1, g.data());
            oe.up.forward(xrow.data(), 1, u.data());
            for (int j = 0; j < 512; ++j) {
                const double gj = g[j];
                h[j] = (gj / (1.0 + std::exp(-gj))) * u[j];
            }
            oe.down.forward(h.data(), 1, xd.data());
            for (int o = 0; o < 2048; ++o) route_out[size_t(r) * 2048 + o] = xd[o];
        }
    }
    // Accumulate strictly in route order (slot order per token if routes are token-major).
    for (int r = 0; r < R; ++r) {
        const int tok = route_token[r];
        const double w = double(route_weight[r]);
        for (int o = 0; o < 2048; ++o) {
            out[size_t(tok) * 2048 + o] += w * route_out[size_t(r) * 2048 + o];
        }
    }
}

static inline double sigmoid_d(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// P5B-4: place an FP16 [O][I] matrix on the deployed packed Q8_0 weight grid
// (per-32-block half scale = bmax / 127, symmetric lrintf clamp +-127).
// Row-major FP64 output.
static std::vector<double> dense_grid_f16(const uint16_t* src, int O, int I) {
    constexpr int lim = 127;
    const int nb = I / 32;
    std::vector<double> out(size_t(O) * size_t(I));
    for (int o = 0; o < O; ++o) {
        const uint16_t* srow = src + size_t(o) * I;
        double* orow = out.data() + size_t(o) * I;
        for (int b = 0; b < nb; ++b) {
            float vals[32];
            float bmax = 0.0f;
            for (int k = 0; k < 32; ++k) {
                vals[k] = half_to_float(srow[b * 32 + k]);
                bmax = std::max(bmax, std::fabs(vals[k]));
            }
            const uint16_t scb = float_to_half_bits(bmax / float(lim));
            const float sc = half_to_float(scb);
            const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
            for (int k = 0; k < 32; ++k) {
                long qi = std::lrintf(vals[k] * inv);
                if (qi > lim) qi = lim;
                if (qi < -lim) qi = -lim;
                orow[b * 32 + k] = double(qi) * double(sc);
            }
        }
    }
    return out;
}

void hc_mix_combine_oracle(const HcHost& hc, const double* res, const double* block_out, int T,
                           double* mixed, double* xn, double* injection, double* res_new) {
    const int HC = hc.HC, E = hc.E, R = hc.R, H = HC * E;
    const double eps = 1e-6;
    std::vector<double> nw(H);
    for (int j = 0; j < H; ++j) nw[j] = 1.0 + double(half_to_float(hc.norm[j]));
    const std::vector<double> wdown = dense_grid_f16(hc.down, R, H);
    const std::vector<double> wup = dense_grid_f16(hc.up, H, R);
    std::vector<double> winj;
    if (hc.inject) winj = dense_grid_f16(hc.inject, HC, H);
    std::vector<double> lo(R), temp(H);
    for (int t = 0; t < T; ++t) {
        const double* rt = res + size_t(t) * H;
        double* xnt = xn ? xn + size_t(t) * H : nullptr;
        std::vector<double> xnbuf(H);
        double* xnp = xnt ? xnt : xnbuf.data();
        for (int s = 0; s < HC; ++s) {
            double ss = 0.0;
            for (int e = 0; e < E; ++e) {
                const double v = rt[size_t(s) * E + e];
                ss += v * v;
            }
            const double inv = 1.0 / std::sqrt(ss / double(E) + eps);
            for (int e = 0; e < E; ++e) {
                const int j = s * E + e;
                xnp[j] = rt[j] * inv * nw[j];
            }
        }
        // down: lo[r] = silu((down[r,:] . xn) / HC)
        for (int r = 0; r < R; ++r) {
            const double* wr = wdown.data() + size_t(r) * H;
            double s = 0.0;
            for (int j = 0; j < H; ++j) s += xnp[j] * wr[j];
            s /= double(HC);
            lo[r] = s * sigmoid_d(s);
        }
        // up: gate[j] = sigmoid(up[j,:] . lo)
        for (int j = 0; j < H; ++j) {
            const double* wr = wup.data() + size_t(j) * R;
            double s = 0.0;
            for (int r = 0; r < R; ++r) s += lo[r] * wr[r];
            temp[j] = sigmoid_d(s) * xnp[j];
        }
        if (mixed) {
            for (int e = 0; e < E; ++e) {
                mixed[size_t(t) * E + e] = 0.25 * (temp[e] + temp[E + e] + temp[2 * E + e] + temp[3 * E + e]);
            }
        }
        // injection and residual update
        for (int s = 0; s < HC; ++s) {
            const double* wr = winj.empty() ? nullptr : winj.data() + size_t(s) * H;
            double dot = 0.0;
            if (wr) {
                for (int j = 0; j < H; ++j) dot += xnp[j] * wr[j];
            }
            const double inj = 2.0 * sigmoid_d(dot / double(HC));
            if (injection) injection[size_t(t) * HC + s] = inj;
            if (res_new) {
                for (int e = 0; e < E; ++e) {
                    const size_t idx = size_t(t) * H + size_t(s) * E + e;
                    res_new[idx] = rt[size_t(s) * E + e] + (block_out ? block_out[size_t(t) * E + e] : 0.0) * inj;
                }
            }
        }
    }
}

}  // namespace q4
