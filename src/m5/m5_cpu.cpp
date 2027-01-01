#include "m5_cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <cstdio>
#include <cstdlib>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace m5 {

namespace {

inline float sigmoidf_(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float siluf_(float x) { return x / (1.0f + std::exp(-x)); }
inline float softplusf_(float x) {
    if (x > 20.f) return x;
    if (x < -20.f) return std::exp(x);
    return std::log1p(std::exp(x));
}

void rms_norm(const float* x, const float* w, int n, float eps, float* y) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += double(x[i]) * double(x[i]);
    const float inv = 1.0f / std::sqrt(float(ss / n) + eps);
    for (int i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
}

void layer_norm(const float* x, const float* w, const float* b, int n, float eps, float* y) {
    double mean = 0.0;
    for (int i = 0; i < n; ++i) mean += x[i];
    mean /= n;
    double var = 0.0;
    for (int i = 0; i < n; ++i) {
        const double d = double(x[i]) - mean;
        var += d * d;
    }
    var /= n;
    const float inv = 1.0f / std::sqrt(float(var) + eps);
    for (int i = 0; i < n; ++i) y[i] = (x[i] - float(mean)) * inv * w[i] + b[i];
}

void clamped_relu2(float* v, int n) {
    constexpr float scale = 16.0f;
    for (int i = 0; i < n; ++i) {
        float c = scale * std::tanh(v[i] / scale);
        if (c < 0.f) c = 0.f;
        v[i] = c * c;
    }
}

inline void linear(const M5Tensor& t, const float* x, float* y, float alpha = 1.f, float beta = 0.f) {
    matvec_ref(t.type, t.data, t.ne0, t.ne1, x, y, alpha, beta);
}
inline void linear_expert(const M5Tensor& t, int e, const float* x, float* y,
                          float alpha = 1.f, float beta = 0.f) {
    matvec_ref(t.type, t.data + uint64_t(e) * t.expert_stride(), t.ne0, t.ne1, x, y, alpha, beta);
}

double vec_sum(const std::vector<float>& v) { double s=0; for (float x: v) s += x; return s; }

bool debug_flag(const char* name) {
    const char* e = std::getenv("M5_DEBUG");
    if (!e) return false;
    const size_t n = std::strlen(name);
    const char* p = e;
    while (*p) {
        while (*p == ',' || *p == ' ' || *p == '\t') ++p;
        const char* q = p;
        while (*q && *q != ',' && *q != ' ' && *q != '\t') ++q;
        if (size_t(q - p) == n && std::strncmp(p, name, n) == 0) return true;
        p = q;
    }
    return false;
}

void wide_read(const M5Mix& m, const std::vector<float>& streams, const M5Tensor& norm_w,
               int hidden, float eps, std::vector<float>& out) {
    out.resize(size_t(hidden));
    for (int i = 0; i < hidden; ++i) {
        float v = 0.f;
        for (int s = 0; s < 3; ++s) v += m.read[s] * streams[size_t(s * hidden + i)];
        out[size_t(i)] = v;
    }
    std::vector<float> w((size_t)(hidden));
    std::memcpy(w.data(), norm_w.data, size_t(hidden) * sizeof(float));
    rms_norm(out.data(), w.data(), hidden, eps, out.data());
}

void wide_write(const M5Mix& m, std::vector<float>& streams, int hidden, const float* update) {
    std::vector<float> old = streams;
    for (int s = 0; s < 3; ++s) {
        for (int i = 0; i < hidden; ++i) {
            float v = 0.f;
            for (int j = 0; j < 3; ++j) v += m.mixf[s * 3 + j] * old[size_t(j * hidden + i)];
            v += m.write[s] * update[i];
            streams[size_t(s * hidden + i)] = v;
        }
    }
}

}  // namespace

bool M5Cpu::init(const M5Model* model, int max_ctx, std::string& err) {
    try {
        model_ = model;
        max_ctx_ = max_ctx;
        const auto& c = model->cfg;
        gdp_layer_idx_.assign(size_t(c.n_layers), -1);
        attn_layer_idx_.assign(size_t(c.n_layers), -1);
        int ng = 0, na = 0;
        for (int il = 0; il < c.n_layers; ++il) {
            if (model->layers[size_t(il)].is_gdn) gdp_layer_idx_[size_t(il)] = ng++;
            else attn_layer_idx_[size_t(il)] = na++;
        }
        streams_.assign(size_t(3 * c.hidden), 0.f);
        gdp_state_.assign(size_t(ng) * size_t(c.gdp_heads) * size_t(c.gdp_vdim) * size_t(c.gdp_kdim), 0.f);
        const int64_t conv_ch = int64_t(c.gdp_heads) * (c.gdp_kdim + c.gdp_updates * (c.gdp_kdim + c.gdp_vdim));
        conv_hist_.assign(size_t(ng) * 3 * size_t(conv_ch), 0.f);
        kv_cache_.assign(size_t(na) * size_t(max_ctx_) * size_t(2 * c.head_dim), 0.f);
        idx_cache_.assign(size_t(na) * size_t(max_ctx_) * size_t(c.idx_dim), 0.f);
        dbg_layers_ = debug_flag("layers") || std::getenv("M5_DEBUG_LAYERS") != nullptr;
        dbg_gdn0_   = debug_flag("gdn0")   || std::getenv("M5_DEBUG_L0") != nullptr;
        dbg_gdn_all_ = debug_flag("gdn");
        dbg_attn_   = debug_flag("attn");
        dbg_moe_    = debug_flag("moe");
        pos_ = 0;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

void M5Cpu::reset() {
    std::fill(streams_.begin(), streams_.end(), 0.f);
    std::fill(gdp_state_.begin(), gdp_state_.end(), 0.f);
    std::fill(conv_hist_.begin(), conv_hist_.end(), 0.f);
    std::fill(kv_cache_.begin(), kv_cache_.end(), 0.f);
    std::fill(idx_cache_.begin(), idx_cache_.end(), 0.f);
    pos_ = 0;
}

void M5Cpu::forward_token(uint32_t token_id, std::vector<float>& logits, bool need_logits) {
    using clock = std::chrono::steady_clock;
    const auto t_all0 = clock::now();
    const auto& c = model_->cfg;
    const int H = c.hidden;
    const int ng = c.gdp_heads, kd = c.gdp_kdim, vd = c.gdp_vdim, R = c.gdp_updates;
    if (pos_ >= max_ctx_) throw std::runtime_error("M5Cpu: context overflow");

    // Embedding row (BF16) -> broadcast into the 3 residual streams.
    const uint8_t* erow = model_->embed.data + uint64_t(token_id) * model_->embed.row_bytes;
    std::vector<float> emb((size_t)(H));
    for (int i = 0; i < H; ++i) emb[size_t(i)] = bf16_to_f32(ld_u16(erow + 2 * i));
    for (int s = 0; s < 3; ++s) std::memcpy(streams_.data() + size_t(s * H), emb.data(), size_t(H) * sizeof(float));

    std::vector<float> x_attn, x_ffn, update;
    for (int il = 0; il < c.n_layers; ++il) {
        const M5Layer& L = model_->layers[size_t(il)];
        const bool dbg_g0 = dbg_gdn0_ && il == 0;
        const bool dbg_gdn = dbg_g0 || (dbg_gdn_all_ && L.is_gdn);
        wide_read(L.hc_attn, streams_, L.attn_norm, H, c.rms_eps, x_attn);
        if (dbg_gdn) std::printf("DBG_GDN layer=%d attn_norm_sum=%.6f\n", il, vec_sum(x_attn));
        // Save pre-mixer streams for the MoE shortcut read (must use hc_moe_read + pre_exp_norm).
        std::vector<float> streams_pre;
        if (L.is_moe) streams_pre = streams_;

        if (L.is_gdn) {
            const auto t0 = clock::now();
            const M5Gdn& g = L.gdn;
            const int qdim = ng * kd;             // 3072
            const int kdim = ng * R * kd;         // 9216
            const int vdim = ng * R * vd;         // 4608
            const int gdim = ng * vd;             // 1536
            const int conv_ch = qdim + kdim + vdim;
            std::vector<float> qv((size_t)(qdim)), kv((size_t)(kdim)), vv((size_t)(vdim));
            std::vector<float> gatep((size_t)(gdim));
            linear(g.q, x_attn.data(), qv.data());
            linear(g.k, x_attn.data(), kv.data());
            linear(g.v, x_attn.data(), vv.data());
            linear(g.gate, x_attn.data(), gatep.data());
            if (dbg_gdn) {
                std::printf("DBG_GDN layer=%d q_sum=%.6f k_sum=%.6f v_sum=%.6f gate_sum=%.6f\n",
                            il, vec_sum(qv), vec_sum(kv), vec_sum(vv), vec_sum(gatep));
            }
            std::vector<float> conv_in((size_t)(conv_ch));
            std::memcpy(conv_in.data(), qv.data(), size_t(qdim) * 4);
            std::memcpy(conv_in.data() + qdim, kv.data(), size_t(kdim) * 4);
            std::memcpy(conv_in.data() + qdim + kdim, vv.data(), size_t(vdim) * 4);
            const int gi = gdp_layer_idx_[size_t(il)];
            float* hist = conv_hist_.data() + size_t(gi) * 3 * size_t(conv_ch);
            std::vector<float> mixed((size_t)(conv_ch));
            const float* cw = reinterpret_cast<const float*>(g.conv.data);
            for (int ch = 0; ch < conv_ch; ++ch) {
                const float* w = cw + size_t(ch) * 4;
                float acc = w[0] * hist[0 * size_t(conv_ch) + ch] +
                            w[1] * hist[1 * size_t(conv_ch) + ch] +
                            w[2] * hist[2 * size_t(conv_ch) + ch] +
                            w[3] * conv_in[size_t(ch)];
                mixed[size_t(ch)] = siluf_(acc);
            }
            if (dbg_gdn) {
                std::printf("DBG_GDN layer=%d conv_in_sum=%.6f mixed_sum=%.6f\n",
                            il, vec_sum(conv_in), vec_sum(mixed));
            }
            // Slide history (oldest -> newest).
            std::memmove(hist, hist + size_t(conv_ch), 2 * size_t(conv_ch) * sizeof(float));
            std::memcpy(hist + 2 * size_t(conv_ch), conv_in.data(), size_t(conv_ch) * sizeof(float));

            float* qp = mixed.data();
            float* kp = mixed.data() + qdim;       // [u][h][kd]
            float* vp = mixed.data() + qdim + kdim; // [u][h][vd]
            // L2-normalize q heads and k updates/heads.
            for (int h = 0; h < ng; ++h) {
                float* v = qp + size_t(h) * kd;
                double ss = 0.0;
                for (int d = 0; d < kd; ++d) ss += double(v[d]) * v[d];
                const float inv = 1.0f / std::sqrt(float(ss) + 1e-6f);
                for (int d = 0; d < kd; ++d) v[d] *= inv;
            }
            for (int u = 0; u < R; ++u) {
                for (int h = 0; h < ng; ++h) {
                    float* v = kp + size_t(u * ng + h) * kd;
                    double ss = 0.0;
                    for (int d = 0; d < kd; ++d) ss += double(v[d]) * v[d];
                    const float inv = 1.0f / std::sqrt(float(ss) + 1e-6f);
                    for (int d = 0; d < kd; ++d) v[d] *= inv;
                }
            }
            std::vector<float> alpha((size_t)(ng)), beta((size_t)(ng * R));
            linear(g.alpha, x_attn.data(), alpha.data());
            linear(g.beta, x_attn.data(), beta.data());
            const float* ssm_a = reinterpret_cast<const float*>(g.ssm_a.data);
            const float* ssm_dt = reinterpret_cast<const float*>(g.ssm_dt.data);
            // The gated-delta-net reference scales its output by 1/sqrt(S_v), where S_v is the
            // padded value dimension (= ssm_d_state = gdp_kdim = 128).
            const float out_scale = 1.0f / std::sqrt(float(kd));
            float gdec[64];
            for (int h = 0; h < ng; ++h) {
                gdec[h] = ssm_a[h] * softplusf_(alpha[size_t(h)] + ssm_dt[h]);
            }
            std::vector<float> orecur((size_t)(gdim));
            std::vector<double> dbg_raw_h, dbg_gated_h, dbg_norm_h;
            if (dbg_gdn) {
                dbg_raw_h.assign(size_t(ng), 0.0);
                dbg_gated_h.assign(size_t(ng), 0.0);
                dbg_norm_h.assign(size_t(ng), 0.0);
            }
            float* st_base = gdp_state_.data() + size_t(gi) * size_t(ng * vd * kd);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (int h = 0; h < ng; ++h) {
                float* S = st_base + size_t(h) * size_t(vd * kd);
                const float dec = std::exp(gdec[h]);
                for (int i = 0; i < vd * kd; ++i) S[i] *= dec;
                for (int u = 0; u < R; ++u) {
                    const float* k = kp + size_t(u * ng + h) * kd;
                    const float* v = vp + size_t(u * ng + h) * vd;
                    const float bt = sigmoidf_(beta[size_t(u * ng + h)]);
                    for (int j = 0; j < vd; ++j) {
                        float* Sr = S + size_t(j) * kd;
                        float dot = 0.f;
                        for (int d = 0; d < kd; ++d) dot += Sr[d] * k[d];
                        const float delta = (v[j] - dot) * bt;
                        for (int d = 0; d < kd; ++d) Sr[d] += delta * k[d];
                    }
                }
                const float* q = qp + size_t(h) * kd;
                float* o = orecur.data() + size_t(h) * vd;
                double raw_h = 0.0, gated_h = 0.0;
                for (int j = 0; j < vd; ++j) {
                    const float* Sr = S + size_t(j) * kd;
                    float dot = 0.f;
                    for (int d = 0; d < kd; ++d) dot += Sr[d] * q[d];
                    raw_h += dot;
                    o[j] = dot * out_scale * siluf_(gatep[size_t(h) * vd + j]);
                    gated_h += o[j];
                }
                // Gated group RMSNorm (norm over vd per head).
                double ss = 0.0;
                for (int j = 0; j < vd; ++j) ss += double(o[j]) * o[j];
                const float inv = 1.0f / std::sqrt(float(ss / vd) + c.rms_eps);
                const float* nw = reinterpret_cast<const float*>(g.norm.data) + size_t(h) * vd;
                for (int j = 0; j < vd; ++j) o[j] = o[j] * inv * nw[j];
                if (dbg_gdn) {
                    double norm_h = 0.0;
                    for (int j = 0; j < vd; ++j) norm_h += o[j];
                    dbg_raw_h[size_t(h)] = raw_h;
                    dbg_gated_h[size_t(h)] = gated_h;
                    dbg_norm_h[size_t(h)] = norm_h;
                }
            }
            if (dbg_gdn) {
                double raw = 0.0, gated = 0.0, norm = 0.0;
                for (int h = 0; h < ng; ++h) {
                    raw += dbg_raw_h[size_t(h)];
                    gated += dbg_gated_h[size_t(h)];
                    norm += dbg_norm_h[size_t(h)];
                }
                std::printf("DBG_GDN layer=%d raw_unscaled=%.6f raw_scaled=%.6f gated_sum=%.6f weighted_sum=%.6f\n",
                            il, raw, raw * out_scale, gated, norm);
            }
            update.resize(size_t(H));
            linear(g.out, orecur.data(), update.data());
            if (dbg_gdn) std::printf("DBG_GDN layer=%d update_sum=%.6f\n", il, vec_sum(update));
            wide_write(L.hc_attn, streams_, H, update.data());
            if (dbg_gdn) std::printf("DBG_GDN layer=%d after_attn_write_sum=%.6f\n", il, vec_sum(streams_));
            timings_.gdp_s += std::chrono::duration<double>(clock::now() - t0).count();
        } else {
            const auto t0 = clock::now();
            const M5Attn& A = L.attn;
            const int qdim = c.q_heads * c.head_dim;  // 4096
            const int hd = c.head_dim;
            std::vector<float> q((size_t)(qdim)), k((size_t)(hd)), v((size_t)(hd));
            linear(A.q, x_attn.data(), q.data());
            linear(A.k, x_attn.data(), k.data());
            linear(A.v, x_attn.data(), v.data());
            const double dbg_q_sum = dbg_attn_ ? vec_sum(q) : 0.0;
            const double dbg_k_sum = dbg_attn_ ? vec_sum(k) : 0.0;
            const double dbg_v_sum = dbg_attn_ ? vec_sum(v) : 0.0;
            const int ai = attn_layer_idx_[size_t(il)];
            float* kv = kv_cache_.data() + size_t(ai) * size_t(max_ctx_) * size_t(2 * hd);
            std::memcpy(kv + size_t(pos_) * 2 * hd, k.data(), size_t(hd) * 4);
            std::memcpy(kv + size_t(pos_) * 2 * hd + hd, v.data(), size_t(hd) * 4);
            // Indexer.
            std::vector<float> qn((size_t)(H)), kidx((size_t)(c.idx_dim));
            {
                const float* w = reinterpret_cast<const float*>(A.idx_q_norm_w.data);
                const float* b = reinterpret_cast<const float*>(A.idx_q_norm_b.data);
                layer_norm(x_attn.data(), w, b, H, c.norm_eps, qn.data());
            }
            std::vector<float> qi((size_t)(c.idx_heads * c.idx_dim));
            linear(A.idx_q_b, qn.data(), qi.data());
            const float* kw = reinterpret_cast<const float*>(A.idx_k_norm_w.data);
            const float* kb = reinterpret_cast<const float*>(A.idx_k_norm_b.data);
            std::vector<float> kraw((size_t)(c.idx_dim));
            linear(A.idx_k, x_attn.data(), kraw.data());
            layer_norm(kraw.data(), kw, kb, c.idx_dim, c.norm_eps, kidx.data());
            float* ic = idx_cache_.data() + size_t(ai) * size_t(max_ctx_) * size_t(c.idx_dim);
            std::memcpy(ic + size_t(pos_) * c.idx_dim, kidx.data(), size_t(c.idx_dim) * 4);
            std::vector<float> iw((size_t)(c.idx_heads));
            linear(A.idx_proj, x_attn.data(), iw.data());
            const float wscale = 1.0f / std::sqrt(float(c.idx_dim * c.idx_heads));
            for (int h = 0; h < c.idx_heads; ++h) iw[size_t(h)] *= wscale;
            const int nctx = pos_ + 1;
            std::vector<int> sel;
            if (nctx <= c.idx_topk) {
                sel.resize(size_t(nctx));
                std::iota(sel.begin(), sel.end(), 0);
            } else {
                std::vector<std::pair<float, int>> sc((size_t)(nctx));
                for (int j = 0; j < nctx; ++j) {
                    const float* kj = ic + size_t(j) * c.idx_dim;
                    float s = 0.f;
                    for (int h = 0; h < c.idx_heads; ++h) {
                        const float* qh = qi.data() + size_t(h) * c.idx_dim;
                        float d = 0.f;
                        for (int t = 0; t < c.idx_dim; ++t) d += qh[t] * kj[t];
                        if (d > 0.f) s += iw[size_t(h)] * d;
                    }
                    sc[size_t(j)] = {s, j};
                }
                std::partial_sort(sc.begin(), sc.begin() + c.idx_topk, sc.end(),
                                  [](const auto& a, const auto& b) {
                                      if (a.first != b.first) return a.first > b.first;
                                      return a.second < b.second;
                                  });
                sel.resize(size_t(c.idx_topk));
                for (int i = 0; i < c.idx_topk; ++i) sel[size_t(i)] = sc[size_t(i)].second;
                std::sort(sel.begin(), sel.end());
            }
            std::vector<float> attn_out((size_t)(qdim));
            const float scale = 1.0f / std::sqrt(float(hd));
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (int h = 0; h < c.q_heads; ++h) {
                const float* qh = q.data() + size_t(h) * hd;
                std::vector<float> scores(sel.size());
                float mx = -1e30f;
                for (size_t si = 0; si < sel.size(); ++si) {
                    const float* kj = kv + size_t(sel[si]) * 2 * hd;
                    float d = 0.f;
                    for (int t = 0; t < hd; ++t) d += qh[t] * kj[t];
                    d *= scale;
                    scores[si] = d;
                    if (d > mx) mx = d;
                }
                float sum = 0.f;
                for (size_t si = 0; si < sel.size(); ++si) {
                    scores[si] = std::exp(scores[si] - mx);
                    sum += scores[si];
                }
                const float inv = 1.0f / sum;
                float* oh = attn_out.data() + size_t(h) * hd;
                for (int t = 0; t < hd; ++t) oh[t] = 0.f;
                for (size_t si = 0; si < sel.size(); ++si) {
                    const float wgt = scores[si] * inv;
                    const float* vj = kv + size_t(sel[si]) * 2 * hd + hd;
                    for (int t = 0; t < hd; ++t) oh[t] += wgt * vj[t];
                }
            }
            update.resize(size_t(H));
            linear(A.out, attn_out.data(), update.data());
            if (dbg_attn_) {
                std::printf("DBG_ATTN layer=%d pos=%d n_ctx=%d sel=%zu q_sum=%.6f k_sum=%.6f v_sum=%.6f update_sum=%.6f\n",
                            il, pos_, nctx, sel.size(), dbg_q_sum, dbg_k_sum, dbg_v_sum, vec_sum(update));
            }
            wide_write(L.hc_attn, streams_, H, update.data());
            timings_.attn_s += std::chrono::duration<double>(clock::now() - t0).count();
        }

        if (L.has_ffn) {
            const auto t0 = clock::now();
            wide_read(L.hc_ffn, streams_, L.ffn_norm, H, c.rms_eps, x_ffn);
            if (dbg_gdn) std::printf("DBG_GDN layer=%d ffn_norm_sum=%.6f\n", il, vec_sum(x_ffn));
            if (L.is_moe) {
                const M5Moe& M = L.moe;
                // Pre-mixer shortcut read via hc_moe_read + ffn_pre_exp_norm.
                std::vector<float> sc_vec((size_t)(H));
                for (int i = 0; i < H; ++i) {
                    float val = 0.f;
                    const float* rw = reinterpret_cast<const float*>(L.hc_moe_read.data);
                    for (int s = 0; s < 3; ++s) val += rw[s] * streams_pre[size_t(s * H + i)];
                    sc_vec[size_t(i)] = val;
                }
                const float* prew = reinterpret_cast<const float*>(M.pre_exp_norm.data);
                rms_norm(sc_vec.data(), prew, H, c.rms_eps, sc_vec.data());
                const int eh = c.expert_hidden, lat = c.latent;
                // Shared expert.
                std::vector<float> sh((size_t)(eh));
                linear(M.up_shexp, x_ffn.data(), sh.data());
                clamped_relu2(sh.data(), eh);
                std::vector<float> shared((size_t)(H));
                linear(M.down_shexp, sh.data(), shared.data());
                // Router + latent down.
                std::vector<float> glog((size_t)(c.experts));
                linear(M.gate_inp, sc_vec.data(), glog.data());
                // gate_inp shape is [hidden, experts] = ne0=H, ne1=experts; matvec_ref outputs ne1 = experts. OK.
                std::vector<float> latent_in((size_t)(lat));
                linear(M.latent_down, sc_vec.data(), latent_in.data());
                const float* bias = reinterpret_cast<const float*>(M.bias.data);
                std::vector<std::pair<float, int>> keys((size_t)(c.experts));
                for (int e = 0; e < c.experts; ++e) {
                    keys[size_t(e)] = {sigmoidf_(glog[size_t(e)]) + bias[e], e};
                }
                std::partial_sort(keys.begin(), keys.begin() + c.top_k, keys.end(),
                                  [](const auto& a, const auto& b) {
                                      if (a.first != b.first) return a.first > b.first;
                                      return a.second < b.second;
                                  });
                std::vector<int> ids((size_t)(c.top_k));
                std::vector<float> wts((size_t)(c.top_k));
                float wsum = 0.f;
                for (int k = 0; k < c.top_k; ++k) {
                    ids[size_t(k)] = keys[size_t(k)].second;
                    wts[size_t(k)] = sigmoidf_(glog[size_t(ids[size_t(k)])]);
                    wsum += wts[size_t(k)];
                }
                if (wsum < 6.103515625e-5f) wsum = 6.103515625e-5f;  // router weight-sum clamp
                for (int k = 0; k < c.top_k; ++k) wts[size_t(k)] = wts[size_t(k)] / wsum * c.routed_scale;
                if (dbg_moe_) {
                    std::printf("DBG_MOE layer=%d pos=%d ids=", il, pos_);
                    for (int k = 0; k < c.top_k; ++k) std::printf("%s%d", k ? "," : "", ids[size_t(k)]);
                    std::printf(" w=");
                    for (int k = 0; k < c.top_k; ++k) std::printf("%s%.5f", k ? "," : "", wts[size_t(k)]);
                    std::printf("\n");
                }
                std::vector<float> latent_acc((size_t)(lat), 0.f), eup((size_t)(eh)), edown((size_t)(lat));
                for (int k = 0; k < c.top_k; ++k) {
                    const int e = ids[size_t(k)];
                    linear_expert(M.up_exps, e, latent_in.data(), eup.data());
                    clamped_relu2(eup.data(), eh);
                    linear_expert(M.down_exps, e, eup.data(), edown.data());
                    for (int i = 0; i < lat; ++i) latent_acc[size_t(i)] += wts[size_t(k)] * edown[size_t(i)];
                }
                const float* rn = reinterpret_cast<const float*>(M.routed_norm.data);
                rms_norm(latent_acc.data(), rn, lat, c.rms_eps, latent_acc.data());
                std::vector<float> routed((size_t)(H));
                linear(M.latent_up, latent_acc.data(), routed.data());
                update.resize(size_t(H));
                for (int i = 0; i < H; ++i) update[size_t(i)] = shared[size_t(i)] + routed[size_t(i)];
                timings_.moe_s += std::chrono::duration<double>(clock::now() - t0).count();
            } else {
                const int ff = int(L.dense.up.ne1);
                std::vector<float> up((size_t)(ff));
                linear(L.dense.up, x_ffn.data(), up.data());
                if (dbg_g0) std::printf("DBG_GDN layer=%d dense_up_sum=%.6f\n", il, vec_sum(up));
                clamped_relu2(up.data(), ff);
                if (dbg_g0) std::printf("DBG_GDN layer=%d dense_act_sum=%.6f\n", il, vec_sum(up));
                update.resize(size_t(H));
                linear(L.dense.down, up.data(), update.data());
                if (dbg_g0) std::printf("DBG_GDN layer=%d dense_down_sum=%.6f\n", il, vec_sum(update));
                timings_.dense_s += std::chrono::duration<double>(clock::now() - t0).count();
            }
            wide_write(L.hc_ffn, streams_, H, update.data());
            if (dbg_g0) std::printf("DBG_GDN layer=%d l_out_sum=%.6f\n", il, vec_sum(streams_));
        }
        if (dbg_layers_) {
            double ss = 0.0;
            for (float v : streams_) ss += v;
            std::printf("DBG_LAYER layer=%d kind=%s ffn=%s streams_sum=%.6f\n", il,
                        L.is_gdn ? "gdn" : "attn",
                        L.has_ffn ? (L.is_moe ? "moe" : "dense") : "none", ss);
        }
    }
    // Final readout + output head.
    {
        const auto t0 = clock::now();
        const float* hr = reinterpret_cast<const float*>(model_->hc_head_read.data);
        const float* on = reinterpret_cast<const float*>(model_->output_norm.data);
        std::vector<float> hread((size_t)(H)), hnorm((size_t)(H));
        for (int i = 0; i < H; ++i) {
            float v = 0.f;
            for (int s = 0; s < 3; ++s) v += hr[s] * streams_[size_t(s * H + i)];
            hread[size_t(i)] = v;
        }
        rms_norm(hread.data(), on, H, c.rms_eps, hnorm.data());
        if (need_logits) {
            logits.resize(size_t(c.vocab));
            linear(model_->output, hnorm.data(), logits.data());
        }
        timings_.head_s += std::chrono::duration<double>(clock::now() - t0).count();
    }
    ++pos_;
    timings_.total_s += std::chrono::duration<double>(clock::now() - t_all0).count();
}

}  // namespace m5
