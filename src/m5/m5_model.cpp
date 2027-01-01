#include "m5_model.h"

#include <cmath>
#include <cstring>
#include <stdexcept>

namespace m5 {

namespace {

M5Tensor to_tensor(const q4::GgufTensorRef& r) {
    M5Tensor t;
    t.type = r.type;
    t.data = r.data;
    t.nbytes = r.nbytes;
    t.row_bytes = r.row_bytes;
    t.ne0 = r.ne0();
    t.ne1 = r.ne1();
    t.ne2 = r.ne2();
    return t;
}

bool is_dense_quant(uint32_t t) {
    switch (t) {
        case T_F32: case T_F16: case T_BF16: case T_Q8_0: case T_Q4_K:
        case T_IQ2_XXS: case T_IQ2_XS: case T_IQ3_XXS: case T_IQ3_S:
        case T_IQ2_S: case T_IQ4_XS:
            return true;
        default: return false;
    }
}

M5Tensor require_tensor(const q4::GgufFile& f, const std::string& name,
                        int ndims, const int64_t* shape, bool require_f32 = false) {
    const auto* r = f.find(name);
    if (!r) throw std::runtime_error("missing tensor: " + name);
    const auto& d = r->dims;
    if (int(d.size()) != ndims) {
        throw std::runtime_error("tensor " + name + ": expected " + std::to_string(ndims) +
                                 " dims, got " + std::to_string(d.size()));
    }
    for (int i = 0; i < ndims; ++i) {
        if (int64_t(d[size_t(i)]) != shape[i]) {
            throw std::runtime_error("tensor " + name + ": dim[" + std::to_string(i) +
                                     "] expected " + std::to_string(shape[i]) + ", got " +
                                     std::to_string(d[size_t(i)]));
        }
    }
    if (require_f32 && r->type != T_F32) {
        throw std::runtime_error("tensor " + name + ": expected F32, got type " +
                                 std::to_string(r->type));
    }
    if (!require_f32 && !is_dense_quant(r->type)) {
        throw std::runtime_error("tensor " + name + ": unsupported quant type " +
                                 std::to_string(r->type));
    }
    if (!r->data || !r->row_bytes) throw std::runtime_error("tensor " + name + ": empty data");
    return to_tensor(*r);
}

M5Tensor require_vec(const q4::GgufFile& f, const std::string& name, int64_t n, bool f32 = true) {
    int64_t shape[1] = {n};
    return require_tensor(f, name, 1, shape, f32);
}

M5Tensor require_mat(const q4::GgufFile& f, const std::string& name, int64_t k, int64_t n) {
    int64_t shape[2] = {k, n};
    return require_tensor(f, name, 2, shape, false);
}

M5Tensor require_mat3(const q4::GgufFile& f, const std::string& name, int64_t k, int64_t n, int64_t e) {
    int64_t shape[3] = {k, n, e};
    return require_tensor(f, name, 3, shape, false);
}

void read_f32_tensor(const M5Tensor& t, float* out) {
    if (t.type != T_F32) throw std::runtime_error("read_f32_tensor: not F32");
    std::memcpy(out, t.data, size_t(t.nbytes));
}

M5Mix load_mix(const q4::GgufFile& f, int layer, const char* which) {
    const std::string p = "blk." + std::to_string(layer) + ".hc_" + which;
    M5Mix m;
    { int64_t sh[2] = {3, 3}; m.mix = require_tensor(f, p + "_mix.weight", 2, sh, true); }
    M5Tensor rd = require_vec(f, p + "_read.weight", 3, true);
    M5Tensor wr = require_vec(f, p + "_write.weight", 3, true);
    std::memcpy(m.mixf, m.mix.data, 9 * sizeof(float));
    std::memcpy(m.read, rd.data, 3 * sizeof(float));
    std::memcpy(m.write, wr.data, 3 * sizeof(float));
    m.valid = true;
    return m;
}

int64_t kv_i64(const q4::GgufFile& f, const char* key) {
    uint64_t u = 0;
    if (f.get_u64(key, u)) return int64_t(u);
    int64_t s = 0;
    if (f.get_i64(key, s)) return s;
    throw std::runtime_error(std::string("missing/invalid integer KV: ") + key);
}

double kv_f64(const q4::GgufFile& f, const char* key) {
    double d = 0;
    if (f.get_f64(key, d)) return d;
    throw std::runtime_error(std::string("missing/invalid float KV: ") + key);
}

}  // namespace

bool M5Model::open(const std::string& path, std::string& err) {
    try {
        if (!file.open(path, err)) return false;
        if (file.architecture() != "nemochonk") {
            throw std::runtime_error("unsupported architecture: " + file.architecture());
        }
        auto& c = cfg;
        c.n_layers = int(kv_i64(file, "nemochonk.block_count"));
        c.hidden = int(kv_i64(file, "nemochonk.embedding_length"));
        c.vocab = int(kv_i64(file, "nemochonk.vocab_size"));
        c.experts = int(kv_i64(file, "nemochonk.expert_count"));
        c.top_k = int(kv_i64(file, "nemochonk.expert_used_count"));
        c.shared_experts = int(kv_i64(file, "nemochonk.expert_shared_count"));
        c.latent = int(kv_i64(file, "nemochonk.moe_latent_size"));
        c.q_heads = int(kv_i64(file, "nemochonk.attention.head_count"));
        c.head_dim = int(kv_i64(file, "nemochonk.attention.key_length"));
        c.idx_heads = int(kv_i64(file, "nemochonk.attention.indexer.head_count"));
        c.idx_dim = int(kv_i64(file, "nemochonk.attention.indexer.key_length"));
        c.idx_topk = int(kv_i64(file, "nemochonk.attention.indexer.top_k"));
        c.gdp_heads = int(kv_i64(file, "nemochonk.ssm.group_count"));
        c.gdp_kdim = int(kv_i64(file, "nemochonk.ssm.state_size"));
        c.gdp_updates = 3;  // NemoChonk fixed 3 Householder updates
        c.gdp_conv = int(kv_i64(file, "nemochonk.ssm.conv_kernel"));
        c.gdp_vdim = int(kv_i64(file, "nemochonk.ssm.inner_size")) / c.gdp_heads;
        c.residual_streams = int(kv_i64(file, "nemochonk.hyper_connection.count"));
        c.routed_scale = float(kv_f64(file, "nemochonk.expert_weights_scale"));
        c.rms_eps = float(kv_f64(file, "nemochonk.attention.layer_norm_rms_epsilon"));
        c.norm_eps = float(kv_f64(file, "nemochonk.attention.layer_norm_epsilon"));
        c.rope_theta = kv_f64(file, "nemochonk.rope.freq_base");
        if (!file.get_string("nemochonk.router_bias_space", c.router_bias_space)) {
            throw std::runtime_error("missing nemochonk.router_bias_space");
        }
        if (!file.get_i64_array("nemochonk.feed_forward_length", c.ffn_len) ||
            int(c.ffn_len.size()) != c.n_layers) {
            throw std::runtime_error("bad nemochonk.feed_forward_length");
        }
        if (!file.get_i64_array("nemochonk.expert_feed_forward_length", c.expert_ffn_len) ||
            int(c.expert_ffn_len.size()) != c.n_layers) {
            throw std::runtime_error("bad nemochonk.expert_feed_forward_length");
        }
        if (!file.get_i64_array("nemochonk.attention.head_count_kv", c.kv_heads_per_layer) ||
            int(c.kv_heads_per_layer.size()) != c.n_layers) {
            throw std::runtime_error("bad nemochonk.attention.head_count_kv");
        }
        c.expert_hidden = 0;
        for (int64_t v : c.expert_ffn_len) {
            if (v > 0) { c.expert_hidden = int(v); break; }
        }
        if (c.hidden != 3072 || c.vocab != 262144 || c.n_layers != 40 || c.experts != 512 ||
            c.top_k != 10 || c.shared_experts != 1 || c.latent != 768 ||
            c.q_heads != 16 || c.head_dim != 256 || c.idx_heads != 4 || c.idx_dim != 128 ||
            c.idx_topk != 2048 || c.gdp_heads != 24 || c.gdp_kdim != 128 || c.gdp_vdim != 64 ||
            c.gdp_conv != 4 || c.residual_streams != 3 || c.router_bias_space != "score" ||
            std::abs(c.routed_scale - 3.16f) > 1e-4f) {
            throw std::runtime_error("unsupported NemoChonk geometry in GGUF metadata");
        }
        const int64_t H = c.hidden;
        int64_t emb_shape[2] = {H, c.vocab};
        embed = require_tensor(file, "token_embd.weight", 2, emb_shape, false);
        // token embedding is BF16 in this checkpoint family
        if (embed.type != T_BF16) {
            throw std::runtime_error("token_embd.weight: expected BF16");
        }
        output = require_mat(file, "output.weight", H, c.vocab);
        output_norm = require_vec(file, "output_norm.weight", H, true);
        hc_head_read = require_vec(file, "hc_head_read.weight", 3, true);

        layers.clear();
        layers.resize(size_t(c.n_layers));
        for (int il = 0; il < c.n_layers; ++il) {
            M5Layer& L = layers[size_t(il)];
            L.index = il;
            const std::string bp = "blk." + std::to_string(il) + ".";
            L.is_gdn = c.kv_heads_per_layer[size_t(il)] == 0;
            const int64_t ffn = c.ffn_len[size_t(il)];
            const int64_t exp_ffn = c.expert_ffn_len[size_t(il)];
            L.has_ffn = (ffn > 0) || (exp_ffn > 0);
            L.is_moe = exp_ffn > 0;
            L.attn_norm = require_vec(file, bp + "attn_norm.weight", H, true);
            L.hc_attn = load_mix(file, il, "attn");
            if (L.has_ffn) {
                L.ffn_norm = require_vec(file, bp + "ffn_norm.weight", H, true);
                L.hc_ffn = load_mix(file, il, "ffn");
            }
            if (L.is_gdn) {
                const int64_t nh = c.gdp_heads, kd = c.gdp_kdim, vd = c.gdp_vdim, r = c.gdp_updates;
                const int64_t qdim = nh * kd;
                const int64_t kdim = nh * r * kd;
                const int64_t vdim = nh * r * vd;
                const int64_t gate_dim = nh * vd;  // 1536
                const int64_t conv_ch = kdim + vdim + qdim;
                auto& g = L.gdn;
                g.q = require_mat(file, bp + "attn_q.weight", H, qdim);
                g.k = require_mat(file, bp + "attn_k.weight", H, kdim);
                g.v = require_mat(file, bp + "attn_v.weight", H, vdim);
                g.gate = require_mat(file, bp + "attn_gate.weight", H, gate_dim);
                g.out = require_mat(file, bp + "attn_output.weight", gate_dim, H);
                g.alpha = require_mat(file, bp + "ssm_alpha.weight", H, nh);
                g.beta = require_mat(file, bp + "ssm_beta.weight", H, nh * r);
                g.ssm_a = require_vec(file, bp + "ssm_a.weight", nh, true);
                g.ssm_dt = require_vec(file, bp + "ssm_dt.bias", nh, true);
                g.conv = require_mat(file, bp + "ssm_conv1d.weight", c.gdp_conv, conv_ch);
                if (g.conv.type != T_F32) throw std::runtime_error("ssm_conv1d must be F32");
                g.norm = require_vec(file, bp + "ssm_norm.weight", gate_dim, true);
            } else {
                auto& a = L.attn;
                a.q = require_mat(file, bp + "attn_q.weight", H, int64_t(c.q_heads) * c.head_dim);
                a.k = require_mat(file, bp + "attn_k.weight", H, int64_t(c.head_dim));
                a.v = require_mat(file, bp + "attn_v.weight", H, int64_t(c.head_dim));
                a.out = require_mat(file, bp + "attn_output.weight", int64_t(c.q_heads) * c.head_dim, H);
                a.idx_q_norm_w = require_vec(file, bp + "indexer.q_norm.weight", H, true);
                a.idx_q_norm_b = require_vec(file, bp + "indexer.q_norm.bias", H, true);
                a.idx_k_norm_w = require_vec(file, bp + "indexer.k_norm.weight", c.idx_dim, true);
                a.idx_k_norm_b = require_vec(file, bp + "indexer.k_norm.bias", c.idx_dim, true);
                a.idx_q_b = require_mat(file, bp + "indexer.attn_q_b.weight", H, int64_t(c.idx_heads) * c.idx_dim);
                a.idx_k = require_mat(file, bp + "indexer.attn_k.weight", H, c.idx_dim);
                a.idx_proj = require_mat(file, bp + "indexer.proj.weight", H, c.idx_heads);
            }
            if (L.is_moe) {
                if (ffn != 0) throw std::runtime_error("unexpected dense+MoE layer");
                L.hc_moe_read = require_vec(file, bp + "hc_moe_read.weight", 3, true);
                auto& m = L.moe;
                if (exp_ffn != c.expert_hidden) throw std::runtime_error("bad expert hidden dim");
                m.gate_inp = require_mat(file, bp + "ffn_gate_inp.weight", H, c.experts);
                if (m.gate_inp.type != T_F32) throw std::runtime_error("ffn_gate_inp must be F32");
                m.bias = require_vec(file, bp + "exp_probs_b.bias", c.experts, true);
                m.pre_exp_norm = require_vec(file, bp + "ffn_pre_exp_norm.weight", H, true);
                m.routed_norm = require_vec(file, bp + "ffn_routed_norm.weight", c.latent, true);
                m.latent_down = require_mat(file, bp + "ffn_latent_down.weight", H, c.latent);
                m.latent_up = require_mat(file, bp + "ffn_latent_up.weight", c.latent, H);
                m.up_exps = require_mat3(file, bp + "ffn_up_exps.weight", c.latent, exp_ffn, c.experts);
                m.down_exps = require_mat3(file, bp + "ffn_down_exps.weight", exp_ffn, c.latent, c.experts);
                m.up_shexp = require_mat(file, bp + "ffn_up_shexp.weight", H, exp_ffn);
                m.down_shexp = require_mat(file, bp + "ffn_down_shexp.weight", exp_ffn, H);
            } else if (L.has_ffn) {
                if (ffn <= 0) throw std::runtime_error("bad dense FFN length");
                L.dense.up = require_mat(file, bp + "ffn_up.weight", H, ffn);
                L.dense.down = require_mat(file, bp + "ffn_down.weight", ffn, H);
            }
        }
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

const M5Tensor& M5Model::find_required(const std::string& name) const {
    const auto* r = file.find(name);
    if (!r) throw std::runtime_error("missing tensor " + name);
    static M5Tensor tmp;
    tmp = to_tensor(*r);
    return tmp;
}

}  // namespace m5
