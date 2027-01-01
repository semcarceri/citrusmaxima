#pragma once
// Mistral 5 Nano Preview (NemoChonk 95B-A7B) GGUF schema + loader.
// Validates the NemoChonk metadata/tensor layout and exposes mmap-backed views.
#include "format/gguf_loader.h"
#include "m5/m5_quant.h"

#include <cstdint>
#include <string>
#include <vector>

namespace m5 {

// Recent-tail route histogram window (tokens) shared by M5Prefill, M5Gpu and
// the server's hot-domain classifier.
inline constexpr int kM5TailWindow = 1024;

struct M5Config {
    int hidden = 0;       // 3072
    int vocab = 0;        // 262144
    int n_layers = 0;     // 40
    int experts = 0;      // 512
    int top_k = 0;        // 10
    int shared_experts = 0;
    int expert_hidden = 0; // 4096
    int latent = 0;        // 768
    int kv_heads = 0;      // 1
    int q_heads = 0;       // 16
    int head_dim = 0;      // 256
    int idx_heads = 0;     // 4
    int idx_dim = 0;       // 128
    int idx_topk = 0;      // 2048
    int gdp_heads = 0;     // 24
    int gdp_kdim = 0;      // 128
    int gdp_vdim = 0;      // 64
    int gdp_updates = 0;   // 3
    int gdp_conv = 0;      // 4
    int residual_streams = 0; // 3
    int ffn_dense = 0;     // 12288
    float routed_scale = 0.f;
    float rms_eps = 0.f;
    float norm_eps = 0.f;
    double rope_theta = 0.0;
    std::vector<int64_t> ffn_len;
    std::vector<int64_t> expert_ffn_len;
    std::vector<int64_t> kv_heads_per_layer;
    std::vector<int64_t> expert_used_per_layer;
    std::string router_bias_space;
};

struct M5Tensor {
    uint32_t type = 0;
    const uint8_t* data = nullptr;
    uint64_t nbytes = 0;
    uint64_t row_bytes = 0;
    int64_t ne0 = 0, ne1 = 1, ne2 = 1;

    bool valid() const { return data != nullptr; }
    int64_t rows() const { return ne1; }
    int64_t cols() const { return ne0; }
    uint64_t expert_stride() const { return row_bytes * uint64_t(ne1); }
};

struct M5Mix {
    M5Tensor mix;   // [3,3] F32 (retention diagonal after GGUF conversion)
    float read[3] = {0, 0, 0};
    float write[3] = {0, 0, 0};
    float mixf[9] = {0};
    bool valid = false;
};

struct M5Gdn {
    M5Tensor q, k, v, gate, out;
    M5Tensor alpha, beta;
    M5Tensor ssm_a, ssm_dt, conv, norm;
};

struct M5Attn {
    M5Tensor q, k, v, out;
    M5Tensor idx_q_norm_w, idx_q_norm_b;
    M5Tensor idx_k_norm_w, idx_k_norm_b;
    M5Tensor idx_q_b, idx_k, idx_proj;
};

struct M5DenseFfn { M5Tensor up, down; };

struct M5Moe {
    M5Tensor gate_inp;      // [hidden, experts] F32
    M5Tensor bias;          // [experts] F32
    M5Tensor latent_down;   // [hidden, latent]
    M5Tensor latent_up;     // [latent, hidden]
    M5Tensor pre_exp_norm;  // [hidden]
    M5Tensor routed_norm;   // [latent]
    M5Tensor up_exps;       // [latent, expert_hidden, experts]
    M5Tensor down_exps;     // [expert_hidden, latent, experts]
    M5Tensor up_shexp;      // [hidden, expert_hidden]
    M5Tensor down_shexp;    // [expert_hidden, hidden]
};

struct M5Layer {
    int index = 0;
    bool is_gdn = false;
    bool has_ffn = false;
    bool is_moe = false;
    M5Tensor attn_norm;     // [hidden] F32
    M5Tensor ffn_norm;      // [hidden] F32 (when has_ffn)
    M5Mix hc_attn, hc_ffn;
    M5Tensor hc_moe_read;   // [3] F32 when MoE
    M5Gdn gdn;
    M5Attn attn;
    M5DenseFfn dense;
    M5Moe moe;
};

// Wave 6B B4a: device-visible (mapped pinned host) base pointers to the 512
// routed-expert up/down matrices of one MoE layer in the prefill module's
// prepacked [rowt][block][64 rows][block bytes] layout. Used by the decode
// hot-cache reload to Q4T-repack slots directly without a host memcpy pass.
struct M5HostExpertLayer {
    const uint8_t* up_dev = nullptr;
    const uint8_t* dn_dev = nullptr;
    uint64_t up_bytes = 0;
    uint64_t dn_bytes = 0;
};

struct M5Model {
    q4::GgufFile file;
    M5Config cfg;
    M5Tensor embed;         // token_embd [hidden, vocab] BF16
    M5Tensor output;        // output [hidden, vocab] Q4_K
    M5Tensor output_norm;   // [hidden] F32
    M5Tensor hc_head_read;  // [3] F32
    std::vector<M5Layer> layers;

    bool open(const std::string& path, std::string& err);
    const M5Tensor& find_required(const std::string& name) const;
};

// Shared helpers used by CPU and GPU engines.
inline void mix_unpack(M5Mix& m) {
    // mix tensor is F32 [3,3] row-major, read/write are F32 [3].
}

}  // namespace m5
