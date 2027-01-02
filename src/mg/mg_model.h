#pragma once
// Muse Glimmer 1.5 30B GSQ-RCO IQ3_XXS model schema: validates GGUF metadata
// (42 KV keys, 731 tensors) and exposes per-layer tensor views. Also validates
// the DFlash-2 drafter GGUF (44 KV keys, 81 tensors).
#include "mg/mg_config.h"
#include "mg/mg_loader.h"
#include "mg/mg_tokenizer.h"

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace mg {

struct MgMainConfig {
    int hidden = 0;
    int ffn = 0;
    int layers = 0;
    int q_heads = 0;
    int kv_heads = 0;
    int head_dim = 0;
    int vocab = 102048;  // overwritten from tensors
    int swa_window = 0;
    float eps_pre = 0.f;
    float rope_theta = 0.f;
    float qk_scale = 3.87f;
    float logit_scale = 0.f;
    float softcap = 0.f;
    std::array<bool, kLayers> sliding{};
};

struct MgLayerTensors {
    const MgTensor* attn_norm = nullptr;
    const MgTensor* attn_q = nullptr;
    const MgTensor* attn_k = nullptr;
    const MgTensor* attn_v = nullptr;
    const MgTensor* attn_gate = nullptr;
    const MgTensor* attn_q_norm = nullptr;
    const MgTensor* attn_k_norm = nullptr;
    const MgTensor* attn_output = nullptr;
    const MgTensor* post_attn_norm = nullptr;
    const MgTensor* ffn_norm = nullptr;
    const MgTensor* ffn_gate = nullptr;
    const MgTensor* ffn_up = nullptr;
    const MgTensor* ffn_down = nullptr;
    const MgTensor* post_ffn_norm = nullptr;
    bool swa = true;
};

struct MgDflashConfig {
    int layers = 0;
    int hidden = 0;
    int ffn = 0;
    int q_heads = 0;
    int kv_heads = 0;
    int head_dim = 0;
    int block_size = 0;
    int conv_kernel = 0;
    int conv_group = 0;
    int selector_rank = 0;
    int selector_top_k = 0;
    int swa_window = 0;
    float eps = 0.f;
    float rope_theta = 0.f;
    bool causal = true;
    uint32_t mask_token_id = 0;
    std::array<int, dflash::kLayers> target_layers_from_gguf{};  // 1-indexed
    std::array<int, dflash::kLayers> target_layers_zero{};       // 0-indexed
    bool target_layers_ok = false;
};

struct MgStats {
    int main_tensors = 0;
    int main_kvs = 0;
    int dflash_tensors = 0;
    int dflash_kvs = 0;
    uint64_t main_payload_bytes = 0;
    uint64_t token_embd_bytes = 0;
    uint64_t gpu_weight_bytes = 0;
    uint64_t dflash_payload_bytes = 0;
    std::map<uint32_t, int> main_type_counts;
    std::map<uint32_t, int> dflash_type_counts;
    uint64_t main_header_end = 0;
    uint64_t main_data_base = 0;
    uint64_t dflash_header_end = 0;
    uint64_t dflash_data_base = 0;
};

class MgModel {
public:
    MgModel();

    bool open_main(const std::string& path, std::string& err);
    bool open_dflash(const std::string& path, std::string& err);

    const MgGgufFile& file() const { return file_; }
    const MgGgufFile& dflash_file() const { return dflash_file_; }
    const MgMainConfig& cfg() const { return cfg_; }
    const MgDflashConfig& dflash_cfg() const { return dc_;}
    const MgTokenizer& tokenizer() const { return tokenizer_; }
    const std::vector<MgLayerTensors>& layers() const { return layers_; }
    const MgTensor* output() const { return output_; }
    const MgTensor* output_norm() const { return output_norm_; }
    const MgTensor* token_embd() const { return token_embd_; }
    const MgStats& stats() const { return stats_; }
    bool dflash_loaded() const { return has_dflash_; }

    // Validate/report host norm weight statistics (1+w centered vs direct).
    struct NormAudit {
        bool available = false;
        bool q_norm_const = false;
        bool k_norm_const = false;
        float q_norm_mean = 0.f, q_norm_min = 0.f, q_norm_max = 0.f;
        float k_norm_mean = 0.f, k_norm_min = 0.f, k_norm_max = 0.f;
        float output_norm_mean = 0.f, output_norm_min = 0.f, output_norm_max = 0.f;
        float attn_norm_mean = 0.f;
        float ffn_norm_mean = 0.f;
        float post_attn_norm_mean = 0.f;
        float post_ffn_norm_mean = 0.f;
    };
    const NormAudit& norm_audit() const { return audit_; }

private:
    bool validate_main(std::string& err);
    bool validate_dflash(std::string& err);
    void compute_audit();

    MgGgufFile file_;
    MgGgufFile dflash_file_;
    MgTokenizer tokenizer_;
    MgMainConfig cfg_;
    MgDflashConfig dc_;
    std::vector<MgLayerTensors> layers_;
    const MgTensor* output_ = nullptr;
    const MgTensor* output_norm_ = nullptr;
    const MgTensor* token_embd_ = nullptr;
    MgStats stats_;
    NormAudit audit_;
    bool has_dflash_ = false;
};

}  // namespace mg
