#pragma once
// CPU reference forward for NemoChonk (Mistral 5 Nano) used to validate the
// architecture/loader and as a golden oracle for CUDA kernels.
#include "m5_model.h"

#include <cstdint>
#include <string>
#include <vector>

namespace m5 {

struct CpuTimings {
    double gdp_s = 0, attn_s = 0, moe_s = 0, dense_s = 0, head_s = 0, total_s = 0;
};

class M5Cpu {
public:
    bool init(const M5Model* model, int max_ctx, std::string& err);
    void reset();
    // Forward one token at current position; writes full vocab logits.
    void forward_token(uint32_t token_id, std::vector<float>& logits, bool need_logits = true);
    int position() const { return pos_; }
    void set_position(int p) { pos_ = p; }
    const CpuTimings& timings() const { return timings_; }
    void reset_timings() { timings_ = CpuTimings{}; }
    int vocab() const { return model_->cfg.vocab; }

private:
    const M5Model* model_ = nullptr;
    int max_ctx_ = 0;
    int pos_ = 0;
    std::vector<float> streams_;   // [3][hidden]
    std::vector<float> gdp_state_; // [32][24][64][128]
    std::vector<float> conv_hist_; // [32][3][16896] (oldest..newest history)
    std::vector<int> gdp_layer_idx_;   // block -> gdp ordinal or -1
    std::vector<int> attn_layer_idx_;  // block -> attn ordinal or -1
    // Attention caches: per attn ordinal, token-major.
    std::vector<float> kv_cache_;  // [8][max_ctx][512]
    std::vector<float> idx_cache_; // [8][max_ctx][128]
    // Scratch buffers.
    std::vector<float> tmp_, tmp2_, x_, x2_, y_;
    CpuTimings timings_;
    // Optional debug tracing (M5_DEBUG=layers,gdn0,attn,moe).
    bool dbg_layers_ = false;
    bool dbg_gdn0_ = false;
    bool dbg_gdn_all_ = false;
    bool dbg_attn_ = false;
    bool dbg_moe_ = false;
};

}  // namespace m5
