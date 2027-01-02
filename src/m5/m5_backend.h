#pragma once
// Mistral 5 Nano unified backend (v1.2 Phase 2C).
//
// M5TokenizerAdapter implements the host request-boundary ITokenizer contract;
// M5GenerationBackend wraps the isolated Mistral 5 engine (M5Prefill / M5Gpu /
// M5MtpDrafter / M5SuffixDrafter / M5VisionEncoder / session snapshots /
// periodic anchors) behind q4::server::IGenerationBackend and exposes the M5
// chat protocol (Tekken template renderer + [THINK]/[TOOL_CALLS] streaming
// parser + Pixtral vision + reasoning effort low|high|max).
//
// Pure header host types only: CUDA engine internals stay in m5_backend.cpp
// behind a Pimpl so host tests can include this header without CUDA headers.

#include "server/http_server.h"
#include "server/tokenizer_contract.h"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace m5 {

class M5TekkenTokenizer;

// Mistral 5 Nano backend configuration (options resolved by RuntimeOptions in
// src/m5/m5_server.cpp; zero direct getenv calls in server/backend).
struct M5BackendOptions {
    std::string model_path;
    std::string mtp_path;
    std::string sidecar_path;
    std::string mmproj_path;
    std::string image_root;
    std::string served_model = "nemochonk";
    std::string display_model = "NemoChonk-95B-A7B";
    std::string config_hash;
    bool use_sidecar = true;
    bool use_mtp = true;
    bool vision_enabled = true;
    int max_ctx = 204800;
    int draft_tokens = 3;
    double draft_p_min = 0.5;
    int kv_mode = 2;  // 0=fp32, 1=fp16, 2=k8v4rot
    int batch_prefill_max = 256;
    int gpu_suffix_max = 2048;
    int prefix_anchors = 8;
    int anchor_stride = 1024;
    int hot_pin_slots = 0;
    int default_max_tokens = 8192;
    // Internal tuning knobs (previously read via getenv inside m5_server.cpp).
    std::string pf_cpu_safety;
    int pf_mb = 0;
    bool pf_profile = false;
    int session_slots = 8;
    double session_max_gb = 10.0;
    int prompt_end_slots = 8;
    bool no_module_warmup = false;
    bool no_vision_warmup = false;
    bool no_decode_warmup = false;
    bool no_big_warmup = false;
    int big_warmup_tokens = 0;
    int mtp_tail_threshold = 2048;
    int mtp_tail_window = 1024;
    bool timing = false;
    bool mm_gpu_batch = false;
    bool prompt_unpin = true;
    bool prompt_hostmiss = false;
    int module_anchor_chunk = 0;
    bool pf_vram_exp = true;
    bool pf_adapt_scratch = true;
    int pf_pref_mb = 1400;
    int pf_pref_min_tok = 4000;
    bool mtp_long_plain = true;
    bool suffix_debug = false;
    int mtp_suffix = 6;
    int suffix_domain_mode = 1;
    std::string turn_hist;
    bool server_log_prompt = false;
    bool server_log_tokens = false;
    bool enable_test_hook = false;
};

// Request-boundary ITokenizer adapter over M5TekkenTokenizer (Tekken vocab).
// Methods are defined in m5_backend.cpp so host-only tests can include this
// header without linking m5_tokenizer.cpp.
class M5TokenizerAdapter final : public q4::server::ITokenizer {
public:
    explicit M5TokenizerAdapter(const M5TekkenTokenizer& tokenizer);
    std::vector<int32_t> encode(std::string_view text,
                                bool add_special = false) const override;
    std::string decode(const std::vector<int32_t>& ids,
                       bool skip_special = false) const override;
    std::string decode_piece(int32_t id) const override;
    int32_t vocab_size() const override;
    int32_t eos_token_id() const override;
    bool is_stop_token(int32_t id) const override;
    std::string_view name() const override;

private:
    const M5TekkenTokenizer* tok_;
};

// Mistral 5 Nano generation backend.
class M5GenerationBackend final : public q4::server::IGenerationBackend {
public:
    explicit M5GenerationBackend(M5BackendOptions opts);
    ~M5GenerationBackend() override;
    M5GenerationBackend(const M5GenerationBackend&) = delete;
    M5GenerationBackend& operator=(const M5GenerationBackend&) = delete;

    bool init(std::string& err);

    bool is_ready(std::string* err = nullptr) const override;
    void reset_sequence() override;
    std::string model_name() const override;
    int max_seq_len() const override;
    int vocab_size() const override;
    std::string drafter_label() const override;
    q4::server::BackendCapabilities capabilities() const override;
    q4::server::BackendStatsSnapshot stats_snapshot() const override;
    const q4::server::ChatDialect& chat_dialect() const override;
    const q4::server::IChatProtocol* chat_protocol() const override;
    std::string engine_label() const override;
    std::string server_version() const override;
    q4::server::Json health_extra() const override;
    q4::server::Json stats_extra() const override;
    q4::server::Json request_timings_extra(
        const q4::server::GenerationMetrics& gm) const override;
    bool prepare_multimodal(const q4::server::GenRequest& req,
                            q4::server::MultimodalPrep& out, std::string& err) override;
    q4::server::VisionCacheStats vision_cache_stats() const override;
    bool generate(const q4::server::GenRequest& req,
                  const q4::server::GenCallbacks& cb,
                  q4::server::GenerationMetrics& out, std::string& err) override;
    bool is_client_error(const std::string& err) const override;
    std::string client_error_type(const std::string& err) const override;
    bool requires_auth(std::string_view path) const override;
    bool auth_error_counts() const override { return false; }
    std::string auth_error_message() const override { return "invalid api key"; }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace m5
