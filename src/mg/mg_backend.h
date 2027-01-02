#pragma once
// Muse Glimmer 1.5 30B unified backend (v1.2 Phase 2B).
//
// MgTokenizerAdapter implements the host request-boundary ITokenizer contract;
// MgGenerationBackend wraps the isolated MG engine (MgGpu / DFlash-2 /
// Suffix / MgVision / M8 incremental prefix cache) behind IGenerationBackend
// and exposes the MG chat protocol (GGUF template renderer + streaming
// assistant block/reasoning parser + dynamic vision expander).
//
// Pure header host types only: CUDA engine internals stay in mg_backend.cpp
// behind a Pimpl so host tests can include this header without CUDA headers.

#include "mg/mg_config.h"
#include "mg/mg_server_core.h"
#include "mg/mg_tokenizer.h"
#include "server/http_server.h"
#include "server/tokenizer_contract.h"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace mg {

// Muse Glimmer 1.5 backend configuration (options resolved by RuntimeOptions
// in src/mg/mg_server.cpp; zero direct getenv calls in server/backend).
struct MgBackendOptions {
    std::string model_path;
    std::string dflash_model;
    std::string mmproj;
    int max_ctx = 65536;
    std::string kv_mode = "k8v4rot";
    std::string served_model = "muse-glimmer-1.5-30b";
    std::string display_model = "Muse-Glimmer-1.5-30B";
    std::string image_root;
    std::string reasoning_effort = "xhigh";
    std::string cutoff_date = "2026-02-28";
    std::string current_date;  // empty disables template current date
    std::string config_hash;
    int default_max_tokens = 4096;
    double default_temperature = 1.0;
    double default_top_p = 0.95;
    int default_top_k = 64;
    bool dflash = false;
    bool suffix_explicit = false;
    bool no_suffix = false;
    bool no_vision = false;
    bool vision_resident = false;
    bool no_graphs = false;
    bool verbose = false;
    bool prefill_s8_coarse = true;
    bool prefill_fp16 = false;
    int s8_group = 64;
    bool s8_magic = false;
    bool adaptive_t = true;
    bool no_module_warmup = false;
};

// Request-boundary ITokenizer adapter over MgTokenizer (GGUF vocabulary).
class MgTokenizerAdapter final : public q4::server::ITokenizer {
public:
    explicit MgTokenizerAdapter(const MgTokenizer& tokenizer) : tok_(&tokenizer) {}

    std::vector<int32_t> encode(std::string_view text, bool add_special = false) const override {
        const std::vector<uint32_t> ids = tok_->tokenize(text, add_special, true);
        std::vector<int32_t> out;
        out.reserve(ids.size());
        for (uint32_t id : ids) out.push_back(static_cast<int32_t>(id));
        return out;
    }

    std::string decode(const std::vector<int32_t>& ids,
                       bool skip_special = false) const override {
        std::vector<uint32_t> raw;
        raw.reserve(ids.size());
        for (int32_t id : ids) {
            if (id < 0) continue;
            const uint32_t u = static_cast<uint32_t>(id);
            if (skip_special && tok_->is_special(u)) continue;
            raw.push_back(u);
        }
        return tok_->detokenize(raw, !skip_special, skip_special);
    }

    std::string decode_piece(int32_t id) const override {
        if (id < 0) return std::string();
        return tok_->token_bytes(static_cast<uint32_t>(id));
    }

    int32_t vocab_size() const override { return static_cast<int32_t>(tok_->vocab_size()); }
    int32_t eos_token_id() const override { return static_cast<int32_t>(kTokEos); }
    bool is_stop_token(int32_t id) const override {
        return id == static_cast<int32_t>(kTokEos) ||
               id == static_cast<int32_t>(kTokEot);
    }
    std::string_view name() const override { return "muse_glimmer"; }

private:
    const MgTokenizer* tok_;
};

// Muse Glimmer 1.5 generation backend.
class MgGenerationBackend final : public q4::server::IGenerationBackend {
public:
    explicit MgGenerationBackend(MgBackendOptions opts);
    ~MgGenerationBackend() override;
    MgGenerationBackend(const MgGenerationBackend&) = delete;
    MgGenerationBackend& operator=(const MgGenerationBackend&) = delete;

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
    bool prepare_multimodal(const q4::server::GenRequest& req,
                            q4::server::MultimodalPrep& out, std::string& err) override;
    bool requires_auth(std::string_view path) const override;
    bool auth_error_counts() const override { return true; }
    std::string auth_error_message() const override {
        return "invalid or missing Authorization: Bearer API key";
    }
    q4::server::VisionCacheStats vision_cache_stats() const override;
    bool generate(const q4::server::GenRequest& req,
                  const q4::server::GenCallbacks& cb,
                  q4::server::GenerationMetrics& out, std::string& err) override;
    bool is_client_error(const std::string& err) const override;
    std::string client_error_type(const std::string& err) const override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace mg
