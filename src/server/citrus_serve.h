#pragma once
// Unified `citrus serve <model>` front door (v1.2 Phase 2C).
//
// Host-only library (CUDA-free) implementing model-family auto-detection
// (GGUF header general.architecture streaming parse + safetensors config.json
// model_type/architectures + directory .gguf scan) and exact argv/env
// translation to the family server binary (citrus_server, citrus_m5_server,
// citrus_mg_server). Supports --dry-run-dispatch for zero-GPU E2E testing.

#include "server/json_util.h"

#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace q4::server {

enum class ModelFamilyId { Unknown, Qwen4, Mistral5, MuseGlimmer };

const char* model_family_id_name(ModelFamilyId id);
bool parse_model_family_id(std::string_view text, ModelFamilyId& out);

// Detect the model family from a GGUF file, a safetensors directory containing
// config.json, or a directory containing a .gguf file.
bool detect_model_family(const std::string& path, ModelFamilyId& out, std::string& err);

struct ServeRequest {
    std::string model_path;
    bool has_host = false;
    std::string host = "127.0.0.1";
    bool has_port = false;
    int port = 0;
    bool has_max_seq_len = false;
    int max_seq_len = 0;
    bool has_vram_cap_mib = false;
    int vram_cap_mib = 0;
    bool has_vram_budget_mib = false;
    int vram_budget_mib = 0;
    bool has_api_key = false;
    std::string api_key;
    bool has_image_root = false;
    std::string image_root;
    bool has_cors_origin = false;
    std::string cors_origin;
    std::vector<std::string> allow_hosts;
    ModelFamilyId family_override = ModelFamilyId::Unknown;
    bool dry_run_dispatch = false;
    std::vector<std::string> extra_family_args;
};

struct ServeDispatchPlan {
    ModelFamilyId family = ModelFamilyId::Unknown;
    std::string family_id;
    std::string server_binary;
    std::vector<std::string> argv;  // argv[0] == server_binary
    std::vector<std::pair<std::string, std::string>> env_overrides;
};

// Parses arguments after the "serve" subcommand (first positional is <model>).
bool parse_serve_args(const std::vector<std::string>& args, ServeRequest& out,
                      std::string& err);
bool parse_serve_args(int argc, const char* const* argv, ServeRequest& out,
                      std::string& err);

// Resolves detected family + sibling server binary + translated argv/env.
bool build_serve_dispatch(const ServeRequest& req, const std::string& self_argv0,
                          ServeDispatchPlan& plan, std::string& err);

Json serve_dispatch_json(const ServeDispatchPlan& plan);
std::string format_serve_dispatch_text(const ServeDispatchPlan& plan);
std::string format_serve_dispatch_json(const ServeDispatchPlan& plan);

// Prints the dispatch JSON and returns 0 for --dry-run-dispatch, otherwise
// applies env overrides and execv()s the family server binary. Returns a
// non-zero exit code (127) on failure with err populated.
int run_serve_dispatch(const ServeRequest& req, const std::string& self_argv0,
                       std::string& err);

}  // namespace q4::server
