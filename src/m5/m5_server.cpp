// CitrusMaxima Mistral 5 Nano OpenAI-compatible server (thin CLI entry).
//
// All HTTP/SSE/socket/JSON/CORS/Host/auth/telemetry boilerplate lives in the
// shared q4::HttpServer + q4::CitrusServer layer (src/server/http_server.*).
// All Mistral 5 engine / tokenizer / Tekken chat protocol / [THINK] /
// [TOOL_CALLS] / Pixtral vision / MTP+suffix / session-snapshot logic lives in
// src/m5/m5_backend.{h,cpp}. Options are resolved through q4::RuntimeOptions
// (zero direct environment reads in this file).

#include "common/http_security.h"
#include "common/runtime_options.h"
#include "m5/m5_backend.h"
#include "server/chat_dialect.h"
#include "server/http_server.h"
#include "server/prefix_anchor_cache.h"
#include "server/tokenizer.h"

#include <algorithm>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

using q4::OptionSource;

q4::server::HttpServer* g_server = nullptr;

void on_signal(int) {
    if (g_server) g_server->wake_from_signal();
}

std::vector<std::string> split_comma_list(const std::string& text) {
    std::vector<std::string> out;
    size_t start = 0;
    while (start <= text.size()) {
        const size_t comma = text.find(',', start);
        const std::string item =
            comma == std::string::npos ? text.substr(start)
                                       : text.substr(start, comma - start);
        if (!item.empty()) out.push_back(item);
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return out;
}

void print_usage(const char* argv0) {
    std::printf(
        "CitrusMaxima Mistral 5 Nano OpenAI-compatible server\n\n"
        "Usage: %s --model <main.gguf> [options]\n\n"
        "  --model PATH               Main Mistral 5/NemoChonk GGUF (required)\n"
        "  --mtp-model PATH           MTP drafter GGUF (default sibling mtp-*.gguf)\n"
        "  --host-down-sidecar PATH   Repacked host-down expert sidecar\n"
        "  --no-sidecar               Disable host-down sidecar\n"
        "  --mmproj PATH              Pixtral vision projector GGUF (0 B permanent VRAM)\n"
        "  --no-vision                Disable Pixtral vision (text-only)\n"
        "  --drafter none|mtp         MTP drafter mode (default mtp)\n"
        "  --draft-tokens N           MTP draft tokens per round 1..7 (default 3)\n"
        "  --draft-p-min P            MTP draft top-1 probability gate (default 0.5)\n"
        "  --host HOST                Listen address (default 127.0.0.1)\n"
        "  --port PORT                Listen port (default 8080)\n"
        "  --max-ctx N                KV/context capacity in tokens (default 204800)\n"
        "  --kv-mode MODE             fp32 | fp16 | k8v4rot (default k8v4rot)\n"
        "  --kv-fp16 0|1              Legacy FP16 KV flag (--no-kv-fp16 selects fp32)\n"
        "  --batch-prefill-max N      Max prompt tokens on resident M5Gpu batch path (default 256)\n"
        "  --gpu-suffix-max N         Max warm suffix tokens on M5Gpu batch path (default 2048)\n"
        "  --prefix-anchors N         Periodic prefix anchor slots (default 8)\n"
        "  --anchor-stride N          Periodic anchor stride tokens (default 1024)\n"
        "  --no-prefix-cache          Disable periodic prefix anchors\n"
        "  --hot-pin-slots N          Deterministic hot expert slot budget (0 = auto)\n"
        "  --api-key KEY              Require Authorization: Bearer KEY for /v1/* routes\n"
        "  --image-root DIR           Allow local image paths strictly inside DIR\n"
        "  --cors-origin ORIGIN       Opt-in CORS origin (or '*' wildcard)\n"
        "  --allow-host HOST          Extra allowed HTTP Host header (repeatable)\n"
        "  --default-max-tokens N     Default max_tokens for chat/completions (default 8192)\n"
        "  --vram-cap-mib N           Committed VRAM cap in MiB (0 = disabled)\n"
        "  --vram-budget-mib N        Planning VRAM budget in MiB (0 = automatic)\n"
        "  --help                     Show this help\n",
        argv0);
}

bool has_help_flag(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-h" || a == "--help") return true;
    }
    return false;
}

int kv_mode_from_string(const std::string& mode) {
    if (mode == "fp32") return 0;
    if (mode == "fp16") return 1;
    return 2;  // k8v4rot
}

int suffix_domain_mode_from_string(const std::string& sd) {
    if (sd == "0" || sd == "off") return 0;
    if (sd == "codeedit_general") return 2;
    if (sd == "codeedit" || sd == "3") return 3;
    return 1;  // all / default
}

bool parse_cli_to_backend(int argc, char** argv, m5::M5BackendOptions& bo,
                          q4::RuntimeOptions& reg, std::string& host, int& port,
                          std::string& api_key, std::string& image_root,
                          std::string& cors_origin,
                          std::vector<std::string>& allowed_hosts, std::string& err) {
    if (!reg.parse_env(err)) return false;
    if (!reg.parse_cli_override(argc, argv, err, false)) return false;

    const std::string model_path = reg.get_string("m5_model");
    if (model_path.empty()) {
        err = "--model PATH is required";
        return false;
    }
    const int kv_port = int(reg.get_int("port"));
    if (kv_port < 0 || kv_port > 65535) {
        err = "invalid --port";
        return false;
    }
    const int max_ctx = int(reg.get_int("max_ctx"));
    if (max_ctx <= 0) {
        err = "invalid --max-ctx";
        return false;
    }
    const std::string cors = reg.get_string("cors_origin");
    if (!cors.empty() && !q4::http_security::header_value_safe(cors)) {
        err = "--cors-origin must be a safe non-empty header value";
        return false;
    }
    const std::vector<std::string> hosts =
        split_comma_list(reg.get_string("allow_host"));
    for (const auto& ah : hosts) {
        if (!q4::http_security::header_value_safe(ah)) {
            err = "--allow-host must be a safe non-empty host value";
            return false;
        }
    }

    int kv_mode = kv_mode_from_string(reg.get_string("m5_kv_mode"));
    if (reg.source("m5_kv_mode") == OptionSource::Default &&
        reg.source("m5_kv_fp16") != OptionSource::Default) {
        kv_mode = reg.get_bool("m5_kv_fp16") ? 1 : 0;
    }
    int prefix_anchors = int(reg.get_int("m5_prefix_anchors"));
    if (reg.get_bool("m5_no_prefix_cache")) prefix_anchors = 0;

    host = reg.get_string("host");
    port = kv_port;
    api_key = reg.get_string("api_key");
    image_root = reg.get_string("image_root");
    cors_origin = cors;
    allowed_hosts = hosts;

    bo.model_path = model_path;
    bo.mtp_path = reg.get_string("m5_mtp_model");
    bo.sidecar_path = reg.get_string("m5_sidecar_path");
    bo.mmproj_path = reg.get_string("m5_mmproj");
    bo.image_root = image_root;
    bo.served_model = "nemochonk";
    bo.display_model = "NemoChonk-95B-A7B";
    bo.config_hash = reg.resolved_hash();
    bo.use_sidecar = reg.get_bool("m5_sidecar");
    bo.use_mtp = reg.get_string("m5_drafter") == "mtp";
    bo.vision_enabled = reg.get_bool("m5_vision");
    bo.max_ctx = max_ctx;
    bo.draft_tokens = int(reg.get_int("m5_draft_tokens"));
    bo.draft_p_min = reg.get_double("m5_draft_p_min");
    bo.kv_mode = kv_mode;
    bo.batch_prefill_max = int(reg.get_int("m5_batch_prefill_max"));
    bo.gpu_suffix_max = int(reg.get_int("m5_gpu_suffix_max"));
    bo.prefix_anchors = prefix_anchors;
    bo.anchor_stride = int(reg.get_int("m5_anchor_stride"));
    bo.hot_pin_slots = int(reg.get_int("m5_hot_pin_slots"));
    bo.default_max_tokens = int(reg.get_int("m5_default_max_tokens"));
    bo.pf_cpu_safety = reg.get_string("m5pf_cpu_safety");
    bo.pf_mb = int(reg.get_int("m5_pf_mb"));
    bo.pf_profile = reg.get_bool("m5_pf_profile");
    bo.session_slots = int(reg.get_int("m5_session_slots"));
    bo.session_max_gb = reg.get_double("m5_session_max_gb");
    bo.prompt_end_slots = int(reg.get_int("m5_prompt_end_slots"));
    bo.no_module_warmup = reg.get_bool("m5_no_module_warmup");
    bo.no_vision_warmup = reg.get_bool("m5_no_vision_warmup");
    bo.no_decode_warmup = reg.get_bool("m5_no_decode_warmup");
    bo.no_big_warmup = reg.get_bool("m5_no_big_warmup");
    bo.big_warmup_tokens = int(reg.get_int("m5_big_warmup_tokens"));
    bo.mtp_tail_threshold = int(reg.get_int("m5_mtp_tail_threshold"));
    bo.mtp_tail_window = int(reg.get_int("m5_mtp_tail_window"));
    bo.timing = reg.get_bool("m5_timing");
    bo.mm_gpu_batch = reg.get_bool("m5_mm_gpu_batch");
    bo.prompt_unpin = reg.get_bool("m5_prompt_unpin");
    bo.prompt_hostmiss = reg.get_bool("m5_prompt_hostmiss");
    bo.module_anchor_chunk = int(reg.get_int("m5_module_anchor_chunk"));
    bo.pf_vram_exp = reg.get_bool("m5_pf_vram_exp");
    bo.pf_adapt_scratch = reg.get_bool("m5pf_adapt_scratch");
    bo.pf_pref_mb = int(reg.get_int("m5pf_pref_mb"));
    bo.pf_pref_min_tok = int(reg.get_int("m5pf_pref_min_tok"));
    bo.mtp_long_plain = reg.get_bool("m5_mtp_long_plain");
    bo.suffix_debug = reg.get_bool("m5_suffix_debug");
    bo.mtp_suffix = int(reg.get_int("m5_mtp_suffix"));
    bo.suffix_domain_mode =
        suffix_domain_mode_from_string(reg.get_string("m5_suffix_domain"));
    bo.turn_hist = reg.get_string("m5_turn_hist");
    bo.server_log_prompt = reg.get_bool("m5_server_log_prompt");
    bo.server_log_tokens = reg.get_bool("m5_server_log_tokens");
    bo.enable_test_hook = reg.get_bool("m5_server_enable_test_hook");

    // Preserve M5 server/library startup defaults for submodule environment
    // knobs that were previously set with setenv when unset.
    if (reg.source("m5pf_cpu_safety") == OptionSource::Default)
        ::setenv("M5PF_CPU_SAFETY", "1.15", 0);
    if (reg.source("m5_host_pool") == OptionSource::Default)
        ::setenv("M5_HOST_POOL", "0", 0);
    if (reg.source("m5_two_stream") == OptionSource::Default)
        ::setenv("M5_TWO_STREAM", "1", 0);
    if (reg.source("m5_host_spin_us") == OptionSource::Default)
        ::setenv("M5_HOST_SPIN_US", "0", 0);
    if (reg.source("m5_host_pin") == OptionSource::Default)
        ::setenv("M5_HOST_PIN", "1", 0);

    err.clear();
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (has_help_flag(argc, argv)) {
        print_usage(argv[0]);
        return 0;
    }
    q4::RuntimeOptions reg = q4::make_m5_server_options();
    m5::M5BackendOptions bo;
    std::string host;
    int port = 8080;
    std::string api_key;
    std::string image_root;
    std::string cors_origin;
    std::vector<std::string> allowed_hosts;
    std::string err;
    if (!parse_cli_to_backend(argc, argv, bo, reg, host, port, api_key,
                              image_root, cors_origin, allowed_hosts, err)) {
        std::fprintf(stderr, "error: %s\n\n", err.c_str());
        print_usage(argv[0]);
        return 2;
    }
    if (host != "127.0.0.1" && host.rfind("127.", 0) != 0 && api_key.empty()) {
        std::fprintf(stderr,
                     "[m5-server] WARNING: binding %s without --api-key exposes an "
                     "unauthenticated endpoint\n",
                     host.c_str());
    }

    m5::M5GenerationBackend backend(bo);
    if (!backend.init(err)) {
        std::fprintf(stderr, "[m5-server] init failed: %s\n", err.c_str());
        return 1;
    }
    if (!bo.vision_enabled) {
        std::fprintf(stderr,
                     "[m5-server] vision disabled (--no-vision); text-only\n");
    } else if (bo.mmproj_path.empty()) {
        std::fprintf(stderr,
                     "[m5-server] vision disabled (no --mmproj); text-only\n");
    } else {
        std::fprintf(stderr, "[m5-server] vision enabled: Pixtral mmproj=%s\n",
                     bo.mmproj_path.c_str());
    }
    std::fprintf(stderr,
                 "[m5-server] drafter=%s kv_mode=%s max_ctx=%d\n",
                 backend.drafter_label().c_str(),
                 bo.kv_mode == 0 ? "fp32" : (bo.kv_mode == 1 ? "fp16" : "k8v4rot"),
                 bo.max_ctx);

    q4::server::Tokenizer unused_tok;
    q4::server::PrefixAnchorOptions anchor_opts;
    anchor_opts.max_anchors = 0;
    anchor_opts.use_mlock = false;
    q4::server::PrefixAnchorCache anchors(anchor_opts);

    q4::server::CitrusServerOptions sopts;
    sopts.served_model_name = bo.served_model;
    sopts.display_model = bo.display_model;
    sopts.model_dir = bo.model_path;
    sopts.api_key = api_key;
    sopts.default_reasoning_effort = "high";
    sopts.default_max_tokens = bo.default_max_tokens;
    sopts.default_temperature = 0.0;
    sopts.default_top_p = 1.0;
    sopts.default_top_k = 0;
    sopts.default_presence_penalty = 0.0;
    sopts.default_frequency_penalty = 0.0;
    sopts.default_repetition_penalty = 1.0;
    sopts.config_hash = bo.config_hash;

    q4::server::CitrusServer citrus(backend, unused_tok, anchors, sopts);
    q4::server::HttpServerOptions hopts;
    hopts.host = host;
    hopts.port = port;
    hopts.max_body_bytes = 64ull << 20;
    hopts.io_timeout_ms = 60000;
    hopts.cors_origin = cors_origin;
    hopts.allowed_hosts = allowed_hosts;
    q4::server::HttpServer server(hopts);
    citrus.register_routes(server);
    if (!server.start(err)) {
        std::fprintf(stderr, "error: server failed: %s\n", err.c_str());
        return 1;
    }
    std::fprintf(stderr,
                 "[m5-server] listening on http://%s:%d (model_id=%s)\n",
                 host.c_str(), server.bound_port(), bo.served_model.c_str());
    std::fflush(stderr);
    g_server = &server;
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    const bool served = server.serve_forever();
    g_server = nullptr;
    citrus.shutdown();
    return served ? 0 : 1;
}
