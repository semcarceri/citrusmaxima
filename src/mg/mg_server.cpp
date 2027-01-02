// CitrusMaxima Muse Glimmer 1.5 30B OpenAI-compatible server (thin CLI entry).
//
// All HTTP/SSE/socket/JSON/CORS/Host/auth/telemetry boilerplate lives in the
// shared q4::HttpServer + q4::CitrusServer layer (src/server/http_server.*).
// All Muse Glimmer engine / tokenizer / chat-protocol / dynamic vision /
// DFlash-2 + suffix + M8 incremental prefix-cache logic lives in
// src/mg/mg_backend.{h,cpp}. Options are resolved through q4::RuntimeOptions
// (zero direct environment reads in this file).

#include "common/http_security.h"
#include "common/runtime_options.h"
#include "mg/mg_backend.h"
#include "server/chat_dialect.h"
#include "server/http_server.h"
#include "server/prefix_anchor_cache.h"
#include "server/tokenizer.h"

#include <algorithm>
#include <csignal>
#include <cstdio>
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
        "CitrusMaxima Muse Glimmer 1.5 30B OpenAI-compatible server\n\n"
        "Usage: %s --model <main.gguf> [options]\n\n"
        "  --model PATH             Main Muse-Glimmer IQ3_XXS GGUF (required)\n"
        "  --dflash                 Enable DFlash-2 speculative drafting (if model provided)\n"
        "  --no-dflash              Disable DFlash-2 drafting (default without --dflash)\n"
        "  --dflash-model PATH      DFlash-2 drafter GGUF (also enables --dflash)\n"
        "  --suffix                 Enable host suffix drafter + adaptive selector (default)\n"
        "  --no-suffix              Disable suffix drafting / selector (DFlash-only drafting)\n"
        "  --mmproj PATH            Vision projector GGUF (Q8_0; dynamic host-mmap, 0 MiB idle VRAM)\n"
        "  --no-vision              Disable vision (text-only, 0 host RAM / 0 MiB vision VRAM)\n"
        "  --vision-resident        Reserved (dynamic streaming is always used; accepted for CLI compat)\n"
        "  --host HOST              Listen address (default 127.0.0.1)\n"
        "  --port PORT              Listen port (default 8090)\n"
        "  --max-ctx N              KV/context capacity in tokens (default 65536)\n"
        "  --kv-mode MODE           fp16 | k8v4rot (default k8v4rot)\n"
        "  --prefill-s8-coarse      W8A8 coarse-group INT8-TC prefill (M5 default)\n"
        "  --prefill-fp16           exact M2A blocked FP16 prefill fallback\n"
        "  --s8-group N             W8A8 scale group: 64|256|512\n"
        "  --s8-magic               magic-I2F bias-fold conversion (approximate)\n"
        "  --no-s8-magic            exact int2float conversion\n"
        "  --adaptive-t             confidence-gated adaptive verify T (M6 default)\n"
        "  --no-adaptive-t          fixed T=16 speculative verify (M5 behaviour)\n"
        "  --api-key KEY            Require Authorization: Bearer KEY for generation routes\n"
        "  --image-root DIR         Allow local image paths strictly inside DIR (default: off)\n"
        "  --cors-origin ORIGIN     Opt-in CORS origin (or '*' wildcard; default: no CORS)\n"
        "  --allow-host HOST        Extra allowed HTTP Host header (repeatable)\n"
        "  --default-max-tokens N   Default max_tokens for chat/completions\n"
        "  --reasoning-effort E     low|medium|high|xhigh (default xhigh)\n"
        "  --cutoff-date YYYY-MM-DD Override template knowledge cutoff date\n"
        "  --current-date DATE      Override template current date (empty disables)\n"
        "  --no-graphs              Disable CUDA graph capture\n"
        "  --verbose                Extra startup logging\n",
        argv0);
}

bool has_help_flag(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-h" || a == "--help") return true;
    }
    return false;
}

bool parse_cli_to_backend(int argc, char** argv, mg::MgBackendOptions& bo,
                          q4::RuntimeOptions& reg, std::string& host, int& port,
                          std::string& api_key, std::string& image_root,
                          std::string& cors_origin,
                          std::vector<std::string>& allowed_hosts, std::string& err) {
    if (!reg.parse_env(err)) return false;
    if (!reg.parse_cli_override(argc, argv, err, false)) return false;

    const std::string model_path = reg.get_string("mg_model");
    if (model_path.empty()) {
        err = "--model PATH is required";
        return false;
    }
    const int kv_port = int(reg.get_int("port"));
    if (kv_port <= 0 || kv_port > 65535) {
        err = "invalid --port";
        return false;
    }
    const int max_ctx = int(reg.get_int("max_ctx"));
    if (max_ctx < 512) {
        err = "invalid --max-ctx";
        return false;
    }
    const std::string kv_mode = reg.get_string("mg_kv_mode");
    if (kv_mode != "fp16" && kv_mode != "k8v4rot") {
        err = "invalid --kv-mode (use fp16 or k8v4rot)";
        return false;
    }
    const int s8_group = int(reg.get_int("mg_s8_group"));
    if (s8_group != 64 && s8_group != 256 && s8_group != 512) {
        err = "invalid --s8-group (use 64, 256 or 512)";
        return false;
    }
    bool prefill_s8 = reg.get_bool("mg_prefill_s8_coarse");
    bool prefill_fp16 = reg.get_bool("mg_prefill_fp16");
    const bool saw_s8 = reg.source("mg_prefill_s8_coarse") == OptionSource::Cli &&
                        reg.source_detail("mg_prefill_s8_coarse") == "--prefill-s8-coarse";
    const bool saw_fp16 = prefill_fp16 ||
                          (reg.source("mg_prefill") != OptionSource::Default &&
                           reg.get_string("mg_prefill") == "fp16");
    if (saw_s8 && saw_fp16) {
        err = "--prefill-s8-coarse cannot be combined with --prefill-fp16";
        return false;
    }
    if (saw_fp16) {
        prefill_s8 = false;
        prefill_fp16 = true;
    }
    if (reg.source("mg_prefill") == OptionSource::Default &&
        reg.source("mg_prefill_s8_coarse") == OptionSource::Default &&
        !saw_fp16) {
        prefill_s8 = true;
        prefill_fp16 = false;
    }

    std::string normalized_effort;
    const std::string effort = reg.get_string("mg_reasoning_effort");
    if (!q4::server::muse_glimmer_chat_dialect().validate_reasoning_effort(
            effort, normalized_effort, err)) {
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

    const bool suffix_val = reg.get_bool("mg_suffix");
    const bool suffix_set = reg.source("mg_suffix") != OptionSource::Default;
    const bool suffix_explicit = suffix_set && suffix_val;
    const bool no_suffix = suffix_set && !suffix_val;

    host = reg.get_string("host");
    port = kv_port;
    api_key = reg.get_string("api_key");
    image_root = reg.get_string("image_root");
    cors_origin = cors;
    allowed_hosts = hosts;

    bo.model_path = model_path;
    bo.dflash_model = reg.get_string("mg_dflash_model");
    bo.mmproj = reg.get_string("mg_mmproj");
    bo.max_ctx = max_ctx;
    bo.kv_mode = kv_mode;
    bo.image_root = image_root;
    bo.served_model = "muse-glimmer-1.5-30b";
    bo.display_model = "Muse-Glimmer-1.5-30B";
    bo.reasoning_effort = normalized_effort;
    bo.cutoff_date = reg.get_string("mg_cutoff_date");
    bo.current_date = reg.get_string("mg_current_date");
    bo.config_hash = reg.resolved_hash();
    bo.default_max_tokens = int(reg.get_int("mg_default_max_tokens"));
    bo.default_temperature = 1.0;
    bo.default_top_p = 0.95;
    bo.default_top_k = 64;
    bo.dflash = reg.get_bool("mg_dflash") || !bo.dflash_model.empty();
    bo.suffix_explicit = suffix_explicit;
    bo.no_suffix = no_suffix;
    bo.no_vision = !reg.get_bool("mg_vision");
    bo.vision_resident = reg.get_bool("mg_vision_resident");
    bo.no_graphs = !reg.get_bool("mg_graphs");
    bo.verbose = reg.get_bool("mg_verbose");
    bo.prefill_s8_coarse = prefill_s8;
    bo.prefill_fp16 = prefill_fp16;
    bo.s8_group = s8_group;
    bo.s8_magic = reg.get_bool("mg_s8_magic");
    bo.adaptive_t = reg.get_bool("mg_adaptive_t");
    bo.no_module_warmup = reg.get_bool("mg_no_module_warmup");
    err.clear();
    return true;
}

std::string prefill_label_for(const mg::MgBackendOptions& bo) {
    if (!(bo.prefill_s8_coarse && !bo.prefill_fp16)) return "fp16";
    char buf[48];
    std::snprintf(buf, sizeof(buf), "w8a8-g%d%s", bo.s8_group,
                  bo.s8_magic ? "-magic" : "-exact");
    return std::string(buf);
}

}  // namespace

int main(int argc, char** argv) {
    if (has_help_flag(argc, argv)) {
        print_usage(argv[0]);
        return 0;
    }
    q4::RuntimeOptions reg = q4::make_mg_server_options();
    mg::MgBackendOptions bo;
    std::string host;
    int port = 8090;
    std::string api_key;
    std::string image_root;
    std::string cors_origin;
    std::vector<std::string> allowed_hosts;
    std::string err;
    if (!parse_cli_to_backend(argc, argv, bo, reg, host, port, api_key, image_root,
                              cors_origin, allowed_hosts, err)) {
        std::fprintf(stderr, "error: %s\n\n", err.c_str());
        print_usage(argv[0]);
        return 2;
    }

    mg::MgGenerationBackend backend(bo);
    if (!backend.init(err)) {
        std::fprintf(stderr, "error: engine init failed: %s\n", err.c_str());
        return 1;
    }
    if (bo.no_vision) {
        std::fprintf(stderr,
                     "[mg-server] vision disabled (--no-vision); 0 host RAM / "
                     "0 MiB vision VRAM\n");
    } else if (bo.mmproj.empty()) {
        std::fprintf(stderr,
                     "[mg-server] vision disabled (no --mmproj); text-only, "
                     "0 host RAM / 0 MiB vision VRAM\n");
    } else {
        std::fprintf(stderr,
                     "[mg-server] vision enabled: dynamic host-mmap mmproj=%s "
                     "(0 MiB idle VRAM, transient workspace freed per image)\n",
                     bo.mmproj.c_str());
    }
    std::fprintf(stderr, "[mg-server] prefill=%s max_chunk=%d kv=%s adaptive_t=%d\n",
                 prefill_label_for(bo).c_str(), std::min(2048, bo.max_ctx),
                 bo.kv_mode.c_str(), bo.adaptive_t ? 1 : 0);

    // Shared serving layer (MG protocol adapter drives the MG tokenizer/template).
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
    sopts.default_reasoning_effort = bo.reasoning_effort;
    sopts.default_max_tokens = bo.default_max_tokens;
    sopts.default_temperature = bo.default_temperature;
    sopts.default_top_p = bo.default_top_p;
    sopts.default_top_k = bo.default_top_k;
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
    std::fprintf(stderr, "[mg-server] listening on http://%s:%d (served model: %s)\n",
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
