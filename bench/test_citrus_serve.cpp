// Host unit test for v1.2 Phase 2C:
//   * citrus serve <model> family auto-detection (GGUF header metadata,
//     config.json model_type/architectures, directory .gguf fallback)
//   * exact per-family dispatch argv/env translation + --dry-run-dispatch
//   * RuntimeOptions M5 option specs / env / CLI / redaction / validation
//   * M5TokenizerAdapter contract compile check
#include "common/runtime_options.h"
#include "m5/m5_backend.h"
#include "server/citrus_serve.h"
#include "server/tokenizer_contract.h"

#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

using namespace q4::server;

namespace {

int g_checks = 0;
int g_failures = 0;

void expect(bool cond, const char* what) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::printf("FAIL: %s\n", what);
    }
}

bool contains(const std::vector<std::string>& v, const std::string& s) {
    return std::find(v.begin(), v.end(), s) != v.end();
}

std::string quote_sh(const std::string& s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out.push_back(c);
    }
    out += "'";
    return out;
}

void write_u32(std::ofstream& f, uint32_t v) {
    unsigned char b[4] = {static_cast<unsigned char>(v & 0xff),
                          static_cast<unsigned char>((v >> 8) & 0xff),
                          static_cast<unsigned char>((v >> 16) & 0xff),
                          static_cast<unsigned char>((v >> 24) & 0xff)};
    f.write(reinterpret_cast<const char*>(b), 4);
}

void write_u64(std::ofstream& f, uint64_t v) {
    for (int i = 0; i < 8; ++i)
        f.put(static_cast<char>((v >> (8 * i)) & 0xff));
}

void write_str(std::ofstream& f, const std::string& s) {
    write_u64(f, s.size());
    f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

void write_gguf(const std::filesystem::path& path, const std::string& arch,
                uint32_t version = 3) {
    std::ofstream f(path, std::ios::binary);
    f.write("GGUF", 4);
    write_u32(f, version);
    if (version == 1) {
        write_u32(f, 0);  // tensor count
        write_u32(f, 4);  // kv count
    } else {
        write_u64(f, 0);  // tensor count
        write_u64(f, 4);  // kv count
    }
    // KV 1: string metadata before architecture.
    write_str(f, "general.name");
    write_u32(f, 8);
    write_str(f, "Citrus Synthetic Test");
    // KV 2: uint32 scalar.
    write_str(f, "general.sample_int");
    write_u32(f, 4);
    write_u32(f, 42);
    // KV 3: string array (exercises array skipping).
    write_str(f, "tokenizer.ggml.tokens");
    write_u32(f, 9);
    write_u32(f, 8);
    write_u64(f, 3);
    write_str(f, "alpha");
    write_str(f, "beta");
    write_str(f, "gamma");
    // KV 4: general.architecture (target).
    write_str(f, "general.architecture");
    write_u32(f, 8);
    write_str(f, arch);
}

void write_text(const std::filesystem::path& path, const std::string& text) {
    std::ofstream f(path, std::ios::binary);
    f << text;
}

bool is_hex16(const std::string& s) {
    if (s.size() != 16) return false;
    for (unsigned char c : s) {
        if (!std::isxdigit(c)) return false;
    }
    return true;
}

q4::OptionRegistry::EnvLookup make_lookup(
    const std::map<std::string, std::string>& env) {
    return [env](std::string_view name) -> std::optional<std::string> {
        auto it = env.find(std::string(name));
        if (it == env.end()) return std::nullopt;
        return it->second;
    };
}

void test_detection(const std::filesystem::path& dir) {
    // ---- GGUF header detection for all three families + GGUF v1/v2 ----
    const std::filesystem::path g_qwen = dir / "qwen4-q3k.gguf";
    const std::filesystem::path g_m5 = dir / "nemochonk-iq3s.gguf";
    const std::filesystem::path g_mg = dir / "muse-glimmer-iq3xxs.gguf";
    const std::filesystem::path g_v1 = dir / "v1-mistral5.gguf";
    const std::filesystem::path g_v2 = dir / "v2-qwen4.gguf";
    const std::filesystem::path g_real_m5 = dir / "real-nemochonk.gguf";
    const std::filesystem::path g_real_mg = dir / "real-muse-glimmer.gguf";
    write_gguf(g_qwen, "qwen4_moe");
    write_gguf(g_m5, "mistral3");
    write_gguf(g_mg, "gemma4");
    write_gguf(g_real_m5, "nemochonk");
    write_gguf(g_real_mg, "muse-glimmer");
    write_gguf(g_v1, "mistral3", 1);
    write_gguf(g_v2, "qwen3_5_moe", 2);

    ModelFamilyId fam = ModelFamilyId::Unknown;
    std::string err;
    expect(detect_model_family(g_qwen.string(), fam, err) &&
               fam == ModelFamilyId::Qwen4,
           "GGUF qwen4_moe -> Qwen4");
    expect(detect_model_family(g_m5.string(), fam, err) &&
               fam == ModelFamilyId::Mistral5,
           "GGUF mistral3 -> Mistral5");
    expect(detect_model_family(g_mg.string(), fam, err) &&
               fam == ModelFamilyId::MuseGlimmer,
           "GGUF gemma4 -> MuseGlimmer");
    expect(detect_model_family(g_v1.string(), fam, err) &&
               fam == ModelFamilyId::Mistral5,
           "GGUF v1 mistral3 -> Mistral5");
    expect(detect_model_family(g_v2.string(), fam, err) &&
               fam == ModelFamilyId::Qwen4,
           "GGUF v2 qwen3_5_moe -> Qwen4");
    expect(detect_model_family(g_real_m5.string(), fam, err) &&
               fam == ModelFamilyId::Mistral5,
           "real GGUF arch nemochonk -> Mistral5");
    expect(detect_model_family(g_real_mg.string(), fam, err) &&
               fam == ModelFamilyId::MuseGlimmer,
           "real GGUF arch muse-glimmer -> MuseGlimmer");

    // ---- Directory with config.json (safetensors / EXL3) ----
    auto make_cfg_dir = [&](const char* name, const char* json) {
        const std::filesystem::path d = dir / name;
        std::filesystem::create_directories(d);
        write_text(d / "config.json", json);
        return d;
    };
    const auto d_qwen = make_cfg_dir(
        "exl3-qwen4",
        R"({"model_type":"qwen4_moe","architectures":["Qwen4ForCausalLM"]})");
    const auto d_m5 = make_cfg_dir(
        "cfg-mistral5",
        R"({"model_type":"mistral3","architectures":["Mistral3ForCausalLM"]})");
    const auto d_mg = make_cfg_dir(
        "cfg-gemma4",
        R"({"model_type":"gemma4","architectures":["Gemma4ForConditionalGeneration"]})");
    const auto d_arch_only = make_cfg_dir(
        "cfg-arch-only",
        R"({"architectures":["MuseGlimmerForCausalLM"]})");
    const auto d_text_cfg = make_cfg_dir(
        "cfg-text-config",
        R"({"model_type":"multimodal","text_config":{"model_type":"qwen3_5_moe"}})");

    expect(detect_model_family(d_qwen.string(), fam, err) &&
               fam == ModelFamilyId::Qwen4,
           "config.json qwen4_moe -> Qwen4");
    expect(detect_model_family(d_m5.string(), fam, err) &&
               fam == ModelFamilyId::Mistral5,
           "config.json mistral3 -> Mistral5");
    expect(detect_model_family(d_mg.string(), fam, err) &&
               fam == ModelFamilyId::MuseGlimmer,
           "config.json gemma4 -> MuseGlimmer");
    expect(detect_model_family(d_arch_only.string(), fam, err) &&
               fam == ModelFamilyId::MuseGlimmer,
           "config.json architectures-only MuseGlimmer -> MuseGlimmer");
    expect(detect_model_family(d_text_cfg.string(), fam, err) &&
               fam == ModelFamilyId::Qwen4,
           "config.json text_config qwen3_5_moe -> Qwen4");

    // ---- Directory without config.json: scan for .gguf ----
    const std::filesystem::path d_scan = dir / "scan-m5";
    std::filesystem::create_directories(d_scan);
    write_gguf(d_scan / "mmproj-f16.gguf", "clip");
    write_gguf(d_scan / "NemoChonk-00001-of-00002.gguf", "mistral5");
    expect(detect_model_family(d_scan.string(), fam, err) &&
               fam == ModelFamilyId::Mistral5,
           "directory .gguf scan skips mmproj and detects mistral5");

    // ---- Corrupt / missing inputs return clean errors ----
    expect(!detect_model_family((dir / "does-not-exist.gguf").string(), fam, err),
           "missing path rejected");
    expect(err.find("not found") != std::string::npos,
           "missing path error mentions not found");

    const std::filesystem::path bad_magic = dir / "bad-magic.gguf";
    write_text(bad_magic, "NOTGGUF1234567890");
    expect(!detect_model_family(bad_magic.string(), fam, err),
           "bad GGUF magic rejected");
    expect(err.find("bad GGUF magic") != std::string::npos,
           "bad magic error message");

    const std::filesystem::path trunc = dir / "truncated.gguf";
    {
        std::ofstream f(trunc, std::ios::binary);
        f.write("GGUF", 4);
        write_u32(f, 3);
        write_u64(f, 0);
        write_u64(f, 2);
        write_str(f, "general.architecture");
        write_u32(f, 8);
        // truncated string length/value
    }
    expect(!detect_model_family(trunc.string(), fam, err),
           "truncated GGUF rejected");
    expect(err.find("truncated") != std::string::npos,
           "truncated error message");

    const auto d_empty = dir / "empty-dir";
    std::filesystem::create_directories(d_empty);
    expect(!detect_model_family(d_empty.string(), fam, err),
           "empty directory rejected");
    expect(err.find("no config.json or .gguf") != std::string::npos,
           "empty directory error message");

    const auto d_badcfg =
        make_cfg_dir("cfg-invalid", R"({"model_type": )");
    expect(!detect_model_family(d_badcfg.string(), fam, err),
           "invalid config.json rejected");
    expect(err.find("invalid config.json") != std::string::npos,
           "invalid config.json error message");

    const auto d_unknown = make_cfg_dir("cfg-unknown",
                                        R"({"model_type":"unknown_arch"})");
    expect(!detect_model_family(d_unknown.string(), fam, err),
           "unrecognized config.json model_type rejected");
    expect(err.find("unrecognized model family") != std::string::npos,
           "unrecognized config error message");

    const std::filesystem::path bad_arch = dir / "unknown-arch.gguf";
    write_gguf(bad_arch, "phi9");
    expect(!detect_model_family(bad_arch.string(), fam, err),
           "unrecognized GGUF architecture rejected");
    expect(err.find("unrecognized GGUF architecture") != std::string::npos,
           "unrecognized GGUF architecture message");
}

void test_parse_and_dispatch(const std::filesystem::path& dir,
                             const std::string& citrus_bin) {
    // Ensure CITRUS_BUILD_DIR does not affect the self-dir resolution test.
    const char* saved_build = std::getenv("CITRUS_BUILD_DIR");
    const std::optional<std::string> saved =
        saved_build ? std::optional<std::string>(saved_build) : std::nullopt;
    ::unsetenv("CITRUS_BUILD_DIR");

    const std::filesystem::path g_qwen = dir / "qwen4-q3k.gguf";
    const std::filesystem::path g_m5 = dir / "nemochonk-iq3s.gguf";
    const std::filesystem::path g_mg = dir / "muse-glimmer-iq3xxs.gguf";
    const std::filesystem::path d_qwen = dir / "exl3-qwen4";
    const std::string self = "/opt/citrus/bin/citrus";

    struct Case {
        std::string model;
        const char* family;
        const char* binary;
        const char* max_flag;
    };
    const std::vector<Case> cases = {
        {d_qwen.string(), "qwen4", "/opt/citrus/bin/citrus_server", "--max-seq-len"},
        {g_m5.string(), "mistral5", "/opt/citrus/bin/citrus_m5_server", "--max-ctx"},
        {g_mg.string(), "muse_glimmer", "/opt/citrus/bin/citrus_mg_server", "--max-ctx"},
    };
    for (const auto& tc : cases) {
        ServeRequest req;
        std::string err;
        const std::vector<std::string> args = {
            tc.model, "--dry-run-dispatch", "--host", "127.0.0.1",
            "--port", "8088", "--max-seq-len", "16384", "--vram-cap-mib",
            "12288", "--vram-budget-mib", "8192", "--api-key", "tok",
            "--image-root", "/tmp/imgs", "--cors-origin", "https://a.example",
            "--allow-host", "a.local", "--allow-host", "b.local", "--",
            "--extra-flag", "value"};
        expect(parse_serve_args(args, req, err), "parse serve args");
        expect(req.dry_run_dispatch, "dry_run parsed");
        expect(req.extra_family_args.size() == 2 &&
                   req.extra_family_args[0] == "--extra-flag",
               "extra args after --");

        ServeDispatchPlan plan;
        expect(build_serve_dispatch(req, self, plan, err), "build dispatch");
        expect(plan.family_id == tc.family,
               "dispatch family_id matches expected");
        expect(plan.server_binary == tc.binary,
               "dispatch sibling binary resolved from argv0 dir");
        expect(plan.argv.size() >= 2 && plan.argv[0] == tc.binary &&
                   plan.argv[1] == "--model" && plan.argv[2] == tc.model,
               "dispatch argv starts with binary --model <model>");
        expect(contains(plan.argv, "--host") && contains(plan.argv, "127.0.0.1"),
               "dispatch forwards --host");
        expect(contains(plan.argv, "--port") && contains(plan.argv, "8088"),
               "dispatch forwards --port");
        expect(contains(plan.argv, tc.max_flag) && contains(plan.argv, "16384"),
               "dispatch translates --max-seq-len to family flag");
        expect(contains(plan.argv, "--vram-cap-mib") &&
                   contains(plan.argv, "12288"),
               "dispatch forwards --vram-cap-mib");
        expect(contains(plan.argv, "--vram-budget-mib") &&
                   contains(plan.argv, "8192"),
               "dispatch forwards --vram-budget-mib");
        expect(contains(plan.argv, "--api-key") && contains(plan.argv, "tok"),
               "dispatch forwards --api-key");
        expect(contains(plan.argv, "--image-root") &&
                   contains(plan.argv, "/tmp/imgs"),
               "dispatch forwards --image-root");
        expect(contains(plan.argv, "--cors-origin") &&
                   contains(plan.argv, "https://a.example"),
               "dispatch forwards --cors-origin");
        size_t ah_count = 0;
        for (const auto& a : plan.argv) {
            if (a == "--allow-host") ++ah_count;
        }
        expect(ah_count == 2 && contains(plan.argv, "a.local") &&
                   contains(plan.argv, "b.local"),
               "dispatch forwards repeated --allow-host");
        expect(plan.argv.size() >= 2 &&
                   plan.argv[plan.argv.size() - 2] == "--extra-flag" &&
                   plan.argv.back() == "value",
               "dispatch appends extra family args verbatim");
        bool env_cap = false, env_budget = false;
        for (const auto& kv : plan.env_overrides) {
            if (kv.first == "CITRUS_VRAM_CAP_MIB" && kv.second == "12288")
                env_cap = true;
            if (kv.first == "CITRUS_VRAM_BUDGET_MIB" && kv.second == "8192")
                env_budget = true;
        }
        expect(env_cap && env_budget, "dispatch sets VRAM env overrides");

        const std::string text = format_serve_dispatch_text(plan);
        expect(text.find(std::string("family=") + tc.family) != std::string::npos,
               "text format includes family");
        expect(text.find(tc.binary) != std::string::npos,
               "text format includes binary");

        const std::string json_s = format_serve_dispatch_json(plan);
        Json j;
        std::string perr;
        expect(parse_json(json_s, j, perr) && j.is_object(),
               "dispatch JSON is valid");
        expect(j.get_string("family") == tc.family &&
                   j.get_string("binary") == tc.binary,
               "dispatch JSON family/binary fields");
        const Json* argv_j = j.find("argv");
        expect(argv_j && argv_j->is_array() &&
                   argv_j->arr.size() == plan.argv.size(),
               "dispatch JSON argv array");
        const Json* env_j = j.find("env");
        expect(env_j && env_j->get_string("CITRUS_VRAM_CAP_MIB") == "12288",
               "dispatch JSON env object");
    }

    // --family override works even when detection would fail.
    {
        ServeRequest req;
        std::string err;
        const std::filesystem::path bad = dir / "unknown-arch.gguf";
        expect(parse_serve_args(std::vector<std::string>{
                   bad.string(), "--family", "mistral5", "--dry-run-dispatch"},
                   req, err),
               "parse --family override");
        ServeDispatchPlan plan;
        expect(build_serve_dispatch(req, self, plan, err),
               "dispatch with --family override");
        expect(plan.family_id == "mistral5" &&
                   plan.server_binary == "/opt/citrus/bin/citrus_m5_server",
               "override picks mistral5 server");
    }

    // Invalid args rejected.
    {
        ServeRequest req;
        std::string err;
        expect(!parse_serve_args(std::vector<std::string>{}, req, err),
               "missing model path rejected");
        expect(!parse_serve_args(std::vector<std::string>{g_m5.string(), "--port", "70000"},
                                 req, err),
               "invalid port rejected");
        expect(!parse_serve_args(std::vector<std::string>{g_m5.string(), "--port", "abc"},
                                 req, err),
               "non-numeric port rejected");
        expect(!parse_serve_args(std::vector<std::string>{g_m5.string(), "--max-seq-len", "0"},
                                 req, err),
               "zero max-seq-len rejected");
        expect(!parse_serve_args(std::vector<std::string>{g_m5.string(), "--vram-cap-mib", "-1"},
                                 req, err),
               "negative vram-cap-mib rejected");
        expect(!parse_serve_args(std::vector<std::string>{g_m5.string(), "--vram-budget-mib", "x"},
                                 req, err),
               "non-numeric vram-budget-mib rejected");
        expect(!parse_serve_args(std::vector<std::string>{g_m5.string(), "--family", "llama"},
                                 req, err),
               "invalid family rejected");
        expect(!parse_serve_args(std::vector<std::string>{g_m5.string(), "--bogus"}, req, err),
               "unknown serve flag rejected");
        expect(!parse_serve_args(std::vector<std::string>{g_m5.string(), "--port"}, req, err),
               "missing flag value rejected");
        expect(!parse_serve_args(std::vector<std::string>{g_m5.string(), "--cors-origin", "bad origin"},
                                 req, err),
               "unsafe cors origin rejected");
        expect(!parse_serve_args(std::vector<std::string>{g_m5.string(), "--allow-host", ""},
                                 req, err),
               "empty allow-host rejected");
    }

    // E2E `citrus serve ... --dry-run-dispatch` via the built binary.
    if (!citrus_bin.empty() && ::access(citrus_bin.c_str(), X_OK) == 0) {
        const std::string cmd =
            quote_sh(citrus_bin) + " serve " + quote_sh(d_qwen.string()) +
            " --dry-run-dispatch --host 127.0.0.1 --port 8088 --vram-cap-mib 12288";
        FILE* p = ::popen(cmd.c_str(), "r");
        expect(p != nullptr, "popen citrus --dry-run-dispatch");
        if (p) {
            std::string out;
            char buf[4096];
            while (std::fgets(buf, sizeof(buf), p)) out += buf;
            const int status = ::pclose(p);
            expect(WIFEXITED(status) && WEXITSTATUS(status) == 0,
                   "citrus --dry-run-dispatch exit 0");
            Json j;
            std::string perr;
            expect(parse_json(out, j, perr) && j.is_object(),
                   "citrus --dry-run-dispatch prints valid JSON");
            expect(j.get_string("family") == "qwen4",
                   "citrus dry-run detects qwen4");
            expect(j.get_string("binary").find("citrus_server") != std::string::npos,
                   "citrus dry-run resolves sibling citrus_server");
            const Json* argv_j = j.find("argv");
            bool has_vram = false, has_port = false;
            if (argv_j && argv_j->is_array()) {
                for (const auto& a : argv_j->arr) {
                    if (a.is_string() && a.s == "--vram-cap-mib") has_vram = true;
                    if (a.is_string() && a.s == "--port") has_port = true;
                }
            }
            expect(has_vram && has_port, "citrus dry-run argv has port and vram cap");
            const Json* env_j = j.find("env");
            expect(env_j && env_j->get_string("CITRUS_VRAM_CAP_MIB") == "12288",
                   "citrus dry-run env has CIRTUS_VRAM_CAP_MIB");
        }
    }

    if (saved) ::setenv("CITRUS_BUILD_DIR", saved->c_str(), 1);
}

void test_m5_runtime_options() {
    static_assert(std::is_base_of_v<q4::server::ITokenizer, m5::M5TokenizerAdapter>,
                  "M5TokenizerAdapter implements ITokenizer");

    q4::OptionRegistry reg = q4::make_m5_server_options();
    const char* names[] = {
        "host", "port", "api_key", "image_root", "cors_origin", "allow_host",
        "vram_cap_mib", "vram_budget_mib", "max_ctx", "m5_model", "m5_mtp_model",
        "m5_sidecar_path", "m5_sidecar", "m5_mmproj", "m5_vision", "m5_drafter",
        "m5_draft_tokens", "m5_draft_p_min", "m5_kv_mode", "m5_kv_fp16",
        "m5_batch_prefill_max", "m5_gpu_suffix_max", "m5_prefix_anchors",
        "m5_no_prefix_cache", "m5_anchor_stride", "m5_hot_pin_slots",
        "m5_default_max_tokens", "m5pf_cpu_safety", "m5_pf_mb", "m5_pf_profile",
        "m5_session_slots", "m5_session_max_gb", "m5_prompt_end_slots",
        "m5_no_module_warmup", "m5_no_vision_warmup", "m5_no_decode_warmup",
        "m5_no_big_warmup", "m5_big_warmup_tokens", "m5_mtp_tail_threshold",
        "m5_mtp_tail_window", "m5_timing", "m5_mm_gpu_batch", "m5_prompt_unpin",
        "m5_prompt_hostmiss", "m5_module_anchor_chunk", "m5_pf_vram_exp",
        "m5pf_adapt_scratch", "m5pf_pref_mb", "m5pf_pref_min_tok",
        "m5_mtp_long_plain", "m5_suffix_debug", "m5_mtp_suffix",
        "m5_suffix_domain", "m5_turn_hist", "m5_server_log_prompt",
        "m5_server_log_tokens", "m5_server_enable_test_hook", "m5_host_pool",
        "m5_two_stream", "m5_host_spin_us", "m5_host_pin",
    };
    for (const char* n : names) {
        expect(reg.has_option(n),
               (std::string("M5 option registered: ") + n).c_str());
    }
    expect(reg.get_int("port") == 8080, "M5 default port 8080");
    expect(reg.get_int("max_ctx") == 204800, "M5 default max_ctx 204800");
    expect(reg.get_string("m5_drafter") == "mtp", "M5 default drafter mtp");
    expect(reg.get_string("m5_kv_mode") == "k8v4rot", "M5 default kv_mode k8v4rot");
    expect(reg.get_int("m5_draft_tokens") == 3, "M5 default draft_tokens 3");
    expect(reg.get_int("m5_prefix_anchors") == 8, "M5 default prefix anchors 8");
    expect(reg.get_int("m5_default_max_tokens") == 8192,
           "M5 default max_tokens 8192");
    expect(reg.get_bool("m5_vision"), "M5 default vision true");
    expect(reg.get_bool("m5_sidecar"), "M5 default sidecar true");

    const q4::OptionSpec* model_spec = reg.find_option("m5_model");
    expect(model_spec && model_spec->scope == q4::OptionScope::M5 &&
               model_spec->env_var == "M5_MODEL" &&
               model_spec->cli_flag == "--model",
           "m5_model spec metadata");
    const q4::OptionSpec* api_spec = reg.find_option("api_key");
    expect(api_spec && api_spec->secret &&
               api_spec->env_var == "CITRUS_API_KEY" &&
               std::find(api_spec->env_aliases.begin(),
                         api_spec->env_aliases.end(),
                         "M5_API_KEY") != api_spec->env_aliases.end(),
           "M5 api_key secret spec + M5_API_KEY alias");
    const q4::OptionSpec* cap_spec = reg.find_option("vram_cap_mib");
    expect(cap_spec && cap_spec->scope == q4::OptionScope::Common &&
               cap_spec->stability == q4::Stability::Tuning &&
               cap_spec->cli_flag == "--vram-cap-mib",
           "M5 vram_cap_mib spec metadata");
    const q4::OptionSpec* prefix_spec = reg.find_option("max_ctx");
    expect(prefix_spec && prefix_spec->cli_aliases.size() == 1 &&
               prefix_spec->cli_aliases[0] == "--max-seq-len",
           "M5 max_ctx exposes --max-seq-len alias");

    // Env parse incl. secret redaction.
    std::map<std::string, std::string> env = {
        {"M5_MODEL", "/tmp/m5.gguf"},
        {"M5_API_KEY", "m5-super-secret"},
        {"M5_MAX_CTX", "262144"},
        {"M5_KV_MODE", "fp16"},
        {"M5_DEFAULT_MAX_TOKENS", "4096"},
        {"M5_VRAM_CAP_MIB", "12288"},
        {"M5_NO_MODULE_WARMUP", "1"},
        {"M5_DRAFT_TOKENS", "5"},
        {"M5_MTP_SUFFIX", "4"},
        {"M5_SERVER_LOG_PROMPT", "true"},
    };
    std::string err;
    expect(reg.parse_env(make_lookup(env), err), "M5 env parse succeeds");
    expect(reg.get_string("m5_model") == "/tmp/m5.gguf", "M5_MODEL env");
    expect(reg.get_string("api_key") == "m5-super-secret", "M5_API_KEY env");
    expect(reg.get_int("max_ctx") == 262144, "M5_MAX_CTX env");
    expect(reg.get_string("m5_kv_mode") == "fp16", "M5_KV_MODE env");
    expect(reg.get_int("m5_default_max_tokens") == 4096,
           "M5_DEFAULT_MAX_TOKENS env");
    expect(reg.get_int("vram_cap_mib") == 12288, "M5_VRAM_CAP_MIB env");
    expect(reg.get_bool("m5_no_module_warmup"), "M5_NO_MODULE_WARMUP env");
    expect(reg.get_int("m5_draft_tokens") == 5, "M5_DRAFT_TOKENS env");
    expect(reg.get_int("m5_mtp_suffix") == 4, "M5_MTP_SUFFIX env");
    expect(reg.get_bool("m5_server_log_prompt"), "M5_SERVER_LOG_PROMPT env");
    const std::string json = reg.resolved_json();
    expect(json.find("\"api_key\":\"<redacted>\"") != std::string::npos,
           "M5 resolved JSON redacts api_key");
    expect(json.find("m5-super-secret") == std::string::npos,
           "M5 resolved JSON omits secret value");
    expect(reg.is_secret("api_key"), "M5 api_key is_secret");
    const std::string hash_a = reg.resolved_hash();
    expect(is_hex16(hash_a), "M5 resolved hash 16 hex chars");
    q4::OptionRegistry reg_b = q4::make_m5_server_options();
    env["M5_API_KEY"] = "m5-other-secret";
    expect(reg_b.parse_env(make_lookup(env), err), "M5 env parse B");
    expect(reg_b.resolved_json() == json,
           "M5 redacted JSON identical for different secrets");
    expect(reg_b.resolved_hash() != hash_a,
           "M5 hash reflects different secret values");

    // CLI overrides incl. negation flags.
    q4::OptionRegistry cli = q4::make_m5_server_options();
    const std::vector<std::string> args = {
        "--model", "/tmp/m5-cli.gguf", "--host", "127.0.0.1", "--port", "8081",
        "--max-seq-len", "8192", "--no-vision", "--no-sidecar",
        "--drafter", "none", "--kv-mode", "fp16", "--draft-tokens", "4",
        "--draft-p-min", "0.25", "--batch-prefill-max", "512",
        "--gpu-suffix-max", "1024", "--prefix-anchors", "4",
        "--anchor-stride", "2048", "--hot-pin-slots", "100",
        "--default-max-tokens", "2048", "--vram-cap-mib", "12288",
        "--vram-budget-mib", "8192", "--no-prefix-cache",
        "--allow-host", "a.local", "--allow-host", "b.local",
    };
    expect(cli.parse_cli_override(args, err), "M5 CLI override succeeds");
    expect(cli.get_string("m5_model") == "/tmp/m5-cli.gguf", "M5 CLI --model");
    expect(cli.get_string("host") == "127.0.0.1", "M5 CLI --host");
    expect(cli.get_int("port") == 8081, "M5 CLI --port");
    expect(cli.get_int("max_ctx") == 8192, "M5 CLI --max-seq-len alias");
    expect(!cli.get_bool("m5_vision"), "M5 CLI --no-vision");
    expect(!cli.get_bool("m5_sidecar") &&
               cli.source_detail("m5_sidecar") == "--no-sidecar",
           "M5 CLI --no-sidecar");
    expect(cli.get_string("m5_drafter") == "none", "M5 CLI --drafter none");
    expect(cli.get_string("m5_kv_mode") == "fp16", "M5 CLI --kv-mode");
    expect(cli.get_int("m5_draft_tokens") == 4, "M5 CLI --draft-tokens");
    expect(cli.get_int("m5_prefix_anchors") == 4, "M5 CLI --prefix-anchors");
    expect(cli.get_bool("m5_no_prefix_cache"), "M5 CLI --no-prefix-cache");
    expect(cli.get_int("vram_cap_mib") == 12288, "M5 CLI --vram-cap-mib");
    expect(cli.get_int("vram_budget_mib") == 8192, "M5 CLI --vram-budget-mib");
    expect(cli.get_string("allow_host") == "a.local,b.local",
           "M5 CLI repeatable allow-host");

    // Invalid CLI/env values rejected transactionally.
    q4::OptionRegistry bad = q4::make_m5_server_options();
    const std::string before = bad.resolved_json();
    const std::vector<std::vector<std::string>> bad_cli = {
        {"--kv-mode", "bogus"},
        {"--drafter", "dflash"},
        {"--draft-tokens", "8"},
        {"--draft-tokens", "0"},
        {"--draft-p-min", "2"},
        {"--port", "70000"},
        {"--max-ctx", "0"},
        {"--vram-cap-mib", "-1"},
        {"--unknown-flag"},
    };
    for (const auto& b : bad_cli) {
        expect(!bad.parse_cli_override(b, err), "M5 invalid CLI rejected");
        expect(bad.resolved_json() == before,
               "M5 invalid CLI rollback leaves registry unchanged");
    }
    q4::OptionRegistry bad_env = q4::make_m5_server_options();
    const std::string env_before = bad_env.resolved_json();
    std::map<std::string, std::string> bad_map = {{"M5_KV_MODE", "bogus"}};
    expect(!bad_env.parse_env(make_lookup(bad_map), err),
           "M5 invalid env kv_mode rejected");
    expect(bad_env.resolved_json() == env_before,
           "M5 invalid env rollback");
    expect(err.find("M5_KV_MODE") != std::string::npos,
           "M5 invalid env error names variable");
}

}  // namespace

int main(int argc, char** argv) {
    std::string citrus_bin;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--citrus" && i + 1 < argc) citrus_bin = argv[++i];
    }
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() /
        ("citrus_serve_test_" + std::to_string(static_cast<long long>(::getpid())));
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        std::fprintf(stderr, "failed to create temp dir: %s\n", ec.message().c_str());
        return 1;
    }
    test_detection(dir);
    test_parse_and_dispatch(dir, citrus_bin);
    test_m5_runtime_options();
    std::filesystem::remove_all(dir, ec);
    std::printf("citrus_serve_test: checks=%d failures=%d\n", g_checks, g_failures);
    if (g_failures == 0) {
        std::printf("CITRUS_SERVE_TEST: PASS\n");
        return 0;
    }
    std::printf("CITRUS_SERVE_TEST: FAIL\n");
    return 1;
}
