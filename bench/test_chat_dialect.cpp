// Host unit test for v1.2 Phase 2A serving seams:
//   * ChatDialect definitions, reasoning-effort validation, stop/capability metadata
//   * ITokenizer contract via Qwen4TokenizerAdapter on bench/tiktoken.model
//   * Generic BackendCapabilities / BackendStatsSnapshot (/stats experts + config_hash)
//   * RuntimeOptions resolution/redaction for migrated host/vision/format options
#include "common/runtime_options.h"
#include "mg/mg_backend.h"
#include "server/chat_dialect.h"
#include "server/http_server.h"
#include "server/tokenizer.h"
#include "server/tokenizer_contract.h"

#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <map>
#include <optional>
#include <string>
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

bool contains(const std::vector<std::string_view>& items, std::string_view value) {
    for (std::string_view item : items) {
        if (item == value) return true;
    }
    return false;
}

q4::OptionRegistry::EnvLookup make_lookup(const std::map<std::string, std::string>& env) {
    return [env](std::string_view name) -> std::optional<std::string> {
        auto it = env.find(std::string(name));
        if (it == env.end()) return std::nullopt;
        return it->second;
    };
}

void test_chat_dialects() {
    const ChatDialect& q4d = qwen4_chat_dialect();
    expect(q4d.family_id == "qwen4", "qwen4 family_id");
    expect(!q4d.display_name.empty(), "qwen4 display_name nonempty");
    expect(q4d.allowed_reasoning_efforts.size() == 4 &&
               contains(q4d.allowed_reasoning_efforts, "off") &&
               contains(q4d.allowed_reasoning_efforts, "low") &&
               contains(q4d.allowed_reasoning_efforts, "high") &&
               contains(q4d.allowed_reasoning_efforts, "xhigh"),
           "qwen4 allowed reasoning efforts");
    expect(q4d.default_reasoning_effort == "high", "qwen4 default effort high");
    expect(q4d.supports_enable_thinking, "qwen4 enable_thinking supported");
    expect(q4d.eos_token_ids.size() == 2 && q4d.is_eos_token_id(248044) &&
               q4d.is_eos_token_id(248046),
           "qwen4 EOS ids");
    expect(contains(q4d.eos_token_markers, "<|im_end|>"), "qwen4 EOS marker im_end");
    expect(contains(q4d.control_token_markers, "<|im_start|>"), "qwen4 control marker");
    expect(q4d.reasoning_open_marker == "<" "think" ">" &&
               q4d.reasoning_close_marker == "</" "think" ">",
           "qwen4 reasoning markers");
    expect(q4d.tool_call_open_marker == "<tool_call>" &&
               q4d.tool_call_close_marker == "</tool_call>" &&
               q4d.tool_call_function_marker == "<function=" &&
               q4d.tool_call_arguments_marker == "<parameter=",
           "qwen4 tool-call markers");
    expect(q4d.supports_vision && q4d.supports_prefix_anchors &&
               !q4d.supports_prompt_end_cache,
           "qwen4 capability flags");
    expect(q4d.stop_on_eos && q4d.supports_ignore_eos && q4d.supports_custom_stop_strings,
           "qwen4 stop policy");

    const ChatDialect& m5d = mistral5_chat_dialect();
    expect(m5d.family_id == "mistral5", "mistral5 family_id");
    expect(m5d.allowed_reasoning_efforts.size() == 3 &&
               contains(m5d.allowed_reasoning_efforts, "low") &&
               contains(m5d.allowed_reasoning_efforts, "high") &&
               contains(m5d.allowed_reasoning_efforts, "max"),
           "mistral5 allowed reasoning efforts");
    expect(m5d.default_reasoning_effort == "high", "mistral5 default effort high");
    expect(m5d.eos_token_ids.size() == 1 && m5d.is_eos_token_id(2), "mistral5 EOS id 2");
    expect(contains(m5d.eos_token_markers, "</s>"), "mistral5 EOS marker </s>");
    expect(contains(m5d.control_token_markers, "[INST]") &&
               contains(m5d.control_token_markers, "[MODEL_SETTINGS]"),
           "mistral5 control markers");
    expect(m5d.reasoning_open_marker == "[THINK]" &&
               m5d.reasoning_close_marker == "[/THINK]",
           "mistral5 reasoning markers");
    expect(m5d.tool_call_open_marker == "[TOOL_CALLS]" &&
               m5d.tool_call_arguments_marker == "[ARGS]",
           "mistral5 tool-call markers");
    expect(m5d.supports_vision && m5d.supports_prefix_anchors &&
               m5d.supports_prompt_end_cache,
           "mistral5 capability flags");

    const ChatDialect& mgd = muse_glimmer_chat_dialect();
    expect(mgd.family_id == "muse_glimmer", "muse_glimmer family_id");
    expect(mgd.allowed_reasoning_efforts.size() == 4 &&
               contains(mgd.allowed_reasoning_efforts, "low") &&
               contains(mgd.allowed_reasoning_efforts, "medium") &&
               contains(mgd.allowed_reasoning_efforts, "high") &&
               contains(mgd.allowed_reasoning_efforts, "xhigh"),
           "muse_glimmer allowed reasoning efforts");
    expect(mgd.default_reasoning_effort == "xhigh", "muse_glimmer default effort xhigh");
    expect(mgd.eos_token_ids.size() == 2 && mgd.is_eos_token_id(200001) &&
               mgd.is_eos_token_id(200008),
           "muse_glimmer EOS ids");
    expect(contains(mgd.eos_token_markers, "<|eot|>"), "muse_glimmer EOS marker eot");
    expect(contains(mgd.control_token_markers, "<|start|>") &&
               contains(mgd.control_token_markers, "<|message|>"),
           "muse_glimmer control markers");
    expect(mgd.reasoning_open_marker == "assistant to=self" &&
               mgd.reasoning_close_marker == "<|eom|>",
           "muse_glimmer reasoning markers");
    expect(mgd.tool_call_open_marker == "<atem:function_calls>" &&
               mgd.tool_call_close_marker == "</atem:function_calls>" &&
               mgd.tool_call_function_marker == "<atem:invoke" &&
               mgd.tool_call_arguments_marker == "<atem:parameter",
           "muse_glimmer tool-call markers");
    expect(mgd.supports_vision && !mgd.supports_prefix_anchors &&
               mgd.supports_prompt_end_cache,
           "muse_glimmer capability flags");

    // Strict reasoning-effort validation and defaults.
    std::string out, err;
    expect(q4d.validate_reasoning_effort("off", out, err) && out == "off" && err.empty(),
           "qwen4 validate off");
    expect(q4d.validate_reasoning_effort("xhigh", out, err) && out == "xhigh",
           "qwen4 validate xhigh");
    expect(q4d.validate_reasoning_effort("", out, err) && out == "high",
           "qwen4 empty effort selects default high");
    expect(!q4d.validate_reasoning_effort("medium", out, err) && !err.empty(),
           "qwen4 rejects medium");
    expect(err.find("off|low|high|xhigh") != std::string::npos,
           "qwen4 error lists allowed efforts");
    expect(m5d.validate_reasoning_effort("max", out, err) && out == "max",
           "mistral5 validate max");
    expect(!m5d.validate_reasoning_effort("xhigh", out, err), "mistral5 rejects xhigh");
    expect(!m5d.validate_reasoning_effort("medium", out, err), "mistral5 rejects medium");
    expect(mgd.validate_reasoning_effort("medium", out, err) && out == "medium",
           "muse_glimmer validate medium");
    expect(!mgd.validate_reasoning_effort("off", out, err), "muse_glimmer rejects off");

    // Family lookup.
    expect(chat_dialect_by_family("qwen4") == &q4d, "lookup qwen4");
    expect(chat_dialect_by_family("mistral5") == &m5d, "lookup mistral5");
    expect(chat_dialect_by_family("muse_glimmer") == &mgd, "lookup muse_glimmer");
    expect(chat_dialect_by_family("unknown") == nullptr, "lookup unknown -> nullptr");
}

void test_tokenizer_adapter(const std::string& tiktoken_path) {
    Tokenizer tok;
    std::string err;
    const bool loaded = tok.load_tiktoken_model(tiktoken_path, err);
    expect(loaded, "load bench/tiktoken.model");
    if (!loaded) {
        std::printf("  tokenizer load error: %s\n", err.c_str());
        return;
    }

    Qwen4TokenizerAdapter adapter(tok);
    const ITokenizer& it = adapter;
    expect(it.name() == "qwen4", "adapter name");
    expect(it.vocab_size() == tok.vocab_size() && it.vocab_size() > 0,
           "adapter vocab_size matches tokenizer");
    expect(it.eos_token_id() == 248044, "adapter eos_token_id");
    expect(it.is_stop_token(248044) && it.is_stop_token(248046),
           "adapter stop tokens endoftext/im_end");
    expect(!it.is_stop_token(100), "adapter non-stop token");

    const std::string sample = "Hello, CitrusMaxima! café \xF0\x9F\x9A\x80";
    const std::vector<int32_t> ids = it.encode(sample, false);
    expect(!ids.empty(), "adapter encode nonempty");
    bool all_nonneg = true;
    for (int32_t id : ids) {
        if (id < 0 || id >= it.vocab_size()) all_nonneg = false;
    }
    expect(all_nonneg, "adapter encode ids in range");
    expect(it.decode(ids, false) == sample, "adapter encode/decode round-trip");
    expect(it.decode(ids, true) == sample, "adapter skip_special keeps normal text");
    expect(it.decode_piece(ids[0]) == tok.token_text(ids[0]),
           "adapter decode_piece matches token_text");

    // Special token parsing only when add_special=true; skip_special omits it.
    const std::vector<int32_t> plain = it.encode("<|im_end|>", false);
    expect(plain.size() > 1, "adapter add_special=false treats marker as text");
    const std::vector<int32_t> special = it.encode("<|im_end|>", true);
    expect(special.size() == 1 && special[0] == 248046,
           "adapter add_special=true recognizes special marker");
    expect(it.decode(special, false) == "<|im_end|>", "adapter decode raw special");
    expect(it.decode(special, true).empty(), "adapter skip_special omits special");
    expect(it.decode_piece(248046) == "<|im_end|>", "adapter decode_piece special");
}

class TestBackend final : public IGenerationBackend {
public:
    BackendCapabilities caps;
    BackendStatsSnapshot snap;

    bool is_ready(std::string* = nullptr) const override { return true; }
    std::string model_name() const override { return "test-model"; }
    int max_seq_len() const override { return 4096; }
    int vocab_size() const override { return 248320; }
    std::string drafter_label() const override { return caps.drafter_label; }
    BackendCapabilities capabilities() const override { return caps; }
    BackendStatsSnapshot stats_snapshot() const override { return snap; }
    bool generate(const GenRequest&, const GenCallbacks&, GenerationMetrics&,
                  std::string&) override {
        return true;
    }
};

class BareBackend final : public IGenerationBackend {
public:
    bool is_ready(std::string* = nullptr) const override { return true; }
    std::string model_name() const override { return "bare"; }
    int max_seq_len() const override { return 1024; }
    int vocab_size() const override { return 100; }
    bool generate(const GenRequest&, const GenCallbacks&, GenerationMetrics&,
                  std::string&) override {
        return true;
    }
};

void test_backend_stats_and_caps(Tokenizer& tok) {
    // Default base backend must not assume 256 experts.
    BareBackend bare;
    expect(bare.total_experts() == 0, "default total_experts is 0 not 256");
    expect(bare.hot_experts() == 0, "default hot_experts is 0");
    const BackendStatsSnapshot bare_snap = bare.stats_snapshot();
    expect(bare_snap.hot_experts == 0 && bare_snap.total_experts == 0,
           "default stats snapshot has 0 experts");
    expect(&bare.chat_dialect() == &qwen4_chat_dialect(),
           "default backend chat_dialect is qwen4");

    PrefixAnchorOptions anchor_opts;
    anchor_opts.max_anchors = 0;
    PrefixAnchorCache anchors(anchor_opts);
    CitrusServerOptions sopts;
    sopts.enable_system_stats = false;
    sopts.default_reasoning_effort.clear();  // exercises dialect default

    // MoE backend (Qwen4-style): 100% compatible /stats experts.
    TestBackend moe;
    moe.caps.family_id = "qwen4";
    moe.caps.is_moe = true;
    moe.caps.supports_prefix_cache = true;
    moe.caps.supports_session_snapshots = false;
    moe.caps.supports_vision = true;
    moe.caps.drafter_label = "Tree-DFlash2";
    moe.caps.config_hash = "0123456789abcdef";
    moe.snap.is_moe = true;
    moe.snap.hot_experts = 200;
    moe.snap.total_experts = 256;
    {
        CitrusServer server(moe, tok, anchors, sopts);
        const Json st = server.stats_json();
        expect(st.get_string("engine") == "qwen4", "moe stats engine qwen4");
        expect(st.get_string("config_hash") == "0123456789abcdef",
               "moe stats config_hash from capabilities");
        const Json* experts = st.find("experts");
        expect(experts && experts->get_int("hot") == 200 &&
                   experts->get_int("total") == 256,
               "moe stats experts 200/256");
        expect(experts && experts->get_bool("is_moe"),
               "moe stats experts.is_moe true");
        const Json* caps = st.find("capabilities");
        expect(caps && caps->get_string("family_id") == "qwen4" &&
                   caps->get_bool("is_moe") &&
                   caps->get_bool("supports_prefix_cache") &&
                   caps->get_bool("supports_vision"),
               "moe stats capabilities object");
        const Json* drafter = st.find("drafter");
        expect(drafter && drafter->get_string("label") == "Tree-DFlash2",
               "moe stats drafter from capabilities");
    }

    // Dense backend (Muse Glimmer-style): no misleading 256 experts.
    TestBackend dense;
    dense.caps.family_id = "muse_glimmer";
    dense.caps.is_moe = false;
    dense.caps.supports_prefix_cache = false;
    dense.caps.supports_session_snapshots = false;
    dense.caps.supports_vision = true;
    dense.caps.drafter_label = "DFlash2 + suffix";
    dense.caps.config_hash = "fedcba9876543210";
    dense.snap.is_moe = false;
    // Even stale/legacy nonzero expert overrides must be gated out for dense.
    dense.snap.hot_experts = 999;
    dense.snap.total_experts = 256;
    {
        CitrusServer server(dense, tok, anchors, sopts);
        const Json st = server.stats_json();
        expect(st.get_string("engine") == "muse_glimmer", "dense stats engine family");
        expect(st.get_string("config_hash") == "fedcba9876543210",
               "dense stats config_hash");
        const Json* experts = st.find("experts");
        expect(experts && experts->get_int("hot") == 0 &&
                   experts->get_int("total") == 0,
               "dense stats experts 0/0");
        expect(experts && !experts->get_bool("is_moe"),
               "dense stats experts.is_moe false");
        const Json* caps = st.find("capabilities");
        expect(caps && caps->get_string("family_id") == "muse_glimmer" &&
                   !caps->get_bool("is_moe") && caps->get_bool("supports_vision"),
               "dense stats capabilities object");
        const Json* drafter = st.find("drafter");
        expect(drafter && drafter->get_string("label") == "DFlash2 + suffix",
               "dense stats drafter");
    }

    // Server-level config_hash fallback when backend capability hash is empty.
    TestBackend fallback;
    fallback.caps.config_hash.clear();
    fallback.snap.hot_experts = 128;
    fallback.snap.total_experts = 256;
    CitrusServerOptions hash_opts = sopts;
    hash_opts.config_hash = "aaaaaaaaaaaaaaaa";
    {
        CitrusServer server(fallback, tok, anchors, hash_opts);
        const Json st = server.stats_json();
        expect(st.get_string("config_hash") == "aaaaaaaaaaaaaaaa",
               "stats falls back to server config_hash");
    }
}

void test_mg_runtime_options() {
    static_assert(std::is_base_of_v<q4::server::ITokenizer, mg::MgTokenizerAdapter>,
                  "MgTokenizerAdapter implements ITokenizer");
    q4::OptionRegistry reg = q4::make_mg_server_options();
    const char* names[] = {
        "mg_model", "mg_dflash_model", "mg_mmproj", "mg_dflash", "mg_suffix",
        "mg_vision", "mg_kv_mode", "mg_prefill", "mg_prefill_s8_coarse",
        "mg_prefill_fp16", "mg_s8_group", "mg_s8_magic", "mg_adaptive_t",
        "mg_default_max_tokens", "mg_reasoning_effort", "mg_cutoff_date",
        "mg_current_date", "mg_graphs", "mg_verbose", "mg_no_module_warmup",
    };
    for (const char* n : names) {
        expect(reg.has_option(n), (std::string("MG option registered: ") + n).c_str());
    }
    expect(reg.get_int("port") == 8090, "MG default port 8090");
    expect(reg.get_int("max_ctx") == 65536, "MG default max_ctx 65536");
    expect(reg.get_string("mg_kv_mode") == "k8v4rot", "MG default kv_mode");
    expect(reg.get_string("mg_reasoning_effort") == "xhigh", "MG default effort xhigh");
    const q4::OptionSpec* model_spec = reg.find_option("mg_model");
    expect(model_spec && model_spec->scope == q4::OptionScope::Mg &&
               model_spec->env_var == "MG_MODEL" && model_spec->cli_flag == "--model",
           "mg_model spec metadata");
    const q4::OptionSpec* api_spec = reg.find_option("api_key");
    expect(api_spec && api_spec->secret && api_spec->env_var == "CITRUS_API_KEY",
           "MG api_key secret spec");
    expect(api_spec && std::find(api_spec->env_aliases.begin(), api_spec->env_aliases.end(),
                                 "MG_API_KEY") != api_spec->env_aliases.end(),
           "MG_API_KEY alias registered");

    std::map<std::string, std::string> env = {
        {"MG_MODEL", "/tmp/mg.gguf"},
        {"MG_API_KEY", "mg-secret-token"},
        {"MG_MAX_CTX", "32768"},
        {"MG_KV_MODE", "fp16"},
        {"MG_ADAPTIVE_T", "off"},
        {"MG_DEFAULT_MAX_TOKENS", "1234"},
        {"MG_PREFILL", "fp16"},
    };
    auto lookup = [&](std::string_view name) -> std::optional<std::string> {
        auto it = env.find(std::string(name));
        if (it == env.end()) return std::nullopt;
        return it->second;
    };
    std::string err;
    expect(reg.parse_env(lookup, err), "MG env parse succeeds");
    expect(reg.get_string("mg_model") == "/tmp/mg.gguf", "MG_MODEL env");
    expect(reg.get_string("api_key") == "mg-secret-token", "MG_API_KEY env");
    expect(reg.get_int("max_ctx") == 32768, "MG_MAX_CTX alias");
    expect(reg.get_string("mg_kv_mode") == "fp16", "MG_KV_MODE env");
    expect(reg.get_bool("mg_adaptive_t") == false, "MG_ADAPTIVE_T env");
    expect(reg.get_int("mg_default_max_tokens") == 1234, "MG_DEFAULT_MAX_TOKENS env");
    expect(reg.get_string("mg_prefill") == "fp16", "MG_PREFILL env");
    expect(reg.resolved_json().find("mg-secret-token") == std::string::npos,
           "MG resolved JSON redacts API key");
    expect(!reg.parse_cli_override(
               std::vector<std::string>{"--model", "/tmp/mg2.gguf", "--kv-mode", "bogus"},
               err),
           "MG CLI rejects invalid kv-mode");
    // Reset and test a valid CLI override set.
    q4::OptionRegistry reg2 = q4::make_mg_server_options();
    expect(reg2.parse_cli_override(
               std::vector<std::string>{"--model", "/tmp/mg2.gguf", "--port", "8091",
                                        "--no-vision", "--no-graphs", "--no-suffix",
                                        "--no-adaptive-t", "--reasoning-effort", "medium"},
               err),
           "MG CLI override succeeds");
    expect(reg2.get_string("mg_model") == "/tmp/mg2.gguf", "MG CLI --model");
    expect(reg2.get_int("port") == 8091, "MG CLI --port");
    expect(reg2.get_bool("mg_vision") == false, "MG CLI --no-vision");
    expect(reg2.get_bool("mg_graphs") == false, "MG CLI --no-graphs");
    expect(reg2.get_bool("mg_suffix") == false &&
               reg2.source_detail("mg_suffix") == "--no-suffix",
           "MG CLI --no-suffix");
    expect(reg2.get_bool("mg_adaptive_t") == false, "MG CLI --no-adaptive-t");
    expect(reg2.get_string("mg_reasoning_effort") == "medium", "MG CLI effort medium");
}

void test_runtime_options() {
    q4::OptionRegistry reg = q4::make_core_server_options();
    const char* names[] = {
        "model_dir",         "tokenizer_path", "ple_ngram_prefetch", "vision_dbg",
        "vision_tc",         "vision_wtc_old", "vision_prof",        "vision_dump_out",
        "m5_gguf_anon_huge", "m5_hugepage", "m5_sidecar_anon_huge",
    };
    for (const char* name : names) {
        expect(reg.has_option(name), (std::string("host option registered: ") + name).c_str());
    }
    const q4::OptionSpec* model_spec = reg.find_option("model_dir");
    expect(model_spec && model_spec->type == q4::OptionType::String &&
               model_spec->scope == q4::OptionScope::Qwen4 &&
               model_spec->stability == q4::Stability::User,
           "model_dir spec metadata");
    const q4::OptionSpec* prefetch_spec = reg.find_option("ple_ngram_prefetch");
    expect(prefetch_spec && prefetch_spec->type == q4::OptionType::String &&
               prefetch_spec->choices.size() == 4 &&
               prefetch_spec->stability == q4::Stability::Tuning,
           "ple_ngram_prefetch spec metadata");
    const q4::OptionSpec* vision_spec = reg.find_option("vision_tc");
    expect(vision_spec && vision_spec->type == q4::OptionType::Bool &&
               vision_spec->env_var == "Q4_VISION_TC" &&
               vision_spec->stability == q4::Stability::Tuning,
           "vision_tc spec metadata");
    const q4::OptionSpec* debug_spec = reg.find_option("vision_dbg");
    expect(debug_spec && debug_spec->stability == q4::Stability::Debug,
           "vision_dbg debug stability");
    const q4::OptionSpec* huge_spec = reg.find_option("m5_hugepage");
    expect(huge_spec && huge_spec->scope == q4::OptionScope::M5 &&
               huge_spec->type == q4::OptionType::Bool,
           "m5_hugepage spec metadata");
    expect(reg.get_string("model_dir") == "models/qwen4-exl3-4.17bpw",
           "model_dir default");
    expect(reg.get_string("ple_ngram_prefetch") == "read", "ple_ngram_prefetch default");
    expect(reg.get_bool("vision_tc") == true, "vision_tc default true");
    expect(reg.get_bool("vision_prof") == false, "vision_prof default false");
    expect(reg.get_bool("m5_hugepage") == true, "m5_hugepage default true");
    expect(reg.get_bool("m5_gguf_anon_huge") == false, "m5_gguf_anon_huge default false");
    expect(reg.get_bool("m5_sidecar_anon_huge") == false,
           "m5_sidecar_anon_huge default false");

    std::map<std::string, std::string> env = {
        {"Q4_MODEL_DIR", "/tmp/qwen-model"},
        {"Q4_TIKTOKEN_MODEL", "/tmp/tiktoken.model"},
        {"Q4_PLE_PREFETCH", "willneed"},
        {"Q4_VISION_DBG", "true"},
        {"Q4_VISION_TC", "0"},
        {"Q4_VISION_WTC_OLD", "1"},
        {"Q4_VISION_PROF", "on"},
        {"Q4_VISION_DUMP_OUT", "/tmp/vision_dump.bin"},
        {"M5_GGUF_ANON_HUGE", "yes"},
        {"M5_HUGEPAGE", "off"},
        {"M5_SIDECAR_ANON_HUGE", "1"},
        {"Q4_API_KEY", "super-secret-token"},
    };
    std::string err;
    expect(reg.parse_env(make_lookup(env), err), "host env parse succeeds");
    expect(reg.get_string("model_dir") == "/tmp/qwen-model", "model_dir env");
    expect(reg.get_string("tokenizer_path") == "/tmp/tiktoken.model", "tokenizer env");
    expect(reg.get_string("ple_ngram_prefetch") == "willneed", "ple prefetch env");
    expect(reg.get_bool("vision_dbg") == true, "vision_dbg env");
    expect(reg.get_bool("vision_tc") == false, "vision_tc env false");
    expect(reg.get_bool("vision_wtc_old") == true, "vision_wtc_old env");
    expect(reg.get_bool("vision_prof") == true, "vision_prof env");
    expect(reg.get_string("vision_dump_out") == "/tmp/vision_dump.bin", "vision_dump_out env");
    expect(reg.get_bool("m5_gguf_anon_huge") == true, "m5_gguf_anon_huge env");
    expect(reg.get_bool("m5_hugepage") == false, "m5_hugepage env false");
    expect(reg.get_bool("m5_sidecar_anon_huge") == true,
           "m5_sidecar_anon_huge env true");
    expect(reg.source("model_dir") == q4::OptionSource::Env, "model_dir source env");
    expect(reg.source_detail("tokenizer_path") == "Q4_TIKTOKEN_MODEL",
           "tokenizer source detail primary env");

    // Legacy alias Q4_TOKENIZER used when primary Q4_TIKTOKEN_MODEL is unset.
    q4::OptionRegistry alias_reg = q4::make_core_server_options();
    std::map<std::string, std::string> alias_env = {{"Q4_TOKENIZER", "/tmp/legacy.tok"}};
    expect(alias_reg.parse_env(make_lookup(alias_env), err), "legacy tokenizer alias parses");
    expect(alias_reg.get_string("tokenizer_path") == "/tmp/legacy.tok",
           "Q4_TOKENIZER alias resolves");
    expect(alias_reg.source_detail("tokenizer_path") == "Q4_TOKENIZER",
           "tokenizer alias source detail");

    // Secret redaction + deterministic hash.
    const std::string json = reg.resolved_json();
    expect(json.find("\"api_key\":\"<redacted>\"") != std::string::npos,
           "api_key redacted in host options JSON");
    expect(json.find("super-secret-token") == std::string::npos,
           "secret value absent from host options JSON");
    expect(json.find("\"vision_tc\":false") != std::string::npos,
           "host options JSON contains typed bool");
    expect(reg.is_secret("api_key"), "api_key secret marker");
    const std::string hash_a = reg.resolved_hash();
    expect(hash_a.size() == 16, "host options hash length 16");
    q4::OptionRegistry reg_b = q4::make_core_server_options();
    env["Q4_API_KEY"] = "different-secret-token";
    expect(reg_b.parse_env(make_lookup(env), err), "host env parse B succeeds");
    expect(reg_b.resolved_json() == json, "redacted JSON identical for different secrets");
    expect(reg_b.resolved_hash() != hash_a, "hash reflects different secret");

    // Strict env validation: invalid choice rolls back transactionally.
    q4::OptionRegistry bad = q4::make_core_server_options();
    const std::string before = bad.resolved_json();
    std::map<std::string, std::string> bad_env = {{"Q4_PLE_PREFETCH", "bogus"}};
    expect(!bad.parse_env(make_lookup(bad_env), err), "invalid prefetch choice rejected");
    expect(err.find("expected one of") != std::string::npos,
           "invalid prefetch error message");
    expect(bad.resolved_json() == before, "invalid host env rollback");

    // Registry-backed helpers read the live environment and honor fallbacks.
    struct SavedEnv {
        const char* name;
        std::optional<std::string> value;
    };
    const char* live_names[] = {
        "Q4_VISION_TC",   "Q4_VISION_DBG", "Q4_VISION_PROF",
        "Q4_VISION_WTC_OLD", "M5_HUGEPAGE", "Q4_PLE_PREFETCH",
        "Q4_TIKTOKEN_MODEL", "Q4_TOKENIZER", "Q4_VISION_DUMP_OUT",
    };
    std::vector<SavedEnv> saved;
    for (const char* name : live_names) {
        const char* v = std::getenv(name);
        saved.push_back({name, v ? std::optional<std::string>(v) : std::nullopt});
        unsetenv(name);
    }
    auto restore_env = [&]() {
        for (const auto& s : saved) {
            if (s.value) setenv(s.name, s.value->c_str(), 1);
            else unsetenv(s.name);
        }
    };

    expect(q4::get_env_bool("vision_tc", true) == true,
           "get_env_bool unset uses fallback");
    setenv("Q4_VISION_TC", "0", 1);
    expect(q4::get_env_bool("vision_tc", true) == false, "get_env_bool parses false");
    setenv("Q4_VISION_DBG", "true", 1);
    expect(q4::get_env_bool("vision_dbg", false) == true, "get_env_bool parses true");
    setenv("Q4_VISION_PROF", "false", 1);
    expect(q4::get_env_bool("vision_prof", true) == false, "get_env_bool parses false literal");
    setenv("M5_HUGEPAGE", "off", 1);
    expect(q4::get_env_bool("m5_hugepage", true) == false, "get_env_bool parses off");
    setenv("Q4_PLE_PREFETCH", "invalid", 1);
    expect(q4::get_env_string("ple_ngram_prefetch", "read") == "read",
           "get_env_string invalid choice falls back");
    setenv("Q4_PLE_PREFETCH", "willneed", 1);
    expect(q4::get_env_string("ple_ngram_prefetch", "read") == "willneed",
           "get_env_string parses valid choice");
    setenv("Q4_VISION_DUMP_OUT", "/tmp/a.bin", 1);
    expect(q4::get_env_string("vision_dump_out") == "/tmp/a.bin",
           "get_env_string parses path");
    setenv("Q4_TOKENIZER", "/tmp/alias.tok", 1);
    expect(q4::get_env_string("tokenizer_path") == "/tmp/alias.tok",
           "get_env_string honors legacy alias");
    expect(q4::get_env_int("port", 8088) == 8088,
           "get_env_int unset uses fallback");
    restore_env();
}

}  // namespace

int main(int argc, char** argv) {
    std::string tiktoken_path = "bench/tiktoken.model";
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--tiktoken" && i + 1 < argc) {
            tiktoken_path = argv[++i];
        }
    }
    test_chat_dialects();
    test_tokenizer_adapter(tiktoken_path);
    Tokenizer tok;
    std::string err;
    const bool loaded = tok.load_tiktoken_model(tiktoken_path, err);
    expect(loaded, "load tokenizer for backend stats tests");
    if (loaded) test_backend_stats_and_caps(tok);
    test_runtime_options();
    test_mg_runtime_options();
    std::printf("chat_dialect_test: checks=%d failures=%d\n", g_checks, g_failures);
    if (g_failures == 0) {
        std::printf("CHAT_DIALECT_TEST: PASS\n");
        return 0;
    }
    std::printf("CHAT_DIALECT_TEST: FAIL\n");
    return 1;
}
