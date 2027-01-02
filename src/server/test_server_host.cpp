// Standalone host unit test for src/server/.
// Build:
//   g++ -std=c++20 -O2 -Wall -Wextra -pthread -Isrc
//     src/server/test_server_host.cpp src/server/tokenizer.cpp
//     src/server/prefix_anchor_cache.cpp src/server/http_server.cpp
//     -o /tmp/test_server_host
// Run from the repository root (or pass --tiktoken <path>).

#include "common/http_security.h"
#include "server/http_server.h"
#include "server/json_util.h"
#include "server/prefix_anchor_cache.h"
#include "server/sha256.h"
#include "server/tokenizer.h"
#include "vision/image_io.h"

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <netinet/in.h>
#include <poll.h>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace q4::server;

namespace {

int g_failures = 0;

void check_impl(bool ok, const char* expr, int line) {
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
    }
}
#define CHECK(cond) check_impl((cond), #cond, __LINE__)

void section(const char* name) { std::printf("[section] %s\n", name); }

std::string tag_think_open() { return std::string("\x3cthink\x3e"); }
std::string tag_think_close() { return std::string("\x3c/think\x3e"); }
std::string tag_tool_open() { return std::string("\x3ctool_call\x3e"); }
std::string tag_tool_close() { return std::string("\x3c/tool_call\x3e"); }

std::string vec_str(const std::vector<uint32_t>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) s += ",";
        s += std::to_string(v[i]);
    }
    s += "]";
    return s;
}

void check_vec_eq_impl(const std::vector<uint32_t>& got, const std::vector<uint32_t>& want,
                       const char* what, int line) {
    bool ok = got == want;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL line %d: %s\n  got  %s\n  want %s\n", line, what,
                     vec_str(got).c_str(), vec_str(want).c_str());
    }
}
#define CHECK_VEC(got, want) check_vec_eq_impl((got), (want), #got, __LINE__)

bool file_ok(const std::string& p) {
    std::ifstream f(p);
    return f.good();
}

std::string lower_ascii(std::string s) {
    for (auto& c : s) {
        if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    }
    return s;
}

// Checks that `s` is valid UTF-8 with no U+FFFD replacement chars.
bool valid_utf8_no_replacement(const std::string& s) {
    if (s.find("\xEF\xBF\xBD") != std::string::npos) return false;
    size_t i = 0;
    while (i < s.size()) {
        unsigned char b = static_cast<unsigned char>(s[i]);
        size_t need;
        if (b < 0x80) need = 1;
        else if ((b & 0xE0) == 0xC0) need = 2;
        else if ((b & 0xF0) == 0xE0) need = 3;
        else if ((b & 0xF8) == 0xF0) need = 4;
        else return false;
        if (i + need > s.size()) return false;
        for (size_t k = 1; k < need; ++k) {
            if ((static_cast<unsigned char>(s[i + k]) & 0xC0) != 0x80) return false;
        }
        i += need;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Mock prefix state backend
// ---------------------------------------------------------------------------
class MockPrefixState : public IPrefixStateBackend {
public:
    explicit MockPrefixState(size_t bytes) : bytes_(bytes) {}
    size_t required_state_bytes() const override { return bytes_; }
    bool snapshot_state(void* dst, size_t bytes, const PrefixStateMeta& meta,
                        std::string& err) override {
        if (fail_snapshot) {
            err = "mock snapshot failure";
            return false;
        }
        ++snapshot_calls;
        last_snapshot_prefix = meta.prefix_tokens;
        uint8_t* p = static_cast<uint8_t*>(dst);
        const size_t n = std::min(bytes, bytes_);
        for (size_t i = 0; i < n; ++i) {
            p[i] = uint8_t((meta.prefix_tokens * 131u + i * 17u + 5u) & 0xffu);
        }
        err.clear();
        return true;
    }
    bool restore_state(const void* src, size_t bytes, const PrefixStateMeta& meta,
                       std::string& err) override {
        ++restore_calls;
        if (fail_restore) {
            err = "mock restore failure";
            return false;
        }
        last_restore_prefix = meta.prefix_tokens;
        const uint8_t* p = static_cast<const uint8_t*>(src);
        const size_t n = std::min(bytes, bytes_);
        last_restored_bytes.assign(reinterpret_cast<const char*>(src), n);
        for (size_t i = 0; i < n; ++i) {
            const uint8_t expect = uint8_t((meta.prefix_tokens * 131u + i * 17u + 5u) & 0xffu);
            if (p[i] != expect) {
                err = "mock bit-exact restore mismatch";
                return false;
            }
        }
        err.clear();
        return true;
    }

    size_t bytes_;
    int snapshot_calls = 0;
    int restore_calls = 0;
    uint64_t last_snapshot_prefix = 0;
    uint64_t last_restore_prefix = 0;
    std::string last_restored_bytes;
    bool fail_snapshot = false;
    bool fail_restore = false;
};

// ---------------------------------------------------------------------------
// Mock generation backend
// ---------------------------------------------------------------------------
class MockBackend : public IGenerationBackend {
public:
    bool is_ready(std::string* = nullptr) const override { return true; }
    std::string model_name() const override { return "qwen4-35b-a3b"; }
    int max_seq_len() const override { return 8192; }
    int vocab_size() const override { return 248320; }
    int hot_experts() const override { return 256; }
    int total_experts() const override { return 256; }
    std::string drafter_label() const override { return "Tree-DFlash2"; }
    IPrefixStateBackend* prefix_state() override { return prefix_state_; }
    int prefix_anchor_alignment() const override { return anchor_align; }

    bool generate(const GenRequest& req, const GenCallbacks& cb, GenerationMetrics& out,
                  std::string& err) override {
        last_prompt = req.prompt_tokens;
        last_resume_prefix_len = req.resume_prefix_len;
        last_capture_positions = req.capture_positions;
        last_temperature = req.temperature;
        last_top_p = req.top_p;
        last_top_k = req.top_k;
        last_presence_penalty = req.presence_penalty;
        last_frequency_penalty = req.frequency_penalty;
        last_repetition_penalty = req.repetition_penalty;
        last_seed = req.seed;
        seed_history.push_back(req.seed);
        ++generate_calls;
        for (size_t pos : req.capture_positions) {
            if (cb.on_anchor_checkpoint && !cb.on_anchor_checkpoint(pos)) {
                err = "anchor checkpoint aborted";
                return false;
            }
        }
        out.prompt_tokens = int(req.prompt_tokens.size());
        out.prefill_s = 0.01;
        out.prefill_tok_s = 1000.0;
        out.ttft_s = 0.01;
        out.spec_active = spec_active;
        out.spec_accept_rate = spec_accept_rate;
        std::vector<uint32_t> script = next_tokens;
        if (!queued_tokens.empty()) {
            script = std::move(queued_tokens.front());
            queued_tokens.erase(queued_tokens.begin());
        }
        int delivered = 0;
        bool stopped = false;
        for (uint32_t t : script) {
            if (cb.on_token) {
                const bool keep = cb.on_token(t, delivered);
                ++delivered;
                if (!keep) {
                    stopped = true;
                    break;
                }
            } else {
                ++delivered;
            }
        }
        out.gen_tokens = delivered;
        out.stopped_on_eos = stopped;
        out.hit_max_tokens = !stopped && delivered >= req.max_tokens;
        out.decode_s = 0.02;
        out.decode_tok_s = 100.0;
        out.decode_ms_per_tok = 10.0;
        if (fail_generate) {
            err = fail_error;
            return false;
        }
        err.clear();
        return true;
    }
    bool prepare_multimodal(const GenRequest& req, MultimodalPrep& out,
                            std::string& err) override {
        if (!resolve_image_refs) return IGenerationBackend::prepare_multimodal(req, out, err);
        out = MultimodalPrep{};
        out.expanded_tokens = req.prompt_tokens;
        out.prefix_key = req.prompt_tokens;
        for (const auto& ref : req.image_refs) {
            std::vector<uint8_t> raw;
            std::string rerr;
            if (!q4::vision::resolve_image_ref_bytes(ref, raw, rerr, image_root)) {
                err = "vision encode: " + rerr;
                return false;
            }
        }
        err.clear();
        return true;
    }
    bool is_client_error(const std::string&) const override { return fail_client_error; }

    IPrefixStateBackend* prefix_state_ = nullptr;
    bool resolve_image_refs = false;
    std::string image_root;
    std::vector<uint32_t> next_tokens;
    std::vector<std::vector<uint32_t>> queued_tokens;
    std::vector<int64_t> seed_history;
    std::vector<uint32_t> last_prompt;
    size_t last_resume_prefix_len = 0;
    std::vector<size_t> last_capture_positions;
    double last_temperature = -999.0;
    double last_top_p = -999.0;
    int last_top_k = -999;
    double last_presence_penalty = -999.0;
    double last_frequency_penalty = -999.0;
    double last_repetition_penalty = -999.0;
    int64_t last_seed = -999;
    int generate_calls = 0;
    int anchor_align = 1;
    bool spec_active = false;
    double spec_accept_rate = 0.0;
    bool fail_generate = false;
    bool fail_client_error = false;
    std::string fail_error = "mock generate failure";
};

// ---------------------------------------------------------------------------
// Mock Muse Glimmer 1.5 dense backend (M8 telemetry, dialect, vision policy)
// ---------------------------------------------------------------------------
class MockMGBackend : public IGenerationBackend {
public:
    bool is_ready(std::string* = nullptr) const override { return true; }
    std::string model_name() const override { return "Muse-Glimmer-1.5-30B"; }
    int max_seq_len() const override { return 65536; }
    int vocab_size() const override { return 248320; }
    std::string drafter_label() const override { return "dflash2+suffix"; }
    std::string engine_label() const override { return "mg"; }
    std::string server_version() const override { return "0.1.0-m8"; }
    const ChatDialect& chat_dialect() const override {
        return muse_glimmer_chat_dialect();
    }
    BackendCapabilities capabilities() const override {
        BackendCapabilities caps;
        caps.family_id = "muse_glimmer";
        caps.is_moe = false;
        caps.supports_prefix_cache = false;
        caps.supports_session_snapshots = false;
        caps.supports_vision = true;
        caps.drafter_label = "dflash2+suffix";
        caps.config_hash = "mgmockhash1234567";
        caps.server_version = "0.1.0-m8";
        return caps;
    }
    BackendStatsSnapshot stats_snapshot() const override {
        BackendStatsSnapshot snap;
        snap.is_moe = false;
        snap.hot_experts = 0;
        snap.total_experts = 0;
        snap.prompt_ends_used = generate_calls > 0 ? 1 : 0;
        snap.prompt_ends_max = 1;
        snap.prefix_hits = prefix_hits;
        snap.prefix_misses = prefix_misses;
        return snap;
    }

    bool prepare_multimodal(const GenRequest& req, MultimodalPrep& out,
                            std::string& err) override {
        if (vision_disabled) {
            err = "image input requires --mmproj <path> (dynamic vision disabled on this server)";
            return false;
        }
        if (!resolve_image_refs) return IGenerationBackend::prepare_multimodal(req, out, err);
        out = MultimodalPrep{};
        out.expanded_tokens = req.prompt_tokens;
        out.prefix_key = req.prompt_tokens;
        for (const auto& ref : req.image_refs) {
            std::vector<uint8_t> raw;
            std::string rerr;
            if (!q4::vision::resolve_image_ref_bytes(ref, raw, rerr, image_root)) {
                err = "vision encode: " + rerr;
                return false;
            }
        }
        err.clear();
        return true;
    }
    bool requires_auth(std::string_view path) const override {
        const bool public_path =
            path == "/health" || path == "/stats" || path == "/v1/stats" ||
            path == "/metrics" || path == "/v1/models";
        return !public_path;
    }
    bool auth_error_counts() const override { return true; }
    std::string auth_error_message() const override {
        return "invalid or missing Authorization: Bearer API key";
    }
    bool is_client_error(const std::string& err) const override {
        return fail_client_error || err.rfind("vision encode:", 0) == 0 ||
               err.rfind("image input requires", 0) == 0;
    }
    std::string client_error_type(const std::string& err) const override {
        if (err.rfind("image input requires", 0) == 0) return "unsupported_content";
        return "invalid_request_error";
    }

    bool generate(const GenRequest& req, const GenCallbacks& cb, GenerationMetrics& out,
                  std::string& err) override {
        ++generate_calls;
        last_temperature = req.temperature;
        last_top_p = req.top_p;
        last_top_k = req.top_k;
        out.prompt_tokens = int(req.prompt_tokens.size());
        out.prefill_s = 0.05;
        out.prefill_tok_s = 420.0;
        out.effective_prefill_tok_s = 630.0;
        out.ttft_s = 0.05;
        const int cached = std::min<int>(4, int(req.prompt_tokens.size()));
        out.cached_tokens = cached;
        out.prefix_hit_tokens = cached;
        out.prefix_hit = cached > 0;
        out.prefix_hit_pct = req.prompt_tokens.empty()
                                 ? 0.0
                                 : 100.0 * double(cached) /
                                       double(req.prompt_tokens.size());
        out.prefill_mode = "partial_swa";
        out.spec_active = true;
        out.spec_accept_rate = 0.75;
        out.spec_rounds = 2;
        out.spec_proposed = 30;
        out.spec_accepted = 22;
        out.spec_verify_tokens = 16;
        out.spec_mean_accepted_len = 12.0;
        out.spec_draft_ms = 6.0;
        out.spec_verify_ms = 8.0;
        out.spec_commit_ms = 2.0;
        if (cached > 0) ++prefix_hits;
        else ++prefix_misses;
        last_cached_tokens = cached;
        std::vector<uint32_t> script = next_tokens;
        if (!queued_tokens.empty()) {
            script = std::move(queued_tokens.front());
            queued_tokens.erase(queued_tokens.begin());
        }
        int delivered = 0;
        bool stopped = false;
        for (uint32_t t : script) {
            if (delivered >= req.max_tokens) break;
            const bool keep = cb.on_token ? cb.on_token(t, delivered) : true;
            ++delivered;
            if (cancel_after > 0 && delivered >= cancel_after) {
                out.gen_tokens = delivered;
                out.cancelled = true;
                err = "cancelled";
                return false;
            }
            if (!keep) {
                stopped = true;
                break;
            }
        }
        out.gen_tokens = delivered;
        out.stopped_on_eos = stopped;
        out.hit_max_tokens = !stopped && delivered >= req.max_tokens;
        out.decode_s = 0.02;
        out.decode_tok_s = 150.0;
        out.decode_ms_per_tok = 6.67;
        err.clear();
        return true;
    }

    std::vector<uint32_t> next_tokens;
    std::vector<std::vector<uint32_t>> queued_tokens;
    int generate_calls = 0;
    int cancel_after = 0;
    int last_cached_tokens = -1;
    double last_temperature = -999.0;
    double last_top_p = -999.0;
    int last_top_k = -999;
    uint64_t prefix_hits = 0;
    uint64_t prefix_misses = 0;
    bool resolve_image_refs = false;
    std::string image_root;
    bool fail_client_error = false;
    bool vision_disabled = false;
};

// ---------------------------------------------------------------------------
// Mock Mistral 5 Nano backend (unified IChatProtocol + M5 contract)
// ---------------------------------------------------------------------------
std::string m5_mock_token_text(uint32_t id) {
    switch (id) {
        case 100: return "[THINK]";
        case 101: return "think";
        case 102: return "[/THINK]";
        case 103: return "answer";
        case 104: return "[TOOL_CALLS]";
        case 105: return "get_weather";
        case 106: return "[ARGS]";
        case 107: return "{\"city\":\"Paris\"}";
        case 108: return "Hello STOP world";
        case 109: return "partial";
        case 110: return "one";
        case 111: return "two";
        default: return "";
    }
}

class MockM5StreamParser final : public IChatStreamParser {
public:
    explicit MockM5StreamParser(bool tools_enabled) : tools_enabled_(tools_enabled) {}

    void feed_text(std::string_view text,
                   std::vector<Tokenizer::StreamDelta>& out) override {
        buf_.append(text.data(), text.size());
        parse(out, false);
    }
    void finish(std::vector<Tokenizer::StreamDelta>& out) override {
        parse(out, true);
        finished_ = true;
    }
    bool in_reasoning() const override { return state_ == State::Reasoning; }
    bool malformed_tool_call() const override { return false; }
    bool incomplete_tool_call() const override { return false; }

private:
    enum class State { Start, Reasoning, Content, ToolName, ToolArgs };

    void emit_text(const char* field, std::string s,
                   std::vector<Tokenizer::StreamDelta>& out) {
        if (s.empty()) return;
        Tokenizer::StreamDelta sd;
        if (std::strcmp(field, "reasoning") == 0) sd.reasoning = std::move(s);
        else sd.content = std::move(s);
        out.push_back(std::move(sd));
    }

    void parse(std::vector<Tokenizer::StreamDelta>& out, bool flush) {
        for (;;) {
            if (state_ == State::Start) {
                if (buf_.empty()) return;
                const size_t m = std::min<size_t>(buf_.size(), 7);
                if (buf_.compare(0, m, "[THINK]", 0, m) == 0) {
                    if (buf_.size() < 7 && !flush) return;
                    if (buf_.size() >= 7) {
                        buf_.erase(0, 7);
                        state_ = State::Reasoning;
                        continue;
                    }
                }
                state_ = State::Content;
                continue;
            }
            if (state_ == State::Reasoning) {
                const size_t p = buf_.find("[/THINK]");
                if (p != std::string::npos) {
                    emit_text("reasoning", buf_.substr(0, p), out);
                    buf_.erase(0, p + 8);
                    state_ = State::Content;
                    continue;
                }
                if (flush) {
                    emit_text("reasoning", std::move(buf_), out);
                    buf_.clear();
                    return;
                }
                size_t keep = 0;
                const size_t maxk = std::min<size_t>(buf_.size(), 7);
                for (size_t k = maxk; k > 0; --k) {
                    if (buf_.compare(buf_.size() - k, k, "[/THINK]", 0, k) == 0) {
                        keep = k;
                        break;
                    }
                }
                if (buf_.size() > keep) {
                    const std::string s = buf_.substr(0, buf_.size() - keep);
                    emit_text("reasoning", s, out);
                    buf_.erase(0, buf_.size() - keep);
                }
                return;
            }
            if (state_ == State::Content) {
                if (!tools_enabled_) {
                    if (!buf_.empty()) {
                        const std::string s = std::move(buf_);
                        buf_.clear();
                        emit_text("content", s, out);
                    }
                    return;
                }
                const size_t p = buf_.find("[TOOL_CALLS]");
                if (p != std::string::npos) {
                    emit_text("content", buf_.substr(0, p), out);
                    buf_.erase(0, p + 12);
                    state_ = State::ToolName;
                    continue;
                }
                if (flush) {
                    emit_text("content", std::move(buf_), out);
                    buf_.clear();
                    return;
                }
                size_t keep = 0;
                const size_t maxk = std::min<size_t>(buf_.size(), 11);
                for (size_t k = maxk; k > 0; --k) {
                    if (buf_.compare(buf_.size() - k, k, "[TOOL_CALLS]", 0, k) == 0) {
                        keep = k;
                        break;
                    }
                }
                if (buf_.size() > keep) {
                    const std::string s = buf_.substr(0, buf_.size() - keep);
                    emit_text("content", s, out);
                    buf_.erase(0, buf_.size() - keep);
                }
                return;
            }
            if (state_ == State::ToolName) {
                const size_t p = buf_.find("[ARGS]");
                if (p == std::string::npos) {
                    if (flush) buf_.clear();
                    return;
                }
                name_ = buf_.substr(0, p);
                while (!name_.empty() && name_.front() == ' ') name_.erase(0, 1);
                while (!name_.empty() && name_.back() == ' ') name_.pop_back();
                buf_.erase(0, p + 6);
                state_ = State::ToolArgs;
                continue;
            }
            if (state_ == State::ToolArgs) {
                const size_t start = buf_.find('{');
                if (start == std::string::npos) {
                    if (flush) buf_.clear();
                    return;
                }
                bool in_str = false, esc = false;
                int depth = 0;
                size_t end = std::string::npos;
                for (size_t k = start; k < buf_.size(); ++k) {
                    const char ch = buf_[k];
                    if (in_str) {
                        if (esc) esc = false;
                        else if (ch == '\\') esc = true;
                        else if (ch == '"') in_str = false;
                        continue;
                    }
                    if (ch == '"') in_str = true;
                    else if (ch == '{') ++depth;
                    else if (ch == '}') {
                        --depth;
                        if (depth == 0) { end = k; break; }
                    }
                }
                if (end == std::string::npos) {
                    if (flush) buf_.clear();
                    return;
                }
                const std::string args = buf_.substr(start, end - start + 1);
                buf_.erase(0, end + 1);
                if (!name_.empty()) {
                    Tokenizer::ToolCallResult tc;
                    tc.id = "call_" + std::to_string(tool_seq_++);
                    tc.name = name_;
                    tc.arguments_json = args;
                    Json pj;
                    std::string perr;
                    if (parse_json(args, pj, perr)) tc.arguments = std::move(pj);
                    Tokenizer::StreamDelta sd;
                    sd.tool_calls.push_back(std::move(tc));
                    out.push_back(std::move(sd));
                }
                name_.clear();
                state_ = State::Content;
                continue;
            }
        }
    }

    State state_ = State::Start;
    bool tools_enabled_ = false;
    std::string buf_;
    std::string name_;
    int tool_seq_ = 0;
    bool finished_ = false;
};

class MockM5Protocol final : public IChatProtocol {
public:
    bool extract_reasoning_effort(const Json& body, std::string& out_effort,
                                  bool& out_present, std::string& err) const override {
        out_effort.clear();
        out_present = false;
        err.clear();
        const Json* re = body.find("reasoning_effort");
        if (!re) re = body.find("reasoningEffort");
        if (!re) {
            if (const Json* r = body.find("reasoning")) {
                if (r->is_string()) re = r;
                else if (r->is_object()) re = r->find("effort");
            }
        }
        if (!re) {
            if (const Json* k = body.find("chat_template_kwargs");
                k && k->is_object())
                re = k->find("reasoning_effort");
        }
        if (re && re->is_string()) {
            out_effort = re->s;
            out_present = true;
        }
        return true;
    }
    bool extract_tool_policy(const Json& body, ChatToolPolicy& out,
                             std::string& err) const override {
        out = ChatToolPolicy{};
        err.clear();
        std::string tc = "auto";
        if (const Json* t = body.find("tool_choice")) {
            if (t->is_string()) tc = t->s;
            else if (t->is_object() && t->get_string("type") == "none")
                tc = "none";
        }
        bool has = false;
        if (const Json* tools = body.find("tools");
            tools && tools->is_array() && !tools->arr.empty()) {
            has = true;
            if (tc == "none") has = false;
            for (const auto& tj : tools->arr) {
                const Json* fn = tj.find("function");
                const Json* src = (fn && fn->is_object()) ? fn : &tj;
                const std::string nm = src->get_string("name");
                if (nm.empty()) {
                    err = "tool function name is required";
                    return false;
                }
                out.tool_names.push_back(nm);
            }
        }
        out.tools_enabled = has;
        out.tool_choice_required = (tc == "required");
        return true;
    }
    bool default_stream_include_usage() const override { return true; }
    bool build_chat_prompt(const Json&, const Json& messages,
                           const std::string&, std::vector<uint32_t>& out_prompt,
                           std::vector<std::string>& out_image_refs,
                           bool& out_thinking_on, std::string& err) const override {
        out_image_refs.clear();
        if (messages.is_array()) {
            for (const auto& m : messages.arr) {
                const Json* c = m.find("content");
                if (!c || !c->is_array()) continue;
                for (const auto& p : c->arr) {
                    const std::string tp = p.get_string("type");
                    if (tp != "image_url" && tp != "image") continue;
                    std::string url;
                    if (const Json* iu = p.find("image_url")) {
                        if (iu->is_string()) url = iu->s;
                        else if (iu->is_object()) url = iu->get_string("url");
                    }
                    if (url.empty()) url = p.get_string("url");
                    out_image_refs.push_back(url);
                }
            }
        }
        out_prompt.assign(8, 103);
        out_thinking_on = true;
        err.clear();
        return true;
    }
    bool encode_completion_prompt(const Json& p, std::vector<uint32_t>& out_ids,
                                  std::string& err) const override {
        out_ids.clear();
        if (p.is_string()) {
            out_ids.push_back(103);
            err.clear();
            return true;
        }
        if (p.is_array() && !p.arr.empty() && p.arr[0].is_number()) {
            for (const auto& v : p.arr) out_ids.push_back(uint32_t(v.as_int()));
            err.clear();
            return true;
        }
        err = "prompt string or token id array required";
        return false;
    }
    std::string token_bytes(uint32_t id) const override {
        return m5_mock_token_text(id);
    }
    std::string completion_token_bytes(uint32_t id) const override {
        if (id == 0 || id == 1 || id == 2 || id == 11) return {};
        return m5_mock_token_text(id);
    }
    std::unique_ptr<IChatStreamParser> make_stream_parser(bool) const override {
        return std::make_unique<MockM5StreamParser>(false);
    }
    std::unique_ptr<IChatStreamParser> make_stream_parser_for(
        bool, const ChatToolPolicy& policy) const override {
        return std::make_unique<MockM5StreamParser>(policy.tools_enabled);
    }
    bool supports_tool_choice() const override { return true; }
    bool preserve_tool_call_ids() const override { return true; }
};

class MockM5Backend : public IGenerationBackend {
public:
    bool is_ready(std::string* = nullptr) const override { return true; }
    std::string model_name() const override { return "NemoChonk-95B-A7B"; }
    int max_seq_len() const override { return 204800; }
    int vocab_size() const override { return 262144; }
    std::string drafter_label() const override { return "MTP-3 + suffix"; }
    std::string engine_label() const override { return "m5"; }
    const ChatDialect& chat_dialect() const override {
        return mistral5_chat_dialect();
    }
    const IChatProtocol* chat_protocol() const override { return &protocol_; }
    BackendCapabilities capabilities() const override {
        BackendCapabilities caps;
        caps.family_id = "mistral5";
        caps.is_moe = true;
        caps.supports_prefix_cache = true;
        caps.supports_session_snapshots = true;
        caps.supports_vision = true;
        caps.drafter_label = "MTP-3 + suffix";
        caps.config_hash = "m5mockhash123456";
        caps.reports_prefix_stats = true;
        return caps;
    }
    BackendStatsSnapshot stats_snapshot() const override {
        BackendStatsSnapshot snap;
        snap.is_moe = true;
        snap.hot_experts = 42;
        snap.total_experts = 512;
        snap.prompt_ends_used = 2;
        snap.prompt_ends_max = 8;
        snap.prefix_hits = prefix_hits;
        snap.prefix_misses = prefix_misses;
        snap.anchors_used = 1;
        snap.anchors_max = 8;
        snap.saved_prefill_tokens = 100;
        snap.snapshots_used = 1;
        snap.snapshots_max = 8;
        snap.snapshot_bytes = 4096;
        snap.expert_hit_rate = 0.5;
        snap.expert_cache_bytes = 2048;
        return snap;
    }
    Json health_extra() const override {
        Json j = Json::object();
        j.set("engine", Json::str("m5"));
        j.set("model_path", Json::str("mock-m5.gguf"));
        j.set("kv_mode", Json::str("k8v4rot"));
        j.set("drafter", Json::str("MTP-3 + suffix"));
        j.set("vision", Json::boolean(true));
        j.set("vision_mode", Json::str("dynamic"));
        return j;
    }
    Json stats_extra() const override {
        Json j = Json::object();
        j.set("model_path", Json::str("mock-m5.gguf"));
        j.set("kv_mode", Json::str("k8v4rot"));
        Json ctr = Json::object();
        ctr.set("computed_prefill_tokens", Json::integer(123));
        j.set("counters", std::move(ctr));
        Json tp = Json::object();
        tp.set("decode", Json::number(50.0));
        j.set("throughput_tokens_per_second", std::move(tp));
        Json reqj = Json::object();
        reqj.set("admitted", Json::integer(0));
        j.set("requests", std::move(reqj));
        Json tokj = Json::object();
        tokj.set("committed_decode", Json::integer(5));
        j.set("tokens", std::move(tokj));
        return j;
    }
    Json request_timings_extra(const GenerationMetrics&) const override {
        Json j = Json::object();
        j.set("suffix_drafts", Json::integer(2));
        j.set("suffix_accepted", Json::integer(1));
        j.set("spec_forwards", Json::integer(3));
        j.set("wall_tps", Json::number(12.5));
        j.set("domain", Json::integer(3));
        return j;
    }
    bool prepare_multimodal(const GenRequest& req, MultimodalPrep& out,
                            std::string& err) override {
        out = MultimodalPrep{};
        if (req.image_refs.empty()) {
            out.expanded_tokens = req.prompt_tokens;
            out.prefix_key = req.prompt_tokens;
            return true;
        }
        if (vision_disabled) {
            err = "image input requires --mmproj <path> (Pixtral vision encoder not configured)";
            return false;
        }
        for (size_t i = 0; i < req.image_refs.size(); ++i) {
            std::vector<uint8_t> raw;
            std::string rerr;
            if (!q4::vision::resolve_image_ref_bytes(req.image_refs[i], raw, rerr,
                                                     image_root)) {
                err = "image decode (" + std::to_string(i) + "): " + rerr;
                return false;
            }
        }
        out.expanded_tokens = req.prompt_tokens;
        out.prefix_key = req.prompt_tokens;
        out.image_count = int(req.image_refs.size());
        out.image_tokens = 4 * int(req.image_refs.size());
        err.clear();
        return true;
    }
    bool is_client_error(const std::string& err) const override {
        return err.rfind("image input requires", 0) == 0 ||
               err.rfind("image decode (", 0) == 0;
    }
    std::string client_error_type(const std::string& err) const override {
        if (err.rfind("image input requires", 0) == 0) return "unsupported_content";
        return "invalid_request_error";
    }
    bool requires_auth(std::string_view path) const override {
        return !(path == "/health" || path == "/stats" || path == "/v1/stats");
    }
    std::string auth_error_message() const override { return "invalid api key"; }

    bool generate(const GenRequest& req, const GenCallbacks& cb,
                  GenerationMetrics& out, std::string& err) override {
        ++generate_calls;
        const int prompt_n = (req.multimodal != nullptr)
                                 ? int(req.multimodal->expanded_tokens.size())
                                 : int(req.prompt_tokens.size());
        out = GenerationMetrics{};
        out.prompt_tokens = prompt_n;
        out.prefill_s = 0.01;
        out.prefill_tok_s = 100.0;
        out.effective_prefill_tok_s = 200.0;
        out.ttft_s = 0.01;
        out.prefill_mode = "module_cold";
        out.spec_active = true;
        out.spec_accept_rate = 0.8;
        out.spec_rounds = 3;
        out.spec_proposed = 9;
        out.spec_accepted = 7;
        out.spec_verify_tokens = 12;
        out.spec_draft_ms = 5.0;
        out.spec_verify_ms = 7.0;
        if (prefix_hit_next) {
            out.prefix_hit = true;
            out.cached_tokens = 4;
            out.prefix_hit_tokens = 4;
            out.prefix_hit_pct = 50.0;
            ++prefix_hits;
        } else {
            ++prefix_misses;
        }
        out.domain = "general";
        out.domain_id = 3;
        out.cache_hit_rate = 0.5;
        out.promote_swaps = 2;
        std::vector<uint32_t> script = next_tokens;
        int delivered = 0;
        bool eos_stop = false;
        bool other_stop = false;
        for (uint32_t t : script) {
            if (delivered >= req.max_tokens) break;
            const bool keep = cb.on_token ? cb.on_token(t, delivered) : true;
            ++delivered;
            if (t == 2) eos_stop = true;
            if (cancel_after > 0 && delivered >= cancel_after) {
                out.gen_tokens = delivered;
                out.cancelled = true;
                err = "cancelled";
                return false;
            }
            if (!keep) {
                other_stop = true;
                break;
            }
        }
        out.gen_tokens = delivered;
        out.stopped_on_eos = eos_stop;
        out.hit_max_tokens = !eos_stop && !other_stop &&
                             delivered >= req.max_tokens;
        out.decode_s = 0.02;
        out.decode_tok_s = 50.0;
        out.decode_ms_per_tok = 20.0;
        err.clear();
        return true;
    }

    MockM5Protocol protocol_;
    std::vector<uint32_t> next_tokens;
    int generate_calls = 0;
    int cancel_after = 0;
    uint64_t prefix_hits = 0;
    uint64_t prefix_misses = 0;
    bool prefix_hit_next = false;
    bool vision_disabled = false;
    std::string image_root;
};

// ---------------------------------------------------------------------------
// Minimal socket HTTP client helpers
// ---------------------------------------------------------------------------
struct HttpResp {
    int status = -1;
    std::string status_line;
    std::vector<std::pair<std::string, std::string>> headers;
    std::string raw_body;
    std::string body;
    bool chunked = false;

    std::string header(std::string_view name) const {
        const std::string want = lower_ascii(std::string(name));
        for (const auto& kv : headers) {
            if (lower_ascii(kv.first) == want) return kv.second;
        }
        return {};
    }
};

void check_no_cors_headers_impl(const HttpResp& r, int line) {
    check_impl(r.header("Access-Control-Allow-Origin").empty(), "no CORS allow-origin", line);
    check_impl(r.header("Access-Control-Allow-Methods").empty(), "no CORS allow-methods", line);
    check_impl(r.header("Access-Control-Allow-Headers").empty(), "no CORS allow-headers", line);
    check_impl(r.header("Access-Control-Max-Age").empty(), "no CORS max-age", line);
    check_impl(r.header("Vary").empty(), "no CORS Vary", line);
}
#define CHECK_NO_CORS(r) check_no_cors_headers_impl((r), __LINE__)

bool send_all(int fd, const char* data, size_t len) {
    size_t off = 0;
    while (off < len) {
        const ssize_t n = ::send(fd, data + off, len - off, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        off += size_t(n);
    }
    return true;
}

HttpResp http_exchange(int port, const std::string& raw_req) {
    HttpResp r;
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return r;
    struct sockaddr_in addr;
    std::memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(uint16_t(port));
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    bool connected = false;
    for (int attempt = 0; attempt < 100; ++attempt) {
        if (::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) == 0) {
            connected = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    if (!connected) {
        ::close(fd);
        return r;
    }
    if (!send_all(fd, raw_req.data(), raw_req.size())) {
        ::close(fd);
        return r;
    }
    std::string raw;
    char tmp[8192];
    while (true) {
        struct pollfd pfd;
        pfd.fd = fd;
        pfd.events = POLLIN;
        pfd.revents = 0;
        const int pr = ::poll(&pfd, 1, 5000);
        if (pr <= 0) break;
        const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) break;
        raw.append(tmp, size_t(n));
    }
    ::close(fd);

    const size_t hpos = raw.find("\r\n\r\n");
    if (hpos == std::string::npos) return r;
    const std::string head = raw.substr(0, hpos);
    size_t line_end = head.find("\r\n");
    r.status_line = head.substr(0, line_end);
    if (r.status_line.rfind("HTTP/1.1 ", 0) == 0) {
        r.status = std::atoi(r.status_line.c_str() + 9);
    }
    size_t pos = (line_end == std::string::npos) ? head.size() : line_end + 2;
    while (pos < head.size()) {
        size_t nl = head.find("\r\n", pos);
        std::string line = (nl == std::string::npos) ? head.substr(pos) : head.substr(pos, nl - pos);
        const size_t c = line.find(':');
        if (c != std::string::npos) {
            r.headers.emplace_back(line.substr(0, c), line.substr(c + 1));
            // trim value OWS
            auto& v = r.headers.back().second;
            size_t a = 0;
            while (a < v.size() && (v[a] == ' ' || v[a] == '\t')) ++a;
            if (a) v.erase(0, a);
        }
        if (nl == std::string::npos) break;
        pos = nl + 2;
    }
    r.raw_body = raw.substr(hpos + 4);
    const std::string te = r.header("Transfer-Encoding");
    if (lower_ascii(te).find("chunked") != std::string::npos) {
        r.chunked = true;
        size_t consumed = 0;
        std::string err;
        if (!decode_chunked_body(r.raw_body, r.body, consumed, err)) {
            std::fprintf(stderr, "client chunk decode failed: %s\n", err.c_str());
        }
    } else {
        r.body = r.raw_body;
    }
    return r;
}

// Parses SSE chunked-decoded body into JSON payload strings (excluding [DONE]).
std::vector<std::string> sse_json_payloads(const std::string& body, bool* saw_done = nullptr) {
    std::vector<std::string> out;
    size_t pos = 0;
    bool done = false;
    while (pos < body.size()) {
        size_t nl = body.find('\n', pos);
        std::string line = (nl == std::string::npos) ? body.substr(pos) : body.substr(pos, nl - pos);
        if (nl == std::string::npos) pos = body.size();
        else pos = nl + 1;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.rfind("data: ", 0) == 0) {
            std::string payload = line.substr(6);
            if (payload == "[DONE]") {
                done = true;
                continue;
            }
            out.push_back(payload);
        } else if (line == "data:[DONE]") {
            done = true;
        }
    }
    if (saw_done) *saw_done = done;
    return out;
}

// GET / POST helpers.
HttpResp http_get(int port, const std::string& path) {
    return http_exchange(port, "GET " + path + " HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
}
HttpResp http_post(int port, const std::string& path, const std::string& body) {
    std::string req = "POST " + path + " HTTP/1.1\r\nHost: localhost\r\n";
    req += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
    req += "Connection: close\r\n\r\n" + body;
    return http_exchange(port, req);
}

// ---------------------------------------------------------------------------
// Test: JSON helpers
// ---------------------------------------------------------------------------
void test_json() {
    section("json_util");
    Json j;
    std::string err;
    CHECK(parse_json(R"({"a":1,"b":[true,null,"x\n"],"c":{"k":"v"},"d":1.5})", j, err));
    CHECK(j.is_object());
    CHECK(j.get_int("a") == 1);
    CHECK(j.find("b") && j.find("b")->is_array() && j.find("b")->arr.size() == 3);
    CHECK(j.find("b")->arr[0].is_bool() && j.find("b")->arr[0].b);
    CHECK(j.find("b")->arr[1].is_null());
    CHECK(j.find("b")->arr[2].s == "x\n");
    CHECK(dump_json(j).find("\"a\":1") != std::string::npos);
    // Python-style spacing
    Json obj = Json::object();
    obj.set("type", Json::str("function"));
    Json fn = Json::object();
    fn.set("name", Json::str("f"));
    obj.set("function", std::move(fn));
    CHECK(dump_python_json(obj) == "{\"type\": \"function\", \"function\": {\"name\": \"f\"}}");
    // Unicode surrogate pair decode + re-encode
    Json u;
    CHECK(parse_json("{\"e\":\"\\ud83d\\ude00\"}", u, err));
    CHECK(u.get_string("e") == "\xF0\x9F\x98\x80");
    CHECK(dump_json(u) == "{\"e\":\"\xF0\x9F\x98\x80\"}");
    // Duplicate keys keep first position, last value (Python dict semantics).
    Json dup;
    CHECK(parse_json("{\"a\":1,\"b\":2,\"a\":3}", dup, err));
    CHECK(dup.obj.size() == 2);
    CHECK(dup.obj[0].first == "a" && dup.obj[0].second.as_int() == 3);
    CHECK(!parse_json("{bad}", j, err));
    CHECK(!parse_json("[1,2", j, err));
}

// ---------------------------------------------------------------------------
// Test: SHA-256 + prefix anchor cache
// ---------------------------------------------------------------------------
void test_sha_and_prefix_cache() {
    section("sha256");
    CHECK(Sha256::hex_digest("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    {
        const uint32_t toks[5] = {1, 2, 3, 4, 5};
        CHECK(prefix_hash_hex(hash_token_prefix(toks, 5)) ==
              "4f6addc9659d6fb90fe94b6688a79f2a1fa8d36ec43f8f3e1d9b6528c448a384");
    }

    section("prefix anchor cache: periodic positions");
    {
        auto p = PrefixAnchorCache::periodic_positions(5000, 2048);
        CHECK(p == (std::vector<size_t>{2048, 4096, 5000}));
        p = PrefixAnchorCache::periodic_positions(4096, 2048);
        CHECK(p == (std::vector<size_t>{2048, 4096}));
        p = PrefixAnchorCache::periodic_positions(100, 2048);
        CHECK(p == (std::vector<size_t>{100}));
        p = PrefixAnchorCache::periodic_positions(100, 0);
        CHECK(p == (std::vector<size_t>{100}));
        p = PrefixAnchorCache::periodic_positions(0, 2048);
        CHECK(p.empty());
        CHECK(kDefaultPrefixAnchorBytes == (63ull << 20));
        CHECK(kDefaultPrefixAnchorBytes == 66060288ull);
        CHECK(kDefaultPrefixAnchors == 8);
        CHECK(kDefaultPrefixAnchors * kDefaultPrefixAnchorBytes == (504ull << 20));
        CHECK(kPrefixGdnRecBytes + kPrefixGdnConvBytes +
                  kPrefixQsaPleMetadataBytes == kDefaultPrefixAnchorBytes);
    }

    section("prefix anchor cache: multi-scale capture selection");
    {
        const auto s = PrefixAnchorCache::select_capture_positions(70000, 0, 2048, 1024, 8);
        CHECK(s.size() == 8);
        bool ascending = true, aligned = true;
        for (size_t i = 0; i < s.size(); ++i) {
            if (i > 0 && s[i] <= s[i - 1]) ascending = false;
            if (s[i] % 1024 != 0) aligned = false;
        }
        CHECK(ascending);
        CHECK(aligned);
        CHECK(s.front() == 2048);            // early base anchor
        CHECK(s.back() == 69632);            // newest anchor near prompt end
        bool early_mid = false, mid = false, late_mid = false;
        for (size_t p : s) {
            if (p > 8192 && p < 25000) early_mid = true;
            if (p > 25000 && p < 45000) mid = true;
            if (p > 45000 && p < 60000) late_mid = true;
        }
        CHECK(early_mid && mid && late_mid);

        // Resume filter: only positions strictly after resume_len.
        const auto r = PrefixAnchorCache::select_capture_positions(70000, 40000, 2048, 1024, 8);
        CHECK(r.size() == 8);
        bool all_after = true;
        for (size_t p : r) {
            if (p <= 40000 || p % 1024 != 0) all_after = false;
        }
        CHECK(all_after);

        // Alignment filter: aligned prompt_len kept, unaligned prompt_len dropped.
        const auto a = PrefixAnchorCache::select_capture_positions(16384, 0, 2048, 1024, 8);
        CHECK(!a.empty() && a.back() == 16384);
        const auto u = PrefixAnchorCache::select_capture_positions(16385, 0, 2048, 1024, 8);
        CHECK(!u.empty() && u.back() < 16385 && (u.back() % 1024) == 0);

        // Small capacities retain earliest + newest.
        const auto k2 = PrefixAnchorCache::select_capture_positions(10000, 0, 2048, 1024, 2);
        CHECK(k2.size() == 2 && k2.front() == 2048 && k2.back() == 8192);
        const auto k3 = PrefixAnchorCache::select_capture_positions(10000, 0, 2048, 1024, 3);
        CHECK(k3.size() == 3 && k3.front() == 2048 && k3.back() == 8192);
        CHECK(PrefixAnchorCache::select_capture_positions(10000, 0, 2048, 1024, 0).empty());
        CHECK(PrefixAnchorCache::select_capture_positions(0, 0, 2048, 1024, 8).empty());

        // Cache-aware selection: existing resident milestones consume slots,
        // so with 4 survivors only 4 well-spread new positions are requested
        // (no eviction of resident anchors). A full cache requests a bounded
        // batch (<= capacity/2) and still captures a lone new periodic stride.
        const std::vector<size_t> survivors = {2048, 10240, 18432, 26624};
        const auto cw = PrefixAnchorCache::select_capture_positions(70000, 26624, 2048, 1024, 8,
                                                                    survivors);
        CHECK(cw.size() == 4);
        bool cw_asc = true, cw_after = true;
        for (size_t i = 0; i < cw.size(); ++i) {
            if (i > 0 && cw[i] <= cw[i - 1]) cw_asc = false;
            if (cw[i] <= 26624 || cw[i] % 1024 != 0) cw_after = false;
        }
        CHECK(cw_asc && cw_after);
        const std::vector<size_t> full_pool = {2048, 10240, 18432, 26624,
                                               34816, 36864, 38912, 40960};
        const auto fw = PrefixAnchorCache::select_capture_positions(70000, 40960, 2048, 1024, 8,
                                                                    full_pool);
        CHECK(!fw.empty() && fw.size() <= 4);
        bool fw_asc = true, fw_after = true;
        for (size_t i = 0; i < fw.size(); ++i) {
            if (i > 0 && fw[i] <= fw[i - 1]) fw_asc = false;
            if (fw[i] <= 40960 || fw[i] % 1024 != 0) fw_after = false;
        }
        CHECK(fw_asc && fw_after);
        const auto lone = PrefixAnchorCache::select_capture_positions(43100, 40960, 2048, 1024, 8,
                                                                      full_pool);
        CHECK(lone == (std::vector<size_t>{43008}));
        const auto none = PrefixAnchorCache::select_capture_positions(40960, 40960, 2048, 1024, 8,
                                                                      full_pool);
        CHECK(none.empty());
    }

    section("prefix anchor cache: longest prefix, LRU, bit-exact restore");
    {
        int allocs = 0, frees = 0;
        PrefixAnchorOptions o;
        o.max_anchors = 3;
        o.bytes_per_anchor = 64;
        o.use_mlock = false;
        o.alloc_pinned = [&](size_t n) -> void* {
            ++allocs;
            return std::aligned_alloc(64, (n + 63) & ~size_t(63));
        };
        o.free_pinned = [&](void* p) {
            ++frees;
            std::free(p);
        };
        PrefixAnchorCache cache(o);
        MockPrefixState state(64);
        std::string err;

        const uint32_t seq_a[] = {10, 11, 12, 13, 14, 15, 16, 17};
        const uint32_t seq_b[] = {10, 11, 77};
        const uint32_t seq_c[] = {10, 99};
        uint64_t id2 = 0, id4 = 0;
        PrefixStateMeta meta;
        meta.generation = 7;
        CHECK(cache.capture(state, seq_a, 2, meta, &id4, err));  // id is overwritten below
        CHECK(cache.capture(state, seq_a, 4, meta, &id2, err));
        CHECK(cache.stats().anchors_used == 2);
        CHECK(cache.stats().captures == 2);
        CHECK(state.snapshot_calls == 2);
        CHECK(cache.stats().pinned_bytes == 2 * 64);

        auto m = cache.match_longest(seq_a, 5);  // [10,11,12,13,14]
        CHECK(m.hit && m.prefix_len == 4 && m.anchor_id == id2);
        // Lookup alone must not count a hit; only a successful restore does.
        CHECK(cache.stats().hits == 0 && cache.stats().saved_prefill_tokens == 0);
        CHECK(cache.restore(state, m.anchor_id, err));
        CHECK(err.empty());
        cache.record_hit(m.prefix_len);
        CHECK(state.restore_calls == 1 && state.last_restore_prefix == 4);
        CHECK(state.last_restored_bytes.size() == 64);
        CHECK(!state.last_restored_bytes.empty());

        m = cache.match_longest(seq_b, 3);  // [10,11,77] -> prefix 2
        CHECK(m.hit && m.prefix_len == 2 && m.anchor_id == id4);
        cache.record_hit(m.prefix_len);
        m = cache.match_longest(seq_c, 2);  // [10,99] -> miss
        CHECK(!m.hit);
        cache.record_miss();
        // Equal-length prefix must not match (needs >=1 token to prefill for logits).
        const uint32_t exact4[] = {10, 11, 12, 13};
        m = cache.match_longest(exact4, 4);
        CHECK(m.hit && m.prefix_len == 2);
        cache.record_hit(m.prefix_len);
        // Failed restore increments restore_failures ONLY: no hit/saved credit.
        MockPrefixState fail_state(64);
        fail_state.fail_restore = true;
        const uint64_t hits_pre = cache.stats().hits;
        const uint64_t saved_pre = cache.stats().saved_prefill_tokens;
        const uint64_t rf_pre = cache.stats().restore_failures;
        const auto fm = cache.peek_longest(seq_a, 5);
        CHECK(fm.hit && fm.prefix_len == 4);
        CHECK(!cache.restore(fail_state, fm.anchor_id, err));
        CHECK(cache.stats().hits == hits_pre);
        CHECK(cache.stats().saved_prefill_tokens == saved_pre);
        CHECK(cache.stats().restore_failures == rf_pre + 1);
        auto st = cache.stats();
        CHECK(st.hits == 3 && st.misses == 1);
        CHECK(st.saved_prefill_tokens == 4 + 2 + 2);
        CHECK(st.restores == 1);

        // LRU eviction: capacity 3.
        const uint32_t pa[] = {1, 2, 3, 4};
        const uint32_t pb[] = {5, 6, 7, 8};
        const uint32_t pc[] = {9, 10, 11, 12};
        const uint32_t pd[] = {13, 14, 15, 16};
        uint64_t ida = 0, idb = 0, idc = 0, idd = 0;
        // Cache currently has 2 anchors (prefix 2 and 4 of seq_a). Touch prefix-4 then evict.
        cache.clear();
        CHECK(cache.stats().anchors_used == 0);
        CHECK(allocs == 2);
        CHECK(cache.capture(state, pa, 4, meta, &ida, err));
        CHECK(cache.capture(state, pb, 4, meta, &idb, err));
        CHECK(cache.capture(state, pc, 4, meta, &idc, err));
        CHECK(cache.stats().anchors_used == 3);
        // Touch pa so pb becomes LRU.
        const uint32_t qa[] = {1, 2, 3, 4, 99};
        const uint32_t qb[] = {5, 6, 7, 8, 99};
        const uint32_t qc[] = {9, 10, 11, 12, 99};
        const uint32_t qd[] = {13, 14, 15, 16, 99};
        auto ma = cache.match_longest(qa, 5);
        CHECK(ma.hit && ma.anchor_id == ida);
        // Successful restore touches LRU (match_longest itself is pure).
        CHECK(cache.restore(state, ma.anchor_id, err));
        CHECK(cache.capture(state, pd, 4, meta, &idd, err));
        CHECK(cache.stats().evictions == 1);
        CHECK(cache.stats().anchors_used == 3);
        CHECK(allocs == 3);  // pool buffers reused, no new allocation after pool full
        CHECK(!cache.match_longest(qb, 5).hit);  // pb evicted
        CHECK(cache.match_longest(qa, 5).hit);
        CHECK(cache.match_longest(qc, 5).hit);
        CHECK(cache.match_longest(qd, 5).hit);
        // Same-key refresh does not evict or allocate.
        uint64_t ida2 = 0;
        CHECK(cache.capture(state, pa, 4, meta, &ida2, err));
        CHECK(cache.stats().evictions == 1);
        CHECK(cache.stats().anchors_used == 3);
        CHECK(allocs == 3);

        // Snapshot failure returns an error and must NOT destroy the LRU
        // eviction candidate: its valid flag, metadata and blob stay intact
        // (engine snapshots validate before writing dst).
        MockPrefixState bad_state(64);
        bad_state.fail_snapshot = true;
        const uint32_t pe[] = {21, 22, 23, 24};
        uint64_t ide = 0;
        const size_t used_before = cache.stats().anchors_used;
        const uint64_t evictions_before = cache.stats().evictions;
        CHECK(!cache.capture(bad_state, pe, 4, meta, &ide, err));
        CHECK(!err.empty());
        CHECK(cache.stats().anchors_used == used_before);
        CHECK(cache.stats().evictions == evictions_before);
        CHECK(bad_state.snapshot_calls == 0);  // failed before any write
        CHECK(cache.match_longest(qa, 5).hit);
        CHECK(cache.match_longest(qc, 5).hit);
        CHECK(cache.match_longest(qd, 5).hit);
        CHECK(cache.restore(state, ida2, err));

        // Oversized backend rejected.
        MockPrefixState huge(128);
        CHECK(!cache.capture(huge, pe, 4, meta, &ide, err));
        CHECK(!err.empty());

        // peek_longest does not mutate stats / LRU.
        const uint64_t hits_before = cache.stats().hits;
        const uint64_t saved_before = cache.stats().saved_prefill_tokens;
        auto pk = cache.peek_longest(qa, 5);
        CHECK(pk.hit && pk.anchor_id == ida2);
        CHECK(cache.stats().hits == hits_before);
        CHECK(cache.stats().saved_prefill_tokens == saved_before);
    }

    section("prefix anchor cache: multi-scale eviction retains earliest + newest");
    {
        PrefixAnchorOptions o;
        o.max_anchors = 8;
        o.bytes_per_anchor = 64;
        o.use_mlock = false;
        o.alloc_pinned = [](size_t n) -> void* {
            return std::aligned_alloc(64, (n + 63) & ~size_t(63));
        };
        o.free_pinned = [](void* p) { std::free(p); };
        PrefixAnchorCache cache(o);
        MockPrefixState state(64);
        std::string err;
        PrefixStateMeta meta;
        std::vector<uint32_t> seq(900);
        for (size_t i = 0; i < seq.size(); ++i) seq[i] = uint32_t(1000 + i * 7919);
        const size_t lens[8] = {50, 100, 200, 290, 300, 310, 600, 700};
        uint64_t id = 0;
        for (size_t k = 0; k < 8; ++k)
            CHECK(cache.capture(state, seq.data(), lens[k], meta, &id, err));
        CHECK(cache.stats().anchors_used == 8);
        // Insert 800: earliest (50) + two newest (600, 700) are protected;
        // interior {100,200,290,300,310} loses 300 under merged-span eviction
        // (merged span 310-290 = 20, smaller than 290's 300-200 = 100).
        CHECK(cache.capture(state, seq.data(), 800, meta, &id, err));
        CHECK(cache.stats().evictions == 1);
        const uint64_t ev0 = cache.stats().evictions;
        for (size_t len : {size_t(50), size_t(100), size_t(290), size_t(310), size_t(600),
                           size_t(700), size_t(800)}) {
            CHECK(cache.capture(state, seq.data(), len, meta, &id, err));
            CHECK(cache.stats().evictions == ev0);  // in-place refresh, not evicted
        }
        // 300 was the victim: re-capturing it must trigger a new eviction.
        CHECK(cache.capture(state, seq.data(), 300, meta, &id, err));
        CHECK(cache.stats().evictions == ev0 + 1);
        // Earliest anchor survives repeated tail insertions; newest anchors stay.
        const uint64_t ev1 = cache.stats().evictions;
        CHECK(cache.capture(state, seq.data(), 810, meta, &id, err));
        CHECK(cache.capture(state, seq.data(), 820, meta, &id, err));
        CHECK(cache.capture(state, seq.data(), 830, meta, &id, err));
        CHECK(cache.stats().evictions == ev1 + 3);
        const uint64_t ev2 = cache.stats().evictions;
        for (size_t len : {size_t(50), size_t(810), size_t(820), size_t(830)}) {
            CHECK(cache.capture(state, seq.data(), len, meta, &id, err));
            CHECK(cache.stats().evictions == ev2);
        }
    }

    section("prefix anchor cache: merged-span eviction 120-turn stratified replay");
    {
        // Deterministic replay of a monotonically growing 120-turn session from
        // 8K -> 86K (stride 2048, EXL3 alignment 1024, capacity 8), mirroring
        // the server request path: peek_longest -> restore -> invalidate_longer
        // -> cache-aware select_capture_positions -> capture. Verifies the
        // pool stays stratified instead of collapsing to {2048} + 7 tail
        // anchors. Checked at the two R2 failure boundaries:
        //   - ~36K before mid-Q5 image read (strip divergence at ~20.9K)
        //   - ~41K before Q3 reasoning-stripped turn
        PrefixAnchorOptions o;
        o.max_anchors = 8;
        o.bytes_per_anchor = 64;
        o.use_mlock = false;
        o.alloc_pinned = [](size_t n) -> void* {
            return std::aligned_alloc(64, (n + 63) & ~size_t(63));
        };
        o.free_pinned = [](void* p) { std::free(p); };
        PrefixAnchorCache cache(o);
        MockPrefixState state(64);
        std::string err;
        PrefixStateMeta meta;
        constexpr size_t kTurns = 120;
        constexpr size_t kStart = 8192;
        constexpr size_t kEnd = 86016;
        constexpr size_t kStride = 2048;
        constexpr size_t kAlign = 1024;
        std::vector<uint32_t> stream(kEnd);
        for (size_t i = 0; i < stream.size(); ++i) {
            stream[i] = uint32_t(17u + i * 2654435761u);
        }
        bool checked_36k = false, checked_41k = false;
        for (size_t turn = 0; turn < kTurns; ++turn) {
            const size_t prompt_len = kStart + (turn * (kEnd - kStart)) / (kTurns - 1);
            // Server restore step: longest cached prefix strictly shorter than
            // the prompt; cold/miss clears the pool.
            const PrefixAnchorCache::Match m =
                cache.peek_longest(stream.data(), prompt_len);
            size_t resume_len = 0;
            if (m.hit) {
                CHECK(cache.restore(state, m.anchor_id, err));
                resume_len = m.prefix_len;
                cache.invalidate_longer(resume_len);
            } else {
                cache.clear();
            }
            const std::vector<size_t> existing = cache.anchor_prefix_lens();
            const auto positions = PrefixAnchorCache::select_capture_positions(
                prompt_len, resume_len, kStride, kAlign, cache.capacity(), existing);
            for (size_t pos : positions) {
                uint64_t id = 0;
                CHECK(cache.capture(state, stream.data(), pos, meta, &id, err));
            }
            if (!checked_36k && prompt_len >= 36000) {
                checked_36k = true;
                const auto pool = cache.anchor_prefix_lens();
                CHECK(pool.size() == 8);
                bool mid_anchor = false;
                for (size_t p : pool) {
                    if (p >= 12288 && p <= 20480) mid_anchor = true;
                }
                CHECK(mid_anchor);
                // Mid-Q5 image-read reasoning-strip probe: new prompt 31,709
                // shares prefix up to ~20,915 then diverges; it must restore a
                // pre-divergence milestone in [12288, 20480], not fall back
                // to 2048.
                constexpr size_t kProbeLen = 31709;
                constexpr size_t kDivergeAt = 20915;
                std::vector<uint32_t> probe(kProbeLen);
                for (size_t i = 0; i < kProbeLen; ++i) {
                    probe[i] = (i < kDivergeAt) ? stream[i]
                                                : uint32_t(0x9E3779B9u + i * 40503u);
                }
                const PrefixAnchorCache::Match pm =
                    cache.peek_longest(probe.data(), probe.size());
                CHECK(pm.hit);
                CHECK(pm.prefix_len >= 12288 && pm.prefix_len <= 20480);
            }
            if (!checked_41k && prompt_len >= 41000) {
                checked_41k = true;
                const auto pool = cache.anchor_prefix_lens();
                CHECK(pool.size() == 8);
                CHECK(pool.front() == 2048);
                CHECK(pool.back() == 40960);
                size_t max_gap = 0;
                for (size_t i = 1; i < pool.size(); ++i) {
                    max_gap = std::max(max_gap, pool[i] - pool[i - 1]);
                }
                CHECK(max_gap <= 10240);
            }
        }
        CHECK(checked_36k && checked_41k);
        // Session continues to 86K; the pool remains stratified (no huge
        // base-to-tail hole) with the earliest anchor retained.
        const auto final_pool = cache.anchor_prefix_lens();
        CHECK(final_pool.size() == 8);
        CHECK(final_pool.front() == 2048);
        CHECK(final_pool.back() >= 81920);
        size_t final_max_gap = 0;
        for (size_t i = 1; i < final_pool.size(); ++i) {
            final_max_gap = std::max(final_max_gap, final_pool[i] - final_pool[i - 1]);
        }
        CHECK(final_max_gap <= 20480);
    }

    section("prefix anchor cache: shorter-branch restore invalidates longer anchors");
    {
        PrefixAnchorOptions o;
        o.max_anchors = 2;
        o.bytes_per_anchor = 64;
        o.use_mlock = false;
        o.alloc_pinned = [](size_t n) -> void* {
            return std::aligned_alloc(64, (n + 63) & ~size_t(63));
        };
        o.free_pinned = [](void* p) { std::free(p); };
        PrefixAnchorCache cache(o);
        MockPrefixState state(64);
        std::string err;
        PrefixStateMeta meta;
        const uint32_t long_seq[] = {1, 2, 3, 4, 5, 6};
        uint64_t id_short = 0, id_long = 0;
        CHECK(cache.capture(state, long_seq, 2, meta, &id_short, err));
        CHECK(cache.capture(state, long_seq, 5, meta, &id_long, err));
        CHECK(cache.stats().anchors_used == 2);
        cache.invalidate_longer(2);
        CHECK(cache.stats().anchors_used == 1);
        // The long anchor must no longer match; shorter remains.
        auto m = cache.match_longest(long_seq, 6);
        CHECK(m.hit && m.prefix_len == 2 && m.anchor_id == id_short);
        CHECK(cache.restore(state, m.anchor_id, err));
        // A previously invalidated slot is reusable without extra alloc.
        uint64_t id_reuse = 0;
        CHECK(cache.capture(state, long_seq, 4, meta, &id_reuse, err));
        CHECK(cache.stats().anchors_used == 2);
    }
    // Destructor should have freed every allocated buffer.
    {
        int allocs = 0, frees = 0;
        PrefixAnchorOptions o;
        o.max_anchors = 2;
        o.bytes_per_anchor = 64;
        o.alloc_pinned = [&](size_t n) -> void* {
            ++allocs;
            return std::aligned_alloc(64, n);
        };
        o.free_pinned = [&](void* p) {
            ++frees;
            std::free(p);
        };
        {
            PrefixAnchorCache c(o);
            MockPrefixState st(64);
            std::string err;
            const uint32_t a[] = {1, 2, 3};
            const uint32_t b[] = {4, 5, 6};
            const uint32_t d[] = {7, 8, 9};
            uint64_t id = 0;
            CHECK(c.capture(st, a, 3, PrefixStateMeta{}, &id, err));
            CHECK(c.capture(st, b, 3, PrefixStateMeta{}, &id, err));
            CHECK(c.capture(st, d, 3, PrefixStateMeta{}, &id, err));  // evict with reuse
            CHECK(allocs == 2);
        }
        CHECK(frees == 2);
    }
}

// ---------------------------------------------------------------------------
// Test: tokenizer (tiktoken.model + optional tokenizer.json)
// ---------------------------------------------------------------------------
void test_tokenizer(const std::string& tik_path, const std::string& json_path) {
    section("tokenizer load (tiktoken.model)");
    Tokenizer tok;
    std::string err;
    CHECK(tok.load_tiktoken_model(tik_path, err));
    CHECK(tok.loaded());
    CHECK(tok.vocab_size() == 248320);
    CHECK(tok.base_vocab_size() == 248044);
    CHECK(tok.special_id("<|im_start|>") == 248045);
    CHECK(tok.special_id("<|im_end|>") == 248046);
    CHECK(tok.special_id("<|endoftext|>") == 248044);
    CHECK(tok.special_id(tag_think_open()) == 248068);
    CHECK(tok.special_id(tag_think_close()) == 248069);
    CHECK(tok.is_special(248068));
    CHECK(!tok.is_special(198));

    section("tokenizer exact token IDs (oracle vectors)");
    CHECK_VEC(tok.encode_segment("\n", false), (std::vector<uint32_t>{198}));
    CHECK_VEC(tok.encode_segment("\n\n", false), (std::vector<uint32_t>{271}));
    CHECK_VEC(tok.encode_segment("assistant\n", false), (std::vector<uint32_t>{74455, 198}));
    CHECK_VEC(tok.encode_segment("Hello world", false), (std::vector<uint32_t>{9419, 1814}));
    CHECK_VEC(tok.encode_segment("Hello, world!\n", false),
              (std::vector<uint32_t>{9419, 11, 1814, 0, 198}));
    CHECK_VEC(tok.encode_segment("The quick brown fox jumps over the lazy dog.", false),
              (std::vector<uint32_t>{760, 3841, 13477, 37550, 33075, 888, 279, 15217, 5388, 13}));
    CHECK_VEC(tok.encode_segment("  spaces   and\t\ttabs\n\nnew lines", false),
              (std::vector<uint32_t>{220, 12258, 256, 321, 197, 3139, 3325, 271, 902, 4965}));
    CHECK_VEC(tok.encode_segment("def add(a: int, b: int) -> int:\n    return a + b\n", false),
              (std::vector<uint32_t>{727, 884, 2784, 25, 514, 11, 292, 25, 514, 8, 1411, 514, 25,
                                     198, 262, 460, 264, 478, 292, 198}));
    CHECK_VEC(tok.encode_segment("it's 100% tested? Yes! 'quoted' NAME_123", false),
              (std::vector<uint32_t>{275, 579, 220, 16, 15, 15, 4, 12152, 30, 7179, 0, 359, 61574,
                                     6, 18544, 62, 16, 17, 18}));
    CHECK_VEC(
        tok.encode_segment("The secret verification passkey for this document is 1234567. "
                           "Remember 1234567.",
                           false),
        (std::vector<uint32_t>{760, 6038, 22188, 1440, 767, 364, 411, 2128, 369, 220, 16, 17, 18,
                               19, 20, 21, 22, 13, 19276, 220, 16, 17, 18, 19, 20, 21, 22, 13}));
    // Unicode \p{N} (No/Nl fractions and numerals) must tokenize as numbers,
    // matching the official Qwen4 tiktoken pretokenizer regex.
    section("tokenizer Unicode \\p{N} classification");
    CHECK_VEC(tok.encode_segment(" \xC2\xBD", false), (std::vector<uint32_t>{220, 25229}));
    CHECK_VEC(tok.encode_segment(" died 4 \xC2\xBD", false),
              (std::vector<uint32_t>{8209, 220, 19, 220, 25229}));
    {
        // Full ctx128K prompt regression versus the official .u32 reference.
        const char* txt_candidates[] = {
            "experiments/launch_bench_20261230/prompts/track1/ctx128K.txt",
            "../experiments/launch_bench_20261230/prompts/track1/ctx128K.txt",
        };
        const char* u32_candidates[] = {
            "experiments/launch_bench_20261230/prompts/track1/ctx128K.u32",
            "../experiments/launch_bench_20261230/prompts/track1/ctx128K.u32",
        };
        for (size_t ci = 0; ci < 2; ++ci) {
            std::ifstream tf(txt_candidates[ci], std::ios::binary);
            std::ifstream uf(u32_candidates[ci], std::ios::binary | std::ios::ate);
            if (!tf.good() || !uf.good()) continue;
            std::string text((std::istreambuf_iterator<char>(tf)),
                             std::istreambuf_iterator<char>());
            const std::streamsize ubytes = uf.tellg();
            uf.seekg(0, std::ios::beg);
            std::vector<uint32_t> ref(size_t(ubytes) / sizeof(uint32_t));
            uf.read(reinterpret_cast<char*>(ref.data()), ubytes);
            // The benchmark .u32 is the official ChatML-rendered prompt:
            // 16-token system+user prefix, raw ctx128K.txt content tokens, then
            // a 7-token assistant-turn suffix.
            static const uint32_t kPrefix[] = {
                248045, 8678, 198, 24342, 286, 4879, 369, 716,
                310, 974, 13, 248046, 198, 248045, 846, 198};
            static const uint32_t kSuffix[] = {
                248046, 198, 248045, 74455, 198, 248068, 248069};
            constexpr size_t kPre = sizeof(kPrefix) / sizeof(kPrefix[0]);
            constexpr size_t kSuf = sizeof(kSuffix) / sizeof(kSuffix[0]);
            const auto got = tok.encode_segment(text, false);
            bool same = ref.size() == got.size() + kPre + kSuf;
            size_t first_bad = 0;
            if (same) {
                for (size_t i = 0; i < kPre; ++i)
                    if (ref[i] != kPrefix[i]) { same = false; first_bad = i; break; }
            }
            if (same) {
                for (size_t i = 0; i < got.size(); ++i)
                    if (got[i] != ref[kPre + i]) { same = false; first_bad = kPre + i; break; }
            }
            if (same) {
                for (size_t i = 0; i < kSuf; ++i)
                    if (ref[kPre + got.size() + i] != kSuffix[i]) {
                        same = false;
                        first_bad = kPre + got.size() + i;
                        break;
                    }
            }
            CHECK(same);
            if (!same) {
                std::printf("  ctx128K mismatch: got=%zu ref=%zu first_bad=%zu\n", got.size(),
                            ref.size(), first_bad);
            } else {
                std::printf("  ctx128K.txt matches official .u32 content (%zu tokens + %zu/%zu)\n",
                            got.size(), kPre, kSuf);
            }
            break;
        }
    }

    section("tokenizer special handling");
    // allow_special=false keeps special-token text as ordinary data.
    const std::vector<uint32_t> plain_special = tok.encode_segment("<|im_end|>", false);
    CHECK(std::find(plain_special.begin(), plain_special.end(), 248046u) == plain_special.end());
    CHECK(tok.decode(plain_special) == "<|im_end|>");
    // allow_special=true encodes protocol scaffolding as control token IDs.
    const std::vector<uint32_t> sp_seg = tok.encode_segment("<|im_start|>assistant\n", true);
    CHECK(!sp_seg.empty() && sp_seg[0] == 248045);
    CHECK(sp_seg.size() >= 3 && sp_seg[sp_seg.size() - 2] == 74455 && sp_seg.back() == 198);
    CHECK(tok.encode_segment(tag_think_open(), true) == std::vector<uint32_t>{248068});
    CHECK(tok.encode_segment(tag_think_close(), true) == std::vector<uint32_t>{248069});
    CHECK(tok.encode_segment(tag_tool_open(), true) == std::vector<uint32_t>{248058});
    CHECK(tok.encode_segment(tag_tool_close(), true) == std::vector<uint32_t>{248059});

    section("tokenizer UTF-8 round-trip + incremental decode");
    const std::vector<std::string> utf8_samples = {
        "caf\xC3\xA9 na\xC3\xAFve \xE2\x80\x94 \xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E",
        "Emoji: \xF0\x9F\x98\x80 \xF0\x9F\x9A\x80 and CJK \xE4\xBD\xA0\xE5\xA5\xBD\xE4\xB8\x96\xE7\x95\x8C",
        "C++20 \342\234\223 100% \302\260C",
    };
    for (const auto& s : utf8_samples) {
        const auto ids = tok.encode_segment(s, false);
        CHECK(!ids.empty());
        CHECK(tok.decode(ids) == s);
        // Incremental decode must be UTF-8 safe for arbitrary token boundaries.
        Tokenizer::IncrementalDecoder dec;
        std::string out;
        for (uint32_t id : ids) {
            const std::string chunk = dec.push_bytes(tok.token_bytes(id), false);
            CHECK(valid_utf8_no_replacement(chunk));
            out += chunk;
        }
        const std::string tail = dec.flush();
        CHECK(valid_utf8_no_replacement(tail));
        out += tail;
        CHECK(out == s);
    }

    if (!json_path.empty() && file_ok(json_path)) {
        section("tokenizer tokenizer.json added_tokens + JSON-only BPE fallback");
        Tokenizer tj;
        CHECK(tj.load_tokenizer_json(json_path, err));
        CHECK(tj.loaded());
        CHECK(tj.vocab_size() == 248320);
        CHECK(tj.special_id("<|im_start|>") == 248045);
        CHECK(tj.special_id(tag_think_open()) == 248068);
        CHECK_VEC(tj.encode_segment("Hello world", false), (std::vector<uint32_t>{9419, 1814}));
        CHECK_VEC(tj.encode_segment("Hello, world!\n", false),
                  (std::vector<uint32_t>{9419, 11, 1814, 0, 198}));
        CHECK_VEC(tj.encode_segment("\n\n", false), (std::vector<uint32_t>{271}));
        CHECK_VEC(tj.encode_segment(
                      "The secret verification passkey for this document is 1234567. Remember 1234567.",
                      false),
                  (std::vector<uint32_t>{760, 6038, 22188, 1440, 767, 364, 411, 2128, 369, 220, 16,
                                         17, 18, 19, 20, 21, 22, 13, 19276, 220, 16, 17, 18, 19, 20,
                                         21, 22, 13}));
        const auto ids = tj.encode_segment(utf8_samples[1], false);
        CHECK(tj.decode(ids) == utf8_samples[1]);
    } else {
        std::printf("  (skipping tokenizer.json fallback test: file not found)\n");
    }
}

// ---------------------------------------------------------------------------
// Test: ChatML template
// ---------------------------------------------------------------------------
void test_chat_template(Tokenizer& tok) {
    section("chat template: reasoning_effort off/high exact IDs");
    std::string err;
    std::vector<Tokenizer::ChatMessage> msgs;
    {
        Tokenizer::ChatMessage u;
        u.role = "user";
        u.content.push_back({"hi", false});
        msgs.push_back(u);
    }
    const std::vector<Json> no_tools;
    std::vector<uint32_t> ids_off, ids_high;
    Tokenizer::ChatOptions opts;
    opts.has_reasoning_effort = true;
    opts.reasoning_effort = "off";
    CHECK(tok.build_chat_prompt(msgs, no_tools, opts, ids_off, err));
    CHECK_VEC(ids_off,
              (std::vector<uint32_t>{248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13,
                                     248046, 198, 248045, 846, 198, 5834, 248046, 198, 248045,
                                     74455, 198, 248068, 248069}));
    CHECK(ids_off.size() == 24);

    Tokenizer::ChatOptions opts_high;
    CHECK(tok.build_chat_prompt(msgs, no_tools, opts_high, ids_high, err));
    CHECK_VEC(ids_high,
              (std::vector<uint32_t>{248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13,
                                     248046, 198, 248045, 846, 198, 5834, 248046, 198, 248045,
                                     74455, 198, 248068}));
    CHECK(ids_high.size() == 23);

    section("chat template: thinking control resolution");
    {
        Tokenizer::ChatOptions o;
        o.has_enable_thinking = true;
        o.enable_thinking = false;
        std::string eff;
        CHECK(Tokenizer::resolve_reasoning_effort(o, eff, err) && eff == "off");
        o.has_reasoning_effort = true;
        o.reasoning_effort = "high";
        CHECK(!Tokenizer::resolve_reasoning_effort(o, eff, err));  // conflict
        o.enable_thinking = true;
        CHECK(Tokenizer::resolve_reasoning_effort(o, eff, err) && eff == "high");
        o.reasoning_effort = "off";
        CHECK(!Tokenizer::resolve_reasoning_effort(o, eff, err));  // conflict
        Tokenizer::ChatOptions bad;
        bad.has_reasoning_effort = true;
        bad.reasoning_effort = "turbo";
        CHECK(!Tokenizer::resolve_reasoning_effort(bad, eff, err));
        Tokenizer::ChatOptions def;
        CHECK(Tokenizer::resolve_reasoning_effort(def, eff, err) && eff == "high");
    }

    section("chat template: tools block exact length/tail");
    {
        Json tool;
        std::string perr;
        const std::string tool_json =
            R"({"type":"function","function":{"name":"get_weather","description":"Weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}})";
        CHECK(parse_json(tool_json, tool, perr));
        Json tools_array = Json::array();
        tools_array.push_back(tool);
        std::vector<Json> tools;
        CHECK(Tokenizer::normalize_tools(&tools_array, tools, err));
        CHECK(tools.size() == 1);
        // Bare function schema is wrapped as {"type":"function","function":...}.
        Json bare = Json::object();
        bare.set("name", Json::str("f"));
        Json bare_arr = Json::array();
        bare_arr.push_back(bare);
        std::vector<Json> bare_tools;
        CHECK(Tokenizer::normalize_tools(&bare_arr, bare_tools, err));
        CHECK(bare_tools.size() == 1);
        CHECK(bare_tools[0].get_string("type") == "function");
        CHECK(bare_tools[0].find("function")->get_string("name") == "f");
        std::vector<Tokenizer::ChatMessage> tmsgs;
        Tokenizer::ChatMessage u;
        u.role = "user";
        u.content.push_back({"weather in Paris", false});
        tmsgs.push_back(u);
        std::vector<uint32_t> tids;
        Tokenizer::ChatOptions o;  // high
        CHECK(tok.build_chat_prompt(tmsgs, tools, o, tids, err));
        CHECK(tids.size() == 164);
        CHECK(tids[0] == 248045);
        const std::vector<uint32_t> want_tail = {303, 11751, 248046, 198, 248045, 74455, 198, 248068};
        CHECK(tids.size() >= want_tail.size());
        CHECK_VEC(std::vector<uint32_t>(tids.end() - want_tail.size(), tids.end()), want_tail);
        const std::string decoded = tok.decode(tids);
        // Python json.dumps(ensure_ascii=False) spacing preserved in tools block.
        CHECK(decoded.find("\"description\": \"Weather\"") != std::string::npos);
        CHECK(decoded.find("<function={function-name}>") != std::string::npos);
    }

    section("chat template: history tool calls, content trim, tool reorder");
    {
        // Tool call history + tool message.
        Tokenizer::ChatMessage u1;
        u1.role = "user";
        u1.content.push_back({"weather in Paris", false});
        Tokenizer::ChatMessage a1;
        a1.role = "assistant";
        a1.reasoning_content = "  why  ";
        a1.content.push_back({"  answer  ", false});
        Tokenizer::ChatMessage::ToolCall tc;
        tc.id = "call_1";
        tc.name = "get_weather";
        tc.arguments_json = "{\"city\":\"Paris\"}";
        a1.tool_calls.push_back(tc);
        Tokenizer::ChatMessage t1;
        t1.role = "tool";
        t1.tool_call_id = "call_1";
        t1.content.push_back({"sunny 21C", false});
        Tokenizer::ChatMessage u2;
        u2.role = "user";
        u2.content.push_back({"thanks", false});
        std::vector<Tokenizer::ChatMessage> hmsgs = {u1, a1, t1, u2};
        std::vector<uint32_t> hids;
        Tokenizer::ChatOptions o;
        // This block checks canonical rendering/trimming with historical
        // reasoning retained (the Qwen4 chat_template default).
        o.preserve_thinking = true;
        CHECK(tok.build_chat_prompt(hmsgs, {}, o, hids, err));
        const std::string text = tok.decode(hids);
        // reasoning_content was stripped ("why", not "  why  ").
        CHECK(text.find(tag_think_open() + "why" + tag_think_close()) != std::string::npos);
        CHECK(text.find("  why  ") == std::string::npos);
        // assistant content trimmed.
        CHECK(text.find(tag_think_close() + "answer" + tag_tool_open()) != std::string::npos);
        CHECK(text.find("  answer  ") == std::string::npos);
        // canonical tool call markup.
        CHECK(text.find(tag_tool_open() + "\n<function=get_weather>\n<parameter=city>\nParis\n"
                                        "</parameter>\n</function>\n" +
                       tag_tool_close()) != std::string::npos);
        // tool role renders extra newline before <|im_end|>.
        CHECK(text.find("<|im_start|>tool\nsunny 21C\n<|im_end|>\n") != std::string::npos);

        // preserve_thinking=false clears historical assistant reasoning before last user.
        std::vector<uint32_t> hids_np;
        Tokenizer::ChatOptions onp;
        onp.preserve_thinking = false;
        CHECK(tok.build_chat_prompt(hmsgs, {}, onp, hids_np, err));
        const std::string text_np = tok.decode(hids_np);
        CHECK(text_np.find(tag_think_open() + "why") == std::string::npos);
        CHECK(text_np.find(tag_think_open() + tag_think_close()) != std::string::npos);

        // Qwen4 GGUF tokenizer.chat_template default:
        //   {%- set preserve_thinking = preserve_thinking | default(true) -%}
        // Historical reasoning before the last user turn is preserved by
        // default (root-cause fix for multi-turn thinking collapse and
        // prefix-cache continuity).
        Tokenizer::ChatOptions odef;
        CHECK(odef.preserve_thinking);
        std::vector<uint32_t> hids_def;
        CHECK(tok.build_chat_prompt(hmsgs, {}, odef, hids_def, err));
        const std::string text_def = tok.decode(hids_def);
        CHECK(text_def.find(tag_think_open() + "why" + tag_think_close()) !=
              std::string::npos);

        // parse_chat_request_controls: default true; explicit top-level and
        // chat_template_kwargs false remain honored.
        {
            Json empty_body = Json::object();
            Tokenizer::ChatOptions pco;
            CHECK(Tokenizer::parse_chat_request_controls(empty_body, pco, err));
            CHECK(pco.preserve_thinking);
            Json false_body = Json::object();
            false_body.set("preserve_thinking", Json::boolean(false));
            CHECK(Tokenizer::parse_chat_request_controls(false_body, pco, err));
            CHECK(!pco.preserve_thinking);
            Json kw_body = Json::object();
            Json kw = Json::object();
            kw.set("preserve_thinking", Json::boolean(false));
            kw_body.set("chat_template_kwargs", std::move(kw));
            CHECK(Tokenizer::parse_chat_request_controls(kw_body, pco, err));
            CHECK(!pco.preserve_thinking);
        }

        Tokenizer::ChatMessage a_post;
        a_post.role = "assistant";
        a_post.reasoning_content = "active loop thought";
        a_post.content.push_back({"calling tool", false});
        Tokenizer::ChatMessage::ToolCall tcl;
        tcl.id = "call_loop";
        tcl.name = "get_weather";
        tcl.arguments_json = "{\"city\":\"Paris\"}";
        a_post.tool_calls.push_back(tcl);
        Tokenizer::ChatMessage t_post;
        t_post.role = "tool";
        t_post.tool_call_id = "call_loop";
        t_post.content.push_back({"21C", false});
        std::vector<Tokenizer::ChatMessage> loop_msgs = {u1, a1, t1, u2, a_post, t_post};
        Tokenizer::ChatOptions opts_strip;
        opts_strip.preserve_thinking = false;
        std::vector<uint32_t> loop_ids;
        CHECK(tok.build_chat_prompt(loop_msgs, {}, opts_strip, loop_ids, err));
        const std::string loop_text = tok.decode(loop_ids);
        CHECK(loop_text.find("why") == std::string::npos);
        CHECK(loop_text.find(tag_think_open() + "active loop thought" +
                             tag_think_close()) != std::string::npos);
        // Default preserves all historical reasoning.
        std::vector<uint32_t> keep_ids;
        CHECK(tok.build_chat_prompt(loop_msgs, {}, odef, keep_ids, err));
        const std::string keep_text = tok.decode(keep_ids);
        CHECK(keep_text.find(tag_think_open() + "why" + tag_think_close()) !=
              std::string::npos);
        CHECK(keep_text.find(tag_think_open() + "active loop thought" +
                             tag_think_close()) != std::string::npos);

        // Tool-result reordering by assistant tool_calls order.
        Tokenizer::ChatMessage a2;
        a2.role = "assistant";
        a2.content.push_back({"", false});
        Tokenizer::ChatMessage::ToolCall tca;
        tca.id = "id_a";
        tca.name = "fa";
        tca.arguments_json = "{}";
        Tokenizer::ChatMessage::ToolCall tcb;
        tcb.id = "id_b";
        tcb.name = "fb";
        tcb.arguments_json = "{}";
        a2.tool_calls = {tca, tcb};
        Tokenizer::ChatMessage tr_b;
        tr_b.role = "tool";
        tr_b.tool_call_id = "id_b";
        tr_b.content.push_back({"RESULT_B", false});
        Tokenizer::ChatMessage tr_a;
        tr_a.role = "tool";
        tr_a.tool_call_id = "id_a";
        tr_a.content.push_back({"RESULT_A", false});
        std::vector<Tokenizer::ChatMessage> rmsgs = {u1, a2, tr_b, tr_a, u2};
        std::vector<uint32_t> rids;
        CHECK(tok.build_chat_prompt(rmsgs, {}, o, rids, err));
        const std::string rtext = tok.decode(rids);
        const size_t pa = rtext.find("RESULT_A");
        const size_t pb = rtext.find("RESULT_B");
        CHECK(pa != std::string::npos && pb != std::string::npos && pa < pb);

        // Invalid assistant tool arguments JSON must error (strict_arguments).
        Tokenizer::ChatMessage a_bad;
        a_bad.role = "assistant";
        a_bad.content.push_back({"x", false});
        Tokenizer::ChatMessage::ToolCall bad_tc;
        bad_tc.name = "f";
        bad_tc.arguments_json = "{broken";
        a_bad.tool_calls.push_back(bad_tc);
        std::vector<Tokenizer::ChatMessage> bad_msgs = {u1, a_bad, u2};
        std::vector<uint32_t> bad_ids;
        CHECK(!tok.build_chat_prompt(bad_msgs, {}, o, bad_ids, err));
    }

    section("chat template: multi-turn tools + tool_calls + tool result (Qwen4 exact)");
    {
        Json tools_json;
        std::string perr;
        CHECK(parse_json(
            R"([{"type":"function","function":{"name":"shell","description":"Run a shell command","parameters":{"type":"object","properties":{"command":{"type":"string"},"workdir":{"type":"string"}},"required":["command"]}}}])",
            tools_json, perr));
        std::vector<Json> tools;
        CHECK(Tokenizer::normalize_tools(&tools_json, tools, err));
        Tokenizer::ChatMessage usr;
        usr.role = "user";
        usr.content.push_back(
            {"write a Penumbra-style grab and hold system; inspect the existing code first", false});
        Tokenizer::ChatOptions o;
        std::vector<uint32_t> p1;
        CHECK(tok.build_chat_prompt({usr}, tools, o, p1, err));

        Tokenizer::ChatMessage asst;
        asst.role = "assistant";
        asst.reasoning_content = "Need to find the existing grab system.";
        asst.content.push_back({"Checking the repo.", false});
        Tokenizer::ChatMessage::ToolCall tc;
        tc.id = "call_grabbable_0";
        tc.name = "shell";
        tc.arguments_json =
            "{\"command\":\"find . -name grabbable.gd | head -20\","
            "\"workdir\":\"/workspace/project\"}";
        asst.tool_calls.push_back(tc);
        Tokenizer::ChatMessage tr;
        tr.role = "tool";
        tr.tool_call_id = "call_grabbable_0";
        tr.content.push_back({"game/scripts/core/grabbable.gd\n", false});
        std::vector<uint32_t> p2;
        CHECK(tok.build_chat_prompt({usr, asst, tr}, tools, o, p2, err));
        CHECK(p2.size() > p1.size());
        // Turn 1's full prompt must be a token-exact prefix of Turn 2's prompt:
        // this is what lets an O8 full-prompt anchor hit across tool turns.
        CHECK(std::equal(p1.begin(), p1.end(), p2.begin()));

        const std::string text2 = tok.decode(p2);
        // Tool schemas render with Python json.dumps(ensure_ascii=False) spacing.
        CHECK(text2.find("\"name\": \"shell\"") != std::string::npos);
        CHECK(text2.find("\"required\": [\"command\"]") != std::string::npos);
        // Assistant turn: tight think block + trimmed content + canonical tool_call.
        const std::string want_asst =
            "<|im_start|>assistant\n" + tag_think_open() +
            "Need to find the existing grab system." + tag_think_close() +
            "Checking the repo." + tag_tool_open() + "\n<function=shell>\n" +
            "<parameter=command>\nfind . -name grabbable.gd | head -20\n</parameter>\n"
            "<parameter=workdir>\n/workspace/project\n</parameter>\n"
            "</function>\n" + tag_tool_close() + "<|im_end|>\n";
        CHECK(text2.find(want_asst) != std::string::npos);
        // Tool result: exact Qwen4 role=tool wrapper. Legacy <tool_response>
        // tags are no longer used by Qwen4ChatEncoder._render_tool, and ids are
        // not rendered.
        CHECK(text2.find("<|im_start|>tool\ngame/scripts/core/grabbable.gd\n\n<|im_end|>\n") !=
              std::string::npos);
        CHECK(text2.find("<tool_response>") == std::string::npos);
        CHECK(text2.find("call_grabbable_0") == std::string::npos);

        // Empty assistant content/reasoning renders an empty tight think block
        // directly followed by the tool call.
        Tokenizer::ChatMessage asst_empty;
        asst_empty.role = "assistant";
        Tokenizer::ChatMessage::ToolCall tc2;
        tc2.id = "call_x";
        tc2.name = "shell";
        tc2.arguments_json = "{\"command\":\"ls\"}";
        asst_empty.tool_calls.push_back(tc2);
        std::vector<uint32_t> p3;
        CHECK(tok.build_chat_prompt({usr, asst_empty}, tools, o, p3, err));
        const std::string text3 = tok.decode(p3);
        CHECK(text3.find("<|im_start|>assistant\n" + tag_think_open() + tag_think_close() +
                         tag_tool_open() + "\n<function=shell>\n<parameter=command>\nls\n"
                         "</parameter>\n</function>\n" + tag_tool_close() + "<|im_end|>\n") !=
              std::string::npos);
    }

    section("chat template: message JSON parsing + controls");
    {
        Json msgs_json;
        std::string perr;
        CHECK(parse_json(
            R"([{"role":"developer","content":"sys"},{"role":"user","content":[{"type":"text","text":"hi"}]},{"role":"assistant","reasoning":"r","content":null}])",
            msgs_json, perr));
        std::vector<Tokenizer::ChatMessage> parsed;
        CHECK(Tokenizer::parse_chat_messages(msgs_json, parsed, err));
        CHECK(parsed.size() == 3);
        CHECK(parsed[0].role == "system" && parsed[0].content.size() == 1 &&
              parsed[0].content[0].text == "sys");
        CHECK(parsed[1].content.size() == 1 && parsed[1].content[0].text == "hi");
        CHECK(parsed[2].reasoning_content == "r");
        Json bad_role;
        CHECK(parse_json(R"([{"role":"alien","content":"x"}])", bad_role, perr));
        CHECK(!Tokenizer::parse_chat_messages(bad_role, parsed, err));
        Json body;
        const char* kws_json = R"({"chat_template_kwargs":{"enable_thinking":false}})";
        CHECK(parse_json(kws_json, body, perr));
        Tokenizer::ChatOptions copts;
        CHECK(Tokenizer::parse_chat_request_controls(body, copts, err));
        CHECK(copts.has_enable_thinking && !copts.enable_thinking);
        std::string eff;
        CHECK(Tokenizer::resolve_reasoning_effort(copts, eff, err) && eff == "off");
    }
}

// ---------------------------------------------------------------------------
// Test: assistant response streaming parser
// ---------------------------------------------------------------------------
void test_response_parser(Tokenizer& tok) {
    section("response parser: reasoning/content split + UTF-8 chunking");
    {
        const std::string body = tag_think_open() + "Let me think. " + tag_think_close() + "Hello " +
                                 "\xE4\xBD\xA0\xE5\xA5\xBD";
        AssistantResponseParser parser(true);
        std::vector<Tokenizer::StreamDelta> deltas;
        // Feed in tiny byte chunks so multi-byte UTF-8 + markers split.
        for (size_t i = 0; i < body.size(); i += 2) {
            parser.feed_text(body.substr(i, std::min<size_t>(2, body.size() - i)), deltas);
        }
        parser.finish(deltas);
        std::string reasoning, content;
        for (const auto& d : deltas) {
            CHECK(valid_utf8_no_replacement(d.reasoning));
            CHECK(valid_utf8_no_replacement(d.content));
            reasoning += d.reasoning;
            content += d.content;
        }
        CHECK(reasoning == "Let me think. ");
        CHECK(content == "Hello \xE4\xBD\xA0\xE5\xA5\xBD");
        CHECK(parser.saw_think_close());

        auto full = AssistantResponseParser::parse_full_text(tok, body, true);
        CHECK(full.reasoning == "Let me think. ");
        CHECK(full.content == "Hello \xE4\xBD\xA0\xE5\xA5\xBD");
        CHECK(full.tool_calls.empty());
    }

    section("response parser: token-id stream with control IDs");
    {
        std::vector<uint32_t> ids;
        const auto r = tok.encode_segment("Reasoning step", false);
        ids.insert(ids.end(), r.begin(), r.end());
        ids.push_back(248069);  // close
        const auto c = tok.encode_segment("Answer", false);
        ids.insert(ids.end(), c.begin(), c.end());
        ids.push_back(248046);  // EOS
        auto full = AssistantResponseParser::parse_full(tok, ids, true);
        CHECK(full.reasoning == "Reasoning step");
        CHECK(full.content == "Answer");
        CHECK(full.tool_calls.empty());

        // Thinking off: prompt already pre-filled both tags; body starts directly.
        std::vector<uint32_t> off_ids = {248069};  // tolerate duplicated prefilled close
        const auto c2 = tok.encode_segment("Direct answer", false);
        off_ids.insert(off_ids.end(), c2.begin(), c2.end());
        auto full2 = AssistantResponseParser::parse_full(tok, off_ids, false);
        CHECK(full2.reasoning.empty());
        CHECK(full2.content == "Direct answer");
    }

    section("response parser: tool call emitted without closing think");
    {
        const std::string inner =
            "\n<function=shell>\n"
            "<parameter=command>\nls -la\n</parameter>\n"
            "</function>\n";
        const std::string body = "Still thinking about the edit." + tag_tool_open() + inner +
                                 tag_tool_close();
        // Byte-at-a-time streaming must recover the call cleanly (markers and
        // UTF-8 split arbitrarily).
        AssistantResponseParser p(true);
        p.set_strict_tool_calls(true);
        p.set_allowed_tool_names({"shell"});
        std::vector<Tokenizer::StreamDelta> deltas;
        for (char ch : body) {
            std::string one(1, ch);
            p.feed_text(one, deltas);
        }
        p.finish(deltas);
        std::string reasoning, content;
        std::vector<Tokenizer::ToolCallResult> calls;
        for (const auto& d : deltas) {
            reasoning += d.reasoning;
            content += d.content;
            for (const auto& c : d.tool_calls) calls.push_back(c);
        }
        CHECK(reasoning == "Still thinking about the edit.");
        CHECK(content.empty());
        CHECK(calls.size() == 1 && calls[0].name == "shell");
        CHECK(calls[0].arguments.get_string("command") == "ls -la");
        CHECK(!p.malformed_tool_call());
        CHECK(!p.saw_think_close());
        CHECK(p.saw_tool_call());
        // With tools disabled the marker stays reasoning text (unchanged).
        AssistantResponseParser dis(true);
        dis.set_tool_calls_disabled(true);
        std::vector<Tokenizer::StreamDelta> dd;
        dis.feed_text(body, dd);
        dis.finish(dd);
        std::string droot;
        size_t dcalls = 0;
        for (const auto& d : dd) {
            droot += d.reasoning;
            dcalls += d.tool_calls.size();
        }
        CHECK(dcalls == 0);
        CHECK(droot.find(tag_tool_open()) != std::string::npos);
    }

    section("response parser: tool call markup + OpenAI JSON args");
    {
        const std::string inner =
            "\n<function=get_weather>\n"
            "<parameter=city>\nParis\n</parameter>\n"
            "<parameter=days>\n3\n</parameter>\n"
            "<parameter=note>\nplain text value\n</parameter>\n"
            "<parameter=opts>\n{\"units\": \"celsius\", \"alerts\": true}\n</parameter>\n"
            "</function>\n";
        Tokenizer::ToolCallResult tc;
        std::string err;
        CHECK(Tokenizer::parse_tool_call_markup(inner, 0, tc, err));
        CHECK(tc.id == "call_0");
        CHECK(tc.name == "get_weather");
        CHECK(tc.arguments.is_object());
        CHECK(tc.arguments.get_string("city") == "Paris");
        CHECK(tc.arguments.get_int("days") == 3);
        CHECK(tc.arguments.get_string("note") == "plain text value");
        const Json* opts = tc.arguments.find("opts");
        CHECK(opts && opts->is_object() && opts->get_string("units") == "celsius" &&
              opts->get_bool("alerts"));
        // Ordered keys preserved.
        CHECK(tc.arguments.obj.size() == 4 && tc.arguments.obj[0].first == "city" &&
              tc.arguments.obj[3].first == "opts");
        CHECK(parse_json(tc.arguments_json, tc.arguments, err));

        // Full token stream: content + special <tool_call> + data + </tool_call> + EOS.
        std::vector<uint32_t> ids;
        const auto pre = tok.encode_segment("Checking.\n", false);
        ids.insert(ids.end(), pre.begin(), pre.end());
        ids.push_back(248058);  // <tool_call>
        const auto body_ids = tok.encode_segment(inner, false);
        ids.insert(ids.end(), body_ids.begin(), body_ids.end());
        ids.push_back(248059);  // </tool_call>
        ids.push_back(248046);
        auto full = AssistantResponseParser::parse_full(tok, ids, false);
        CHECK(full.content == "Checking.\n");
        CHECK(full.tool_calls.size() == 1);
        CHECK(full.tool_calls[0].name == "get_weather");
        CHECK(full.tool_calls[0].arguments.get_string("city") == "Paris");
        CHECK(full.tool_calls[0].arguments.get_int("days") == 3);

        // Streaming parse produces the same tool call.
        AssistantResponseParser parser(false);
        std::vector<Tokenizer::StreamDelta> deltas;
        for (uint32_t id : ids) parser.feed_token(tok, id, deltas);
        parser.finish(deltas);
        std::string content;
        std::vector<Tokenizer::ToolCallResult> calls;
        for (const auto& d : deltas) {
            content += d.content;
            for (const auto& c : d.tool_calls) calls.push_back(c);
        }
        CHECK(content == "Checking.\n");
        CHECK(calls.size() == 1 && calls[0].name == "get_weather");
        CHECK(calls[0].arguments.get_string("city") == "Paris");

        // Two back-to-back tool calls.
        std::vector<uint32_t> two = {248058};
        const auto a = tok.encode_segment(inner, false);
        two.insert(two.end(), a.begin(), a.end());
        two.push_back(248059);
        two.push_back(248058);
        const auto b = tok.encode_segment(inner, false);
        two.insert(two.end(), b.begin(), b.end());
        two.push_back(248059);
        auto full2 = AssistantResponseParser::parse_full(tok, two, false);
        CHECK(full2.tool_calls.size() == 2);
        CHECK(full2.tool_calls[0].id == "call_0" && full2.tool_calls[1].id == "call_1");
    }

    section("response parser: tool call whitespace, nested tags, strict validation, chunk splits");
    {
        // Whitespace/CRLF variant with a literal "</parameter>" inside a
        // quoted shell value: parsing must use the closing tag boundary.
        const std::string inner =
            " \r\n<function=shell>  \r\n"
            "<parameter=command>\r\n"
            "printf 'x</parameter>y' && echo ok\r\n"
            "</parameter>\r\n"
            "<parameter=workdir>  \r\n"
            "/workspace/project\r\n"
            "</parameter>\r\n"
            "</function>\r\n ";
        Tokenizer::ToolCallResult tc;
        std::string err;
        CHECK(Tokenizer::parse_tool_call_markup(inner, 0, tc, err));
        CHECK(tc.name == "shell");
        CHECK(tc.arguments.get_string("command") == "printf 'x</parameter>y' && echo ok");
        CHECK(tc.arguments.get_string("workdir") == "/workspace/project");

        // Structurally valid but undeclared tool names and malformed names are
        // rejected by strict validation; strict mode suppresses fallback text.
        const std::string bad_markup =
            "\n<function=ssh -o BatchMode=yes user@host \"ls\"\n</parameter>\n</function>\n";
        const std::string bad_doc = "Checking:" + tag_tool_open() + bad_markup + tag_tool_close();
        {
            AssistantResponseParser p(false);
            p.set_strict_tool_calls(true);
            p.set_allowed_tool_names({"shell"});
            std::vector<Tokenizer::StreamDelta> deltas;
            p.feed_text(bad_doc, deltas);
            p.finish(deltas);
            std::string content;
            std::vector<Tokenizer::ToolCallResult> calls;
            for (const auto& d : deltas) {
                content += d.content;
                for (const auto& c : d.tool_calls) calls.push_back(c);
            }
            CHECK(p.malformed_tool_call());
            CHECK(!p.error().empty());
            CHECK(content == "Checking:");  // malformed tool text suppressed in strict mode
            CHECK(calls.empty());
        }
        {
            const std::string other_doc = tag_tool_open() +
                "\n<function=other_tool>\n<parameter=x>\n1\n</parameter>\n</function>\n" +
                tag_tool_close();
            AssistantResponseParser p(false);
            p.set_strict_tool_calls(true);
            p.set_allowed_tool_names({"shell"});
            std::vector<Tokenizer::StreamDelta> deltas;
            p.feed_text(other_doc, deltas);
            p.finish(deltas);
            std::string content;
            std::vector<Tokenizer::ToolCallResult> calls;
            for (const auto& d : deltas) {
                content += d.content;
                for (const auto& c : d.tool_calls) calls.push_back(c);
            }
            CHECK(p.malformed_tool_call());
            CHECK(content.empty());
            CHECK(calls.empty());
            // Non-strict mode preserves the legacy literal-content fallback
            // for malformed markup.
            AssistantResponseParser legacy(false);
            std::vector<Tokenizer::StreamDelta> ld;
            legacy.feed_text(bad_doc, ld);
            legacy.finish(ld);
            std::string lcontent;
            for (const auto& d : ld) lcontent += d.content;
            CHECK(legacy.malformed_tool_call());
            CHECK(lcontent.find("<tool_call>") != std::string::npos);
        }
        {
            // Valid whitespace/CRLF tool call fed one byte at a time (all
            // marker and parameter boundaries split).
            const std::string doc = "Checking:" + tag_tool_open() + inner + tag_tool_close();
            AssistantResponseParser p(false);
            p.set_strict_tool_calls(true);
            p.set_allowed_tool_names({"shell"});
            std::vector<Tokenizer::StreamDelta> deltas;
            for (char ch : doc) {
                std::string one(1, ch);
                p.feed_text(one, deltas);
            }
            p.finish(deltas);
            std::string content;
            std::vector<Tokenizer::ToolCallResult> calls;
            for (const auto& d : deltas) {
                content += d.content;
                for (const auto& c : d.tool_calls) calls.push_back(c);
            }
            CHECK(!p.malformed_tool_call());
            CHECK(content == "Checking:");
            CHECK(calls.size() == 1 && calls[0].name == "shell");
            CHECK(calls[0].arguments.get_string("command") ==
                  "printf 'x</parameter>y' && echo ok");
            CHECK(calls[0].arguments.get_string("workdir") == "/workspace/project");
        }
        {
            // Unterminated tool call at end of generation.
            const std::string doc =
                "Checking:" + tag_tool_open() + "\n<function=shell>\n<parameter=command>\nls\n";
            AssistantResponseParser p(false);
            p.set_strict_tool_calls(true);
            p.set_allowed_tool_names({"shell"});
            std::vector<Tokenizer::StreamDelta> deltas;
            p.feed_text(doc, deltas);
            p.finish(deltas);
            std::string content;
            for (const auto& d : deltas) content += d.content;
            CHECK(p.malformed_tool_call());
            CHECK(content == "Checking:");
        }
    }
}

// ---------------------------------------------------------------------------
// Test: HTTP framing helpers + live loopback server
// ---------------------------------------------------------------------------
void test_http_framing() {
    section("HTTP chunk/SSE framing helpers");
    const std::string payload = "data: {\"ok\":true}\n\n";
    const std::string chunk = encode_http_chunk(payload);
    char hexbuf[32];
    std::snprintf(hexbuf, sizeof(hexbuf), "%zx\r\n", payload.size());
    CHECK(chunk == std::string(hexbuf) + payload + "\r\n");
    CHECK(chunk.size() == payload.size() + std::string(hexbuf).size() + 2);

    // ChunkedWriter exact framing.
    StringSink sink;
    ChunkedWriter cw(sink);
    CHECK(cw.write_chunk("abc"));
    CHECK(cw.write_chunk("defgh"));
    CHECK(cw.finish());
    CHECK(cw.finished());
    CHECK(!cw.write_chunk("late"));
    CHECK(sink.str() == "3\r\nabc\r\n5\r\ndefgh\r\n0\r\n\r\n");
    std::string decoded;
    size_t consumed = 0;
    std::string err;
    CHECK(decode_chunked_body(sink.str(), decoded, consumed, err));
    CHECK(decoded == "abcdefgh");
    CHECK(consumed == sink.str().size());

    // HttpResponder SSE framing through StringSink.
    {
        StringSink s;
        HttpResponder r(s);
        CHECK(r.start_sse(200));
        CHECK(r.streaming() && r.responded());
        Json j = Json::object();
        j.set("a", Json::integer(1));
        CHECK(r.write_sse_json(j));
        CHECK(r.write_sse_done());
        CHECK(r.end_stream());
        const std::string& raw = s.str();
        CHECK(raw.rfind("HTTP/1.1 200 OK\r\n", 0) == 0);
        CHECK(raw.find("Content-Type: text/event-stream; charset=utf-8\r\n") != std::string::npos);
        CHECK(raw.find("Transfer-Encoding: chunked\r\n") != std::string::npos);
        CHECK(raw.find("Cache-Control: no-cache\r\n") != std::string::npos);
        CHECK(raw.find("Access-Control-Allow-Origin") == std::string::npos);
        CHECK(raw.find("Vary: Origin") == std::string::npos);
        const size_t hpos = raw.find("\r\n\r\n");
        CHECK(hpos != std::string::npos);
        std::string body;
        size_t c2 = 0;
        CHECK(decode_chunked_body(std::string_view(raw).substr(hpos + 4), body, c2, err));
        CHECK(body == "data: {\"a\":1}\n\ndata: [DONE]\n\n");
    }

    section("CORS headers: disabled by default (opt-in only)");
    {
        auto has_no_cors = [](const std::string& raw, const std::string& head) {
            return raw.rfind(head, 0) == 0 &&
                   raw.find("Access-Control-Allow-Origin") == std::string::npos &&
                   raw.find("Access-Control-Allow-Methods") == std::string::npos &&
                   raw.find("Access-Control-Allow-Headers") == std::string::npos &&
                   raw.find("Access-Control-Max-Age") == std::string::npos &&
                   raw.find("Vary: Origin") == std::string::npos;
        };
        {
            StringSink s;
            HttpResponder r(s);
            CHECK(r.send_no_content());
            CHECK(r.responded() && !r.streaming());
            const std::string& raw = s.str();
            CHECK(has_no_cors(raw, "HTTP/1.1 204 No Content\r\n"));
            CHECK(raw.find("Content-Length") == std::string::npos);
            const size_t hpos = raw.find("\r\n\r\n");
            CHECK(hpos != std::string::npos && hpos + 4 == raw.size());
        }
        {
            StringSink s;
            HttpResponder r(s);
            Json j = Json::object();
            j.set("ok", Json::boolean(true));
            CHECK(r.send_json(200, j));
            CHECK(has_no_cors(s.str(), "HTTP/1.1 200 OK\r\n"));
        }
        {
            StringSink s;
            HttpResponder r(s);
            CHECK(r.send_text(200, "hello"));
            CHECK(has_no_cors(s.str(), "HTTP/1.1 200 OK\r\n"));
        }
        {
            StringSink s;
            HttpResponder r(s);
            CHECK(r.send_error(400, "bad"));
            CHECK(has_no_cors(s.str(), "HTTP/1.1 400 Bad Request\r\n"));
        }
        // Opt-in exact origin: emit only for matching Origin (or no Origin).
        {
            StringSink s;
            HttpResponder r(s, "https://allowed.example", "https://allowed.example");
            Json j = Json::object();
            j.set("ok", Json::boolean(true));
            CHECK(r.send_json(200, j));
            const std::string& raw = s.str();
            CHECK(raw.find("Access-Control-Allow-Origin: https://allowed.example\r\n") !=
                  std::string::npos);
            CHECK(raw.find("Vary: Origin\r\n") != std::string::npos);
        }
        {
            StringSink s;
            HttpResponder r(s, "https://allowed.example", "https://evil.example");
            Json j = Json::object();
            j.set("ok", Json::boolean(true));
            CHECK(r.send_json(200, j));
            const std::string& raw = s.str();
            CHECK(raw.find("Access-Control-Allow-Origin") == std::string::npos);
            CHECK(raw.find("Vary: Origin\r\n") != std::string::npos);
        }
        // Explicit wildcard opt-in emits '*' plus preflight allow headers.
        {
            StringSink s;
            HttpResponder r(s, "*", "https://any.example");
            CHECK(r.send_no_content());
            const std::string& raw = s.str();
            CHECK(raw.rfind("HTTP/1.1 204 No Content\r\n", 0) == 0);
            CHECK(raw.find("Access-Control-Allow-Origin: *\r\n") != std::string::npos);
            CHECK(raw.find("Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n") !=
                  std::string::npos);
            CHECK(raw.find("Access-Control-Allow-Headers: Authorization, Content-Type\r\n") !=
                  std::string::npos);
            CHECK(raw.find("Access-Control-Max-Age: 86400\r\n") != std::string::npos);
            CHECK(raw.find("Vary: Origin\r\n") != std::string::npos);
        }
    }

    section("HTTP request head/body parser");
    {
        HttpRequest req;
        const std::string raw =
            "POST /v1/chat/completions?x=1 HTTP/1.1\r\nHost: localhost\r\n"
            "Content-Type: application/json\r\nContent-Length: 11\r\n\r\n{\"a\": true}";
        CHECK(parse_http_request(raw, req, err));
        CHECK(req.method == "POST");
        CHECK(req.path == "/v1/chat/completions");
        CHECK(req.query == "x=1");
        CHECK(req.header("content-type") == "application/json");
        CHECK(req.header("CONTENT-LENGTH") == "11");
        CHECK(req.body == "{\"a\": true}");
    }
    {
        HttpRequest req;
        const std::string raw =
            "POST /x HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked\r\n\r\n"
            "5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";
        CHECK(parse_http_request(raw, req, err));
        CHECK(req.body == "hello world");
    }
    {
        HttpRequest req;
        CHECK(!parse_http_request("GET /x HTTP/1.1\r\nBadHeader\r\n\r\n", req, err));
    }
}

void test_http_security() {
    using namespace q4::http_security;
    section("http_security: Host validation, opt-in CORS, constant-time auth");
    const std::vector<std::string> none;
    // Loopback bind accepts only loopback hosts plus explicit --allow-host.
    CHECK(host_header_allowed("localhost", true, "127.0.0.1", none));
    CHECK(host_header_allowed("localhost:8088", true, "127.0.0.1", none));
    CHECK(host_header_allowed("LOCALHOST:8088", true, "127.0.0.1", none));
    CHECK(host_header_allowed("127.0.0.1:8088", true, "127.0.0.1", none));
    CHECK(host_header_allowed("[::1]:8088", true, "127.0.0.1", none));
    CHECK(host_header_allowed("::1", true, "127.0.0.1", none));
    CHECK(!host_header_allowed("evil.com", true, "127.0.0.1", none));
    CHECK(!host_header_allowed("evil.com:8088", true, "127.0.0.1", none));
    CHECK(!host_header_allowed("127.0.0.1.evil.com", true, "127.0.0.1", none));
    CHECK(!host_header_allowed("localhost", false, "127.0.0.1", none));
    CHECK(!host_header_allowed("localhost:abc", true, "127.0.0.1", none));
    CHECK(!host_header_allowed("localhost:99999", true, "127.0.0.1", none));
    CHECK(!host_header_allowed("evil.com/path", true, "127.0.0.1", none));
    CHECK(host_header_allowed("api.local.test:8088", true, "127.0.0.1", {"api.local.test"}));
    // Wildcard bind accepts valid IP literals + loopback + explicit allow-host.
    CHECK(host_header_allowed("192.168.1.5:8088", true, "0.0.0.0", none));
    CHECK(host_header_allowed("[fe80::1]:8088", true, "::", none));
    CHECK(host_header_allowed("localhost", true, "0.0.0.0", none));
    CHECK(!host_header_allowed("evil.example", true, "0.0.0.0", none));
    CHECK(host_header_allowed("dev.example", true, "0.0.0.0", {"dev.example"}));
    // Specific non-loopback bind accepts loopback + bound host + allow-host.
    CHECK(host_header_allowed("192.168.1.10:8088", true, "192.168.1.10", none));
    CHECK(host_header_allowed("localhost:8088", true, "192.168.1.10", none));
    CHECK(!host_header_allowed("192.168.1.11:8088", true, "192.168.1.10", none));
    CHECK(!host_header_allowed("evil.example", true, "192.168.1.10", none));
    CHECK(host_header_allowed("dev.example", true, "192.168.1.10", {"dev.example"}));

    // CORS: disabled emits nothing; configured exact origin only for match;
    // explicit '*' emits wildcard plus preflight headers.
    std::string hdr;
    append_cors_headers(hdr, "", "https://any.example", true);
    CHECK(hdr.empty());
    append_cors_headers(hdr, "https://ok.example", "https://ok.example", false);
    CHECK(hdr.find("Access-Control-Allow-Origin: https://ok.example\r\n") != std::string::npos);
    CHECK(hdr.find("Vary: Origin\r\n") != std::string::npos);
    CHECK(hdr.find("Access-Control-Allow-Methods") == std::string::npos);
    hdr.clear();
    append_cors_headers(hdr, "https://ok.example", "https://evil.example", false);
    CHECK(hdr.find("Access-Control-Allow-Origin") == std::string::npos);
    CHECK(hdr.find("Vary: Origin\r\n") != std::string::npos);
    hdr.clear();
    append_cors_headers(hdr, "*", "https://x.example", true);
    CHECK(hdr.find("Access-Control-Allow-Origin: *\r\n") != std::string::npos);
    CHECK(hdr.find("Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n") != std::string::npos);
    CHECK(hdr.find("Access-Control-Allow-Headers: Authorization, Content-Type\r\n") !=
          std::string::npos);
    CHECK(hdr.find("Access-Control-Max-Age: 86400\r\n") != std::string::npos);

    // Constant-time key comparison + Bearer parsing.
    CHECK(constant_time_equal("abc", "abc"));
    CHECK(!constant_time_equal("abc", "abd"));
    CHECK(!constant_time_equal("abc", "ab"));
    CHECK(bearer_authorized("Bearer secret", "secret"));
    CHECK(bearer_authorized("bearer secret", "secret"));
    CHECK(!bearer_authorized("Bearer wrong", "secret"));
    CHECK(!bearer_authorized("", "secret"));
    CHECK(!bearer_authorized("Basic secret", "secret"));
    CHECK(bearer_authorized("", ""));
}

void test_image_security() {
    using namespace q4::vision;
    section("image security: fail-closed local paths + canonical image-root containment");
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path base = fs::temp_directory_path(ec) /
                          ("citrus_imgsec_" + std::to_string(::getpid()));
    fs::remove_all(base, ec);
    const fs::path root = base / "root";
    const fs::path root2 = base / "root2";
    const fs::path outside = base / "outside.bin";
    fs::create_directories(root, ec);
    fs::create_directories(root2, ec);
    {
        std::ofstream f(root / "inside.bin", std::ios::binary);
        f << "INSIDEBYTES";
        std::ofstream fo(outside, std::ios::binary);
        fo << "OUTSIDEBYTES";
        std::ofstream fsib(root2 / "sibling.bin", std::ios::binary);
        fsib << "SIBLINGBYTES";
    }
    fs::create_symlink("inside.bin", root / "link_in.bin", ec);
    fs::create_symlink(outside, root / "link_out.bin", ec);

    std::vector<uint8_t> bytes;
    std::string err;
    const std::string inside_abs = (root / "inside.bin").string();
    const std::string inside_rel = "inside.bin";
    const std::string outside_abs = outside.string();
    const std::string sibling_abs = (root2 / "sibling.bin").string();

    // Data URI and raw base64 remain allowed with no image root.
    CHECK(resolve_image_ref_bytes("data:image/png;base64,iVBORw0KGgo=", bytes, err));
    CHECK(bytes.size() == 8);
    CHECK(resolve_image_ref_bytes("QUJDREVGR0g=", bytes, err));
    CHECK(std::string(bytes.begin(), bytes.end()) == "ABCDEFGH");

    // Default fail-closed: refuse local paths and file:// URLs, never echo path.
    CHECK(!resolve_image_ref_bytes(inside_abs, bytes, err));
    CHECK(err.find("local image paths are disabled") != std::string::npos);
    CHECK(err.find(inside_abs) == std::string::npos);
    CHECK(err.find(base.string()) == std::string::npos);
    CHECK(!resolve_image_ref_bytes("file://" + inside_abs, bytes, err));
    CHECK(err.find("local image paths are disabled") != std::string::npos);
    CHECK(err.find(inside_abs) == std::string::npos);
    CHECK(!resolve_image_ref_bytes(inside_rel, bytes, err));
    CHECK(err.find("local image paths are disabled") != std::string::npos);
    CHECK(err.find(inside_rel) == std::string::npos);

    // With an explicit root: contained relative/absolute/file:// and internal
    // symlink succeed; traversal, outside path, symlink escape, prefix sibling,
    // missing file, and directory targets are refused without echoing paths.
    const std::string root_s = root.string();
    CHECK(resolve_image_ref_bytes(inside_rel, bytes, err, root_s));
    CHECK(std::string(bytes.begin(), bytes.end()) == "INSIDEBYTES");
    CHECK(resolve_image_ref_bytes(inside_abs, bytes, err, root_s));
    CHECK(std::string(bytes.begin(), bytes.end()) == "INSIDEBYTES");
    CHECK(resolve_image_ref_bytes("file://" + inside_abs, bytes, err, root_s));
    CHECK(std::string(bytes.begin(), bytes.end()) == "INSIDEBYTES");
    CHECK(resolve_image_ref_bytes("link_in.bin", bytes, err, root_s));
    CHECK(std::string(bytes.begin(), bytes.end()) == "INSIDEBYTES");
    CHECK(resolve_image_ref_bytes("data:image/png;base64,iVBORw0KGgo=", bytes, err, root_s));

    CHECK(!resolve_image_ref_bytes("../outside.bin", bytes, err, root_s));
    CHECK(err.find("outside allowed --image-root") != std::string::npos);
    CHECK(err.find("outside.bin") == std::string::npos);
    CHECK(!resolve_image_ref_bytes(outside_abs, bytes, err, root_s));
    CHECK(err.find("outside allowed --image-root") != std::string::npos);
    CHECK(err.find(outside_abs) == std::string::npos);
    CHECK(!resolve_image_ref_bytes("link_out.bin", bytes, err, root_s));
    CHECK(err.find("outside allowed --image-root") != std::string::npos);
    CHECK(err.find(outside_abs) == std::string::npos);
    CHECK(!resolve_image_ref_bytes(sibling_abs, bytes, err, root_s));
    CHECK(err.find("outside allowed --image-root") != std::string::npos);
    CHECK(err.find(sibling_abs) == std::string::npos);
    CHECK(!resolve_image_ref_bytes("missing.bin", bytes, err, root_s));
    CHECK(err.find("missing.bin") == std::string::npos);
    CHECK(err.find(base.string()) == std::string::npos);
    CHECK(!resolve_image_ref_bytes(root_s, bytes, err, root_s));
    CHECK(err.find(root_s) == std::string::npos);

    fs::remove_all(base, ec);
}

void test_live_server(const std::string& tik_path) {
    section("live loopback CitrusServer endpoints");
    Tokenizer tok;
    std::string err;
    CHECK(tok.load_tiktoken_model(tik_path, err));

    PrefixAnchorOptions anchor_opts;
    anchor_opts.max_anchors = 2;
    anchor_opts.bytes_per_anchor = 64;
    anchor_opts.use_mlock = false;
    PrefixAnchorCache anchors(anchor_opts);

    MockPrefixState prefix_state(64);
    MockBackend backend;
    // Prefix anchors are enabled only for the dedicated completions test below
    // so earlier chat requests do not populate/capture anchors.

    CitrusServerOptions sopts;
    sopts.served_model_name = "qwen4-35b-a3b";
    sopts.display_model = "Qwen4-35B-A3B";
    sopts.model_dir = "mock-model";
    sopts.default_reasoning_effort = "high";
    sopts.default_max_tokens = 64;
    sopts.anchor_stride = 4;
    sopts.enable_system_stats = false;

    CitrusServer citrus(backend, tok, anchors, sopts);
    HttpServerOptions hopts;
    hopts.host = "127.0.0.1";
    hopts.port = 0;
    hopts.max_body_bytes = 1 << 20;
    hopts.io_timeout_ms = 5000;
    HttpServer server(hopts);
    citrus.register_routes(server);
    CHECK(server.start(err));
    const int port = server.bound_port();
    CHECK(port > 0);
    std::thread srv_thread([&]() { server.serve_forever(); });

    // ---- OPTIONS preflight & default (CORS-disabled) headers ----
    {
        HttpResp opt = http_exchange(
            port,
            "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
            "Origin: https://example.com\r\nAccess-Control-Request-Method: POST\r\n"
            "Access-Control-Request-Headers: authorization, content-type\r\n"
            "Connection: close\r\n\r\n");
        CHECK(opt.status == 204);
        CHECK_NO_CORS(opt);
        CHECK(opt.raw_body.empty());
        CHECK(opt.header("Content-Length").empty());
        // Preflight works for any path, before route/method checks.
        HttpResp opt_any = http_exchange(
            port, "OPTIONS /does-not-exist HTTP/1.1\r\nHost: localhost\r\n"
                  "Connection: close\r\n\r\n");
        CHECK(opt_any.status == 204);
        CHECK_NO_CORS(opt_any);
        CHECK(opt_any.raw_body.empty());
        // Default policy emits no CORS headers on JSON, error, or transport errors.
        HttpResp h = http_get(port, "/health");
        CHECK(h.status == 200);
        CHECK_NO_CORS(h);
        HttpResp nf = http_get(port, "/nope");
        CHECK(nf.status == 404);
        CHECK_NO_CORS(nf);
        HttpResp bad = http_post(port, "/v1/chat/completions", "{not json");
        CHECK(bad.status == 400);
        CHECK_NO_CORS(bad);
        // Transport-level malformed-request errors also carry no CORS headers.
        HttpResp malformed =
            http_exchange(port, "GET /health\r\n\r\n");
        CHECK(malformed.status == 400);
        CHECK_NO_CORS(malformed);
    }
    // ---- GET /health ----
    {
        HttpResp r = http_get(port, "/health");
        CHECK(r.status == 200);
        CHECK_NO_CORS(r);
        Json j;
        CHECK(parse_json(r.body, j, err));
        CHECK(j.get_string("status") == "ok");
        CHECK(j.get_bool("ok"));
        CHECK(j.get_bool("ready"));
        CHECK(j.get_string("model") == "qwen4-35b-a3b");
        CHECK(j.get_int("max_seq_len") == 8192);
        CHECK(j.get_int("max_queue") == 1);
    }
    // ---- GET /v1/models ----
    {
        HttpResp r = http_get(port, "/v1/models");
        CHECK(r.status == 200);
        Json j;
        CHECK(parse_json(r.body, j, err));
        CHECK(j.get_string("object") == "list");
        const Json* data = j.find("data");
        CHECK(data && data->is_array() && data->arr.size() == 1);
        CHECK(data->arr[0].get_string("id") == "qwen4-35b-a3b");
        CHECK(data->arr[0].get_int("max_model_len") == 8192);
    }
    // ---- GET /stats schema ----
    {
        HttpResp r = http_get(port, "/stats");
        CHECK(r.status == 200);
        Json j;
        CHECK(parse_json(r.body, j, err));
        CHECK(j.get_string("engine") == "qwen4");
        CHECK(j.get_string("state") == "idle");
        CHECK(j.get_string("model") == "Qwen4-35B-A3B");
        CHECK(j.find("gpu") && j.find("gpu")->is_object());
        CHECK(j.find("system") && j.find("system")->is_object());
        CHECK(j.find("recent_requests") && j.find("recent_requests")->is_array());
        const Json* live = j.find("live");
        CHECK(live && live->is_object());
        CHECK(live->find("prefill_tok_s") && live->find("decode_tok_s"));
        CHECK(live->find("spec_accept_rate") && live->find("prefix_hit_pct"));
        CHECK(live->find("tps_history") && live->find("tps_history")->is_array());
        const Json* kv = j.find("kv");
        CHECK(kv && kv->get_int("max_tokens") == 8192 && kv->has("used_tokens"));
        const Json* experts = j.find("experts");
        CHECK(experts && experts->get_int("hot") == 256 && experts->get_int("total") == 256);
        const Json* pc = j.find("prefix_cache");
        CHECK(pc && pc->is_object());
        CHECK(pc->get_int("anchors_max") == 2);
        CHECK(pc->get_int("anchors_used") == 0);
        CHECK(pc->has("hits") && pc->has("misses") && pc->has("saved_prefill_tokens"));
        CHECK(pc->has("restores") && pc->has("restore_failures"));
        // /v1/stats alias
        HttpResp r2 = http_get(port, "/v1/stats");
        CHECK(r2.status == 200);
        Json j2;
        CHECK(parse_json(r2.body, j2, err) && j2.has("live"));
    }
    // ---- GET /metrics ----
    {
        HttpResp r = http_get(port, "/metrics");
        CHECK(r.status == 200);
        CHECK(r.header("Content-Type").find("text/plain") != std::string::npos);
        CHECK(r.body.find("citrusmaxima_decode_tok_s") != std::string::npos);
        CHECK(r.body.find("citrusmaxima_prefix_cache_hits_total") != std::string::npos);
        CHECK(r.body.find("citrusmaxima_prefix_cache_restores_total") != std::string::npos);
        CHECK(r.body.find("citrusmaxima_prefix_cache_restore_failures_total") !=
              std::string::npos);
        CHECK(r.body.find("citrusmaxima_experts_hot 256") != std::string::npos);
    }
    // ---- Error routes ----
    {
        CHECK(http_get(port, "/nope").status == 404);
        CHECK(http_post(port, "/health", "{}").status == 405);
        HttpResp bad = http_post(port, "/v1/chat/completions", "{not json");
        CHECK(bad.status == 400);
        Json j;
        CHECK(parse_json(bad.body, j, err) && j.has("error"));
    }

    // ---- Non-streaming chat (thinking off) ----
    {
        const std::string user = "Hello there";
        backend.next_tokens.clear();
        const auto reply = tok.encode_segment("Hi!", false);
        backend.next_tokens.insert(backend.next_tokens.end(), reply.begin(), reply.end());
        backend.next_tokens.push_back(248046);  // EOS
        const std::string body =
            "{\"model\":\"qwen4-35b-a3b\",\"messages\":[{\"role\":\"user\",\"content\":\"" + user +
            "\"}],\"enable_thinking\":false,\"max_tokens\":32,\"temperature\":0}";
        HttpResp r = http_post(port, "/v1/chat/completions", body);
        CHECK(r.status == 200);
        Json j;
        CHECK(parse_json(r.body, j, err));
        CHECK(j.get_string("object") == "chat.completion");
        CHECK(j.get_string("id").rfind("chatcmpl-", 0) == 0);
        const Json* choices = j.find("choices");
        CHECK(choices && choices->is_array() && choices->arr.size() == 1);
        const Json& ch = choices->arr[0];
        CHECK(ch.get_string("finish_reason") == "stop");
        const Json* msg = ch.find("message");
        CHECK(msg && msg->get_string("role") == "assistant");
        CHECK(msg->get_string("content") == "Hi!");
        CHECK(msg->get_string("reasoning_content") == "");
        const Json* usage = j.find("usage");
        CHECK(usage && usage->get_int("completion_tokens") == int(reply.size()));
        CHECK(usage->get_int("prompt_tokens") == int(backend.last_prompt.size()));
        CHECK(usage->get_int("total_tokens") ==
              usage->get_int("prompt_tokens") + usage->get_int("completion_tokens"));
        const Json* timings = j.find("timings");
        CHECK(timings && timings->is_object());
        CHECK(timings->has("prompt_per_second") && timings->has("predicted_per_second") &&
              timings->has("ttft_ms") && timings->has("prefix_hit"));
    }

    // ---- Sampling parameter parsing & Qwen4 defaults ----
    {
        backend.next_tokens.clear();
        const auto reply = tok.encode_segment("ok", false);
        backend.next_tokens.insert(backend.next_tokens.end(), reply.begin(), reply.end());
        backend.next_tokens.push_back(248046);
        // Omitted fields take Qwen4 coding/agent defaults.
        const std::string body =
            "{\"model\":\"qwen4-35b-a3b\",\"messages\":[{\"role\":\"user\","
            "\"content\":\"hi\"}],\"enable_thinking\":false,\"max_tokens\":8}";
        HttpResp r = http_post(port, "/v1/chat/completions", body);
        CHECK(r.status == 200);
        CHECK(backend.last_temperature == 0.6);
        CHECK(backend.last_top_p == 0.95);
        CHECK(backend.last_top_k == 20);
        CHECK(backend.last_presence_penalty == 0.0);
        CHECK(backend.last_frequency_penalty == 0.0);
        CHECK(backend.last_repetition_penalty == 1.0);
        CHECK(backend.last_seed == -1);
    }
    {
        // Explicit sampling parameters including all penalties and seed.
        backend.next_tokens.clear();
        const auto reply = tok.encode_segment("ok", false);
        backend.next_tokens.insert(backend.next_tokens.end(), reply.begin(), reply.end());
        backend.next_tokens.push_back(248046);
        const std::string body =
            "{\"model\":\"qwen4-35b-a3b\",\"messages\":[{\"role\":\"user\","
            "\"content\":\"hi\"}],\"enable_thinking\":false,\"max_tokens\":8,"
            "\"temperature\":0.2,\"top_p\":0.8,\"top_k\":7,"
            "\"presence_penalty\":0.3,\"frequency_penalty\":0.4,"
            "\"repetition_penalty\":1.1,\"seed\":1234}";
        HttpResp r = http_post(port, "/v1/chat/completions", body);
        CHECK(r.status == 200);
        CHECK(backend.last_temperature == 0.2);
        CHECK(backend.last_top_p == 0.8);
        CHECK(backend.last_top_k == 7);
        CHECK(backend.last_presence_penalty == 0.3);
        CHECK(backend.last_frequency_penalty == 0.4);
        CHECK(backend.last_repetition_penalty == 1.1);
        CHECK(backend.last_seed == 1234);
    }
    {
        // Explicit temperature: 0 is preserved (never replaced by the server
        // default) and forces the engine's exact greedy path.
        backend.next_tokens.clear();
        const auto reply = tok.encode_segment("ok", false);
        backend.next_tokens.insert(backend.next_tokens.end(), reply.begin(), reply.end());
        backend.next_tokens.push_back(248046);
        const std::string body =
            "{\"model\":\"qwen4-35b-a3b\",\"messages\":[{\"role\":\"user\","
            "\"content\":\"hi\"}],\"enable_thinking\":false,\"max_tokens\":8,"
            "\"temperature\":0}";
        HttpResp r = http_post(port, "/v1/chat/completions", body);
        CHECK(r.status == 200);
        CHECK(backend.last_temperature == 0.0);
        // Bad top_k type is rejected.
        HttpResp bad = http_post(port, "/v1/chat/completions",
                                 "{\"model\":\"qwen4-35b-a3b\",\"messages\":[],\"top_k\":\"x\"}");
        CHECK(bad.status == 400);
    }
    {
        // /v1/completions parses the same sampling fields.
        backend.next_tokens.clear();
        const auto reply = tok.encode_segment("ok", false);
        backend.next_tokens.insert(backend.next_tokens.end(), reply.begin(), reply.end());
        backend.next_tokens.push_back(248046);
        const std::string body =
            "{\"model\":\"qwen4-35b-a3b\",\"prompt\":\"x\",\"max_tokens\":8,"
            "\"temperature\":0.7,\"top_p\":0.9,\"top_k\":11,"
            "\"presence_penalty\":0.2,\"frequency_penalty\":0.1,"
            "\"repetition_penalty\":1.05,\"seed\":99}";
        HttpResp r = http_post(port, "/v1/completions", body);
        CHECK(r.status == 200);
        CHECK(backend.last_temperature == 0.7);
        CHECK(backend.last_top_p == 0.9);
        CHECK(backend.last_top_k == 11);
        CHECK(backend.last_presence_penalty == 0.2);
        CHECK(backend.last_frequency_penalty == 0.1);
        CHECK(backend.last_repetition_penalty == 1.05);
        CHECK(backend.last_seed == 99);
    }

    // ---- Streaming chat with reasoning + tool call + include_usage ----
    {
        std::vector<uint32_t> script;
        const auto r1 = tok.encode_segment("Let me think. ", false);
        script.insert(script.end(), r1.begin(), r1.end());
        script.push_back(248069);  // think close
        const auto c1 = tok.encode_segment("Checking.\n", false);
        script.insert(script.end(), c1.begin(), c1.end());
        script.push_back(248058);  // <tool_call>
        const std::string inner =
            "\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n"
            "<parameter=days>\n3\n</parameter>\n</function>\n";
        const auto tcbody = tok.encode_segment(inner, false);
        script.insert(script.end(), tcbody.begin(), tcbody.end());
        script.push_back(248059);  // </tool_call>
        script.push_back(248046);  // EOS
        backend.next_tokens = script;
        backend.spec_active = true;
        backend.spec_accept_rate = 0.625;
        const std::string body =
            "{\"model\":\"qwen4-35b-a3b\",\"messages\":[{\"role\":\"user\",\"content\":\"weather?\"}],"
            "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
            "\"parameters\":{\"type\":\"object\"}}}],"
            "\"max_tokens\":64,\"stream\":true,\"stream_options\":{\"include_usage\":true}}";
        HttpResp r = http_post(port, "/v1/chat/completions", body);
        CHECK(r.status == 200);
        CHECK(r.chunked);
        CHECK(r.header("Content-Type").find("text/event-stream") != std::string::npos);
        CHECK_NO_CORS(r);
        bool saw_done = false;
        const auto payloads = sse_json_payloads(r.body, &saw_done);
        CHECK(saw_done);
        CHECK(!payloads.empty());
        std::string reasoning, content;
        std::string finish_reason;
        std::string tool_name, tool_args;
        bool saw_role = false;
        bool saw_usage = false;
        bool saw_usage_timings = false;
        int usage_completion = -1, usage_prompt = -1, reasoning_tokens = -1;
        for (const auto& p : payloads) {
            Json j;
            CHECK(parse_json(p, j, err));
            CHECK(j.get_string("id").rfind("chatcmpl-", 0) == 0);
            const Json* choices = j.find("choices");
            if (choices && choices->is_array() && !choices->arr.empty()) {
                const Json& ch = choices->arr[0];
                if (ch.has("finish_reason") && !ch.find("finish_reason")->is_null()) {
                    finish_reason = ch.get_string("finish_reason");
                }
                const Json* delta = ch.find("delta");
                if (delta && delta->is_object()) {
                    if (delta->get_string("role") == "assistant") saw_role = true;
                    reasoning += delta->get_string("reasoning_content");
                    content += delta->get_string("content");
                    if (const Json* tcs = delta->find("tool_calls"); tcs && tcs->is_array()) {
                        for (const Json& tcd : tcs->arr) {
                            const Json* fn = tcd.find("function");
                            CHECK(fn && fn->is_object());
                            tool_name += fn->get_string("name");
                            tool_args += fn->get_string("arguments");
                            CHECK(tcd.get_string("type") == "function");
                            CHECK(!tcd.get_string("id").empty());
                        }
                    }
                }
            }
            if (const Json* u = j.find("usage"); u && u->is_object()) {
                saw_usage = true;
                usage_completion = int(u->get_int("completion_tokens"));
                usage_prompt = int(u->get_int("prompt_tokens"));
                const Json* ctd = u->find("completion_tokens_details");
                CHECK(ctd && ctd->is_object());
                reasoning_tokens = int(ctd->get_int("reasoning_tokens"));
                if (j.has("timings")) saw_usage_timings = true;
            }
        }
        CHECK(saw_role);
        CHECK(reasoning == "Let me think. ");
        CHECK(content == "Checking.\n");
        CHECK(tool_name == "get_weather");
        Json args;
        CHECK(parse_json(tool_args, args, err));
        CHECK(args.get_string("city") == "Paris" && args.get_int("days") == 3);
        CHECK(finish_reason == "tool_calls");
        CHECK(saw_usage && saw_usage_timings);
        CHECK(usage_prompt == int(backend.last_prompt.size()));
        // Generated tokens include the protocol markers think_close, <tool_call>, </tool_call>
        // (3 control tokens) in addition to plain text tokens; EOS is excluded.
        CHECK(usage_completion == int(r1.size() + c1.size() + tcbody.size() + 3));
        CHECK(reasoning_tokens >= int(r1.size()));

        // Same scripted tokens, non-streaming JSON.
        backend.next_tokens = script;
        const std::string body2 =
            "{\"model\":\"qwen4-35b-a3b\",\"messages\":[{\"role\":\"user\",\"content\":\"weather?\"}],"
            "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
            "\"parameters\":{\"type\":\"object\"}}}],"
            "\"max_tokens\":64,\"stream\":false}";
        HttpResp r2 = http_post(port, "/v1/chat/completions", body2);
        CHECK(r2.status == 200);
        Json j2;
        CHECK(parse_json(r2.body, j2, err));
        const Json& ch2 = j2.find("choices")->arr[0];
        CHECK(ch2.get_string("finish_reason") == "tool_calls");
        const Json* msg2 = ch2.find("message");
        CHECK(msg2->get_string("reasoning_content") == "Let me think. ");
        CHECK(msg2->get_string("content") == "Checking.\n");
        const Json* tcs2 = msg2->find("tool_calls");
        CHECK(tcs2 && tcs2->is_array() && tcs2->arr.size() == 1);
        CHECK(tcs2->arr[0].find("function")->get_string("name") == "get_weather");
        Json args2;
        CHECK(parse_json(tcs2->arr[0].find("function")->get_string("arguments"), args2, err));
        CHECK(args2.get_string("city") == "Paris" && args2.get_int("days") == 3);
        // Stats updated.
        HttpResp sr = http_get(port, "/stats");
        Json sj;
        CHECK(parse_json(sr.body, sj, err));
        CHECK(sj.find("live")->find("tps_history")->arr.size() >= 1);
        CHECK(sj.find("last_request") && sj.find("last_request")->get_string("finish_reason") ==
                                             "tool_calls");
        CHECK(sj.find("last_request")->get_string("status") == "ok");
        CHECK(sj.find("recent_requests") && sj.find("recent_requests")->is_array() &&
              sj.find("recent_requests")->arr.size() >= 1);
        backend.spec_active = false;
    }

    // ---- Streaming /v1/completions + prefix anchor restore ----
    {
        backend.prefix_state_ = &prefix_state;
        // Request A: prompt P (captures periodic anchors including end of prompt).
        const std::string P = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu";
        const auto p_ids = tok.encode_segment(P, false);
        CHECK(p_ids.size() > 4);
        backend.next_tokens.clear();
        const auto reply = tok.encode_segment("OK", false);
        backend.next_tokens.insert(backend.next_tokens.end(), reply.begin(), reply.end());
        backend.next_tokens.push_back(248046);
        const std::string bodyA =
            "{\"model\":\"qwen4-35b-a3b\",\"prompt\":\"" + P + "\",\"max_tokens\":16,\"stream\":true}";
        HttpResp rA = http_post(port, "/v1/completions", bodyA);
        CHECK(rA.status == 200);
        CHECK(rA.chunked);
        bool saw_done = false;
        const auto plA = sse_json_payloads(rA.body, &saw_done);
        CHECK(saw_done);
        std::string textA;
        for (const auto& p : plA) {
            Json j;
            CHECK(parse_json(p, j, err));
            CHECK(j.get_string("object") == "text_completion");
            if (const Json* chs = j.find("choices"); chs && chs->is_array() && !chs->arr.empty()) {
                textA += chs->arr[0].get_string("text");
            }
        }
        CHECK(textA == "OK");
        CHECK(backend.last_prompt == p_ids);
        const auto stA = anchors.stats();
        CHECK(stA.anchors_used == 2);
        CHECK(stA.captures == 2);
        CHECK(prefix_state.snapshot_calls == 2);
        CHECK(!backend.last_capture_positions.empty());

        // Request B: P + " extra" shares the exact prefix p_ids.
        const std::string P2 = P + " extra";
        const auto p2_ids = tok.encode_segment(P2, false);
        CHECK(p2_ids.size() > p_ids.size());
        CHECK(std::equal(p_ids.begin(), p_ids.end(), p2_ids.begin()));
        backend.next_tokens.clear();
        backend.next_tokens.insert(backend.next_tokens.end(), reply.begin(), reply.end());
        backend.next_tokens.push_back(248046);
        const std::string bodyB =
            "{\"model\":\"qwen4-35b-a3b\",\"prompt\":\"" + P2 + "\",\"max_tokens\":16,\"stream\":false}";
        HttpResp rB = http_post(port, "/v1/completions", bodyB);
        CHECK(rB.status == 200);
        Json jB;
        CHECK(parse_json(rB.body, jB, err));
        CHECK(jB.find("choices")->arr[0].get_string("text") == "OK");
        const Json* timB = jB.find("timings");
        CHECK(timB && timB->get_bool("prefix_hit"));
        CHECK(timB->get_int("prefix_hit_tokens") == int(p_ids.size()));
        CHECK(backend.last_resume_prefix_len == p_ids.size());
        CHECK(prefix_state.restore_calls == 1);
        CHECK(prefix_state.last_restore_prefix == p_ids.size());
        const auto stB = anchors.stats();
        CHECK(stB.hits == 1);
        CHECK(stB.saved_prefill_tokens >= p_ids.size());
        // /stats reflects prefix cache counters.
        HttpResp sr = http_get(port, "/stats");
        Json sj;
        CHECK(parse_json(sr.body, sj, err));
        const Json* pc = sj.find("prefix_cache");
        CHECK(pc->get_int("hits") == 1);
        CHECK(pc->get_int("restores") == 1);
        CHECK(pc->get_int("restore_failures") == 0);
        CHECK(pc->get_int("saved_prefill_tokens") >= int(p_ids.size()));
        CHECK(sj.find("live")->find("prefix_hit_pct")->as_double() > 0.0);
    }

    // ---- Multi-turn tool loop: full-prompt O8 anchor hit across tool turns ----
    {
        anchors.clear();
        backend.prefix_state_ = &prefix_state;
        backend.anchor_align = 1;
        const auto st_before = anchors.stats();

        Json tools_json;
        std::string perr;
        CHECK(parse_json(
            R"([{"type":"function","function":{"name":"shell","description":"Run shell","parameters":{"type":"object","properties":{"command":{"type":"string"},"workdir":{"type":"string"}},"required":["command"]}}}])",
            tools_json, perr));
        Json user_msg = Json::object();
        user_msg.set("role", Json::str("user"));
        user_msg.set("content", Json::str("write a Penumbra-style grab and hold system"));

        // ---- Turn 1: model emits reasoning + text + one tool_call ----
        backend.next_tokens.clear();
        const auto r1 = tok.encode_segment("Need to inspect the repo.", false);
        backend.next_tokens.insert(backend.next_tokens.end(), r1.begin(), r1.end());
        backend.next_tokens.push_back(248069);  // think close
        const auto c1 = tok.encode_segment("Checking the project.", false);
        backend.next_tokens.insert(backend.next_tokens.end(), c1.begin(), c1.end());
        backend.next_tokens.push_back(248058);  // <tool_call>
        const std::string inner =
            "\n<function=shell>\n"
            "<parameter=command>\nfind . -name grabbable.gd | head -20\n</parameter>\n"
            "<parameter=workdir>\n/workspace/project\n</parameter>\n"
            "</function>\n";
        const auto tcbody = tok.encode_segment(inner, false);
        backend.next_tokens.insert(backend.next_tokens.end(), tcbody.begin(), tcbody.end());
        backend.next_tokens.push_back(248059);  // </tool_call>
        backend.next_tokens.push_back(248046);  // EOS

        Json body1 = Json::object();
        body1.set("model", Json::str("qwen4-35b-a3b"));
        Json msgs1 = Json::array();
        msgs1.arr.push_back(user_msg);
        body1.set("messages", std::move(msgs1));
        body1.set("tools", tools_json);
        body1.set("max_tokens", Json::integer(128));
        body1.set("stream", Json::boolean(false));
        HttpResp r_1 = http_post(port, "/v1/chat/completions", dump_json(body1));
        CHECK(r_1.status == 200);
        Json j1;
        CHECK(parse_json(r_1.body, j1, err));
        const Json& ch1 = j1.find("choices")->arr[0];
        CHECK(ch1.get_string("finish_reason") == "tool_calls");
        const Json* msg1 = ch1.find("message");
        CHECK(msg1 && msg1->get_string("content") == "Checking the project.");
        const Json* tcs1 = msg1->find("tool_calls");
        CHECK(tcs1 && tcs1->is_array() && tcs1->arr.size() == 1);
        const std::string tc_id = tcs1->arr[0].get_string("id");
        CHECK(!tc_id.empty());
        CHECK(tcs1->arr[0].find("function")->get_string("name") == "shell");
        Json tc_args;
        CHECK(parse_json(tcs1->arr[0].find("function")->get_string("arguments"), tc_args, err));
        CHECK(tc_args.get_string("command") == "find . -name grabbable.gd | head -20");
        CHECK(tc_args.get_string("workdir") == "/workspace/project");

        const std::vector<uint32_t> p1 = backend.last_prompt;
        CHECK(!p1.empty());
        // Mock backend alignment is 1: the trailing prompt_len anchor is captured,
        // which is what a single-turn TTFT uses on the next turn.
        CHECK(!backend.last_capture_positions.empty());
        CHECK(backend.last_capture_positions.back() == p1.size());
        const auto st_after1 = anchors.stats();
        CHECK(st_after1.captures >= st_before.captures + 1);
        CHECK(st_after1.anchors_used >= 1);

        // ---- Turn 2: OpenCode sends back assistant(tool_calls) + role:tool ----
        Json asst_msg = Json::object();
        asst_msg.set("role", Json::str("assistant"));
        asst_msg.set("content", Json::str("Checking the project."));
        asst_msg.set("reasoning_content", Json::str("Need to inspect the repo."));
        Json fn = Json::object();
        fn.set("name", Json::str("shell"));
        fn.set("arguments", Json::str(dump_json(tc_args)));
        Json tcj = Json::object();
        tcj.set("id", Json::str(tc_id));
        tcj.set("type", Json::str("function"));
        tcj.set("function", std::move(fn));
        Json tcs = Json::array();
        tcs.arr.push_back(std::move(tcj));
        asst_msg.set("tool_calls", std::move(tcs));
        Json tool_msg = Json::object();
        tool_msg.set("role", Json::str("tool"));
        tool_msg.set("tool_call_id", Json::str(tc_id));
        tool_msg.set("content", Json::str("game/scripts/core/grabbable.gd\n"));

        Json body2 = Json::object();
        body2.set("model", Json::str("qwen4-35b-a3b"));
        Json msgs2 = Json::array();
        msgs2.arr.push_back(user_msg);
        msgs2.arr.push_back(asst_msg);
        msgs2.arr.push_back(tool_msg);
        body2.set("messages", std::move(msgs2));
        body2.set("tools", tools_json);
        body2.set("max_tokens", Json::integer(128));
        body2.set("stream", Json::boolean(false));

        backend.next_tokens.clear();
        const auto r2 = tok.encode_segment("Found grabbable.gd; reading it now.", false);
        backend.next_tokens.insert(backend.next_tokens.end(), r2.begin(), r2.end());
        backend.next_tokens.push_back(248069);  // think close
        const auto c2 = tok.encode_segment(
            "Found game/scripts/core/grabbable.gd. Reading it next.", false);
        backend.next_tokens.insert(backend.next_tokens.end(), c2.begin(), c2.end());
        backend.next_tokens.push_back(248046);  // EOS

        HttpResp r_2 = http_post(port, "/v1/chat/completions", dump_json(body2));
        CHECK(r_2.status == 200);
        Json j2;
        CHECK(parse_json(r_2.body, j2, err));
        const Json& ch2 = j2.find("choices")->arr[0];
        CHECK(ch2.get_string("finish_reason") == "stop");
        const Json* msg2 = ch2.find("message");
        CHECK(msg2 && msg2->get_string("content") ==
                          "Found game/scripts/core/grabbable.gd. Reading it next.");
        CHECK(msg2 && !msg2->has("tool_calls"));  // moved forward, no repeated call

        // O8: Turn 2 resumed from Turn 1's full-prompt anchor (prefix hit).
        const Json* tim2 = j2.find("timings");
        CHECK(tim2 && tim2->get_bool("prefix_hit"));
        CHECK(tim2->get_int("prefix_hit_tokens") == int(p1.size()));
        CHECK(backend.last_resume_prefix_len == p1.size());
        CHECK(backend.last_prompt.size() > p1.size());
        CHECK(std::equal(p1.begin(), p1.end(), backend.last_prompt.begin()));
        // Exact Qwen4 tool-result rendering reached the model in Turn 2.
        const std::string t2text = tok.decode(backend.last_prompt);
        CHECK(t2text.find("<|im_start|>tool\ngame/scripts/core/grabbable.gd\n\n<|im_end|>\n") !=
              std::string::npos);
        CHECK(t2text.find("<tool_response>") == std::string::npos);
        const auto st_after2 = anchors.stats();
        CHECK(st_after2.hits == st_after1.hits + 1);
    }

    // ---- O8 capture alignment filter: unaligned positions are never sent ----
    {
        anchors.clear();
        backend.prefix_state_ = &prefix_state;
        backend.anchor_align = 8;
        std::string P = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi";
        std::vector<uint32_t> p_ids = tok.encode_segment(P, false);
        while (p_ids.size() % 8 == 0) {
            P += " omicron";
            p_ids = tok.encode_segment(P, false);
        }
        CHECK(p_ids.size() > 8 && p_ids.size() % 8 != 0);
        backend.next_tokens.clear();
        const auto ok = tok.encode_segment("OK", false);
        backend.next_tokens.insert(backend.next_tokens.end(), ok.begin(), ok.end());
        backend.next_tokens.push_back(248046);
        const std::string bodyA =
            "{\"model\":\"qwen4-35b-a3b\",\"prompt\":\"" + P +
            "\",\"max_tokens\":16,\"stream\":false}";
        HttpResp rA = http_post(port, "/v1/completions", bodyA);
        CHECK(rA.status == 200);
        CHECK(!backend.last_capture_positions.empty());
        bool all_aligned = true;
        for (size_t cpos : backend.last_capture_positions) {
            if (cpos % 8 != 0) all_aligned = false;
        }
        CHECK(all_aligned);
        // Prompt length is not on the 8-token grid: the trailing prompt_len
        // position must be filtered out rather than sent to the backend.
        CHECK(backend.last_capture_positions.back() < p_ids.size());
        CHECK(anchors.stats().anchors_used >= 1);

        // Extending the prompt hits the last aligned anchor; prefill stays
        // bounded and the hit length is on the grid.
        const std::string P2 = P + " extra";
        const std::vector<uint32_t> p2_ids = tok.encode_segment(P2, false);
        CHECK(p2_ids.size() > p_ids.size());
        CHECK(std::equal(p_ids.begin(), p_ids.end(), p2_ids.begin()));
        backend.next_tokens.clear();
        backend.next_tokens.insert(backend.next_tokens.end(), ok.begin(), ok.end());
        backend.next_tokens.push_back(248046);
        const std::string bodyB =
            "{\"model\":\"qwen4-35b-a3b\",\"prompt\":\"" + P2 +
            "\",\"max_tokens\":16,\"stream\":false}";
        HttpResp rB = http_post(port, "/v1/completions", bodyB);
        CHECK(rB.status == 200);
        Json jB;
        CHECK(parse_json(rB.body, jB, err));
        const Json* timB = jB.find("timings");
        CHECK(timB && timB->get_bool("prefix_hit"));
        const int hit_tok = int(timB->get_int("prefix_hit_tokens"));
        CHECK(hit_tok > 0 && hit_tok % 8 == 0 && hit_tok < int(p2_ids.size()));
        backend.anchor_align = 1;
    }

    // ---- malformed tool_call validation + automatic resample retry ----
    {
        anchors.clear();
        backend.prefix_state_ = nullptr;
        backend.anchor_align = 1;
        auto make_bad = [&]() {
            std::vector<uint32_t> s;
            const auto c = tok.encode_segment("Checking:", false);
            s.insert(s.end(), c.begin(), c.end());
            s.push_back(248058);  // <tool_call>
            const auto inner = tok.encode_segment(
                "\n<function=ssh -o BatchMode=yes user@host \"ls\"\n</parameter>\n</function>\n",
                false);
            s.insert(s.end(), inner.begin(), inner.end());
            s.push_back(248059);  // </tool_call>
            s.push_back(248046);  // EOS
            return s;
        };
        auto make_undeclared = [&]() {
            std::vector<uint32_t> s;
            s.push_back(248058);
            const auto inner = tok.encode_segment(
                "\n<function=other_tool>\n<parameter=x>\n1\n</parameter>\n</function>\n", false);
            s.insert(s.end(), inner.begin(), inner.end());
            s.push_back(248059);
            s.push_back(248046);
            return s;
        };
        auto make_good = [&]() {
            std::vector<uint32_t> s;
            const auto c = tok.encode_segment("Checking:", false);
            s.insert(s.end(), c.begin(), c.end());
            s.push_back(248058);
            const auto inner = tok.encode_segment(
                "\n<function=shell>\n<parameter=command>\nls -la\n</parameter>\n</function>\n",
                false);
            s.insert(s.end(), inner.begin(), inner.end());
            s.push_back(248059);
            s.push_back(248046);
            return s;
        };
        const std::string tool_json =
            "[{\"type\":\"function\",\"function\":{\"name\":\"shell\",\"parameters\":"
            "{\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\"}},"
            "\"required\":[\"command\"]}}}]";

        // Non-streaming: malformed first attempt is discarded and retried
        // with seed+1; response exposes only the valid tool call.
        {
            backend.queued_tokens.clear();
            backend.queued_tokens.push_back(make_bad());
            backend.queued_tokens.push_back(make_good());
            backend.seed_history.clear();
            backend.generate_calls = 0;
            const std::string body =
                "{\"model\":\"qwen4-35b-a3b\",\"messages\":[{\"role\":\"user\","
                "\"content\":\"go\"}],\"tools\":" + tool_json +
                ",\"enable_thinking\":false,\"max_tokens\":64,\"stream\":false,\"seed\":123}";
            HttpResp r = http_post(port, "/v1/chat/completions", body);
            CHECK(r.status == 200);
            Json j;
            CHECK(parse_json(r.body, j, err));
            const Json& ch = j.find("choices")->arr[0];
            CHECK(ch.get_string("finish_reason") == "tool_calls");
            const Json* msg = ch.find("message");
            CHECK(msg && msg->get_string("content") == "Checking:");
            const Json* tcs = msg->find("tool_calls");
            CHECK(tcs && tcs->is_array() && tcs->arr.size() == 1);
            if (tcs && tcs->is_array() && tcs->arr.size() == 1) {
                CHECK(tcs->arr[0].find("function")->get_string("name") == "shell");
                Json args;
                CHECK(parse_json(tcs->arr[0].find("function")->get_string("arguments"), args,
                                 err));
                CHECK(args.get_string("command") == "ls -la");
            }
            CHECK(backend.generate_calls == 2);
            CHECK(backend.seed_history.size() == 2 && backend.seed_history[0] == 123 &&
                  backend.seed_history[1] == 124);
        }
        // Undeclared tool name is rejected by tool-name validation too.
        {
            backend.queued_tokens.clear();
            backend.queued_tokens.push_back(make_undeclared());
            backend.queued_tokens.push_back(make_good());
            backend.generate_calls = 0;
            const std::string body =
                "{\"model\":\"qwen4-35b-a3b\",\"messages\":[{\"role\":\"user\","
                "\"content\":\"go\"}],\"tools\":" + tool_json +
                ",\"enable_thinking\":false,\"max_tokens\":64,\"stream\":false}";
            HttpResp r = http_post(port, "/v1/chat/completions", body);
            CHECK(r.status == 200);
            Json j;
            CHECK(parse_json(r.body, j, err));
            const Json& ch = j.find("choices")->arr[0];
            CHECK(ch.get_string("finish_reason") == "tool_calls");
            const Json* tcs = ch.find("message")->find("tool_calls");
            CHECK(tcs && tcs->arr.size() == 1 &&
                  tcs->arr[0].find("function")->get_string("name") == "shell");
            CHECK(backend.generate_calls == 2);
        }
        // Streaming: attempt 1 content is streamed once; malformed markup is
        // suppressed; retry flushes only the valid tool_call delta.
        {
            backend.queued_tokens.clear();
            backend.queued_tokens.push_back(make_bad());
            backend.queued_tokens.push_back(make_good());
            backend.seed_history.clear();
            backend.generate_calls = 0;
            const std::string body =
                "{\"model\":\"qwen4-35b-a3b\",\"messages\":[{\"role\":\"user\","
                "\"content\":\"go\"}],\"tools\":" + tool_json +
                ",\"enable_thinking\":false,\"max_tokens\":64,\"stream\":true,\"seed\":7}";
            HttpResp r = http_post(port, "/v1/chat/completions", body);
            CHECK(r.status == 200 && r.chunked);
            bool saw_done = false;
            const auto payloads = sse_json_payloads(r.body, &saw_done);
            CHECK(saw_done);
            std::string content, tool_name, tool_args, finish;
            int tool_count = 0;
            for (const auto& p : payloads) {
                CHECK(p.find("<tool_call>") == std::string::npos);
                CHECK(p.find("<function=ssh") == std::string::npos);
                Json j;
                CHECK(parse_json(p, j, err));
                const Json* choices = j.find("choices");
                if (choices && choices->is_array() && !choices->arr.empty()) {
                    const Json& ch = choices->arr[0];
                    if (ch.has("finish_reason") && !ch.find("finish_reason")->is_null())
                        finish = ch.get_string("finish_reason");
                    const Json* delta = ch.find("delta");
                    if (delta && delta->is_object()) {
                        content += delta->get_string("content");
                        if (const Json* tcs = delta->find("tool_calls");
                            tcs && tcs->is_array()) {
                            for (const Json& tc : tcs->arr) {
                                ++tool_count;
                                const Json* fn = tc.find("function");
                                tool_name += fn->get_string("name");
                                tool_args += fn->get_string("arguments");
                            }
                        }
                    }
                }
            }
            CHECK(content == "Checking:");
            CHECK(tool_count == 1 && tool_name == "shell");
            Json args;
            CHECK(parse_json(tool_args, args, err));
            CHECK(args.get_string("command") == "ls -la");
            CHECK(finish == "tool_calls");
            CHECK(backend.generate_calls == 2);
            CHECK(backend.seed_history.size() == 2 && backend.seed_history[0] == 7 &&
                  backend.seed_history[1] == 8);
        }
    }

    // ---- truncated tool-call markup must never leak (Bug A) ----
    {
        auto make_trunc = [&]() {
            std::vector<uint32_t> s;
            const auto pre = tok.encode_segment("I'll run that command for you.", false);
            s.insert(s.end(), pre.begin(), pre.end());
            s.push_back(248058);  // <tool_call>
            const auto inner = tok.encode_segment(
                "\n<function=shell>\n<parameter=command>\nls /tmp\n</parameter>\n", false);
            s.insert(s.end(), inner.begin(), inner.end());
            return s;
        };
        auto make_call = [&](const std::string& prefix, const std::string& name,
                             const std::string& cmd) {
            std::vector<uint32_t> s;
            const auto pre = tok.encode_segment(prefix, false);
            s.insert(s.end(), pre.begin(), pre.end());
            s.push_back(248058);
            const auto inner = tok.encode_segment(
                "\n<function=" + name + ">\n<parameter=command>\n" + cmd +
                    "\n</parameter>\n</function>\n",
                false);
            s.insert(s.end(), inner.begin(), inner.end());
            s.push_back(248059);
            s.push_back(248046);
            return s;
        };
        const std::string tools_json =
            "[{\"type\":\"function\",\"function\":{\"name\":\"shell\",\"description\":"
            "\"Run a bash command.\",\"parameters\":{\"type\":\"object\",\"properties\":"
            "{\"command\":{\"type\":\"string\"}},\"required\":[\"command\"]}}}]";
        // Non-streaming, max_tokens length stop in the middle of the block.
        {
            backend.queued_tokens.clear();
            const auto script = make_trunc();
            backend.next_tokens = script;
            const int ntok = int(script.size());
            Json body = Json::object();
            body.set("model", Json::str("qwen4-35b-a3b"));
            Json msgs = Json::array();
            Json u = Json::object();
            u.set("role", Json::str("user"));
            u.set("content", Json::str("Run ls /tmp with the shell tool."));
            msgs.arr.push_back(std::move(u));
            body.set("messages", std::move(msgs));
            Json tj;
            CHECK(parse_json(tools_json, tj, err));
            body.set("tools", std::move(tj));
            body.set("enable_thinking", Json::boolean(false));
            body.set("max_tokens", Json::integer(ntok));
            body.set("temperature", Json::number(0.0));
            backend.generate_calls = 0;
            HttpResp r = http_post(port, "/v1/chat/completions", dump_json(body));
            CHECK(r.status == 200);
            Json j;
            CHECK(parse_json(r.body, j, err));
            const Json& ch = j.find("choices")->arr[0];
            CHECK(ch.get_string("finish_reason") == "length");
            const Json* msg = ch.find("message");
            CHECK(msg && msg->get_string("content") == "I'll run that command for you.");
            CHECK(msg && !msg->has("tool_calls"));
            CHECK(backend.generate_calls == 1);
        }
        // Same script, EOS stop (short generation ends before tool block ends).
        {
            backend.queued_tokens.clear();
            auto script = make_trunc();
            script.push_back(248046);
            backend.next_tokens = script;
            Json body = Json::object();
            body.set("model", Json::str("qwen4-35b-a3b"));
            Json msgs = Json::array();
            Json u = Json::object();
            u.set("role", Json::str("user"));
            u.set("content", Json::str("Run ls /tmp with the shell tool."));
            msgs.arr.push_back(std::move(u));
            body.set("messages", std::move(msgs));
            Json tj;
            CHECK(parse_json(tools_json, tj, err));
            body.set("tools", std::move(tj));
            body.set("enable_thinking", Json::boolean(false));
            body.set("max_tokens", Json::integer(128));
            body.set("temperature", Json::number(0.0));
            HttpResp r = http_post(port, "/v1/chat/completions", dump_json(body));
            CHECK(r.status == 200);
            Json j;
            CHECK(parse_json(r.body, j, err));
            const Json& ch = j.find("choices")->arr[0];
            CHECK(ch.get_string("finish_reason") == "stop");
            const Json* msg = ch.find("message");
            CHECK(msg && msg->get_string("content") == "I'll run that command for you.");
            CHECK(msg && !msg->has("tool_calls"));
        }
        // Streaming, same truncated script: no leaked markup in any delta.
        {
            backend.queued_tokens.clear();
            const auto script = make_trunc();
            backend.next_tokens = script;
            const int ntok = int(script.size());
            Json body = Json::object();
            body.set("model", Json::str("qwen4-35b-a3b"));
            Json msgs = Json::array();
            Json u = Json::object();
            u.set("role", Json::str("user"));
            u.set("content", Json::str("Run ls /tmp with the shell tool."));
            msgs.arr.push_back(std::move(u));
            body.set("messages", std::move(msgs));
            Json tj;
            CHECK(parse_json(tools_json, tj, err));
            body.set("tools", std::move(tj));
            body.set("enable_thinking", Json::boolean(false));
            body.set("max_tokens", Json::integer(ntok));
            body.set("temperature", Json::number(0.0));
            body.set("stream", Json::boolean(true));
            backend.generate_calls = 0;
            HttpResp r = http_post(port, "/v1/chat/completions", dump_json(body));
            CHECK(r.status == 200 && r.chunked);
            bool saw_done = false;
            const auto payloads = sse_json_payloads(r.body, &saw_done);
            CHECK(saw_done);
            std::string content, finish;
            int tool_count = 0;
            for (const auto& p : payloads) {
                CHECK(p.find("<tool_call") == std::string::npos);
                CHECK(p.find("<function=") == std::string::npos);
                CHECK(p.find("<parameter=") == std::string::npos);
                CHECK(p.find("</parameter>") == std::string::npos);
                Json j;
                CHECK(parse_json(p, j, err));
                const Json* chs = j.find("choices");
                if (!chs || !chs->is_array() || chs->arr.empty()) continue;
                const Json& ch = chs->arr[0];
                if (ch.has("finish_reason") && !ch.find("finish_reason")->is_null())
                    finish = ch.get_string("finish_reason");
                const Json* delta = ch.find("delta");
                if (delta && delta->is_object()) {
                    content += delta->get_string("content");
                    const Json* tcs = delta->find("tool_calls");
                    if (tcs && tcs->is_array()) tool_count += int(tcs->arr.size());
                }
            }
            CHECK(content == "I'll run that command for you.");
            CHECK(tool_count == 0);
            CHECK(finish == "length");
            CHECK(backend.generate_calls == 1);
        }
        // Trailing partial opener prefix dropped too.
        {
            backend.queued_tokens.clear();
            std::vector<uint32_t> script = tok.encode_segment("Hello <tool_ca", false);
            script.push_back(248046);
            backend.next_tokens = script;
            const std::string body =
                "{\"model\":\"qwen4-35b-a3b\",\"messages\":[{\"role\":\"user\","
                "\"content\":\"hi\"}],\"tools\":[{\"type\":\"function\",\"function\":"
                "{\"name\":\"shell\",\"parameters\":{\"type\":\"object\"}}}],"
                "\"enable_thinking\":false,\"max_tokens\":32}";
            HttpResp r = http_post(port, "/v1/chat/completions", body);
            CHECK(r.status == 200);
            Json j;
            CHECK(parse_json(r.body, j, err));
            const Json* msg = j.find("choices")->arr[0].find("message");
            CHECK(msg && msg->get_string("content") == "Hello ");
            CHECK(msg && !msg->has("tool_calls"));
        }
    }

    // ---- tool_choice validation and semantics (Bug B) ----
    {
        auto make_call = [&](const std::string& prefix, const std::string& name,
                             const std::string& cmd) {
            std::vector<uint32_t> s;
            const auto pre = tok.encode_segment(prefix, false);
            s.insert(s.end(), pre.begin(), pre.end());
            s.push_back(248058);
            const auto inner = tok.encode_segment(
                "\n<function=" + name + ">\n<parameter=command>\n" + cmd +
                    "\n</parameter>\n</function>\n",
                false);
            s.insert(s.end(), inner.begin(), inner.end());
            s.push_back(248059);
            s.push_back(248046);
            return s;
        };
        Json tools_two;
        CHECK(parse_json(
            R"([{"type":"function","function":{"name":"shell","parameters":{"type":"object"}}},)"
            R"({"type":"function","function":{"name":"zeta_tool","parameters":{"type":"object"}}}])",
            tools_two, err));
        auto body_with = [&](const Json& tc, bool with_tools, bool stream) {
            Json body = Json::object();
            body.set("model", Json::str("qwen4-35b-a3b"));
            Json msgs = Json::array();
            Json u = Json::object();
            u.set("role", Json::str("user"));
            u.set("content", Json::str("Run ls /tmp with the shell tool."));
            msgs.arr.push_back(std::move(u));
            body.set("messages", std::move(msgs));
            if (with_tools) body.set("tools", tools_two);
            if (!tc.is_null()) body.set("tool_choice", tc);
            body.set("enable_thinking", Json::boolean(false));
            body.set("max_tokens", Json::integer(64));
            body.set("temperature", Json::number(0.0));
            if (stream) body.set("stream", Json::boolean(true));
            return dump_json(body);
        };
        // none: omits tools from prompt and suppresses any tool-call markup.
        {
            backend.queued_tokens.clear();
            backend.next_tokens = make_call("I cannot call tools here.", "shell", "ls /tmp");
            backend.generate_calls = 0;
            HttpResp r = http_post(port, "/v1/chat/completions",
                                   body_with(Json::str("none"), true, false));
            CHECK(r.status == 200);
            Json j;
            CHECK(parse_json(r.body, j, err));
            const Json& ch = j.find("choices")->arr[0];
            CHECK(ch.get_string("finish_reason") == "stop");
            const Json* msg = ch.find("message");
            // With tool_choice="none" tool parsing is disabled entirely: the
            // model's markup text passes through as ordinary content.
            CHECK(msg && msg->get_string("content").rfind("I cannot call tools here.", 0) == 0);
            CHECK(msg && msg->get_string("content").find("<tool_call>") != std::string::npos);
            CHECK(msg && !msg->has("tool_calls"));
            const std::string prompt = tok.decode(backend.last_prompt);
            CHECK(prompt.find("# Tools") == std::string::npos);
            CHECK(prompt.find("zeta_tool") == std::string::npos);
        }
        // invalid tool_choice values -> 400 invalid_request_error.
        {
            const char* bad_vals[] = {
                "\"bogus-value\"",
                "{\"type\":\"function\"}",
                "{\"type\":\"weird\"}",
                "{\"type\":\"function\",\"function\":{\"name\":\"missing\"}}",
                "123",
                "[\"auto\"]",
            };
            for (const char* bv : bad_vals) {
                Json tc;
                CHECK(parse_json(bv, tc, err));
                HttpResp r = http_post(port, "/v1/chat/completions",
                                       body_with(tc, true, false));
                CHECK(r.status == 400);
                Json j;
                CHECK(parse_json(r.body, j, err));
                const Json* e = j.find("error");
                CHECK(e && e->is_object() &&
                      e->get_string("type") == "invalid_request_error");
            }
            // required without any tools -> 400.
            HttpResp r = http_post(port, "/v1/chat/completions",
                                   body_with(Json::str("required"), false, false));
            CHECK(r.status == 400);
        }
        // specific function: only that tool is advertised/allowed.
        {
            Json tcs = Json::object();
            tcs.set("type", Json::str("function"));
            Json fn = Json::object();
            fn.set("name", Json::str("shell"));
            tcs.set("function", std::move(fn));
            backend.queued_tokens.clear();
            backend.next_tokens = make_call("", "shell", "ls -la /tmp");
            backend.generate_calls = 0;
            HttpResp r = http_post(port, "/v1/chat/completions",
                                   body_with(tcs, true, false));
            CHECK(r.status == 200);
            Json j;
            CHECK(parse_json(r.body, j, err));
            const Json& ch = j.find("choices")->arr[0];
            CHECK(ch.get_string("finish_reason") == "tool_calls");
            const Json* tco = ch.find("message")->find("tool_calls");
            CHECK(tco && tco->is_array() && tco->arr.size() == 1);
            CHECK(tco->arr[0].find("function")->get_string("name") == "shell");
            const std::string prompt = tok.decode(backend.last_prompt);
            CHECK(prompt.find("zeta_tool") == std::string::npos);
            CHECK(prompt.find("shell") != std::string::npos);
            // Emitting the other tool is rejected and retried into shell.
            backend.queued_tokens.clear();
            backend.queued_tokens.push_back(make_call("", "zeta_tool", "x"));
            backend.queued_tokens.push_back(make_call("", "shell", "ls /tmp"));
            backend.generate_calls = 0;
            HttpResp r2 = http_post(port, "/v1/chat/completions",
                                    body_with(tcs, true, false));
            CHECK(r2.status == 200);
            Json j2;
            CHECK(parse_json(r2.body, j2, err));
            const Json* tco2 =
                j2.find("choices")->arr[0].find("message")->find("tool_calls");
            CHECK(tco2 && tco2->is_array() && tco2->arr.size() == 1);
            CHECK(tco2->arr[0].find("function")->get_string("name") == "shell");
            CHECK(backend.generate_calls == 2);
        }
        // required: retries until a valid tool call is produced.
        {
            backend.queued_tokens.clear();
            std::vector<uint32_t> text_only = tok.encode_segment("I will answer in text.", false);
            text_only.push_back(248046);
            backend.queued_tokens.push_back(text_only);
            backend.queued_tokens.push_back(make_call("", "shell", "ls /tmp"));
            backend.generate_calls = 0;
            HttpResp r = http_post(port, "/v1/chat/completions",
                                   body_with(Json::str("required"), true, false));
            CHECK(r.status == 200);
            Json j;
            CHECK(parse_json(r.body, j, err));
            const Json& ch = j.find("choices")->arr[0];
            CHECK(ch.get_string("finish_reason") == "tool_calls");
            const Json* tco = ch.find("message")->find("tool_calls");
            CHECK(tco && tco->is_array() && tco->arr.size() == 1);
            CHECK(tco->arr[0].find("function")->get_string("name") == "shell");
            CHECK(backend.generate_calls == 2);
        }
        // required but model never calls a tool -> clean error, not silent text.
        {
            backend.queued_tokens.clear();
            std::vector<uint32_t> text_only = tok.encode_segment("No tool call.", false);
            text_only.push_back(248046);
            backend.next_tokens = text_only;
            backend.generate_calls = 0;
            HttpResp r = http_post(port, "/v1/chat/completions",
                                   body_with(Json::str("required"), true, false));
            CHECK(r.status == 500);
            Json j;
            CHECK(parse_json(r.body, j, err));
            const Json* e = j.find("error");
            CHECK(e && e->is_object() && e->get_string("type") == "server_error");
            CHECK(e->get_string("message").find("tool_choice") != std::string::npos);
            CHECK(backend.generate_calls == 3);
        }
    }

    // ---- vision input errors map to 400, internal failures stay 500 (Bug C) ----
    {
        auto vision_body = [&]() {
            Json body = Json::object();
            body.set("model", Json::str("qwen4-35b-a3b"));
            Json msgs = Json::array();
            Json u = Json::object();
            u.set("role", Json::str("user"));
            Json parts = Json::array();
            Json p1 = Json::object();
            p1.set("type", Json::str("text"));
            p1.set("text", Json::str("What is in this image?"));
            parts.arr.push_back(std::move(p1));
            Json p2 = Json::object();
            p2.set("type", Json::str("image_url"));
            Json iu = Json::object();
            iu.set("url", Json::str("data:image/png;base64,bm90IGFuIGltYWdl"));
            p2.set("image_url", std::move(iu));
            parts.arr.push_back(std::move(p2));
            u.set("content", std::move(parts));
            msgs.arr.push_back(std::move(u));
            body.set("messages", std::move(msgs));
            body.set("enable_thinking", Json::boolean(false));
            body.set("max_tokens", Json::integer(16));
            return dump_json(body);
        };
        backend.queued_tokens.clear();
        backend.fail_generate = true;
        backend.fail_client_error = true;
        backend.fail_error = "vision encode: image decode failed: unknown image type";
        HttpResp r = http_post(port, "/v1/chat/completions", vision_body());
        CHECK(r.status == 400);
        Json j;
        CHECK(parse_json(r.body, j, err));
        const Json* e = j.find("error");
        CHECK(e && e->is_object() && e->get_string("type") == "invalid_request_error");
        CHECK(e->get_string("message") ==
              "vision encode: image decode failed: unknown image type");
        // Internal backend failure stays 500 server_error.
        backend.fail_client_error = false;
        backend.fail_error = "vision encode: vision vram release: oom";
        HttpResp r2 = http_post(port, "/v1/chat/completions", vision_body());
        CHECK(r2.status == 500);
        Json j2;
        CHECK(parse_json(r2.body, j2, err));
        const Json* e2 = j2.find("error");
        CHECK(e2 && e2->is_object() && e2->get_string("type") == "server_error");
        backend.fail_generate = false;
        backend.fail_error = "mock generate failure";
    }

    // ---- literal tool markers in prose (Bug D) ----
    {
        // No tools: marker text is ordinary content and passes through intact
        // with the full answer after it (non-stream and stream).
        auto literal_script = [&]() {
            std::vector<uint32_t> s;
            auto a = tok.encode_segment("The tag ", false);
            s.insert(s.end(), a.begin(), a.end());
            s.push_back(248058);  // <tool_call> marker token
            auto b = tok.encode_segment(" means a tool call. Closing tag ", false);
            s.insert(s.end(), b.begin(), b.end());
            s.push_back(248059);  // </tool_call> marker token
            auto c = tok.encode_segment(" ends it. Literal <function=shell> example.", false);
            s.insert(s.end(), c.begin(), c.end());
            s.push_back(248046);
            return s;
        };
        {
            backend.queued_tokens.clear();
            backend.next_tokens = literal_script();
            const std::string body =
                "{\"model\":\"qwen4-35b-a3b\",\"messages\":[{\"role\":\"user\","
                "\"content\":\"Explain the tags.\"}],\"enable_thinking\":false,"
                "\"max_tokens\":128,\"temperature\":0}";
            HttpResp r = http_post(port, "/v1/chat/completions", body);
            CHECK(r.status == 200);
            Json j;
            CHECK(parse_json(r.body, j, err));
            const Json& ch = j.find("choices")->arr[0];
            CHECK(ch.get_string("finish_reason") == "stop");
            const Json* msg = ch.find("message");
            CHECK(msg && msg->get_string("content").find("The tag <tool_call> means") !=
                             std::string::npos);
            CHECK(msg && msg->get_string("content").find("Closing tag </tool_call> ends it.") !=
                             std::string::npos);
            CHECK(msg && msg->get_string("content").find("Literal <function=shell> example.") !=
                             std::string::npos);
            CHECK(msg && !msg->has("tool_calls"));
        }
        {
            backend.queued_tokens.clear();
            backend.next_tokens = literal_script();
            const std::string body =
                "{\"model\":\"qwen4-35b-a3b\",\"messages\":[{\"role\":\"user\","
                "\"content\":\"Explain the tags.\"}],\"enable_thinking\":false,"
                "\"max_tokens\":128,\"temperature\":0,\"stream\":true}";
            HttpResp r = http_post(port, "/v1/chat/completions", body);
            CHECK(r.status == 200 && r.chunked);
            bool saw_done = false;
            const auto payloads = sse_json_payloads(r.body, &saw_done);
            CHECK(saw_done);
            std::string content, finish;
            int tool_count = 0;
            for (const auto& p : payloads) {
                Json j;
                CHECK(parse_json(p, j, err));
                const Json* chs = j.find("choices");
                if (!chs || !chs->is_array() || chs->arr.empty()) continue;
                const Json& ch = chs->arr[0];
                if (ch.has("finish_reason") && !ch.find("finish_reason")->is_null())
                    finish = ch.get_string("finish_reason");
                const Json* delta = ch.find("delta");
                if (delta && delta->is_object()) {
                    content += delta->get_string("content");
                    const Json* tcs = delta->find("tool_calls");
                    if (tcs && tcs->is_array()) tool_count += int(tcs->arr.size());
                }
            }
            CHECK(content.find("The tag <tool_call> means") != std::string::npos);
            CHECK(content.find("Closing tag </tool_call> ends it.") != std::string::npos);
            CHECK(content.find("Literal <function=shell> example.") != std::string::npos);
            CHECK(tool_count == 0);
            CHECK(finish == "stop");
        }
        // Tools enabled: literal marker in prose must not swallow following
        // normal text (at most the marker substring itself is redacted).
        {
            const std::string tools_json =
                "[{\"type\":\"function\",\"function\":{\"name\":\"shell\","
                "\"parameters\":{\"type\":\"object\"}}}]";
            auto tools_body = [&](const char* user_text) {
                Json body = Json::object();
                body.set("model", Json::str("qwen4-35b-a3b"));
                Json msgs = Json::array();
                Json u = Json::object();
                u.set("role", Json::str("user"));
                u.set("content", Json::str(user_text));
                msgs.arr.push_back(std::move(u));
                body.set("messages", std::move(msgs));
                Json tj;
                CHECK(parse_json(tools_json, tj, err));
                body.set("tools", std::move(tj));
                body.set("enable_thinking", Json::boolean(false));
                body.set("max_tokens", Json::integer(128));
                body.set("temperature", Json::number(0.0));
                return dump_json(body);
            };
            {
                backend.queued_tokens.clear();
                std::vector<uint32_t> s;
                auto a = tok.encode_segment("The tag ", false);
                s.insert(s.end(), a.begin(), a.end());
                s.push_back(248058);
                auto b = tok.encode_segment(
                    " means a tool call in this format. Keep this text.", false);
                s.insert(s.end(), b.begin(), b.end());
                s.push_back(248046);
                backend.next_tokens = s;
                HttpResp r = http_post(port, "/v1/chat/completions",
                                       tools_body("Explain the tag <tool_call>."));
                CHECK(r.status == 200);
                Json j;
                CHECK(parse_json(r.body, j, err));
                const Json& ch = j.find("choices")->arr[0];
                CHECK(ch.get_string("finish_reason") == "stop");
                const Json* msg = ch.find("message");
                CHECK(msg && msg->get_string("content").find(
                                 "means a tool call in this format. Keep this text.") !=
                                 std::string::npos);
                CHECK(msg && msg->get_string("content").find("<tool_call") == std::string::npos);
                CHECK(msg && !msg->has("tool_calls"));
            }
            {
                backend.queued_tokens.clear();
                std::vector<uint32_t> s = tok.encode_segment(
                    "Closing </tool_call> and opener <function=shell> keep all of this text.",
                    false);
                s.push_back(248046);
                backend.next_tokens = s;
                HttpResp r = http_post(port, "/v1/chat/completions",
                                       tools_body("Show literal markers."));
                CHECK(r.status == 200);
                Json j;
                CHECK(parse_json(r.body, j, err));
                const Json& ch = j.find("choices")->arr[0];
                CHECK(ch.get_string("finish_reason") == "stop");
                const Json* msg = ch.find("message");
                const std::string content = msg ? msg->get_string("content") : "";
                CHECK(content.find("Closing ") != std::string::npos);
                CHECK(content.find("and opener ") != std::string::npos);
                CHECK(content.find("keep all of this text.") != std::string::npos);
                CHECK(content.find("</tool_call>") == std::string::npos);
                CHECK(content.find("<function=") == std::string::npos);
                CHECK(msg && !msg->has("tool_calls"));
            }
        }
    }

    // ---- stop string filter ----
    {
        backend.next_tokens.clear();
        const auto reply = tok.encode_segment("Hello STOP world", false);
        backend.next_tokens.insert(backend.next_tokens.end(), reply.begin(), reply.end());
        backend.next_tokens.push_back(248046);
        const std::string body =
            "{\"model\":\"qwen4-35b-a3b\",\"prompt\":\"x\",\"max_tokens\":16,"
            "\"stop\":[\"STOP\"]}";
        HttpResp r = http_post(port, "/v1/completions", body);
        CHECK(r.status == 200);
        Json j;
        CHECK(parse_json(r.body, j, err));
        CHECK(j.find("choices")->arr[0].get_string("text") == "Hello ");
        CHECK(j.find("choices")->arr[0].get_string("finish_reason") == "stop");
    }

    server.stop();
    srv_thread.join();
    citrus.shutdown();
}

void test_live_security(const std::string& tik_path) {
    section("live Qwen4 security: Host 403, opt-in CORS, API key, local image refusal");
    Tokenizer tok;
    std::string err;
    CHECK(tok.load_tiktoken_model(tik_path, err));

    PrefixAnchorOptions anchor_opts;
    anchor_opts.max_anchors = 1;
    anchor_opts.bytes_per_anchor = 64;
    anchor_opts.use_mlock = false;
    PrefixAnchorCache anchors(anchor_opts);
    MockBackend backend;

    CitrusServerOptions sopts;
    sopts.served_model_name = "qwen4-35b-a3b";
    sopts.display_model = "Qwen4-35B-A3B";
    sopts.model_dir = "mock-model";
    sopts.default_reasoning_effort = "off";
    sopts.default_max_tokens = 16;
    sopts.enable_system_stats = false;
    sopts.api_key = "test-api-key";

    CitrusServer citrus(backend, tok, anchors, sopts);
    HttpServerOptions hopts;
    hopts.host = "127.0.0.1";
    hopts.port = 0;
    hopts.max_body_bytes = 1 << 20;
    hopts.io_timeout_ms = 5000;
    hopts.cors_origin = "https://allowed.example";
    hopts.allowed_hosts = {"api.local.test"};
    HttpServer server(hopts);
    citrus.register_routes(server);
    CHECK(server.start(err));
    const int port = server.bound_port();
    CHECK(port > 0);
    std::thread srv_thread([&]() { server.serve_forever(); });

    auto raw_req = [&](const std::string& method, const std::string& path,
                       const std::string& host, const std::string& extra_headers = {},
                       const std::string& body = {}) {
        std::string raw = method + " " + path + " HTTP/1.1\r\nHost: " + host + "\r\n";
        raw += extra_headers;
        if (!body.empty()) {
            raw += "Content-Type: application/json\r\nContent-Length: " +
                   std::to_string(body.size()) + "\r\n";
        }
        raw += "Connection: close\r\n\r\n";
        raw += body;
        return http_exchange(port, raw);
    };

    // Foreign Host headers are rejected with 403 before endpoint dispatch.
    for (const char* bad_host : {"evil.example:8088", "127.0.0.1.evil.com", "192.168.5.5"}) {
        HttpResp r = raw_req("GET", "/health", bad_host);
        CHECK(r.status == 403);
        Json j;
        CHECK(parse_json(r.body, j, err));
        const Json* e = j.find("error");
        CHECK(e && e->is_object() && e->get_string("message") == "forbidden host header");
    }
    // Allowed Host values: loopback forms + explicit --allow-host.
    for (const std::string& host :
         {std::string("localhost"), std::string("localhost:") + std::to_string(port),
          std::string("127.0.0.1:") + std::to_string(port),
          std::string("[::1]:") + std::to_string(port), std::string("api.local.test")}) {
        HttpResp r = raw_req("GET", "/health", host);
        CHECK(r.status == 200);
    }

    // Opt-in CORS: matching origin emits ACAO + Vary; mismatch omits ACAO.
    {
        HttpResp ok = raw_req("GET", "/health", "localhost",
                              "Origin: https://allowed.example\r\n");
        CHECK(ok.status == 200);
        CHECK(ok.header("Access-Control-Allow-Origin") == "https://allowed.example");
        CHECK(ok.header("Vary") == "Origin");
        HttpResp evil = raw_req("GET", "/health", "localhost",
                                "Origin: https://evil.example\r\n");
        CHECK(evil.status == 200);
        CHECK(evil.header("Access-Control-Allow-Origin").empty());
        CHECK(evil.header("Vary") == "Origin");
        HttpResp pre = raw_req("OPTIONS", "/v1/chat/completions", "localhost",
                               "Origin: https://allowed.example\r\n"
                               "Access-Control-Request-Method: POST\r\n");
        CHECK(pre.status == 204);
        CHECK(pre.header("Access-Control-Allow-Origin") == "https://allowed.example");
        CHECK(pre.header("Access-Control-Allow-Methods") == "GET, POST, OPTIONS");
    }

    // API key: /health is public; /stats and /v1/* require Bearer; 401 has
    // WWW-Authenticate: Bearer.
    {
        HttpResp h = raw_req("GET", "/health", "localhost");
        CHECK(h.status == 200);
        for (const char* p : {"/v1/models", "/stats", "/v1/stats"}) {
            HttpResp r = raw_req("GET", p, "localhost");
            CHECK(r.status == 401);
            CHECK(r.header("WWW-Authenticate") == "Bearer");
            Json j;
            CHECK(parse_json(r.body, j, err));
            const Json* e = j.find("error");
            CHECK(e && e->get_string("type") == "authentication_error");
        }
        HttpResp wrong = raw_req("GET", "/v1/models", "localhost",
                                 "Authorization: Bearer wrong-key\r\n");
        CHECK(wrong.status == 401);
        HttpResp ok = raw_req("GET", "/v1/models", "localhost",
                              "Authorization: Bearer test-api-key\r\n");
        CHECK(ok.status == 200);
        HttpResp ok_stats = raw_req("GET", "/stats", "localhost",
                                    "Authorization: Bearer test-api-key\r\n");
        CHECK(ok_stats.status == 200);
    }

    // Local image_url paths/file:// are refused and never echo filesystem paths.
    {
        backend.resolve_image_refs = true;
        backend.fail_client_error = true;
        backend.generate_calls = 0;
        auto vision_body = [](const std::string& url) {
            Json body = Json::object();
            body.set("model", Json::str("qwen4-35b-a3b"));
            Json msgs = Json::array();
            Json u = Json::object();
            u.set("role", Json::str("user"));
            Json parts = Json::array();
            Json p1 = Json::object();
            p1.set("type", Json::str("text"));
            p1.set("text", Json::str("What is in this image?"));
            parts.arr.push_back(std::move(p1));
            Json p2 = Json::object();
            p2.set("type", Json::str("image_url"));
            Json iu = Json::object();
            iu.set("url", Json::str(url));
            p2.set("image_url", std::move(iu));
            parts.arr.push_back(std::move(p2));
            u.set("content", std::move(parts));
            msgs.arr.push_back(std::move(u));
            body.set("messages", std::move(msgs));
            body.set("enable_thinking", Json::boolean(false));
            body.set("max_tokens", Json::integer(16));
            body.set("temperature", Json::integer(0));
            return dump_json(body);
        };
        for (const std::string& url :
             {std::string("/etc/hosts"), std::string("file:///etc/hosts")}) {
            HttpResp r = raw_req("POST", "/v1/chat/completions", "localhost",
                                 "Authorization: Bearer test-api-key\r\n",
                                 vision_body(url));
            CHECK(r.status == 400);
            Json j;
            CHECK(parse_json(r.body, j, err));
            const Json* e = j.find("error");
            CHECK(e && e->is_object());
            const std::string msg = e ? e->get_string("message") : "";
            CHECK(msg.find("local image paths are disabled") != std::string::npos);
            CHECK(msg.find("/etc/hosts") == std::string::npos);
            CHECK(msg.find("file://") == std::string::npos);
        }
        CHECK(backend.generate_calls == 0);
        backend.resolve_image_refs = false;
        backend.fail_client_error = false;
    }

    server.stop();
    srv_thread.join();
    citrus.shutdown();
}

void test_live_mg_mock(const std::string& tik_path) {
    section("live Muse Glimmer mock backend: M8 stats, reasoning, SSE, vision, security");
    Tokenizer tok;
    std::string err;
    CHECK(tok.load_tiktoken_model(tik_path, err));

    PrefixAnchorOptions anchor_opts;
    anchor_opts.max_anchors = 0;
    anchor_opts.use_mlock = false;
    PrefixAnchorCache anchors(anchor_opts);
    MockMGBackend backend;

    CitrusServerOptions sopts;
    sopts.served_model_name = "muse-glimmer-1.5-30b";
    sopts.display_model = "Muse-Glimmer-1.5-30B";
    sopts.model_dir = "mock-mg.gguf";
    sopts.default_reasoning_effort = "xhigh";
    sopts.default_max_tokens = 64;
    sopts.enable_system_stats = false;
    CitrusServer citrus(backend, tok, anchors, sopts);
    HttpServerOptions hopts;
    hopts.host = "127.0.0.1";
    hopts.port = 0;
    hopts.max_body_bytes = 1 << 20;
    hopts.io_timeout_ms = 5000;
    HttpServer server(hopts);
    citrus.register_routes(server);
    CHECK(server.start(err));
    const int port = server.bound_port();
    CHECK(port > 0);
    std::thread srv_thread([&]() { server.serve_forever(); });

    auto encode = [&](const char* text) { return tok.encode_segment(text, false); };
    auto make_chat_script = [&](const char* think, const char* content) {
        std::vector<uint32_t> s;
        s.push_back(248068);  // Qwen4 think open (mock fallback parser)
        const auto r = encode(think);
        s.insert(s.end(), r.begin(), r.end());
        s.push_back(248069);  // think close
        const auto c = encode(content);
        s.insert(s.end(), c.begin(), c.end());
        s.push_back(248046);  // terminal
        return s;
    };
    auto raw_req = [&](const std::string& method, const std::string& path,
                       const std::string& host,
                       const std::string& extra_headers = {},
                       const std::string& body = {}) {
        std::string raw = method + " " + path + " HTTP/1.1\r\nHost: " + host + "\r\n";
        raw += extra_headers;
        if (!body.empty()) {
            raw += "Content-Type: application/json\r\nContent-Length: " +
                   std::to_string(body.size()) + "\r\n";
        }
        raw += "Connection: close\r\n\r\n";
        raw += body;
        return http_exchange(port, raw);
    };

    // ---- /health, /v1/models, /stats, /metrics ----
    {
        HttpResp h = http_get(port, "/health");
        CHECK(h.status == 200);
        Json j;
        CHECK(parse_json(h.body, j, err));
        CHECK(j.get_string("status") == "ok");
        CHECK(j.get_bool("ready"));
        CHECK(j.get_string("model") == "muse-glimmer-1.5-30b");
        CHECK(j.get_int("max_seq_len") == 65536);
        CHECK(j.get_string("version") == "0.1.0-m8");
        CHECK(j.has("vision_cache"));
    }
    {
        HttpResp m = http_get(port, "/v1/models");
        CHECK(m.status == 200);
        Json j;
        CHECK(parse_json(m.body, j, err));
        const Json* data = j.find("data");
        CHECK(data && data->is_array() && data->arr.size() == 1);
        CHECK(data->arr[0].get_string("id") == "muse-glimmer-1.5-30b");
        CHECK(data->arr[0].get_int("max_model_len") == 65536);
    }

    // ---- dialect-driven reasoning_effort validation ----
    {
        for (const char* effort : {"low", "medium", "high", "xhigh"}) {
            backend.generate_calls = 0;
            backend.next_tokens = make_chat_script("r", "ok");
            Json body = Json::object();
            body.set("model", Json::str("muse-glimmer-1.5-30b"));
            Json msgs = Json::array();
            Json u = Json::object();
            u.set("role", Json::str("user"));
            u.set("content", Json::str("hi"));
            msgs.push_back(std::move(u));
            body.set("messages", std::move(msgs));
            body.set("reasoning_effort", Json::str(effort));
            body.set("max_tokens", Json::integer(16));
            body.set("temperature", Json::integer(0));
            HttpResp r = http_post(port, "/v1/chat/completions", dump_json(body));
            CHECK(r.status == 200);
            CHECK(backend.generate_calls == 1);
        }
        for (const char* bad : {"off", "max"}) {
            backend.generate_calls = 0;
            Json body = Json::object();
            Json msgs = Json::array();
            Json u = Json::object();
            u.set("role", Json::str("user"));
            u.set("content", Json::str("hi"));
            msgs.push_back(std::move(u));
            body.set("messages", std::move(msgs));
            body.set("reasoning_effort", Json::str(bad));
            body.set("max_tokens", Json::integer(8));
            HttpResp r = http_post(port, "/v1/chat/completions", dump_json(body));
            CHECK(r.status == 400);
            CHECK(backend.generate_calls == 0);
            Json j;
            CHECK(parse_json(r.body, j, err));
            const Json* e = j.find("error");
            CHECK(e && e->get_string("message").find("Unsupported reasoning_effort") !=
                           std::string::npos);
        }
        // reasoningEffort alias + reasoning.effort alias accepted
        {
            backend.next_tokens = make_chat_script("r", "ok");
            Json body = Json::object();
            Json msgs = Json::array();
            Json u = Json::object();
            u.set("role", Json::str("user"));
            u.set("content", Json::str("hi"));
            msgs.push_back(std::move(u));
            body.set("messages", std::move(msgs));
            body.set("reasoningEffort", Json::str("medium"));
            body.set("max_tokens", Json::integer(8));
            HttpResp r = http_post(port, "/v1/chat/completions", dump_json(body));
            CHECK(r.status == 200);
        }
    }

    // ---- non-streaming M8 telemetry + /stats + /metrics ----
    {
        backend.generate_calls = 0;
        backend.next_tokens = make_chat_script("thinking", "hello");
        Json body = Json::object();
        body.set("model", Json::str("muse-glimmer-1.5-30b"));
        Json msgs = Json::array();
        Json u = Json::object();
        u.set("role", Json::str("user"));
        u.set("content", Json::str("hi"));
        msgs.push_back(std::move(u));
        body.set("messages", std::move(msgs));
        body.set("reasoning_effort", Json::str("medium"));
        body.set("temperature", Json::number(0.7));
        body.set("top_p", Json::number(0.9));
        body.set("top_k", Json::integer(42));
        body.set("max_tokens", Json::integer(16));
        HttpResp r = http_post(port, "/v1/chat/completions", dump_json(body));
        CHECK(r.status == 200);
        Json j;
        CHECK(parse_json(r.body, j, err));
        const Json* ch = j.find("choices");
        CHECK(ch && ch->is_array() && ch->arr.size() == 1);
        CHECK(ch->arr[0].get_string("finish_reason") == "stop");
        const Json* msg = ch->arr[0].find("message");
        CHECK(msg && msg->get_string("reasoning_content") == "thinking");
        CHECK(msg && msg->get_string("content") == "hello");
        CHECK(backend.last_temperature == 0.7);
        CHECK(backend.last_top_p == 0.9);
        CHECK(backend.last_top_k == 42);

        HttpResp s = http_get(port, "/stats");
        CHECK(s.status == 200);
        Json sj;
        CHECK(parse_json(s.body, sj, err));
        CHECK(sj.get_string("engine") == "mg");
        CHECK(sj.get_string("family_id") == "muse_glimmer");
        CHECK(sj.get_string("server_version") == "0.1.0-m8");
        CHECK(sj.get_string("config_hash") == "mgmockhash1234567");
        const Json* experts = sj.find("experts");
        CHECK(experts && experts->get_int("total") == 0 &&
              experts->get_int("hot") == 0 && !experts->get_bool("is_moe"));
        const Json* pc = sj.find("prefix_cache");
        CHECK(pc && pc->get_int("prompt_ends_max") == 1 &&
              pc->get_int("prompt_ends_used") == 1);
        const Json* live = sj.find("live");
        CHECK(live && live->get_double("effective_prefill_tok_s") == 630.0);
        CHECK(live && live->get_double("prefix_hit_pct") > 0.0);
        const Json* lr = sj.find("last_request");
        CHECK(lr && lr->is_object());
        CHECK(lr->get_int("cached_tokens") == backend.last_cached_tokens &&
              lr->get_int("cached_tokens") == 4);
        CHECK(lr->get_string("prefill_mode") == "partial_swa");
        CHECK(lr->get_double("temperature") == 0.7);
        CHECK(lr->get_double("top_p") == 0.9);
        CHECK(lr->get_int("top_k") == 42);
        CHECK(lr->get_double("effective_prefill_tok_s") == 630.0);
        CHECK(lr->get_double("prefix_hit_pct") > 0.0);
        CHECK(sj.get_int("requests_total") >= 1);
        CHECK(sj.get_int("prompt_tokens_total") > 0);
        CHECK(sj.get_int("completion_tokens_total") > 0);

        HttpResp m = http_get(port, "/metrics");
        CHECK(m.status == 200);
        CHECK(m.header("Content-Type").find("text/plain") != std::string::npos);
        CHECK(m.body.find("citrusmaxima_uptime_seconds ") != std::string::npos);
        CHECK(m.body.find("citrusmaxima_requests_total ") != std::string::npos);
        CHECK(m.body.find("citrusmaxima_prompt_tokens_total ") != std::string::npos);
        CHECK(m.body.find("citrusmaxima_completion_tokens_total ") != std::string::npos);
        CHECK(m.body.find("citrusmaxima_effective_prefill_tok_s ") != std::string::npos);
        CHECK(m.body.find("citrusmaxima_prefix_prompt_ends_used ") != std::string::npos);
        CHECK(m.body.find("citrusmaxima_prefix_cache_hits_total ") != std::string::npos);
        // Validate Prometheus exposition structure line-by-line.
        size_t pos = 0;
        int data_lines = 0;
        bool format_ok = true;
        while (pos < m.body.size()) {
            size_t nl = m.body.find('\n', pos);
            std::string line = nl == std::string::npos ? m.body.substr(pos)
                                                       : m.body.substr(pos, nl - pos);
            pos = nl == std::string::npos ? m.body.size() : nl + 1;
            if (line.empty()) continue;
            if (line.rfind("# HELP ", 0) == 0 || line.rfind("# TYPE ", 0) == 0) {
                CHECK(line.size() > 10);
                continue;
            }
            if (line[0] == '#') { format_ok = false; break; }
            const size_t sp = line.find(' ');
            if (sp == std::string::npos) { format_ok = false; break; }
            const std::string name = line.substr(0, sp);
            const std::string val = line.substr(sp + 1);
            if (name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_:0123456789") !=
                std::string::npos) {
                format_ok = false;
                break;
            }
            char* endp = nullptr;
            const double v = std::strtod(val.c_str(), &endp);
            if (!endp || *endp != '\0' || !std::isfinite(v)) {
                format_ok = false;
                break;
            }
            ++data_lines;
        }
        CHECK(format_ok);
        CHECK(data_lines >= 20);
    }

    // ---- streaming SSE: reasoning_content + content + include_usage ----
    {
        backend.next_tokens = make_chat_script("think", "answer");
        Json body = Json::object();
        body.set("model", Json::str("muse-glimmer-1.5-30b"));
        Json msgs = Json::array();
        Json u = Json::object();
        u.set("role", Json::str("user"));
        u.set("content", Json::str("stream"));
        msgs.push_back(std::move(u));
        body.set("messages", std::move(msgs));
        body.set("reasoning_effort", Json::str("low"));
        body.set("max_tokens", Json::integer(16));
        body.set("temperature", Json::integer(0));
        body.set("stream", Json::boolean(true));
        Json so = Json::object();
        so.set("include_usage", Json::boolean(true));
        body.set("stream_options", std::move(so));
        HttpResp r = http_post(port, "/v1/chat/completions", dump_json(body));
        CHECK(r.status == 200 && r.chunked);
        bool saw_done = false;
        const auto payloads = sse_json_payloads(r.body, &saw_done);
        CHECK(saw_done);
        std::string reasoning, content, finish;
        bool saw_usage = false;
        for (const auto& p : payloads) {
            Json j;
            CHECK(parse_json(p, j, err));
            if (j.get_string("object") == "chat.completion.chunk") {
                const Json* chs = j.find("choices");
                if (chs && chs->is_array() && !chs->arr.empty()) {
                    const Json& ch = chs->arr[0];
                    if (ch.has("finish_reason") && ch.find("finish_reason")->is_string())
                        finish = ch.get_string("finish_reason");
                    const Json* d = ch.find("delta");
                    if (d && d->is_object()) {
                        reasoning += d->get_string("reasoning_content");
                        content += d->get_string("content");
                    }
                }
                const Json* uj = j.find("usage");
                if (uj && uj->is_object()) saw_usage = true;
            }
        }
        CHECK(reasoning == "think");
        CHECK(content == "answer");
        CHECK(finish == "stop");
        CHECK(saw_usage);
    }

    // ---- stop string, max_tokens length, mid-stream cancel ----
    {
        backend.next_tokens.clear();
        backend.next_tokens.push_back(248069);  // close reasoning -> content
        const auto stop_reply = encode("Hello STOP world");
        backend.next_tokens.insert(backend.next_tokens.end(), stop_reply.begin(),
                                   stop_reply.end());
        backend.next_tokens.push_back(248046);
        Json body = Json::object();
        Json msgs = Json::array();
        Json u = Json::object();
        u.set("role", Json::str("user"));
        u.set("content", Json::str("stop"));
        msgs.push_back(std::move(u));
        body.set("messages", std::move(msgs));
        body.set("stop", Json::str("STOP"));
        body.set("max_tokens", Json::integer(16));
        body.set("temperature", Json::integer(0));
        HttpResp r = http_post(port, "/v1/chat/completions", dump_json(body));
        CHECK(r.status == 200);
        Json j;
        CHECK(parse_json(r.body, j, err));
        const Json& ch = j.find("choices")->arr[0];
        CHECK(ch.get_string("finish_reason") == "stop");
        CHECK(ch.find("message")->get_string("content") == "Hello ");
    }
    {
        backend.next_tokens = encode("one two three four");
        if (backend.next_tokens.size() < 2) backend.next_tokens.push_back(1);
        Json body = Json::object();
        Json msgs = Json::array();
        Json u = Json::object();
        u.set("role", Json::str("user"));
        u.set("content", Json::str("len"));
        msgs.push_back(std::move(u));
        body.set("messages", std::move(msgs));
        body.set("max_tokens", Json::integer(1));
        body.set("temperature", Json::integer(0));
        HttpResp r = http_post(port, "/v1/chat/completions", dump_json(body));
        CHECK(r.status == 200);
        Json j;
        CHECK(parse_json(r.body, j, err));
        const Json& ch = j.find("choices")->arr[0];
        CHECK(ch.get_string("finish_reason") == "length");
    }
    {
        backend.cancel_after = 1;
        std::vector<uint32_t> cancel_script;
        cancel_script.push_back(248068);
        const auto c = encode("partial");
        cancel_script.insert(cancel_script.end(), c.begin(), c.end());
        backend.next_tokens = cancel_script;
        Json body = Json::object();
        Json msgs = Json::array();
        Json u = Json::object();
        u.set("role", Json::str("user"));
        u.set("content", Json::str("cancel"));
        msgs.push_back(std::move(u));
        body.set("messages", std::move(msgs));
        body.set("max_tokens", Json::integer(16));
        body.set("stream", Json::boolean(true));
        HttpResp r = http_post(port, "/v1/chat/completions", dump_json(body));
        CHECK(r.status == 200 && r.chunked);
        bool saw_done = false;
        const auto payloads = sse_json_payloads(r.body, &saw_done);
        CHECK(saw_done);
        bool saw_cancelled = false;
        for (const auto& p : payloads) {
            Json j;
            CHECK(parse_json(p, j, err));
            const Json* chs = j.find("choices");
            if (chs && chs->is_array() && !chs->arr.empty()) {
                const Json& ch = chs->arr[0];
                if (ch.get_string("finish_reason") == "cancelled") saw_cancelled = true;
            }
        }
        CHECK(saw_cancelled);
        backend.cancel_after = 0;
        HttpResp s = http_get(port, "/stats");
        Json sj;
        CHECK(parse_json(s.body, sj, err));
        CHECK(sj.get_int("cancellations_total") >= 1);
    }

    server.stop();
    srv_thread.join();
    citrus.shutdown();

    // ---- security hardening parity on MG mock ----
    {
        PrefixAnchorOptions so_anchor;
        so_anchor.max_anchors = 0;
        so_anchor.use_mlock = false;
        PrefixAnchorCache s_anchors(so_anchor);
        MockMGBackend s_backend;
        CitrusServerOptions ssopts;
        ssopts.served_model_name = "muse-glimmer-1.5-30b";
        ssopts.display_model = "Muse-Glimmer-1.5-30B";
        ssopts.default_reasoning_effort = "xhigh";
        ssopts.default_max_tokens = 16;
        ssopts.enable_system_stats = false;
        ssopts.api_key = "mg-test-key";
        CitrusServer scitrus(s_backend, tok, s_anchors, ssopts);
        HttpServerOptions shopts;
        shopts.host = "127.0.0.1";
        shopts.port = 0;
        shopts.max_body_bytes = 1 << 20;
        shopts.io_timeout_ms = 5000;
        shopts.cors_origin = "https://allowed.example";
        shopts.allowed_hosts = {"api.mg.test"};
        HttpServer sserver(shopts);
        scitrus.register_routes(sserver);
        CHECK(sserver.start(err));
        const int sport = sserver.bound_port();
        CHECK(sport > 0);
        std::thread st([&]() { sserver.serve_forever(); });
        auto sreq = [&](const std::string& method, const std::string& path,
                        const std::string& host,
                        const std::string& extra = {},
                        const std::string& body = {}) {
            std::string raw = method + " " + path + " HTTP/1.1\r\nHost: " + host + "\r\n";
            raw += extra;
            if (!body.empty()) {
                raw += "Content-Type: application/json\r\nContent-Length: " +
                       std::to_string(body.size()) + "\r\n";
            }
            raw += "Connection: close\r\n\r\n";
            raw += body;
            return http_exchange(sport, raw);
        };
        // Host header 403
        for (const char* bad_host : {"evil.example:8090", "127.0.0.1.evil.com"}) {
            HttpResp r = sreq("GET", "/health", bad_host);
            CHECK(r.status == 403);
        }
        for (const std::string& host :
             {std::string("localhost"), std::string("api.mg.test"),
              std::string("127.0.0.1:") + std::to_string(sport)}) {
            CHECK(sreq("GET", "/health", host).status == 200);
        }
        // Opt-in CORS
        {
            HttpResp ok = sreq("GET", "/health", "localhost",
                                "Origin: https://allowed.example\r\n");
            CHECK(ok.status == 200);
            CHECK(ok.header("Access-Control-Allow-Origin") == "https://allowed.example");
            HttpResp evil = sreq("GET", "/health", "localhost",
                                 "Origin: https://evil.example\r\n");
            CHECK(evil.header("Access-Control-Allow-Origin").empty());
            HttpResp pre = sreq("OPTIONS", "/v1/chat/completions", "localhost",
                                "Origin: https://allowed.example\r\n"
                                "Access-Control-Request-Method: POST\r\n");
            CHECK(pre.status == 204);
            CHECK(pre.header("Access-Control-Allow-Origin") == "https://allowed.example");
        }
        // API key: MG legacy public endpoints remain public; generation routes require key.
        {
            CHECK(sreq("GET", "/health", "localhost").status == 200);
            CHECK(sreq("GET", "/stats", "localhost").status == 200);
            CHECK(sreq("GET", "/metrics", "localhost").status == 200);
            CHECK(sreq("GET", "/v1/models", "localhost").status == 200);
            Json body = Json::object();
            Json msgs = Json::array();
            Json u = Json::object();
            u.set("role", Json::str("user"));
            u.set("content", Json::str("hi"));
            msgs.push_back(std::move(u));
            body.set("messages", std::move(msgs));
            body.set("max_tokens", Json::integer(8));
            const std::string b = dump_json(body);
            HttpResp unauth = sreq("POST", "/v1/chat/completions", "localhost", {}, b);
            CHECK(unauth.status == 401);
            CHECK(unauth.header("WWW-Authenticate") == "Bearer");
            HttpResp wrong = sreq("POST", "/v1/chat/completions", "localhost",
                                  "Authorization: Bearer wrong-key\r\n", b);
            CHECK(wrong.status == 401);
            s_backend.next_tokens = make_chat_script("r", "ok");
            HttpResp ok = sreq("POST", "/v1/chat/completions", "localhost",
                               "Authorization: Bearer mg-test-key\r\n", b);
            CHECK(ok.status == 200);
        }
        // Local image refusal without --image-root
        {
            s_backend.resolve_image_refs = true;
            s_backend.generate_calls = 0;
            auto image_body = [&](const std::string& url) {
                Json body = Json::object();
                Json msgs = Json::array();
                Json u = Json::object();
                u.set("role", Json::str("user"));
                Json parts = Json::array();
                Json p1 = Json::object();
                p1.set("type", Json::str("text"));
                p1.set("text", Json::str("look"));
                parts.push_back(std::move(p1));
                Json p2 = Json::object();
                p2.set("type", Json::str("image_url"));
                Json iu = Json::object();
                iu.set("url", Json::str(url));
                p2.set("image_url", std::move(iu));
                parts.push_back(std::move(p2));
                u.set("content", std::move(parts));
                msgs.push_back(std::move(u));
                body.set("messages", std::move(msgs));
                body.set("reasoning_effort", Json::str("low"));
                body.set("max_tokens", Json::integer(8));
                return dump_json(body);
            };
            for (const std::string& url :
                 {std::string("/etc/hosts"), std::string("file:///etc/hosts")}) {
                HttpResp r = sreq("POST", "/v1/chat/completions", "localhost",
                                  "Authorization: Bearer mg-test-key\r\n",
                                  image_body(url));
                CHECK(r.status == 400);
                Json j;
                CHECK(parse_json(r.body, j, err));
                const Json* e = j.find("error");
                CHECK(e && e->get_string("message").find(
                              "local image paths are disabled") != std::string::npos);
                CHECK(!e || e->get_string("message").find("/etc/hosts") ==
                               std::string::npos);
            }
            // Vision-disabled --no-vision mock path: 400 unsupported_content.
            s_backend.vision_disabled = true;
            HttpResp vr = sreq("POST", "/v1/chat/completions", "localhost",
                               "Authorization: Bearer mg-test-key\r\n",
                               image_body("data:image/png;base64,bm90"));
            CHECK(vr.status == 400);
            Json vj;
            CHECK(parse_json(vr.body, vj, err));
            const Json* ve = vj.find("error");
            CHECK(ve && ve->get_string("type") == "unsupported_content");
            CHECK(s_backend.generate_calls == 0);
            s_backend.vision_disabled = false;
            s_backend.resolve_image_refs = false;
        }
        sserver.stop();
        st.join();
        scitrus.shutdown();
    }
}

void test_live_m5_mock(const std::string& tik_path) {
    section("live Mistral 5 mock backend: M5 protocol, SSE, tools, vision, security");
    Tokenizer tok;
    std::string err;
    CHECK(tok.load_tiktoken_model(tik_path, err));

    PrefixAnchorOptions anchor_opts;
    anchor_opts.max_anchors = 0;
    anchor_opts.use_mlock = false;
    PrefixAnchorCache anchors(anchor_opts);
    MockM5Backend backend;

    CitrusServerOptions sopts;
    sopts.served_model_name = "nemochonk";
    sopts.display_model = "NemoChonk-95B-A7B";
    sopts.model_dir = "mock-m5.gguf";
    sopts.default_reasoning_effort = "high";
    sopts.default_max_tokens = 64;
    sopts.default_temperature = 0.0;
    sopts.default_top_p = 1.0;
    sopts.default_top_k = 0;
    sopts.enable_system_stats = false;
    CitrusServer citrus(backend, tok, anchors, sopts);
    HttpServerOptions hopts;
    hopts.host = "127.0.0.1";
    hopts.port = 0;
    hopts.max_body_bytes = 1 << 20;
    hopts.io_timeout_ms = 5000;
    HttpServer server(hopts);
    citrus.register_routes(server);
    CHECK(server.start(err));
    const int port = server.bound_port();
    CHECK(port > 0);
    std::thread srv_thread([&]() { server.serve_forever(); });

    // ---- /health, /v1/models, /stats, /metrics ----
    {
        HttpResp h = http_get(port, "/health");
        CHECK(h.status == 200);
        Json j;
        CHECK(parse_json(h.body, j, err));
        CHECK(j.get_string("status") == "ok");
        CHECK(j.get_bool("ready"));
        CHECK(j.get_string("engine") == "m5");
        CHECK(j.get_string("model") == "nemochonk");
        CHECK(j.get_string("display_model") == "NemoChonk-95B-A7B");
        CHECK(j.get_int("max_seq_len") == 204800);
        CHECK(j.get_string("model_path") == "mock-m5.gguf");
        CHECK(j.get_string("drafter") == "MTP-3 + suffix");
        CHECK(j.get_string("vision_mode") == "dynamic");
    }
    {
        HttpResp m = http_get(port, "/v1/models");
        CHECK(m.status == 200);
        Json j;
        CHECK(parse_json(m.body, j, err));
        const Json* data = j.find("data");
        CHECK(data && data->is_array() && data->arr.size() == 1);
        CHECK(data->arr[0].get_string("id") == "nemochonk");
        CHECK(data->arr[0].get_int("max_model_len") == 204800);
        CHECK(data->arr[0].get_int("context_length") == 204800);
    }
    {
        HttpResp s = http_get(port, "/stats");
        CHECK(s.status == 200);
        Json sj;
        CHECK(parse_json(s.body, sj, err));
        CHECK(sj.get_string("engine") == "m5");
        CHECK(sj.get_string("family_id") == "mistral5");
        CHECK(sj.get_string("config_hash") == "m5mockhash123456");
        CHECK(sj.get_string("model") == "NemoChonk-95B-A7B");
        CHECK(sj.get_string("served_model") == "nemochonk");
        CHECK(sj.get_string("model_path") == "mock-m5.gguf");
        const Json* experts = sj.find("experts");
        CHECK(experts && experts->get_bool("is_moe") &&
              experts->get_int("total") == 512 &&
              experts->get_int("hot") == 42 &&
              experts->get_double("hit_rate") == 0.5 &&
              experts->get_int("cache_bytes") == 2048);
        const Json* pc = sj.find("prefix_cache");
        CHECK(pc && pc->get_int("anchors_used") == 1 &&
              pc->get_int("anchors_max") == 8 &&
              pc->get_int("prompt_ends_used") == 2 &&
              pc->get_int("prompt_ends_max") == 8 &&
              pc->get_int("snapshots_used") == 1 &&
              pc->get_int("snapshots_max") == 8 &&
              pc->get_int("snapshot_bytes") == 4096 &&
              pc->get_int("saved_prefill_tokens") == 100);
        const Json* gpu = sj.find("gpu");
        CHECK(gpu && gpu->is_object() && gpu->has("vram_used_bytes") &&
              gpu->has("pcie_gen"));
        const Json* sysj = sj.find("system");
        CHECK(sysj && sysj->is_object() && sysj->has("cpu_pct") &&
              sysj->has("ram_used_bytes"));
        const Json* ctr = sj.find("counters");
        CHECK(ctr && ctr->get_int("computed_prefill_tokens") == 123);
        const Json* tp = sj.find("throughput_tokens_per_second");
        CHECK(tp && tp->get_double("decode") == 50.0);
        CHECK(sj.find("requests") && sj.find("tokens"));
    }
    {
        HttpResp m = http_get(port, "/metrics");
        CHECK(m.status == 200);
        CHECK(m.header("Content-Type").find("text/plain") != std::string::npos);
        CHECK(m.body.find("citrusmaxima_requests_total ") != std::string::npos);
        CHECK(m.body.find("citrusmaxima_experts_total ") != std::string::npos);
        CHECK(m.body.find("citrusmaxima_prefix_cache_hits_total ") != std::string::npos);
    }

    // ---- reasoning_effort low|high|max valid; off|medium|xhigh 400 ----
    {
        auto make_body = [&](const Json* effort_override) {
            Json body = Json::object();
            body.set("model", Json::str("nemochonk"));
            Json msgs = Json::array();
            Json u = Json::object();
            u.set("role", Json::str("user"));
            u.set("content", Json::str("hi"));
            msgs.push_back(std::move(u));
            body.set("messages", std::move(msgs));
            if (effort_override) body.set("reasoning_effort", *effort_override);
            body.set("max_tokens", Json::integer(8));
            body.set("temperature", Json::integer(0));
            return body;
        };
        for (const char* effort : {"low", "high", "max"}) {
            backend.generate_calls = 0;
            backend.next_tokens = {103, 2};
            Json body = make_body(nullptr);
            body.set("reasoning_effort", Json::str(effort));
            HttpResp r = http_post(port, "/v1/chat/completions", dump_json(body));
            CHECK(r.status == 200);
            CHECK(backend.generate_calls == 1);
        }
        // None -> default high works.
        backend.next_tokens = {103, 2};
        CHECK(http_post(port, "/v1/chat/completions",
                        dump_json(make_body(nullptr))).status == 200);
        for (const char* bad : {"off", "medium", "xhigh", "bogus"}) {
            backend.generate_calls = 0;
            Json body = make_body(nullptr);
            body.set("reasoning_effort", Json::str(bad));
            HttpResp r = http_post(port, "/v1/chat/completions", dump_json(body));
            CHECK(r.status == 400);
            CHECK(backend.generate_calls == 0);
            Json j;
            CHECK(parse_json(r.body, j, err));
            const Json* e = j.find("error");
            CHECK(e && e->get_string("message").find(
                              "reasoning_effort must be low, high or max") !=
                              std::string::npos);
        }
        // Aliases: reasoningEffort and reasoning.effort and chat_template_kwargs.
        {
            backend.next_tokens = {103, 2};
            Json body = make_body(nullptr);
            body.set("reasoningEffort", Json::str("max"));
            CHECK(http_post(port, "/v1/chat/completions", dump_json(body)).status == 200);
            Json body2 = make_body(nullptr);
            Json rj = Json::object();
            rj.set("effort", Json::str("low"));
            body2.set("reasoning", std::move(rj));
            CHECK(http_post(port, "/v1/chat/completions", dump_json(body2)).status == 200);
            Json body3 = make_body(nullptr);
            Json kw = Json::object();
            kw.set("reasoning_effort", Json::str("high"));
            body3.set("chat_template_kwargs", std::move(kw));
            CHECK(http_post(port, "/v1/chat/completions", dump_json(body3)).status == 200);
        }
    }

    // ---- non-streaming chat: reasoning + content + timings + stats ----
    {
        backend.generate_calls = 0;
        backend.prefix_hit_next = true;
        backend.next_tokens = {100, 101, 102, 103, 2};
        Json body = Json::object();
        body.set("model", Json::str("nemochonk"));
        Json msgs = Json::array();
        Json u = Json::object();
        u.set("role", Json::str("user"));
        u.set("content", Json::str("hi"));
        msgs.push_back(std::move(u));
        body.set("messages", std::move(msgs));
        body.set("max_tokens", Json::integer(16));
        body.set("temperature", Json::integer(0));
        HttpResp r = http_post(port, "/v1/chat/completions", dump_json(body));
        CHECK(r.status == 200);
        Json j;
        CHECK(parse_json(r.body, j, err));
        const Json* ch = j.find("choices");
        CHECK(ch && ch->is_array() && ch->arr.size() == 1);
        CHECK(ch->arr[0].get_string("finish_reason") == "stop");
        const Json* msg = ch->arr[0].find("message");
        CHECK(msg && msg->get_string("reasoning_content") == "think");
        CHECK(msg && msg->get_string("content") == "answer");
        const Json* tj = j.find("timings");
        CHECK(tj && tj->get_int("suffix_drafts") == 2 &&
              tj->get_int("suffix_accepted") == 1 &&
              tj->get_int("spec_forwards") == 3 &&
              tj->get_int("domain") == 3);
        const Json* usage = j.find("usage");
        CHECK(usage && usage->get_int("completion_tokens") > 0 &&
              usage->get_int("prompt_tokens") == 8 &&
              usage->find("prompt_tokens_details") &&
              usage->find("completion_tokens_details"));
        // /stats last_request + recent domain/hit_rate/promote_swaps
        HttpResp s = http_get(port, "/stats");
        Json sj;
        CHECK(parse_json(s.body, sj, err));
        const Json* lr = sj.find("last_request");
        CHECK(lr && lr->get_string("domain") == "general" &&
              lr->get_int("domain_id") == 3 &&
              lr->get_double("hit_rate") == 0.5 &&
              lr->get_int("promote_swaps") == 2 &&
              lr->get_int("cached_tokens") == 4 &&
              lr->get_string("prefill_mode") == "module_cold");
        backend.prefix_hit_next = false;
    }

    // ---- streaming SSE: reasoning + content + include_usage (default true) ----
    {
        backend.next_tokens = {100, 101, 102, 103, 2};
        Json body = Json::object();
        body.set("model", Json::str("nemochonk"));
        Json msgs = Json::array();
        Json u = Json::object();
        u.set("role", Json::str("user"));
        u.set("content", Json::str("stream"));
        msgs.push_back(std::move(u));
        body.set("messages", std::move(msgs));
        body.set("max_tokens", Json::integer(16));
        body.set("temperature", Json::integer(0));
        body.set("stream", Json::boolean(true));
        Json so = Json::object();
        so.set("include_usage", Json::boolean(true));
        body.set("stream_options", std::move(so));
        HttpResp r = http_post(port, "/v1/chat/completions", dump_json(body));
        CHECK(r.status == 200 && r.chunked);
        bool saw_done = false;
        const auto payloads = sse_json_payloads(r.body, &saw_done);
        CHECK(saw_done);
        std::string reasoning, content, finish;
        bool saw_usage = false;
        for (const auto& p : payloads) {
            Json j;
            CHECK(parse_json(p, j, err));
            if (j.get_string("object") == "chat.completion.chunk") {
                const Json* chs = j.find("choices");
                if (chs && chs->is_array() && !chs->arr.empty()) {
                    const Json& ch = chs->arr[0];
                    if (ch.has("finish_reason") && ch.find("finish_reason")->is_string())
                        finish = ch.get_string("finish_reason");
                    const Json* d = ch.find("delta");
                    if (d && d->is_object()) {
                        reasoning += d->get_string("reasoning_content");
                        content += d->get_string("content");
                    }
                }
                if (j.find("usage") && j.find("usage")->is_object())
                    saw_usage = true;
            }
        }
        CHECK(reasoning == "think");
        CHECK(content == "answer");
        CHECK(finish == "stop");
        CHECK(saw_usage);
    }
    // Default include_usage=true without stream_options (M5 contract).
    {
        backend.next_tokens = {103, 2};
        Json body = Json::object();
        body.set("model", Json::str("nemochonk"));
        Json msgs = Json::array();
        Json u = Json::object();
        u.set("role", Json::str("user"));
        u.set("content", Json::str("stream-default"));
        msgs.push_back(std::move(u));
        body.set("messages", std::move(msgs));
        body.set("max_tokens", Json::integer(16));
        body.set("stream", Json::boolean(true));
        HttpResp r = http_post(port, "/v1/chat/completions", dump_json(body));
        CHECK(r.status == 200 && r.chunked);
        bool saw_done = false;
        const auto payloads = sse_json_payloads(r.body, &saw_done);
        CHECK(saw_done);
        bool saw_usage = false;
        for (const auto& p : payloads) {
            Json j;
            CHECK(parse_json(p, j, err));
            if (j.has("usage") && j.find("usage")->is_object()) saw_usage = true;
        }
        CHECK(saw_usage);
    }

    // ---- tool_calls ([TOOL_CALLS] / [ARGS]) streaming ----
    {
        backend.next_tokens = {104, 105, 106, 107, 2};
        Json body = Json::object();
        body.set("model", Json::str("nemochonk"));
        Json msgs = Json::array();
        Json u = Json::object();
        u.set("role", Json::str("user"));
        u.set("content", Json::str("weather"));
        msgs.push_back(std::move(u));
        body.set("messages", std::move(msgs));
        Json tools = Json::array();
        Json tool = Json::object();
        tool.set("type", Json::str("function"));
        Json fn = Json::object();
        fn.set("name", Json::str("get_weather"));
        tool.set("function", std::move(fn));
        tools.push_back(std::move(tool));
        body.set("tools", std::move(tools));
        body.set("max_tokens", Json::integer(16));
        body.set("stream", Json::boolean(true));
        HttpResp r = http_post(port, "/v1/chat/completions", dump_json(body));
        CHECK(r.status == 200 && r.chunked);
        bool saw_done = false;
        const auto payloads = sse_json_payloads(r.body, &saw_done);
        CHECK(saw_done);
        std::string tc_name, tc_args, tc_id, finish;
        for (const auto& p : payloads) {
            Json j;
            CHECK(parse_json(p, j, err));
            const Json* chs = j.find("choices");
            if (!chs || !chs->is_array() || chs->arr.empty()) continue;
            const Json& ch = chs->arr[0];
            if (ch.has("finish_reason") && ch.find("finish_reason")->is_string())
                finish = ch.get_string("finish_reason");
            const Json* d = ch.find("delta");
            if (!d || !d->is_object()) continue;
            if (const Json* tcs = d->find("tool_calls");
                tcs && tcs->is_array() && !tcs->arr.empty()) {
                const Json& t = tcs->arr[0];
                tc_id = t.get_string("id");
                const Json* f = t.find("function");
                if (f && f->is_object()) {
                    tc_name = f->get_string("name");
                    tc_args = f->get_string("arguments");
                }
            }
        }
        CHECK(tc_id == "call_0");
        CHECK(tc_name == "get_weather");
        CHECK(tc_args == "{\"city\":\"Paris\"}");
        CHECK(finish == "tool_calls");
    }

    // ---- stop string, max_tokens length, mid-stream cancel ----
    {
        backend.next_tokens = {108, 2};
        Json body = Json::object();
        Json msgs = Json::array();
        Json u = Json::object();
        u.set("role", Json::str("user"));
        u.set("content", Json::str("stop"));
        msgs.push_back(std::move(u));
        body.set("messages", std::move(msgs));
        body.set("stop", Json::str("STOP"));
        body.set("max_tokens", Json::integer(16));
        HttpResp r = http_post(port, "/v1/chat/completions", dump_json(body));
        CHECK(r.status == 200);
        Json j;
        CHECK(parse_json(r.body, j, err));
        const Json& ch = j.find("choices")->arr[0];
        CHECK(ch.get_string("finish_reason") == "stop");
        CHECK(ch.find("message")->get_string("content") == "Hello ");
    }
    {
        backend.next_tokens = {110, 111};
        Json body = Json::object();
        Json msgs = Json::array();
        Json u = Json::object();
        u.set("role", Json::str("user"));
        u.set("content", Json::str("len"));
        msgs.push_back(std::move(u));
        body.set("messages", std::move(msgs));
        body.set("max_tokens", Json::integer(1));
        HttpResp r = http_post(port, "/v1/chat/completions", dump_json(body));
        CHECK(r.status == 200);
        Json j;
        CHECK(parse_json(r.body, j, err));
        const Json& ch = j.find("choices")->arr[0];
        CHECK(ch.get_string("finish_reason") == "length");
        CHECK(ch.find("message")->get_string("content") == "one");
    }
    {
        backend.cancel_after = 1;
        backend.next_tokens = {100, 101, 102, 103, 2};
        Json body = Json::object();
        Json msgs = Json::array();
        Json u = Json::object();
        u.set("role", Json::str("user"));
        u.set("content", Json::str("cancel"));
        msgs.push_back(std::move(u));
        body.set("messages", std::move(msgs));
        body.set("max_tokens", Json::integer(16));
        body.set("stream", Json::boolean(true));
        HttpResp r = http_post(port, "/v1/chat/completions", dump_json(body));
        CHECK(r.status == 200 && r.chunked);
        bool saw_done = false;
        const auto payloads = sse_json_payloads(r.body, &saw_done);
        CHECK(saw_done);
        bool saw_cancelled = false;
        for (const auto& p : payloads) {
            Json j;
            CHECK(parse_json(p, j, err));
            const Json* chs = j.find("choices");
            if (chs && chs->is_array() && !chs->arr.empty()) {
                const Json& ch = chs->arr[0];
                if (ch.get_string("finish_reason") == "cancelled")
                    saw_cancelled = true;
            }
        }
        CHECK(saw_cancelled);
        backend.cancel_after = 0;
        HttpResp s = http_get(port, "/stats");
        Json sj;
        CHECK(parse_json(s.body, sj, err));
        CHECK(sj.get_int("cancellations_total") >= 1);
    }

    server.stop();
    srv_thread.join();
    citrus.shutdown();

    // ---- M5 security hardening mock: Host 403, CORS, M5_API_KEY, vision ----
    {
        PrefixAnchorOptions so_anchor;
        so_anchor.max_anchors = 0;
        so_anchor.use_mlock = false;
        PrefixAnchorCache s_anchors(so_anchor);
        MockM5Backend s_backend;
        CitrusServerOptions ssopts;
        ssopts.served_model_name = "nemochonk";
        ssopts.display_model = "NemoChonk-95B-A7B";
        ssopts.default_reasoning_effort = "high";
        ssopts.default_max_tokens = 16;
        ssopts.default_temperature = 0.0;
        ssopts.default_top_p = 1.0;
        ssopts.default_top_k = 0;
        ssopts.enable_system_stats = false;
        ssopts.api_key = "m5-test-key";
        CitrusServer scitrus(s_backend, tok, s_anchors, ssopts);
        HttpServerOptions shopts;
        shopts.host = "127.0.0.1";
        shopts.port = 0;
        shopts.max_body_bytes = 1 << 20;
        shopts.io_timeout_ms = 5000;
        shopts.cors_origin = "https://allowed.example";
        shopts.allowed_hosts = {"api.m5.test"};
        HttpServer sserver(shopts);
        scitrus.register_routes(sserver);
        CHECK(sserver.start(err));
        const int sport = sserver.bound_port();
        CHECK(sport > 0);
        std::thread st([&]() { sserver.serve_forever(); });
        auto sreq = [&](const std::string& method, const std::string& path,
                        const std::string& host,
                        const std::string& extra = {},
                        const std::string& body = {}) {
            std::string raw = method + " " + path + " HTTP/1.1\r\nHost: " + host + "\r\n";
            raw += extra;
            if (!body.empty()) {
                raw += "Content-Type: application/json\r\nContent-Length: " +
                       std::to_string(body.size()) + "\r\n";
            }
            raw += "Connection: close\r\n\r\n";
            raw += body;
            return http_exchange(sport, raw);
        };
        // Host 403
        for (const char* bad_host : {"evil.example:8080", "127.0.0.1.evil.com"}) {
            HttpResp r = sreq("GET", "/health", bad_host);
            CHECK(r.status == 403);
        }
        for (const std::string& host :
             {std::string("localhost"), std::string("api.m5.test"),
              std::string("127.0.0.1:") + std::to_string(sport)}) {
            CHECK(sreq("GET", "/health", host).status == 200);
        }
        // Opt-in CORS
        {
            HttpResp ok = sreq("GET", "/health", "localhost",
                                "Origin: https://allowed.example\r\n");
            CHECK(ok.status == 200);
            CHECK(ok.header("Access-Control-Allow-Origin") == "https://allowed.example");
            HttpResp evil = sreq("GET", "/health", "localhost",
                                 "Origin: https://evil.example\r\n");
            CHECK(evil.header("Access-Control-Allow-Origin").empty());
            HttpResp pre = sreq("OPTIONS", "/v1/chat/completions", "localhost",
                                "Origin: https://allowed.example\r\n"
                                "Access-Control-Request-Method: POST\r\n");
            CHECK(pre.status == 204);
            CHECK(pre.header("Access-Control-Allow-Origin") == "https://allowed.example");
        }
        // API key: M5 public routes (/health,/stats,/v1/stats); others 401/200.
        {
            CHECK(sreq("GET", "/health", "localhost").status == 200);
            CHECK(sreq("GET", "/stats", "localhost").status == 200);
            CHECK(sreq("GET", "/v1/stats", "localhost").status == 200);
            CHECK(sreq("GET", "/v1/models", "localhost").status == 401);
            CHECK(sreq("GET", "/metrics", "localhost").status == 401);
            HttpResp models_ok = sreq("GET", "/v1/models", "localhost",
                                      "Authorization: Bearer m5-test-key\r\n");
            CHECK(models_ok.status == 200);
            Json body = Json::object();
            Json msgs = Json::array();
            Json u = Json::object();
            u.set("role", Json::str("user"));
            u.set("content", Json::str("hi"));
            msgs.push_back(std::move(u));
            body.set("messages", std::move(msgs));
            body.set("max_tokens", Json::integer(8));
            const std::string b = dump_json(body);
            HttpResp unauth = sreq("POST", "/v1/chat/completions", "localhost", {}, b);
            CHECK(unauth.status == 401);
            CHECK(unauth.header("WWW-Authenticate") == "Bearer");
            Json ej;
            CHECK(parse_json(unauth.body, ej, err));
            const Json* ee = ej.find("error");
            CHECK(ee && ee->get_string("message") == "invalid api key");
            HttpResp wrong = sreq("POST", "/v1/chat/completions", "localhost",
                                  "Authorization: Bearer wrong-key\r\n", b);
            CHECK(wrong.status == 401);
            s_backend.next_tokens = {103, 2};
            HttpResp ok = sreq("POST", "/v1/chat/completions", "localhost",
                               "Authorization: Bearer m5-test-key\r\n", b);
            CHECK(ok.status == 200);
        }
        // Local image refusal 400 without --image-root; --no-vision 400 unsupported_content.
        {
            s_backend.generate_calls = 0;
            auto image_body = [&](const std::string& url) {
                Json body = Json::object();
                Json msgs = Json::array();
                Json u = Json::object();
                u.set("role", Json::str("user"));
                Json parts = Json::array();
                Json p1 = Json::object();
                p1.set("type", Json::str("text"));
                p1.set("text", Json::str("look"));
                parts.push_back(std::move(p1));
                Json p2 = Json::object();
                p2.set("type", Json::str("image_url"));
                Json iu = Json::object();
                iu.set("url", Json::str(url));
                p2.set("image_url", std::move(iu));
                parts.push_back(std::move(p2));
                u.set("content", std::move(parts));
                msgs.push_back(std::move(u));
                body.set("messages", std::move(msgs));
                body.set("max_tokens", Json::integer(8));
                return dump_json(body);
            };
            for (const std::string& url :
                 {std::string("/etc/hosts"), std::string("file:///etc/hosts")}) {
                HttpResp r = sreq("POST", "/v1/chat/completions", "localhost",
                                  "Authorization: Bearer m5-test-key\r\n",
                                  image_body(url));
                CHECK(r.status == 400);
                Json j;
                CHECK(parse_json(r.body, j, err));
                const Json* e = j.find("error");
                CHECK(e && e->get_string("message").find(
                              "local image paths are disabled") != std::string::npos);
                CHECK(!e || e->get_string("message").find("/etc/hosts") ==
                               std::string::npos);
            }
            s_backend.vision_disabled = true;
            HttpResp vr = sreq("POST", "/v1/chat/completions", "localhost",
                               "Authorization: Bearer m5-test-key\r\n",
                               image_body("data:image/png;base64,bm90"));
            CHECK(vr.status == 400);
            Json vj;
            CHECK(parse_json(vr.body, vj, err));
            const Json* ve = vj.find("error");
            CHECK(ve && ve->get_string("type") == "unsupported_content");
            CHECK(s_backend.generate_calls == 0);
            s_backend.vision_disabled = false;
        }
        sserver.stop();
        st.join();
        scitrus.shutdown();
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string tik_path;
    std::string json_path;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--tiktoken" && i + 1 < argc) tik_path = argv[++i];
        else if (a == "--tokenizer-json" && i + 1 < argc) json_path = argv[++i];
        else {
            std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
            return 2;
        }
    }
    if (tik_path.empty()) {
        for (const char* cand :
             {"bench/tiktoken.model", "../bench/tiktoken.model",
              "models/qwen4-exl3-4.17bpw/tiktoken.model",
              "models/gsq-rco-q3-k/tiktoken.model"}) {
            if (file_ok(cand)) {
                tik_path = cand;
                break;
            }
        }
    }
    if (tik_path.empty()) {
        std::fprintf(stderr, "tiktoken.model not found; pass --tiktoken <path>\n");
        return 2;
    }
    if (json_path.empty()) {
        const std::string sibling = tik_path.substr(0, tik_path.rfind('/') + 1) + "tokenizer.json";
        if (file_ok(sibling)) {
            json_path = sibling;
        } else if (file_ok("models/qwen4-exl3-4.17bpw/tokenizer.json")) {
            json_path = "models/qwen4-exl3-4.17bpw/tokenizer.json";
        }
    }
    std::printf("test_server_host: tiktoken=%s tokenizer_json=%s\n", tik_path.c_str(),
                json_path.empty() ? "(none)" : json_path.c_str());

    test_json();
    test_sha_and_prefix_cache();
    test_tokenizer(tik_path, json_path);
    {
        Tokenizer tok;
        std::string err;
        CHECK(tok.load_tiktoken_model(tik_path, err));
        test_chat_template(tok);
        test_response_parser(tok);
    }
    test_http_security();
    test_image_security();
    test_http_framing();
    test_live_server(tik_path);
    test_live_security(tik_path);
    test_live_mg_mock(tik_path);
    test_live_m5_mock(tik_path);

    if (g_failures == 0) {
        std::printf("SERVER_HOST_TEST: PASS\n");
        return 0;
    }
    std::printf("SERVER_HOST_TEST: FAIL (%d failures)\n", g_failures);
    return 1;
}
