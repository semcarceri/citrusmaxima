#pragma once
// Zero-external-dependency POSIX HTTP/1.1 + SSE server and OpenAI-compatible
// CitrusMaxima serving layer.
//
// Transport: one request per connection ("Connection: close"), Content-Length
// and chunked request bodies, chunked HTTP responses for SSE (`data: ...\n\n`
// frames terminated by `0\r\n\r\n`).
//
// Endpoints:
//   POST /v1/chat/completions   (streaming SSE + non-streaming JSON,
//                                stream_options.include_usage, timings,
//                                reasoning_content, OpenAI tool_calls)
//   POST /v1/completions        (streaming SSE + non-streaming JSON)
//   GET  /v1/models
//   GET  /health
//   GET  /stats and /v1/stats   (citrusmaxima-tps schema)
//   GET  /metrics               (Prometheus text)
//
// Phase 11 implements IGenerationBackend on top of q4::CitrusEngine and
// IPrefixStateBackend on top of CitrusEngine prefix snapshots (SERVER_WIREUP.md).

#include "server/chat_dialect.h"
#include "server/json_util.h"
#include "server/prefix_anchor_cache.h"
#include "server/tokenizer.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace q4::server {

// ---------------------------------------------------------------------------
// HTTP primitives
// ---------------------------------------------------------------------------
struct HttpRequest {
    std::string method;
    std::string target;
    std::string path;
    std::string query;
    std::string version;
    std::vector<std::pair<std::string, std::string>> headers;  // original case keys
    std::string body;

    std::string header(std::string_view name) const;
    bool has_header(std::string_view name) const;
};

const char* http_reason_phrase(int status);

// Parses request line + headers (no trailing blank line required or accepted).
bool parse_request_head(std::string_view head, HttpRequest& req, std::string& err);

// Incremental chunked body decoder.
// Returns true when a complete body was decoded (complete=true) or when more
// input is needed (complete=false, err empty). Returns false on protocol error.
bool decode_chunked_body_partial(std::string_view in, std::string& out, size_t& consumed,
                                 bool& complete, size_t max_out, std::string& err);
bool decode_chunked_body(std::string_view in, std::string& out, size_t& consumed, std::string& err);

// Parses a complete raw HTTP/1.1 request (head + body) from a string.
bool parse_http_request(std::string_view raw, HttpRequest& req, std::string& err);

// Exact HTTP/1.1 chunk framing for one payload: "<hex>\r\n<payload>\r\n".
std::string encode_http_chunk(std::string_view payload);

class IByteSink {
public:
    virtual ~IByteSink() = default;
    virtual bool write(const char* data, size_t len) = 0;
    bool write(std::string_view s) { return write(s.data(), s.size()); }
    // Non-blocking client-liveness probe (poll + MSG_PEEK EOF/POLLHUP/POLLERR).
    // Buffer/memory sinks are always "connected".
    virtual bool peer_closed() const { return false; }
};

class StringSink : public IByteSink {
public:
    bool write(const char* data, size_t len) override {
        data_.append(data, len);
        return true;
    }
    const std::string& str() const { return data_; }
    void clear() { data_.clear(); }

private:
    std::string data_;
};

class ChunkedWriter {
public:
    explicit ChunkedWriter(IByteSink& sink) : sink_(sink) {}
    bool write_chunk(std::string_view payload);
    bool finish();
    bool finished() const { return finished_; }

private:
    IByteSink& sink_;
    bool finished_ = false;
    bool failed_ = false;
};

class HttpResponder {
public:
    explicit HttpResponder(IByteSink& sink, std::string cors_origin = {},
                           std::string request_origin = {})
        : sink_(sink), cors_origin_(std::move(cors_origin)),
          request_origin_(std::move(request_origin)) {}

    bool responded() const { return responded_; }
    bool streaming() const { return streaming_; }
    // True once the peer socket has closed/errored (non-blocking poll+peek).
    bool client_closed() const { return sink_.peer_closed(); }

    bool send_json(int status, const Json& body,
                   const std::vector<std::pair<std::string, std::string>>& extra_headers = {});
    bool send_text(int status, std::string_view body,
                   std::string_view content_type = "text/plain; charset=utf-8");
    bool send_error(int status, const std::string& message,
                    const std::string& type = "invalid_request_error",
                    const std::vector<std::pair<std::string, std::string>>& extra_headers = {});
    // Empty 204 No Content response (OPTIONS preflight; CORS headers only if configured).
    bool send_no_content();

    bool start_chunked(int status, std::string_view content_type);
    bool start_sse(int status = 200);
    // Frames `data: <payload>\n\n` as one HTTP chunk.
    bool write_sse_raw(std::string_view payload);
    bool write_sse_json(const Json& payload);
    bool write_sse_done();
    // Direct in-place SSE frame building (avoids an extra payload copy for
    // high-rate streamed token deltas): begin appends "data: ", the caller
    // appends JSON into sse_frame_body(), end appends "\n\n".
    bool begin_sse_frame();
    bool end_sse_frame();
    std::string& sse_frame_body() { return sse_buf_; }
    // Flush all buffered SSE frames as one HTTP chunk (called once per decode
    // round by the engine's on_round_flush, and before end_stream).
    bool flush_sse();
    bool write_chunk(std::string_view bytes);
    bool end_stream();

private:
    bool write_header_block(int status, std::string_view content_type, size_t content_length,
                            bool chunked,
                            const std::vector<std::pair<std::string, std::string>>& extra,
                            bool omit_content_length = false, bool preflight = false);

    IByteSink& sink_;
    std::string cors_origin_;
    std::string request_origin_;
    bool responded_ = false;
    bool streaming_ = false;
    std::string sse_buf_;
    std::unique_ptr<ChunkedWriter> chunked_;
};

// ---------------------------------------------------------------------------
// HTTP server
// ---------------------------------------------------------------------------
struct HttpServerOptions {
    std::string host = "0.0.0.0";
    int port = 8088;  // 0 = ephemeral (tests)
    int backlog = 64;
    size_t max_body_bytes = 64ull << 20;
    int io_timeout_ms = 60000;
    // Opt-in CORS origin (empty = emit no CORS headers; "*" = wildcard).
    std::string cors_origin;
    // Additional Host header values allowed beyond loopback/bind host.
    std::vector<std::string> allowed_hosts;
};

using HttpHandler = std::function<void(const HttpRequest&, HttpResponder&)>;

class HttpServer {
public:
    HttpServer(HttpServerOptions opts, HttpHandler handler = {});
    ~HttpServer();
    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;

    void set_handler(HttpHandler handler);
    bool start(std::string& err);
    int bound_port() const { return bound_port_; }
    bool serve_forever();
    void stop();
    // Async-signal-safe wakeup for the accept loop.
    void wake_from_signal();

private:
    void handle_connection(int fd);

    HttpServerOptions opts_;
    HttpHandler handler_;
    int listen_fd_ = -1;
    int wake_pipe_[2] = {-1, -1};
    std::atomic<bool> stop_{false};
    std::atomic<int> active_{0};
    int bound_port_ = 0;
};

// ---------------------------------------------------------------------------
// Generation backend contract
// ---------------------------------------------------------------------------
struct GenerationMetrics {
    int prompt_tokens = 0;
    int gen_tokens = 0;
    double prefill_s = 0;
    double prefill_tok_s = 0;
    double ttft_s = 0;
    double decode_s = 0;
    double decode_tok_s = 0;
    double decode_ms_per_tok = 0;
    bool spec_active = false;
    // Fraction of proposed draft tokens accepted (0..1); 0 when spec inactive.
    double spec_accept_rate = 0;
    bool prefix_hit = false;
    int prefix_hit_tokens = 0;
    bool stopped_on_eos = false;
    bool hit_max_tokens = false;
    // True when generation was unwound early due to client disconnect/abort.
    bool cancelled = false;
    // Multimodal vision preparation timing/cache observability.
    double vision_s = 0.0;
    bool vision_cache_hit = false;
    int vision_tokens = 0;
    // M8 incremental prefix-reuse / prefill telemetry. Backends leave
    // cached_tokens < 0 (or prefix_hit_pct < 0) to let CitrusServer derive
    // them from prefix_hit_tokens / prefill_s.
    int cached_tokens = -1;
    double prefix_hit_pct = -1.0;
    std::string prefill_mode = "cold";  // warm | partial_swa | cold
    double effective_prefill_tok_s = 0.0;
    // Speculative-decoding telemetry (used by /stats and /metrics).
    uint64_t spec_rounds = 0;
    uint64_t spec_dflash_rounds = 0;
    uint64_t spec_suffix_rounds = 0;
    uint64_t spec_hybrid_rounds = 0;
    uint64_t spec_proposed = 0;
    uint64_t spec_accepted = 0;
    uint64_t spec_verify_tokens = 0;
    double spec_mean_accepted_len = 0.0;
    double spec_draft_ms = 0.0;
    double spec_verify_ms = 0.0;
    double spec_commit_ms = 0.0;
    // Optional backend-reported domain/hot-cache telemetry (Mistral 5).
    // Empty domain / -1 domain_id preserves the legacy family defaults.
    std::string domain;
    int domain_id = -1;
    double cache_hit_rate = 0.0;
    long promote_swaps = 0;
};

// Prepared multimodal request (vision encode / cache hit + prompt expansion +
// deterministic anchor key sequence with hash-derived image sentinels).
struct MultimodalPrep {
    std::vector<uint32_t> expanded_tokens;  // expanded prompt (image pads -> nx*ny)
    // Deterministic prefix-anchor key sequence (same length as expanded_tokens):
    // text tokens keep their id (< 2^31); each image span is replaced by a
    // per-image hash-derived sentinel sequence (>= 2^31), so different images at
    // the same prompt position never collide while identical history matches.
    std::vector<uint32_t> prefix_key;
    int image_count = 0;
    int image_tokens = 0;
    double vision_s = 0.0;
    bool vision_cache_hit = false;
    bool vision_all_hit = true;
    // Backend-owned payload (q4::MultimodalInput + image hashes); kept alive
    // through the request and shared across retry attempts.
    std::shared_ptr<void> payload;
};

struct VisionCacheStats {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t evictions = 0;
    uint64_t entries = 0;
    uint64_t bytes = 0;
    uint64_t max_entries = 0;
    uint64_t max_bytes = 0;
};

struct GenRequest {
    std::vector<uint32_t> prompt_tokens;
    int max_tokens = 256;
    double temperature = 0.0;
    double top_p = 1.0;
    int top_k = 0;
    double presence_penalty = 0.0;
    double frequency_penalty = 0.0;
    double repetition_penalty = 1.0;
    int64_t seed = -1;
    bool ignore_eos = false;
    std::vector<std::string> stop_strings;
    std::vector<uint32_t> stop_token_ids;
    // >0: engine state was restored from a prefix anchor covering this many
    // leading prompt tokens; prefill prompt_tokens[resume_prefix_len..].
    size_t resume_prefix_len = 0;
    // Non-null when prefix anchors are active. Backend captures anchors through
    // callbacks.on_anchor_checkpoint at the requested positions.
    PrefixAnchorCache* prefix_cache = nullptr;
    std::vector<size_t> capture_positions;
    uint64_t request_seq = 0;
    // Phase 8V: image references (data URI / file path / base64) in reading
    // order, one per <|image_pad|> placeholder in prompt_tokens.
    std::vector<std::string> image_refs;
    // Prepared multimodal input from IGenerationBackend::prepare_multimodal.
    // When non-null the backend uses its expanded prompt and vision payload
    // instead of re-encoding images.
    const MultimodalPrep* multimodal = nullptr;
    // Optional parsed request body pointer (valid only during generate());
    // lets test-hook / family adapters inspect request fields without copying.
    const Json* raw_request_body = nullptr;
    bool has_images() const { return !image_refs.empty(); }
};

// Optional lock-free-friendly live progress emitted by backends that can
// report prefill chunk progress / speculative round coverage (Muse Glimmer M8).
struct GenLiveProgress {
    int prompt_done = 0;
    int prompt_total = 0;
    int cached_tokens = 0;
    double prefill_elapsed_s = 0.0;
    bool prefill_complete = false;
    int emitted = 0;
    uint64_t spec_rounds = 0;
    uint64_t spec_proposed = 0;
    uint64_t spec_accepted = 0;
};

struct GenCallbacks {
    // Called for every generated token including terminal stop tokens (EOS).
    // Return false to stop generation immediately.
    std::function<bool(uint32_t token_id, int index)> on_token;
    // Optional live progress callback for /stats observability.
    std::function<void(const GenLiveProgress&)> on_progress;
    // Called by the backend when prefill has reached token position `pos`
    // (absolute count), with engine state at a clean snapshot boundary.
    // `pos` is one of GenRequest::capture_positions. Return false to abort.
    std::function<bool(size_t pos)> on_anchor_checkpoint;
    // Polled by the backend between prefill chunks and decode rounds. Returning
    // true unwinds generation promptly (client disconnected / aborted).
    std::function<bool()> is_cancelled;
    // Optional: called once after each decode round's emitted token batch.
    std::function<void()> on_round_flush;
};

// Explicit per-backend capability descriptor (v1.2 Phase 2A). Replaces
// hardcoded MoE/Qwen4 assumptions at the serving boundary. Every field has a
// backwards-compatible Qwen4 default so existing backends keep working.
struct BackendCapabilities {
    std::string family_id = "qwen4";  // "qwen4" | "mistral5" | "muse_glimmer"
    bool is_moe = true;
    bool supports_prefix_cache = true;
    bool supports_session_snapshots = false;
    bool supports_vision = false;
    std::string drafter_label = "none";
    std::string config_hash;    // RuntimeOptions::resolved_hash()
    std::string server_version;  // e.g. "0.1.0-m8" for Muse Glimmer M8
    // True when the backend maintains its own prefix/session cache tables
    // (Mistral 5 anchors/prompt-ends/snapshots) and reports them through
    // BackendStatsSnapshot instead of the shared PrefixAnchorCache.
    bool reports_prefix_stats = false;
};

// Backend-reported runtime counters for generic /stats.
struct BackendStatsSnapshot {
    bool is_moe = false;
    int hot_experts = 0;
    int total_experts = 0;
    // Prompt-end host cache / prefix reuse counters (Muse Glimmer M8, M5).
    int prompt_ends_used = 0;
    int prompt_ends_max = 0;
    uint64_t prefix_hits = 0;
    uint64_t prefix_misses = 0;
    // Optional backend-owned prefix/session/expert telemetry (M5).
    int anchors_used = 0;
    int anchors_max = 0;
    uint64_t saved_prefill_tokens = 0;
    uint64_t snapshots_used = 0;
    uint64_t snapshots_max = 0;
    uint64_t snapshot_bytes = 0;
    double expert_hit_rate = 0.0;
    uint64_t expert_cache_bytes = 0;
};

// Optional family chat protocol adapter (request boundary only). Backends
// with a non-Qwen4 chat template (Muse Glimmer, Mistral 5) return a non-null
// IChatProtocol from IGenerationBackend::chat_protocol(). Returning nullptr
// preserves the legacy Qwen4 path.
class IChatStreamParser {
public:
    virtual ~IChatStreamParser() = default;
    virtual void feed_text(std::string_view text,
                           std::vector<Tokenizer::StreamDelta>& out) = 0;
    virtual void finish(std::vector<Tokenizer::StreamDelta>& out) = 0;
    virtual bool in_reasoning() const { return false; }
    virtual bool malformed_tool_call() const { return false; }
    virtual bool incomplete_tool_call() const { return false; }
};

// Per-request tool policy resolved at the request boundary (Mistral 5).
struct ChatToolPolicy {
    bool tools_enabled = false;
    bool tool_choice_required = false;
    std::vector<std::string> tool_names;
};

class IChatProtocol {
public:
    virtual ~IChatProtocol() = default;
    // Extract raw reasoning effort from the request body (family-specific
    // aliases). out_present=false when absent; validation is done by
    // ChatDialect::validate_reasoning_effort in the shared HTTP layer.
    virtual bool extract_reasoning_effort(const Json& body, std::string& out_effort,
                                          bool& out_present, std::string& err) const = 0;
    // Optional request-boundary tool policy extraction (default = no tools,
    // preserving Muse Glimmer's no-tool_choice behaviour). Mistral 5 resolves
    // declared tools, tool_choice="none" and tool_choice="required" here.
    virtual bool extract_tool_policy(const Json& body, ChatToolPolicy& out,
                                     std::string& err) const {
        (void)body;
        (void)err;
        out = ChatToolPolicy{};
        return true;
    }
    // Default stream_options.include_usage when the client omits it.
    virtual bool default_stream_include_usage() const { return false; }
    // Streaming parser factory with resolved tool context (defaults to the
    // legacy make_stream_parser(thinking_on) overload).
    virtual std::unique_ptr<IChatStreamParser> make_stream_parser_for(
        bool thinking_on, const ChatToolPolicy& policy) const {
        (void)policy;
        return make_stream_parser(thinking_on);
    }
    // Render + tokenize a chat request. normalized_effort is already validated
    // against the family dialect. out_image_refs holds one reference per image
    // part in reading order.
    virtual bool build_chat_prompt(const Json& body, const Json& messages,
                                   const std::string& normalized_effort,
                                   std::vector<uint32_t>& out_prompt,
                                   std::vector<std::string>& out_image_refs,
                                   bool& out_thinking_on, std::string& err) const = 0;
    // Tokenize a /v1/completions prompt (string or token-id array).
    virtual bool encode_completion_prompt(const Json& prompt_json,
                                          std::vector<uint32_t>& out_ids,
                                          std::string& err) const = 0;
    // Token bytes for streaming chat decode (empty for nothing).
    virtual std::string token_bytes(uint32_t id) const = 0;
    // Token bytes for /v1/completions decode (may filter special tokens).
    virtual std::string completion_token_bytes(uint32_t id) const {
        return token_bytes(id);
    }
    virtual std::unique_ptr<IChatStreamParser> make_stream_parser(bool thinking_on) const = 0;
    // Muse Glimmer does not interpret tool_choice; Qwen4 default true.
    virtual bool supports_tool_choice() const { return true; }
    // Preserve parser-generated tool call ids (Muse Glimmer) instead of
    // rewriting them to the request-local call_<rid>_<n> scheme.
    virtual bool preserve_tool_call_ids() const { return false; }
    // Optional family-specific reasoning token accounting (Muse Glimmer uses
    // the legacy space-count proxy).
    virtual int count_reasoning_tokens(const std::string& text, int fallback) const {
        (void)text;
        return fallback;
    }
};

class IGenerationBackend {
public:
    virtual ~IGenerationBackend() = default;
    virtual bool is_ready(std::string* err = nullptr) const = 0;
    // Optional sequence-state reset (startup warmup cleans partial state).
    virtual void reset_sequence() {}
    virtual std::string model_name() const = 0;
    virtual int max_seq_len() const = 0;
    virtual int vocab_size() const = 0;
    // Legacy MoE accessors: defaults are 0 (dense/no-MoE), never a hardcoded
    // 256. MoE backends override these and/or stats_snapshot().
    virtual int hot_experts() const { return 0; }
    virtual int total_experts() const { return 0; }
    virtual std::string drafter_label() const { return "none"; }
    // Generic back-end capabilities and stats. Defaults preserve Qwen4
    // behavior for existing backends/mocks; dense or non-Qwen4 backends
    // override these explicitly.
    virtual BackendCapabilities capabilities() const {
        BackendCapabilities caps;
        caps.family_id = "qwen4";
        caps.is_moe = true;
        caps.supports_prefix_cache = true;
        caps.supports_session_snapshots = false;
        caps.supports_vision = false;
        caps.drafter_label = drafter_label();
        caps.config_hash.clear();
        return caps;
    }
    virtual BackendStatsSnapshot stats_snapshot() const {
        BackendStatsSnapshot snap;
        const BackendCapabilities caps = capabilities();
        snap.is_moe = caps.is_moe;
        if (caps.is_moe) {
            snap.hot_experts = hot_experts();
            snap.total_experts = total_experts();
        }
        return snap;
    }
    virtual const ChatDialect& chat_dialect() const { return qwen4_chat_dialect(); }
    // Optional family chat protocol (nullptr = legacy Qwen4 Tokenizer path).
    virtual const IChatProtocol* chat_protocol() const { return nullptr; }
    // Legacy /stats engine label ("qwen4" | "m5" | "mg"); defaults to the
    // explicit capability family_id for generic/mock backends.
    virtual std::string engine_label() const { return capabilities().family_id; }
    virtual std::string server_version() const { return std::string(); }
    // Optional additive JSON blocks merged into /health and /stats (MG spec,
    // vision mode, prefill label, drafter internals, ...).
    virtual Json health_extra() const { return Json(); }
    virtual Json stats_extra() const { return Json(); }
    // Optional per-request timings block merged into the response `timings`
    // object and the final SSE chunk (Mistral 5 detailed spec/vision timings).
    virtual Json request_timings_extra(const GenerationMetrics& gm) const {
        (void)gm;
        return Json();
    }
    // Path-level Bearer API-key policy when --api-key is configured. The
    // default preserves Qwen4 semantics (/stats and /v1/* are protected).
    virtual bool requires_auth(std::string_view path) const {
        return path == "/stats" || path.rfind("/v1/", 0) == 0;
    }
    virtual bool auth_error_counts() const { return false; }
    virtual std::string auth_error_message() const {
        return "invalid or missing api key";
    }
    // Error type for client-side failures (default invalid_request_error;
    // Muse Glimmer vision-unavailable uses unsupported_content).
    virtual std::string client_error_type(const std::string& err) const {
        (void)err;
        return "invalid_request_error";
    }
    // Optional O8 prefix anchor support; return nullptr until Phase 11 wires it.
    virtual IPrefixStateBackend* prefix_state() { return nullptr; }
    // O8: valid anchor boundary (1 = any token position; real engine returns
    // the effective cold-prefill chunk grid size, e.g. 2048/1024).
    virtual int prefix_anchor_alignment() const { return 1; }
    // Optional multimodal preparation (vision encode with bounded cache +
    // prompt expansion + deterministic prefix key). Called before prefix-anchor
    // lookup/generation; returns false with err on invalid image references.
    // Default preserves legacy backends: identity expansion/key, then the
    // backend's generate() handles (or rejects) the request as before.
    virtual bool prepare_multimodal(const GenRequest& req, MultimodalPrep& out,
                                    std::string& err) {
        out = MultimodalPrep{};
        out.expanded_tokens = req.prompt_tokens;
        out.prefix_key = req.prompt_tokens;
        err.clear();
        return true;
    }
    virtual VisionCacheStats vision_cache_stats() const { return {}; }
    virtual bool generate(const GenRequest& req, const GenCallbacks& cb, GenerationMetrics& out,
                          std::string& err) = 0;
    // True when a failed generate() error was caused by invalid client input
    // (e.g. undecodable/unresolvable image reference) rather than an internal
    // server/engine failure; the HTTP layer maps these to 400 instead of 500.
    virtual bool is_client_error(const std::string& err) const {
        (void)err;
        return false;
    }
};

// ---------------------------------------------------------------------------
// CitrusMaxima OpenAI-compatible serving layer
// ---------------------------------------------------------------------------
struct CitrusServerOptions {
    std::string served_model_name = "qwen4-35b-a3b";
    std::string display_model = "Qwen4-35B-A3B";
    std::string model_dir;
    // Optional Bearer API key (empty = loopback/local no-auth default).
    std::string api_key;
    std::string default_reasoning_effort = "high";  // empty -> Qwen4 default (high)
    int default_max_tokens = 512;
    // Recommended Qwen4 defaults applied when an OpenAI request omits a
    // sampling field. Explicit "temperature": 0 always forces the exact
    // bit-identical greedy path regardless of these defaults. Thinking-mode
    // presence_penalty is 0.0 (Qwen4 README); positive presence penalties
    // distort reasoning / tool-call markup across think and answer phases.
    double default_temperature = 0.6;
    double default_top_p = 0.95;
    int default_top_k = 20;
    double default_presence_penalty = 0.0;
    double default_frequency_penalty = 0.0;
    double default_repetition_penalty = 1.0;
    size_t anchor_stride = 2048;  // periodic anchor positions during prefill
    bool enable_system_stats = true;
    uint64_t stats_poll_ms = 500;
    // RuntimeOptions::resolved_hash() surfaced in /stats (backend capability
    // value takes precedence when set).
    std::string config_hash;
};

class CitrusServer {
public:
    CitrusServer(IGenerationBackend& backend, Tokenizer& tokenizer, PrefixAnchorCache& anchors,
                 CitrusServerOptions opts = {});
    ~CitrusServer();
    CitrusServer(const CitrusServer&) = delete;
    CitrusServer& operator=(const CitrusServer&) = delete;

    void register_routes(HttpServer& server);
    void handle_request(const HttpRequest& req, HttpResponder& resp);
    Json stats_json() const;
    std::string metrics_text() const;
    void shutdown();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace q4::server
