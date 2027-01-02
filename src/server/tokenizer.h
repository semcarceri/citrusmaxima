#pragma once
// Qwen4 tokenizer + ChatML encoder + reasoning / tool-call stream parser.
//
// Tokenizer loads Qwen4 `tiktoken.model` (base64 BPE ranks) and/or HuggingFace
// `tokenizer.json` (added special tokens; vocab+merges fallback). Encoding
// reproduces the Qwen4 pretokenizer pattern + byte-level BPE exactly for the
// Qwen4 vocabulary (248,044 base ranks + 276 special/reserved slots = 248,320).
//
// Chat template reproduces the official Qwen4ChatEncoder segment/allow_special
// semantics (reasoning_effort instructions, tools block, assistant think/tool
// call history, generation prompt). Streaming response parsing is token-stream
// safe for incremental UTF-8 and handles  thinking, <tool_call> and EOS tokens.

#include "server/json_util.h"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace q4::server {

// Qwen4 protocol token ids (from tokenizer.json added_tokens).
inline constexpr int kIdEndOfText = 248044;
inline constexpr int kIdImStart = 248045;
inline constexpr int kIdImEnd = 248046;
inline constexpr int kIdToolResponse = 248066;
inline constexpr int kIdToolResponseEnd = 248067;
inline constexpr int kIdThinkOpen = 248068;
inline constexpr int kIdThinkClose = 248069;
inline constexpr int kIdToolCall = 248058;
inline constexpr int kIdToolCallEnd = 248059;

class Tokenizer {
public:
    struct ChatMessage {
        struct ToolCall {
            std::string id;
            std::string name;
            std::string arguments_json;
        };
        struct Segment {
            std::string text;
            bool allow_special = false;
        };
        std::string role;
        std::vector<Segment> content;
        std::string reasoning_content;
        std::vector<ToolCall> tool_calls;
        std::string tool_call_id;
    };

    struct ChatOptions {
        bool add_generation_prompt = true;
        bool has_enable_thinking = false;
        bool enable_thinking = false;
        bool has_reasoning_effort = false;
        std::string reasoning_effort;  // "off" | "low" | "high" | "xhigh"
        // Qwen4 GGUF tokenizer.chat_template default:
        //   {%- set preserve_thinking = preserve_thinking | default(true) -%}
        // Historical assistant  thinking... response reasoning is therefore
        // preserved by default across user turns (keeps multi-turn thinking
        // and prefix-cache continuity). Clients may opt out with an explicit
        // "preserve_thinking": false (top-level or chat_template_kwargs).
        bool preserve_thinking = true;
        // tool_choice="required": strengthen the tools instruction so the
        // model emits at least one tool call.
        bool require_tool_call = false;
    };

    struct ToolCallResult {
        std::string id;
        std::string name;
        std::string arguments_json;  // compact JSON object string
        Json arguments;              // ordered parsed object
    };

    struct AssistantResponse {
        std::string reasoning;
        std::string content;
        std::vector<ToolCallResult> tool_calls;
    };

    struct StreamDelta {
        std::string reasoning;
        std::string content;
        std::vector<ToolCallResult> tool_calls;
    };

    // Streaming UTF-8 safe byte decoder: holds back an incomplete trailing
    // UTF-8 sequence until the next chunk; flush() emits U+FFFD for leftovers.
    class IncrementalDecoder {
    public:
        std::string push_bytes(std::string_view bytes, bool flush = false);
        std::string flush() { return push_bytes({}, true); }
        bool has_pending() const { return !pending_.empty(); }

    private:
        std::string pending_;
    };

    Tokenizer();
    ~Tokenizer();
    Tokenizer(Tokenizer&&) noexcept;
    Tokenizer& operator=(Tokenizer&&) noexcept;
    Tokenizer(const Tokenizer&) = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;

    // Load base64 rank file (`<base64-bytes> <rank>` per line, CRLF tolerant).
    bool load_tiktoken_model(const std::string& path, std::string& err);
    // Load HuggingFace tokenizer.json: added_tokens (always) plus model.vocab /
    // model.merges fallback when no tiktoken.model was loaded yet.
    bool load_tokenizer_json(const std::string& path, std::string& err);
    // Load a model directory: prefers tiktoken.model + tokenizer.json together.
    bool load_from_model_dir(const std::string& model_dir, std::string& err);

    bool loaded() const;
    int vocab_size() const;
    int base_vocab_size() const;
    bool is_special(int id) const;
    int special_id(std::string_view text) const;
    std::string token_text(int id) const;

    // BPE encode. allow_special=false treats special-token text as data.
    std::vector<uint32_t> encode_segment(std::string_view text, bool allow_special) const;
    std::vector<uint32_t> encode(std::string_view text, bool allow_special = false) const {
        return encode_segment(text, allow_special);
    }

    // Raw token bytes (for incremental streaming decode).
    void append_token_bytes(uint32_t id, std::string& out) const;
    std::string token_bytes(uint32_t id) const;
    std::string decode_bytes(const std::vector<uint32_t>& ids) const;
    // UTF-8 sanitized decode (invalid byte sequences -> U+FFFD).
    std::string decode(const std::vector<uint32_t>& ids) const;

    int id_endoftext() const { return kIdEndOfText; }
    int id_im_start() const { return kIdImStart; }
    int id_im_end() const { return kIdImEnd; }
    int id_tool_call() const { return kIdToolCall; }
    int id_tool_call_end() const { return kIdToolCallEnd; }
    int id_think_open() const { return kIdThinkOpen; }
    int id_think_close() const { return kIdThinkClose; }

    // ---- Chat template (exact Qwen4ChatEncoder semantics) ----
    static bool resolve_reasoning_effort(const ChatOptions& opts, std::string& effective,
                                         std::string& err);
    static bool normalize_tools(const Json* tools_json, std::vector<Json>& out_tools,
                                std::string& err);
    // Phase 8V: when image_refs is non-null, collects image references
    // (data URI / path / base64) in reading order, one per image part, in
    // lockstep with the emitted <|vision_start|><|image_pad|><|vision_end|>
    // placeholder segments.
    static bool parse_chat_messages(const Json& messages_json,
                                    std::vector<ChatMessage>& out, std::string& err,
                                    std::vector<std::string>* image_refs = nullptr);
    // Reads enable_thinking / reasoning_effort / preserve_thinking from the
    // request body (top-level or nested chat_template_kwargs).
    static bool parse_chat_request_controls(const Json& body, ChatOptions& opts,
                                            std::string& err);
    static bool parse_tool_arguments(const std::string& arguments_json,
                                     std::vector<std::pair<std::string, Json>>& out,
                                     std::string& err);

    bool build_chat_prompt(const std::vector<ChatMessage>& messages,
                           const std::vector<Json>& tools, const ChatOptions& opts,
                           std::vector<uint32_t>& out_ids, std::string& err) const;

    // Parse the markup inside <tool_call> ... </tool_call>:
    //   \n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n
    static bool parse_tool_call_markup(std::string_view inner_body, size_t call_index,
                                       ToolCallResult& out, std::string& err);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Streaming parser for assistant responses. Works on token streams or text;
// emits incremental reasoning/content/tool_call deltas. When constructed with
// thinking_on=true the prompt ended with  (reasoning may follow); when false
// the prompt pre-filled  and output starts in content mode.
class AssistantResponseParser {
public:
    AssistantResponseParser(bool thinking_on, int id_endoftext, int id_im_end,
                             int id_think_open, int id_think_close, int id_tool_call,
                             int id_tool_call_end);
    explicit AssistantResponseParser(bool thinking_on);

    void feed_token(const Tokenizer& tok, uint32_t id,
                    std::vector<Tokenizer::StreamDelta>& out);
    void feed_text(std::string_view text, std::vector<Tokenizer::StreamDelta>& out);
    void finish(std::vector<Tokenizer::StreamDelta>& out);

    // Validates emitted tool calls against an optional allowed-name set
    // (from the request's `tools`). In strict mode a malformed or undeclared
    // tool call is suppressed instead of being leaked as content; the caller
    // can then retry generation with a fresh sample.
    void set_strict_tool_calls(bool strict) { strict_tool_calls_ = strict; }
    void set_allowed_tool_names(std::vector<std::string> names) {
        allowed_tool_names_ = std::move(names);
        validate_tool_names_ = true;
    }
    // No tools available (or tool_choice="none"): treat all tool-marker text
    // as ordinary content (pass through intact, never parse/emit tool calls).
    void set_tool_calls_disabled(bool disabled) { tool_calls_disabled_ = disabled; }
    bool malformed_tool_call() const { return malformed_tool_call_; }
    // Generation ended while a <tool_call> block (or a partial opener) was
    // still incomplete; the fragment was dropped rather than emitted.
    bool incomplete_tool_call() const { return incomplete_tool_call_; }
    const std::string& tool_call_error() const { return error_; }

    bool in_reasoning() const { return state_ == State::Reasoning; }
    bool in_tool_call() const {
        return state_ == State::ToolCall || state_ == State::ToolCallProbe;
    }
    bool saw_think_close() const { return saw_think_close_; }
    bool saw_tool_call() const { return saw_tool_call_; }
    const std::string& error() const { return error_; }

    static Tokenizer::AssistantResponse parse_full(const Tokenizer& tok,
                                                  const std::vector<uint32_t>& ids,
                                                  bool thinking_on);
    static Tokenizer::AssistantResponse parse_full_text(const Tokenizer& tok,
                                                       std::string_view text,
                                                       bool thinking_on);

private:
    enum class State { Reasoning, Content, ToolCallProbe, ToolCall };

    void process_pending(std::vector<Tokenizer::StreamDelta>& out);

    State state_ = State::Reasoning;
    Tokenizer::IncrementalDecoder decoder_;
    std::string pending_;
    std::string tool_buf_;
    bool at_start_ = true;
    bool at_content_start_ = true;
    bool finished_ = false;
    bool saw_think_close_ = false;
    bool saw_tool_call_ = false;
    int tool_call_index_ = 0;
    std::string error_;
    bool strict_tool_calls_ = false;
    bool malformed_tool_call_ = false;
    bool incomplete_tool_call_ = false;
    bool tool_calls_disabled_ = false;
    bool suppress_rest_ = false;
    bool validate_tool_names_ = false;
    std::vector<std::string> allowed_tool_names_;
    int id_endoftext_ = kIdEndOfText;
    int id_im_end_ = kIdImEnd;
    int id_think_open_ = kIdThinkOpen;
    int id_think_close_ = kIdThinkClose;
    int id_tool_call_ = kIdToolCall;
    int id_tool_call_end_ = kIdToolCallEnd;
};

}  // namespace q4::server
