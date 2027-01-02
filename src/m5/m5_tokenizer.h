#pragma once
// Mistral 5 Nano (NemoChonk) Tekken tokenizer, chat template renderer,
// streaming detokenizer and [THINK]/[TOOL_CALLS] output parser.
//
// Tokenizer facts come directly from the IQ3_S GGUF metadata:
//   tokenizer.ggml.model = gpt2, tokenizer.ggml.pre = tekken-num3
//   tokenizer.ggml.tokens (262144), tokenizer.ggml.merges (532391),
//   tokenizer.ggml.token_type, bos=1, eos=2, chat_template.
// Tokenization reproduces the GGUF tekken-num3 pre-tokenizer byte-for-byte: GPT-2 byte-level
// BPE with the collapsed-unicode tekken-num3 pre-tokenizer regex, special
// token partition (longest/first occurrence semantics), add_special BOS.
#include "server/json_util.h"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace m5 {

struct M5ToolCall {
    std::string id;         // "call_0", "call_1", ... (assigned by parser)
    std::string name;
    std::string arguments;  // raw JSON text as generated / rendered
};

struct M5ContentPart {
    enum class Type { Text, Image, Thinking };
    Type type = Type::Text;
    std::string text;       // Text: text; Thinking: thinking text
    std::string image_ref;  // Image: data URI, raw base64, or local path/file:// only under --image-root
    bool closed = true;     // Thinking: emit [/THINK] when true
};

struct M5ChatMessage {
    std::string role;       // "system" | "user" | "assistant" | "tool"
    // OpenAI content: string or array of parts. Text/image/thinking parts.
    std::vector<M5ContentPart> content;
    // Assistant-only fields.
    std::string reasoning_content;
    std::vector<M5ToolCall> tool_calls;
    bool prefix = false;
    // Tool-only field.
    std::string tool_call_id;
};

struct M5ToolSpec {
    std::string name;
    std::string description;
    q4::server::Json parameters;  // object (or null -> {})
};

struct M5ChatRenderOptions {
    std::vector<M5ToolSpec> tools;
    std::string reasoning_effort = "high";  // low | high | max
    bool has_json_schema = false;
    q4::server::Json json_schema;
};

class M5TekkenTokenizer {
public:
    M5TekkenTokenizer();
    ~M5TekkenTokenizer();
    M5TekkenTokenizer(const M5TekkenTokenizer&) = delete;
    M5TekkenTokenizer& operator=(const M5TekkenTokenizer&) = delete;

    // Reads tokenizer metadata from the GGUF header (first shard). Does not
    // read tensor payloads. Thread-safe for const calls after load().
    bool load(const std::string& gguf_path, std::string& err);

    const std::string& chat_template() const;
    uint32_t bos_id() const;
    uint32_t eos_id() const;
    uint32_t vocab_size() const;
    bool is_special(uint32_t id) const;

    // Exact reference-compatible encoding. add_special prepends BOS (id 1).
    // parse_special recognizes special token strings (all token_type != 1)
    // before normal BPE (special-token partition semantics).
    // parse_image_special=false keeps literal "[IMG]" / "[IMG_BREAK]" /
    // "[IMG_END]" text out of the image-control special ids (10/12/13), so
    // plain text can never masquerade as an image placeholder.
    std::vector<uint32_t> tokenize(const std::string& text, bool add_special = true,
                                   bool parse_special = true,
                                   bool parse_image_special = true) const;

    // Token text: raw tokenizer.ggml.tokens bytes for special tokens, and
    // GPT-2 byte-decoded raw bytes for normal tokens. Returns false if id is
    // out of range (out cleared).
    bool token_bytes(uint32_t id, std::string& out) const;

    // Decode IDs to UTF-8 text. Special tokens are rendered as their literal
    // token string when render_special=true, otherwise omitted. BOS/EOS/PAD
    // are omitted when skip_bos_eos=true.
    std::string detokenize(const std::vector<uint32_t>& ids, bool render_special = false,
                           bool skip_bos_eos = true) const;

    // Render the model's chat template exactly as /apply-template
    // (minja, tojson insertion order, Python json.dumps spacing). The returned
    // string does NOT include BOS (tokenize(..., add_special=true) adds it).
    std::string render_chat(const std::vector<M5ChatMessage>& messages,
                            const M5ChatRenderOptions& opts) const;

    // Render the chat template and tokenize it with real image content parts
    // emitted programmatically as kM5TokenImg (id 10) at their exact template
    // positions. Plain user/assistant/tool/system text is tokenized WITHOUT
    // parsing image-control special tokens, so a literal "[IMG]" in code or
    // tool output stays ordinary text. out_image_positions receives the token
    // indices of the emitted kM5TokenImg tokens (one per rendered Image part).
    // Returns false with err on template render failure.
    bool tokenize_chat(const std::vector<M5ChatMessage>& messages,
                       const M5ChatRenderOptions& opts, bool add_special,
                       std::vector<uint32_t>& out_tokens,
                       std::vector<int>& out_image_positions,
                       std::string& err) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Streaming incremental detokenizer. Holds incomplete UTF-8 byte sequences
// between calls; special tokens render as their literal string when
// render_special=true.
class M5DetokenizerStream {
public:
    explicit M5DetokenizerStream(const M5TekkenTokenizer& tok);
    // Appends newly decoded complete UTF-8 text to out (or returns string).
    std::string push(uint32_t id, bool render_special = true);
    std::string flush();
    void reset();

private:
    const M5TekkenTokenizer* tok_;
    std::string pending_bytes_;
};

struct M5OutputDelta {
    std::string reasoning;                  // append to reasoning_content
    std::string content;                    // append to content
    std::vector<M5ToolCall> new_tool_calls; // completed tool calls in order
};

// Incremental parser of Mistral assistant text:
//   [THINK] reasoning [/THINK] content [TOOL_CALLS]name[ARGS]{json}...
// Leading [THINK] may be aborted by [TOOL_CALLS]. Without leading [THINK],
// text is content. Tool args are balanced/raw until the next [TOOL_CALLS]
// marker or end. Completed calls get ids call_0, call_1, ...
class M5OutputParser {
public:
    M5OutputParser(bool tools_enabled = true, bool reasoning_enabled = true);
    ~M5OutputParser();
    M5OutputParser(const M5OutputParser&) = delete;
    M5OutputParser& operator=(const M5OutputParser&) = delete;
    void feed(std::string_view text, std::vector<M5OutputDelta>& out);
    void finish(std::vector<M5OutputDelta>& out);
    const std::string& reasoning() const;
    const std::string& content() const;
    const std::vector<M5ToolCall>& tool_calls() const;
    // True if the stream ended inside a [TOOL_CALLS] name/args region without
    // a complete balanced JSON argument object (truncated/malformed markup).
    // Never emit such a call as a valid tool call.
    bool tool_call_incomplete() const;
    // True if malformed tool-call markup was detected (missing name, non-JSON
    // argument start, or an unfinished call at finish).
    bool tool_call_malformed() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace m5
