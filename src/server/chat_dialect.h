#pragma once
// Per-family chat protocol contract (v1.2 Phase 2A).
//
// Captures the request/response boundary rules that differ across the three
// model families without coupling any family implementation to another:
//   * reasoning-effort allowlist, default, and strict normalization
//   * EOS/control token metadata and default stop-sequence policy
//   * reasoning delimiter and tool-call markup markers
//   * family capability flags (vision, prefix anchors, prompt-end cache)
//
// NVCC-free, dependency-free host header. Zero virtual calls are introduced
// on any token decode path; dialogs are consulted at the HTTP request boundary
// and startup validation only.

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace q4::server {

struct ChatDialect {
    // Family identity ("qwen4", "mistral5", "muse_glimmer").
    std::string_view family_id;
    std::string_view display_name;

    // Reasoning effort policy.
    std::vector<std::string_view> allowed_reasoning_efforts;
    std::string_view default_reasoning_effort;
    bool supports_enable_thinking = false;

    // Stop / EOS / control token metadata.
    std::vector<int32_t> eos_token_ids;
    std::vector<std::string_view> eos_token_markers;
    std::vector<std::string_view> control_token_markers;
    // Default hard stop strings (request-supplied `stop` values are additive).
    std::vector<std::string_view> stop_sequences;
    bool stop_on_eos = true;
    bool supports_ignore_eos = true;
    bool supports_custom_stop_strings = true;

    // Reasoning delimiters emitted/consumed in the streamed protocol.
    std::string_view reasoning_open_marker;
    std::string_view reasoning_close_marker;

    // Tool-call markup metadata.
    std::string_view tool_call_open_marker;
    std::string_view tool_call_close_marker;
    std::string_view tool_call_function_marker;
    std::string_view tool_call_arguments_marker;

    // Family capability flags.
    bool supports_vision = false;
    bool supports_prefix_anchors = false;
    bool supports_prompt_end_cache = false;

    // Strictly validate + normalize a reasoning-effort value. Empty input
    // resolves to default_reasoning_effort; any non-empty value must exactly
    // match one of allowed_reasoning_efforts.
    bool validate_reasoning_effort(std::string_view effort, std::string& out_normalized,
                                   std::string& out_error) const;

    bool is_eos_token_id(int32_t id) const;
};

// Static per-family dialects (stable addresses for the process lifetime).
const ChatDialect& qwen4_chat_dialect();
const ChatDialect& mistral5_chat_dialect();
const ChatDialect& muse_glimmer_chat_dialect();

// Lookup by exact family_id. Returns nullptr for an unknown family.
const ChatDialect* chat_dialect_by_family(std::string_view family_id) noexcept;

}  // namespace q4::server
