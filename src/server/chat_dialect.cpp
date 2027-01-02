#include "server/chat_dialect.h"

#include <algorithm>
#include <utility>

namespace q4::server {
namespace {

std::string allowed_list_text(const ChatDialect& dialect) {
    std::string out;
    for (size_t i = 0; i < dialect.allowed_reasoning_efforts.size(); ++i) {
        if (i) out += "|";
        out += dialect.allowed_reasoning_efforts[i];
    }
    return out;
}

}  // namespace

bool ChatDialect::validate_reasoning_effort(std::string_view effort, std::string& out_normalized,
                                            std::string& out_error) const {
    if (effort.empty()) {
        out_normalized.assign(default_reasoning_effort.data(), default_reasoning_effort.size());
        out_error.clear();
        return true;
    }
    for (std::string_view allowed : allowed_reasoning_efforts) {
        if (allowed == effort) {
            out_normalized.assign(effort.data(), effort.size());
            out_error.clear();
            return true;
        }
    }
    out_normalized.clear();
    out_error = "unsupported reasoning_effort value '" + std::string(effort) + "' for " +
                std::string(family_id) + " (expected " + allowed_list_text(*this) +
                "; default " + std::string(default_reasoning_effort) + ")";
    return false;
}

bool ChatDialect::is_eos_token_id(int32_t id) const {
    return std::find(eos_token_ids.begin(), eos_token_ids.end(), id) != eos_token_ids.end();
}

const ChatDialect& qwen4_chat_dialect() {
    static const ChatDialect dialect = [] {
        ChatDialect d;
        d.family_id = "qwen4";
        d.display_name = "Qwen4-35B-A3B";
        d.allowed_reasoning_efforts = {"off", "low", "high", "xhigh"};
        d.default_reasoning_effort = "high";
        d.supports_enable_thinking = true;
        // EndOfText + ImEnd are both terminal stop ids for Qwen4 chat.
        d.eos_token_ids = {248044, 248046};
        d.eos_token_markers = {"<|endoftext|>", "<|im_end|>"};
        d.control_token_markers = {"<|im_start|>", "<|im_end|>", "<|endoftext|>",
                                   "<|tool_response|>"};
        d.stop_sequences = {};
        d.stop_on_eos = true;
        d.supports_ignore_eos = true;
        d.supports_custom_stop_strings = true;
        d.reasoning_open_marker = "<" "think" ">";
        d.reasoning_close_marker = "</" "think" ">";
        d.tool_call_open_marker = "<tool_call>";
        d.tool_call_close_marker = "</tool_call>";
        d.tool_call_function_marker = "<function=";
        d.tool_call_arguments_marker = "<parameter=";
        d.supports_vision = true;
        d.supports_prefix_anchors = true;
        d.supports_prompt_end_cache = false;
        return d;
    }();
    return dialect;
}

const ChatDialect& mistral5_chat_dialect() {
    static const ChatDialect dialect = [] {
        ChatDialect d;
        d.family_id = "mistral5";
        d.display_name = "Mistral 5 Nano (NemoChonk-95B-A7B)";
        d.allowed_reasoning_efforts = {"low", "high", "max"};
        d.default_reasoning_effort = "high";
        d.supports_enable_thinking = false;
        // Tekken EOS (id 2, literal "</s>" in the IQ3_S GGUF vocabulary).
        d.eos_token_ids = {2};
        d.eos_token_markers = {"</s>"};
        d.control_token_markers = {
            "[INST]",         "[/INST]",            "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]",
            "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]",
            "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[IMG]",       "[IMG_BREAK]",
            "[IMG_END]",
        };
        d.stop_sequences = {};
        d.stop_on_eos = true;
        d.supports_ignore_eos = true;
        d.supports_custom_stop_strings = true;
        d.reasoning_open_marker = "[THINK]";
        d.reasoning_close_marker = "[/THINK]";
        d.tool_call_open_marker = "[TOOL_CALLS]";
        // Tool calls are open-ended until the next marker or end of stream.
        d.tool_call_close_marker = "";
        d.tool_call_function_marker = "";
        d.tool_call_arguments_marker = "[ARGS]";
        d.supports_vision = true;
        d.supports_prefix_anchors = true;
        d.supports_prompt_end_cache = true;
        return d;
    }();
    return dialect;
}

const ChatDialect& muse_glimmer_chat_dialect() {
    static const ChatDialect dialect = [] {
        ChatDialect d;
        d.family_id = "muse_glimmer";
        d.display_name = "Muse Glimmer 1.5 30B";
        d.allowed_reasoning_efforts = {"low", "medium", "high", "xhigh"};
        d.default_reasoning_effort = "xhigh";
        d.supports_enable_thinking = false;
        // EndOfText + EoT terminate assistant generation; EoM closes a segment.
        d.eos_token_ids = {200001, 200008};
        d.eos_token_markers = {"<|end_of_text|>", "<|eot|>"};
        d.control_token_markers = {"<|begin_of_text|>", "<|start|>", "<|message|>",
                                   "<|eom|>", "<|eot|>", "<|patch|>", "<|image|>",
                                   "<|video|>"};
        d.stop_sequences = {};
        d.stop_on_eos = true;
        d.supports_ignore_eos = true;
        d.supports_custom_stop_strings = true;
        // Reasoning is routed to the assistant `to=self` channel.
        d.reasoning_open_marker = "assistant to=self";
        d.reasoning_close_marker = "<|eom|>";
        d.tool_call_open_marker = "<atem:function_calls>";
        d.tool_call_close_marker = "</atem:function_calls>";
        d.tool_call_function_marker = "<atem:invoke";
        d.tool_call_arguments_marker = "<atem:parameter";
        d.supports_vision = true;
        // M8 provides a single prompt-end host-RAM anchor snapshot, but no
        // multi-slot named prefix-anchor ring or session snapshot ring.
        d.supports_prefix_anchors = false;
        d.supports_prompt_end_cache = true;
        return d;
    }();
    return dialect;
}

const ChatDialect* chat_dialect_by_family(std::string_view family_id) noexcept {
    if (family_id == "qwen4") return &qwen4_chat_dialect();
    if (family_id == "mistral5") return &mistral5_chat_dialect();
    if (family_id == "muse_glimmer") return &muse_glimmer_chat_dialect();
    return nullptr;
}

}  // namespace q4::server
