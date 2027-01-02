#pragma once
// Muse Glimmer 1.5 30B OpenAI-compatible serving core (header-only, C++20).
//
// Pure host logic shared by citrus_mg_server and unit tests:
//   * exact GGUF chat template renderer (17,034-byte tokenizer.chat_template):
//     <|start|>role<|message|>...<|eot|>/<|eom|>, assistant to=<recipient>,
//     reasoning_effort map {low:8, medium:32, high:256, xhigh:512},
//     <atem:function_calls> tool-call rendering, escaping rules.
//   * Muse Glimmer special token table (200000..200092 + DFlash mask 201818).
//   * incremental assistant block/reasoning parser (assistant to=self,
//     assistant to=commentary/user, tool-call XML extraction).
//   * stop-sequence detector with partial-match holdback and the exact
//     telemetry contract: a stop-sequence hit is not a client cancellation
//     (`if (stop_hit) gr.cancelled = false;`).
//   * JSON / SSE serialization helpers built on the dependency-free
//     src/server/json_util.h (read-only reuse).
//
// No CUDA dependency; compiles with plain g++ -std=c++20.

#include "server/json_util.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mg {
namespace srv {

using q4::server::Json;

// ---------------------------------------------------------------------------
// Special token table (measured from the GGUF tokenizer.ggml.tokens array)
// ---------------------------------------------------------------------------
constexpr uint32_t kTokBos = 200000;
constexpr uint32_t kTokEos = 200001;
constexpr uint32_t kTokEom = 200007;
constexpr uint32_t kTokEot = 200008;
constexpr uint32_t kTokPad = 200018;
constexpr uint32_t kTokStart = 200022;
constexpr uint32_t kTokMessage = 200023;
constexpr uint32_t kTokImageStart = 200080;
constexpr uint32_t kTokImageEnd = 200081;
constexpr uint32_t kTokVidStart = 200082;
constexpr uint32_t kTokVidEnd = 200083;
constexpr uint32_t kTokVidFrameSep = 200087;
constexpr uint32_t kTokImage = 200090;
constexpr uint32_t kTokVideo = 200091;
constexpr uint32_t kTokPatch = 200092;
constexpr uint32_t kTokDflashMask = 201818;

constexpr const char* kStrBos = "<|begin_of_text|>";
constexpr const char* kStrEos = "<|end_of_text|>";
constexpr const char* kStrEom = "<|eom|>";
constexpr const char* kStrEot = "<|eot|>";
constexpr const char* kStrStart = "<|start|>";
constexpr const char* kStrMessage = "<|message|>";
constexpr const char* kStrPatch = "<|patch|>";
constexpr const char* kStrVideo = "<|video|>";

struct SpecialTokenInfo {
    uint32_t id;
    const char* text;
    const char* role;
};
inline constexpr SpecialTokenInfo kSpecialTokens[] = {
    {kTokBos, "<|begin_of_text|>", "bos"},
    {kTokEos, "<|end_of_text|>", "eos"},
    {kTokEom, "<|eom|>", "eom"},
    {kTokEot, "<|eot|>", "eot"},
    {kTokPad, "<|finetune_right_pad|>", "pad"},
    {kTokStart, "<|start|>", "start"},
    {kTokMessage, "<|message|>", "message"},
    {kTokImageStart, "<|image_start|>", "image_start"},
    {kTokImageEnd, "<|image_end|>", "image_end"},
    {kTokVidStart, "<|vid_start|>", "vid_start"},
    {kTokVidEnd, "<|vid_end|>", "vid_end"},
    {kTokVidFrameSep, "<|vid_frame_separator|>", "vid_frame_separator"},
    {kTokImage, "<|image|>", "image"},
    {kTokVideo, "<|video|>", "video"},
    {kTokPatch, "<|patch|>", "patch"},
    {kTokDflashMask, "<|dflash_mask|>", "dflash_mask"},
};

inline bool is_stop_eos_token(uint32_t id) { return id == kTokEos || id == kTokEot; }

// ---------------------------------------------------------------------------
// Reasoning effort + escaping helpers (mirror the GGUF Jinja template)
// ---------------------------------------------------------------------------
inline int reasoning_effort_strength(std::string_view effort) {
    if (effort == "low") return 8;
    if (effort == "medium") return 32;
    if (effort == "high") return 256;
    if (effort == "xhigh") return 512;
    return -1;
}
inline bool valid_reasoning_effort(std::string_view effort) {
    return reasoning_effort_strength(effort) >= 0;
}
inline const char* default_reasoning_effort() { return "xhigh"; }

inline void replace_all(std::string& s, std::string_view from, std::string_view to) {
    if (from.empty()) return;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
}

// esc(value): stringify, "<|" -> "< |", "<image>" -> "< image>",
// "<video>" -> "< video>".
inline std::string esc_text(std::string_view value) {
    std::string s(value);
    replace_all(s, "<|", "< |");
    replace_all(s, "<image>", "< image>");
    replace_all(s, "<video>", "< video>");
    return s;
}

inline std::string esc_header(std::string_view value) {
    std::string s = esc_text(value);
    replace_all(s, "\r", " ");
    replace_all(s, "\n", " ");
    return s;
}

inline std::string esc_attr(std::string_view value) {
    std::string s = esc_header(value);
    replace_all(s, "&", "&amp;");
    replace_all(s, "\"", "&quot;");
    replace_all(s, "'", "&#39;");
    replace_all(s, "<", "&lt;");
    replace_all(s, ">", "&gt;");
    return s;
}

inline std::string lower_ascii(std::string_view s) {
    std::string out(s);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    }
    return out;
}

inline std::string trim_copy(std::string_view s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\n' || s[a] == '\r')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\n' || s[b - 1] == '\r'))
        --b;
    return std::string(s.substr(a, b - a));
}

// Jinja `| tojson` uses Python json.dumps with sort_keys=True and default
// separators (", ", ": ").
inline Json sorted_json_keys(const Json& v) {
    if (v.is_object()) {
        std::vector<size_t> idx(v.obj.size());
        for (size_t i = 0; i < idx.size(); ++i) idx[i] = i;
        std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
            return v.obj[a].first < v.obj[b].first;
        });
        Json o = Json::object();
        for (size_t i : idx) o.obj.emplace_back(v.obj[i].first, sorted_json_keys(v.obj[i].second));
        return o;
    }
    if (v.is_array()) {
        Json a = Json::array();
        a.arr.reserve(v.arr.size());
        for (const auto& e : v.arr) a.arr.push_back(sorted_json_keys(e));
        return a;
    }
    return v;
}
inline std::string json_tojson(const Json& v) {
    return q4::server::dump_python_json(sorted_json_keys(v));
}

inline std::string json_str_quoted(std::string_view s) {
    Json j = Json::str(s);
    return q4::server::dump_json(j);
}

// ---------------------------------------------------------------------------
// Chat template rendering
// ---------------------------------------------------------------------------
struct MgRenderOptions {
    std::string reasoning_effort = "xhigh";
    std::string cutoff_date = "2026-02-28";
    std::string current_date;  // empty -> omitted (Jinja default without strftime)
    bool add_generation_prompt = false;
    std::string deferred_render_mode = "tool_name_and_description";
    const Json* tools = nullptr;            // OpenAI tools array (optional)
    const Json* response_format = nullptr;  // OpenAI response_format (optional)
};

struct MgChatMessage {
    std::string role;
    Json content = Json::null();  // string or array of content parts
    std::string reasoning_content;
    Json tool_calls = Json::array();
    std::string name;
    std::string tool_call_id;
    std::string recipient;      // assistant recipient override
    bool has_recipient = false;
    bool has_end_turn = false;
    bool end_turn = false;
};

inline bool mg_parse_message(const Json& j, MgChatMessage& m, std::string& err) {
    if (!j.is_object()) {
        err = "message must be a JSON object";
        return false;
    }
    const Json* r = j.find("role");
    if (!r || !r->is_string()) {
        err = "message.role must be a string";
        return false;
    }
    m.role = r->s;
    if (const Json* c = j.find("content")) m.content = *c;
    else m.content = Json::null();
    const Json* rc = j.find("reasoning_content");
    if (!rc) rc = j.find("reasoning");
    if (rc) {
        if (rc->is_string()) m.reasoning_content = rc->s;
        else if (rc->is_array()) {
            // Extract text parts from structured reasoning content.
            for (const auto& part : rc->arr) {
                if (part.is_string()) m.reasoning_content += part.s;
                else if (part.is_object()) {
                    const std::string tp = part.get_string("type");
                    if (tp == "text" || tp == "reasoning" || tp.empty())
                        m.reasoning_content += part.get_string("text");
                }
            }
        }
    }
    if (const Json* tc = j.find("tool_calls")) m.tool_calls = *tc;
    if (const Json* n = j.find("name"); n && n->is_string()) m.name = n->s;
    if (const Json* id = j.find("tool_call_id"); id && id->is_string()) m.tool_call_id = id->s;
    if (const Json* rec = j.find("recipient"); rec && rec->is_string()) {
        m.recipient = rec->s;
        m.has_recipient = true;
    }
    if (const Json* et = j.find("end_turn"); et && et->is_bool()) {
        m.end_turn = et->b;
        m.has_end_turn = true;
    }
    return true;
}

// Render message content (string or OpenAI content-parts array) per template.
inline std::string render_content(const Json& content) {
    if (content.is_string()) return esc_text(content.s);
    if (content.is_null()) return std::string();
    if (content.is_array()) {
        std::string out;
        for (const auto& part : content.arr) {
            if (!part.is_object()) continue;
            const std::string type = part.get_string("type");
            if (type == "image" || type == "input_image" || type == "image_url") {
                out += kStrPatch;
            } else if (type == "video" || type == "input_video" || type == "video_url") {
                out += kStrVideo;
            } else if (type == "text" || type == "input_text" || type == "output_text") {
                out += esc_text(part.get_string("text"));
            }
        }
        return out;
    }
    // Scalar fallback: stringify via JSON dump then escape (Jinja `| string`).
    return esc_text(q4::server::dump_json(content));
}

// Render one tool call `<atem:function_calls>` block.
inline bool render_atem_tool_call(const Json& tc, std::string& out, std::string& err) {
    if (!tc.is_object()) {
        err = "tool_call must be an object";
        return false;
    }
    const Json* fn = tc.find("function");
    if (!fn || !fn->is_object()) {
        err = "tool_call.function must be an object";
        return false;
    }
    const Json* name = fn->find("name");
    if (!name || !name->is_string()) {
        err = "tool_call.function.name must be a string";
        return false;
    }
    const Json* args = fn->find("arguments");
    if (!args) {
        err = "tool_call.function.arguments missing";
        return false;
    }
    // The template requires arguments to be a mapping (dict). Accept the
    // OpenAI wire convention where arguments is a JSON-encoded string.
    Json args_obj;
    const Json* aptr = args;
    if (args->is_string()) {
        std::string perr;
        if (!q4::server::parse_json(args->s, args_obj, perr) || !args_obj.is_object()) {
            err = "tool_call.function.arguments string must decode to a JSON object";
            return false;
        }
        aptr = &args_obj;
    } else if (!args->is_object()) {
        err = "tool_call.function.arguments must be a dict mapping";
        return false;
    }
    out += "<atem:function_calls>\n<atem:invoke name=\"";
    out += esc_attr(name->s);
    out += "\">\n";
    for (const auto& kv : aptr->obj) {
        out += "<atem:parameter name=\"";
        out += esc_attr(kv.first);
        out += "\">";
        const Json& v = kv.second;
        if (v.is_bool()) {
            out += v.b ? "true" : "false";
        } else if (v.is_null()) {
            out += "null";
        } else if (v.is_object() || v.is_array()) {
            out += esc_text(json_tojson(v));
        } else if (v.is_string()) {
            out += esc_text(v.s);
        } else if (v.is_int()) {
            out += std::to_string(v.i);
        } else {
            out += esc_text(q4::server::dump_json(v));
        }
        out += "</atem:parameter>\n";
    }
    out += "</atem:invoke>\n</atem:function_calls>";
    return true;
}

inline std::string render_fn_schema_line(const std::string& name, const Json& fn, bool deferred,
                                         const std::string& deferred_render_mode) {
    std::string desc = fn.get_string("description");
    std::string out;
    if (deferred) {
        std::string d = desc;
        if (deferred_render_mode != "tool_name_only") {
            if (!d.empty()) d += " ";
            d += "[deferred: use tool_search to load full schema]";
        }
        out += "\n{\"name\": ";
        out += esc_text(json_str_quoted(name));
        out += ", \"description\": ";
        out += esc_text(json_str_quoted(d));
        out += ", \"defer_loading\": true}";
        return out;
    }
    const Json* params = fn.find("parameters");
    std::string p;
    if (!params || (params->is_object() && params->obj.empty())) {
        p = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
    } else if (params->is_object() && params->find("additionalProperties") == nullptr) {
        p = json_tojson(*params);
        if (!p.empty() && p.back() == '}') p.pop_back();
        p += ", \"additionalProperties\": false}";
    } else {
        p = json_tojson(*params);
    }
    out += "\n{\"name\": ";
    out += esc_text(json_str_quoted(name));
    out += ", \"description\": ";
    out += esc_text(json_str_quoted(desc));
    out += ", \"parameters\": ";
    out += esc_text(p);
    out += "}";
    return out;
}

inline std::string render_tool_defs(const Json& tools, const std::string& deferred_render_mode) {
    std::string out;
    out +=
        "In this environment you have access to a set of tools you can use to answer the user's "
        "question.\n\n";
    out += "You can invoke a function by writing a \"<atem:function_calls>\" block like the "
           "following:\n";
    out += "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter "
           "name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n"
           "</atem:function_calls>\n\n";
    out += "String and scalar parameters should be specified as is, while lists and objects "
           "should use JSON format. Note that spaces for string values are not stripped. The "
           "output is not expected to be valid XML and is parsed with regular expressions.\n";
    out += "Here are the functions available in JSONSchema format:\n";
    std::string meta, fns;
    bool loose = false;
    for (const auto& tool : tools.arr) {
        if (!tool.is_object()) continue;
        const std::string ttype = tool.get_string("type");
        if (ttype == "namespace") {
            const bool ns_deferred = tool.get_bool("defer_loading", false);
            std::string ns_desc = tool.get_string("description");
            if (ns_deferred) {
                if (deferred_render_mode == "tool_name_only")
                    ns_desc = "[deferred: use tool_search to load descriptions and schemas]";
                else {
                    if (!ns_desc.empty()) ns_desc += " ";
                    ns_desc += "[deferred: use tool_search to discover functions]";
                }
            }
            const Json* members = tool.find("tools");
            bool has_t = false, has_f = false;
            if (members && members->is_array()) {
                for (const auto& m : members->arr) {
                    const Json* fn = m.is_object() && m.find("function") ? m.find("function") : &m;
                    const Json* dl = fn->find("defer_loading");
                    const bool d = dl && dl->is_bool() && dl->b;
                    const bool explicit_false = dl && dl->is_bool() && !dl->b;
                    if (!explicit_false) has_t = true;
                    has_f = has_f || explicit_false;
                    (void)d;
                }
            }
            meta += "\n{\"name\": ";
            meta += esc_text(json_str_quoted(tool.get_string("name")));
            meta += ", \"description\": ";
            meta += esc_text(json_str_quoted(ns_desc));
            meta += ns_deferred ? ", \"has_deferred_functions\": true}" : "}";
            if (members && members->is_array()) {
                for (const auto& m : members->arr) {
                    const bool has_fn = m.is_object() && m.find("function") != nullptr;
                    const Json& fn = has_fn ? *m.find("function") : m;
                    const Json* dl = fn.find("defer_loading");
                    const bool eager = has_t && has_f && dl && dl->is_bool() && !dl->b;
                    if (!ns_deferred || eager || deferred_render_mode == "tool_name_only") {
                        const bool deferred =
                            ns_deferred ? !eager : (dl && dl->is_bool() && dl->b);
                        fns += render_fn_schema_line(tool.get_string("name") + "." +
                                                         fn.get_string("name"),
                                                     fn, deferred, deferred_render_mode);
                    }
                }
            }
        } else {
            const Json* fn = tool.find("function");
            const Json& f = fn ? *fn : tool;
            if (!loose) {
                meta += "\n{\"name\": \"\", \"description\": \"\"}";
                loose = true;
            }
            const Json* dl = f.find("defer_loading");
            const bool deferred = dl && dl->is_bool() && dl->b;
            fns += render_fn_schema_line(f.get_string("name"), f, deferred, deferred_render_mode);
        }
    }
    out += "// Tool metadata" + meta + "\n// Function schemas" + fns;
    out += "\n\n";
    out += "Here are examples of how to call functions in the tool set. To make parallel tool "
           "calls, emit each call as its own message (one tool call per message) in consecutive "
           "messages, as shown below:\n";
    out += "(If the tool namespace is not specified, invoke the function directly as "
           "`example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)"
           "\n\n";
    out += "to=example_tool_name_1.example_function_name_1\n\n";
    out += "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n";
    out += "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n";
    out += "</atem:invoke>\n</atem:function_calls>\n\n";
    out += "to=example_tool_name_2.example_function_name_2\n\n";
    out += "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n";
    out += "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\n"
           "that can span\n\"multiple\" lines\n</atem:parameter>\n";
    out += "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n";
    out += "</atem:invoke>\n</atem:function_calls>\n\n";
    out += "Tool Use Constraints:\n";
    out += "You can only invoke one tool call in a single message. To invoke multiple tools in "
           "parallel, emit them across separate messages in the same assistant turn, one per "
           "message.";
    return out;
}

inline std::string render_valid_recipients(const Json* tools) {
    std::string out = "Use the appropriate recipient for each message:\n\n";
    out += "- \"self\": private reasoning and tool planning.\n";
    out += "- \"commentary\": user-visible intermediate updates while the assistant will continue "
           "working, including messages sent to the user before or between tool calls.\n";
    std::vector<std::string> names;
    const bool has_tools = tools && tools->is_array() && !tools->arr.empty();
    if (has_tools) {
        bool first_fn = true;
        for (const auto& tool : tools->arr) {
            if (!tool.is_object()) continue;
            if (tool.get_string("type") == "namespace") {
                names.push_back(tool.get_string("name") + ".*");
            } else if (first_fn) {
                const Json* fn = tool.find("function");
                const Json& f = fn ? *fn : tool;
                const std::string n = f.get_string("name");
                names.push_back("[func_name] (e.g., " + n + ")");
                first_fn = false;
            }
        }
        std::sort(names.begin(), names.end());
        names.erase(std::unique(names.begin(), names.end()), names.end());
        out += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
    }
    out += "- \"user\": messages that end the assistant turn, such as a completed response or "
           "clarification question that waits for the user's reply; do not use for pre-tool "
           "updates or partial responses.\n";
    std::vector<std::string> recips;
    recips.push_back("\"self\"");
    recips.push_back("\"commentary\"");
    for (const auto& n : names) recips.push_back("\"" + esc_header(n) + "\"");
    recips.push_back("\"user\"");
    out += "\n# Valid recipients: ";
    for (size_t i = 0; i < recips.size(); ++i) {
        if (i) out += ", ";
        out += recips[i];
    }
    out += ".";
    return out;
}

inline bool render_chat_messages(const std::vector<MgChatMessage>& messages,
                                 const MgRenderOptions& opts, std::string& out,
                                 std::string& err) {
    if (!valid_reasoning_effort(opts.reasoning_effort)) {
        err = "Unsupported reasoning_effort: " + opts.reasoning_effort +
              ". Expected one of: low, medium, high, xhigh.";
        return false;
    }
    out.clear();
    out += kStrBos;
    size_t rest0 = 0;
    std::string instructions;
    bool has_instructions = false;
    if (!messages.empty() &&
        (messages[0].role == "system" || messages[0].role == "developer")) {
        instructions = render_content(messages[0].content);
        replace_all(instructions, "Reasoning effort", "Reasoning strength");
        replace_all(instructions, "Reasoning Effort", "Reasoning Strength");
        replace_all(instructions, "reasoning effort", "reasoning strength");
        replace_all(instructions, "REASONING EFFORT", "REASONING STRENGTH");
        has_instructions = !instructions.empty();
        rest0 = 1;
    }
    std::vector<std::string> sys_parts;
    sys_parts.push_back(
        "You are an open source large language model trained by Meta Superintelligence Labs");
    sys_parts.push_back("Knowledge cutoff: " + opts.cutoff_date + ".");
    if (!opts.current_date.empty()) sys_parts.push_back("Current date: " + opts.current_date + ".");
    if (has_instructions) sys_parts.push_back(instructions);
    const bool has_tools = opts.tools && opts.tools->is_array() && !opts.tools->arr.empty();
    if (has_tools) sys_parts.push_back(trim_copy(render_tool_defs(*opts.tools, opts.deferred_render_mode)));
    if (opts.response_format && opts.response_format->is_object()) {
        const Json* rf_type = opts.response_format->find("type");
        const Json* js = opts.response_format->find("json_schema");
        if (rf_type && rf_type->is_string() && rf_type->s == "json_schema" && js &&
            js->is_object() && js->find("schema") && js->find("schema")->is_object()) {
            sys_parts.push_back(
                "In your final response to the user's latest message the output must adhere to "
                "the following json schema: " +
                esc_text(json_tojson(*js->find("schema"))));
        }
    }
    if (lower_ascii(instructions).find("reasoning strength:") == std::string::npos) {
        sys_parts.push_back("Reasoning strength: " +
                            std::to_string(reasoning_effort_strength(opts.reasoning_effort)) +
                            ".");
    }
    sys_parts.push_back(trim_copy(render_valid_recipients(has_tools ? opts.tools : nullptr)));
    out += "<|start|>system<|message|>";
    for (size_t i = 0; i < sys_parts.size(); ++i) {
        if (i) out += "\n\n";
        out += sys_parts[i];
    }
    out += kStrEot;

    for (size_t mi = rest0; mi < messages.size(); ++mi) {
        const MgChatMessage& m = messages[mi];
        const bool next_same =
            (mi + 1 < messages.size()) && (messages[mi + 1].role == m.role);
        const std::string end_token = next_same ? kStrEom : kStrEot;
        if (m.role == "system" || m.role == "developer") {
            out += "<|start|>" + m.role + "<|message|>";
            out += render_content(m.content);
            out += kStrEot;
        } else if (m.role == "user") {
            out += "<|start|>user<|message|>";
            out += render_content(m.content);
            out += kStrEot;
        } else if (m.role == "tool") {
            std::string tname = m.name;
            if (tname.empty()) {
                const std::string tcid = m.tool_call_id;
                for (const auto& prev : messages) {
                    if (!prev.tool_calls.is_array()) continue;
                    for (const auto& tc : prev.tool_calls.arr) {
                        if (!tc.is_object()) continue;
                        const Json* id = tc.find("id");
                        if (!tcid.empty() && id && id->is_string() && id->s == tcid) {
                            const Json* fn = tc.find("function");
                            if (fn && fn->is_object()) tname = fn->get_string("name");
                        }
                    }
                }
            }
            if (tname.empty()) {
                err = "tool message has no name and no matching tool_call_id";
                return false;
            }
            out += "<|start|>tool " + esc_header(tname) + "<|message|><tool_output name=\"" +
                   esc_attr(tname) + "\">\n";
            out += render_content(m.content);
            out += "\n</tool_output><|eot|>";
        } else if (m.role == "assistant") {
            if (!m.reasoning_content.empty()) {
                out += "<|start|>assistant to=self<|message|>";
                out += esc_text(m.reasoning_content);
                out += kStrEom;
            }
            const std::string body = render_content(m.content);
            const bool has_tc = m.tool_calls.is_array() && !m.tool_calls.arr.empty();
            if (has_tc) {
                if (!body.empty()) {
                    out += "<|start|>assistant to=commentary<|message|>" + body + kStrEom;
                }
                for (size_t ti = 0; ti < m.tool_calls.arr.size(); ++ti) {
                    const Json& tc = m.tool_calls.arr[ti];
                    const Json* fn = tc.is_object() ? tc.find("function") : nullptr;
                    if (!fn || !fn->is_object()) {
                        err = "assistant tool_call missing function object";
                        return false;
                    }
                    out += "<|start|>assistant to=" + esc_header(fn->get_string("name")) +
                           "<|message|>";
                    if (!render_atem_tool_call(tc, out, err)) return false;
                    out += (ti + 1 == m.tool_calls.arr.size()) ? end_token : kStrEom;
                }
            } else if (!body.empty() || m.reasoning_content.empty()) {
                std::string recipient = "user";
                if (m.has_recipient && !m.recipient.empty()) recipient = m.recipient;
                bool end_turn = true;
                if (recipient == "user") end_turn = true;
                else if (recipient == "self" || recipient == "commentary") end_turn = false;
                else if (m.has_end_turn) end_turn = m.end_turn;
                else end_turn = false;
                out += "<|start|>assistant to=" + esc_header(recipient) + "<|message|>" + body;
                out += end_turn ? kStrEot : kStrEom;
            }
        }
        // other roles are ignored by the template
    }
    if (opts.add_generation_prompt) out += "<|start|>assistant";
    return true;
}

// Convenience: render directly from OpenAI JSON messages array.
inline bool render_chat(const Json& messages_json, const MgRenderOptions& opts, std::string& out,
                        std::string& err) {
    if (!messages_json.is_array()) {
        err = "messages must be an array";
        return false;
    }
    std::vector<MgChatMessage> msgs;
    msgs.reserve(messages_json.arr.size());
    for (const auto& j : messages_json.arr) {
        MgChatMessage m;
        if (!mg_parse_message(j, m, err)) return false;
        msgs.push_back(std::move(m));
    }
    return render_chat_messages(msgs, opts, out, err);
}

// ---------------------------------------------------------------------------
// Assistant block / reasoning / tool-call parser (streaming)
// ---------------------------------------------------------------------------
struct MgToolCallJson {
    std::string id;
    std::string name;
    Json arguments = Json::object();
};

inline std::string mg_generate_tool_call_id(size_t index) {
    // Deterministic local id; callers may override with their own scheme.
    char buf[48];
    std::snprintf(buf, sizeof(buf), "call_mg%06zu", index);
    return std::string(buf);
}

inline bool parse_tool_arguments_value(std::string_view raw, Json& out) {
    // Template renders scalar values without quotes; try JSON scalar/object
    // first, fall back to string.
    std::string s = trim_copy(raw);
    std::string perr;
    if (q4::server::parse_json(s, out, perr)) return true;
    // Try wrapping in quotes to parse booleans/numbers/objects that had JSON
    // formatting; if that fails, treat as plain text string.
    out = Json::str(std::string(raw));
    return true;
}

// Parse one `<atem:function_calls>` ... `</atem:function_calls>` block from
// `segment` and append zero or more calls. Tolerant of multiple invokes.
inline int extract_atem_tool_calls(std::string_view segment, std::vector<MgToolCallJson>& out) {
    int added = 0;
    size_t pos = 0;
    while (true) {
        const size_t fc = segment.find("<atem:function_calls>", pos);
        if (fc == std::string_view::npos) break;
        const size_t fc_end = segment.find("</atem:function_calls>", fc);
        if (fc_end == std::string_view::npos) break;
        const std::string_view block =
            segment.substr(fc + 21, fc_end - (fc + 21));
        size_t ip = 0;
        while (true) {
            const size_t inv = block.find("<atem:invoke name=\"", ip);
            if (inv == std::string_view::npos) break;
            const size_t name_start = inv + 19;
            const size_t name_end = block.find('"', name_start);
            if (name_end == std::string_view::npos) break;
            std::string fname(block.substr(name_start, name_end - name_start));
            const size_t inv_end = block.find("</atem:invoke>", name_end);
            if (inv_end == std::string_view::npos) break;
            const std::string_view body = block.substr(name_end, inv_end - name_end);
            MgToolCallJson tc;
            tc.id = mg_generate_tool_call_id(out.size());
            tc.name = fname;
            tc.arguments = Json::object();
            size_t pp = 0;
            while (true) {
                const size_t pr = body.find("<atem:parameter name=\"", pp);
                if (pr == std::string_view::npos) break;
                const size_t pk0 = pr + 22;
                const size_t pk1 = body.find('"', pk0);
                if (pk1 == std::string_view::npos) break;
                const size_t gt = body.find('>', pk1);
                if (gt == std::string_view::npos) break;
                const size_t closed = body.find("</atem:parameter>", gt + 1);
                if (closed == std::string_view::npos) break;
                const std::string key(body.substr(pk0, pk1 - pk0));
                const std::string_view raw =
                    body.substr(gt + 1, closed - (gt + 1));
                Json v;
                parse_tool_arguments_value(raw, v);
                tc.arguments.set(key, std::move(v));
                pp = closed + 17;
            }
            out.push_back(std::move(tc));
            ++added;
            ip = inv_end + 14;
        }
        pos = fc_end + 22;
    }
    return added;
}

// Incremental parser for model output after `<|start|>assistant`.
// Handles recipients `self` (reasoning), `commentary`/`user` (visible),
// tool-name recipients containing `<atem:function_calls>`, and plain text
// without structured headers. Safe across arbitrary chunk boundaries.
class MgAssistantParser {
public:
    struct Delta {
        std::string reasoning;
        std::string content;
        bool segment_done = false;
        bool tool_calls_changed = false;
    };

    void reset() {
        pending_.clear();
        state_ = State::Header;
        recipient_.clear();
        segment_.clear();
        reasoning_.clear();
        content_.clear();
        tool_calls_.clear();
        had_recipient_ = false;
        saw_any_ = false;
    }

    Delta feed(std::string_view chunk) {
        pending_.append(chunk.data(), chunk.size());
        return pump();
    }

    // Flush at end of generation (emits any held plain/segment text).
    Delta finish() {
        Delta d;
        if (!pending_.empty()) {
            if (state_ == State::Header) {
                // Unterminated header with no <|message|>: treat as plain text.
                state_ = State::Plain;
            }
            if (state_ == State::Plain) {
                emit_visible(pending_, d);
            } else if (state_ == State::Segment) {
                append_segment(pending_);
                Delta tail = flush_segment_delta();
                d.reasoning += tail.reasoning;
                d.content += tail.content;
                d.tool_calls_changed = d.tool_calls_changed || tail.tool_calls_changed;
            }
            pending_.clear();
        }
        if (state_ == State::Segment) {
            finalize_segment(d);
        } else if (state_ == State::Header && saw_any_) {
            // Dangling <|start|>/<|message|> only.
        }
        d.segment_done = true;
        state_ = State::Header;
        recipient_.clear();
        return d;
    }

    const std::string& reasoning() const { return reasoning_; }
    const std::string& content() const { return content_; }
    const std::vector<MgToolCallJson>& tool_calls() const { return tool_calls_; }
    const std::string& recipient() const { return recipient_; }
    bool had_recipient() const { return had_recipient_; }
    bool saw_structured_marker() const { return saw_any_; }

private:
    enum class State { Header, Segment, Plain };
    enum class Marker { None, Message, Eom, Eot, Start };

    static bool starts_with(std::string_view s, std::string_view pre) {
        return s.size() >= pre.size() && s.compare(0, pre.size(), pre) == 0;
    }

    static size_t marker_len_at(std::string_view s, size_t pos, Marker* m) {
        if (pos + 2 > s.size() || s[pos] != '<' || s[pos + 1] != '|') return 0;
        const std::string_view r = s.substr(pos);
        if (starts_with(r, "<|message|>")) { *m = Marker::Message; return 11; }
        if (starts_with(r, "<|start|>")) { *m = Marker::Start; return 9; }
        if (starts_with(r, "<|eom|>")) { *m = Marker::Eom; return 7; }
        if (starts_with(r, "<|eot|>")) { *m = Marker::Eot; return 7; }
        return 0;
    }

    // Length of the longest suffix of `s` that is a proper prefix of any
    // structured marker (to be held back across chunk boundaries).
    static size_t partial_marker_hold(std::string_view s) {
        static const char* kM[] = {"<|message|>", "<|start|>", "<|eom|>", "<|eot|>"};
        size_t hold = 0;
        for (const char* m : kM) {
            const std::string_view mv(m);
            const size_t maxl = std::min(s.size(), mv.size() - 1);
            for (size_t l = maxl; l > hold; --l) {
                if (s.substr(s.size() - l) == mv.substr(0, l)) {
                    hold = l;
                    break;
                }
            }
        }
        return hold;
    }

    static bool looks_like_header_prefix(std::string_view s) {
        std::string_view t = s;
        while (!t.empty() && (t[0] == ' ' || t[0] == '\t')) t.remove_prefix(1);
        if (t.empty()) return true;  // all whitespace so far
        if (starts_with(t, "to=")) return true;
        if (t.size() < 3 && starts_with("to=", t)) return true;
        if (t[0] == '<' && t.size() < 10) return partial_marker_hold(t) > 0 || t == "<";
        return false;
    }

    void emit_visible(std::string_view text, Delta& d) {
        if (text.empty()) return;
        content_.append(text.data(), text.size());
        d.content.append(text.data(), text.size());
    }
    void emit_reasoning(std::string_view text, Delta& d) {
        if (text.empty()) return;
        reasoning_.append(text.data(), text.size());
        d.reasoning.append(text.data(), text.size());
    }
    void append_segment(std::string_view text) {
        segment_.append(text.data(), text.size());
    }

    // Emit streaming deltas for the un-emitted part of segment_ when the
    // recipient is a normal visible/reasoning channel. Tool recipients keep
    // the whole segment buffered until the segment closes.
    Delta flush_segment_delta() {
        Delta d;
        if (recipient_ == "self") {
            emit_reasoning(segment_, d);
            segment_.clear();
        } else if (recipient_ == "commentary" || recipient_ == "user" || recipient_.empty()) {
            emit_visible(segment_, d);
            segment_.clear();
        } else {
            // Tool recipient: keep the full segment buffered until it closes
            // so the XML tool-call block can be parsed intact.
        }
        return d;
    }

    void finalize_segment(Delta& d) {
        if (recipient_.empty() || recipient_ == "self" || recipient_ == "commentary" ||
            recipient_ == "user") {
            // Already streamed via flush_segment_delta (pending_ always flushed
            // before finalize_segment).
            segment_.clear();
        } else {
            const size_t before = tool_calls_.size();
            extract_atem_tool_calls(segment_, tool_calls_);
            if (tool_calls_.size() != before) {
                d.tool_calls_changed = true;
            } else if (!segment_.empty()) {
                emit_visible(segment_, d);
            }
            segment_.clear();
        }
        d.segment_done = true;
    }

    void parse_header_recipient(std::string_view header) {
        recipient_.clear();
        size_t p = header.find("to=");
        if (p == std::string_view::npos) return;
        p += 3;
        size_t e = p;
        while (e < header.size() && header[e] != ' ' && header[e] != '\t' &&
               header[e] != '\r' && header[e] != '\n') {
            ++e;
        }
        if (e > p) {
            // Trim trailing '<' / '<|' remnants if a marker prefix follows.
            recipient_.assign(header.substr(p, e - p));
            if (!recipient_.empty()) had_recipient_ = true;
        }
    }

    Delta pump() {
        Delta out;
        while (!pending_.empty()) {
            if (state_ == State::Header) {
                // Look for the next structured marker.
                size_t pos = 0;
                Marker mk = Marker::None;
                size_t ml = 0;
                for (size_t i = 0; i < pending_.size(); ++i) {
                    if (pending_[i] == '<') {
                        Marker m2 = Marker::None;
                        const size_t l = marker_len_at(pending_, i, &m2);
                        if (l > 0) {
                            pos = i;
                            mk = m2;
                            ml = l;
                            break;
                        }
                    }
                }
                if (ml > 0) {
                    const std::string_view header(pending_.data(), pos);
                    if (mk == Marker::Message) {
                        if (pos > 0) parse_header_recipient(header);
                        saw_any_ = true;
                        pending_.erase(0, pos + ml);
                        segment_.clear();
                        state_ = State::Segment;
                        continue;
                    }
                    if (mk == Marker::Start) {
                        // Consume optional role/recipient header preceding start
                        // as part of the next structured turn.
                        if (pos > 0) {
                            const std::string_view pre(pending_.data(), pos);
                            const std::string t = trim_copy(pre);
                            if (!t.empty() && t.find("assistant") == std::string::npos) {
                                emit_visible(pre, out);
                            }
                        }
                        saw_any_ = true;
                        pending_.erase(0, pos + ml);
                        // Skip optional "assistant" role token before " to=...".
                        if (starts_with(pending_, "assistant")) {
                            pending_.erase(0, 9);
                        }
                        // Now expect optional " to=...<|message|>"; otherwise a
                        // direct marker/text.
                        continue;
                    }
                    // Eom/Eot in header without message: consume, ignore.
                    saw_any_ = true;
                    pending_.erase(0, pos + ml);
                    continue;
                }
                // No complete marker.
                const std::string_view all(pending_);
                if (!saw_any_ && !looks_like_header_prefix(all)) {
                    state_ = State::Plain;
                    continue;
                }
                // Hold if the pending text could still become a header prefix or
                // contain the beginning of `<|message|>`.
                if (partial_marker_hold(all) > 0) break;
                if (all.find("to=") != std::string_view::npos) {
                    // Recipient without message marker yet; wait for marker.
                    break;
                }
                if (!saw_any_) {
                    if (looks_like_header_prefix(all)) break;
                    state_ = State::Plain;
                    continue;
                }
                // After a <|start|> we may have " to=..." awaiting <|message|>.
                break;
            }
            if (state_ == State::Segment) {
                size_t pos = 0;
                Marker mk = Marker::None;
                size_t ml = 0;
                for (size_t i = 0; i < pending_.size(); ++i) {
                    if (pending_[i] == '<') {
                        Marker m2 = Marker::None;
                        const size_t l = marker_len_at(pending_, i, &m2);
                        if (l > 0) {
                            pos = i;
                            mk = m2;
                            ml = l;
                            break;
                        }
                    }
                }
                const std::string_view all(pending_);
                if (ml == 0) {
                    const size_t hold = partial_marker_hold(all);
                    const size_t emit_n = all.size() - hold;
                    if (emit_n > 0) {
                        const std::string_view piece(all.data(), emit_n);
                        append_segment(piece);
                        Delta d = flush_segment_delta();
                        out.reasoning += d.reasoning;
                        out.content += d.content;
                        pending_.erase(0, emit_n);
                        continue;
                    }
                    break;
                }
                if (pos > 0) {
                    const std::string_view piece(all.data(), pos);
                    append_segment(piece);
                    Delta d = flush_segment_delta();
                    out.reasoning += d.reasoning;
                    out.content += d.content;
                }
                pending_.erase(0, pos + ml);
                saw_any_ = true;
                if (mk == Marker::Eom || mk == Marker::Eot) {
                    // Flush any held partial text before closing segment.
                    if (!pending_.empty()) {
                        // No marker left in pending at this point? There may be
                        // partial marker text at the end of pending from <= pos;
                        // nothing extra here because pos consumed all before.
                    }
                    finalize_segment(out);
                    state_ = State::Header;
                    recipient_.clear();
                    continue;
                }
                if (mk == Marker::Start) {
                    finalize_segment(out);
                    state_ = State::Header;
                    recipient_.clear();
                    if (starts_with(pending_, "assistant")) pending_.erase(0, 9);
                    continue;
                }
                if (mk == Marker::Message) {
                    // Unexpected repeated message marker: start a fresh segment.
                    flush_segment_delta();
                    segment_.clear();
                    state_ = State::Segment;
                    continue;
                }
                continue;
            }
            // State::Plain: stream visible content, still reacting to markers.
            {
                size_t pos = 0;
                Marker mk = Marker::None;
                size_t ml = 0;
                for (size_t i = 0; i < pending_.size(); ++i) {
                    if (pending_[i] == '<') {
                        Marker m2 = Marker::None;
                        const size_t l = marker_len_at(pending_, i, &m2);
                        if (l > 0) {
                            pos = i;
                            mk = m2;
                            ml = l;
                            break;
                        }
                    }
                }
                const std::string_view all(pending_);
                if (ml == 0) {
                    const size_t hold = partial_marker_hold(all);
                    const size_t emit_n = all.size() - hold;
                    if (emit_n > 0) {
                        const std::string_view piece(all.data(), emit_n);
                        emit_visible(piece, out);
                        pending_.erase(0, emit_n);
                        continue;
                    }
                    break;
                }
                if (pos > 0) {
                    const std::string_view piece(all.data(), pos);
                    emit_visible(piece, out);
                }
                pending_.erase(0, pos + ml);
                saw_any_ = true;
                if (mk == Marker::Eom || mk == Marker::Eot) {
                    state_ = State::Header;
                    recipient_.clear();
                } else if (mk == Marker::Start) {
                    state_ = State::Header;
                    recipient_.clear();
                    if (starts_with(pending_, "assistant")) pending_.erase(0, 9);
                } else if (mk == Marker::Message) {
                    state_ = State::Segment;
                    segment_.clear();
                }
                continue;
            }
        }
        return out;
    }

    std::string pending_;
    State state_ = State::Header;
    std::string recipient_;
    std::string segment_;
    std::string reasoning_;
    std::string content_;
    std::vector<MgToolCallJson> tool_calls_;
    bool had_recipient_ = false;
    bool saw_any_ = false;
};

// One-shot parse helper (used by non-streaming path and tests).
inline void parse_assistant_text(const std::string& raw, std::string& reasoning,
                                 std::string& content,
                                 std::vector<MgToolCallJson>& tool_calls) {
    MgAssistantParser p;
    p.reset();
    p.feed(raw);
    p.finish();
    reasoning = p.reasoning();
    content = p.content();
    tool_calls = p.tool_calls();
}

// OpenAI tool_calls JSON conversion.
inline Json mg_tool_calls_to_openai(const std::vector<MgToolCallJson>& calls) {
    Json arr = Json::array();
    for (const auto& c : calls) {
        Json obj = Json::object();
        obj.set("id", Json::str(c.id));
        obj.set("type", Json::str("function"));
        Json fn = Json::object();
        fn.set("name", Json::str(c.name));
        fn.set("arguments", Json::str(q4::server::dump_json(c.arguments)));
        obj.set("function", std::move(fn));
        arr.push_back(std::move(obj));
    }
    return arr;
}

// ---------------------------------------------------------------------------
// Stop-sequence detector (string stops, UTF-8 safe holdback)
// ---------------------------------------------------------------------------
class MgStopDetector {
public:
    MgStopDetector() = default;
    explicit MgStopDetector(const std::vector<std::string>& stops) { set_stops(stops); }

    void set_stops(const std::vector<std::string>& stops) {
        stops_.clear();
        for (const auto& s : stops) {
            if (!s.empty()) stops_.push_back(s);
        }
        pending_.clear();
        stopped_ = false;
        matched_.clear();
    }
    void reset() {
        pending_.clear();
        stopped_ = false;
        matched_.clear();
    }
    bool stopped() const { return stopped_; }
    const std::string& matched() const { return matched_; }
    bool has_stops() const { return !stops_.empty(); }

    // Feed a text chunk; returns the safe visible prefix to emit, withholding
    // any suffix that could still grow into a stop string. After a stop hit,
    // subsequent feeds return empty.
    std::string feed(std::string_view chunk) {
        if (stopped_) return std::string();
        if (stops_.empty()) return std::string(chunk);
        pending_.append(chunk.data(), chunk.size());
        // Find earliest stop match inside pending.
        size_t best = std::string::npos;
        const std::string* best_stop = nullptr;
        for (const auto& s : stops_) {
            const size_t p = pending_.find(s);
            if (p != std::string::npos &&
                (best == std::string::npos || p < best ||
                 (p == best && s.size() > best_stop->size()))) {
                best = p;
                best_stop = &s;
            }
        }
        if (best != std::string::npos) {
            std::string emit = pending_.substr(0, best);
            matched_ = *best_stop;
            stopped_ = true;
            pending_.clear();
            return emit;
        }
        // Hold back longest suffix of pending that is a prefix of any stop.
        size_t hold = 0;
        for (const auto& s : stops_) {
            const size_t max_check = std::min(pending_.size(), s.size() - 1);
            for (size_t len = max_check; len > hold; --len) {
                if (pending_.compare(pending_.size() - len, len, s, 0, len) == 0) {
                    hold = len;
                    break;
                }
            }
        }
        const size_t emit_n = pending_.size() - hold;
        std::string emit = pending_.substr(0, emit_n);
        pending_.erase(0, emit_n);
        return emit;
    }

    // Flush any held-back tail at end of generation.
    std::string finish() {
        if (stopped_) return std::string();
        std::string out = pending_;
        pending_.clear();
        return out;
    }

private:
    std::vector<std::string> stops_;
    std::string pending_;
    bool stopped_ = false;
    std::string matched_;
};

// ---------------------------------------------------------------------------
// Telemetry / finish-reason contract + JSON / SSE serialization
// ---------------------------------------------------------------------------
struct MgFinishState {
    bool cancelled = false;
    bool stop_hit = false;
    bool hit_length = false;
    bool stopped_eos = false;
    bool any_tool_calls = false;
};

// EXACT contract used by the HTTP server: a stop-sequence hit is a normal
// completion (finish_reason = "stop"), never a client cancellation.
inline void mg_normalize_stop_cancel(MgFinishState& gr) {
    if (gr.stop_hit) gr.cancelled = false;
}

inline std::string mg_finish_reason(const MgFinishState& gr) {
    if (gr.cancelled && !gr.stop_hit) return "cancelled";
    if (gr.stop_hit) return "stop";
    if (gr.any_tool_calls) return "tool_calls";
    if (gr.stopped_eos) return "stop";
    if (gr.hit_length) return "length";
    return "stop";
}

inline std::string mg_sse_frame(const Json& obj) {
    return "data: " + q4::server::dump_json(obj) + "\n\n";
}
inline std::string mg_sse_done() { return "data: [DONE]\n\n"; }

inline Json mg_chat_chunk_delta(const std::string& id, const std::string& model, int64_t created,
                                const Json& delta, bool first_chunk) {
    Json root = Json::object();
    root.set("id", Json::str(id));
    root.set("object", Json::str("chat.completion.chunk"));
    root.set("created", Json::integer(created));
    root.set("model", Json::str(model));
    Json choices = Json::array();
    Json ch = Json::object();
    ch.set("index", Json::integer(0));
    ch.set("delta", delta);
    ch.set("finish_reason", Json::null());
    (void)first_chunk;
    choices.push_back(std::move(ch));
    root.set("choices", std::move(choices));
    return root;
}

inline Json mg_chat_chunk_role(const std::string& id, const std::string& model, int64_t created) {
    Json delta = Json::object();
    delta.set("role", Json::str("assistant"));
    delta.set("content", Json::str(""));
    return mg_chat_chunk_delta(id, model, created, delta, true);
}

inline Json mg_chat_chunk_finish(const std::string& id, const std::string& model, int64_t created,
                                 const std::string& finish_reason) {
    Json delta = Json::object();
    Json root = Json::object();
    root.set("id", Json::str(id));
    root.set("object", Json::str("chat.completion.chunk"));
    root.set("created", Json::integer(created));
    root.set("model", Json::str(model));
    Json choices = Json::array();
    Json ch = Json::object();
    ch.set("index", Json::integer(0));
    ch.set("delta", std::move(delta));
    ch.set("finish_reason", Json::str(finish_reason));
    choices.push_back(std::move(ch));
    root.set("choices", std::move(choices));
    return root;
}

inline Json mg_usage_json(int prompt_tokens, int completion_tokens, int reasoning_tokens) {
    Json u = Json::object();
    u.set("prompt_tokens", Json::integer(prompt_tokens));
    u.set("completion_tokens", Json::integer(completion_tokens));
    u.set("total_tokens", Json::integer(prompt_tokens + completion_tokens));
    Json ptd = Json::object();
    ptd.set("cached_tokens", Json::integer(0));
    u.set("prompt_tokens_details", std::move(ptd));
    Json ctd = Json::object();
    ctd.set("reasoning_tokens", Json::integer(reasoning_tokens));
    u.set("completion_tokens_details", std::move(ctd));
    return u;
}

inline Json mg_chat_completion_json(const std::string& id, const std::string& model,
                                    int64_t created, const std::string& content,
                                    const std::string& reasoning_content,
                                    const Json& tool_calls, const std::string& finish_reason,
                                    int prompt_tokens, int completion_tokens,
                                    int reasoning_tokens) {
    Json root = Json::object();
    root.set("id", Json::str(id));
    root.set("object", Json::str("chat.completion"));
    root.set("created", Json::integer(created));
    root.set("model", Json::str(model));
    Json choices = Json::array();
    Json ch = Json::object();
    ch.set("index", Json::integer(0));
    Json msg = Json::object();
    msg.set("role", Json::str("assistant"));
    msg.set("content", Json::str(content));
    if (!reasoning_content.empty())
        msg.set("reasoning_content", Json::str(reasoning_content));
    if (tool_calls.is_array() && !tool_calls.arr.empty())
        msg.set("tool_calls", tool_calls);
    ch.set("message", std::move(msg));
    ch.set("finish_reason", Json::str(finish_reason));
    choices.push_back(std::move(ch));
    root.set("choices", std::move(choices));
    root.set("usage", mg_usage_json(prompt_tokens, completion_tokens, reasoning_tokens));
    return root;
}

inline Json mg_completion_json(const std::string& id, const std::string& model, int64_t created,
                               const std::string& text, const std::string& finish_reason,
                               int prompt_tokens, int completion_tokens) {
    Json root = Json::object();
    root.set("id", Json::str(id));
    root.set("object", Json::str("text_completion"));
    root.set("created", Json::integer(created));
    root.set("model", Json::str(model));
    Json choices = Json::array();
    Json ch = Json::object();
    ch.set("index", Json::integer(0));
    ch.set("text", Json::str(text));
    ch.set("finish_reason", Json::str(finish_reason));
    choices.push_back(std::move(ch));
    root.set("choices", std::move(choices));
    root.set("usage", mg_usage_json(prompt_tokens, completion_tokens, 0));
    return root;
}

}  // namespace srv
}  // namespace mg
