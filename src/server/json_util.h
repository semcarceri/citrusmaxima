#pragma once
// Minimal ordered JSON value/parser/serializer used by the CitrusMaxima
// server and tokenizer. Header-only, no external dependencies.
//
// Objects preserve insertion order (needed for deterministic Qwen4 tool-call
// parameter rendering). Two serializers are provided:
//   dump_json()        compact separators (OpenAI wire responses, tool args)
//   dump_python_json() Python json.dumps(ensure_ascii=False) spacing
//                      (", " and ": ") used to reproduce Qwen4ChatEncoder
//                      tool-schema bytes exactly.

#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace q4::server {

struct Json {
    enum class Type { Null, Bool, Int, Double, String, Array, Object };

    Type type = Type::Null;
    bool b = false;
    int64_t i = 0;
    double d = 0.0;
    std::string s;
    std::vector<Json> arr;
    std::vector<std::pair<std::string, Json>> obj;

    Json() = default;

    static Json null() { return Json(); }
    static Json boolean(bool v) {
        Json j;
        j.type = Type::Bool;
        j.b = v;
        return j;
    }
    static Json integer(int64_t v) {
        Json j;
        j.type = Type::Int;
        j.i = v;
        return j;
    }
    static Json number(double v) {
        Json j;
        if (std::isfinite(v)) {
            j.type = Type::Double;
            j.d = v;
        }
        return j;
    }
    static Json str(std::string v) {
        Json j;
        j.type = Type::String;
        j.s = std::move(v);
        return j;
    }
    static Json str(std::string_view v) { return str(std::string(v)); }
    static Json str(const char* v) { return str(std::string(v ? v : "")); }
    static Json array() {
        Json j;
        j.type = Type::Array;
        return j;
    }
    static Json object() {
        Json j;
        j.type = Type::Object;
        return j;
    }

    bool is_null() const { return type == Type::Null; }
    bool is_bool() const { return type == Type::Bool; }
    bool is_int() const { return type == Type::Int; }
    bool is_double() const { return type == Type::Double; }
    bool is_number() const { return type == Type::Int || type == Type::Double; }
    bool is_string() const { return type == Type::String; }
    bool is_array() const { return type == Type::Array; }
    bool is_object() const { return type == Type::Object; }

    double as_double(double def = 0.0) const {
        if (type == Type::Int) return double(i);
        if (type == Type::Double) return d;
        if (type == Type::Bool) return b ? 1.0 : 0.0;
        return def;
    }
    int64_t as_int(int64_t def = 0) const {
        if (type == Type::Int) return i;
        if (type == Type::Double) return static_cast<int64_t>(d);
        if (type == Type::Bool) return b ? 1 : 0;
        return def;
    }
    bool as_bool(bool def = false) const {
        if (type == Type::Bool) return b;
        if (type == Type::Int) return i != 0;
        if (type == Type::Double) return d != 0.0;
        return def;
    }
    const std::string& as_string() const { return s; }

    // Ordered object helpers.
    const Json* find(std::string_view key) const {
        if (type != Type::Object) return nullptr;
        for (const auto& kv : obj) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }
    Json* find(std::string_view key) {
        if (type != Type::Object) return nullptr;
        for (auto& kv : obj) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }
    bool has(std::string_view key) const { return find(key) != nullptr; }
    std::string get_string(std::string_view key, const std::string& def = "") const {
        const Json* j = find(key);
        return (j && j->is_string()) ? j->s : def;
    }
    int64_t get_int(std::string_view key, int64_t def = 0) const {
        const Json* j = find(key);
        return (j && j->is_number()) ? j->as_int(def) : def;
    }
    double get_double(std::string_view key, double def = 0.0) const {
        const Json* j = find(key);
        return (j && j->is_number()) ? j->as_double(def) : def;
    }
    bool get_bool(std::string_view key, bool def = false) const {
        const Json* j = find(key);
        return (j && j->is_bool()) ? j->b : def;
    }
    // Replaces the value in place (keeping the original key position) if the
    // key exists, otherwise appends. Matches Python dict assignment order.
    void set(std::string_view key, Json value) {
        if (type != Type::Object) {
            type = Type::Object;
            obj.clear();
        }
        // Small objects (requests/responses) keep exact duplicate-key
        // replacement semantics. Huge generated objects (tokenizer.json's
        // 248k-entry vocab) skip the O(n) scan so parsing stays linear.
        if (obj.size() <= 256) {
            for (auto& kv : obj) {
                if (kv.first == key) {
                    kv.second = std::move(value);
                    return;
                }
            }
        }
        obj.emplace_back(std::string(key), std::move(value));
    }
    void push_back(Json value) {
        if (type != Type::Array) {
            type = Type::Array;
            arr.clear();
        }
        arr.push_back(std::move(value));
    }
};

// ---------------------------------------------------------------------------
// UTF-8 / string escaping helpers
// ---------------------------------------------------------------------------
inline void utf8_append_codepoint(std::string& out, uint32_t cp) {
    if (cp <= 0x7F) {
        out.push_back(char(cp));
    } else if (cp <= 0x7FF) {
        out.push_back(char(0xC0 | (cp >> 6)));
        out.push_back(char(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back(char(0xE0 | (cp >> 12)));
        out.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(char(0x80 | (cp & 0x3F)));
    } else if (cp <= 0x10FFFF) {
        out.push_back(char(0xF0 | (cp >> 18)));
        out.push_back(char(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(char(0x80 | (cp & 0x3F)));
    } else {
        out.append("\xEF\xBF\xBD");
    }
}

inline std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", unsigned(c));
                    out += buf;
                } else {
                    out.push_back(char(c));
                }
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Parser
// ---------------------------------------------------------------------------
namespace detail {

struct JsonParser {
    std::string_view in;
    size_t pos = 0;
    std::string err;
    int depth = 0;

    void skip_ws() {
        while (pos < in.size()) {
            const char c = in[pos];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos;
            } else {
                break;
            }
        }
    }

    bool fail(const std::string& msg) {
        if (err.empty()) {
            err = msg + " at byte " + std::to_string(pos);
        }
        return false;
    }

    bool parse_value(Json& out) {
        skip_ws();
        if (pos >= in.size()) return fail("unexpected end of JSON");
        if (++depth > 64) return fail("JSON nesting too deep");
        const char c = in[pos];
        bool ok = false;
        if (c == '{') {
            ok = parse_object(out);
        } else if (c == '[') {
            ok = parse_array(out);
        } else if (c == '"') {
            Json sj;
            sj.type = Json::Type::String;
            ok = parse_string(sj.s);
            out = std::move(sj);
        } else if (c == 't') {
            ok = literal("true");
            if (ok) out = Json::boolean(true);
        } else if (c == 'f') {
            ok = literal("false");
            if (ok) out = Json::boolean(false);
        } else if (c == 'n') {
            ok = literal("null");
            if (ok) out = Json::null();
        } else if (c == '-' || (c >= '0' && c <= '9')) {
            ok = parse_number(out);
        } else {
            return fail("unexpected character in JSON value");
        }
        --depth;
        return ok;
    }

    bool literal(std::string_view lit) {
        if (in.substr(pos, lit.size()) != lit) return fail("invalid literal");
        pos += lit.size();
        return true;
    }

    static int hex_digit(char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    }

    bool parse_hex4(uint32_t& out) {
        if (pos + 4 > in.size()) return fail("truncated \\u escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const int d = hex_digit(in[pos + size_t(i)]);
            if (d < 0) return fail("invalid \\u escape");
            v = (v << 4) | uint32_t(d);
        }
        pos += 4;
        out = v;
        return true;
    }

    bool parse_string(std::string& out) {
        if (pos >= in.size() || in[pos] != '"') return fail("expected string");
        ++pos;
        out.clear();
        while (pos < in.size()) {
            const unsigned char c = static_cast<unsigned char>(in[pos++]);
            if (c == '"') return true;
            if (c == '\\') {
                if (pos >= in.size()) return fail("truncated escape");
                const char e = in[pos++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800 && cp <= 0xDBFF) {
                            if (pos + 2 > in.size() || in[pos] != '\\' || in[pos + 1] != 'u') {
                                return fail("unpaired high surrogate");
                            }
                            pos += 2;
                            uint32_t lo = 0;
                            if (!parse_hex4(lo)) return false;
                            if (lo < 0xDC00 || lo > 0xDFFF) return fail("invalid low surrogate");
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                            return fail("unpaired low surrogate");
                        }
                        utf8_append_codepoint(out, cp);
                        break;
                    }
                    default: return fail("invalid escape sequence");
                }
            } else if (c < 0x20) {
                return fail("unescaped control character in string");
            } else {
                out.push_back(char(c));
            }
        }
        return fail("unterminated string");
    }

    bool parse_number(Json& out) {
        const size_t start = pos;
        bool is_float = false;
        if (pos < in.size() && in[pos] == '-') ++pos;
        if (pos >= in.size() || in[pos] < '0' || in[pos] > '9') return fail("invalid number");
        if (in[pos] == '0') {
            ++pos;
        } else {
            while (pos < in.size() && in[pos] >= '0' && in[pos] <= '9') ++pos;
        }
        if (pos < in.size() && in[pos] == '.') {
            is_float = true;
            ++pos;
            if (pos >= in.size() || in[pos] < '0' || in[pos] > '9') return fail("invalid number fraction");
            while (pos < in.size() && in[pos] >= '0' && in[pos] <= '9') ++pos;
        }
        if (pos < in.size() && (in[pos] == 'e' || in[pos] == 'E')) {
            is_float = true;
            ++pos;
            if (pos < in.size() && (in[pos] == '+' || in[pos] == '-')) ++pos;
            if (pos >= in.size() || in[pos] < '0' || in[pos] > '9') return fail("invalid number exponent");
            while (pos < in.size() && in[pos] >= '0' && in[pos] <= '9') ++pos;
        }
        const std::string_view tok = in.substr(start, pos - start);
        if (!is_float) {
            int64_t iv = 0;
            const auto res = std::from_chars(tok.data(), tok.data() + tok.size(), iv);
            if (res.ec == std::errc() && res.ptr == tok.data() + tok.size()) {
                out = Json::integer(iv);
                return true;
            }
        }
        std::string tmp(tok);
        errno = 0;
        char* end = nullptr;
        const double dv = std::strtod(tmp.c_str(), &end);
        if (!end || *end != '\0' || !std::isfinite(dv)) return fail("invalid number value");
        out = Json::number(dv);
        return true;
    }

    bool parse_array(Json& out) {
        out = Json::array();
        ++pos;  // '['
        skip_ws();
        if (pos < in.size() && in[pos] == ']') {
            ++pos;
            return true;
        }
        while (true) {
            Json item;
            if (!parse_value(item)) return false;
            out.arr.push_back(std::move(item));
            skip_ws();
            if (pos >= in.size()) return fail("unterminated array");
            if (in[pos] == ',') {
                ++pos;
                continue;
            }
            if (in[pos] == ']') {
                ++pos;
                return true;
            }
            return fail("expected ',' or ']' in array");
        }
    }

    bool parse_object(Json& out) {
        out = Json::object();
        ++pos;  // '{'
        skip_ws();
        if (pos < in.size() && in[pos] == '}') {
            ++pos;
            return true;
        }
        while (true) {
            skip_ws();
            std::string key;
            if (!parse_string(key)) return false;
            skip_ws();
            if (pos >= in.size() || in[pos] != ':') return fail("expected ':' in object");
            ++pos;
            Json val;
            if (!parse_value(val)) return false;
            out.set(key, std::move(val));
            skip_ws();
            if (pos >= in.size()) return fail("unterminated object");
            if (in[pos] == ',') {
                ++pos;
                continue;
            }
            if (in[pos] == '}') {
                ++pos;
                return true;
            }
            return fail("expected ',' or '}' in object");
        }
    }
};

inline void dump_impl(const Json& v, bool python_style, std::string& out) {
    const char* comma = python_style ? ", " : ",";
    const char* colon = python_style ? ": " : ":";
    switch (v.type) {
        case Json::Type::Null: out += "null"; break;
        case Json::Type::Bool: out += v.b ? "true" : "false"; break;
        case Json::Type::Int: out += std::to_string(v.i); break;
        case Json::Type::Double: {
            if (!std::isfinite(v.d)) {
                out += "null";
                break;
            }
            char buf[64];
            const auto res = std::to_chars(buf, buf + sizeof(buf), v.d);
            std::string num;
            if (res.ec == std::errc()) {
                num.assign(buf, res.ptr);
            } else {
                std::snprintf(buf, sizeof(buf), "%.17g", v.d);
                num = buf;
            }
            // Python json.dumps(1.0) emits "1.0"; keep a decimal point.
            if (num.find('.') == std::string::npos && num.find('e') == std::string::npos &&
                num.find('E') == std::string::npos) {
                num += ".0";
            }
            out += num;
            break;
        }
        case Json::Type::String: {
            out.push_back('"');
            out += json_escape(v.s);
            out.push_back('"');
            break;
        }
        case Json::Type::Array: {
            out.push_back('[');
            for (size_t k = 0; k < v.arr.size(); ++k) {
                if (k) out += comma;
                dump_impl(v.arr[k], python_style, out);
            }
            out.push_back(']');
            break;
        }
        case Json::Type::Object: {
            out.push_back('{');
            for (size_t k = 0; k < v.obj.size(); ++k) {
                if (k) out += comma;
                out.push_back('"');
                out += json_escape(v.obj[k].first);
                out.push_back('"');
                out += colon;
                dump_impl(v.obj[k].second, python_style, out);
            }
            out.push_back('}');
            break;
        }
    }
}

}  // namespace detail

inline bool parse_json(std::string_view text, Json& out, std::string& err) {
    detail::JsonParser p;
    p.in = text;
    Json tmp;
    if (!p.parse_value(tmp)) {
        err = p.err.empty() ? "invalid JSON" : p.err;
        return false;
    }
    p.skip_ws();
    if (p.pos != text.size()) {
        err = "trailing characters after JSON at byte " + std::to_string(p.pos);
        return false;
    }
    out = std::move(tmp);
    err.clear();
    return true;
}

inline std::string dump_json(const Json& v) {
    std::string out;
    out.reserve(256);
    detail::dump_impl(v, false, out);
    return out;
}

inline std::string dump_python_json(const Json& v) {
    std::string out;
    out.reserve(256);
    detail::dump_impl(v, true, out);
    return out;
}

}  // namespace q4::server
