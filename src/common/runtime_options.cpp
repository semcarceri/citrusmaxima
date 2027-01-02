#include "common/runtime_options.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <limits>
#include <string>
#include <utility>

namespace q4 {
namespace {

std::string lower_ascii(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    for (unsigned char c : text) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

bool ends_with(std::string_view text, std::string_view suffix) {
    return text.size() >= suffix.size() &&
           text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string_view trim_view(std::string_view text) {
    size_t begin = 0;
    while (begin < text.size() &&
           std::isspace(static_cast<unsigned char>(text[begin]))) {
        ++begin;
    }
    size_t end = text.size();
    while (end > begin &&
           std::isspace(static_cast<unsigned char>(text[end - 1]))) {
        --end;
    }
    return text.substr(begin, end - begin);
}

bool has_control_chars(std::string_view text) {
    for (unsigned char c : text) {
        if (c < 0x20 || c == 0x7f) return true;
    }
    return false;
}

bool has_whitespace_chars(std::string_view text) {
    for (unsigned char c : text) {
        if (std::isspace(c)) return true;
    }
    return false;
}

bool has_any_whitespace_or_control(std::string_view text) {
    return has_control_chars(text) || has_whitespace_chars(text);
}

bool parse_bool_token(std::string_view raw, bool& out) {
    const std::string token = lower_ascii(trim_view(raw));
    if (token == "1" || token == "true" || token == "yes" || token == "on") {
        out = true;
        return true;
    }
    if (token == "0" || token == "false" || token == "no" || token == "off") {
        out = false;
        return true;
    }
    return false;
}

std::string format_double(double value) {
    char buf[64];
    auto res = std::to_chars(buf, buf + sizeof(buf), value);
    if (res.ec == std::errc()) {
        return std::string(buf, res.ptr);
    }
    std::snprintf(buf, sizeof(buf), "%.17g", value);
    return std::string(buf);
}

std::string format_default_value(const OptionSpec& spec, bool redact) {
    const bool secret = redact || spec.secret || OptionRegistry::looks_secret_name(spec.name) ||
                        OptionRegistry::looks_secret_name(spec.env_var);
    for (const auto& alias : spec.env_aliases) {
        if (OptionRegistry::looks_secret_name(alias)) {
            return "\"<redacted>\"";
        }
    }
    if (secret) {
        if (const auto* s = std::get_if<std::string>(&spec.default_value)) {
            if (s->empty()) return "\"\"";
        }
        return "\"<redacted>\"";
    }
    if (const auto* b = std::get_if<bool>(&spec.default_value)) {
        return *b ? "true" : "false";
    }
    if (const auto* i = std::get_if<int64_t>(&spec.default_value)) {
        return std::to_string(*i);
    }
    if (const auto* d = std::get_if<double>(&spec.default_value)) {
        return format_double(*d);
    }
    if (const auto* s = std::get_if<std::string>(&spec.default_value)) {
        std::string out = "\"";
        for (unsigned char c : *s) {
            switch (c) {
                case '"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20 || c == 0x7f) {
                        char esc[8];
                        std::snprintf(esc, sizeof(esc), "\\u%04x", c);
                        out += esc;
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
                    break;
            }
        }
        out += "\"";
        return out;
    }
    return "null";
}

std::string json_escape(std::string_view text) {
    std::string out;
    out.reserve(text.size() + 2);
    for (unsigned char c : text) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20 || c == 0x7f) {
                    char esc[8];
                    std::snprintf(esc, sizeof(esc), "\\u%04x", c);
                    out += esc;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

bool validate_value(const OptionSpec& spec, const OptionValue& value, std::string& err) {
    switch (spec.type) {
        case OptionType::Bool: {
            if (!std::holds_alternative<bool>(value)) {
                err = "option '" + spec.name + "' expects bool";
                return false;
            }
            return true;
        }
        case OptionType::Int: {
            const auto* iv = std::get_if<int64_t>(&value);
            if (!iv) {
                err = "option '" + spec.name + "' expects int";
                return false;
            }
            if ((spec.min_int && *iv < *spec.min_int) ||
                (spec.max_int && *iv > *spec.max_int)) {
                err = "value " + std::to_string(*iv) + " for option '" + spec.name +
                      "' out of range ";
                if (spec.min_int && spec.max_int) {
                    err += "[" + std::to_string(*spec.min_int) + ", " +
                           std::to_string(*spec.max_int) + "]";
                } else if (spec.min_int) {
                    err += ">= " + std::to_string(*spec.min_int);
                } else {
                    err += "<= " + std::to_string(*spec.max_int);
                }
                return false;
            }
            return true;
        }
        case OptionType::Double: {
            const auto* dv = std::get_if<double>(&value);
            if (!dv) {
                err = "option '" + spec.name + "' expects double";
                return false;
            }
            if (!std::isfinite(*dv)) {
                err = "non-finite double value for option '" + spec.name + "'";
                return false;
            }
            if ((spec.min_double && *dv < *spec.min_double) ||
                (spec.max_double && *dv > *spec.max_double)) {
                err = "value " + format_double(*dv) + " for option '" + spec.name +
                      "' out of range ";
                if (spec.min_double && spec.max_double) {
                    err += "[" + format_double(*spec.min_double) + ", " +
                           format_double(*spec.max_double) + "]";
                } else if (spec.min_double) {
                    err += ">= " + format_double(*spec.min_double);
                } else {
                    err += "<= " + format_double(*spec.max_double);
                }
                return false;
            }
            return true;
        }
        case OptionType::String: {
            const auto* sv = std::get_if<std::string>(&value);
            if (!sv) {
                err = "option '" + spec.name + "' expects string";
                return false;
            }
            if (has_control_chars(*sv)) {
                err = "string value for option '" + spec.name +
                      "' contains control characters";
                return false;
            }
            if (!spec.allow_empty && sv->empty()) {
                err = "option '" + spec.name + "' must not be empty";
                return false;
            }
            if (spec.no_whitespace && has_whitespace_chars(*sv)) {
                err = "string value for option '" + spec.name +
                      "' must not contain whitespace";
                return false;
            }
            if (!spec.choices.empty()) {
                bool found = false;
                for (const auto& choice : spec.choices) {
                    if (*sv == choice) {
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    err = "invalid value '" + *sv + "' for option '" + spec.name +
                          "' (expected one of: ";
                    for (size_t i = 0; i < spec.choices.size(); ++i) {
                        if (i) err += ", ";
                        err += spec.choices[i];
                    }
                    err += ")";
                    return false;
                }
            }
            return true;
        }
    }
    err = "option '" + spec.name + "' has unknown type";
    return false;
}

bool parse_int_token(std::string_view raw, int64_t& out, std::string& reason) {
    const std::string_view trimmed = trim_view(raw);
    if (trimmed.empty()) {
        reason = "empty integer value";
        return false;
    }
    std::string_view digits = trimmed;
    if (digits.front() == '+') {
        digits.remove_prefix(1);
        if (digits.empty()) {
            reason = "invalid integer value";
            return false;
        }
    }
    if (trimmed.front() == '+' && !digits.empty() && digits.front() == '-') {
        reason = "invalid integer value";
        return false;
    }
    size_t idx = 0;
    if (digits.front() == '-') {
        idx = 1;
        if (digits.size() == 1) {
            reason = "invalid integer value";
            return false;
        }
    }
    for (size_t i = idx; i < digits.size(); ++i) {
        if (!std::isdigit(static_cast<unsigned char>(digits[i]))) {
            reason = "invalid integer value";
            return false;
        }
    }
    int64_t value = 0;
    const char* begin = trimmed.data();
    const char* end = trimmed.data() + trimmed.size();
    if (!digits.empty() && trimmed.front() == '+') {
        ++begin;  // std::from_chars does not accept a leading '+' sign
    }
    auto res = std::from_chars(begin, end, value, 10);
    if (res.ec == std::errc::result_out_of_range) {
        reason = "integer value out of 64-bit range";
        return false;
    }
    if (res.ec != std::errc() || res.ptr != end) {
        reason = "invalid integer value";
        return false;
    }
    out = value;
    return true;
}

}  // namespace

bool OptionRegistry::looks_secret_name(std::string_view text) {
    if (text.empty()) return false;
    const std::string lower = lower_ascii(text);
    auto matches_secret = [](const std::string& key) {
        return key == "api_key" || ends_with(key, "_api_key") || key == "secret" ||
               ends_with(key, "_secret") || key == "password" ||
               ends_with(key, "_password") || key == "token" ||
               ends_with(key, "_token") || key == "private_key" ||
               ends_with(key, "_private_key");
    };
    return matches_secret(lower);
}

bool OptionRegistry::add_option(OptionSpec spec, std::string* err) {
    auto fail = [&](const std::string& message) {
        if (err) *err = message;
        return false;
    };

    if (spec.name.empty()) return fail("option name must not be empty");
    if (has_any_whitespace_or_control(spec.name)) {
        return fail("option name '" + spec.name + "' must not contain whitespace or control characters");
    }
    if (spec.env_var.empty()) {
        return fail("option '" + spec.name + "' must declare a non-empty env_var");
    }
    if (has_any_whitespace_or_control(spec.env_var)) {
        return fail("option '" + spec.name + "' env_var must not contain whitespace or control characters");
    }
    auto validate_flag = [&](const std::string& flag, const char* label) -> bool {
        if (flag.empty()) return true;
        if (flag.size() <= 2 || flag[0] != '-' || flag[1] != '-') {
            return fail(label + std::string(" '") + flag + "' for option '" + spec.name +
                        "' must start with '--'");
        }
        if (has_any_whitespace_or_control(flag)) {
            return fail(label + std::string(" '") + flag + "' for option '" + spec.name +
                        "' must not contain whitespace or control characters");
        }
        return true;
    };
    if (!validate_flag(spec.cli_flag, "cli_flag")) return false;
    for (const auto& alias : spec.cli_aliases) {
        if (!validate_flag(alias, "cli_alias")) return false;
    }
    if (has_whitespace_chars(spec.env_var)) {
        return fail("option '" + spec.name + "' env_var must not contain whitespace");
    }
    for (const auto& alias : spec.env_aliases) {
        if (alias.empty() || has_whitespace_chars(alias)) {
            return fail("option '" + spec.name + "' has invalid env alias");
        }
    }
    if (spec.min_int && spec.max_int && *spec.min_int > *spec.max_int) {
        return fail("option '" + spec.name + "' has min_int > max_int");
    }
    if (spec.min_double && spec.max_double && *spec.min_double > *spec.max_double) {
        return fail("option '" + spec.name + "' has min_double > max_double");
    }
    for (const auto& existing : specs_) {
        if (existing.name == spec.name) {
            return fail("duplicate option name '" + spec.name + "'");
        }
        auto check_env = [&](const std::string& candidate) {
            return existing.env_var == candidate ||
                   std::find(existing.env_aliases.begin(), existing.env_aliases.end(), candidate) !=
                       existing.env_aliases.end();
        };
        auto check_cli = [&](const std::string& candidate) {
            return (!existing.cli_flag.empty() && existing.cli_flag == candidate) ||
                   std::find(existing.cli_aliases.begin(), existing.cli_aliases.end(), candidate) !=
                       existing.cli_aliases.end();
        };
        if (check_env(spec.env_var)) {
            return fail("duplicate env var '" + spec.env_var + "' for option '" + spec.name + "'");
        }
        if (!spec.cli_flag.empty() && check_cli(spec.cli_flag)) {
            return fail("duplicate CLI flag '" + spec.cli_flag + "' for option '" + spec.name + "'");
        }
        for (const auto& env : spec.env_aliases) {
            if (check_env(env)) {
                return fail("duplicate env alias '" + env + "' for option '" + spec.name + "'");
            }
        }
        for (const auto& flag : spec.cli_aliases) {
            if (!flag.empty() && check_cli(flag)) {
                return fail("duplicate CLI alias '" + flag + "' for option '" + spec.name + "'");
            }
        }
    }
    // Also reject duplicates inside this spec's own aliases.
    for (size_t i = 0; i < spec.env_aliases.size(); ++i) {
        if (spec.env_aliases[i] == spec.env_var) {
            return fail("option '" + spec.name + "' repeats its primary env_var as an alias");
        }
        for (size_t j = i + 1; j < spec.env_aliases.size(); ++j) {
            if (spec.env_aliases[i] == spec.env_aliases[j]) {
                return fail("option '" + spec.name + "' has duplicate env alias '" +
                            spec.env_aliases[i] + "'");
            }
        }
    }
    if (!spec.cli_flag.empty()) {
        for (size_t i = 0; i < spec.cli_aliases.size(); ++i) {
            if (spec.cli_aliases[i] == spec.cli_flag) {
                return fail("option '" + spec.name + "' repeats its primary cli_flag as an alias");
            }
            for (size_t j = i + 1; j < spec.cli_aliases.size(); ++j) {
                if (spec.cli_aliases[i] == spec.cli_aliases[j]) {
                    return fail("option '" + spec.name + "' has duplicate CLI alias '" +
                                spec.cli_aliases[i] + "'");
                }
            }
        }
    }
    // Validate default value against declared type and constraints.
    std::string verr;
    if (!validate_value(spec, spec.default_value, verr)) {
        return fail("invalid default for option '" + spec.name + "': " + verr);
    }

    Entry entry;
    entry.spec = spec;
    entry.value = spec.default_value;
    entry.source = OptionSource::Default;
    entry.source_detail = "default";
    specs_.push_back(std::move(spec));
    entries_.push_back(std::move(entry));
    return true;
}

bool OptionRegistry::has_option(std::string_view name) const {
    return find_option(name) != nullptr;
}

const OptionSpec* OptionRegistry::find_option(std::string_view name) const {
    for (const auto& spec : specs_) {
        if (spec.name == name) return &spec;
    }
    return nullptr;
}

const OptionRegistry::Entry* OptionRegistry::find_entry(std::string_view name) const {
    for (const auto& entry : entries_) {
        if (entry.spec.name == name) return &entry;
    }
    return nullptr;
}

OptionRegistry::Entry* OptionRegistry::find_entry(std::string_view name) {
    for (auto& entry : entries_) {
        if (entry.spec.name == name) return &entry;
    }
    return nullptr;
}

bool OptionRegistry::parse_value(const OptionSpec& spec, std::string_view raw, OptionValue& out,
                                 std::string& err) {
    OptionValue parsed;
    switch (spec.type) {
        case OptionType::Bool: {
            bool value = false;
            if (!parse_bool_token(raw, value)) {
                err = "invalid bool value '" + std::string(raw) + "' for option '" + spec.name +
                      "' (expected true/false/1/0/yes/no/on/off)";
                return false;
            }
            parsed = value;
            break;
        }
        case OptionType::Int: {
            int64_t value = 0;
            std::string reason;
            if (!parse_int_token(raw, value, reason)) {
                err = reason + " '" + std::string(raw) + "' for option '" + spec.name + "'";
                return false;
            }
            parsed = value;
            break;
        }
        case OptionType::Double: {
            const std::string_view trimmed = trim_view(raw);
            if (trimmed.empty()) {
                err = "empty double value for option '" + spec.name + "'";
                return false;
            }
            std::string copy(trimmed);
            char* end_ptr = nullptr;
            errno = 0;
            const double value = std::strtod(copy.c_str(), &end_ptr);
            if (end_ptr != copy.c_str() + copy.size()) {
                err = "invalid double value '" + std::string(raw) + "' for option '" +
                      spec.name + "'";
                return false;
            }
            if (!std::isfinite(value)) {
                err = "non-finite double value '" + std::string(raw) + "' for option '" +
                      spec.name + "'";
                return false;
            }
            parsed = value;
            break;
        }
        case OptionType::String: {
            parsed = std::string(raw);
            break;
        }
    }
    if (!validate_value(spec, parsed, err)) {
        return false;
    }
    out = std::move(parsed);
    return true;
}

bool OptionRegistry::parse_env(const EnvLookup& lookup, std::string& err) {
    const std::vector<Entry> backup = entries_;
    auto fail = [&](const std::string& env_name, const std::string& msg) {
        entries_ = backup;
        err = "environment variable " + env_name + ": " + msg;
        return false;
    };

    for (auto& entry : entries_) {
        std::string found_env;
        std::optional<std::string> raw;
        const OptionSpec& spec = entry.spec;
        if (auto v = lookup(spec.env_var)) {
            found_env = spec.env_var;
            raw = std::move(v);
        } else {
            for (const auto& alias : spec.env_aliases) {
                if (auto v = lookup(alias)) {
                    found_env = alias;
                    raw = std::move(v);
                    break;
                }
            }
        }
        if (!raw) continue;
        OptionValue parsed;
        std::string perr;
        if (!parse_value(spec, *raw, parsed, perr)) {
            return fail(found_env, perr);
        }
        entry.value = std::move(parsed);
        entry.source = OptionSource::Env;
        entry.source_detail = found_env;
    }
    return true;
}

bool OptionRegistry::parse_env(std::string& err) {
    return parse_env(
        [](std::string_view name) -> std::optional<std::string> {
            std::string key(name);
            const char* value = std::getenv(key.c_str());
            if (!value) return std::nullopt;
            return std::string(value);
        },
        err);
}

bool OptionRegistry::parse_cli_override(const std::vector<std::string>& args, std::string& err,
                                        bool ignore_unknown) {
    const std::vector<Entry> backup = entries_;
    std::vector<bool> seen_cli(entries_.size(), false);
    auto fail = [&](const std::string& msg) {
        entries_ = backup;
        err = msg;
        return false;
    };

    auto find_cli_index = [&](const std::string& flag, bool& negated) -> int {
        negated = false;
        for (size_t i = 0; i < entries_.size(); ++i) {
            const OptionSpec& spec = entries_[i].spec;
            if ((!spec.cli_flag.empty() && spec.cli_flag == flag) ||
                std::find(spec.cli_aliases.begin(), spec.cli_aliases.end(), flag) !=
                    spec.cli_aliases.end()) {
                return static_cast<int>(i);
            }
        }
        // Support --no-<bool-flag> for any registered bool flag/alias.
        if (flag.size() > 5 && flag.rfind("--no-", 0) == 0) {
            const std::string positive = "--" + flag.substr(5);
            for (size_t i = 0; i < entries_.size(); ++i) {
                const OptionSpec& spec = entries_[i].spec;
                if (spec.type != OptionType::Bool) continue;
                if ((!spec.cli_flag.empty() && spec.cli_flag == positive) ||
                    std::find(spec.cli_aliases.begin(), spec.cli_aliases.end(), positive) !=
                        spec.cli_aliases.end()) {
                    negated = true;
                    return static_cast<int>(i);
                }
            }
        }
        return -1;
    };

    for (size_t i = 0; i < args.size(); ++i) {
        const std::string& arg = args[i];
        if (arg.empty()) {
            if (ignore_unknown) continue;
            return fail("unexpected empty CLI argument");
        }
        if (arg.rfind("--", 0) != 0) {
            if (ignore_unknown) continue;
            return fail("unexpected positional CLI argument '" + arg + "'");
        }
        std::string flag = arg;
        std::optional<std::string> inline_value;
        const size_t eq = arg.find('=');
        if (eq != std::string::npos) {
            flag = arg.substr(0, eq);
            inline_value = arg.substr(eq + 1);
        }
        bool negated = false;
        const int idx = find_cli_index(flag, negated);
        if (idx < 0) {
            if (ignore_unknown) continue;
            return fail("unknown CLI option '" + flag + "'");
        }
        Entry& entry = entries_[static_cast<size_t>(idx)];
        const OptionSpec& spec = entry.spec;
        OptionValue parsed;
        std::string perr;

        if (negated) {
            if (inline_value) {
                return fail("CLI option '" + flag + "' does not accept a value");
            }
            parsed = false;
        } else if (spec.type == OptionType::Bool) {
            if (inline_value) {
                if (!parse_value(spec, *inline_value, parsed, perr)) {
                    return fail("CLI option '" + flag + "': " + perr);
                }
            } else {
                bool bool_value = true;
                bool consumed = false;
                if (i + 1 < args.size() && parse_bool_token(args[i + 1], bool_value)) {
                    ++i;
                    consumed = true;
                }
                if (consumed) {
                    if (!parse_value(spec, args[i], parsed, perr)) {
                        return fail("CLI option '" + flag + "': " + perr);
                    }
                } else {
                    parsed = bool_value;
                }
            }
        } else {
            std::string raw;
            if (inline_value) {
                raw = *inline_value;
            } else {
                if (i + 1 >= args.size()) {
                    return fail("CLI option '" + flag + "' requires a value");
                }
                raw = args[++i];
            }
            if (!parse_value(spec, raw, parsed, perr)) {
                return fail("CLI option '" + flag + "': " + perr);
            }
        }

        if (spec.repeatable && spec.type == OptionType::String && seen_cli[static_cast<size_t>(idx)]) {
            const auto* current = std::get_if<std::string>(&entry.value);
            const auto* incoming = std::get_if<std::string>(&parsed);
            if (current && incoming) {
                std::string combined = *current;
                if (!combined.empty() && !incoming->empty()) combined.push_back(',');
                combined += *incoming;
                parsed = std::move(combined);
            }
        }
        entry.value = std::move(parsed);
        entry.source = OptionSource::Cli;
        entry.source_detail = flag;
        seen_cli[static_cast<size_t>(idx)] = true;
    }
    return true;
}

bool OptionRegistry::parse_cli_override(int argc, const char* const* argv, std::string& err,
                                        bool ignore_unknown) {
    std::vector<std::string> args;
    if (argc > 1) {
        args.reserve(static_cast<size_t>(argc - 1));
        for (int i = 1; i < argc; ++i) {
            if (argv[i]) args.emplace_back(argv[i]);
        }
    }
    return parse_cli_override(args, err, ignore_unknown);
}

void OptionRegistry::reset() {
    for (auto& entry : entries_) {
        entry.value = entry.spec.default_value;
        entry.source = OptionSource::Default;
        entry.source_detail = "default";
    }
}

const OptionValue* OptionRegistry::value_ptr(std::string_view name) const {
    const Entry* entry = find_entry(name);
    return entry ? &entry->value : nullptr;
}

OptionSource OptionRegistry::source(std::string_view name) const {
    const Entry* entry = find_entry(name);
    return entry ? entry->source : OptionSource::Default;
}

std::string OptionRegistry::source_detail(std::string_view name) const {
    const Entry* entry = find_entry(name);
    return entry ? entry->source_detail : std::string();
}

bool OptionRegistry::is_secret(std::string_view name) const {
    const Entry* entry = find_entry(name);
    if (!entry) return false;
    const OptionSpec& spec = entry->spec;
    if (spec.secret) return true;
    if (looks_secret_name(spec.name) || looks_secret_name(spec.env_var)) return true;
    for (const auto& alias : spec.env_aliases) {
        if (looks_secret_name(alias)) return true;
    }
    return false;
}

bool OptionRegistry::get_bool(std::string_view name, bool fallback) const {
    if (const auto* p = value_ptr(name)) {
        if (const auto* v = std::get_if<bool>(p)) return *v;
    }
    return fallback;
}

int64_t OptionRegistry::get_int(std::string_view name, int64_t fallback) const {
    if (const auto* p = value_ptr(name)) {
        if (const auto* v = std::get_if<int64_t>(p)) return *v;
    }
    return fallback;
}

double OptionRegistry::get_double(std::string_view name, double fallback) const {
    if (const auto* p = value_ptr(name)) {
        if (const auto* v = std::get_if<double>(p)) return *v;
    }
    return fallback;
}

std::string OptionRegistry::get_string(std::string_view name, std::string fallback) const {
    if (const auto* p = value_ptr(name)) {
        if (const auto* v = std::get_if<std::string>(p)) return *v;
    }
    return fallback;
}

std::string OptionRegistry::resolved_json() const {
    std::string out = "{";
    bool first = true;
    for (const auto& entry : entries_) {
        if (!first) out.push_back(',');
        first = false;
        out.push_back('"');
        out += json_escape(entry.spec.name);
        out += "\":";
        const bool secret = is_secret(entry.spec.name);
        if (secret) {
            const auto* s = std::get_if<std::string>(&entry.value);
            if (s && s->empty()) {
                out += "\"\"";
            } else {
                out += "\"<redacted>\"";
            }
        } else if (const auto* b = std::get_if<bool>(&entry.value)) {
            out += *b ? "true" : "false";
        } else if (const auto* iv = std::get_if<int64_t>(&entry.value)) {
            out += std::to_string(*iv);
        } else if (const auto* dv = std::get_if<double>(&entry.value)) {
            out += format_double(*dv);
        } else if (const auto* sv = std::get_if<std::string>(&entry.value)) {
            out.push_back('"');
            out += json_escape(*sv);
            out.push_back('"');
        } else {
            out += "null";
        }
    }
    out.push_back('}');
    return out;
}

std::string OptionRegistry::resolved_hash() const {
    uint64_t hash = 14695981039346656037ull;
    auto feed = [&](std::string_view text) {
        for (unsigned char c : text) {
            hash ^= static_cast<uint64_t>(c);
            hash *= 1099511628211ull;
        }
    };
    for (const auto& entry : entries_) {
        feed("name=");
        feed(entry.spec.name);
        feed("\ntype=");
        feed(option_type_name(entry.spec.type));
        feed("\nvalue=");
        if (const auto* b = std::get_if<bool>(&entry.value)) {
            feed(*b ? "1" : "0");
        } else if (const auto* iv = std::get_if<int64_t>(&entry.value)) {
            feed(std::to_string(*iv));
        } else if (const auto* dv = std::get_if<double>(&entry.value)) {
            feed(format_double(*dv));
        } else if (const auto* sv = std::get_if<std::string>(&entry.value)) {
            feed(std::to_string(sv->size()));
            feed(":");
            feed(*sv);
        }
        feed("\n");
    }
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(hash));
    return std::string(buf);
}

std::string OptionRegistry::format_help() const {
    std::string out = "CitrusMaxima runtime options:\n";
    for (const auto& entry : entries_) {
        const OptionSpec& spec = entry.spec;
        out += "  ";
        if (!spec.cli_flag.empty()) {
            out += spec.cli_flag;
            if (spec.type != OptionType::Bool) out += " <value>";
        } else {
            out += "(env-only)";
        }
        if (!spec.cli_aliases.empty()) {
            out += " (aliases:";
            for (const auto& alias : spec.cli_aliases) {
                out += " ";
                out += alias;
            }
            out += ")";
        }
        out += " [";
        out += option_type_name(spec.type);
        out += ", scope=";
        out += option_scope_name(spec.scope);
        out += ", stability=";
        out += stability_name(spec.stability);
        out += ", default=";
        out += format_default_value(spec, false);
        out += ", env=";
        out += spec.env_var;
        if (!spec.env_aliases.empty()) {
            out += " (aliases:";
            for (const auto& alias : spec.env_aliases) {
                out += " ";
                out += alias;
            }
            out += ")";
        }
        out += "]\n";
        if (!spec.description.empty()) {
            out += "      ";
            out += spec.description;
            out += "\n";
        }
    }
    return out;
}

void register_core_server_options(OptionRegistry& registry) {
    auto add = [&](OptionSpec spec) {
        std::string err;
        (void)registry.add_option(std::move(spec), &err);
    };

    {
        OptionSpec spec;
        spec.name = "host";
        spec.env_var = "CITRUS_HOST";
        spec.env_aliases = {"Q4_HOST", "M5_HOST", "MG_HOST"};
        spec.cli_flag = "--host";
        spec.type = OptionType::String;
        spec.default_value = std::string("127.0.0.1");
        spec.scope = OptionScope::Common;
        spec.stability = Stability::User;
        spec.allow_empty = false;
        spec.no_whitespace = true;
        spec.description =
            "Server listen address (default loopback 127.0.0.1; use 0.0.0.0 for LAN)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "port";
        spec.env_var = "CITRUS_PORT";
        spec.env_aliases = {"Q4_PORT", "M5_PORT", "MG_PORT"};
        spec.cli_flag = "--port";
        spec.type = OptionType::Int;
        spec.default_value = int64_t{8088};
        spec.scope = OptionScope::Common;
        spec.stability = Stability::User;
        spec.min_int = 0;
        spec.max_int = 65535;
        spec.description = "Server listen port (0 selects an ephemeral port)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "api_key";
        spec.env_var = "CITRUS_API_KEY";
        spec.env_aliases = {"Q4_API_KEY", "M5_API_KEY", "MG_API_KEY"};
        spec.cli_flag = "--api-key";
        spec.type = OptionType::String;
        spec.default_value = std::string("");
        spec.scope = OptionScope::Common;
        spec.stability = Stability::User;
        spec.secret = true;
        spec.allow_empty = true;
        spec.description =
            "Bearer token for /v1/* and /stats; empty disables auth (keep loopback-only)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "image_root";
        spec.env_var = "CITRUS_IMAGE_ROOT";
        spec.env_aliases = {"Q4_IMAGE_ROOT", "M5_IMAGE_ROOT", "MG_IMAGE_ROOT"};
        spec.cli_flag = "--image-root";
        spec.type = OptionType::String;
        spec.default_value = std::string("");
        spec.scope = OptionScope::Common;
        spec.stability = Stability::User;
        spec.allow_empty = true;
        spec.description =
            "Allow local image paths strictly inside this directory; empty disables local paths";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "cors_origin";
        spec.env_var = "CITRUS_CORS_ORIGIN";
        spec.cli_flag = "--cors-origin";
        spec.type = OptionType::String;
        spec.default_value = std::string("");
        spec.scope = OptionScope::Common;
        spec.stability = Stability::User;
        spec.allow_empty = true;
        spec.no_whitespace = true;
        spec.description = "Opt-in CORS origin (or '*' wildcard); empty emits no CORS headers";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "allow_host";
        spec.env_var = "CITRUS_ALLOW_HOST";
        spec.env_aliases = {"Q4_ALLOW_HOST", "M5_ALLOW_HOST", "MG_ALLOW_HOST"};
        spec.cli_flag = "--allow-host";
        spec.type = OptionType::String;
        spec.default_value = std::string("");
        spec.scope = OptionScope::Common;
        spec.stability = Stability::User;
        spec.allow_empty = true;
        spec.no_whitespace = true;
        spec.repeatable = true;
        spec.description =
            "Extra allowed HTTP Host header value (repeatable; comma-separated in env)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "vram_cap_mib";
        spec.env_var = "CITRUS_VRAM_CAP_MIB";
        spec.env_aliases = {"Q4_VRAM_CAP_MIB", "M5_VRAM_CAP_MIB", "MG_VRAM_CAP_MIB"};
        spec.cli_flag = "--vram-cap-mib";
        spec.type = OptionType::Int;
        spec.default_value = int64_t{0};
        spec.scope = OptionScope::Common;
        spec.stability = Stability::Tuning;
        spec.min_int = 0;
        spec.max_int = 1048576;
        spec.description =
            "Committed VRAM cap in MiB (0 = disabled; reserves a committed device pad)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "vram_budget_mib";
        spec.env_var = "CITRUS_VRAM_BUDGET_MIB";
        spec.env_aliases = {"Q4_VRAM_BUDGET_MIB", "M5_VRAM_BUDGET_MIB", "MG_VRAM_BUDGET_MIB"};
        spec.cli_flag = "--vram-budget-mib";
        spec.type = OptionType::Int;
        spec.default_value = int64_t{0};
        spec.scope = OptionScope::Common;
        spec.stability = Stability::Tuning;
        spec.min_int = 0;
        spec.max_int = 1048576;
        spec.description = "Planning VRAM budget in MiB (0 = automatic hardware-aware budget)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "max_ctx";
        spec.env_var = "CITRUS_MAX_CTX";
        spec.env_aliases = {"Q4_MAX_CTX", "M5_MAX_CTX", "MG_MAX_CTX", "CITRUS_MAX_SEQ_LEN"};
        spec.cli_flag = "--max-ctx";
        spec.cli_aliases = {"--max-seq-len"};
        spec.type = OptionType::Int;
        spec.default_value = int64_t{0};
        spec.scope = OptionScope::Common;
        spec.stability = Stability::User;
        spec.min_int = 0;
        spec.max_int = 16777216;
        spec.description =
            "Maximum context tokens (0 = family/model default; alias --max-seq-len)";
        add(std::move(spec));
    }
    // ---- Phase 2A migrated host-layer options (Qwen4 server/vision, GGUF) ----
    {
        OptionSpec spec;
        spec.name = "model_dir";
        spec.env_var = "Q4_MODEL_DIR";
        spec.cli_flag = "--model";
        spec.type = OptionType::String;
        spec.default_value = std::string("models/qwen4-exl3-4.17bpw");
        spec.scope = OptionScope::Qwen4;
        spec.stability = Stability::User;
        spec.allow_empty = false;
        spec.description = "Qwen4 model directory (GGUF/EXL3 checkpoint)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "tokenizer_path";
        spec.env_var = "Q4_TIKTOKEN_MODEL";
        spec.env_aliases = {"Q4_TOKENIZER"};
        spec.cli_flag = "--tokenizer";
        spec.type = OptionType::String;
        spec.default_value = std::string("");
        spec.scope = OptionScope::Qwen4;
        spec.stability = Stability::User;
        spec.allow_empty = true;
        spec.description =
            "Qwen4 tokenizer path: tiktoken.model, tokenizer.json, or model directory";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "ple_ngram_prefetch";
        spec.env_var = "Q4_PLE_PREFETCH";
        spec.type = OptionType::String;
        spec.default_value = std::string("read");
        spec.scope = OptionScope::Qwen4;
        spec.stability = Stability::Tuning;
        spec.choices = {"off", "random", "willneed", "read"};
        spec.description =
            "GGUF PLE n-gram shard prefetch policy: off|random|willneed|read";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "vision_dbg";
        spec.env_var = "Q4_VISION_DBG";
        spec.type = OptionType::Bool;
        spec.default_value = false;
        spec.scope = OptionScope::Qwen4;
        spec.stability = Stability::Debug;
        spec.description = "Qwen4 vision encoder debug dumps";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "vision_tc";
        spec.env_var = "Q4_VISION_TC";
        spec.type = OptionType::Bool;
        spec.default_value = true;
        spec.scope = OptionScope::Qwen4;
        spec.stability = Stability::Tuning;
        spec.description = "Qwen4 vision Tensor Core GEMM path (true=on, false=fallback)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "vision_wtc_old";
        spec.env_var = "Q4_VISION_WTC_OLD";
        spec.type = OptionType::Bool;
        spec.default_value = false;
        spec.scope = OptionScope::Qwen4;
        spec.stability = Stability::Tuning;
        spec.description = "Qwen4 vision encoder selects the legacy weight-TC kernel path";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "vision_prof";
        spec.env_var = "Q4_VISION_PROF";
        spec.type = OptionType::Bool;
        spec.default_value = false;
        spec.scope = OptionScope::Qwen4;
        spec.stability = Stability::Debug;
        spec.description = "Qwen4 vision encoder stage/profiling timings";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "vision_dump_out";
        spec.env_var = "Q4_VISION_DUMP_OUT";
        spec.type = OptionType::String;
        spec.default_value = std::string("");
        spec.scope = OptionScope::Qwen4;
        spec.stability = Stability::Debug;
        spec.allow_empty = true;
        spec.description = "Optional Qwen4 vision embedding dump output path";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "m5_gguf_anon_huge";
        spec.env_var = "M5_GGUF_ANON_HUGE";
        spec.type = OptionType::Bool;
        spec.default_value = false;
        spec.scope = OptionScope::M5;
        spec.stability = Stability::Tuning;
        spec.description =
            "Mistral 5 GGUF shards >=64 MiB use anonymous 2 MiB THP copy instead of file mmap";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "m5_hugepage";
        spec.env_var = "M5_HUGEPAGE";
        spec.type = OptionType::Bool;
        spec.default_value = true;
        spec.scope = OptionScope::M5;
        spec.stability = Stability::Tuning;
        spec.description = "Mistral 5 request MADV_HUGEPAGE on file-backed GGUF mmap shards";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "m5_sidecar_anon_huge";
        spec.env_var = "M5_SIDECAR_ANON_HUGE";
        spec.type = OptionType::Bool;
        spec.default_value = false;
        spec.scope = OptionScope::M5;
        spec.stability = Stability::Tuning;
        spec.description =
            "Mistral 5 repacked sidecar uses anonymous 2 MiB THP mapping instead of file mmap";
        add(std::move(spec));
    }
}

namespace {

const OptionRegistry& env_helper_registry() {
    static const OptionRegistry registry = [] {
        OptionRegistry r;
        register_core_server_options(r);
        return r;
    }();
    return registry;
}

std::optional<std::string> read_env_raw(const OptionSpec& spec) {
    if (const char* v = std::getenv(spec.env_var.c_str())) return std::string(v);
    for (const auto& alias : spec.env_aliases) {
        if (const char* v = std::getenv(alias.c_str())) return std::string(v);
    }
    return std::nullopt;
}

}  // namespace

std::string get_env_string(std::string_view option_name, std::string fallback) {
    const OptionRegistry& reg = env_helper_registry();
    const OptionSpec* spec = reg.find_option(option_name);
    if (!spec) return fallback;
    const std::optional<std::string> raw = read_env_raw(*spec);
    if (!raw) return fallback;
    OptionValue parsed;
    std::string err;
    if (!OptionRegistry::parse_value(*spec, *raw, parsed, err)) return fallback;
    if (const auto* sv = std::get_if<std::string>(&parsed)) return *sv;
    return fallback;
}

bool get_env_bool(std::string_view option_name, bool fallback) {
    const OptionRegistry& reg = env_helper_registry();
    const OptionSpec* spec = reg.find_option(option_name);
    if (!spec) return fallback;
    const std::optional<std::string> raw = read_env_raw(*spec);
    if (!raw) return fallback;
    OptionValue parsed;
    std::string err;
    if (!OptionRegistry::parse_value(*spec, *raw, parsed, err)) return fallback;
    if (const auto* bv = std::get_if<bool>(&parsed)) return *bv;
    return fallback;
}

int64_t get_env_int(std::string_view option_name, int64_t fallback) {
    const OptionRegistry& reg = env_helper_registry();
    const OptionSpec* spec = reg.find_option(option_name);
    if (!spec) return fallback;
    const std::optional<std::string> raw = read_env_raw(*spec);
    if (!raw) return fallback;
    OptionValue parsed;
    std::string err;
    if (!OptionRegistry::parse_value(*spec, *raw, parsed, err)) return fallback;
    if (const auto* iv = std::get_if<int64_t>(&parsed)) return *iv;
    return fallback;
}

OptionRegistry make_core_server_options() {
    OptionRegistry registry;
    register_core_server_options(registry);
    return registry;
}

namespace {

std::string local_date_string_default() {
    const std::time_t t = std::time(nullptr);
    std::tm tmv{};
    localtime_r(&t, &tmv);
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%d", &tmv);
    return std::string(buf);
}

}  // namespace

void register_mg_server_options(OptionRegistry& registry) {
    auto add = [&](OptionSpec spec) {
        std::string err;
        (void)registry.add_option(std::move(spec), &err);
    };
    // ---- Shared server/common subset with MG defaults ----
    {
        OptionSpec spec;
        spec.name = "host";
        spec.env_var = "CITRUS_HOST";
        spec.env_aliases = {"Q4_HOST", "M5_HOST", "MG_HOST"};
        spec.cli_flag = "--host";
        spec.type = OptionType::String;
        spec.default_value = std::string("127.0.0.1");
        spec.scope = OptionScope::Common;
        spec.stability = Stability::User;
        spec.allow_empty = false;
        spec.no_whitespace = true;
        spec.description = "Server listen address (default loopback 127.0.0.1)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "port";
        spec.env_var = "CITRUS_PORT";
        spec.env_aliases = {"Q4_PORT", "M5_PORT", "MG_PORT"};
        spec.cli_flag = "--port";
        spec.type = OptionType::Int;
        spec.default_value = int64_t{8090};
        spec.scope = OptionScope::Common;
        spec.stability = Stability::User;
        spec.min_int = 1;
        spec.max_int = 65535;
        spec.description = "Muse Glimmer server listen port (default 8090)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "api_key";
        spec.env_var = "CITRUS_API_KEY";
        spec.env_aliases = {"Q4_API_KEY", "M5_API_KEY", "MG_API_KEY"};
        spec.cli_flag = "--api-key";
        spec.type = OptionType::String;
        spec.default_value = std::string("");
        spec.scope = OptionScope::Common;
        spec.stability = Stability::User;
        spec.secret = true;
        spec.allow_empty = true;
        spec.description = "Bearer token for generation routes; empty disables auth";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "image_root";
        spec.env_var = "CITRUS_IMAGE_ROOT";
        spec.env_aliases = {"Q4_IMAGE_ROOT", "M5_IMAGE_ROOT", "MG_IMAGE_ROOT"};
        spec.cli_flag = "--image-root";
        spec.type = OptionType::String;
        spec.default_value = std::string("");
        spec.scope = OptionScope::Common;
        spec.stability = Stability::User;
        spec.allow_empty = true;
        spec.description =
            "Allow local image paths strictly inside this directory; empty disables local paths";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "cors_origin";
        spec.env_var = "CITRUS_CORS_ORIGIN";
        spec.cli_flag = "--cors-origin";
        spec.type = OptionType::String;
        spec.default_value = std::string("");
        spec.scope = OptionScope::Common;
        spec.stability = Stability::User;
        spec.allow_empty = true;
        spec.no_whitespace = true;
        spec.description = "Opt-in CORS origin (or '*' wildcard); empty emits no CORS headers";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "allow_host";
        spec.env_var = "CITRUS_ALLOW_HOST";
        spec.env_aliases = {"Q4_ALLOW_HOST", "M5_ALLOW_HOST", "MG_ALLOW_HOST"};
        spec.cli_flag = "--allow-host";
        spec.type = OptionType::String;
        spec.default_value = std::string("");
        spec.scope = OptionScope::Common;
        spec.stability = Stability::User;
        spec.allow_empty = true;
        spec.no_whitespace = true;
        spec.repeatable = true;
        spec.description =
            "Extra allowed HTTP Host header value (repeatable; comma-separated in env)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "vram_cap_mib";
        spec.env_var = "CITRUS_VRAM_CAP_MIB";
        spec.env_aliases = {"Q4_VRAM_CAP_MIB", "M5_VRAM_CAP_MIB", "MG_VRAM_CAP_MIB"};
        spec.cli_flag = "--vram-cap-mib";
        spec.type = OptionType::Int;
        spec.default_value = int64_t{0};
        spec.scope = OptionScope::Common;
        spec.stability = Stability::Tuning;
        spec.min_int = 0;
        spec.max_int = 1048576;
        spec.description = "Committed VRAM cap in MiB (0 = disabled)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "vram_budget_mib";
        spec.env_var = "CITRUS_VRAM_BUDGET_MIB";
        spec.env_aliases = {"Q4_VRAM_BUDGET_MIB", "M5_VRAM_BUDGET_MIB", "MG_VRAM_BUDGET_MIB"};
        spec.cli_flag = "--vram-budget-mib";
        spec.type = OptionType::Int;
        spec.default_value = int64_t{0};
        spec.scope = OptionScope::Common;
        spec.stability = Stability::Tuning;
        spec.min_int = 0;
        spec.max_int = 1048576;
        spec.description = "Planning VRAM budget in MiB (0 = automatic)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "max_ctx";
        spec.env_var = "CITRUS_MAX_CTX";
        spec.env_aliases = {"Q4_MAX_CTX", "M5_MAX_CTX", "MG_MAX_CTX", "CITRUS_MAX_SEQ_LEN"};
        spec.cli_flag = "--max-ctx";
        spec.cli_aliases = {"--max-seq-len"};
        spec.type = OptionType::Int;
        spec.default_value = int64_t{65536};
        spec.scope = OptionScope::Common;
        spec.stability = Stability::User;
        spec.min_int = 512;
        spec.max_int = 16777216;
        spec.description = "KV/context capacity in tokens (default 65536)";
        add(std::move(spec));
    }
    // ---- Muse Glimmer family options ----
    {
        OptionSpec spec;
        spec.name = "mg_model";
        spec.env_var = "MG_MODEL";
        spec.cli_flag = "--model";
        spec.type = OptionType::String;
        spec.default_value = std::string("");
        spec.scope = OptionScope::Mg;
        spec.stability = Stability::User;
        spec.allow_empty = true;
        spec.description = "Main Muse-Glimmer IQ3_XXS GGUF (required)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "mg_dflash_model";
        spec.env_var = "MG_DFLASH_MODEL";
        spec.cli_flag = "--dflash-model";
        spec.type = OptionType::String;
        spec.default_value = std::string("");
        spec.scope = OptionScope::Mg;
        spec.stability = Stability::User;
        spec.allow_empty = true;
        spec.description = "DFlash-2 drafter GGUF (also enables --dflash)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "mg_mmproj";
        spec.env_var = "MG_MMPROJ";
        spec.cli_flag = "--mmproj";
        spec.type = OptionType::String;
        spec.default_value = std::string("");
        spec.scope = OptionScope::Mg;
        spec.stability = Stability::User;
        spec.allow_empty = true;
        spec.description = "Vision projector GGUF (Q8_0; dynamic host-mmap, 0 MiB idle VRAM)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "mg_dflash";
        spec.env_var = "MG_DFLASH";
        spec.cli_flag = "--dflash";
        spec.type = OptionType::Bool;
        spec.default_value = false;
        spec.scope = OptionScope::Mg;
        spec.stability = Stability::User;
        spec.description = "Enable DFlash-2 speculative drafting (if model provided)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "mg_suffix";
        spec.env_var = "MG_SUFFIX";
        spec.cli_flag = "--suffix";
        spec.type = OptionType::Bool;
        spec.default_value = false;
        spec.scope = OptionScope::Mg;
        spec.stability = Stability::User;
        spec.description = "Enable host suffix drafter + adaptive selector (default with DFlash)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "mg_vision";
        spec.env_var = "MG_VISION";
        spec.cli_flag = "--vision";
        spec.type = OptionType::Bool;
        spec.default_value = true;
        spec.scope = OptionScope::Mg;
        spec.stability = Stability::User;
        spec.description = "Enable dynamic vision (use --no-vision to disable)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "mg_vision_resident";
        spec.env_var = "MG_VISION_RESIDENT";
        spec.cli_flag = "--vision-resident";
        spec.type = OptionType::Bool;
        spec.default_value = false;
        spec.scope = OptionScope::Mg;
        spec.stability = Stability::Debug;
        spec.description = "Reserved compatibility flag (dynamic streaming always used)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "mg_kv_mode";
        spec.env_var = "MG_KV_MODE";
        spec.cli_flag = "--kv-mode";
        spec.type = OptionType::String;
        spec.default_value = std::string("k8v4rot");
        spec.scope = OptionScope::Mg;
        spec.stability = Stability::User;
        spec.choices = {"fp16", "k8v4rot"};
        spec.description = "KV cache mode: fp16 | k8v4rot (default k8v4rot)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "mg_prefill";
        spec.env_var = "MG_PREFILL";
        spec.cli_flag = "--prefill";
        spec.type = OptionType::String;
        spec.default_value = std::string("s8");
        spec.scope = OptionScope::Mg;
        spec.stability = Stability::Tuning;
        spec.choices = {"s8", "fp16"};
        spec.description = "Prefill mode selector (s8 coarse W8A8 default, fp16 exact)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "mg_prefill_s8_coarse";
        spec.env_var = "MG_PREFILL_S8_COARSE";
        spec.cli_flag = "--prefill-s8-coarse";
        spec.type = OptionType::Bool;
        spec.default_value = true;
        spec.scope = OptionScope::Mg;
        spec.stability = Stability::Tuning;
        spec.description = "W8A8 coarse-group INT8-TC prefill (M5 default)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "mg_prefill_fp16";
        spec.env_var = "MG_PREFILL_FP16";
        spec.cli_flag = "--prefill-fp16";
        spec.type = OptionType::Bool;
        spec.default_value = false;
        spec.scope = OptionScope::Mg;
        spec.stability = Stability::Tuning;
        spec.description = "Exact M2A blocked FP16 prefill fallback";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "mg_s8_group";
        spec.env_var = "MG_S8_GROUP";
        spec.cli_flag = "--s8-group";
        spec.type = OptionType::Int;
        spec.default_value = int64_t{64};
        spec.scope = OptionScope::Mg;
        spec.stability = Stability::Tuning;
        spec.min_int = 1;
        spec.max_int = 4096;
        spec.description = "W8A8 scale group: 64 | 256 | 512 (default 64)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "mg_s8_magic";
        spec.env_var = "MG_S8_MAGIC";
        spec.cli_flag = "--s8-magic";
        spec.type = OptionType::Bool;
        spec.default_value = false;
        spec.scope = OptionScope::Mg;
        spec.stability = Stability::Tuning;
        spec.description = "Magic-I2F bias-fold conversion (approximate)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "mg_adaptive_t";
        spec.env_var = "MG_ADAPTIVE_T";
        spec.cli_flag = "--adaptive-t";
        spec.type = OptionType::Bool;
        spec.default_value = true;
        spec.scope = OptionScope::Mg;
        spec.stability = Stability::Tuning;
        spec.description = "Confidence-gated adaptive verify T (M6 default)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "mg_default_max_tokens";
        spec.env_var = "MG_DEFAULT_MAX_TOKENS";
        spec.cli_flag = "--default-max-tokens";
        spec.type = OptionType::Int;
        spec.default_value = int64_t{4096};
        spec.scope = OptionScope::Mg;
        spec.stability = Stability::User;
        spec.min_int = 1;
        spec.max_int = 16777216;
        spec.description = "Default max_tokens for chat/completions (default 4096)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "mg_reasoning_effort";
        spec.env_var = "MG_REASONING_EFFORT";
        spec.cli_flag = "--reasoning-effort";
        spec.type = OptionType::String;
        spec.default_value = std::string("xhigh");
        spec.scope = OptionScope::Mg;
        spec.stability = Stability::User;
        spec.choices = {"low", "medium", "high", "xhigh"};
        spec.description = "Default reasoning effort: low|medium|high|xhigh (default xhigh)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "mg_cutoff_date";
        spec.env_var = "MG_CUTOFF_DATE";
        spec.cli_flag = "--cutoff-date";
        spec.type = OptionType::String;
        spec.default_value = std::string("2026-02-28");
        spec.scope = OptionScope::Mg;
        spec.stability = Stability::User;
        spec.allow_empty = false;
        spec.no_whitespace = true;
        spec.description = "Override template knowledge cutoff date (YYYY-MM-DD)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "mg_current_date";
        spec.env_var = "MG_CURRENT_DATE";
        spec.cli_flag = "--current-date";
        spec.type = OptionType::String;
        spec.default_value = local_date_string_default();
        spec.scope = OptionScope::Mg;
        spec.stability = Stability::User;
        spec.allow_empty = true;
        spec.no_whitespace = true;
        spec.description = "Override template current date (empty disables)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "mg_graphs";
        spec.env_var = "MG_GRAPHS";
        spec.cli_flag = "--graphs";
        spec.type = OptionType::Bool;
        spec.default_value = true;
        spec.scope = OptionScope::Mg;
        spec.stability = Stability::Tuning;
        spec.description = "Enable CUDA graph capture (use --no-graphs to disable)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "mg_verbose";
        spec.env_var = "MG_VERBOSE";
        spec.cli_flag = "--verbose";
        spec.type = OptionType::Bool;
        spec.default_value = false;
        spec.scope = OptionScope::Mg;
        spec.stability = Stability::Debug;
        spec.description = "Extra startup logging";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "mg_no_module_warmup";
        spec.env_var = "MG_NO_MODULE_WARMUP";
        spec.type = OptionType::Bool;
        spec.default_value = false;
        spec.scope = OptionScope::Mg;
        spec.stability = Stability::Debug;
        spec.description = "Defer vision CUDA module warmup to first image use";
        add(std::move(spec));
    }
}

OptionRegistry make_mg_server_options() {
    OptionRegistry registry;
    register_mg_server_options(registry);
    return registry;
}

void register_m5_server_options(OptionRegistry& registry) {
    auto add = [&](OptionSpec spec) {
        std::string err;
        (void)registry.add_option(std::move(spec), &err);
    };
    // ---- Shared server/common subset with Mistral 5 defaults ----
    {
        OptionSpec spec;
        spec.name = "host";
        spec.env_var = "CITRUS_HOST";
        spec.env_aliases = {"Q4_HOST", "M5_HOST", "MG_HOST"};
        spec.cli_flag = "--host";
        spec.type = OptionType::String;
        spec.default_value = std::string("127.0.0.1");
        spec.scope = OptionScope::Common;
        spec.stability = Stability::User;
        spec.allow_empty = false;
        spec.no_whitespace = true;
        spec.description = "Server listen address (default loopback 127.0.0.1)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "port";
        spec.env_var = "CITRUS_PORT";
        spec.env_aliases = {"Q4_PORT", "M5_PORT", "MG_PORT"};
        spec.cli_flag = "--port";
        spec.type = OptionType::Int;
        spec.default_value = int64_t{8080};
        spec.scope = OptionScope::Common;
        spec.stability = Stability::User;
        spec.min_int = 0;
        spec.max_int = 65535;
        spec.description = "Mistral 5 server listen port (default 8080)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "api_key";
        spec.env_var = "CITRUS_API_KEY";
        spec.env_aliases = {"Q4_API_KEY", "M5_API_KEY", "MG_API_KEY"};
        spec.cli_flag = "--api-key";
        spec.type = OptionType::String;
        spec.default_value = std::string("");
        spec.scope = OptionScope::Common;
        spec.stability = Stability::User;
        spec.secret = true;
        spec.allow_empty = true;
        spec.description =
            "Bearer token for /v1/* routes (M5: /health,/stats,/v1/stats stay public)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "image_root";
        spec.env_var = "CITRUS_IMAGE_ROOT";
        spec.env_aliases = {"Q4_IMAGE_ROOT", "M5_IMAGE_ROOT", "MG_IMAGE_ROOT"};
        spec.cli_flag = "--image-root";
        spec.type = OptionType::String;
        spec.default_value = std::string("");
        spec.scope = OptionScope::Common;
        spec.stability = Stability::User;
        spec.allow_empty = true;
        spec.description =
            "Allow local image paths strictly inside this directory; empty disables local paths";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "cors_origin";
        spec.env_var = "CITRUS_CORS_ORIGIN";
        spec.cli_flag = "--cors-origin";
        spec.type = OptionType::String;
        spec.default_value = std::string("");
        spec.scope = OptionScope::Common;
        spec.stability = Stability::User;
        spec.allow_empty = true;
        spec.no_whitespace = true;
        spec.description = "Opt-in CORS origin (or '*' wildcard); empty emits no CORS headers";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "allow_host";
        spec.env_var = "CITRUS_ALLOW_HOST";
        spec.env_aliases = {"Q4_ALLOW_HOST", "M5_ALLOW_HOST", "MG_ALLOW_HOST"};
        spec.cli_flag = "--allow-host";
        spec.type = OptionType::String;
        spec.default_value = std::string("");
        spec.scope = OptionScope::Common;
        spec.stability = Stability::User;
        spec.allow_empty = true;
        spec.no_whitespace = true;
        spec.repeatable = true;
        spec.description =
            "Extra allowed HTTP Host header value (repeatable; comma-separated in env)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "vram_cap_mib";
        spec.env_var = "CITRUS_VRAM_CAP_MIB";
        spec.env_aliases = {"Q4_VRAM_CAP_MIB", "M5_VRAM_CAP_MIB", "MG_VRAM_CAP_MIB"};
        spec.cli_flag = "--vram-cap-mib";
        spec.type = OptionType::Int;
        spec.default_value = int64_t{0};
        spec.scope = OptionScope::Common;
        spec.stability = Stability::Tuning;
        spec.min_int = 0;
        spec.max_int = 1048576;
        spec.description = "Committed VRAM cap in MiB (0 = disabled)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "vram_budget_mib";
        spec.env_var = "CITRUS_VRAM_BUDGET_MIB";
        spec.env_aliases = {"Q4_VRAM_BUDGET_MIB", "M5_VRAM_BUDGET_MIB", "MG_VRAM_BUDGET_MIB"};
        spec.cli_flag = "--vram-budget-mib";
        spec.type = OptionType::Int;
        spec.default_value = int64_t{0};
        spec.scope = OptionScope::Common;
        spec.stability = Stability::Tuning;
        spec.min_int = 0;
        spec.max_int = 1048576;
        spec.description = "Planning VRAM budget in MiB (0 = automatic)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "max_ctx";
        spec.env_var = "CITRUS_MAX_CTX";
        spec.env_aliases = {"Q4_MAX_CTX", "M5_MAX_CTX", "MG_MAX_CTX", "CITRUS_MAX_SEQ_LEN"};
        spec.cli_flag = "--max-ctx";
        spec.cli_aliases = {"--max-seq-len"};
        spec.type = OptionType::Int;
        spec.default_value = int64_t{204800};
        spec.scope = OptionScope::Common;
        spec.stability = Stability::User;
        spec.min_int = 1;
        spec.max_int = 16777216;
        spec.description = "KV/context capacity in tokens (default 204800; alias --max-seq-len)";
        add(std::move(spec));
    }
    // ---- Mistral 5 Nano family options ----
    {
        OptionSpec spec;
        spec.name = "m5_model";
        spec.env_var = "M5_MODEL";
        spec.cli_flag = "--model";
        spec.type = OptionType::String;
        spec.default_value = std::string("");
        spec.scope = OptionScope::M5;
        spec.stability = Stability::User;
        spec.allow_empty = true;
        spec.description = "Main Mistral 5 Nano/Chonk GGUF (required)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "m5_mtp_model";
        spec.env_var = "M5_MTP_MODEL";
        spec.cli_flag = "--mtp-model";
        spec.type = OptionType::String;
        spec.default_value = std::string("");
        spec.scope = OptionScope::M5;
        spec.stability = Stability::User;
        spec.allow_empty = true;
        spec.description = "MTP drafter GGUF (default sibling mtp-*.gguf)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "m5_sidecar_path";
        spec.env_var = "M5_SIDECAR_PATH";
        spec.cli_flag = "--host-down-sidecar";
        spec.type = OptionType::String;
        spec.default_value = std::string("");
        spec.scope = OptionScope::M5;
        spec.stability = Stability::User;
        spec.allow_empty = true;
        spec.description = "Repacked host-down expert sidecar path (default sibling .down_sidecar.bin)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "m5_sidecar";
        spec.env_var = "M5_SIDECAR";
        spec.cli_flag = "--sidecar";
        spec.type = OptionType::Bool;
        spec.default_value = true;
        spec.scope = OptionScope::M5;
        spec.stability = Stability::User;
        spec.description = "Use host-down sidecar (use --no-sidecar to disable)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "m5_mmproj";
        spec.env_var = "M5_MMPROJ";
        spec.cli_flag = "--mmproj";
        spec.type = OptionType::String;
        spec.default_value = std::string("");
        spec.scope = OptionScope::M5;
        spec.stability = Stability::User;
        spec.allow_empty = true;
        spec.description = "Pixtral vision projector GGUF (0 B permanent VRAM)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "m5_vision";
        spec.env_var = "M5_VISION";
        spec.cli_flag = "--vision";
        spec.type = OptionType::Bool;
        spec.default_value = true;
        spec.scope = OptionScope::M5;
        spec.stability = Stability::User;
        spec.description = "Enable Pixtral vision when --mmproj is set (use --no-vision to disable)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "m5_drafter";
        spec.env_var = "M5_DRAFTER";
        spec.cli_flag = "--drafter";
        spec.type = OptionType::String;
        spec.default_value = std::string("mtp");
        spec.scope = OptionScope::M5;
        spec.stability = Stability::User;
        spec.choices = {"none", "mtp"};
        spec.description = "MTP drafter mode: none | mtp (default mtp)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "m5_draft_tokens";
        spec.env_var = "M5_DRAFT_TOKENS";
        spec.cli_flag = "--draft-tokens";
        spec.type = OptionType::Int;
        spec.default_value = int64_t{3};
        spec.scope = OptionScope::M5;
        spec.stability = Stability::Tuning;
        spec.min_int = 1;
        spec.max_int = 7;
        spec.description = "MTP draft tokens per round (1..7, default 3)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "m5_draft_p_min";
        spec.env_var = "M5_DRAFT_P_MIN";
        spec.cli_flag = "--draft-p-min";
        spec.type = OptionType::Double;
        spec.default_value = 0.5;
        spec.scope = OptionScope::M5;
        spec.stability = Stability::Tuning;
        spec.min_double = 0.0;
        spec.max_double = 1.0;
        spec.description = "MTP draft top-1 probability gate (0 disables, default 0.5)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "m5_kv_mode";
        spec.env_var = "M5_KV_MODE";
        spec.cli_flag = "--kv-mode";
        spec.type = OptionType::String;
        spec.default_value = std::string("k8v4rot");
        spec.scope = OptionScope::M5;
        spec.stability = Stability::User;
        spec.choices = {"fp32", "fp16", "k8v4rot"};
        spec.description = "KV cache mode: fp32 | fp16 | k8v4rot (default k8v4rot)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "m5_kv_fp16";
        spec.env_var = "M5_KV_FP16";
        spec.cli_flag = "--kv-fp16";
        spec.type = OptionType::Bool;
        spec.default_value = true;
        spec.scope = OptionScope::M5;
        spec.stability = Stability::Tuning;
        spec.description = "Legacy FP16 KV flag (0 selects fp32 when --kv-mode is unset)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "m5_batch_prefill_max";
        spec.env_var = "M5_BATCH_PREFILL_MAX";
        spec.cli_flag = "--batch-prefill-max";
        spec.type = OptionType::Int;
        spec.default_value = int64_t{256};
        spec.scope = OptionScope::M5;
        spec.stability = Stability::Tuning;
        spec.min_int = 1;
        spec.max_int = 16777216;
        spec.description = "Max prompt tokens routed through resident M5Gpu batch prefill (default 256)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "m5_gpu_suffix_max";
        spec.env_var = "M5_GPU_SUFFIX_MAX";
        spec.cli_flag = "--gpu-suffix-max";
        spec.type = OptionType::Int;
        spec.default_value = int64_t{2048};
        spec.scope = OptionScope::M5;
        spec.stability = Stability::Tuning;
        spec.min_int = 1;
        spec.max_int = 16777216;
        spec.description = "Max warm suffix tokens resumed via M5Gpu batch prefill (default 2048)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "m5_prefix_anchors";
        spec.env_var = "M5_PREFIX_ANCHORS";
        spec.cli_flag = "--prefix-anchors";
        spec.type = OptionType::Int;
        spec.default_value = int64_t{8};
        spec.scope = OptionScope::M5;
        spec.stability = Stability::Tuning;
        spec.min_int = 0;
        spec.max_int = 64;
        spec.description = "Periodic prefix anchor slots (default 8, 0 disables)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "m5_no_prefix_cache";
        spec.env_var = "M5_NO_PREFIX_CACHE";
        spec.cli_flag = "--no-prefix-cache";
        spec.type = OptionType::Bool;
        spec.default_value = false;
        spec.scope = OptionScope::M5;
        spec.stability = Stability::Tuning;
        spec.description = "Disable M5 prefix anchors/cache (sets prefix-anchors 0)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "m5_anchor_stride";
        spec.env_var = "M5_ANCHOR_STRIDE";
        spec.cli_flag = "--anchor-stride";
        spec.type = OptionType::Int;
        spec.default_value = int64_t{1024};
        spec.scope = OptionScope::M5;
        spec.stability = Stability::Tuning;
        spec.min_int = 8;
        spec.max_int = 16777216;
        spec.description = "Periodic prefix anchor stride tokens (default 1024)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "m5_hot_pin_slots";
        spec.env_var = "M5_HOT_PIN_SLOTS";
        spec.cli_flag = "--hot-pin-slots";
        spec.type = OptionType::Int;
        spec.default_value = int64_t{0};
        spec.scope = OptionScope::M5;
        spec.stability = Stability::Tuning;
        spec.min_int = 0;
        spec.max_int = 100000;
        spec.description = "Deterministic hot expert slot budget (0 = auto)";
        add(std::move(spec));
    }
    {
        OptionSpec spec;
        spec.name = "m5_default_max_tokens";
        spec.env_var = "M5_DEFAULT_MAX_TOKENS";
        spec.cli_flag = "--default-max-tokens";
        spec.type = OptionType::Int;
        spec.default_value = int64_t{8192};
        spec.scope = OptionScope::M5;
        spec.stability = Stability::User;
        spec.min_int = 1;
        spec.max_int = 16777216;
        spec.description = "Default max_tokens for chat/completions (default 8192)";
        add(std::move(spec));
    }
    // ---- Internal / tuning environment knobs (previously direct getenv) ----
    auto add_env_string = [&](const char* name, const char* env, std::string def,
                              Stability stab, const char* desc) {
        OptionSpec spec;
        spec.name = name;
        spec.env_var = env;
        spec.type = OptionType::String;
        spec.default_value = std::move(def);
        spec.scope = OptionScope::M5;
        spec.stability = stab;
        spec.allow_empty = true;
        spec.description = desc;
        add(std::move(spec));
    };
    auto add_env_bool = [&](const char* name, const char* env, bool def, Stability stab,
                            const char* desc) {
        OptionSpec spec;
        spec.name = name;
        spec.env_var = env;
        spec.type = OptionType::Bool;
        spec.default_value = def;
        spec.scope = OptionScope::M5;
        spec.stability = stab;
        spec.description = desc;
        add(std::move(spec));
    };
    auto add_env_int = [&](const char* name, const char* env, int64_t def, int64_t lo,
                           int64_t hi, Stability stab, const char* desc) {
        OptionSpec spec;
        spec.name = name;
        spec.env_var = env;
        spec.type = OptionType::Int;
        spec.default_value = def;
        spec.scope = OptionScope::M5;
        spec.stability = stab;
        spec.min_int = lo;
        spec.max_int = hi;
        spec.description = desc;
        add(std::move(spec));
    };
    add_env_string("m5pf_cpu_safety", "M5PF_CPU_SAFETY", "", Stability::Tuning,
                   "Prefill CPU-offload safety budget (default server 1.15 when unset)");
    add_env_int("m5_pf_mb", "M5_PF_MB", 0, 0, 65536, Stability::Tuning,
                "Prefill module micro-batch override (>=128; 0 = default 4096)");
    add_env_bool("m5_pf_profile", "M5_PF_PROFILE", false, Stability::Debug,
                 "Prefill module stage profiling");
    add_env_int("m5_session_slots", "M5_SESSION_SLOTS", 8, 0, 16, Stability::Tuning,
                "Session snapshot ring slots (0..16, default 8)");
    {
        OptionSpec spec;
        spec.name = "m5_session_max_gb";
        spec.env_var = "M5_SESSION_MAX_GB";
        spec.type = OptionType::Double;
        spec.default_value = 10.0;
        spec.scope = OptionScope::M5;
        spec.stability = Stability::Tuning;
        spec.min_double = 0.0;
        spec.max_double = 1024.0;
        spec.description = "Session snapshot host RAM budget in GiB (default 10)";
        add(std::move(spec));
    }
    add_env_int("m5_prompt_end_slots", "M5_PROMPT_END_SLOTS", 8, 1, 16, Stability::Tuning,
                "Prompt-end anchor table slots (1..16, default 8)");
    add_env_bool("m5_no_module_warmup", "M5_NO_MODULE_WARMUP", false, Stability::Debug,
                 "Skip startup 64-token module warmup");
    add_env_bool("m5_no_vision_warmup", "M5_NO_VISION_WARMUP", false, Stability::Debug,
                 "Skip startup 56x56 vision warmup encode");
    add_env_bool("m5_no_decode_warmup", "M5_NO_DECODE_WARMUP", false, Stability::Debug,
                 "Skip startup decode engine warmup");
    add_env_bool("m5_no_big_warmup", "M5_NO_BIG_WARMUP", false, Stability::Debug,
                 "Skip startup 16K big-prefill warmup");
    add_env_int("m5_big_warmup_tokens", "M5_BIG_WARMUP_TOKENS", 0, 0, 32768,
                Stability::Debug,
                "Big-prefill warmup tokens (4097..32768; 0 = default 16384)");
    add_env_int("m5_mtp_tail_threshold", "M5_MTP_TAIL_THRESHOLD", 2048, 0, 16777216,
                Stability::Tuning, "MTP tail-window observation prompt threshold");
    add_env_int("m5_mtp_tail_window", "M5_MTP_TAIL_WINDOW", 1024, 64, 16384,
                Stability::Tuning, "MTP tail-window size tokens (64..16384)");
    add_env_bool("m5_timing", "M5_TIMING", false, Stability::Debug,
                 "Verbose engine timing breakdown logs");
    add_env_bool("m5_mm_gpu_batch", "M5_MM_GPU_BATCH", false, Stability::Debug,
                 "Route short multimodal prompts via M5Gpu batch prefill");
    add_env_bool("m5_prompt_unpin", "M5_PROMPT_UNPIN", true, Stability::Tuning,
                 "Unpin expert pool before cold prompt prefill");
    add_env_bool("m5_prompt_hostmiss", "M5_PROMPT_HOSTMISS", false, Stability::Tuning,
                 "Decode misses use host sidecar instead of GPU admit");
    add_env_int("m5_module_anchor_chunk", "M5_MODULE_ANCHOR_CHUNK", 0, 0, 16777216,
                Stability::Debug, "Override module periodic anchor chunk (>=8; 0 = auto)");
    add_env_bool("m5_pf_vram_exp", "M5_PF_VRAM_EXP", true, Stability::Tuning,
                 "Rematerialize surviving decode experts in borrowed prefill arena");
    add_env_bool("m5pf_adapt_scratch", "M5PF_ADAPT_SCRATCH", true, Stability::Tuning,
                 "Size survivor remat scratch adaptively");
    add_env_int("m5pf_pref_mb", "M5PF_PREF_MB", 1400, 0, 65536, Stability::Tuning,
                "Prefill host-expert prefetch buffer cap in MiB (default 1400)");
    add_env_int("m5pf_pref_min_tok", "M5PF_PREF_MIN_TOK", 4000, 0, 16777216,
                Stability::Tuning, "Min prompt tokens before host-expert prefetch (default 4000)");
    add_env_bool("m5_mtp_long_plain", "M5_MTP_LONG_PLAIN", true, Stability::Tuning,
                 "Allow long-context plain-decode guard for MTP");
    add_env_bool("m5_suffix_debug", "M5_SUFFIX_DEBUG", false, Stability::Debug,
                 "Log suffix drafter decisions");
    add_env_int("m5_mtp_suffix", "M5_MTP_SUFFIX", 6, 0, 7, Stability::Tuning,
                "Max suffix/n-gram proposals per round (0 disables, default 6)");
    add_env_string("m5_suffix_domain", "M5_SUFFIX_DOMAIN", "all", Stability::Tuning,
                   "Suffix drafter domain gate: all|codeedit_general|codeedit|0|1|2|3");
    add_env_string("m5_turn_hist", "M5_TURN_HIST", "", Stability::Debug,
                   "Optional route-histogram dump path per turn");
    add_env_bool("m5_server_log_prompt", "M5_SERVER_LOG_PROMPT", false, Stability::Debug,
                 "Log tokenized prompt ids at request time");
    add_env_bool("m5_server_log_tokens", "M5_SERVER_LOG_TOKENS", false, Stability::Debug,
                 "Log generated token ids per response");
    add_env_bool("m5_server_enable_test_hook", "M5_SERVER_ENABLE_TEST_HOOK", false,
                 Stability::Debug,
                 "Enable deterministic m5_test_scripted_text hook (test-hook builds only)");
    add_env_string("m5_host_pool", "M5_HOST_POOL", "", Stability::Tuning,
                   "Host pool mode env (default 0 when unset)");
    add_env_string("m5_two_stream", "M5_TWO_STREAM", "", Stability::Tuning,
                   "Two-stream routed-MoE overlap env (default 1 when unset)");
    add_env_string("m5_host_spin_us", "M5_HOST_SPIN_US", "", Stability::Tuning,
                   "Host pool spin wait env (default 0 when unset)");
    add_env_string("m5_host_pin", "M5_HOST_PIN", "", Stability::Tuning,
                   "Host pool worker pinning env (default 1 when unset)");
}

OptionRegistry make_m5_server_options() {
    OptionRegistry registry;
    register_m5_server_options(registry);
    return registry;
}

}  // namespace q4
