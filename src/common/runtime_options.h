#pragma once
// Typed, dependency-free runtime options registry (NVCC-free host C++20).
//
// Every option is declared once with its canonical name, environment variable
// (plus optional legacy environment aliases), CLI flag(s), type, default,
// scope, stability level, validation bounds, and description. The registry
// parses environment variables and CLI overrides strictly, records the source
// of each resolved value, redacts secrets in JSON output, and produces a
// deterministic configuration fingerprint for /stats and benchmark logs.
//
// v1.2 Phase 1 introduces the foundation and registers the core shared server
// and hardening options. Phase 2A migrates all host-layer environment reads
// under src/server, src/vision and src/format onto this registry (Qwen4 server
// callsites use the get_env_* helpers below; Mistral 5 / Muse Glimmer kernels
// migrate in Phase 2B).

#include "common/env_helpers.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace q4 {

enum class OptionType { Bool, Int, Double, String };
enum class OptionScope { Common, Qwen4, M5, Mg };
enum class Stability { User, Tuning, Debug };
enum class OptionSource { Default, Env, Cli };

using OptionValue = std::variant<bool, int64_t, double, std::string>;

inline const char* option_type_name(OptionType type) noexcept {
    switch (type) {
        case OptionType::Bool: return "bool";
        case OptionType::Int: return "int";
        case OptionType::Double: return "double";
        case OptionType::String: return "string";
    }
    return "unknown";
}

inline const char* option_scope_name(OptionScope scope) noexcept {
    switch (scope) {
        case OptionScope::Common: return "common";
        case OptionScope::Qwen4: return "qwen4";
        case OptionScope::M5: return "m5";
        case OptionScope::Mg: return "mg";
    }
    return "unknown";
}

inline const char* stability_name(Stability stability) noexcept {
    switch (stability) {
        case Stability::User: return "user";
        case Stability::Tuning: return "tuning";
        case Stability::Debug: return "debug";
    }
    return "unknown";
}

inline const char* option_source_name(OptionSource source) noexcept {
    switch (source) {
        case OptionSource::Default: return "default";
        case OptionSource::Env: return "env";
        case OptionSource::Cli: return "cli";
    }
    return "unknown";
}

struct OptionSpec {
    std::string name;                                // canonical key, e.g. "port"
    std::string env_var;                             // primary env var, e.g. "CITRUS_PORT"
    std::vector<std::string> env_aliases;            // legacy env fallbacks
    std::string cli_flag;                            // primary CLI flag, e.g. "--port"
    std::vector<std::string> cli_aliases;            // alternate CLI flags
    OptionType type = OptionType::String;
    OptionValue default_value = std::string{};
    OptionScope scope = OptionScope::Common;
    Stability stability = Stability::User;
    std::string description;
    bool secret = false;                             // force redaction
    bool allow_empty = true;                         // string option may be empty
    bool no_whitespace = false;                      // string option rejects ASCII whitespace
    bool repeatable = false;                         // repeated CLI flags append with ','
    std::optional<int64_t> min_int;                  // inclusive Int lower bound
    std::optional<int64_t> max_int;                  // inclusive Int upper bound
    std::optional<double> min_double;                // inclusive Double lower bound
    std::optional<double> max_double;                // inclusive Double upper bound
    std::vector<std::string> choices;                // optional strict String allowlist
};

class OptionRegistry {
public:
    // Env lookup hook for deterministic tests; returns std::nullopt when unset.
    using EnvLookup = std::function<std::optional<std::string>(std::string_view)>;

    OptionRegistry() = default;

    // Register a new option. Rejects duplicate names, env vars, CLI flags,
    // mismatched default types, invalid bounds, and invalid defaults.
    bool add_option(OptionSpec spec, std::string* err = nullptr);

    bool has_option(std::string_view name) const;
    const OptionSpec* find_option(std::string_view name) const;
    const std::vector<OptionSpec>& specs() const noexcept { return specs_; }

    // Apply environment values (primary first, then legacy aliases). Unset
    // variables leave the current value untouched. Validation is transactional:
    // on error, no values/sources are modified.
    bool parse_env(std::string& err);
    bool parse_env(const EnvLookup& lookup, std::string& err);

    // Apply CLI overrides for registered flags. Supports "--flag value",
    // "--flag=value", bare Bool flags, "--no-<bool-flag>", Bool literal values,
    // aliases, and repeatable strings. Unknown arguments are rejected unless
    // ignore_unknown is true. Validation is transactional.
    bool parse_cli_override(const std::vector<std::string>& args, std::string& err,
                            bool ignore_unknown = false);
    bool parse_cli_override(int argc, const char* const* argv, std::string& err,
                            bool ignore_unknown = false);

    // Restore every option to its declared default and source=Default.
    void reset();

    const OptionValue* value_ptr(std::string_view name) const;
    OptionSource source(std::string_view name) const;
    std::string source_detail(std::string_view name) const;
    bool is_secret(std::string_view name) const;

    template <typename T>
    std::optional<T> get(std::string_view name) const {
        const OptionValue* value = value_ptr(name);
        if (!value) return std::nullopt;
        if (const T* typed = std::get_if<T>(value)) return *typed;
        return std::nullopt;
    }

    bool get_bool(std::string_view name, bool fallback = false) const;
    int64_t get_int(std::string_view name, int64_t fallback = 0) const;
    double get_double(std::string_view name, double fallback = 0.0) const;
    std::string get_string(std::string_view name, std::string fallback = {}) const;

    // Deterministic compact JSON object of resolved values in registration
    // order. Secret options are redacted automatically in output.
    std::string resolved_json() const;

    // Deterministic FNV-1a 64-bit fingerprint (16 lowercase hex chars) over the
    // canonical raw resolved configuration (values + names, not source). Two
    // registries with identical effective values hash identically regardless of
    // whether they came from defaults, env, or CLI. Secret values contribute to
    // the fingerprint without being exposed.
    std::string resolved_hash() const;

    // Human-readable option help including flag, type, scope, stability,
    // redacted default, env var/aliases, and description.
    std::string format_help() const;

    // Parse/validate a raw string according to an OptionSpec.
    static bool parse_value(const OptionSpec& spec, std::string_view raw, OptionValue& out,
                            std::string& err);

    // True when the option name, env var, or any env alias matches a secret
    // naming convention (e.g. api_key, *_API_KEY, *_SECRET, *_TOKEN, *_PASSWORD).
    static bool looks_secret_name(std::string_view text);

private:
    struct Entry {
        OptionSpec spec;
        OptionValue value;
        OptionSource source = OptionSource::Default;
        std::string source_detail;
    };

    const Entry* find_entry(std::string_view name) const;
    Entry* find_entry(std::string_view name);

    std::vector<OptionSpec> specs_;
    std::vector<Entry> entries_;
};

using RuntimeOptions = OptionRegistry;

// Register the core shared server, hardening, and migrated host-layer options:
//   host, port, api_key, image_root, cors_origin, allow_host,
//   vram_cap_mib, vram_budget_mib, max_ctx,
//   model_dir, tokenizer_path, ple_ngram_prefetch,
//   vision_dbg, vision_tc, vision_wtc_old, vision_prof, vision_dump_out,
//   m5_gguf_anon_huge, m5_hugepage, m5_sidecar_anon_huge.
void register_core_server_options(OptionRegistry& registry);

// Muse Glimmer 1.5 server options (v1.2 Phase 2B): shared common subset with
// MG defaults (port 8090, max_ctx 65536) plus all MG CLI/env flags.
void register_mg_server_options(OptionRegistry& registry);
OptionRegistry make_mg_server_options();

// Mistral 5 Nano server options (v1.2 Phase 2C): shared common subset with
// M5 defaults (port 8080, max_ctx 204800) plus all M5 CLI/env flags and
// engine tuning environment knobs (zero direct getenv calls in the server).
void register_m5_server_options(OptionRegistry& registry);
OptionRegistry make_m5_server_options();

// Convenience factory returning a registry pre-populated with core options.
OptionRegistry make_core_server_options();

}  // namespace q4
