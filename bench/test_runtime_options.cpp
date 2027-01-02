// Host unit test for src/common/runtime_options.h.
// Covers core option registration, strict typed parsing, range/choice checks,
// transactional rollback, secret redaction, deterministic hashing, and help.
#include "common/runtime_options.h"

#include <cctype>
#include <cmath>
#include <cstdio>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

void expect(bool cond, const char* what) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::printf("FAIL: %s\n", what);
    }
}

q4::OptionRegistry::EnvLookup make_lookup(const std::map<std::string, std::string>& env) {
    return [env](std::string_view name) -> std::optional<std::string> {
        auto it = env.find(std::string(name));
        if (it == env.end()) return std::nullopt;
        return it->second;
    };
}

q4::OptionSpec bool_spec(std::string name, std::string env, std::string cli, bool def) {
    q4::OptionSpec spec;
    spec.name = std::move(name);
    spec.env_var = std::move(env);
    spec.cli_flag = std::move(cli);
    spec.type = q4::OptionType::Bool;
    spec.default_value = def;
    spec.description = "test bool";
    return spec;
}

q4::OptionSpec int_spec(std::string name, std::string env, std::string cli, int64_t def,
                        int64_t lo, int64_t hi) {
    q4::OptionSpec spec;
    spec.name = std::move(name);
    spec.env_var = std::move(env);
    spec.cli_flag = std::move(cli);
    spec.type = q4::OptionType::Int;
    spec.default_value = def;
    spec.min_int = lo;
    spec.max_int = hi;
    spec.description = "test int";
    return spec;
}

q4::OptionSpec double_spec(std::string name, std::string env, std::string cli, double def) {
    q4::OptionSpec spec;
    spec.name = std::move(name);
    spec.env_var = std::move(env);
    spec.cli_flag = std::move(cli);
    spec.type = q4::OptionType::Double;
    spec.default_value = def;
    spec.min_double = 0.0;
    spec.max_double = 2.0;
    spec.description = "test double";
    return spec;
}

q4::OptionSpec string_spec(std::string name, std::string env, std::string cli,
                           std::string def) {
    q4::OptionSpec spec;
    spec.name = std::move(name);
    spec.env_var = std::move(env);
    spec.cli_flag = std::move(cli);
    spec.type = q4::OptionType::String;
    spec.default_value = std::move(def);
    spec.description = "test string";
    return spec;
}

bool is_hex16(const std::string& text) {
    if (text.size() != 16) return false;
    for (unsigned char c : text) {
        if (!std::isxdigit(c)) return false;
    }
    return true;
}

void register_test_options(q4::OptionRegistry& reg) {
    std::string err;
    expect(reg.add_option(bool_spec("verbose", "TEST_VERBOSE", "--verbose", false), &err),
           "register bool option");
    expect(reg.add_option(int_spec("workers", "TEST_WORKERS", "--workers", 4, 1, 64), &err),
           "register int option");
    expect(reg.add_option(double_spec("temp", "TEST_TEMP", "--temp", 0.7), &err),
           "register double option");
    auto mode = string_spec("mode", "TEST_MODE", "--mode", "auto");
    mode.choices = {"auto", "fast", "safe"};
    mode.allow_empty = false;
    expect(reg.add_option(mode, &err), "register choice string option");
    auto svc = string_spec("my_service_API_KEY", "MY_SERVICE_API_KEY", "--svc-key", "");
    expect(reg.add_option(svc, &err), "register auto-secret option");
    auto label = string_spec("label", "TEST_LABEL", "--label", "");
    expect(reg.add_option(label, &err), "register label option");
}

void test_core_registry() {
    q4::OptionRegistry core = q4::make_core_server_options();
    const char* names[] = {"host",        "port",    "api_key",         "image_root",
                           "cors_origin", "allow_host", "vram_cap_mib", "vram_budget_mib",
                           "max_ctx"};
    for (const char* name : names) {
        expect(core.has_option(name), (std::string("core has ") + name).c_str());
    }
    expect(core.get_string("host") == "127.0.0.1", "core host default");
    expect(core.get_int("port") == 8088, "core port default");
    expect(core.get_string("api_key").empty(), "core api_key default empty");
    expect(core.is_secret("api_key"), "core api_key auto-secret");
    expect(core.get_int("vram_cap_mib") == 0, "core vram_cap_mib default");
    expect(core.get_int("vram_budget_mib") == 0, "core vram_budget_mib default");
    expect(core.get_int("max_ctx") == 0, "core max_ctx default");
    expect(core.source("port") == q4::OptionSource::Default, "core port default source");
    const q4::OptionSpec* port_spec = core.find_option("port");
    expect(port_spec && port_spec->type == q4::OptionType::Int, "core port type int");
    expect(port_spec && port_spec->scope == q4::OptionScope::Common, "core port scope common");
    expect(port_spec && port_spec->stability == q4::Stability::User, "core port stability user");
    const q4::OptionSpec* cap_spec = core.find_option("vram_cap_mib");
    expect(cap_spec && cap_spec->stability == q4::Stability::Tuning,
           "core vram_cap_mib stability tuning");
    const q4::OptionSpec* max_ctx_spec = core.find_option("max_ctx");
    expect(max_ctx_spec && max_ctx_spec->cli_aliases.size() == 1 &&
               max_ctx_spec->cli_aliases[0] == "--max-seq-len",
           "core max_ctx exposes --max-seq-len alias");

    std::map<std::string, std::string> env = {
        {"CITRUS_HOST", "0.0.0.0"},
        {"Q4_PORT", "9001"},
        {"MG_API_KEY", "sekret-token"},
        {"Q4_IMAGE_ROOT", "/tmp/images"},
        {"CITRUS_CORS_ORIGIN", "https://example.com"},
        {"Q4_MAX_CTX", "131072"},
        {"M5_VRAM_CAP_MIB", "4096"},
    };
    std::string err;
    expect(core.parse_env(make_lookup(env), err), "core parse env succeeds");
    expect(core.get_string("host") == "0.0.0.0", "core host env");
    expect(core.get_int("port") == 9001, "core port legacy env alias");
    expect(core.source("port") == q4::OptionSource::Env, "core port source env");
    expect(core.source_detail("port") == "Q4_PORT", "core port alias detail");
    expect(core.get_string("api_key") == "sekret-token", "core api_key env");
    expect(core.get_string("image_root") == "/tmp/images", "core image_root legacy alias");
    expect(core.get_string("cors_origin") == "https://example.com", "core cors env");
    expect(core.get_int("max_ctx") == 131072, "core max_ctx legacy env");
    expect(core.get_int("vram_cap_mib") == 4096, "core vram_cap_mib legacy env");

    const std::string json = core.resolved_json();
    expect(json.find("\"api_key\":\"<redacted>\"") != std::string::npos,
           "core JSON redacts api_key");
    expect(json.find("sekret-token") == std::string::npos, "core JSON omits secret value");
    expect(json.find("\"port\":9001") != std::string::npos, "core JSON contains port");
    expect(json.find("\"host\":\"0.0.0.0\"") != std::string::npos, "core JSON contains host");

    const std::string hash_env = core.resolved_hash();
    expect(is_hex16(hash_env), "core hash is 16 hex chars");

    q4::OptionRegistry cli_reg = q4::make_core_server_options();
    const std::vector<std::string> cli_args = {
        "--host", "0.0.0.0", "--port", "9001", "--api-key=sekret-token",
        "--image-root", "/tmp/images", "--cors-origin", "https://example.com",
        "--max-seq-len", "131072", "--vram-cap-mib=4096",
    };
    expect(cli_reg.parse_cli_override(cli_args, err), "core CLI override succeeds");
    expect(cli_reg.get_int("port") == 9001, "core CLI port");
    expect(cli_reg.get_int("max_ctx") == 131072, "core CLI max_ctx alias");
    expect(cli_reg.get_string("api_key") == "sekret-token", "core CLI api_key");
    expect(cli_reg.resolved_hash() == hash_env,
           "core hash identical for env and CLI with same effective values");

    expect(cli_reg.parse_cli_override(
               std::vector<std::string>{"--allow-host", "a.local", "--allow-host", "b.local"},
               err),
           "core allow_host repeatable CLI");
    expect(cli_reg.get_string("allow_host") == "a.local,b.local",
           "core allow_host comma-joined");

    const std::string before_bad = core.resolved_json();
    expect(!core.parse_cli_override(std::vector<std::string>{"--port", "70000"}, err),
           "core port out of range rejected");
    expect(err.find("out of range") != std::string::npos, "core port range error message");
    expect(core.resolved_json() == before_bad, "core transactional rollback on invalid CLI");

    expect(!core.parse_cli_override(std::vector<std::string>{"--port", "abc"}, err),
           "core non-numeric port rejected");
    expect(err.find("invalid integer") != std::string::npos, "core integer error message");
    expect(!core.parse_cli_override(std::vector<std::string>{"--port"}, err),
           "core missing CLI value rejected");
    expect(err.find("requires a value") != std::string::npos, "core missing value message");
    expect(!core.parse_cli_override(std::vector<std::string>{"--host="}, err),
           "core empty host rejected");
    expect(err.find("must not be empty") != std::string::npos, "core empty host message");
    expect(!core.parse_cli_override(std::vector<std::string>{"--cors-origin", "bad origin"}, err),
           "core cors whitespace rejected");
    expect(err.find("whitespace") != std::string::npos, "core whitespace message");
    expect(!core.parse_cli_override(std::vector<std::string>{"--unknown-flag"}, err),
           "core unknown CLI flag rejected");
    expect(err.find("unknown CLI option") != std::string::npos, "core unknown flag message");
    expect(core.parse_cli_override(std::vector<std::string>{"--unknown-flag", "positional",
                                                              "--port", "8100"},
                                   err, true),
           "core ignore_unknown skips unknown args");
    expect(core.get_int("port") == 8100, "core known flag still parsed with ignore_unknown");

    // Invalid env rollback.
    q4::OptionRegistry env_bad = q4::make_core_server_options();
    const std::string env_before = env_bad.resolved_json();
    std::map<std::string, std::string> bad_env = {{"CITRUS_PORT", "not-a-port"}};
    expect(!env_bad.parse_env(make_lookup(bad_env), err), "core invalid env port rejected");
    expect(err.find("CITRUS_PORT") != std::string::npos, "core env error names variable");
    expect(env_bad.resolved_json() == env_before, "core env rollback on invalid value");

    const std::string help = core.format_help();
    expect(help.find("--host") != std::string::npos, "help includes --host");
    expect(help.find("CITRUS_HOST") != std::string::npos, "help includes env var");
    expect(help.find("--vram-cap-mib") != std::string::npos, "help includes vram cap");
    expect(help.find("stability=tuning") != std::string::npos, "help includes stability");
    expect(help.find("sekret-token") == std::string::npos, "help never leaks resolved secret");
}

void test_custom_types_and_validation() {
    q4::OptionRegistry reg;
    register_test_options(reg);
    std::string err;

    // Duplicate / invalid declarations rejected.
    expect(!reg.add_option(bool_spec("verbose", "OTHER_ENV", "--other", false), &err),
           "duplicate option name rejected");
    expect(err.find("duplicate option name") != std::string::npos, "duplicate name message");
    expect(!reg.add_option(bool_spec("other", "TEST_VERBOSE", "--other", false), &err),
           "duplicate env var rejected");
    expect(!reg.add_option(bool_spec("other", "OTHER_ENV", "--verbose", false), &err),
           "duplicate CLI flag rejected");
    auto wrong_default = int_spec("broken", "BROKEN_ENV", "--broken", 5, 1, 10);
    wrong_default.default_value = std::string("five");
    expect(!reg.add_option(wrong_default, &err), "mismatched default type rejected");
    auto bad_choice = string_spec("bad_choice", "BAD_CHOICE", "--bad-choice", "nope");
    bad_choice.choices = {"yes", "no"};
    expect(!reg.add_option(bad_choice, &err), "default outside choices rejected");
    auto bad_bounds = int_spec("bad_bounds", "BAD_BOUNDS", "--bad-bounds", 1, 10, 1);
    expect(!reg.add_option(bad_bounds, &err), "min > max rejected");

    expect(reg.get_bool("verbose") == false, "custom bool default");
    expect(reg.get_int("workers") == 4, "custom int default");
    expect(std::fabs(reg.get_double("temp") - 0.7) < 1e-12, "custom double default");
    expect(reg.get_string("mode") == "auto", "custom string default");
    expect(reg.is_secret("verbose") == false, "non-secret option");
    expect(reg.is_secret("my_service_API_KEY"), "auto-secret from name/env suffix");
    expect(reg.get<bool>("verbose").has_value() && reg.get<bool>("verbose").value() == false,
           "templated get bool");
    expect(reg.get<int64_t>("workers").value() == 4, "templated get int");
    expect(reg.get<double>("temp").has_value(), "templated get double");
    expect(reg.get<std::string>("mode").value() == "auto", "templated get string");

    // Env parsing: primary beats alias; legacy alias fallback; typed conversions.
    std::map<std::string, std::string> env = {
        {"TEST_VERBOSE", "off"},
        {"LEGACY_VERBOSE", "on"},  // actually TEST_VERBOSE primary wins
        {"TEST_WORKERS", "8"},
        {"TEST_TEMP", "0.25"},
        {"TEST_MODE", "fast"},
        {"MY_SERVICE_API_KEY", "topsecret"},
        {"TEST_LABEL", "a\"b\\c"},
    };
    // Make sure primary env var is present; LEA is alias only if we add it below.
    q4::OptionRegistry alias_reg;
    register_test_options(alias_reg);
    // Register a separate bool with legacy alias to test alias fallback.
    auto legacy = bool_spec("legacy_bool", "LEGACY_PRIMARY", "--legacy-bool", false);
    legacy.env_aliases = {"LEGACY_OLD"};
    expect(alias_reg.add_option(legacy, &err), "register legacy alias option");
    std::map<std::string, std::string> alias_env = {{"LEGACY_OLD", "yes"}};
    expect(alias_reg.parse_env(make_lookup(alias_env), err), "legacy env alias parsed");
    expect(alias_reg.get_bool("legacy_bool") == true, "legacy env alias value");
    expect(alias_reg.source_detail("legacy_bool") == "LEGACY_OLD", "legacy env alias detail");

    expect(reg.parse_env(make_lookup(env), err), "custom parse env succeeds");
    expect(reg.get_bool("verbose") == false, "env bool off");
    expect(reg.source_detail("verbose") == "TEST_VERBOSE", "primary env source detail");
    expect(reg.get_int("workers") == 8, "env int");
    expect(std::fabs(reg.get_double("temp") - 0.25) < 1e-12, "env double");
    expect(reg.get_string("mode") == "fast", "env choice");
    expect(reg.get_string("my_service_API_KEY") == "topsecret", "env secret retained");
    const std::string json = reg.resolved_json();
    expect(json.find("\"my_service_API_KEY\":\"<redacted>\"") != std::string::npos,
           "auto-secret env option redacted in JSON");
    expect(json.find("topsecret") == std::string::npos, "secret value absent from JSON");
    expect(json.find("a\\\"b\\\\c") != std::string::npos, "JSON string escaping");
    expect(json.find("\"verbose\":false") != std::string::npos, "JSON bool value");
    expect(json.find("\"temp\":0.25") != std::string::npos, "JSON double value");

    // Invalid env values reject with clear error and roll back.
    struct BadEnvCase {
        const char* key;
        std::string value;
        const char* needle;
    };
    const BadEnvCase bad_cases[] = {
        {"TEST_VERBOSE", "maybe", "invalid bool"},
        {"TEST_WORKERS", "3x", "invalid integer"},
        {"TEST_WORKERS", "0", "out of range"},
        {"TEST_WORKERS", "65", "out of range"},
        {"TEST_TEMP", "nan", "non-finite"},
        {"TEST_TEMP", "2.5", "out of range"},
        {"TEST_MODE", "warp", "expected one of"},
        {"TEST_LABEL", "line1\nline2", "control characters"},
        {"TEST_WORKERS", "", "empty integer"},
    };
    for (const auto& bc : bad_cases) {
        q4::OptionRegistry bad = reg;
        const std::string before = bad.resolved_json();
        std::map<std::string, std::string> bad_env = {{bc.key, bc.value}};
        expect(!bad.parse_env(make_lookup(bad_env), err),
               (std::string("invalid env rejected: ") + bc.key + "=" + bc.value).c_str());
        expect(err.find(bc.needle) != std::string::npos,
               (std::string("error mentions ") + bc.needle).c_str());
        expect(bad.resolved_json() == before,
               (std::string("rollback after invalid env: ") + bc.key).c_str());
    }

    // CLI parsing: forms, bool literals, negation, bounds, rollback.
    q4::OptionRegistry cli;
    register_test_options(cli);
    const std::vector<std::string> args = {
        "--verbose",
        "--workers", "16",
        "--temp=1.5",
        "--mode", "safe",
        "--svc-key", "cli-secret",
    };
    expect(cli.parse_cli_override(args, err), "custom CLI override succeeds");
    expect(cli.get_bool("verbose") == true, "bare bool flag true");
    expect(cli.get_int("workers") == 16, "CLI int");
    expect(std::fabs(cli.get_double("temp") - 1.5) < 1e-12, "CLI double inline");
    expect(cli.get_string("mode") == "safe", "CLI choice");
    expect(cli.get_string("my_service_API_KEY") == "cli-secret", "CLI secret");
    expect(cli.resolved_json().find("cli-secret") == std::string::npos,
           "CLI secret redacted in JSON");
    expect(cli.source("workers") == q4::OptionSource::Cli, "CLI source marked");
    expect(cli.source_detail("workers") == "--workers", "CLI source detail");

    expect(cli.parse_cli_override(std::vector<std::string>{"--verbose=false"}, err),
           "bool inline false");
    expect(cli.get_bool("verbose") == false, "bool inline false value");
    expect(cli.parse_cli_override(std::vector<std::string>{"--verbose", "true"}, err),
           "bool separate true");
    expect(cli.get_bool("verbose") == true, "bool separate true value");
    expect(cli.parse_cli_override(std::vector<std::string>{"--no-verbose"}, err),
           "bool negation flag");
    expect(cli.get_bool("verbose") == false, "bool negation value");
    expect(cli.parse_cli_override(std::vector<std::string>{"--verbose=maybe"}, err) == false,
           "invalid CLI bool rejected");
    expect(err.find("invalid bool") != std::string::npos, "CLI bool error message");
    expect(cli.get_bool("verbose") == false, "CLI bool rollback keeps prior value");

    expect(!cli.parse_cli_override(std::vector<std::string>{"--workers", "100"}, err),
           "CLI int range rejected");
    expect(err.find("out of range") != std::string::npos, "CLI range error message");
    expect(cli.get_int("workers") == 16, "CLI int rollback keeps prior value");
    expect(!cli.parse_cli_override(std::vector<std::string>{"--temp", "-0.1"}, err),
           "CLI negative double range rejected");
    expect(cli.get_double("temp") == 1.5, "negative value consumed as value and rolled back");
    expect(!cli.parse_cli_override(std::vector<std::string>{"--mode", "weird"}, err),
           "CLI choice rejection");
    expect(!cli.parse_cli_override(std::vector<std::string>{"--workers"}, err),
           "CLI missing value rejection");
    expect(!cli.parse_cli_override(std::vector<std::string>{"positional"}, err),
           "CLI positional rejection");
    expect(!cli.parse_cli_override(std::vector<std::string>{"--bogus"}, err),
           "CLI unknown flag rejection");
    expect(cli.parse_cli_override(std::vector<std::string>{"--bogus=1", "junk", "--workers", "9"},
                                  err, true),
           "CLI ignore_unknown parses known flags");
    expect(cli.get_int("workers") == 9, "CLI ignore_unknown applied known flag");

    // Deterministic hash: independent of source, sensitive to value & secret.
    q4::OptionRegistry hash_env;
    register_test_options(hash_env);
    std::map<std::string, std::string> hash_env_map = {
        {"TEST_VERBOSE", "true"},
        {"TEST_WORKERS", "12"},
        {"TEST_TEMP", "0.5"},
        {"TEST_MODE", "fast"},
    };
    expect(hash_env.parse_env(make_lookup(hash_env_map), err), "hash env registry parses");
    q4::OptionRegistry hash_cli;
    register_test_options(hash_cli);
    expect(hash_cli.parse_cli_override(
               std::vector<std::string>{"--verbose", "--workers=12", "--temp", "0.5", "--mode=fast"},
               err),
           "hash CLI registry parses");
    expect(hash_env.resolved_hash() == hash_cli.resolved_hash(),
           "hash identical across env and CLI sources");
    expect(is_hex16(hash_env.resolved_hash()), "custom hash is 16 hex chars");
    // Change non-secret value -> hash changes.
    q4::OptionRegistry hash_changed;
    register_test_options(hash_changed);
    expect(hash_changed.parse_cli_override(
               std::vector<std::string>{"--verbose", "--workers=13", "--temp", "0.5", "--mode=fast"},
               err),
           "hash changed registry parses");
    expect(hash_changed.resolved_hash() != hash_env.resolved_hash(),
           "hash changes when int value changes");

    // Secret value changes hash while JSON stays redacted.
    q4::OptionRegistry sec_a;
    register_test_options(sec_a);
    q4::OptionRegistry sec_b;
    register_test_options(sec_b);
    std::map<std::string, std::string> env_a = {{"MY_SERVICE_API_KEY", "secret-A"}};
    std::map<std::string, std::string> env_b = {{"MY_SERVICE_API_KEY", "secret-B"}};
    expect(sec_a.parse_env(make_lookup(env_a), err), "secret A parse");
    expect(sec_b.parse_env(make_lookup(env_b), err), "secret B parse");
    expect(sec_a.resolved_json() == sec_b.resolved_json(),
           "redacted JSON identical for different secrets");
    expect(sec_a.resolved_hash() != sec_b.resolved_hash(),
           "hash reflects different secret values");

    // Reset restores defaults and source.
    cli.reset();
    expect(cli.get_int("workers") == 4, "reset restores int default");
    expect(cli.get_bool("verbose") == false, "reset restores bool default");
    expect(cli.get_string("mode") == "auto", "reset restores string default");
    expect(cli.source("workers") == q4::OptionSource::Default, "reset restores default source");
    expect(cli.get_string("nonexistent", "fallback") == "fallback", "missing getter fallback");
    expect(cli.value_ptr("nonexistent") == nullptr, "missing value_ptr is null");
}

}  // namespace

int main() {
    test_core_registry();
    test_custom_types_and_validation();
    std::printf("runtime_options_test: checks=%d failures=%d\n", g_checks, g_failures);
    if (g_failures == 0) {
        std::printf("RUNTIME_OPTIONS_TEST: PASS\n");
        return 0;
    }
    std::printf("RUNTIME_OPTIONS_TEST: FAIL\n");
    return 1;
}
