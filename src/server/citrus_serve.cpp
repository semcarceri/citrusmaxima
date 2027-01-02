// Unified `citrus serve <model>` front door implementation (v1.2 Phase 2C).
// Host-only: GGUF header metadata parser, safetensors config.json family
// detection, CLI translation and execv dispatch. Zero direct environment
// reads in this file.

#include "server/citrus_serve.h"

#include "common/http_security.h"
#include "common/runtime_options.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <unistd.h>
#include <utility>
#include <vector>

namespace q4::server {
namespace {

std::string lower_ascii(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    for (unsigned char c : text) out.push_back(static_cast<char>(std::tolower(c)));
    return out;
}

bool ends_with_ci(const std::string& s, std::string_view suffix) {
    if (s.size() < suffix.size()) return false;
    const std::string tail = lower_ascii(std::string_view(s).substr(s.size() - suffix.size()));
    return tail == suffix;
}

bool contains_ci(const std::string& s, std::string_view needle) {
    return lower_ascii(s).find(std::string(needle)) != std::string::npos;
}

ModelFamilyId classify_tag(std::string_view raw) {
    const std::string t = lower_ascii(raw);
    if (t.empty()) return ModelFamilyId::Unknown;
    if (t.rfind("qwen4", 0) == 0 || t.rfind("qwen35", 0) == 0 ||
        t.rfind("qwen3_5", 0) == 0)
        return ModelFamilyId::Qwen4;
    if (t.rfind("mistral", 0) == 0 || t.rfind("ministral", 0) == 0 ||
        t.rfind("nemochonk", 0) == 0)
        return ModelFamilyId::Mistral5;
    if (t.rfind("gemma", 0) == 0 || t.rfind("muse", 0) == 0)
        return ModelFamilyId::MuseGlimmer;
    return ModelFamilyId::Unknown;
}

// Minimal buffered stream reader for fast GGUF header metadata parsing without
// mapping or loading tensor payloads.
class GgufStreamReader {
public:
    GgufStreamReader() = default;
    ~GgufStreamReader() {
        if (f_) std::fclose(f_);
    }
    GgufStreamReader(const GgufStreamReader&) = delete;
    GgufStreamReader& operator=(const GgufStreamReader&) = delete;

    bool open(const std::string& path, std::string& err) {
        f_ = std::fopen(path.c_str(), "rb");
        if (!f_) {
            err = "cannot open " + path + ": " + std::strerror(errno);
            return false;
        }
        if (::fseeko(f_, 0, SEEK_END) != 0) {
            err = "cannot seek " + path;
            return false;
        }
        const off_t end = ::ftello(f_);
        if (end < 0) {
            err = "cannot stat " + path;
            return false;
        }
        file_size_ = static_cast<uint64_t>(end);
        if (::fseeko(f_, 0, SEEK_SET) != 0) {
            err = "cannot seek " + path;
            return false;
        }
        return true;
    }

    bool read(void* dst, size_t n) {
        uint8_t* out = static_cast<uint8_t*>(dst);
        while (n > 0) {
            size_t avail = buf_len_ - buf_off_;
            if (avail == 0) {
                if (n >= kBufSize) {
                    if (!in_bounds(n)) return false;
                    const size_t got = std::fread(out, 1, n, f_);
                    if (got != n) return false;
                    file_pos_ += n;
                    logical_pos_ += n;
                    return true;
                }
                if (!fill()) return false;
                avail = buf_len_ - buf_off_;
            }
            const size_t take = std::min(n, avail);
            std::memcpy(out, buf_.data() + buf_off_, take);
            buf_off_ += take;
            logical_pos_ += take;
            out += take;
            n -= take;
        }
        return true;
    }

    bool skip(uint64_t n) {
        if (!in_bounds(n)) return false;
        while (n > 0) {
            const size_t avail = buf_len_ - buf_off_;
            if (avail > 0) {
                const size_t take =
                    static_cast<size_t>(std::min<uint64_t>(n, avail));
                buf_off_ += take;
                logical_pos_ += take;
                n -= take;
                continue;
            }
            if (n >= kBufSize) {
                file_pos_ += n;
                logical_pos_ += n;
                if (::fseeko(f_, static_cast<off_t>(file_pos_), SEEK_SET) != 0)
                    return false;
                buf_off_ = buf_len_ = 0;
                return true;
            }
            if (!fill()) return false;
        }
        return true;
    }

    bool read_u32(uint32_t& v) {
        uint8_t b[4];
        if (!read(b, 4)) return false;
        v = uint32_t(b[0]) | (uint32_t(b[1]) << 8) |
            (uint32_t(b[2]) << 16) | (uint32_t(b[3]) << 24);
        return true;
    }

    bool read_u64(uint64_t& v) {
        uint8_t b[8];
        if (!read(b, 8)) return false;
        v = uint64_t(b[0]) | (uint64_t(b[1]) << 8) |
            (uint64_t(b[2]) << 16) | (uint64_t(b[3]) << 24) |
            (uint64_t(b[4]) << 32) | (uint64_t(b[5]) << 40) |
            (uint64_t(b[6]) << 48) | (uint64_t(b[7]) << 56);
        return true;
    }

    bool read_string(std::string& out, uint64_t max_len = (1ull << 24)) {
        uint64_t len = 0;
        if (!read_u64(len)) return false;
        if (len > max_len) return false;
        out.resize(static_cast<size_t>(len));
        if (len > 0 && !read(out.data(), static_cast<size_t>(len))) return false;
        return true;
    }

    bool skip_string(uint64_t max_len = (1ull << 24)) {
        uint64_t len = 0;
        if (!read_u64(len)) return false;
        if (len > max_len) return false;
        return skip(len);
    }

private:
    static constexpr size_t kBufSize = 1u << 20;

    bool in_bounds(uint64_t n) const {
        return logical_pos_ + n >= logical_pos_ &&
               logical_pos_ + n <= file_size_;
    }

    bool fill() {
        buf_off_ = 0;
        buf_len_ = std::fread(buf_.data(), 1, buf_.size(), f_);
        if (buf_len_ == 0) return false;
        file_pos_ += buf_len_;
        return true;
    }

    FILE* f_ = nullptr;
    uint64_t file_size_ = 0;
    uint64_t file_pos_ = 0;   // file offset of the next fread (end of buffer)
    uint64_t logical_pos_ = 0;
    std::vector<uint8_t> buf_ = std::vector<uint8_t>(kBufSize);
    size_t buf_off_ = 0;
    size_t buf_len_ = 0;
};

size_t gguf_scalar_size(uint32_t type) {
    switch (type) {
        case 0: return 1;   // UINT8
        case 1: return 1;   // INT8
        case 2: return 2;   // UINT16
        case 3: return 2;   // INT16
        case 4: return 4;   // UINT32
        case 5: return 4;   // INT32
        case 6: return 4;   // FLOAT32
        case 7: return 1;   // BOOL
        case 10: return 8;  // UINT64
        case 11: return 8;  // INT64
        case 12: return 8;  // FLOAT64
        default: return 0;
    }
}

bool detect_gguf_architecture(const std::string& path, std::string& arch,
                              std::string& err) {
    GgufStreamReader r;
    if (!r.open(path, err)) return false;
    char magic[4];
    if (!r.read(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
        err = path + ": bad GGUF magic";
        return false;
    }
    uint32_t ver = 0;
    if (!r.read_u32(ver)) {
        err = path + ": truncated GGUF version";
        return false;
    }
    if (ver != 1 && ver != 2 && ver != 3) {
        err = path + ": unsupported GGUF version " + std::to_string(ver);
        return false;
    }
    uint64_t n_tensors = 0, n_kv = 0;
    if (ver == 1) {
        uint32_t a = 0, b = 0;
        if (!r.read_u32(a) || !r.read_u32(b)) {
            err = path + ": truncated GGUF header";
            return false;
        }
        n_tensors = a;
        n_kv = b;
    } else if (!r.read_u64(n_tensors) || !r.read_u64(n_kv)) {
        err = path + ": truncated GGUF header";
        return false;
    }
    if (n_tensors > (1ull << 24) || n_kv > (1ull << 24)) {
        err = path + ": unreasonable tensor/KV count";
        return false;
    }
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        if (!r.read_string(key, 1ull << 20)) {
            err = path + ": truncated GGUF metadata key";
            return false;
        }
        uint32_t type = 0;
        if (!r.read_u32(type)) {
            err = path + ": truncated GGUF metadata value type";
            return false;
        }
        if (type == 8) {  // STRING
            if (key == "general.architecture") {
                if (!r.read_string(arch)) {
                    err = path + ": truncated general.architecture";
                    return false;
                }
                return true;
            }
            if (!r.skip_string()) {
                err = path + ": truncated GGUF metadata string";
                return false;
            }
        } else if (type == 9) {  // ARRAY
            uint32_t elem_type = 0;
            uint64_t count = 0;
            if (!r.read_u32(elem_type) || !r.read_u64(count)) {
                err = path + ": truncated GGUF metadata array";
                return false;
            }
            if (elem_type == 8) {
                for (uint64_t e = 0; e < count; ++e) {
                    if (!r.skip_string()) {
                        err = path + ": truncated GGUF string array";
                        return false;
                    }
                }
            } else {
                const size_t es = gguf_scalar_size(elem_type);
                if (es == 0) {
                    err = path + ": unsupported GGUF array element type " +
                          std::to_string(elem_type);
                    return false;
                }
                if (count > (1ull << 38) / es || !r.skip(count * es)) {
                    err = path + ": invalid/truncated GGUF metadata array";
                    return false;
                }
            }
        } else {
            const size_t es = gguf_scalar_size(type);
            if (es == 0) {
                err = path + ": unsupported GGUF metadata type " +
                      std::to_string(type) + " for key " + key;
                return false;
            }
            if (!r.skip(es)) {
                err = path + ": truncated GGUF metadata value";
                return false;
            }
        }
    }
    err = path + ": general.architecture not found in GGUF header";
    return false;
}

bool detect_from_config_file(const std::string& cfg_path, ModelFamilyId& out,
                             std::string& err) {
    std::ifstream in(cfg_path, std::ios::binary);
    if (!in) {
        err = "cannot open " + cfg_path;
        return false;
    }
    std::string text((std::istreambuf_iterator<char>(in)),
                     std::istreambuf_iterator<char>());
    Json j;
    std::string perr;
    if (!parse_json(text, j, perr) || !j.is_object()) {
        err = "invalid config.json (" + cfg_path + "): " +
              (perr.empty() ? "expected JSON object" : perr);
        return false;
    }
    auto inspect = [&](auto& self, const Json& obj) -> bool {
        if (!obj.is_object()) return false;
        if (const Json* mt = obj.find("model_type"); mt && mt->is_string()) {
            const ModelFamilyId f = classify_tag(mt->s);
            if (f != ModelFamilyId::Unknown) {
                out = f;
                return true;
            }
        }
        if (const Json* arches = obj.find("architectures");
            arches && arches->is_array()) {
            for (const Json& a : arches->arr) {
                if (!a.is_string()) continue;
                const ModelFamilyId f = classify_tag(a.s);
                if (f != ModelFamilyId::Unknown) {
                    out = f;
                    return true;
                }
            }
        }
        if (const Json* tc = obj.find("text_config"); tc && tc->is_object())
            return self(self, *tc);
        return false;
    };
    if (inspect(inspect, j)) {
        err.clear();
        return true;
    }
    std::string desc;
    if (const Json* mt = j.find("model_type"); mt && mt->is_string())
        desc = " (model_type=" + mt->s + ")";
    err = "unrecognized model family in " + cfg_path + desc;
    return false;
}

bool detect_from_directory(const std::string& dir, ModelFamilyId& out,
                           std::string& err) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path cfg = fs::path(dir) / "config.json";
    if (fs::exists(cfg, ec) && fs::is_regular_file(cfg, ec)) {
        return detect_from_config_file(cfg.string(), out, err);
    }
    std::vector<std::string> preferred;
    std::vector<std::string> other;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end;
         it.increment(ec)) {
        if (!it->is_regular_file(ec)) continue;
        const std::string p = it->path().string();
        if (!ends_with_ci(p, ".gguf")) continue;
        const std::string name = it->path().filename().string();
        if (contains_ci(name, "mmproj") || contains_ci(name, "mtp") ||
            contains_ci(name, "dflash") || contains_ci(name, "drafter") ||
            contains_ci(name, "vision"))
            other.push_back(p);
        else
            preferred.push_back(p);
    }
    std::sort(preferred.begin(), preferred.end());
    std::sort(other.begin(), other.end());
    preferred.insert(preferred.end(), other.begin(), other.end());
    if (preferred.empty()) {
        err = "no config.json or .gguf model found in directory: " + dir;
        return false;
    }
    std::string last_err;
    for (const auto& gguf : preferred) {
        std::string arch;
        std::string gerr;
        if (!detect_gguf_architecture(gguf, arch, gerr)) {
            last_err = gerr;
            continue;
        }
        const ModelFamilyId f = classify_tag(arch);
        if (f != ModelFamilyId::Unknown) {
            out = f;
            err.clear();
            return true;
        }
        last_err = "unrecognized GGUF architecture '" + arch + "' in " + gguf;
    }
    err = last_err.empty() ? ("no compatible model found in directory: " + dir)
                           : last_err;
    return false;
}

bool has_space_or_ctrl(std::string_view text) {
    for (unsigned char c : text) {
        if (c <= 0x20 || c == 0x7f) return true;
    }
    return false;
}

bool parse_nonneg_int(std::string_view text, int64_t max_value, int64_t& out) {
    if (text.empty()) return false;
    int64_t v = 0;
    for (unsigned char c : text) {
        if (!std::isdigit(c)) return false;
        v = v * 10 + int64_t(c - '0');
        if (v > max_value) return false;
    }
    out = v;
    return true;
}

std::string resolve_build_dir(const std::string& self_argv0) {
    OptionRegistry reg;
    OptionSpec spec;
    spec.name = "citrus_build_dir";
    spec.env_var = "CITRUS_BUILD_DIR";
    spec.type = OptionType::String;
    spec.default_value = std::string("");
    spec.allow_empty = true;
    spec.description = "Sibling server binary directory override";
    std::string err;
    (void)reg.add_option(std::move(spec), &err);
    (void)reg.parse_env(err);
    const std::string env_dir = reg.get_string("citrus_build_dir");
    if (!env_dir.empty()) return env_dir;
    if (self_argv0.find('/') != std::string::npos) {
        const std::filesystem::path dir =
            std::filesystem::path(self_argv0).parent_path();
        return dir.empty() ? "." : dir.string();
    }
    // Invoked via PATH without a directory component: resolve the actual
    // executable path from /proc/self/exe so sibling servers are found.
    char exe_buf[4096];
    const ssize_t n = ::readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
    if (n > 0) {
        exe_buf[n] = '\0';
        const std::filesystem::path dir = std::filesystem::path(exe_buf).parent_path();
        if (!dir.empty()) return dir.string();
    }
    return ".";
}

std::string join_path(const std::string& dir, const std::string& name) {
    if (dir.empty()) return name;
    if (dir.back() == '/') return dir + name;
    return dir + "/" + name;
}

const char* server_binary_for(ModelFamilyId family) {
    switch (family) {
        case ModelFamilyId::Qwen4: return "citrus_server";
        case ModelFamilyId::Mistral5: return "citrus_m5_server";
        case ModelFamilyId::MuseGlimmer: return "citrus_mg_server";
        default: return "";
    }
}

std::string shell_quote(const std::string& s) {
    if (s.empty()) return "''";
    bool safe = true;
    for (unsigned char c : s) {
        if (!(std::isalnum(c) || c == '_' || c == '.' || c == '/' || c == '-' ||
              c == ':' || c == '=' || c == '@' || c == '%' || c == '+')) {
            safe = false;
            break;
        }
    }
    if (safe) return s;
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out.push_back(c);
    }
    out += "'";
    return out;
}

std::string join_command(const std::vector<std::string>& argv) {
    std::string out;
    for (size_t i = 0; i < argv.size(); ++i) {
        if (i) out.push_back(' ');
        out += shell_quote(argv[i]);
    }
    return out;
}

}  // namespace

const char* model_family_id_name(ModelFamilyId id) {
    switch (id) {
        case ModelFamilyId::Qwen4: return "qwen4";
        case ModelFamilyId::Mistral5: return "mistral5";
        case ModelFamilyId::MuseGlimmer: return "muse_glimmer";
        default: return "unknown";
    }
}

bool parse_model_family_id(std::string_view text, ModelFamilyId& out) {
    if (text == "qwen4") {
        out = ModelFamilyId::Qwen4;
        return true;
    }
    if (text == "mistral5") {
        out = ModelFamilyId::Mistral5;
        return true;
    }
    if (text == "muse_glimmer") {
        out = ModelFamilyId::MuseGlimmer;
        return true;
    }
    return false;
}

bool detect_model_family(const std::string& path, ModelFamilyId& out,
                         std::string& err) {
    std::error_code ec;
    if (path.empty()) {
        err = "model path is empty";
        return false;
    }
    const std::filesystem::path p(path);
    if (!std::filesystem::exists(p, ec)) {
        err = "model path not found: " + path;
        return false;
    }
    if (std::filesystem::is_directory(p, ec)) {
        return detect_from_directory(path, out, err);
    }
    if (ends_with_ci(path, ".json"))
        return detect_from_config_file(path, out, err);
    std::string arch;
    if (!detect_gguf_architecture(path, arch, err)) return false;
    const ModelFamilyId f = classify_tag(arch);
    if (f == ModelFamilyId::Unknown) {
        err = "unrecognized GGUF architecture '" + arch + "' in " + path;
        return false;
    }
    out = f;
    err.clear();
    return true;
}

bool parse_serve_args(const std::vector<std::string>& args, ServeRequest& out,
                      std::string& err) {
    out = ServeRequest{};
    bool end_of_flags = false;
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string& arg = args[i];
        if (end_of_flags) {
            out.extra_family_args.push_back(arg);
            continue;
        }
        if (arg == "--") {
            end_of_flags = true;
            continue;
        }
        if (arg.rfind("--", 0) != 0) {
            if (out.model_path.empty()) {
                out.model_path = arg;
            } else {
                err = "unexpected positional argument '" + arg + "'";
                return false;
            }
            continue;
        }
        std::string flag = arg;
        std::string inline_value;
        bool has_inline = false;
        const size_t eq = arg.find('=');
        if (eq != std::string::npos) {
            flag = arg.substr(0, eq);
            inline_value = arg.substr(eq + 1);
            has_inline = true;
        }
        auto need_value = [&](std::string& value) -> bool {
            if (has_inline) {
                value = inline_value;
                return true;
            }
            if (i + 1 >= args.size()) {
                err = "option " + flag + " requires a value";
                return false;
            }
            value = args[++i];
            return true;
        };
        if (flag == "--dry-run-dispatch") {
            if (has_inline) {
                err = "option --dry-run-dispatch does not accept a value";
                return false;
            }
            out.dry_run_dispatch = true;
            continue;
        }
        std::string value;
        if (flag == "--host") {
            if (!need_value(value)) return false;
            if (!http_security::header_value_safe(value) ||
                has_space_or_ctrl(value)) {
                err = "--host must be a non-empty safe value";
                return false;
            }
            out.has_host = true;
            out.host = value;
        } else if (flag == "--port") {
            if (!need_value(value)) return false;
            int64_t v = 0;
            if (!parse_nonneg_int(value, 65535, v)) {
                err = "invalid --port: " + value;
                return false;
            }
            out.has_port = true;
            out.port = int(v);
        } else if (flag == "--max-seq-len" || flag == "--max-ctx") {
            if (!need_value(value)) return false;
            int64_t v = 0;
            if (!parse_nonneg_int(value, 16777216, v) || v <= 0) {
                err = "invalid --max-seq-len: " + value;
                return false;
            }
            out.has_max_seq_len = true;
            out.max_seq_len = int(v);
        } else if (flag == "--vram-cap-mib") {
            if (!need_value(value)) return false;
            int64_t v = 0;
            if (!parse_nonneg_int(value, 1048576, v)) {
                err = "invalid --vram-cap-mib: " + value;
                return false;
            }
            out.has_vram_cap_mib = true;
            out.vram_cap_mib = int(v);
        } else if (flag == "--vram-budget-mib") {
            if (!need_value(value)) return false;
            int64_t v = 0;
            if (!parse_nonneg_int(value, 1048576, v)) {
                err = "invalid --vram-budget-mib: " + value;
                return false;
            }
            out.has_vram_budget_mib = true;
            out.vram_budget_mib = int(v);
        } else if (flag == "--api-key") {
            if (!need_value(value)) return false;
            out.has_api_key = true;
            out.api_key = value;
        } else if (flag == "--image-root") {
            if (!need_value(value)) return false;
            out.has_image_root = true;
            out.image_root = value;
        } else if (flag == "--cors-origin") {
            if (!need_value(value)) return false;
            if (!value.empty() &&
                (!http_security::header_value_safe(value) ||
                 has_space_or_ctrl(value))) {
                err = "--cors-origin must be a safe non-empty header value";
                return false;
            }
            out.has_cors_origin = true;
            out.cors_origin = value;
        } else if (flag == "--allow-host") {
            if (!need_value(value)) return false;
            if (!http_security::header_value_safe(value) ||
                has_space_or_ctrl(value)) {
                err = "--allow-host must be a safe non-empty host value";
                return false;
            }
            out.allow_hosts.push_back(value);
        } else if (flag == "--family") {
            if (!need_value(value)) return false;
            ModelFamilyId fam = ModelFamilyId::Unknown;
            if (!parse_model_family_id(value, fam)) {
                err = "invalid --family '" + value +
                      "' (expected qwen4|mistral5|muse_glimmer)";
                return false;
            }
            out.family_override = fam;
        } else {
            err = "unknown option '" + flag + "'";
            return false;
        }
    }
    if (out.model_path.empty()) {
        err = "model path is required (usage: citrus serve <model> [options])";
        return false;
    }
    err.clear();
    return true;
}

bool parse_serve_args(int argc, const char* const* argv, ServeRequest& out,
                      std::string& err) {
    std::vector<std::string> args;
    if (argc > 0) {
        args.reserve(static_cast<size_t>(argc));
        for (int i = 0; i < argc; ++i) {
            if (argv && argv[i]) args.emplace_back(argv[i]);
        }
    }
    return parse_serve_args(args, out, err);
}

bool build_serve_dispatch(const ServeRequest& req, const std::string& self_argv0,
                          ServeDispatchPlan& plan, std::string& err) {
    plan = ServeDispatchPlan{};
    if (req.model_path.empty()) {
        err = "model path is required";
        return false;
    }
    ModelFamilyId family = req.family_override;
    if (family == ModelFamilyId::Unknown) {
        if (!detect_model_family(req.model_path, family, err)) return false;
    }
    if (family == ModelFamilyId::Unknown) {
        err = "could not detect model family for: " + req.model_path;
        return false;
    }
    const char* bin_name = server_binary_for(family);
    if (!bin_name || bin_name[0] == '\0') {
        err = "unsupported model family";
        return false;
    }
    const std::string build_dir = resolve_build_dir(self_argv0);
    plan.family = family;
    plan.family_id = model_family_id_name(family);
    plan.server_binary = join_path(build_dir, bin_name);
    plan.argv.clear();
    plan.argv.push_back(plan.server_binary);
    plan.argv.push_back("--model");
    plan.argv.push_back(req.model_path);
    if (req.has_host) {
        plan.argv.push_back("--host");
        plan.argv.push_back(req.host);
    }
    if (req.has_port) {
        plan.argv.push_back("--port");
        plan.argv.push_back(std::to_string(req.port));
    }
    if (req.has_max_seq_len) {
        plan.argv.push_back(family == ModelFamilyId::Qwen4 ? "--max-seq-len"
                                                           : "--max-ctx");
        plan.argv.push_back(std::to_string(req.max_seq_len));
    }
    if (req.has_vram_cap_mib) {
        const std::string v = std::to_string(req.vram_cap_mib);
        plan.argv.push_back("--vram-cap-mib");
        plan.argv.push_back(v);
        plan.env_overrides.emplace_back("CITRUS_VRAM_CAP_MIB", v);
    }
    if (req.has_vram_budget_mib) {
        const std::string v = std::to_string(req.vram_budget_mib);
        plan.argv.push_back("--vram-budget-mib");
        plan.argv.push_back(v);
        plan.env_overrides.emplace_back("CITRUS_VRAM_BUDGET_MIB", v);
    }
    if (req.has_api_key) {
        plan.argv.push_back("--api-key");
        plan.argv.push_back(req.api_key);
    }
    if (req.has_image_root) {
        plan.argv.push_back("--image-root");
        plan.argv.push_back(req.image_root);
    }
    if (req.has_cors_origin) {
        plan.argv.push_back("--cors-origin");
        plan.argv.push_back(req.cors_origin);
    }
    for (const auto& ah : req.allow_hosts) {
        plan.argv.push_back("--allow-host");
        plan.argv.push_back(ah);
    }
    for (const auto& extra : req.extra_family_args) {
        plan.argv.push_back(extra);
    }
    err.clear();
    return true;
}

Json serve_dispatch_json(const ServeDispatchPlan& plan) {
    Json root = Json::object();
    root.set("family", Json::str(plan.family_id));
    root.set("family_id", Json::str(plan.family_id));
    root.set("binary", Json::str(plan.server_binary));
    Json argv = Json::array();
    for (const auto& a : plan.argv) argv.push_back(Json::str(a));
    root.set("argv", std::move(argv));
    root.set("command", Json::str(join_command(plan.argv)));
    Json env = Json::object();
    for (const auto& kv : plan.env_overrides)
        env.set(kv.first, Json::str(kv.second));
    root.set("env", std::move(env));
    return root;
}

std::string format_serve_dispatch_text(const ServeDispatchPlan& plan) {
    std::string out;
    out += "family=" + plan.family_id + "\n";
    out += "binary=" + plan.server_binary + "\n";
    out += "command=" + join_command(plan.argv) + "\n";
    for (const auto& kv : plan.env_overrides) {
        out += "env " + kv.first + "=" + kv.second + "\n";
    }
    return out;
}

std::string format_serve_dispatch_json(const ServeDispatchPlan& plan) {
    return dump_json(serve_dispatch_json(plan));
}

int run_serve_dispatch(const ServeRequest& req, const std::string& self_argv0,
                       std::string& err) {
    ServeDispatchPlan plan;
    if (!build_serve_dispatch(req, self_argv0, plan, err)) return 2;
    if (req.dry_run_dispatch) {
        const std::string json = format_serve_dispatch_json(plan);
        std::printf("%s\n", json.c_str());
        std::fflush(stdout);
        err.clear();
        return 0;
    }
    if (::access(plan.server_binary.c_str(), X_OK) != 0) {
        err = "server binary not executable: " + plan.server_binary + " (" +
              std::strerror(errno) + ")";
        return 127;
    }
    for (const auto& kv : plan.env_overrides) {
        ::setenv(kv.first.c_str(), kv.second.c_str(), 1);
    }
    std::vector<char*> cargv;
    cargv.reserve(plan.argv.size() + 1);
    for (auto& s : plan.argv) cargv.push_back(s.data());
    cargv.push_back(nullptr);
    ::execv(plan.server_binary.c_str(), cargv.data());
    err = "execv " + plan.server_binary + " failed: " + std::strerror(errno);
    return 127;
}

}  // namespace q4::server
