#include "format/safetensors.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace q4 {
namespace {

class JsonCursor {
public:
    JsonCursor(const char* p, const char* end) : p_(p), end_(end) {}

    void skip_ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\n' || *p_ == '\r' || *p_ == '\t')) ++p_;
    }
    bool consume(char c) {
        skip_ws();
        if (p_ < end_ && *p_ == c) {
            ++p_;
            return true;
        }
        return false;
    }
    bool parse_string(std::string& out) {
        skip_ws();
        if (p_ >= end_ || *p_ != '"') return false;
        ++p_;
        out.clear();
        while (p_ < end_) {
            char c = *p_++;
            if (c == '"') return true;
            if (c == '\\') {
                if (p_ >= end_) return false;
                char e = *p_++;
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
                        if (end_ - p_ < 4) return false;
                        unsigned v = 0;
                        for (int i = 0; i < 4; ++i) {
                            char h = p_[i];
                            v <<= 4;
                            if (h >= '0' && h <= '9') v |= unsigned(h - '0');
                            else if (h >= 'a' && h <= 'f') v |= unsigned(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') v |= unsigned(h - 'A' + 10);
                            else return false;
                        }
                        p_ += 4;
                        if (v < 0x80) out.push_back(char(v));
                        else out.push_back('?');
                        break;
                    }
                    default: return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }
    bool parse_i64(int64_t& out) {
        skip_ws();
        bool neg = false;
        if (p_ < end_ && *p_ == '-') { neg = true; ++p_; }
        if (p_ >= end_ || *p_ < '0' || *p_ > '9') return false;
        uint64_t v = 0;
        while (p_ < end_ && *p_ >= '0' && *p_ <= '9') {
            uint64_t d = uint64_t(*p_ - '0');
            if (v > (UINT64_MAX - d) / 10) return false;
            v = v * 10 + d;
            ++p_;
        }
        // Reject fractional/exponent for integer fields.
        if (p_ < end_ && (*p_ == '.' || *p_ == 'e' || *p_ == 'E')) return false;
        out = neg ? -int64_t(v) : int64_t(v);
        return true;
    }
    bool skip_value(int depth = 0) {
        if (depth > 32) return false;
        skip_ws();
        if (p_ >= end_) return false;
        char c = *p_;
        if (c == '"') {
            std::string tmp;
            return parse_string(tmp);
        }
        if (c == '{') {
            ++p_;
            skip_ws();
            if (p_ < end_ && *p_ == '}') { ++p_; return true; }
            while (true) {
                std::string key;
                if (!parse_string(key)) return false;
                if (!consume(':')) return false;
                if (!skip_value(depth + 1)) return false;
                skip_ws();
                if (p_ < end_ && *p_ == ',') { ++p_; continue; }
                if (p_ < end_ && *p_ == '}') { ++p_; return true; }
                return false;
            }
        }
        if (c == '[') {
            ++p_;
            skip_ws();
            if (p_ < end_ && *p_ == ']') { ++p_; return true; }
            while (true) {
                if (!skip_value(depth + 1)) return false;
                skip_ws();
                if (p_ < end_ && *p_ == ',') { ++p_; continue; }
                if (p_ < end_ && *p_ == ']') { ++p_; return true; }
                return false;
            }
        }
        if (c == 't' && end_ - p_ >= 4 && std::memcmp(p_, "true", 4) == 0) { p_ += 4; return true; }
        if (c == 'f' && end_ - p_ >= 5 && std::memcmp(p_, "false", 5) == 0) { p_ += 5; return true; }
        if (c == 'n' && end_ - p_ >= 4 && std::memcmp(p_, "null", 4) == 0) { p_ += 4; return true; }
        // Number.
        if (c == '-' || (c >= '0' && c <= '9')) {
            ++p_;
            while (p_ < end_) {
                char d = *p_;
                if ((d >= '0' && d <= '9') || d == '.' || d == 'e' || d == 'E' || d == '+' || d == '-') ++p_;
                else break;
            }
            return true;
        }
        return false;
    }

private:
    const char* p_;
    const char* end_;
};

uint64_t dtype_size(std::string_view dt) {
    if (dt == "F16" || dt == "I16" || dt == "BF16") return 2;
    if (dt == "I32" || dt == "F32") return 4;
    if (dt == "I64" || dt == "F64") return 8;
    if (dt == "U8" || dt == "I8" || dt == "BOOL") return 1;
    return 0;
}

}  // namespace

SafetensorsFile::~SafetensorsFile() {
    if (map_ && map_ != MAP_FAILED) munmap(map_, size_);
    if (fd_ >= 0) close(fd_);
}

bool SafetensorsFile::open(const std::string& path, int shard_index, std::string& err) {
    path_ = path;
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        err = "open(" + path + ") failed: " + std::strerror(errno);
        return false;
    }
    struct stat st {};
    if (fstat(fd_, &st) != 0) {
        err = "fstat(" + path + ") failed: " + std::strerror(errno);
        return false;
    }
    if (st.st_size < 8) {
        err = "safetensors shard too small: " + path;
        return false;
    }
    size_ = size_t(st.st_size);
    map_ = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (map_ == MAP_FAILED) {
        map_ = nullptr;
        err = "mmap(" + path + ") failed: " + std::strerror(errno);
        return false;
    }
    const char* base = reinterpret_cast<const char*>(map_);
    uint64_t header_len = 0;
    std::memcpy(&header_len, base, 8);
    if (header_len == 0 || header_len > size_ - 8 || header_len > (1ull << 30)) {
        err = "invalid safetensors header length in " + path;
        return false;
    }
    data_base_ = 8 + header_len;
    JsonCursor cur(base + 8, base + 8 + header_len);
    if (!cur.consume('{')) {
        err = "header JSON does not start with object: " + path;
        return false;
    }
    std::string key;
    cur.skip_ws();
    bool first = true;
    while (true) {
        cur.skip_ws();
        if (cur.consume('}')) break;
        if (!first) {
            if (!cur.consume(',')) {
                err = "expected ',' in header: " + path;
                return false;
            }
        }
        first = false;
        if (!cur.parse_string(key)) {
            err = "expected key string in header: " + path;
            return false;
        }
        if (!cur.consume(':')) {
            err = "expected ':' in header: " + path;
            return false;
        }
        if (key == "__metadata__") {
            if (!cur.skip_value()) {
                err = "failed skipping __metadata__: " + path;
                return false;
            }
            continue;
        }
        TensorView tv;
        tv.name = key;
        tv.shard_index = shard_index;
        if (!cur.consume('{')) {
            err = "expected tensor object for " + key;
            return false;
        }
        bool have_dtype = false, have_shape = false, have_offsets = false;
        cur.skip_ws();
        bool tfirst = true;
        while (true) {
            cur.skip_ws();
            if (cur.consume('}')) break;
            if (!tfirst) {
                if (!cur.consume(',')) {
                    err = "expected ',' in tensor object: " + key;
                    return false;
                }
            }
            tfirst = false;
            std::string field;
            if (!cur.parse_string(field) || !cur.consume(':')) {
                err = "malformed tensor field in " + key;
                return false;
            }
            if (field == "dtype") {
                if (!cur.parse_string(tv.dtype)) return false;
                have_dtype = true;
            } else if (field == "shape") {
                if (!cur.consume('[')) return false;
                tv.shape.clear();
                cur.skip_ws();
                if (!cur.consume(']')) {
                    while (true) {
                        int64_t v = 0;
                        if (!cur.parse_i64(v) || v < 0) return false;
                        tv.shape.push_back(v);
                        cur.skip_ws();
                        if (cur.consume(']')) break;
                        if (!cur.consume(',')) return false;
                    }
                }
                have_shape = true;
            } else if (field == "data_offsets") {
                if (!cur.consume('[')) return false;
                int64_t a = 0, b = 0;
                if (!cur.parse_i64(a) || !cur.consume(',') || !cur.parse_i64(b) || !cur.consume(']')) return false;
                if (a < 0 || b < a) return false;
                tv.data_begin = data_base_ + uint64_t(a);
                tv.data_end = data_base_ + uint64_t(b);
                have_offsets = true;
            } else {
                if (!cur.skip_value()) return false;
            }
        }
        if (!have_dtype || !have_shape || !have_offsets) {
            err = "tensor missing dtype/shape/data_offsets: " + key;
            return false;
        }
        uint64_t es = dtype_size(tv.dtype);
        if (es == 0) {
            err = "unsupported dtype " + tv.dtype + " for " + key;
            return false;
        }
        uint64_t count = 1;
        for (int64_t d : tv.shape) {
            if (d < 0 || (uint64_t(d) != 0 && count > UINT64_MAX / uint64_t(d))) {
                err = "shape overflow for " + key;
                return false;
            }
            count *= uint64_t(d);
        }
        uint64_t bytes = count * es;
        if (tv.data_end - tv.data_begin != bytes) {
            err = "byte size mismatch for " + key;
            return false;
        }
        if (tv.data_end > size_) {
            err = "tensor exceeds shard size: " + key;
            return false;
        }
        tv.data = reinterpret_cast<const uint8_t*>(map_) + tv.data_begin;
        // Store tensor bytes relative to file; data_begin/end are absolute.
        tv.shard_file_offset_mod16 = int(tv.data_begin & 15u);
        tensors_.push_back(std::move(tv));
    }
    cur.skip_ws();
    if (cur.skip_value()) {
        // Extra tokens are unexpected but do not invalidate parsed tensors;
        // header parsers in the wild sometimes leave padding. Accept.
    }
    return true;
}

bool SafetensorsCollection::open_dir(const std::string& dir, std::string& err) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::exists(dir, ec) || !fs::is_directory(dir, ec)) {
        err = "model directory not found: " + dir;
        return false;
    }
    std::vector<fs::path> shards;
    for (const auto& ent : fs::directory_iterator(dir, ec)) {
        if (ec) {
            err = "directory_iterator failed for " + dir + ": " + ec.message();
            return false;
        }
        if (!ent.is_regular_file()) continue;
        std::string fn = ent.path().filename().string();
        if (fn.size() > 12 && fn.rfind("model-", 0) == 0 && fn.substr(fn.size() - 12) == ".safetensors") {
            shards.push_back(ent.path());
        }
    }
    std::sort(shards.begin(), shards.end());
    if (shards.empty()) {
        // Single-file safetensors dirs (e.g. DFlash2 draft model.safetensors).
        const fs::path single = fs::path(dir) / "model.safetensors";
        if (fs::exists(single, ec) && fs::is_regular_file(single, ec))
            shards.push_back(single);
    }
    if (shards.empty()) {
        err = "no model-*.safetensors shards in " + dir;
        return false;
    }
    for (size_t i = 0; i < shards.size(); ++i) {
        auto f = std::make_unique<SafetensorsFile>();
        if (!f->open(shards[i].string(), int(i), err)) return false;
        for (const auto& tv : f->tensors()) {
            auto [it, inserted] = map_.emplace(tv.name, &tv);
            if (!inserted) {
                err = "duplicate tensor name across shards: " + tv.name;
                return false;
            }
        }
        files_.push_back(std::move(f));
    }
    return true;
}

const TensorView* SafetensorsCollection::find(std::string_view name) const {
    auto it = map_.find(std::string(name));
    return it == map_.end() ? nullptr : it->second;
}

const TensorView& SafetensorsCollection::require(std::string_view name, std::string& err, bool& ok) const {
    static const TensorView empty{};
    const TensorView* tv = find(name);
    if (!tv) {
        err = "missing tensor: " + std::string(name);
        ok = false;
        return empty;
    }
    ok = true;
    return *tv;
}

}  // namespace q4
