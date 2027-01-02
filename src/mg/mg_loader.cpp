#include "mg/mg_loader.h"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace mg {

namespace {

inline uint64_t align_up(uint64_t v, uint64_t a) {
    if (a <= 1) return v;
    return (v + a - 1) / a * a;
}

size_t scalar_size(uint32_t t) {
    switch (t) {
        case KV_U8: case KV_I8: case KV_BOOL: return 1;
        case KV_U16: case KV_I16: return 2;
        case KV_U32: case KV_I32: case KV_F32: return 4;
        case KV_U64: case KV_I64: case KV_F64: return 8;
        default: return 0;
    }
}

struct Cursor {
    const uint8_t* base = nullptr;
    size_t size = 0;
    size_t pos = 0;

    bool need(size_t n) {
        if (n > size || pos > size - n) return false;
        return true;
    }
    uint8_t u8() { return base[pos++]; }
    uint16_t u16() {
        uint16_t v;
        std::memcpy(&v, base + pos, 2);
        pos += 2;
        return v;
    }
    uint32_t u32() {
        uint32_t v;
        std::memcpy(&v, base + pos, 4);
        pos += 4;
        return v;
    }
    uint64_t u64() {
        uint64_t v;
        std::memcpy(&v, base + pos, 8);
        pos += 8;
        return v;
    }
    std::string str() {
        const uint64_t n = u64();
        if (n > size || pos > size - size_t(n)) throw std::runtime_error("truncated GGUF string");
        std::string s(reinterpret_cast<const char*>(base + pos), size_t(n));
        pos += size_t(n);
        return s;
    }
};

}  // namespace

MgGgufFile::MgGgufFile() = default;

MgGgufFile::~MgGgufFile() { close(); }

MgGgufFile::MgGgufFile(MgGgufFile&& o) noexcept { *this = std::move(o); }

MgGgufFile& MgGgufFile::operator=(MgGgufFile&& o) noexcept {
    if (this != &o) {
        close();
        path_ = std::move(o.path_);
        fd_ = o.fd_;
        map_ = o.map_;
        file_size_ = o.file_size_;
        header_end_ = o.header_end_;
        data_base_ = o.data_base_;
        alignment_ = o.alignment_;
        version_ = o.version_;
        declared_tensors_ = o.declared_tensors_;
        declared_kvs_ = o.declared_kvs_;
        arch_ = std::move(o.arch_);
        kvs_ = std::move(o.kvs_);
        tensors_ = std::move(o.tensors_);
        index_ = std::move(o.index_);
        o.fd_ = -1;
        o.map_ = nullptr;
    }
    return *this;
}

void MgGgufFile::close() {
    if (map_ && map_ != MAP_FAILED) {
        munmap(const_cast<uint8_t*>(map_), file_size_);
    }
    map_ = nullptr;
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    kvs_.clear();
    tensors_.clear();
    index_.clear();
    arch_.clear();
    file_size_ = 0;
    header_end_ = 0;
    data_base_ = 0;
    path_.clear();
}

bool MgGgufFile::open(const std::string& path, std::string& err) {
    close();
    path_ = path;
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        err = "open failed: " + path + ": " + std::strerror(errno);
        return false;
    }
    struct stat st;
    if (fstat(fd_, &st) != 0) {
        err = "fstat failed: " + std::string(std::strerror(errno));
        close();
        return false;
    }
    file_size_ = uint64_t(st.st_size);
    void* m = mmap(nullptr, size_t(file_size_), PROT_READ, MAP_SHARED, fd_, 0);
    if (m == MAP_FAILED) {
        err = "mmap failed: " + std::string(std::strerror(errno));
        close();
        return false;
    }
    map_ = static_cast<const uint8_t*>(m);
    // Advise random for header? Header is small; leave defaults.
    try {
        Cursor c{map_, size_t(file_size_), 0};
        if (!c.need(24)) throw std::runtime_error("file too small");
        const uint32_t magic = c.u32();
        if (magic != 0x46554747u) throw std::runtime_error("bad GGUF magic");
        version_ = c.u32();
        if (version_ != 3 && version_ != 2) {
            throw std::runtime_error("unsupported GGUF version " + std::to_string(version_));
        }
        declared_tensors_ = c.u64();
        declared_kvs_ = c.u64();

        kvs_.reserve(size_t(std::min<uint64_t>(declared_kvs_, 4096)));
        for (uint64_t i = 0; i < declared_kvs_; ++i) {
            std::string key = c.str();
            if (!c.need(4)) throw std::runtime_error("truncated KV type");
            const uint32_t type = c.u32();
            MgKv kv;
            kv.type = type;
            auto read_scalar = [&](uint32_t t) -> int64_t {
                const size_t sz = scalar_size(t);
                if (!c.need(sz)) throw std::runtime_error("truncated KV scalar");
                switch (t) {
                    case KV_U8: return int64_t(c.u8());
                    case KV_I8: return int64_t(int8_t(c.u8()));
                    case KV_U16: return int64_t(c.u16());
                    case KV_I16: return int64_t(int16_t(c.u16()));
                    case KV_U32: return int64_t(c.u32());
                    case KV_I32: return int64_t(int32_t(c.u32()));
                    case KV_BOOL: return int64_t(c.u8() != 0);
                    case KV_U64: return int64_t(c.u64());
                    case KV_I64: return c.u64();
                    default: throw std::runtime_error("not an integer scalar");
                }
            };
            auto read_float = [&](uint32_t t) -> double {
                if (t == KV_F32) {
                    if (!c.need(4)) throw std::runtime_error("truncated KV f32");
                    const uint32_t bits = c.u32();
                    float f;
                    std::memcpy(&f, &bits, 4);
                    return double(f);
                }
                if (t == KV_F64) {
                    if (!c.need(8)) throw std::runtime_error("truncated KV f64");
                    const uint64_t bits = c.u64();
                    double d;
                    std::memcpy(&d, &bits, 8);
                    return d;
                }
                throw std::runtime_error("not a float scalar");
            };

            if (type == KV_STR) {
                kv.str = c.str();
            } else if (type == KV_ARR) {
                kv.is_array = true;
                if (!c.need(4)) throw std::runtime_error("truncated KV array type");
                kv.elem_type = c.u32();
                if (!c.need(8)) throw std::runtime_error("truncated KV array count");
                kv.count = c.u64();
                if (kv.count > 100000000ull) throw std::runtime_error("implausible KV array");
                const uint32_t et = kv.elem_type;
                if (et == KV_STR) {
                    kv.strs.reserve(size_t(kv.count));
                    for (uint64_t j = 0; j < kv.count; ++j) kv.strs.push_back(c.str());
                } else if (et == KV_F32 || et == KV_F64) {
                    kv.floats.reserve(size_t(kv.count));
                    for (uint64_t j = 0; j < kv.count; ++j) kv.floats.push_back(read_float(et));
                } else if (scalar_size(et) > 0) {
                    kv.ints.reserve(size_t(kv.count));
                    for (uint64_t j = 0; j < kv.count; ++j) kv.ints.push_back(read_scalar(et));
                } else {
                    throw std::runtime_error("unsupported KV array element type " +
                                             std::to_string(et));
                }
            } else if (type == KV_F32 || type == KV_F64) {
                kv.floats.push_back(read_float(type));
            } else if (scalar_size(type) > 0) {
                kv.ints.push_back(read_scalar(type));
            } else {
                throw std::runtime_error("unsupported KV type " + std::to_string(type));
            }
            kvs_.emplace(std::move(key), std::move(kv));
        }

        // general.alignment overrides the 16-byte default if present.
        alignment_ = 16;
        if (const MgKv* a = find_kv("general.alignment")) {
            if (a->is_int() && !a->ints.empty() && a->ints[0] > 0) {
                alignment_ = uint32_t(a->ints[0]);
            }
        }
        if (const MgKv* arch = find_kv("general.architecture")) {
            if (arch->is_str()) arch_ = arch->str;
        }

        tensors_.reserve(size_t(std::min<uint64_t>(declared_tensors_, 4096)));
        for (uint64_t i = 0; i < declared_tensors_; ++i) {
            MgTensor t;
            t.name = c.str();
            if (!c.need(4)) throw std::runtime_error("truncated tensor ndims");
            const uint32_t nd = c.u32();
            if (nd < 1 || nd > 8) throw std::runtime_error("bad tensor ndims");
            t.dims.resize(nd);
            if (!c.need(8 * size_t(nd))) throw std::runtime_error("truncated tensor dims");
            for (uint32_t d = 0; d < nd; ++d) t.dims[d] = c.u64();
            if (!c.need(4 + 8)) throw std::runtime_error("truncated tensor record");
            t.type = c.u32();
            t.offset = c.u64();
            tensors_.push_back(std::move(t));
        }
        header_end_ = c.pos;
        data_base_ = align_up(header_end_, alignment_);
        if (data_base_ > file_size_) throw std::runtime_error("data base beyond EOF");

        // Compute byte sizes and validate bounds.
        for (auto& t : tensors_) {
            if (!type_supported(t.type)) {
                throw std::runtime_error("unsupported ggml type " + std::to_string(t.type) +
                                         " for tensor " + t.name);
            }
            const uint64_t rb = row_bytes(t.type, t.ne0());
            uint64_t rows = 1;
            for (size_t d = 1; d < t.dims.size(); ++d) rows *= t.dims[d];
            if (rows != 0 && rb > (UINT64_MAX / rows)) {
                throw std::runtime_error("tensor size overflow: " + t.name);
            }
            t.nbytes = rb * rows;
            if (t.offset > file_size_ - data_base_ ||
                t.nbytes > (file_size_ - data_base_) - t.offset) {
                throw std::runtime_error("tensor out of file bounds: " + t.name);
            }
            t.data = map_ + data_base_ + t.offset;
            index_[t.name] = index_.size();
        }
        err.clear();
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        close();
        return false;
    }
}

const MgTensor* MgGgufFile::find(std::string_view name) const {
    auto it = index_.find(std::string(name));
    if (it == index_.end()) return nullptr;
    return &tensors_[it->second];
}

const MgKv* MgGgufFile::find_kv(std::string_view key) const {
    auto it = kvs_.find(std::string(key));
    return it == kvs_.end() ? nullptr : &it->second;
}

bool MgGgufFile::get_u64(std::string_view key, uint64_t& out) const {
    const MgKv* kv = find_kv(key);
    if (!kv || !kv->is_int() || kv->ints.empty()) return false;
    out = uint64_t(kv->ints[0]);
    return true;
}

bool MgGgufFile::get_i64(std::string_view key, int64_t& out) const {
    const MgKv* kv = find_kv(key);
    if (!kv || !kv->is_int() || kv->ints.empty()) return false;
    out = kv->ints[0];
    return true;
}

bool MgGgufFile::get_f64(std::string_view key, double& out) const {
    const MgKv* kv = find_kv(key);
    if (!kv) return false;
    if (kv->is_float() && !kv->floats.empty()) {
        out = kv->floats[0];
        return true;
    }
    if (kv->is_int() && !kv->ints.empty()) {
        out = double(kv->ints[0]);
        return true;
    }
    return false;
}

bool MgGgufFile::get_bool(std::string_view key, bool& out) const {
    const MgKv* kv = find_kv(key);
    if (!kv || !kv->is_int() || kv->ints.empty()) return false;
    out = kv->ints[0] != 0;
    return true;
}

bool MgGgufFile::get_string(std::string_view key, std::string& out) const {
    const MgKv* kv = find_kv(key);
    if (!kv || !kv->is_str()) return false;
    out = kv->str;
    return true;
}

bool MgGgufFile::get_i64_array(std::string_view key, std::vector<int64_t>& out) const {
    const MgKv* kv = find_kv(key);
    if (!kv || !kv->is_array || !kv->floats.empty() || !kv->strs.empty()) return false;
    out = kv->ints;
    return true;
}

bool MgGgufFile::get_bool_array(std::string_view key, std::vector<uint8_t>& out) const {
    const MgKv* kv = find_kv(key);
    if (!kv || !kv->is_array || kv->elem_type != KV_BOOL) return false;
    out.resize(kv->ints.size());
    for (size_t i = 0; i < kv->ints.size(); ++i) out[i] = uint8_t(kv->ints[i] != 0);
    return true;
}

}  // namespace mg
