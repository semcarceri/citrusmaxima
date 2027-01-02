#pragma once
// Clean-room GGUF v3 mmap reader for Muse Glimmer 1.5 / DFlash-2.
// Signed/unsigned helper types follow the GGUF v3 specification. Data-base
// alignment defaults to 16 bytes (the Muse Glimmer GGUF header end 13,124,088
// requires align16, NOT align32).
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "mg/mg_quant.h"

namespace mg {

enum GgufKvType : uint32_t {
    KV_U8 = 0,
    KV_I8 = 1,
    KV_U16 = 2,
    KV_I16 = 3,
    KV_U32 = 4,
    KV_I32 = 5,
    KV_F32 = 6,
    KV_BOOL = 7,
    KV_STR = 8,
    KV_ARR = 9,
    KV_U64 = 10,
    KV_I64 = 11,
    KV_F64 = 12,
};

struct MgKv {
    uint32_t type = 0;
    uint32_t elem_type = 0;
    uint64_t count = 0;
    bool is_array = false;
    std::string str;
    std::vector<int64_t> ints;
    std::vector<double> floats;
    std::vector<std::string> strs;

    bool is_str() const { return !is_array && type == KV_STR; }
    bool is_int() const {
        return !is_array && (type <= KV_I32 || type == KV_BOOL || type == KV_U64 ||
                             type == KV_I64);
    }
    bool is_float() const {
        return !is_array && (type == KV_F32 || type == KV_F64);
    }
};

struct MgTensor {
    std::string name;
    std::vector<uint64_t> dims;  // dims[0] = ne0 (contiguous), dims[1] = ne1 (rows)...
    uint32_t type = 0;
    uint64_t offset = 0;   // relative to data_base
    uint64_t nbytes = 0;
    const uint8_t* data = nullptr;  // mmap pointer (data_base + offset)

    uint64_t ne0() const { return dims.empty() ? 0 : dims[0]; }
    uint64_t ne1() const { return dims.size() < 2 ? 1 : dims[1]; }
    uint64_t ne2() const { return dims.size() < 3 ? 1 : dims[2]; }
    uint64_t ne3() const { return dims.size() < 4 ? 1 : dims[3]; }
    uint64_t rows() const {
        uint64_t r = 1;
        for (size_t i = 1; i < dims.size(); ++i) r *= dims[i];
        return r;
    }
    uint64_t cols() const { return ne0(); }
    uint64_t elems() const { return ne0() * rows(); }
};

class MgGgufFile {
public:
    MgGgufFile();
    ~MgGgufFile();
    MgGgufFile(const MgGgufFile&) = delete;
    MgGgufFile& operator=(const MgGgufFile&) = delete;
    MgGgufFile(MgGgufFile&&) noexcept;
    MgGgufFile& operator=(MgGgufFile&&) noexcept;

    bool open(const std::string& path, std::string& err);
    void close();

    bool opened() const { return map_ != nullptr; }
    const std::string& path() const { return path_; }
    uint64_t file_size() const { return file_size_; }
    uint64_t header_end() const { return header_end_; }
    uint64_t data_base() const { return data_base_; }
    uint32_t alignment() const { return alignment_; }
    uint32_t gguf_version() const { return version_; }
    uint64_t declared_tensor_count() const { return declared_tensors_; }
    uint64_t declared_kv_count() const { return declared_kvs_; }
    const std::string& architecture() const { return arch_; }

    const std::vector<MgTensor>& tensors() const { return tensors_; }
    const MgTensor* find(std::string_view name) const;
    const MgKv* find_kv(std::string_view key) const;
    const std::unordered_map<std::string, MgKv>& kvs() const { return kvs_; }

    bool has_kv(std::string_view key) const { return find_kv(key) != nullptr; }
    bool get_u64(std::string_view key, uint64_t& out) const;
    bool get_i64(std::string_view key, int64_t& out) const;
    bool get_f64(std::string_view key, double& out) const;
    bool get_bool(std::string_view key, bool& out) const;
    bool get_string(std::string_view key, std::string& out) const;
    bool get_i64_array(std::string_view key, std::vector<int64_t>& out) const;
    bool get_bool_array(std::string_view key, std::vector<uint8_t>& out) const;

private:
    std::string path_;
    int fd_ = -1;
    const uint8_t* map_ = nullptr;
    uint64_t file_size_ = 0;
    uint64_t header_end_ = 0;
    uint64_t data_base_ = 0;
    uint32_t alignment_ = 16;
    uint32_t version_ = 0;
    uint64_t declared_tensors_ = 0;
    uint64_t declared_kvs_ = 0;
    std::string arch_;
    std::unordered_map<std::string, MgKv> kvs_;
    std::vector<MgTensor> tensors_;
    std::unordered_map<std::string, size_t> index_;
};

}  // namespace mg
