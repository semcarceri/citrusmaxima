#pragma once
// Zero-dependency GGUF v3 multi-shard mmap reader + FP32 row dequantizers.
//
// Covers the exact GGML tensor types in the GSQ-RCO Q3_K Qwen4-35B-A3B
// checkpoint (plus the EXL3 comparison formats used by P7A unit checks):
//   F32(0), F16(1), Q8_0(8), Q2_K(10), Q3_K(11), Q4_K(12), Q5_K(13),
//   Q6_K(14), BF16(30), and type 42 = Q2_0 (64-value / 18-byte blocks).
//
// Shards are auto-discovered from the `*-NNNNN-of-MMMMM.gguf` naming scheme.
// Every tensor view points directly into an mmap'd shard (zero-copy).

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace q4 {

enum GgufType : uint32_t {
    GGUF_TYPE_F32 = 0,
    GGUF_TYPE_F16 = 1,
    GGUF_TYPE_Q8_0 = 8,
    GGUF_TYPE_Q2_K = 10,
    GGUF_TYPE_Q3_K = 11,
    GGUF_TYPE_Q4_K = 12,
    GGUF_TYPE_Q5_K = 13,
    GGUF_TYPE_Q6_K = 14,
    GGUF_TYPE_IQ2_XXS = 16,
    GGUF_TYPE_IQ2_XS = 17,
    GGUF_TYPE_IQ3_XXS = 18,
    GGUF_TYPE_IQ3_S = 21,
    GGUF_TYPE_IQ2_S = 22,
    GGUF_TYPE_IQ4_XS = 23,
    GGUF_TYPE_BF16 = 30,
    GGUF_TYPE_Q2_0 = 42,
};

// KV metadata value types (GGUF v3 spec).
enum GgufKvType : uint32_t {
    GGUF_KV_U8 = 0,
    GGUF_KV_I8 = 1,
    GGUF_KV_U16 = 2,
    GGUF_KV_I16 = 3,
    GGUF_KV_U32 = 4,
    GGUF_KV_I32 = 5,
    GGUF_KV_F32 = 6,
    GGUF_KV_BOOL = 7,
    GGUF_KV_STR = 8,
    GGUF_KV_ARR = 9,
    GGUF_KV_U64 = 10,
    GGUF_KV_I64 = 11,
    GGUF_KV_F64 = 12,
};

const char* gguf_type_name(uint32_t type);
bool gguf_type_supported(uint32_t type);
uint32_t gguf_block_elems(uint32_t type);  // 0 for unsupported
uint32_t gguf_block_bytes(uint32_t type);  // 0 for unsupported
// Bytes per row of ne0 contiguous elements; 0 if unsupported/shape invalid.
uint64_t gguf_row_bytes(uint32_t type, uint64_t ne0);

// Dequantizes one row of `ne0` elements from GGUF/GGML block data into FP32.
// `dst` must hold ne0 floats. Throws std::runtime_error on unsupported type
// or malformed ne0. Little-endian; unaligned `src` is safe.
void gguf_dequant_row(uint32_t type, const uint8_t* src, int64_t ne0, float* dst);

struct GgufTensorRef {
    std::string name;
    uint32_t type = 0;
    std::vector<uint64_t> dims;  // ne0 (contiguous), ne1, ...
    const uint8_t* data = nullptr;
    uint64_t nbytes = 0;         // total tensor payload bytes
    uint64_t row_bytes = 0;      // bytes for dims[0] elements
    uint64_t expert_bytes = 0;   // row_bytes * dims[1] for 3-D tensors, else nbytes
    int shard = -1;

    uint64_t ne0() const { return dims.empty() ? 0 : dims[0]; }
    uint64_t ne1() const { return dims.size() > 1 ? dims[1] : 1; }
    uint64_t ne2() const { return dims.size() > 2 ? dims[2] : 1; }
    uint64_t numel() const {
        uint64_t n = 1;
        for (uint64_t d : dims) n *= d;
        return n;
    }
};

class GgufFile {
public:
    GgufFile();
    ~GgufFile();
    GgufFile(GgufFile&&) noexcept;
    GgufFile& operator=(GgufFile&&) noexcept;
    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;

    // Opens a GGUF v3 file. If `path` is a directory, discovers the unique
    // model shard inside; if `path` names `*-00001-of-NNNNN.gguf`, all sibling
    // shards are discovered and mapped automatically.
    bool open(const std::string& path, std::string& err);
    void close();

    bool opened() const { return !shards_.empty(); }
    const GgufTensorRef* find(std::string_view name) const;
    const std::vector<GgufTensorRef>& tensors() const { return tensors_; }
    const std::string& first_path() const { return first_path_; }
    int n_shards() const { return int(shards_.size()); }
    uint64_t file_bytes() const { return file_bytes_total_; }
    const std::string& architecture() const { return architecture_; }

    // L1: advisory / page-cache prefetch helpers for a mapped tensor range.
    // `advise_tensor_mapping` applies a page-rounded POSIX madvise() hint to
    // the tensor's shard mapping (Random clears MADV_HUGEPAGE first so cold
    // random faults stay single-page). `prefetch_tensor_pages` optionally
    // checks page-cache residency with mincore() and then reads the tensor's
    // file range sequentially with `nthreads` pread() streams.
    enum class GgufMmapAdvice { Sequential, Random, WillNeed };
    struct GgufPrefetchResult {
        bool ok = false;
        bool skipped_resident = false;
        size_t bytes = 0;
        size_t resident_bytes = 0;
        double resident_frac = 0.0;
        std::string err;
    };
    bool advise_tensor_mapping(std::string_view name, GgufMmapAdvice advice) const;
    GgufPrefetchResult prefetch_tensor_pages(std::string_view name, int nthreads,
                                             size_t chunk_bytes, bool skip_if_resident) const;

    bool has_kv(std::string_view key) const;
    bool get_u64(std::string_view key, uint64_t& out) const;
    bool get_i64(std::string_view key, int64_t& out) const;
    bool get_f64(std::string_view key, double& out) const;
    bool get_string(std::string_view key, std::string& out) const;
    uint64_t get_u64_or(std::string_view key, uint64_t fallback) const;
    // Reads a numeric/bool array into int64 values. Returns false if missing
    // or not an integer/bool array.
    bool get_i64_array(std::string_view key, std::vector<int64_t>& out) const;

private:
    struct Shard {
        int fd = -1;
        uint8_t* map = nullptr;
        size_t size = 0;
        uint64_t data_start = 0;
        int split_no = -1;
        int split_count = 1;
        int64_t split_tensors = -1;
    };
    struct Kv {
        uint32_t type = 0;
        uint32_t elem_type = 0;
        uint64_t count = 0;  // array element count (1 for scalar)
        bool is_array = false;
        bool skipped = false;
        std::string str;
        std::vector<uint8_t> bytes;  // LE scalar payload or numeric array
    };

    bool map_shard(const std::string& path, Shard& s, std::string& err);
    bool parse_shard_header(Shard& s, const std::string& path,
                            std::unordered_map<std::string, Kv>& kvs,
                            std::vector<GgufTensorRef>& local_tensors, std::string& err);

    std::vector<Shard> shards_;
    std::unordered_map<std::string, Kv> kvs_;
    std::vector<GgufTensorRef> tensors_;
    std::unordered_map<std::string, size_t> index_;
    std::string first_path_;
    std::string architecture_;
    uint64_t file_bytes_total_ = 0;
};

// Shared tiny RNE float32 -> bfloat16 bits helper (used by GGUF norm mapping).
uint16_t gguf_float_to_bf16_bits(float f);

}  // namespace q4
