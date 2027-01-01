// Phase M5-4: Pixtral vision host implementation (mmap loader, preprocessing,
// prompt expansion, CUDA orchestration).
#include "m5/m5_vision.h"

#include "vision/image_io.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <map>
#include <set>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__F16C__)
#include <immintrin.h>
#endif

namespace m5 {

namespace {

bool set_err(std::string& err, const char* fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    err = buf;
    return false;
}

double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

inline uint16_t float_to_half16(float f) {
#if defined(__F16C__)
    return _cvtss_sh(f, 0);
#else
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = int32_t((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant |= 0x800000u;
        int shift = 14 - exp;
        uint32_t hmant = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t half = (1u << (shift - 1));
        if (rem > half || (rem == half && (hmant & 1u))) ++hmant;
        return uint16_t(sign | hmant);
    }
    if (exp >= 31) return uint16_t(sign | 0x7c00u | (mant ? 0x200u : 0u));
    uint32_t hmant = mant >> 13;
    uint32_t rem = mant & 0x1fffu;
    uint32_t half = 0x1000u;
    uint32_t res = sign | (uint32_t(exp) << 10) | hmant;
    if (rem > half || (rem == half && (hmant & 1u))) {
        ++res;
    }
    return uint16_t(res);
#endif
}

inline float half16_to_float(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            float v = std::ldexp(float(mant), -24);
            if (sign) v = -v;
            return v;
        }
    } else if (exp == 31) {
        f = sign | 0x7f800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
#endif
}

// ---------------------------------------------------------------------------
// GGUF mmproj parser (self-contained, bounds-checked, read-only mmap).
// ---------------------------------------------------------------------------

constexpr uint32_t kGgufTypeUint8 = 0;
constexpr uint32_t kGgufTypeInt8 = 1;
constexpr uint32_t kGgufTypeUint16 = 2;
constexpr uint32_t kGgufTypeInt16 = 3;
constexpr uint32_t kGgufTypeUint32 = 4;
constexpr uint32_t kGgufTypeInt32 = 5;
constexpr uint32_t kGgufTypeFloat32 = 6;
constexpr uint32_t kGgufTypeBool = 7;
constexpr uint32_t kGgufTypeString = 8;
constexpr uint32_t kGgufTypeArray = 9;
constexpr uint32_t kGgufTypeUint64 = 10;
constexpr uint32_t kGgufTypeInt64 = 11;
constexpr uint32_t kGgufTypeFloat64 = 12;

constexpr uint32_t kGgufTensorF32 = 0;
constexpr uint32_t kGgufTensorQ8_0 = 8;
constexpr uint32_t kGgufTensorBF16 = 30;

struct BufReader {
    const uint8_t* data = nullptr;
    size_t size = 0;
    size_t off = 0;

    bool need(size_t n) const { return n <= size - off; }
    template <typename T>
    bool read(T& v) {
        if (!need(sizeof(T))) return false;
        std::memcpy(&v, data + off, sizeof(T));
        off += sizeof(T);
        return true;
    }
    bool read_string(std::string& s) {
        uint64_t len = 0;
        if (!read(len)) return false;
        if (len > size - off) return false;
        s.assign(reinterpret_cast<const char*>(data + off), size_t(len));
        off += size_t(len);
        return true;
    }
};

struct GgufKv {
    uint32_t type = 0;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<double> nums;
    std::vector<std::string> strs;
    uint32_t arr_elem_type = 0;
    uint64_t arr_count = 0;
};

bool read_scalar_num(BufReader& r, uint32_t t, double& out) {
    switch (t) {
        case kGgufTypeUint8: { uint8_t v; if (!r.read(v)) return false; out = double(v); return true; }
        case kGgufTypeInt8: { int8_t v; if (!r.read(v)) return false; out = double(v); return true; }
        case kGgufTypeUint16: { uint16_t v; if (!r.read(v)) return false; out = double(v); return true; }
        case kGgufTypeInt16: { int16_t v; if (!r.read(v)) return false; out = double(v); return true; }
        case kGgufTypeUint32: { uint32_t v; if (!r.read(v)) return false; out = double(v); return true; }
        case kGgufTypeInt32: { int32_t v; if (!r.read(v)) return false; out = double(v); return true; }
        case kGgufTypeFloat32: { float v; if (!r.read(v)) return false; out = double(v); return true; }
        case kGgufTypeUint64: { uint64_t v; if (!r.read(v)) return false; out = double(v); return true; }
        case kGgufTypeInt64: { int64_t v; if (!r.read(v)) return false; out = double(v); return true; }
        case kGgufTypeFloat64: { double v; if (!r.read(v)) return false; out = v; return true; }
        default: return false;
    }
}

bool read_kv_value(BufReader& r, uint32_t type, GgufKv& kv, std::string& err) {
    kv.type = type;
    switch (type) {
        case kGgufTypeBool: {
            uint8_t v;
            if (!r.read(v)) return set_err(err, "gguf: truncated bool KV");
            kv.b = v != 0;
            return true;
        }
        case kGgufTypeString: {
            if (!r.read_string(kv.str)) return set_err(err, "gguf: truncated string KV");
            return true;
        }
        case kGgufTypeArray: {
            if (!r.read(kv.arr_elem_type) || !r.read(kv.arr_count))
                return set_err(err, "gguf: truncated array KV header");
            if (kv.arr_count > (1ull << 24)) return set_err(err, "gguf: absurd array KV length");
            if (kv.arr_elem_type == kGgufTypeString) {
                kv.strs.resize(size_t(kv.arr_count));
                for (uint64_t i = 0; i < kv.arr_count; ++i) {
                    if (!r.read_string(kv.strs[size_t(i)]))
                        return set_err(err, "gguf: truncated string array KV");
                }
                return true;
            }
            if (kv.arr_elem_type == kGgufTypeArray)
                return set_err(err, "gguf: nested array KV unsupported");
            kv.nums.resize(size_t(kv.arr_count));
            for (uint64_t i = 0; i < kv.arr_count; ++i) {
                if (!read_scalar_num(r, kv.arr_elem_type, kv.nums[size_t(i)]))
                    return set_err(err, "gguf: truncated numeric array KV");
            }
            return true;
        }
        default: {
            if (!read_scalar_num(r, type, kv.num))
                return set_err(err, "gguf: bad KV scalar type %u", type);
            return true;
        }
    }
}

bool kv_is_int(const GgufKv& kv, int64_t expected, const char* key, std::string& err) {
    switch (kv.type) {
        case kGgufTypeUint8:
        case kGgufTypeInt8:
        case kGgufTypeUint16:
        case kGgufTypeInt16:
        case kGgufTypeUint32:
        case kGgufTypeInt32:
        case kGgufTypeUint64:
        case kGgufTypeInt64:
            if (kv.num == double(expected)) return true;
            return set_err(err, "mmproj KV '%s' expected %lld, got %.0f", key,
                           (long long)expected, kv.num);
        default:
            return set_err(err, "mmproj KV '%s' wrong type %u (expected integer)", key,
                           kv.type);
    }
}

bool kv_is_float(const GgufKv& kv, double expected, double tol, const char* key,
                 std::string& err, double* out_value = nullptr) {
    if (kv.type != kGgufTypeFloat32 && kv.type != kGgufTypeFloat64) {
        return set_err(err, "mmproj KV '%s' wrong type %u (expected float)", key, kv.type);
    }
    if (std::fabs(kv.num - expected) > tol) {
        return set_err(err, "mmproj KV '%s' expected %g, got %g", key, expected, kv.num);
    }
    if (out_value) *out_value = kv.num;
    return true;
}

bool kv_is_bool(const GgufKv& kv, bool expected, const char* key, std::string& err) {
    if (kv.type != kGgufTypeBool)
        return set_err(err, "mmproj KV '%s' wrong type %u (expected bool)", key, kv.type);
    if (kv.b != expected)
        return set_err(err, "mmproj KV '%s' expected %s", key, expected ? "true" : "false");
    return true;
}

bool kv_is_str(const GgufKv& kv, const char* expected, const char* key, std::string& err) {
    if (kv.type != kGgufTypeString)
        return set_err(err, "mmproj KV '%s' wrong type %u (expected string)", key, kv.type);
    if (kv.str != expected)
        return set_err(err, "mmproj KV '%s' expected '%s', got '%s'", key, expected,
                       kv.str.c_str());
    return true;
}

bool kv_float_array(const GgufKv& kv, const double* expected, size_t n, double tol,
                    const char* key, std::string& err, float* out = nullptr) {
    if (kv.type != kGgufTypeArray || kv.arr_elem_type != kGgufTypeFloat32 ||
        kv.nums.size() != n) {
        return set_err(err, "mmproj KV '%s' expected float array of %zu", key, n);
    }
    for (size_t i = 0; i < n; ++i) {
        if (std::fabs(kv.nums[i] - expected[i]) > tol) {
            return set_err(err, "mmproj KV '%s'[%zu] expected %g, got %g", key, i,
                           expected[i], kv.nums[i]);
        }
        if (out) out[i] = float(kv.nums[i]);
    }
    return true;
}

struct ParsedTensor {
    std::string name;
    uint32_t type = 0;
    std::vector<uint64_t> dims;
    uint64_t offset = 0;
    uint64_t nbytes = 0;
};

bool tensor_nbytes(const ParsedTensor& t, uint64_t& nbytes, std::string& err) {
    uint64_t numel = 1;
    for (uint64_t d : t.dims) {
        if (d != 0 && numel > std::numeric_limits<uint64_t>::max() / d)
            return set_err(err, "tensor '%s': dim overflow", t.name.c_str());
        numel *= d;
    }
    switch (t.type) {
        case kGgufTensorF32:
            nbytes = numel * 4;
            return true;
        case kGgufTensorBF16:
            nbytes = numel * 2;
            return true;
        case kGgufTensorQ8_0:
            if (numel % 32 != 0)
                return set_err(err, "tensor '%s': Q8_0 numel %llu not multiple of 32",
                               t.name.c_str(), (unsigned long long)numel);
            nbytes = (numel / 32) * 34;
            return true;
        default:
            return set_err(err, "tensor '%s': unsupported GGUF dtype %u", t.name.c_str(),
                           t.type);
    }
}

const char* fmt_name(M5VisionMatrixFormat f) {
    switch (f) {
        case M5VisionMatrixFormat::F32: return "F32";
        case M5VisionMatrixFormat::BF16: return "BF16";
        case M5VisionMatrixFormat::Q8_0: return "Q8_0";
    }
    return "?";
}

}  // namespace

struct M5VisionEncoder::Impl {
    M5VisionOptions opts;
    M5VisionMeta meta;
    M5VisionModelView view;
    int fd = -1;
    void* map = nullptr;
    size_t map_size = 0;

    Impl() = default;
    ~Impl() { close_map(); }
    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;

    void close_map() {
        if (map) {
            ::munmap(map, map_size);
            map = nullptr;
        }
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
        map_size = 0;
    }
};

M5VisionEncoder::M5VisionEncoder() = default;
M5VisionEncoder::~M5VisionEncoder() = default;
M5VisionEncoder::M5VisionEncoder(M5VisionEncoder&&) noexcept = default;
M5VisionEncoder& M5VisionEncoder::operator=(M5VisionEncoder&&) noexcept = default;

bool m5_vision_resize_plan(int width, int height, int& out_w, int& out_h,
                           std::string& err) {
    if (width <= 0 || height <= 0)
        return set_err(err, "resize_plan: invalid image size %dx%d", width, height);
    const int longest = std::max(width, height);
    int w = width, h = height;
    if (longest > kM5VisionLongestEdge) {
        const double ratio = double(longest) / double(kM5VisionLongestEdge);
        w = int(std::floor(double(width) / ratio));
        h = int(std::floor(double(height) / ratio));
        w = std::max(w, 1);
        h = std::max(h, 1);
    }
    constexpr int align = kM5VisionPatch * kM5VisionMerge;  // 28
    auto align_up = [align](int v) { return ((v + align - 1) / align) * align; };
    w = align_up(w);
    h = align_up(h);
    if (w <= 0 || h <= 0 || w > kM5VisionLongestEdge || h > kM5VisionLongestEdge)
        return set_err(err, "resize_plan: aligned size %dx%d out of range", w, h);
    if ((w / kM5VisionPatch) % 2 != 0 || (h / kM5VisionPatch) % 2 != 0)
        return set_err(err, "resize_plan: patch grid not even for %dx%d", w, h);
    out_w = w;
    out_h = h;
    return true;
}

bool M5VisionEncoder::init(const std::string& mmproj_path, std::string& err) {
    M5VisionOptions defaults;
    return init(mmproj_path, defaults, err);
}

bool M5VisionEncoder::init(const std::string& mmproj_path,
                           const M5VisionOptions& opts, std::string& err) {
    auto impl = std::make_unique<Impl>();
    impl->opts = opts;
    err.clear();

    // Open + mmap read-only. No CUDA calls here by design (0 B VRAM at init).
    int fd = ::open(mmproj_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return set_err(err, "mmproj: cannot open '%s'", mmproj_path.c_str());
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        ::close(fd);
        return set_err(err, "mmproj: cannot stat '%s'", mmproj_path.c_str());
    }
    const size_t fsize = size_t(st.st_size);
    void* map = ::mmap(nullptr, fsize, PROT_READ, MAP_SHARED, fd, 0);
    if (map == MAP_FAILED) {
        ::close(fd);
        return set_err(err, "mmproj: mmap failed for '%s'", mmproj_path.c_str());
    }
    impl->fd = fd;
    impl->map = map;
    impl->map_size = fsize;
    const uint8_t* base = static_cast<const uint8_t*>(map);

    BufReader r{base, fsize, 0};
    char magic[4];
    if (!r.read(magic) || std::memcmp(magic, "GGUF", 4) != 0)
        return set_err(err, "mmproj: not a GGUF file ('%s')", mmproj_path.c_str());
    uint32_t version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!r.read(version) || !r.read(n_tensors) || !r.read(n_kv))
        return set_err(err, "mmproj: truncated GGUF header");
    if (version != 3)
        return set_err(err, "mmproj: unsupported GGUF version %u (expected 3)", version);
    if (n_tensors != 277)
        return set_err(err, "mmproj: expected 277 tensors, header has %llu",
                       (unsigned long long)n_tensors);
    if (n_kv != 28)
        return set_err(err, "mmproj: expected 28 KVs, header has %llu",
                       (unsigned long long)n_kv);

    std::map<std::string, GgufKv> kvs;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        if (!r.read_string(key)) return set_err(err, "mmproj: truncated KV key");
        uint32_t type = 0;
        if (!r.read(type)) return set_err(err, "mmproj: truncated KV type for '%s'", key.c_str());
        GgufKv kv;
        if (!read_kv_value(r, type, kv, err)) return false;
        if (!kvs.emplace(key, std::move(kv)).second)
            return set_err(err, "mmproj: duplicate KV key '%s'", key.c_str());
    }

    // Required 28 KV keys (exact set).
    static const std::set<std::string> kExpectedKv = {
        "general.architecture",
        "general.type",
        "general.name",
        "general.size_label",
        "general.license",
        "general.license.name",
        "general.license.link",
        "general.tags",
        "general.languages",
        "general.file_type",
        "general.quantization_version",
        "clip.has_vision_encoder",
        "clip.projector_type",
        "clip.vision.image_size",
        "clip.vision.preproc_image_size",
        "clip.vision.patch_size",
        "clip.vision.spatial_merge_size",
        "clip.vision.embedding_length",
        "clip.vision.feed_forward_length",
        "clip.vision.block_count",
        "clip.vision.attention.head_count",
        "clip.vision.projection_dim",
        "clip.vision.attention.layer_norm_epsilon",
        "clip.rope.freq_base",
        "clip.use_silu",
        "clip.vision.image_mean",
        "clip.vision.image_std",
        "clip.vision.image_resize_algo",
    };
    for (const auto& kv : kvs) {
        if (!kExpectedKv.count(kv.first))
            return set_err(err, "mmproj: unexpected KV key '%s'", kv.first.c_str());
    }
    for (const auto& key : kExpectedKv) {
        if (!kvs.count(key))
            return set_err(err, "mmproj: missing KV key '%s'", key.c_str());
    }
    auto kv = [&](const char* key) -> const GgufKv& { return kvs.at(key); };

    if (!kv_is_str(kv("general.architecture"), "clip", "general.architecture", err)) return false;
    if (!kv_is_str(kv("general.type"), "mmproj", "general.type", err)) return false;
    if (!kv_is_str(kv("general.name"), "NemoChonk Nano 95B A7B Preview", "general.name", err))
        return false;
    if (!kv_is_str(kv("general.size_label"), "1.7B", "general.size_label", err)) return false;
    if (!kv_is_str(kv("general.license"), "other", "general.license", err)) return false;
    if (!kv_is_str(kv("general.license.name"), "mistral-5-ecosystem-open-weight-license",
                   "general.license.name", err))
        return false;
    if (!kv_is_str(kv("general.license.link"), "LICENSE.md", "general.license.link", err))
        return false;
    {
        const GgufKv& tags = kv("general.tags");
        if (tags.type != kGgufTypeArray || tags.arr_elem_type != kGgufTypeString ||
            tags.strs.size() != 1 || tags.strs[0] != "vLLM")
            return set_err(err, "mmproj: general.tags mismatch (expected [\"vLLM\"])");
    }
    {
        const GgufKv& langs = kv("general.languages");
        if (langs.type != kGgufTypeArray || langs.arr_elem_type != kGgufTypeString ||
            langs.strs.size() != 49)
            return set_err(err, "mmproj: general.languages expected 49 strings, got %zu",
                           langs.strs.size());
        for (const auto& s : langs.strs) {
            if (s.empty()) return set_err(err, "mmproj: empty language entry");
        }
    }
    int64_t file_type = 0;
    {
        const GgufKv& ft = kv("general.file_type");
        if (ft.type != kGgufTypeUint32 && ft.type != kGgufTypeInt32 &&
            ft.type != kGgufTypeUint64 && ft.type != kGgufTypeInt64)
            return set_err(err, "mmproj: general.file_type wrong type %u", ft.type);
        file_type = int64_t(ft.num);
    }
    if (file_type != 7 && file_type != 32)
        return set_err(err, "mmproj: general.file_type %lld unsupported (expected 7 Q8_0 or 32 BF16)",
                       (long long)file_type);
    if (!kv_is_int(kv("general.quantization_version"), 2, "general.quantization_version", err))
        return false;
    if (!kv_is_bool(kv("clip.has_vision_encoder"), true, "clip.has_vision_encoder", err))
        return false;
    if (!kv_is_str(kv("clip.projector_type"), "pixtral", "clip.projector_type", err))
        return false;
    if (!kv_is_int(kv("clip.vision.image_size"), 1540, "clip.vision.image_size", err)) return false;
    if (!kv_is_int(kv("clip.vision.preproc_image_size"), 1540,
                   "clip.vision.preproc_image_size", err))
        return false;
    if (!kv_is_int(kv("clip.vision.patch_size"), 14, "clip.vision.patch_size", err)) return false;
    if (!kv_is_int(kv("clip.vision.spatial_merge_size"), 2,
                   "clip.vision.spatial_merge_size", err))
        return false;
    if (!kv_is_int(kv("clip.vision.embedding_length"), 2048,
                   "clip.vision.embedding_length", err))
        return false;
    if (!kv_is_int(kv("clip.vision.feed_forward_length"), 6144,
                   "clip.vision.feed_forward_length", err))
        return false;
    if (!kv_is_int(kv("clip.vision.block_count"), 30, "clip.vision.block_count", err))
        return false;
    if (!kv_is_int(kv("clip.vision.attention.head_count"), 16,
                   "clip.vision.attention.head_count", err))
        return false;
    if (!kv_is_int(kv("clip.vision.projection_dim"), 3072,
                   "clip.vision.projection_dim", err))
        return false;
    double eps = 0.0;
    if (!kv_is_float(kv("clip.vision.attention.layer_norm_epsilon"), 1e-5, 1e-8,
                     "clip.vision.attention.layer_norm_epsilon", err, &eps))
        return false;
    double rope_base = 0.0;
    if (!kv_is_float(kv("clip.rope.freq_base"), 10000.0, 1e-6, "clip.rope.freq_base", err,
                     &rope_base))
        return false;
    if (!kv_is_bool(kv("clip.use_silu"), true, "clip.use_silu", err)) return false;
    const double kMean[3] = {0.48145467042922974, 0.45782750844955444, 0.40821072459220886};
    const double kStd[3] = {0.2686295509338379, 0.2613025903701782, 0.27577710151672363};
    float mean[3], stdv[3];
    if (!kv_float_array(kv("clip.vision.image_mean"), kMean, 3, 1e-6, "clip.vision.image_mean",
                        err, mean))
        return false;
    if (!kv_float_array(kv("clip.vision.image_std"), kStd, 3, 1e-6, "clip.vision.image_std",
                        err, stdv))
        return false;
    if (!kv_is_str(kv("clip.vision.image_resize_algo"), "bicubic_opencv",
                   "clip.vision.image_resize_algo", err))
        return false;

    // Tensor table.
    std::map<std::string, ParsedTensor> tensors;
    for (uint64_t i = 0; i < n_tensors; ++i) {
        ParsedTensor t;
        if (!r.read_string(t.name)) return set_err(err, "mmproj: truncated tensor name");
        uint32_t ndims = 0;
        if (!r.read(ndims)) return set_err(err, "mmproj: truncated tensor ndims");
        if (ndims == 0 || ndims > 4)
            return set_err(err, "mmproj: tensor '%s' bad ndims %u", t.name.c_str(), ndims);
        t.dims.resize(ndims);
        for (uint32_t d = 0; d < ndims; ++d) {
            if (!r.read(t.dims[d]))
                return set_err(err, "mmproj: truncated tensor dims for '%s'", t.name.c_str());
        }
        if (!r.read(t.type) || !r.read(t.offset))
            return set_err(err, "mmproj: truncated tensor info for '%s'", t.name.c_str());
        if (!tensor_nbytes(t, t.nbytes, err)) return false;
        if (!tensors.emplace(t.name, t).second)
            return set_err(err, "mmproj: duplicate tensor '%s'", t.name.c_str());
    }
    const size_t data_start = (r.off + 31u) & ~size_t(31u);
    if (data_start > fsize) return set_err(err, "mmproj: tensor data beyond EOF");

    // Bounds + non-overlap validation (all tensor payloads inside the file).
    struct Interval { uint64_t begin, end; std::string name; };
    std::vector<Interval> intervals;
    intervals.reserve(tensors.size());
    for (const auto& kvp : tensors) {
        const ParsedTensor& t = kvp.second;
        if ((t.offset & 31u) != 0)
            return set_err(err, "mmproj: tensor '%s' offset %llu not 32-byte aligned",
                           t.name.c_str(), (unsigned long long)t.offset);
        if (t.offset > fsize - data_start ||
            t.nbytes > fsize - data_start - t.offset)
            return set_err(err, "mmproj: tensor '%s' payload outside file", t.name.c_str());
        // Overlap check: tensor data must not alias other tensors.
        intervals.push_back({t.offset, t.offset + t.nbytes, t.name});
    }
    std::sort(intervals.begin(), intervals.end(),
              [](const Interval& a, const Interval& b) { return a.begin < b.begin; });
    for (size_t i = 1; i < intervals.size(); ++i) {
        if (intervals[i].begin < intervals[i - 1].end)
            return set_err(err, "mmproj: tensors '%s' and '%s' overlap",
                           intervals[i - 1].name.c_str(), intervals[i].name.c_str());
    }

    const uint32_t mtype = file_type == 7 ? kGgufTensorQ8_0 : kGgufTensorBF16;
    const M5VisionMatrixFormat mfmt =
        file_type == 7 ? M5VisionMatrixFormat::Q8_0 : M5VisionMatrixFormat::BF16;
    auto take = [&](const std::string& name, uint32_t type,
                    std::initializer_list<uint64_t> dims) -> const ParsedTensor& {
        static ParsedTensor dummy;
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            set_err(err, "mmproj: missing tensor '%s'", name.c_str());
            return dummy;
        }
        const ParsedTensor& t = it->second;
        if (t.type != type) {
            set_err(err, "mmproj: tensor '%s' dtype %u expected %u", name.c_str(), t.type,
                    type);
            return dummy;
        }
        if (t.dims.size() != dims.size()) {
            set_err(err, "mmproj: tensor '%s' ndims %zu expected %zu", name.c_str(),
                    t.dims.size(), dims.size());
            return dummy;
        }
        size_t di = 0;
        for (uint64_t d : dims) {
            if (t.dims[di] != d) {
                set_err(err, "mmproj: tensor '%s' dim[%zu]=%llu expected %llu", name.c_str(),
                        di, (unsigned long long)t.dims[di], (unsigned long long)d);
                return dummy;
            }
            ++di;
        }
        return t;
    };
    auto matrix_view = [&](const ParsedTensor& t, int64_t rows, int64_t cols,
                           M5VisionMatrixFormat fmt) {
        M5VisionMatrixView m;
        m.data = base + data_start + t.offset;
        m.rows = rows;
        m.cols = cols;
        m.row_bytes = t.nbytes / uint64_t(rows);
        m.format = fmt;
        return m;
    };
    auto f32_ptr = [&](const ParsedTensor& t) -> const float* {
        return reinterpret_cast<const float*>(base + data_start + t.offset);
    };
    auto vec = [&](const std::string& name, uint64_t n) -> const float* {
        const ParsedTensor& t = take(name, kGgufTensorF32, {n});
        if (!err.empty()) return nullptr;
        return f32_ptr(t);
    };

    M5VisionModelView view;
    view.patch_embd = matrix_view(take("v.patch_embd.weight", kGgufTensorF32,
                                       {14, 14, 3, 2048}),
                                  2048, 588, M5VisionMatrixFormat::F32);
    if (!err.empty()) return false;
    view.pre_ln = vec("v.pre_ln.weight", 2048);
    if (!err.empty()) return false;
    view.img_break = vec("v.token_embd.img_break", 3072);
    if (!err.empty()) return false;
    for (int l = 0; l < kM5VisionLayers; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        auto& L = view.layers[l];
        const ParsedTensor& q = take(p + "attn_q.weight", mtype, {2048, 2048});
        if (!err.empty()) return false;
        L.q = matrix_view(q, 2048, 2048, mfmt);
        const ParsedTensor& k = take(p + "attn_k.weight", mtype, {2048, 2048});
        if (!err.empty()) return false;
        L.k = matrix_view(k, 2048, 2048, mfmt);
        const ParsedTensor& v = take(p + "attn_v.weight", mtype, {2048, 2048});
        if (!err.empty()) return false;
        L.v = matrix_view(v, 2048, 2048, mfmt);
        const ParsedTensor& o = take(p + "attn_out.weight", mtype, {2048, 2048});
        if (!err.empty()) return false;
        L.o = matrix_view(o, 2048, 2048, mfmt);
        L.ln1 = vec(p + "ln1.weight", 2048);
        if (!err.empty()) return false;
        L.ln2 = vec(p + "ln2.weight", 2048);
        if (!err.empty()) return false;
        const ParsedTensor& gate = take(p + "ffn_gate.weight", mtype, {2048, 6144});
        if (!err.empty()) return false;
        L.gate = matrix_view(gate, 6144, 2048, mfmt);
        const ParsedTensor& up = take(p + "ffn_up.weight", mtype, {2048, 6144});
        if (!err.empty()) return false;
        L.up = matrix_view(up, 6144, 2048, mfmt);
        const ParsedTensor& down = take(p + "ffn_down.weight", mtype, {6144, 2048});
        if (!err.empty()) return false;
        L.down = matrix_view(down, 2048, 6144, mfmt);
    }
    view.input_norm = vec("mm.input_norm.weight", 2048);
    if (!err.empty()) return false;
    {
        const ParsedTensor& pm = take("mm.patch_merger.weight", kGgufTensorF32, {8192, 2048});
        if (!err.empty()) return false;
        view.patch_merger = matrix_view(pm, 2048, 8192, M5VisionMatrixFormat::F32);
    }
    {
        const ParsedTensor& m1 = take("mm.1.weight", mtype, {2048, 3072});
        if (!err.empty()) return false;
        view.mm1 = matrix_view(m1, 3072, 2048, mfmt);
    }
    {
        const ParsedTensor& m2 = take("mm.2.weight", mtype, {3072, 3072});
        if (!err.empty()) return false;
        view.mm2 = matrix_view(m2, 3072, 3072, mfmt);
    }
    if (!err.empty()) return false;

    // Exact tensor name set check.
    {
        std::set<std::string> expected;
        expected.insert("v.patch_embd.weight");
        expected.insert("v.pre_ln.weight");
        expected.insert("v.token_embd.img_break");
        expected.insert("mm.input_norm.weight");
        expected.insert("mm.patch_merger.weight");
        expected.insert("mm.1.weight");
        expected.insert("mm.2.weight");
        for (int l = 0; l < kM5VisionLayers; ++l) {
            const std::string p = "v.blk." + std::to_string(l) + ".";
            for (const char* s : {"attn_q.weight", "attn_k.weight", "attn_v.weight",
                                  "attn_out.weight", "ln1.weight", "ln2.weight",
                                  "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"}) {
                expected.insert(p + s);
            }
        }
        if (expected.size() != 277)
            return set_err(err, "internal: expected tensor set size %zu", expected.size());
        for (const auto& kvp : tensors) {
            if (!expected.count(kvp.first))
                return set_err(err, "mmproj: unexpected tensor '%s'", kvp.first.c_str());
        }
        for (const auto& name : expected) {
            if (!tensors.count(name))
                return set_err(err, "mmproj: missing tensor '%s'", name.c_str());
        }
    }

    view.image_mean[0] = mean[0];
    view.image_mean[1] = mean[1];
    view.image_mean[2] = mean[2];
    view.image_std[0] = stdv[0];
    view.image_std[1] = stdv[1];
    view.image_std[2] = stdv[2];
    view.rms_eps = float(eps);
    view.rope_base = rope_base;

    impl->view = view;
    impl->meta.path = mmproj_path;
    impl->meta.matrix_format = mfmt;
    impl->meta.file_type = uint32_t(file_type);
    impl->meta.file_bytes = fsize;
    impl->meta.n_tensors = int(tensors.size());
    impl->meta.n_kvs = int(kvs.size());
    impl->meta.rms_eps = float(eps);
    impl->meta.rope_base = rope_base;
    for (int i = 0; i < 3; ++i) {
        impl->meta.image_mean[i] = mean[i];
        impl->meta.image_std[i] = stdv[i];
    }
    if (opts.verbose) {
        std::fprintf(stderr,
                     "[m5_vision] loaded %s (%s, file_type=%lld, %llu bytes, %d tensors, %d KVs)\n",
                     mmproj_path.c_str(), fmt_name(mfmt), (long long)file_type,
                     (unsigned long long)fsize, int(tensors.size()), int(kvs.size()));
    }
    impl_ = std::move(impl);
    return true;
}

bool M5VisionEncoder::ready() const { return impl_ != nullptr && impl_->map != nullptr; }

const M5VisionMeta& M5VisionEncoder::meta() const {
    static const M5VisionMeta empty;
    return impl_ ? impl_->meta : empty;
}

const M5VisionModelView& M5VisionEncoder::view() const {
    static const M5VisionModelView empty;
    return impl_ ? impl_->view : empty;
}

const M5VisionOptions& M5VisionEncoder::options() const {
    static const M5VisionOptions empty;
    return impl_ ? impl_->opts : empty;
}

int64_t M5VisionEncoder::rows_for_grid(int grid_h, int grid_w) {
    if (grid_h < 1 || grid_w < 1) return 0;
    return int64_t(grid_h) * int64_t(grid_w) + int64_t(grid_h) - 1;
}

int64_t M5VisionEncoder::expanded_slots_for_grid(int grid_h, int grid_w) {
    const int64_t rows = rows_for_grid(grid_h, grid_w);
    return rows > 0 ? rows + 1 : 0;  // + [IMG_END]
}

bool M5VisionEncoder::expand_image_tokens(
    const std::vector<uint32_t>& tokens,
    const std::vector<M5ImageEmbedding>& img_spans,
    std::vector<uint32_t>& out_tokens, std::vector<M5MmSpan>& out_spans,
    std::string& err, const std::vector<int>* expected_positions) {
    std::vector<const M5ImageEmbedding*> ptrs;
    ptrs.reserve(img_spans.size());
    for (const auto& im : img_spans) ptrs.push_back(&im);
    return expand_image_tokens(tokens, ptrs, out_tokens, out_spans, err,
                               expected_positions);
}

bool M5VisionEncoder::expand_image_tokens(
    const std::vector<uint32_t>& tokens,
    const std::vector<const M5ImageEmbedding*>& img_spans,
    std::vector<uint32_t>& out_tokens, std::vector<M5MmSpan>& out_spans,
    std::string& err, const std::vector<int>* expected_positions) {
    out_tokens.clear();
    out_spans.clear();
    for (const M5ImageEmbedding* im : img_spans) {
        if (!im) return set_err(err, "expand_image_tokens: null image embedding");
    }
    if (expected_positions != nullptr &&
        expected_positions->size() != img_spans.size()) {
        return set_err(err,
                       "expand_image_tokens: %zu real image positions vs %zu images",
                       expected_positions->size(), img_spans.size());
    }
    size_t n_img_tokens = 0;
    for (uint32_t t : tokens) {
        if (t == kM5TokenImg) ++n_img_tokens;
    }
    if (n_img_tokens != img_spans.size()) {
        return set_err(err, "expand_image_tokens: %zu [IMG] tokens vs %zu images",
                       n_img_tokens, img_spans.size());
    }
    if (expected_positions != nullptr) {
        // Verify exact positional match with the real image content parts.
        size_t ei = 0;
        for (size_t ti = 0; ti < tokens.size(); ++ti) {
            if (tokens[ti] != kM5TokenImg) continue;
            if (ei >= expected_positions->size() ||
                (*expected_positions)[ei] != int(ti)) {
                return set_err(err,
                               "expand_image_tokens: [IMG] token at %zu does not match "
                               "real image part position",
                               ti);
            }
            ++ei;
        }
        if (ei != expected_positions->size()) {
            return set_err(err,
                           "expand_image_tokens: %zu [IMG] tokens vs %zu real image "
                           "positions",
                           ei, expected_positions->size());
        }
    }
    size_t reserve = tokens.size();
    for (const M5ImageEmbedding* im : img_spans) {
        const int64_t expected = rows_for_grid(im->grid_h, im->grid_w);
        if (im->grid_h < 1 || im->grid_w < 1 || expected <= 0 ||
            im->rows.size() != size_t(expected) * kM5VisionProjection) {
            return set_err(err,
                           "expand_image_tokens: image rows size %zu does not match grid %dx%d",
                           im->rows.size(), im->grid_h, im->grid_w);
        }
        reserve += size_t(expected);  // [IMG] replaced by n_emb placeholders + END
    }
    out_tokens.reserve(reserve);
    out_spans.reserve(img_spans.size());
    size_t next_img = 0;
    for (uint32_t t : tokens) {
        if (t == kM5TokenImg) {
            const M5ImageEmbedding& im = *img_spans[next_img++];
            const int n_emb = int(rows_for_grid(im.grid_h, im.grid_w));
            M5MmSpan span;
            span.start = int(out_tokens.size());
            span.count = n_emb;
            span.rows = im.rows.data();
            out_spans.push_back(span);
            out_tokens.insert(out_tokens.end(), size_t(n_emb), uint32_t(0));
            out_tokens.push_back(kM5TokenImgEnd);
        } else {
            out_tokens.push_back(t);
        }
    }
    return true;
}

bool M5VisionEncoder::encode_rgb_image(const uint8_t* rgb, int width, int height,
                                       std::vector<float>& out_emb, int& out_grid_h,
                                       int& out_grid_w, std::string& err) {
    M5VisionEncodeResult res;
    if (!encode_rgb_image_ex(rgb, width, height, res, err)) return false;
    out_emb = std::move(res.emb_rows);
    out_grid_h = res.grid_h;
    out_grid_w = res.grid_w;
    return true;
}

bool M5VisionEncoder::encode_rgb_image(const uint8_t* rgb, int width, int height,
                                       M5ImageEmbedding& out, std::string& err) {
    M5VisionEncodeResult res;
    if (!encode_rgb_image_ex(rgb, width, height, res, err)) return false;
    out.grid_h = res.grid_h;
    out.grid_w = res.grid_w;
    out.rows = std::move(res.emb_rows);
    return true;
}

bool M5VisionEncoder::encode_rgb_image_ex(const uint8_t* rgb, int width, int height,
                                          M5VisionEncodeResult& out, std::string& err) {
    return encode_rgb_image_ex_impl(rgb, width, height, nullptr, 0, out, err);
}

bool M5VisionEncoder::encode_rgb_image_ex_scratch(const uint8_t* rgb, int width,
                                                  int height, void* scratch,
                                                  size_t scratch_bytes,
                                                  M5VisionEncodeResult& out,
                                                  std::string& err) {
    if (!scratch || scratch_bytes == 0)
        return set_err(err, "m5_vision: encode_rgb_image_ex_scratch requires scratch");
    return encode_rgb_image_ex_impl(rgb, width, height, scratch, scratch_bytes, out,
                                    err);
}

bool M5VisionEncoder::scratch_bytes_for_image(int width, int height,
                                              bool f32_reference, size_t& out_bytes,
                                              std::string& err) {
    err.clear();
    out_bytes = 0;
    if (width <= 0 || height <= 0)
        return set_err(err, "m5_vision: invalid image size %dx%d", width, height);
    int rw = 0, rh = 0;
    if (!m5_vision_resize_plan(width, height, rw, rh, err)) return false;
    const int gx = rw / kM5VisionPatch;
    const int gy = rh / kM5VisionPatch;
    if (gx < 2 || gy < 2 || (gx & 1) || (gy & 1))
        return set_err(err, "m5_vision: invalid patch grid %dx%d", gx, gy);
    out_bytes = m5_vision_scratch_layout(gx, gy, f32_reference).total_bytes;
    return true;
}

bool M5VisionEncoder::encode_rgb_image_ex_impl(const uint8_t* rgb, int width, int height,
                                               void* scratch, size_t scratch_bytes,
                                               M5VisionEncodeResult& out,
                                               std::string& err) {
    err.clear();
    if (!ready()) return set_err(err, "m5_vision: encoder not initialized");
    if (!rgb || width <= 0 || height <= 0)
        return set_err(err, "m5_vision: invalid RGB image %dx%d", width, height);
    const size_t expected_pixels = size_t(width) * size_t(height);
    if (expected_pixels / size_t(width) != size_t(height))
        return set_err(err, "m5_vision: image size overflow %dx%d", width, height);

    const double t_start = now_ms();
    int rw = 0, rh = 0;
    if (!m5_vision_resize_plan(width, height, rw, rh, err)) return false;

    // Wrap input RGB and run Pillow-exact bicubic resize.
    q4::vision::rgb_image src;
    src.width = width;
    src.height = height;
    src.rgb.assign(rgb, rgb + expected_pixels * 3);
    q4::vision::rgb_image resized;
    if (!q4::vision::vision_resize_bicubic(src, rw, rh, resized, err)) return false;

    const int gx = rw / kM5VisionPatch;
    const int gy = rh / kM5VisionPatch;
    if (gx < 2 || gy < 2 || (gx & 1) || (gy & 1))
        return set_err(err, "m5_vision: invalid patch grid %dx%d", gx, gy);
    const int np = gx * gy;

    M5VisionPrepared prep;
    prep.src_w = width;
    prep.src_h = height;
    prep.resized_w = rw;
    prep.resized_h = rh;
    prep.gx = gx;
    prep.gy = gy;
    prep.np = np;
    // Patches are always F32 (padded to a multiple of 32 cols). Both the F32
    // reference path and the F16 production patch_embd GEMM consume F32.
    prep.patch_f32 = true;
    prep.patch_kpad = ((kM5VisionPatchDim + 31) / 32) * 32;  // 588 -> 608
    const int kpad = prep.patch_kpad;
    prep.patch_data.assign(size_t(np) * size_t(kpad) * 4, 0);
    const float* mean = impl_->view.image_mean;
    const float* stdv = impl_->view.image_std;
    const uint8_t* rpix = resized.rgb.data();
    const int W = rw;
    {
        float* dst_base = reinterpret_cast<float*>(prep.patch_data.data());
#pragma omp parallel for schedule(static)
        for (int p = 0; p < np; ++p) {
            const int py = p / gx;
            const int px = p - py * gx;
            float* dst = dst_base + size_t(p) * size_t(kpad);
            int idx = 0;
            for (int c = 0; c < 3; ++c) {
                const float m = mean[c];
                const float s = stdv[c];
                for (int kh = 0; kh < kM5VisionPatch; ++kh) {
                    const uint8_t* row =
                        rpix + (size_t(py * kM5VisionPatch + kh) * size_t(W) +
                                size_t(px * kM5VisionPatch)) * 3;
                    for (int kw = 0; kw < kM5VisionPatch; ++kw) {
                        const float v = float(row[kw * 3 + c]) / 255.0f;
                        dst[idx++] = (v - m) / s;
                    }
                }
            }
            // dst[kM5VisionPatchDim .. kpad) already zeroed
        }
    }
    const double preprocess_ms = now_ms() - t_start;

    detail::M5VisionCudaResult cres;
    if (!detail::m5_vision_cuda_encode(impl_->view, prep, impl_->opts.f32_reference,
                                       impl_->opts.verbose, scratch, scratch_bytes,
                                       cres, err)) {
        return false;
    }
    const int p_y = gy / 2;
    const int p_x = gx / 2;
    const int n_merged = p_y * p_x;
    if (cres.grid_h != p_y || cres.grid_w != p_x ||
        cres.merged_rows.size() != size_t(n_merged) * kM5VisionProjection) {
        return set_err(err, "m5_vision: CUDA result shape mismatch (%dx%d, %zu rows)",
                       cres.grid_h, cres.grid_w,
                       cres.merged_rows.size() / kM5VisionProjection);
    }

    out = M5VisionEncodeResult{};
    out.src_width = width;
    out.src_height = height;
    out.resized_width = rw;
    out.resized_height = rh;
    out.patch_grid_h = gy;
    out.patch_grid_w = gx;
    out.grid_h = p_y;
    out.grid_w = p_x;
    out.n_patches = np;
    out.n_merged = n_merged;
    out.n_rows = int(rows_for_grid(p_y, p_x));
    out.preprocess_ms = preprocess_ms;
    out.cuda_ms = cres.cuda_ms;
    out.total_ms = now_ms() - t_start;
    out.peak_device_bytes = cres.peak_device_bytes;
    out.f32_reference = impl_->opts.f32_reference;

    // Interleave merged rows with [IMG_BREAK] rows:
    //   for by in 0..p_y-1: p_x projected rows; if by < p_y-1: img_break.
    out.emb_rows.resize(size_t(out.n_rows) * kM5VisionProjection);
    const float* brk = impl_->view.img_break;
    for (int by = 0; by < p_y; ++by) {
        float* dst = out.emb_rows.data() +
                     size_t(by * (p_x + 1)) * kM5VisionProjection;
        const float* src_rows =
            cres.merged_rows.data() + size_t(by * p_x) * kM5VisionProjection;
        std::memcpy(dst, src_rows, size_t(p_x) * kM5VisionProjection * sizeof(float));
        if (by + 1 < p_y) {
            std::memcpy(dst + size_t(p_x) * kM5VisionProjection, brk,
                        kM5VisionProjection * sizeof(float));
        }
    }
    return true;
}

}  // namespace m5
