#include "format/gguf_loader.h"

#include "common/half.h"
#include "m5/m5_quant.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace q4 {
namespace {

inline uint16_t rd16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}
inline uint32_t rd32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
inline uint64_t rd64(const uint8_t* p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}
inline float rd_f32(const uint8_t* p) {
    float v;
    std::memcpy(&v, p, 4);
    return v;
}
inline double rd_f64(const uint8_t* p) {
    double v;
    std::memcpy(&v, p, 8);
    return v;
}

inline float bf16_bits_to_f32(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint64_t align_up(uint64_t v, uint64_t a) {
    if (a <= 1) return v;
    return (v + a - 1) / a * a;
}

size_t kv_scalar_bytes(uint32_t t) {
    switch (t) {
        case GGUF_KV_U8:
        case GGUF_KV_I8:
        case GGUF_KV_BOOL: return 1;
        case GGUF_KV_U16:
        case GGUF_KV_I16: return 2;
        case GGUF_KV_U32:
        case GGUF_KV_I32:
        case GGUF_KV_F32: return 4;
        case GGUF_KV_U64:
        case GGUF_KV_I64:
        case GGUF_KV_F64: return 8;
        default: return 0;
    }
}

struct Cursor {
    const uint8_t* base = nullptr;
    size_t size = 0;
    size_t pos = 0;
    bool ok = true;
    std::string err;

    bool need(size_t n) {
        if (!ok) return false;
        if (n > size || pos > size - n) {
            ok = false;
            err = "truncated GGUF header";
            return false;
        }
        return true;
    }
    uint8_t u8() {
        if (!need(1)) return 0;
        return base[pos++];
    }
    uint32_t u32() {
        if (!need(4)) return 0;
        const uint32_t v = rd32(base + pos);
        pos += 4;
        return v;
    }
    uint64_t u64() {
        if (!need(8)) return 0;
        const uint64_t v = rd64(base + pos);
        pos += 8;
        return v;
    }
    void skip(uint64_t n) {
        if (!ok) return;
        if (n > uint64_t(size) || uint64_t(pos) > uint64_t(size) - n) {
            ok = false;
            err = "truncated GGUF header";
            return;
        }
        pos += size_t(n);
    }
    std::string str() {
        const uint64_t n = u64();
        if (!ok || n > (1ull << 24)) {
            if (ok) {
                ok = false;
                err = "GGUF string too large";
            }
            return {};
        }
        if (!need(size_t(n))) return {};
        std::string s(reinterpret_cast<const char*>(base + pos), size_t(n));
        pos += size_t(n);
        return s;
    }
};

bool parse_split_name(const std::string& path, std::string& prefix, int& index, int& count,
                      std::string& suffix) {
    const size_t of = path.rfind("-of-");
    if (of == std::string::npos) return false;
    if (path.size() < 20) return false;
    // "...-NNNNN-of-MMMMM.gguf"
    const size_t dot = path.rfind(".gguf");
    if (dot == std::string::npos || dot != path.size() - 5) return false;
    const size_t count_start = of + 4;
    if (dot != count_start + 5) return false;
    for (size_t i = count_start; i < dot; ++i)
        if (path[i] < '0' || path[i] > '9') return false;
    const int total = std::stoi(path.substr(count_start, 5));
    if (total <= 0) return false;
    if (of < 6) return false;
    const size_t idx_dash = of - 6;
    if (path[idx_dash] != '-') return false;
    for (size_t i = idx_dash + 1; i < of; ++i)
        if (path[i] < '0' || path[i] > '9') return false;
    const int idx = std::stoi(path.substr(idx_dash + 1, 5));
    if (idx <= 0 || idx > total) return false;
    prefix = path.substr(0, idx_dash);
    index = idx;
    count = total;
    suffix = path.substr(of, dot - of) + ".gguf";
    return true;
}

}  // namespace

const char* gguf_type_name(uint32_t type) {
    switch (type) {
        case GGUF_TYPE_F32: return "F32";
        case GGUF_TYPE_F16: return "F16";
        case GGUF_TYPE_Q8_0: return "Q8_0";
        case GGUF_TYPE_Q2_K: return "Q2_K";
        case GGUF_TYPE_Q3_K: return "Q3_K";
        case GGUF_TYPE_Q4_K: return "Q4_K";
        case GGUF_TYPE_Q5_K: return "Q5_K";
        case GGUF_TYPE_Q6_K: return "Q6_K";
        case GGUF_TYPE_BF16: return "BF16";
        case GGUF_TYPE_Q2_0: return "Q2_0";
        default: return "UNKNOWN";
    }
}

bool gguf_type_supported(uint32_t type) {
    return gguf_block_elems(type) != 0;
}

uint32_t gguf_block_elems(uint32_t type) {
    switch (type) {
        case GGUF_TYPE_F32:
        case GGUF_TYPE_F16:
        case GGUF_TYPE_BF16: return 1;
        case GGUF_TYPE_Q8_0: return 32;
        case GGUF_TYPE_Q2_K:
        case GGUF_TYPE_Q3_K:
        case GGUF_TYPE_Q4_K:
        case GGUF_TYPE_Q5_K:
        case GGUF_TYPE_Q6_K:
        case GGUF_TYPE_IQ2_XXS:
        case GGUF_TYPE_IQ2_XS:
        case GGUF_TYPE_IQ3_XXS:
        case GGUF_TYPE_IQ3_S:
        case GGUF_TYPE_IQ2_S:
        case GGUF_TYPE_IQ4_XS: return 256;
        case GGUF_TYPE_Q2_0: return 64;
        default: return 0;
    }
}

uint32_t gguf_block_bytes(uint32_t type) {
    switch (type) {
        case GGUF_TYPE_F32: return 4;
        case GGUF_TYPE_F16:
        case GGUF_TYPE_BF16: return 2;
        case GGUF_TYPE_Q8_0: return 34;
        case GGUF_TYPE_Q2_K: return 84;
        case GGUF_TYPE_Q3_K: return 110;
        case GGUF_TYPE_Q4_K: return 144;
        case GGUF_TYPE_Q5_K: return 176;
        case GGUF_TYPE_Q6_K: return 210;
        case GGUF_TYPE_IQ2_XXS: return 66;
        case GGUF_TYPE_IQ2_XS: return 74;
        case GGUF_TYPE_IQ3_XXS: return 98;
        case GGUF_TYPE_IQ3_S: return 110;
        case GGUF_TYPE_IQ2_S: return 82;
        case GGUF_TYPE_IQ4_XS: return 136;
        case GGUF_TYPE_Q2_0: return 18;
        default: return 0;
    }
}

uint64_t gguf_row_bytes(uint32_t type, uint64_t ne0) {
    const uint32_t be = gguf_block_elems(type);
    const uint32_t bb = gguf_block_bytes(type);
    if (be == 0 || bb == 0 || ne0 == 0 || (ne0 % be) != 0) return 0;
    return (ne0 / be) * uint64_t(bb);
}

uint16_t gguf_float_to_bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return uint16_t(u >> 16);
}

void gguf_dequant_row(uint32_t type, const uint8_t* src, int64_t ne0, float* dst) {
    if (ne0 < 0) throw std::runtime_error("gguf_dequant_row: negative ne0");
    const uint64_t n = uint64_t(ne0);
    switch (type) {
        case GGUF_TYPE_F32: {
            for (uint64_t i = 0; i < n; ++i) dst[i] = rd_f32(src + 4 * i);
            return;
        }
        case GGUF_TYPE_F16: {
            for (uint64_t i = 0; i < n; ++i) dst[i] = half_to_float(rd16(src + 2 * i));
            return;
        }
        case GGUF_TYPE_BF16: {
            for (uint64_t i = 0; i < n; ++i) dst[i] = bf16_bits_to_f32(rd16(src + 2 * i));
            return;
        }
        case GGUF_TYPE_Q8_0: {
            if ((n % 32) != 0) throw std::runtime_error("Q8_0 row not multiple of 32");
            const uint64_t nb = n / 32;
            for (uint64_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * 34;
                const float d = half_to_float(rd16(blk));
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                float* out = dst + b * 32;
                for (int i = 0; i < 32; ++i) out[i] = d * float(qs[i]);
            }
            return;
        }
        case GGUF_TYPE_IQ2_XXS:
        case GGUF_TYPE_IQ2_XS:
        case GGUF_TYPE_IQ3_XXS:
        case GGUF_TYPE_IQ3_S:
        case GGUF_TYPE_IQ2_S:
        case GGUF_TYPE_IQ4_XS: {
            m5::dequant_row(type, src, ne0, dst);
            return;
        }
        case GGUF_TYPE_Q2_0: {
            // GSQ-RCO Q2_0: 64 values / 18-byte block = fp16 d + 16 bytes of
            // 2-bit codes (LSB-first pairs). value = (code - 1) * d.
            if ((n % 64) != 0) throw std::runtime_error("Q2_0 row not multiple of 64");
            const uint64_t nb = n / 64;
            for (uint64_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * 18;
                const float d = half_to_float(rd16(blk));
                const uint8_t* qs = blk + 2;
                float* out = dst + b * 64;
                for (int i = 0; i < 64; ++i) {
                    const uint32_t code = (uint32_t(qs[i >> 2]) >> (2 * (i & 3))) & 3u;
                    out[i] = float(int(code) - 1) * d;
                }
            }
            return;
        }
        case GGUF_TYPE_Q2_K: {
            // block_q2_K (84 B): scales[16], qs[64], d(fp16), dmin(fp16).
            if ((n % 256) != 0) throw std::runtime_error("Q2_K row not multiple of 256");
            const uint64_t nb = n / 256;
            for (uint64_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * 84;
                const uint8_t* scales = blk;
                const uint8_t* q = blk + 16;
                const float d = half_to_float(rd16(blk + 80));
                const float dmin = half_to_float(rd16(blk + 82));
                float* out = dst + b * 256;
                int is = 0;
                for (int n128 = 0; n128 < 256; n128 += 128) {
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        uint8_t sc = scales[is++];
                        const float dl0 = d * float(sc & 0xFu);
                        const float ml0 = dmin * float(sc >> 4);
                        for (int l = 0; l < 16; ++l) {
                            const int qv = (q[l] >> shift) & 3;
                            out[n128 + j * 32 + l] = dl0 * float(qv) - ml0;
                        }
                        sc = scales[is++];
                        const float dl1 = d * float(sc & 0xFu);
                        const float ml1 = dmin * float(sc >> 4);
                        for (int l = 0; l < 16; ++l) {
                            const int qv = (q[16 + l] >> shift) & 3;
                            out[n128 + j * 32 + 16 + l] = dl1 * float(qv) - ml1;
                        }
                        shift += 2;
                    }
                    q += 32;
                }
            }
            return;
        }
        case GGUF_TYPE_Q3_K: {
            // block_q3_K (110 B): hmask[32], qs[64], scales[12], d(fp16).
            if ((n % 256) != 0) throw std::runtime_error("Q3_K row not multiple of 256");
            const uint64_t nb = n / 256;
            for (uint64_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * 110;
                const uint8_t* hm = blk;        // [32]
                const uint8_t* q = blk + 32;    // [64]
                const uint8_t* sraw = blk + 96; // [12]
                const float dall = half_to_float(rd16(blk + 108));
                // Unpack 16 6-bit signed scales (stored biased by +32) into 16
                // byte slots; the high 2 bits of every nibble pair live in the
                // 12-byte tail.
                const uint32_t a0 = rd32(sraw + 0);
                const uint32_t a1 = rd32(sraw + 4);
                const uint32_t tmp = rd32(sraw + 8);
                uint32_t w[4];
                constexpr uint32_t kLo4 = 0x0f0f0f0fu;
                constexpr uint32_t kHi2 = 0x03030303u;
                w[0] = (a0 & kLo4) | (((tmp >> 0) & kHi2) << 4);
                w[1] = (a1 & kLo4) | (((tmp >> 2) & kHi2) << 4);
                w[2] = ((a0 >> 4) & kLo4) | (((tmp >> 4) & kHi2) << 4);
                w[3] = ((a1 >> 4) & kLo4) | (((tmp >> 6) & kHi2) << 4);
                int8_t sc8[16];
                std::memcpy(sc8, w, 16);
                float* out = dst + b * 256;
                int is = 0;
                uint8_t m = 1;
                for (int n128 = 0; n128 < 256; n128 += 128) {
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        const float dl0 = dall * float(int(sc8[is++]) - 32);
                        for (int l = 0; l < 16; ++l) {
                            const int lo = (q[l] >> shift) & 3;
                            const int hi = (hm[l] & m) ? 0 : -4;
                            out[n128 + j * 32 + l] = dl0 * float(lo + hi);
                        }
                        const float dl1 = dall * float(int(sc8[is++]) - 32);
                        for (int l = 0; l < 16; ++l) {
                            const int lo = (q[16 + l] >> shift) & 3;
                            const int hi = (hm[16 + l] & m) ? 0 : -4;
                            out[n128 + j * 32 + 16 + l] = dl1 * float(lo + hi);
                        }
                        shift += 2;
                        m = uint8_t(m << 1);
                    }
                    q += 32;
                }
            }
            return;
        }
        case GGUF_TYPE_Q4_K: {
            // block_q4_K (144 B): d(fp16), dmin(fp16), scales[12], qs[128].
            if ((n % 256) != 0) throw std::runtime_error("Q4_K row not multiple of 256");
            const uint64_t nb = n / 256;
            for (uint64_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * 144;
                const float d = half_to_float(rd16(blk + 0));
                const float dmin = half_to_float(rd16(blk + 2));
                const uint8_t* sb = blk + 4;
                const uint8_t* q = blk + 16;
                float* out = dst + b * 256;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    auto scale_min = [&](int idx, float& ds, float& mn) {
                        uint32_t sc, m;
                        if (idx < 4) {
                            sc = sb[idx] & 63u;
                            m = (sb[idx + 4] & 63u);
                        } else {
                            sc = (sb[idx + 4] & 0xFu) | ((sb[idx - 4] >> 6) << 4);
                            m = (sb[idx + 4] >> 4) | ((sb[idx] >> 6) << 4);
                        }
                        ds = d * float(sc);
                        mn = dmin * float(m);
                    };
                    float d1, m1, d2, m2;
                    scale_min(is + 0, d1, m1);
                    scale_min(is + 1, d2, m2);
                    for (int l = 0; l < 32; ++l) out[j + l] = d1 * float(q[l] & 0xFu) - m1;
                    for (int l = 0; l < 32; ++l) out[j + 32 + l] = d2 * float(q[l] >> 4) - m2;
                    q += 32;
                    is += 2;
                }
            }
            return;
        }
        case GGUF_TYPE_Q5_K: {
            // block_q5_K (176 B): d, dmin, scales[12], qh[32], qs[128].
            if ((n % 256) != 0) throw std::runtime_error("Q5_K row not multiple of 256");
            const uint64_t nb = n / 256;
            for (uint64_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * 176;
                const float d = half_to_float(rd16(blk + 0));
                const float dmin = half_to_float(rd16(blk + 2));
                const uint8_t* sb = blk + 4;
                const uint8_t* qh = blk + 16;
                const uint8_t* ql = blk + 48;
                float* out = dst + b * 256;
                int is = 0;
                uint8_t u1 = 1, u2 = 2;
                for (int j = 0; j < 256; j += 64) {
                    auto scale_min = [&](int idx, float& ds, float& mn) {
                        uint32_t sc, m;
                        if (idx < 4) {
                            sc = sb[idx] & 63u;
                            m = (sb[idx + 4] & 63u);
                        } else {
                            sc = (sb[idx + 4] & 0xFu) | ((sb[idx - 4] >> 6) << 4);
                            m = (sb[idx + 4] >> 4) | ((sb[idx] >> 6) << 4);
                        }
                        ds = d * float(sc);
                        mn = dmin * float(m);
                    };
                    float d1, m1, d2, m2;
                    scale_min(is + 0, d1, m1);
                    scale_min(is + 1, d2, m2);
                    for (int l = 0; l < 32; ++l) {
                        const int v = int(ql[l] & 0xFu) + ((qh[l] & u1) ? 16 : 0);
                        out[j + l] = d1 * float(v) - m1;
                    }
                    for (int l = 0; l < 32; ++l) {
                        const int v = int(ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0);
                        out[j + 32 + l] = d2 * float(v) - m2;
                    }
                    ql += 32;
                    is += 2;
                    u1 = uint8_t(u1 << 2);
                    u2 = uint8_t(u2 << 2);
                }
            }
            return;
        }
        case GGUF_TYPE_Q6_K: {
            // block_q6_K (210 B): ql[128], qh[64], scales[16] int8, d(fp16).
            if ((n % 256) != 0) throw std::runtime_error("Q6_K row not multiple of 256");
            const uint64_t nb = n / 256;
            for (uint64_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * 210;
                const uint8_t* ql = blk;
                const uint8_t* qh = blk + 128;
                const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
                const float d = half_to_float(rd16(blk + 208));
                float* out = dst + b * 256;
                for (int n128 = 0; n128 < 256; n128 += 128) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l >> 4;
                        const int q1 = int((ql[l] & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                        const int q2 = int((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                        const int q3 = int((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                        const int q4 = int((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                        out[n128 + l + 0] = d * float(sc[is + 0]) * float(q1);
                        out[n128 + l + 32] = d * float(sc[is + 2]) * float(q2);
                        out[n128 + l + 64] = d * float(sc[is + 4]) * float(q3);
                        out[n128 + l + 96] = d * float(sc[is + 6]) * float(q4);
                    }
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
            return;
        }
        default:
            throw std::runtime_error(std::string("gguf_dequant_row: unsupported type ") +
                                     std::to_string(type));
    }
}

// ---------------------------------------------------------------------------
// GgufFile
// ---------------------------------------------------------------------------

GgufFile::GgufFile() = default;
GgufFile::~GgufFile() { close(); }
GgufFile::GgufFile(GgufFile&& o) noexcept { *this = std::move(o); }
GgufFile& GgufFile::operator=(GgufFile&& o) noexcept {
    if (this != &o) {
        close();
        shards_ = std::move(o.shards_);
        kvs_ = std::move(o.kvs_);
        tensors_ = std::move(o.tensors_);
        index_ = std::move(o.index_);
        first_path_ = std::move(o.first_path_);
        architecture_ = std::move(o.architecture_);
        file_bytes_total_ = o.file_bytes_total_;
        for (auto& s : o.shards_) {
            s.fd = -1;
            s.map = nullptr;
            s.size = 0;
        }
        o.shards_.clear();
        o.tensors_.clear();
        o.index_.clear();
        o.file_bytes_total_ = 0;
    }
    return *this;
}

void GgufFile::close() {
    for (auto& s : shards_) {
        if (s.map && s.map != MAP_FAILED) {
            ::munmap(s.map, s.size);
        }
        if (s.fd >= 0) ::close(s.fd);
    }
    shards_.clear();
    kvs_.clear();
    tensors_.clear();
    index_.clear();
    architecture_.clear();
    file_bytes_total_ = 0;
}

bool GgufFile::map_shard(const std::string& path, Shard& s, std::string& err) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        err = "cannot open shard " + path + ": " + std::strerror(errno);
        return false;
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
        err = "cannot stat shard " + path;
        ::close(fd);
        return false;
    }
    const size_t fsize = size_t(st.st_size);
    const char* ah_env = std::getenv("M5_GGUF_ANON_HUGE");
    const bool anon_huge =
        ah_env && !(std::strcmp(ah_env, "0") == 0 || std::strcmp(ah_env, "off") == 0) &&
        fsize >= (size_t(64) << 20);
    if (anon_huge) {
        // Anonymous 2 MiB THP copy: file-backed MADV_HUGEPAGE is a no-op on
        // this ext4 setup (FilePmdMapped stays 0); the copy gives real huge
        // pages for the 35.6 GiB expert region at the cost of a one-time copy.
        const size_t map_bytes = fsize;
        void* a = ::mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (a != MAP_FAILED) {
            (void)::madvise(a, map_bytes, MADV_HUGEPAGE);
            uint8_t* dst = static_cast<uint8_t*>(a);
            const unsigned nthr = 8;
            const size_t chunk = size_t(64) << 20;
            const size_t nch = (fsize + chunk - 1) / chunk;
            std::atomic<size_t> next{0};
            std::vector<std::thread> th;
            th.reserve(nthr - 1);
            auto work = [&]() {
                for (;;) {
                    const size_t ci = next.fetch_add(1);
                    if (ci >= nch) break;
                    const size_t off = ci * chunk;
                    const size_t len = std::min(chunk, fsize - off);
                    size_t got = 0;
                    while (got < len) {
                        const ssize_t r = ::pread(fd, dst + off + got, len - got,
                                                  off_t(off + got));
                        if (r <= 0) break;
                        got += size_t(r);
                    }
                }
            };
            for (unsigned i = 1; i < nthr; ++i) th.emplace_back(work);
            work();
            for (auto& t : th) t.join();
            s.fd = fd;
            s.map = dst;
            s.size = fsize;
            return true;
        }
    }
    void* m = ::mmap(nullptr, fsize, PROT_READ, MAP_SHARED, fd, 0);
    if (m == MAP_FAILED) {
        err = "mmap shard " + path + " failed: " + std::strerror(errno);
        ::close(fd);
        return false;
    }
    {
        const char* hp = std::getenv("M5_HUGEPAGE");
        const bool on = !(hp && (std::strcmp(hp, "0") == 0 || std::strcmp(hp, "off") == 0));
        // Advisory: file-backed THP works only when the kernel/fs supports
        // read-only THP for the mapping; harmless no-op otherwise.
        if (on) (void)::madvise(m, fsize, MADV_HUGEPAGE);
    }
    s.fd = fd;
    s.map = reinterpret_cast<uint8_t*>(m);
    s.size = fsize;
    return true;
}

bool GgufFile::parse_shard_header(Shard& s, const std::string& path,
                                  std::unordered_map<std::string, Kv>& kvs,
                                  std::vector<GgufTensorRef>& local_tensors, std::string& err) {
    Cursor c;
    c.base = s.map;
    c.size = s.size;
    if (!c.need(4) || std::memcmp(c.base, "GGUF", 4) != 0) {
        err = path + ": bad GGUF magic";
        return false;
    }
    c.pos = 4;
    const uint32_t ver = c.u32();
    if (ver != 3) {
        err = path + ": unsupported GGUF version " + std::to_string(ver);
        return false;
    }
    const uint64_t n_tensors = c.u64();
    const uint64_t n_kv = c.u64();
    if (!c.ok) {
        err = path + ": " + c.err;
        return false;
    }
    if (n_tensors > (1ull << 24) || n_kv > (1ull << 24)) {
        err = path + ": unreasonable tensor/KV count";
        return false;
    }
    for (uint64_t i = 0; i < n_kv; ++i) {
        const std::string key = c.str();
        const uint32_t t = c.u32();
        if (!c.ok) {
            err = path + ": " + c.err;
            return false;
        }
        Kv kv;
        kv.type = t;
        if (t == GGUF_KV_ARR) {
            kv.is_array = true;
            kv.elem_type = c.u32();
            kv.count = c.u64();
            if (!c.ok) {
                err = path + ": " + c.err;
                return false;
            }
            if (kv.elem_type == GGUF_KV_STR) {
                // Skip string arrays (tokenizer vocab/merges) without storing.
                for (uint64_t e = 0; e < kv.count && c.ok; ++e) {
                    const uint64_t len = c.u64();
                    c.skip(len);
                }
                kv.skipped = true;
            } else {
                const size_t eb = kv_scalar_bytes(kv.elem_type);
                if (eb == 0) {
                    err = path + ": unsupported KV array element type " +
                          std::to_string(kv.elem_type);
                    return false;
                }
                if (kv.count > (1ull << 30) / eb) {
                    err = path + ": KV array too large";
                    return false;
                }
                const uint64_t nb = kv.count * uint64_t(eb);
                if (kv.count <= 65536) {
                    if (!c.need(size_t(nb))) {
                        err = path + ": " + c.err;
                        return false;
                    }
                    kv.bytes.assign(c.base + c.pos, c.base + c.pos + size_t(nb));
                }
                c.skip(nb);
                if (kv.count > 65536) kv.skipped = true;
            }
        } else if (t == GGUF_KV_STR) {
            const std::string sv = c.str();
            if (sv.size() <= 65536) kv.str = sv;
            else kv.skipped = true;
        } else {
            const size_t sb = kv_scalar_bytes(t);
            if (sb == 0) {
                err = path + ": unsupported KV type " + std::to_string(t) + " for key " + key;
                return false;
            }
            if (!c.need(sb)) {
                err = path + ": " + c.err;
                return false;
            }
            kv.bytes.assign(c.base + c.pos, c.base + c.pos + sb);
            c.pos += sb;
        }
        if (!c.ok) {
            err = path + ": " + c.err;
            return false;
        }
        // Split bookkeeping keys live per shard; model KVs are global.
        if (key.rfind("split.", 0) == 0) {
            // Parse split.no / split.count here for shard validation.
            auto as_int = [&]() -> int64_t {
                if (kv.is_array || kv.str.size() || kv.bytes.empty()) return -1;
                switch (kv.type) {
                    case GGUF_KV_U8: return int64_t(kv.bytes[0]);
                    case GGUF_KV_I8: return int64_t(int8_t(kv.bytes[0]));
                    case GGUF_KV_U16: { uint16_t v; std::memcpy(&v, kv.bytes.data(), 2); return v; }
                    case GGUF_KV_I16: { int16_t v; std::memcpy(&v, kv.bytes.data(), 2); return v; }
                    case GGUF_KV_U32: { uint32_t v; std::memcpy(&v, kv.bytes.data(), 4); return v; }
                    case GGUF_KV_I32: { int32_t v; std::memcpy(&v, kv.bytes.data(), 4); return v; }
                    case GGUF_KV_U64: { uint64_t v; std::memcpy(&v, kv.bytes.data(), 8); return int64_t(v); }
                    case GGUF_KV_I64: { int64_t v; std::memcpy(&v, kv.bytes.data(), 8); return v; }
                    default: return -1;
                }
            };
            if (key == "split.no") s.split_no = int(as_int());
            else if (key == "split.count") s.split_count = int(as_int());
            else if (key == "split.tensors.count") s.split_tensors = as_int();
        } else if (kvs.find(key) == kvs.end() || key.rfind("general.", 0) == 0) {
            kvs[key] = std::move(kv);
        }
    }
    const uint64_t align = [&]() {
        auto it = kvs.find("general.alignment");
        if (it != kvs.end() && !it->second.bytes.empty() && it->second.bytes.size() == 4) {
            uint32_t a;
            std::memcpy(&a, it->second.bytes.data(), 4);
            if (a != 0) return uint64_t(a);
        }
        return uint64_t(32);
    }();
    local_tensors.clear();
    local_tensors.reserve(size_t(n_tensors));
    std::vector<uint64_t> offsets;
    offsets.reserve(size_t(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensorRef tr;
        tr.name = c.str();
        const uint32_t nd = c.u32();
        if (!c.ok || nd == 0 || nd > 4) {
            err = path + ": bad tensor header for " + tr.name;
            return false;
        }
        tr.dims.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) tr.dims[d] = c.u64();
        tr.type = c.u32();
        const uint64_t off = c.u64();
        if (!c.ok) {
            err = path + ": " + c.err;
            return false;
        }
        if (!gguf_type_supported(tr.type)) {
            err = path + ": tensor " + tr.name + " has unsupported ggml type " +
                  std::to_string(tr.type);
            return false;
        }
        const uint32_t be = gguf_block_elems(tr.type);
        const uint32_t bb = gguf_block_bytes(tr.type);
        if (tr.dims[0] == 0 || (tr.dims[0] % be) != 0) {
            err = path + ": tensor " + tr.name + " ne0=" + std::to_string(tr.dims[0]) +
                  " not divisible by block size " + std::to_string(be);
            return false;
        }
        tr.row_bytes = (tr.dims[0] / be) * uint64_t(bb);
        uint64_t numel = 1;
        for (uint64_t d : tr.dims) {
            if (d != 0 && numel > (UINT64_MAX / d)) {
                err = path + ": tensor " + tr.name + " element count overflow";
                return false;
            }
            numel *= d;
        }
        if ((numel % be) != 0) {
            err = path + ": tensor " + tr.name + " numel not block-aligned";
            return false;
        }
        tr.nbytes = (numel / be) * uint64_t(bb);
        if (tr.dims.size() >= 3) {
            if (tr.dims[1] != 0 && tr.row_bytes > UINT64_MAX / tr.dims[1]) {
                err = path + ": tensor " + tr.name + " expert stride overflow";
                return false;
            }
            tr.expert_bytes = tr.row_bytes * tr.dims[1];
        } else {
            tr.expert_bytes = tr.nbytes;
        }
        offsets.push_back(off);
        tr.data = nullptr;
        tr.shard = -1;
        local_tensors.push_back(std::move(tr));
    }
    // The data section begins after the full header (KV section followed by
    // the tensor directory), aligned to general.alignment.
    s.data_start = align_up(uint64_t(c.pos), align);
    if (s.data_start > s.size) {
        err = path + ": data section starts past EOF";
        return false;
    }
    const uint64_t data_bytes = uint64_t(s.size) - s.data_start;
    for (size_t i = 0; i < local_tensors.size(); ++i) {
        const uint64_t off = offsets[i];
        if (off > data_bytes || local_tensors[i].nbytes > data_bytes - off) {
            err = path + ": tensor " + local_tensors[i].name +
                  " payload out of bounds (off=" + std::to_string(off) +
                  " bytes=" + std::to_string(local_tensors[i].nbytes) + ")";
            return false;
        }
        local_tensors[i].data = s.map + s.data_start + off;
    }
    return true;
}

bool GgufFile::advise_tensor_mapping(std::string_view name, GgufMmapAdvice advice) const {
    const GgufTensorRef* t = find(name);
    if (!t || !t->data || t->nbytes == 0 || t->shard < 0 ||
        size_t(t->shard) >= shards_.size()) return false;
    const long ps = ::sysconf(_SC_PAGESIZE);
    if (ps <= 0) return false;
    const uintptr_t page_mask = uintptr_t(ps) - 1;
    uintptr_t lo = reinterpret_cast<uintptr_t>(t->data) & ~page_mask;
    uintptr_t hi = (reinterpret_cast<uintptr_t>(t->data) + size_t(t->nbytes) + page_mask) &
                   ~page_mask;
    const Shard& s = shards_[size_t(t->shard)];
    const uintptr_t mlo = reinterpret_cast<uintptr_t>(s.map);
    const uintptr_t mhi = mlo + s.size;
    if (lo < mlo) lo = mlo;
    if (hi > mhi) hi = mhi;
    if (hi <= lo) return false;
    const size_t len = size_t(hi - lo);
    void* addr = reinterpret_cast<void*>(lo);
    if (advice == GgufMmapAdvice::Random) {
        // File-backed MADV_HUGEPAGE makes every cold random fault pull a
        // multi-MiB readahead window on this kernel; clear it for the n-gram
        // table before enabling MADV_RANDOM.
#ifdef MADV_NOHUGEPAGE
        (void)::madvise(addr, len, MADV_NOHUGEPAGE);
#endif
        return ::madvise(addr, len, MADV_RANDOM) == 0;
    }
    if (advice == GgufMmapAdvice::WillNeed) {
#ifdef MADV_NOHUGEPAGE
        (void)::madvise(addr, len, MADV_NOHUGEPAGE);
#endif
        return ::madvise(addr, len, MADV_WILLNEED) == 0;
    }
    return ::madvise(addr, len, MADV_SEQUENTIAL) == 0;
}

GgufFile::GgufPrefetchResult GgufFile::prefetch_tensor_pages(std::string_view name, int nthreads,
                                                             size_t chunk_bytes,
                                                             bool skip_if_resident) const {
    GgufPrefetchResult r;
    const GgufTensorRef* t = find(name);
    if (!t || !t->data || t->nbytes == 0 || t->shard < 0 ||
        size_t(t->shard) >= shards_.size()) {
        r.err = "prefetch: tensor not mapped";
        return r;
    }
    const Shard& s = shards_[size_t(t->shard)];
    if (s.fd < 0) {
        r.err = "prefetch: invalid shard fd";
        return r;
    }
    const long ps = ::sysconf(_SC_PAGESIZE);
    if (ps <= 0) {
        r.err = "prefetch: invalid page size";
        return r;
    }
    const size_t page = size_t(ps);
    const uintptr_t page_mask = uintptr_t(ps) - 1;
    uintptr_t lo = reinterpret_cast<uintptr_t>(t->data) & ~page_mask;
    uintptr_t hi = (reinterpret_cast<uintptr_t>(t->data) + size_t(t->nbytes) + page_mask) &
                   ~page_mask;
    const uintptr_t mlo = reinterpret_cast<uintptr_t>(s.map);
    const uintptr_t mhi = mlo + s.size;
    if (lo < mlo) lo = mlo;
    if (hi > mhi) hi = mhi;
    if (hi <= lo) {
        r.err = "prefetch: empty mapped range";
        return r;
    }
    const size_t span = size_t(hi - lo);
    const size_t npages = span / page;
    r.bytes = size_t(t->nbytes);
    if (skip_if_resident && npages > 0) {
        std::vector<uint8_t> vec(npages);
        if (::mincore(reinterpret_cast<void*>(lo), span, vec.data()) == 0) {
            size_t res = 0;
            for (size_t i = 0; i < npages; ++i) res += (vec[i] & 1u) ? 1u : 0u;
            r.resident_bytes = res * page;
            r.resident_frac = double(res) / double(npages);
            if (res * size_t(1000) >= npages * size_t(999)) {
                r.ok = true;
                r.skipped_resident = true;
                return r;
            }
        }
    }
    const size_t off = size_t(t->data - s.map);
    const size_t len = size_t(t->nbytes);
    int nthr = nthreads < 1 ? 1 : nthreads;
    if (nthr > 16) nthr = 16;
    const size_t chunk = chunk_bytes < (size_t(64) << 10) ? (size_t(64) << 10) : chunk_bytes;
    std::atomic<bool> failed{false};
    std::atomic<int> fail_errno{0};
    auto work = [&](int tid) {
        std::vector<uint8_t> buf(chunk);
        const size_t lo_b = (len * size_t(tid)) / size_t(nthr);
        const size_t hi_b = (len * size_t(tid + 1)) / size_t(nthr);
        for (size_t p = lo_b; p < hi_b; p += chunk) {
            if (failed.load(std::memory_order_relaxed)) break;
            const size_t n = std::min(chunk, hi_b - p);
            size_t got = 0;
            while (got < n) {
                const ssize_t rd = ::pread(s.fd, buf.data() + got, n - got,
                                           off_t(off + p + got));
                if (rd <= 0) {
                    if (rd < 0) fail_errno.store(errno, std::memory_order_relaxed);
                    failed.store(true, std::memory_order_relaxed);
                    break;
                }
                got += size_t(rd);
            }
        }
    };
    if (nthr == 1) {
        work(0);
    } else {
        std::vector<std::thread> th;
        th.reserve(size_t(nthr - 1));
        for (int i = 1; i < nthr; ++i) th.emplace_back(work, i);
        work(0);
        for (auto& x : th) x.join();
    }
    if (failed.load()) {
        const int en = fail_errno.load();
        r.err = std::string("prefetch: pread failed") +
                (en ? std::string(": ") + std::strerror(en) : std::string());
        return r;
    }
    r.ok = true;
    return r;
}

bool GgufFile::open(const std::string& path_in, std::string& err) {
    close();
    namespace fs = std::filesystem;
    std::string path = path_in;
    std::error_code ec;
    if (fs::is_directory(fs::path(path), ec)) {
        std::string found;
        int n_found = 0;
        for (const auto& ent : fs::directory_iterator(fs::path(path), ec)) {
            if (ec) break;
            const std::string name = ent.path().filename().string();
            if (name.size() < 5 || name.compare(name.size() - 5, 5, ".gguf") != 0) continue;
            std::string prefix, suffix;
            int idx = 0, cnt = 0;
            if (parse_split_name(ent.path().string(), prefix, idx, cnt, suffix)) {
                if (idx != 1) continue;
                if (cnt != n_found && n_found > 0) continue;
                found = ent.path().string();
                n_found = cnt;
            } else if (n_found == 0) {
                // Single-file candidate; only use if no split found.
                if (found.empty()) found = ent.path().string();
            }
        }
        if (found.empty()) {
            err = "no .gguf file found in directory " + path;
            return false;
        }
        path = found;
    }
    if (!fs::exists(fs::path(path), ec)) {
        err = "GGUF path does not exist: " + path;
        return false;
    }
    first_path_ = path;
    std::vector<std::string> shard_paths;
    std::string prefix, suffix;
    int idx = 0, count = 0;
    if (parse_split_name(path, prefix, idx, count, suffix)) {
        shard_paths.reserve(size_t(count));
        char num[40];
        for (int i = 1; i <= count; ++i) {
            std::snprintf(num, sizeof(num), "-%05d-of-%05d.gguf", i, count);
            shard_paths.push_back(prefix + num);
        }
    } else {
        shard_paths.push_back(path);
    }

    std::vector<GgufTensorRef> all_tensors;
    int64_t split_tensor_count = -1;
    bool have_split_count = false;
    int expected_split_count = 0;
    for (size_t si = 0; si < shard_paths.size(); ++si) {
        const std::string& sp = shard_paths[si];
        Shard s;
        if (!map_shard(sp, s, err)) {
            close();
            return false;
        }
        std::unordered_map<std::string, Kv> local_kvs;
        std::vector<GgufTensorRef> local_tensors;
        if (!parse_shard_header(s, sp, local_kvs, local_tensors, err)) {
            ::munmap(s.map, s.size);
            ::close(s.fd);
            close();
            return false;
        }
        {
            auto it = local_kvs.find("split.count");
            if (it != local_kvs.end() && it->second.bytes.size() == 2) {
                uint16_t v;
                std::memcpy(&v, it->second.bytes.data(), 2);
                if (v != shard_paths.size()) {
                    err = sp + ": split.count=" + std::to_string(v) + " but discovered " +
                          std::to_string(shard_paths.size()) + " shards";
                    ::munmap(s.map, s.size);
                    ::close(s.fd);
                    close();
                    return false;
                }
            }
            if (s.split_no >= 0 && s.split_no != int(si)) {
                err = sp + ": split.no=" + std::to_string(s.split_no) + " expected " +
                      std::to_string(si);
                ::munmap(s.map, s.size);
                ::close(s.fd);
                close();
                return false;
            }
            if (s.split_count > 1) {
                if (expected_split_count == 0) expected_split_count = s.split_count;
                else if (expected_split_count != s.split_count) {
                    err = sp + ": inconsistent split.count";
                    ::munmap(s.map, s.size);
                    ::close(s.fd);
                    close();
                    return false;
                }
            }
            if (s.split_tensors >= 0) {
                if (!have_split_count) {
                    split_tensor_count = s.split_tensors;
                    have_split_count = true;
                } else if (split_tensor_count != s.split_tensors) {
                    err = sp + ": inconsistent split.tensors.count";
                    ::munmap(s.map, s.size);
                    ::close(s.fd);
                    close();
                    return false;
                }
            }
        }
        file_bytes_total_ += s.size;
        shards_.push_back(s);
        for (auto& [k, v] : local_kvs) {
            if (k.rfind("split.", 0) == 0) continue;
            if (kvs_.find(k) == kvs_.end()) kvs_.emplace(k, std::move(v));
        }
        for (auto& tr : local_tensors) {
            tr.shard = int(si);
            all_tensors.push_back(std::move(tr));
        }
    }
    if (expected_split_count != 0 && expected_split_count != int(shard_paths.size())) {
        err = "shard count mismatch";
        close();
        return false;
    }
    if (have_split_count && int64_t(all_tensors.size()) != split_tensor_count) {
        err = "tensor count " + std::to_string(all_tensors.size()) + " != split.tensors.count " +
              std::to_string(split_tensor_count);
        close();
        return false;
    }
    tensors_ = std::move(all_tensors);
    index_.reserve(tensors_.size() * 2);
    for (size_t i = 0; i < tensors_.size(); ++i) {
        auto [it, inserted] = index_.emplace(tensors_[i].name, i);
        if (!inserted) {
            err = "duplicate GGUF tensor name: " + tensors_[i].name;
            close();
            return false;
        }
    }
    {
        auto it = kvs_.find("general.architecture");
        if (it != kvs_.end()) architecture_ = it->second.str;
    }
    return true;
}

const GgufTensorRef* GgufFile::find(std::string_view name) const {
    auto it = index_.find(std::string(name));
    if (it == index_.end()) return nullptr;
    return &tensors_[it->second];
}

bool GgufFile::has_kv(std::string_view key) const {
    return kvs_.find(std::string(key)) != kvs_.end();
}

bool GgufFile::get_u64(std::string_view key, uint64_t& out) const {
    auto it = kvs_.find(std::string(key));
    if (it == kvs_.end()) return false;
    const Kv& kv = it->second;
    if (kv.is_array || kv.type == GGUF_KV_STR || kv.bytes.empty()) return false;
    switch (kv.type) {
        case GGUF_KV_U8: out = kv.bytes[0]; return true;
        case GGUF_KV_BOOL: out = kv.bytes[0] ? 1 : 0; return true;
        case GGUF_KV_I8: out = uint64_t(int64_t(int8_t(kv.bytes[0]))); return true;
        case GGUF_KV_U16: { uint16_t v; std::memcpy(&v, kv.bytes.data(), 2); out = v; return true; }
        case GGUF_KV_I16: { int16_t v; std::memcpy(&v, kv.bytes.data(), 2); out = uint64_t(int64_t(v)); return true; }
        case GGUF_KV_U32: { uint32_t v; std::memcpy(&v, kv.bytes.data(), 4); out = v; return true; }
        case GGUF_KV_I32: { int32_t v; std::memcpy(&v, kv.bytes.data(), 4); out = uint64_t(int64_t(v)); return true; }
        case GGUF_KV_U64: { uint64_t v; std::memcpy(&v, kv.bytes.data(), 8); out = v; return true; }
        case GGUF_KV_I64: { int64_t v; std::memcpy(&v, kv.bytes.data(), 8); out = uint64_t(v); return true; }
        default: return false;
    }
}

bool GgufFile::get_i64(std::string_view key, int64_t& out) const {
    uint64_t u = 0;
    if (!get_u64(key, u)) return false;
    out = int64_t(u);
    return true;
}

bool GgufFile::get_f64(std::string_view key, double& out) const {
    auto it = kvs_.find(std::string(key));
    if (it == kvs_.end()) return false;
    const Kv& kv = it->second;
    if (kv.is_array || kv.bytes.empty()) return false;
    if (kv.type == GGUF_KV_F32 && kv.bytes.size() == 4) {
        out = double(rd_f32(kv.bytes.data()));
        return true;
    }
    if (kv.type == GGUF_KV_F64 && kv.bytes.size() == 8) {
        out = rd_f64(kv.bytes.data());
        return true;
    }
    uint64_t u;
    if (get_u64(key, u)) {
        out = double(u);
        return true;
    }
    return false;
}

bool GgufFile::get_string(std::string_view key, std::string& out) const {
    auto it = kvs_.find(std::string(key));
    if (it == kvs_.end()) return false;
    if (it->second.is_array || it->second.type != GGUF_KV_STR) return false;
    out = it->second.str;
    return true;
}

uint64_t GgufFile::get_u64_or(std::string_view key, uint64_t fallback) const {
    uint64_t v = 0;
    return get_u64(key, v) ? v : fallback;
}

bool GgufFile::get_i64_array(std::string_view key, std::vector<int64_t>& out) const {
    auto it = kvs_.find(std::string(key));
    if (it == kvs_.end()) return false;
    const Kv& kv = it->second;
    if (!kv.is_array || kv.skipped || kv.elem_type == GGUF_KV_STR || kv.elem_type == GGUF_KV_ARR)
        return false;
    const size_t eb = kv_scalar_bytes(kv.elem_type);
    if (eb == 0 || kv.bytes.size() != size_t(kv.count) * eb) return false;
    out.resize(size_t(kv.count));
    for (uint64_t i = 0; i < kv.count; ++i) {
        const uint8_t* p = kv.bytes.data() + size_t(i) * eb;
        switch (kv.elem_type) {
            case GGUF_KV_U8: out[size_t(i)] = p[0]; break;
            case GGUF_KV_BOOL: out[size_t(i)] = p[0] ? 1 : 0; break;
            case GGUF_KV_I8: out[size_t(i)] = int64_t(int8_t(p[0])); break;
            case GGUF_KV_U16: { uint16_t v; std::memcpy(&v, p, 2); out[size_t(i)] = v; break; }
            case GGUF_KV_I16: { int16_t v; std::memcpy(&v, p, 2); out[size_t(i)] = v; break; }
            case GGUF_KV_U32: { uint32_t v; std::memcpy(&v, p, 4); out[size_t(i)] = v; break; }
            case GGUF_KV_I32: { int32_t v; std::memcpy(&v, p, 4); out[size_t(i)] = v; break; }
            case GGUF_KV_U64: { uint64_t v; std::memcpy(&v, p, 8); out[size_t(i)] = int64_t(v); break; }
            case GGUF_KV_I64: { int64_t v; std::memcpy(&v, p, 8); out[size_t(i)] = v; break; }
            default: return false;
        }
    }
    return true;
}

}  // namespace q4
