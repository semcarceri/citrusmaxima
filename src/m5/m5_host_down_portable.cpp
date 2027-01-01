// Portable baseline CPU implementation for the Mistral 5 repacked-down
// sidecar ("M5DNSC01") and its generator.
//
// This translation unit is compiled WITHOUT AVX-512 (and, for the host-only
// sidecar tool, without AVX2) flags so the generator and sidecar loader run on
// any x86-64 CPU, including AVX2-only Zen 3 / Intel 10th-gen systems (no SIGILL).
// The AVX-512 host expert kernels stay in m5_host_avx512.cpp behind runtime
// CPUID dispatch.
#include "m5/m5_host_avx512.h"

#include "m5/m5_quant.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace m5 {

// ---------------------------------------------------------------------------
// [PROTOTYPE / G1 experiment] Column-tile nibble-packed down projection.
// Layout for one down expert (K rows, N cols, N%256==0, K%32==0):
//   blocks b = 0..N/256-1, each block:
//     codes : [tile 0..7][col 0..31][chunk 0..K/32-1][16B]
//             each byte packs 2 rows' 4-bit signed-grid-level code (low row 2i,
//             high row 2i+1); tile*32+col = input column within the 256 block.
//             nibble = level(0..7) | (negative ? 8 : 0).
//     odd   : [tile 0..7][row 0..K-1]  (1 byte/row/tile)
//             IQ3_S/IQ3_XXS: odd factor byte (1+2*nib);
//             IQ2_S: raw scale byte (low/high nibble for col<16 / >=16).
//     d     : [row 0..K-1] fp16 block scale (2 bytes/row, native little endian).
// Block bytes = 128*K + 8*K + 2*K = 138*K for all supported types.
// ---------------------------------------------------------------------------

static inline int iq3s_level(uint8_t mag) { return (int(mag) - 1) >> 1; }
static inline int iq3xxs_level(uint8_t mag) {
    switch (mag) {
        case 4: return 0; case 12: return 1; case 20: return 2; case 28: return 3;
        case 36: return 4; case 44: return 5; case 52: return 6; case 62: return 7;
        default: return 0;
    }
}
static inline int iq2s_level(uint8_t mag) {
    if (mag == 8) return 0;
    if (mag == 25) return 1;
    if (mag == 43) return 2;
    return 0;
}

size_t host_down_repack_bytes(uint32_t down_type, int64_t K, int64_t N) {
    if (!(down_type == T_IQ3_S || down_type == T_IQ3_XXS || down_type == T_IQ2_S ||
          down_type == T_IQ2_XS || down_type == T_IQ2_XXS))
        return 0;
    if (K <= 0 || N <= 0 || (K % 32) != 0 || (N % 256) != 0) return 0;
    const size_t blocks = size_t(N / 256);
    const size_t block_bytes = size_t(138) * size_t(K);
    return blocks * block_bytes;
}

bool host_down_repack_pack(uint32_t down_type, const uint8_t* W, uint64_t row_bytes, int64_t K,
                           int64_t N, uint8_t* out, size_t out_bytes) {
    const size_t need = host_down_repack_bytes(down_type, K, N);
    if (!need || !W || !out || out_bytes < need) return false;
    std::memset(out, 0, need);
    const size_t code_col_bytes = size_t(K / 2);
    const size_t codes_total = size_t(256) * code_col_bytes;  // 8 tiles * 32 cols
    const size_t block_bytes = size_t(138) * size_t(K);
    const int block_stride = (down_type == T_IQ3_S) ? 110
                             : (down_type == T_IQ3_XXS) ? 98
                             : (down_type == T_IQ2_S) ? 82
                             : (down_type == T_IQ2_XS) ? 74 : 66;
    auto put_nibble = [&](size_t block_off, int r, int tile, int c, int level, bool neg) {
        const size_t col_index = size_t(tile * 32 + c);
        const size_t byte_of = size_t(r / 32) * 16 + size_t((r % 32) / 2);
        uint8_t* ptr = out + block_off + col_index * code_col_bytes + byte_of;
        const uint8_t code = uint8_t(level | (neg ? 8 : 0));
        *ptr = uint8_t(*ptr | (code << ((r & 1) ? 4 : 0)));
    };
    const int nblocks = int(N / 256);
    for (int r = 0; r < int(K); ++r) {
        const uint8_t* row = W + size_t(r) * row_bytes;
        for (int b = 0; b < nblocks; ++b) {
            const uint8_t* p = row + size_t(b) * block_stride;
            const size_t boff = size_t(b) * block_bytes;
            uint8_t* dptr = out + boff + codes_total + size_t(8) * size_t(K) + size_t(r) * 2;
            dptr[0] = p[0];
            dptr[1] = p[1];
            uint8_t* odd_base = out + boff + codes_total + size_t(r);
            if (down_type == T_IQ3_S) {
                const uint8_t* qh = p + 66;
                const uint8_t* signs = p + 74;
                const uint8_t* scales = p + 106;
                for (int tt = 0; tt < 8; ++tt) {
                    const uint8_t* qs = p + 2 + 8 * tt;
                    const uint8_t* sg = signs + 4 * tt;
                    const int qhb = qh[tt];
                    const uint8_t sc = scales[tt / 2];
                    const int nib = (tt & 1) ? (sc >> 4) : (sc & 15);
                    const uint8_t odd = uint8_t(1 + 2 * nib);
                    odd_base[size_t(tt) * size_t(K)] = odd;
                    for (int l = 0; l < 4; ++l) {
                        const int idx1 = int(qs[2 * l]) | ((qhb << (8 - 2 * l)) & 0x100);
                        const int idx2 = int(qs[2 * l + 1]) | ((qhb << (7 - 2 * l)) & 0x100);
                        const uint32_t g1 = iq3s_grid[idx1];
                        const uint32_t g2 = iq3s_grid[idx2];
                        const uint8_t s = sg[l];
                        const int base = l * 8;
                        for (int j = 0; j < 4; ++j)
                            put_nibble(boff, r, tt, base + j,
                                       iq3s_level(uint8_t((g1 >> (8 * j)) & 255)),
                                       ((s >> j) & 1) != 0);
                        for (int j = 0; j < 4; ++j)
                            put_nibble(boff, r, tt, base + 4 + j,
                                       iq3s_level(uint8_t((g2 >> (8 * j)) & 255)),
                                       ((s >> (4 + j)) & 1) != 0);
                    }
                }
            } else if (down_type == T_IQ3_XXS) {
                for (int tt = 0; tt < 8; ++tt) {
                    uint32_t aux32;
                    std::memcpy(&aux32, p + 66 + 4 * tt, 4);
                    const int nib = int(aux32 >> 28);
                    const uint8_t odd = uint8_t(1 + 2 * nib);
                    odd_base[size_t(tt) * size_t(K)] = odd;
                    const uint8_t* qs = p + 2 + 8 * tt;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
                        const uint32_t g1 = iq3xxs_grid[qs[2 * l]];
                        const uint32_t g2 = iq3xxs_grid[qs[2 * l + 1]];
                        const int base = l * 8;
                        for (int j = 0; j < 4; ++j)
                            put_nibble(boff, r, tt, base + j,
                                       iq3xxs_level(uint8_t((g1 >> (8 * j)) & 255)),
                                       ((signs >> j) & 1) != 0);
                        for (int j = 0; j < 4; ++j)
                            put_nibble(boff, r, tt, base + 4 + j,
                                       iq3xxs_level(uint8_t((g2 >> (8 * j)) & 255)),
                                       ((signs >> (4 + j)) & 1) != 0);
                    }
                }
            } else if (down_type == T_IQ2_S) {
                const uint8_t* qh = p + 66;
                const uint8_t* scales = p + 74;
                for (int tt = 0; tt < 8; ++tt) {
                    const uint8_t sc = scales[tt];
                    odd_base[size_t(tt) * size_t(K)] = sc;
                    const int qhb = qh[tt];
                    const uint8_t* qs = p + 2 + 4 * tt;
                    const uint8_t* sg = p + 34 + 4 * tt;
                    for (int l = 0; l < 4; ++l) {
                        const int idx = int(qs[l]) | ((qhb << (8 - 2 * l)) & 0x300);
                        const uint64_t g = iq2s_grid[idx];
                        const uint8_t s = sg[l];
                        const int base = l * 8;
                        for (int j = 0; j < 8; ++j)
                            put_nibble(boff, r, tt, base + j,
                                       iq2s_level(uint8_t((g >> (8 * j)) & 255)),
                                       ((s >> j) & 1) != 0);
                    }
                }
            } else if (down_type == T_IQ2_XS) {
                const uint8_t* scales = p + 66;
                for (int tt = 0; tt < 8; ++tt) {
                    odd_base[size_t(tt) * size_t(K)] = scales[tt];
                    for (int l = 0; l < 4; ++l) {
                        uint16_t q16;
                        std::memcpy(&q16, p + 2 + 2 * (4 * tt + l), 2);
                        const uint64_t g = iq2xs_grid[int(q16 & 511u)];
                        const uint8_t s = ksigns_iq2xs[q16 >> 9];
                        const int base = l * 8;
                        for (int j = 0; j < 8; ++j)
                            put_nibble(boff, r, tt, base + j,
                                       iq2s_level(uint8_t((g >> (8 * j)) & 255)),
                                       ((s >> j) & 1) != 0);
                    }
                }
            } else {  // T_IQ2_XXS
                for (int tt = 0; tt < 8; ++tt) {
                    uint32_t aux32;
                    std::memcpy(&aux32, p + 6 + 8 * tt, 4);
                    const uint8_t odd = uint8_t(1 + 2 * (aux32 >> 28));
                    odd_base[size_t(tt) * size_t(K)] = odd;
                    const uint8_t* qs = p + 2 + 8 * tt;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t s = ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
                        const uint64_t g = iq2xxs_grid[qs[l]];
                        const int base = l * 8;
                        for (int j = 0; j < 8; ++j)
                            put_nibble(boff, r, tt, base + j,
                                       iq2s_level(uint8_t((g >> (8 * j)) & 255)),
                                       ((s >> j) & 1) != 0);
                    }
                }
            }
        }
    }
    return true;
}


// ---------------------------------------------------------------------------
// Repacked-down sidecar: checksum, mmap loader and lookup
// ---------------------------------------------------------------------------
uint64_t host_down_sidecar_checksum(const uint8_t* data, size_t bytes) {
    uint64_t h = 1469598103934665603ULL;
    const uint8_t* p = data;
    size_t n = bytes;
    while (n >= 8) {
        uint64_t v;
        std::memcpy(&v, p, 8);
        p += 8;
        n -= 8;
        h ^= v;
        h *= 1099511628211ULL;
        h ^= h >> 32;
    }
    while (n > 0) {
        h ^= *p++;
        h *= 1099511628211ULL;
        --n;
    }
    return h;
}

struct HostDownSidecar {
    int fd = -1;
    size_t file_size = 0;
    size_t map_bytes = 0;
    const uint8_t* base = nullptr;
    bool anon_owned = false;
    HostDownSidecarHeader hdr{};
    const HostDownSidecarEntry* entries = nullptr;
};

// Copy a read-only mmap into an anonymous 2 MiB-THP-backed mapping. File-backed
// mappings on ext4 ignore MADV_HUGEPAGE here (FilePmdMapped stays 0), while
// anonymous MADV_HUGEPAGE reliably yields AnonHugePages; the host expert miss
// path streams random 1.7 MB sidecar records so 2 MiB pages cut TLB misses.
static uint8_t* sidecar_copy_to_anon_huge(const uint8_t* src, size_t fsize, int src_fd) {
    const size_t map_bytes = (fsize + (2u << 20) - 1) & ~size_t((2u << 20) - 1);
    void* m = ::mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) return nullptr;
    (void)::madvise(m, map_bytes, MADV_HUGEPAGE);
    uint8_t* dst = static_cast<uint8_t*>(m);
    unsigned nthr = std::thread::hardware_concurrency();
    if (nthr == 0) nthr = 4;
    if (nthr > 8) nthr = 8;
    std::atomic<size_t> next_chunk{0};
    const size_t chunk = size_t(64) << 20;
    const size_t nchunks = (fsize + chunk - 1) / chunk;
    std::vector<std::thread> ts;
    ts.reserve(nthr - 1);
    auto work = [&]() {
        for (;;) {
            const size_t ci = next_chunk.fetch_add(1);
            if (ci >= nchunks) break;
            const size_t off = ci * chunk;
            const size_t len = std::min(chunk, fsize - off);
            size_t got = 0;
            while (got < len) {
                const ssize_t r = ::pread(src_fd, dst + off + got, len - got,
                                          off_t(off + got));
                if (r <= 0) break;
                got += size_t(r);
            }
            if (got < len) {
                // Fall back to the already-mapped source page cache.
                std::memcpy(dst + off + got, src + off + got, len - got);
            }
        }
    };
    for (unsigned i = 1; i < nthr; ++i) ts.emplace_back(work);
    work();
    for (auto& t : ts) t.join();
    return dst;
}

static void sidecar_error(char* err, size_t errlen, const char* msg) {
    if (err && errlen) {
        std::snprintf(err, errlen, "%s", msg);
    }
}

HostDownSidecar* host_down_sidecar_open(const char* path, int verify_manifest, char* err,
                                        size_t errlen) {
    if (err && errlen) err[0] = '\0';
    static_assert(sizeof(HostDownSidecarHeader) == 192, "sidecar header layout");
    if (!path || !*path) {
        sidecar_error(err, errlen, "sidecar path is empty");
        return nullptr;
    }
    const int fd = ::open(path, O_RDONLY);
    if (fd < 0) {
        sidecar_error(err, errlen, "cannot open sidecar file");
        return nullptr;
    }
    struct stat st;
    if (::fstat(fd, &st) != 0 || st.st_size < off_t(sizeof(HostDownSidecarHeader))) {
        sidecar_error(err, errlen, "cannot stat sidecar file or file too small");
        ::close(fd);
        return nullptr;
    }
    const size_t fsize = size_t(st.st_size);
    const bool hp_on = []() {
        const char* e = std::getenv("M5_HUGEPAGE");
        if (e && (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0)) return false;
        return true;
    }();
    const bool anon_huge = []() {
        const char* e = std::getenv("M5_SIDECAR_ANON_HUGE");
        return e && !(std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0);
    }();
    void* map = ::mmap(nullptr, fsize, PROT_READ, MAP_SHARED, fd, 0);
    if (map == MAP_FAILED) {
        sidecar_error(err, errlen, "mmap failed");
        ::close(fd);
        return nullptr;
    }
    if (hp_on) (void)::madvise(map, fsize, MADV_HUGEPAGE);
    const uint8_t* base = reinterpret_cast<const uint8_t*>(map);
    HostDownSidecarHeader hdr{};
    std::memcpy(&hdr, base, sizeof(hdr));
    auto fail = [&](const char* msg) -> HostDownSidecar* {
        sidecar_error(err, errlen, msg);
        ::munmap(map, fsize);
        ::close(fd);
        return nullptr;
    };
    if (std::memcmp(hdr.magic, "M5DNSC01", 8) != 0) return fail("bad sidecar magic");
    if (hdr.version != kHostDownSidecarVersion) return fail("unsupported sidecar version");
    if (hdr.header_bytes != sizeof(HostDownSidecarHeader)) return fail("bad header_bytes");
    if (hdr.checksum_algo != kHostDownSidecarChecksumAlgo) return fail("bad checksum_algo");
    if (hdr.num_layers == 0 || hdr.num_layers > 4096 || hdr.num_experts == 0 ||
        hdr.num_experts > 100000)
        return fail("bad layer/expert counts");
    if (hdr.K <= 0 || hdr.N <= 0) return fail("bad K/N");
    const uint64_t expected_record = uint64_t(138) * uint64_t(hdr.K) * uint64_t(hdr.N / 256);
    if (hdr.record_bytes != expected_record ||
        host_down_repack_bytes(T_IQ3_S, hdr.K, hdr.N) != expected_record)
        return fail("record_bytes/dims mismatch");
    const uint64_t entries64 = uint64_t(hdr.num_layers) * uint64_t(hdr.num_experts);
    if (hdr.table_entries != entries64) return fail("table_entries mismatch");
    if (hdr.table_offset != sizeof(HostDownSidecarHeader)) return fail("bad table_offset");
    if (hdr.data_offset < hdr.table_offset + entries64 * sizeof(HostDownSidecarEntry) ||
        (hdr.data_offset % 4096) != 0 || hdr.total_bytes != fsize || hdr.data_offset > fsize)
        return fail("bad data_offset/total_bytes");
    const HostDownSidecarEntry* table = reinterpret_cast<const HostDownSidecarEntry*>(
        base + hdr.table_offset);
    if (verify_manifest) {
        const uint64_t tc = host_down_sidecar_checksum(
            base + hdr.table_offset, size_t(entries64 * sizeof(HostDownSidecarEntry)));
        if (tc != hdr.table_checksum) return fail("sidecar manifest checksum mismatch");
    }
    const uint32_t rec = hdr.record_bytes;
    for (uint64_t i = 0; i < entries64; ++i) {
        const HostDownSidecarEntry& e = table[i];
        if (e.offset == 0) {
            if (e.down_type != 0 || e.flags != 0) return fail("present flag/offset mismatch");
            continue;
        }
        if (e.down_type != T_IQ3_S && e.down_type != T_IQ3_XXS &&
            e.down_type != T_IQ2_S && e.down_type != T_IQ2_XS &&
            e.down_type != T_IQ2_XXS)
            return fail("unsupported sidecar down type");
        if (e.flags != 1u) return fail("bad entry flags");
        if ((e.offset % 4096) != 0 || e.offset < hdr.data_offset ||
            e.offset > hdr.total_bytes || hdr.total_bytes - e.offset < rec)
            return fail("entry offset out of bounds/alignment");
    }
    HostDownSidecar* sc = new HostDownSidecar();
    sc->fd = fd;
    sc->file_size = fsize;
    sc->map_bytes = fsize;
    sc->base = base;
    sc->hdr = hdr;
    sc->entries = table;
    if (anon_huge) {
        uint8_t* ac = sidecar_copy_to_anon_huge(base, fsize, fd);
        if (ac) {
            ::munmap(map, fsize);
            ::close(fd);
            sc->fd = -1;
            sc->base = ac;
            sc->map_bytes = (fsize + (2u << 20) - 1) & ~size_t((2u << 20) - 1);
            sc->anon_owned = true;
            // Table lives at a fixed file offset in the copied region.
            sc->entries = reinterpret_cast<const HostDownSidecarEntry*>(
                ac + hdr.table_offset);
        }
    }
    return sc;
}

void host_down_sidecar_close(HostDownSidecar* sc) {
    if (!sc) return;
    if (sc->base && sc->map_bytes)
        ::munmap(const_cast<uint8_t*>(sc->base), sc->map_bytes);
    if (sc->fd >= 0) ::close(sc->fd);
    delete sc;
}

const HostDownSidecarHeader* host_down_sidecar_header(const HostDownSidecar* sc) {
    return sc ? &sc->hdr : nullptr;
}

const uint8_t* host_down_sidecar_lookup(const HostDownSidecar* sc, int layer, int expert,
                                        uint32_t down_type, int64_t K, int64_t N) {
    if (!sc || !sc->base || layer < 0 || expert < 0 || layer >= int(sc->hdr.num_layers) ||
        expert >= int(sc->hdr.num_experts))
        return nullptr;
    if (sc->hdr.K != K || sc->hdr.N != N) return nullptr;
    const HostDownSidecarEntry& e =
        sc->entries[size_t(layer) * sc->hdr.num_experts + size_t(expert)];
    if (e.offset == 0 || e.down_type != down_type || (e.flags & 1u) == 0) return nullptr;
    return sc->base + e.offset;
}

bool host_down_sidecar_verify_checksums(const HostDownSidecar* sc, char* err, size_t errlen) {
    if (err && errlen) err[0] = '\0';
    if (!sc || !sc->base) {
        sidecar_error(err, errlen, "invalid sidecar handle");
        return false;
    }
    const uint64_t entries = sc->hdr.table_entries;
    for (uint64_t i = 0; i < entries; ++i) {
        const HostDownSidecarEntry& e = sc->entries[i];
        if (e.offset == 0) continue;
        const uint64_t got =
            host_down_sidecar_checksum(sc->base + e.offset, size_t(sc->hdr.record_bytes));
        if (got != e.checksum) {
            if (err && errlen)
                std::snprintf(err, errlen, "record checksum mismatch at layer=%llu expert=%llu",
                              (unsigned long long)(i / sc->hdr.num_experts),
                              (unsigned long long)(i % sc->hdr.num_experts));
            return false;
        }
    }
    return true;
}


// ---------------------------------------------------------------------------
// Portable scalar references for `m5_host_down_sidecar --verify`.
//
// host_down_dense_ref is float matvec_ref-equivalent over the dense GGUF down
// tensor; host_down_repack_ref reconstructs the exact dequantized weights from
// the repacked record with the same arithmetic order. Both accumulate in
// identical order, so a lossless repack must produce bit-identical output
// floats for every row on any CPU.
// ---------------------------------------------------------------------------

namespace {
constexpr uint8_t kPackedMagIq3S[8] = {1, 3, 5, 7, 9, 11, 13, 15};
constexpr uint8_t kPackedMagIq3XXS[8] = {4, 12, 20, 28, 36, 44, 52, 62};
constexpr uint8_t kPackedMagIq2[8] = {8, 25, 43, 0, 0, 0, 0, 0};
}  // namespace

void host_down_dense_ref(uint32_t down_type, const uint8_t* W, uint64_t row_stride, int64_t K,
                         int64_t N, int mt, const float* const* xs, float* const* ys) {
    if (!W || mt <= 0 || K <= 0 || N <= 0 || (N % 256) != 0) return;
    if (!(down_type == T_IQ3_S || down_type == T_IQ3_XXS || down_type == T_IQ2_S ||
          down_type == T_IQ2_XS || down_type == T_IQ2_XXS))
        return;
    const uint64_t blk_bytes = row_bytes(down_type, 256);
    if (!blk_bytes) return;
    const int64_t nblk = N / 256;
    float tmp[256];
    for (int t = 0; t < mt; ++t) {
        for (int64_t r = 0; r < K; ++r) {
            const uint8_t* row = W + uint64_t(r) * row_stride;
            float acc = 0.f;
            for (int64_t b = 0; b < nblk; ++b) {
                dequant_row(down_type, row + uint64_t(b) * blk_bytes, 256, tmp);
                const float* xb = xs[t] + size_t(b) * 256;
                for (int i = 0; i < 256; ++i) acc += tmp[i] * xb[i];
            }
            ys[t][r] = acc;
        }
    }
}

void host_down_repack_ref(uint32_t down_type, const uint8_t* packed, int64_t K, int64_t N,
                          int mt, const float* const* xs, float* const* ys) {
    if (!packed || mt <= 0 || K <= 0 || N <= 0 || (K % 32) != 0 || (N % 256) != 0) return;
    if (!(down_type == T_IQ3_S || down_type == T_IQ3_XXS || down_type == T_IQ2_S ||
          down_type == T_IQ2_XS || down_type == T_IQ2_XXS))
        return;
    const size_t code_col_bytes = size_t(K / 2);
    const size_t codes_total = size_t(256) * code_col_bytes;
    const size_t block_bytes = size_t(138) * size_t(K);
    const size_t nblk = size_t(N / 256);
    float tmp[256];
    for (int t = 0; t < mt; ++t) {
        for (int64_t r = 0; r < K; ++r) {
            const size_t chunk = size_t(r / 32) * 16;
            const size_t row_in_chunk = size_t((r % 32) / 2);
            const int row_half = int(r & 1);
            float acc = 0.f;
            for (size_t b = 0; b < nblk; ++b) {
                const uint8_t* bb = packed + b * block_bytes;
                const uint8_t* dptr = bb + codes_total + size_t(8) * size_t(K) + size_t(r) * 2;
                const float d = fp16_to_f32(ld_u16(dptr));
                for (int tile = 0; tile < 8; ++tile) {
                    const uint8_t odd = bb[codes_total + size_t(tile) * size_t(K) + size_t(r)];
                    for (int c = 0; c < 32; ++c) {
                        const int col = tile * 32 + c;
                        const uint8_t* cp = bb + size_t(col) * code_col_bytes + chunk;
                        const uint8_t byte = cp[row_in_chunk];
                        const uint8_t code = uint8_t(row_half ? (byte >> 4) : (byte & 0x0f));
                        const bool neg = (code & 8u) != 0;
                        const int level = int(code & 7u);
                        float val;
                        if (down_type == T_IQ3_S) {
                            val = (d * float(int(odd))) * float(kPackedMagIq3S[level]);
                        } else if (down_type == T_IQ3_XXS) {
                            const int nib = int(odd) >> 1;
                            val = (d * (0.5f + float(nib)) * 0.5f) *
                                  float(kPackedMagIq3XXS[level]);
                        } else if (down_type == T_IQ2_S || down_type == T_IQ2_XS) {
                            const int nib = (c < 16) ? int(odd & 0x0f) : int(odd >> 4);
                            val = (d * (0.5f + float(nib)) * 0.25f) *
                                  float(kPackedMagIq2[level]);
                        } else {  // T_IQ2_XXS
                            const int nib = int(odd) >> 1;
                            val = (d * (0.5f + float(nib)) * 0.25f) *
                                  float(kPackedMagIq2[level]);
                        }
                        tmp[col] = val * (neg ? -1.f : 1.f);
                    }
                }
                const float* xb = xs[t] + size_t(b) * 256;
                for (int i = 0; i < 256; ++i) acc += tmp[i] * xb[i];
            }
            ys[t][r] = acc;
        }
    }
}

}  // namespace m5
