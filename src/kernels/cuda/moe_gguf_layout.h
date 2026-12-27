#pragma once
// Phase 8B (O1): L32 hot-GGUF expert layout constants and byte mapping.
//
// Each resident GGUF expert tensor (gate/up: 512 rows x K=8 superblocks,
// down: 2048 rows x K=2 superblocks) is permuted IN PLACE, tile by tile,
// where a tile is 32 consecutive rows x all K superblocks = 32*K*blk bytes
// (the same byte range in raw row-major GGUF and in L32, so zero padding /
// zero extra VRAM). Inside a tile the bytes are split into 128B-aligned SoA
// planes ordered [kb][row][field], with fields (16B chunk order preserved
// from the GGML block):
//   Q2_0 (type 42, 72B): QS 64B (4 subblock 16B chunks), D 8B (4 f16)
//   Q2_K (type 10, 84B): QS 64B, SC 16B, DD 4B
//   Q3_K (type 11, 110B): QS 64B, HM 32B, SC 12B, D 2B
//   Q5_K (type 13, 176B): QS 128B, QH 32B, SC 12B, DD 4B
// Every (kb, 32-row) plane chunk is a multiple of 128 bytes (except Q3_K D:
// 64B = two 32B sectors), so warp accesses are 16B-aligned uint4 / 32B-sector
// exact with order-independent decode/prefill kernels reading the planes.

#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define Q4_L32_HD __host__ __device__
#else
#define Q4_L32_HD
#endif

namespace q4 {
namespace l32 {

constexpr int kRowsPerTile = 32;

struct FieldInfo {
    int blk;  // superblock bytes
    int qs;   // qs plane bytes per block
    int hm;   // hmask / qh plane bytes per block
    int sc;   // scale plane bytes per block
    int dd;   // d + dmin word bytes per block (Q2_K / Q5_K)
    int d;    // d-only bytes per block (Q2_0: 4 x f16; Q3_K: 1 x f16)
};

Q4_L32_HD constexpr FieldInfo field_info(uint32_t ggml_type) {
    switch (ggml_type) {
        case 42: return {72, 64, 0, 0, 0, 8};      // Q2_0
        case 10: return {84, 64, 0, 16, 4, 0};     // Q2_K
        case 11: return {110, 64, 32, 12, 0, 2};   // Q3_K
        case 13: return {176, 128, 32, 12, 4, 0};  // Q5_K
        default: return {0, 0, 0, 0, 0, 0};
    }
}

Q4_L32_HD constexpr bool repackable(uint32_t ggml_type) {
    return ggml_type == 42 || ggml_type == 10 || ggml_type == 11 || ggml_type == 13;
}

// Raw field offsets inside one GGML superblock.
Q4_L32_HD constexpr int raw_qs_off(uint32_t t, int chunk) {
    switch (t) {
        case 42: return chunk * 18 + 2;  // subblock sb: qs bytes 18*sb+2..17
        case 10: return 16 + chunk * 16;
        case 11: return 32 + chunk * 16;
        case 13: return 48 + chunk * 16;
        default: return 0;
    }
}
Q4_L32_HD constexpr int raw_hm_off(uint32_t t, int chunk) {
    return t == 13 ? (16 + chunk * 16) : (chunk * 16);
}
Q4_L32_HD constexpr int raw_sc_off(uint32_t t) {
    return t == 10 ? 0 : (t == 11 ? 96 : (t == 13 ? 4 : 0));
}
Q4_L32_HD constexpr int raw_dd_off(uint32_t t) { return t == 10 ? 80 : 0; }
Q4_L32_HD constexpr int raw_d_off(uint32_t t, int sub) {
    return t == 42 ? sub * 18 : 108;
}

struct TileInfo {
    FieldInfo f;
    int K;       // superblocks per row (8 gate/up, 2 down)
    int tile_bytes;
    int qs_kb, hm_kb, sc_kb, dd_kb, d_kb;          // plane chunk bytes per kb
    int qs_off, hm_off, sc_off, dd_off, d_off;     // plane offsets in tile
};

Q4_L32_HD constexpr TileInfo tile_info(uint32_t t, int K) {
    TileInfo ti{};
    ti.f = field_info(t);
    ti.K = K;
    ti.tile_bytes = kRowsPerTile * K * ti.f.blk;
    ti.qs_kb = kRowsPerTile * ti.f.qs;
    ti.hm_kb = kRowsPerTile * ti.f.hm;
    ti.sc_kb = kRowsPerTile * ti.f.sc;
    ti.dd_kb = kRowsPerTile * ti.f.dd;
    ti.d_kb = kRowsPerTile * ti.f.d;
    ti.qs_off = 0;
    ti.hm_off = ti.qs_off + ti.K * ti.qs_kb;
    ti.sc_off = ti.hm_off + ti.K * ti.hm_kb;
    ti.dd_off = ti.sc_off + ti.K * ti.sc_kb;
    ti.d_off = ti.dd_off + ti.K * ti.dd_kb;
    return ti;
}

namespace detail {
inline void copy_bytes(uint8_t* dst, const uint8_t* src, int n) {
    for (int i = 0; i < n; ++i) dst[i] = src[i];
}
}  // namespace detail

// Host inverse: repacked L32 tile -> raw row-major GGUF tile (exact bytes).
inline void unrepack_tile_host(uint32_t t, int K, const uint8_t* rep, uint8_t* raw) {
    const TileInfo ti = tile_info(t, K);
    const FieldInfo& f = ti.f;
    const int qsch = f.qs / 16;
    const int hmch = f.hm / 16;
    for (int kb = 0; kb < K; ++kb) {
        for (int r = 0; r < kRowsPerTile; ++r) {
            uint8_t* blk = raw + size_t(r * K + kb) * size_t(f.blk);
            const uint8_t* qrow =
                rep + ti.qs_off + kb * ti.qs_kb + r * f.qs;
            for (int c = 0; c < qsch; ++c)
                detail::copy_bytes(blk + raw_qs_off(t, c), qrow + c * 16, 16);
            if (f.hm) {
                const uint8_t* hrow =
                    rep + ti.hm_off + kb * ti.hm_kb + r * f.hm;
                for (int c = 0; c < hmch; ++c)
                    detail::copy_bytes(blk + raw_hm_off(t, c), hrow + c * 16, 16);
            }
            if (f.sc) {
                detail::copy_bytes(blk + raw_sc_off(t),
                                   rep + ti.sc_off + kb * ti.sc_kb + r * f.sc, f.sc);
            }
            if (f.dd) {
                detail::copy_bytes(blk + raw_dd_off(t),
                                   rep + ti.dd_off + kb * ti.dd_kb + r * f.dd, f.dd);
            }
            if (f.d) {
                const uint8_t* drow = rep + ti.d_off + kb * ti.d_kb + r * f.d;
                if (t == 42) {
                    for (int sb = 0; sb < 4; ++sb)
                        detail::copy_bytes(blk + raw_d_off(t, sb), drow + sb * 2, 2);
                } else {
                    detail::copy_bytes(blk + raw_d_off(t, 0), drow, f.d);
                }
            }
        }
    }
}

// Host forward: raw row-major GGUF tile -> repacked L32 tile (exact bytes).
inline void repack_tile_host(uint32_t t, int K, const uint8_t* raw, uint8_t* rep) {
    const TileInfo ti = tile_info(t, K);
    const FieldInfo& f = ti.f;
    const int qsch = f.qs / 16;
    const int hmch = f.hm / 16;
    for (int kb = 0; kb < K; ++kb) {
        for (int r = 0; r < kRowsPerTile; ++r) {
            const uint8_t* blk = raw + size_t(r * K + kb) * size_t(f.blk);
            uint8_t* qrow = rep + ti.qs_off + kb * ti.qs_kb + r * f.qs;
            for (int c = 0; c < qsch; ++c)
                detail::copy_bytes(qrow + c * 16, blk + raw_qs_off(t, c), 16);
            if (f.hm) {
                uint8_t* hrow = rep + ti.hm_off + kb * ti.hm_kb + r * f.hm;
                for (int c = 0; c < hmch; ++c)
                    detail::copy_bytes(hrow + c * 16, blk + raw_hm_off(t, c), 16);
            }
            if (f.sc)
                detail::copy_bytes(rep + ti.sc_off + kb * ti.sc_kb + r * f.sc,
                                   blk + raw_sc_off(t), f.sc);
            if (f.dd)
                detail::copy_bytes(rep + ti.dd_off + kb * ti.dd_kb + r * f.dd,
                                   blk + raw_dd_off(t), f.dd);
            if (f.d) {
                uint8_t* drow = rep + ti.d_off + kb * ti.d_kb + r * f.d;
                if (t == 42) {
                    for (int sb = 0; sb < 4; ++sb)
                        detail::copy_bytes(drow + sb * 2, blk + raw_d_off(t, sb), 2);
                } else {
                    detail::copy_bytes(drow, blk + raw_d_off(t, 0), f.d);
                }
            }
        }
    }
}

}  // namespace l32
}  // namespace q4
