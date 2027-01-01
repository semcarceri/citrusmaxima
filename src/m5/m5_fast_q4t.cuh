#pragma once
// CitrusMaxima Q4T: 0-byte 4-row field-major tiled weight layout + q8_2
// residual dp4a kernels for Mistral 5 Nano decode (sm_86).  Each 4-row group
// of a matrix is stored in the same total bytes as row-major (tile = nb * 4 *
// row_chunk_bytes), but fields are lane-major so one warp processes 4 output
// rows with a few wide coalesced loads per 256-K chunk:
//   Q8_0    : 3 loads / 1088 B   Q4_K   : 5 loads / 576 B
//   IQ4_XS  : 4 loads / 544 B    IQ3_S  : 5 loads / 440 B
//   IQ3_XXS : 4 loads / 392 B    IQ2_S  : 4 loads / 328 B
//   IQ2_XS  : 3 loads / 296 B    IQ2_XXS : 4 loads / 264 B
// Tiles are row-group-major: tile base = W + (row_group) * nb * 4 * rcbytes.
// K-split across KS warps (block = 32*KS threads) with fixed-order shared
// reduction gives high occupancy for small N while keeping per-(token,row)
// arithmetic order independent of TT/M/grouping (greedy parity across plain
// decode and verify batches).
#include "m5/m5_fast_q8_1.cuh"
#include "m5/m5_fast_q8_2.cuh"

#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace m5 {
namespace fast {
namespace q81 {

// ---------------------------------------------------------------------------
// Type layout traits
// ---------------------------------------------------------------------------
template <int TYPE> struct Q4T {
    static constexpr int kRC = 0;   // row chunk bytes (per 256 elems)
    static constexpr int kB4 = 0;   // 4-row chunk bytes
    static constexpr int kQS = 0;   // bytes for 4-row chunk of first field
};
template <> struct Q4T<T_Q8_0> { static constexpr int kRC = 8 * 34; static constexpr int kB4 = 4 * kRC; static constexpr int kQS = 1024; };
template <> struct Q4T<T_Q4_K> { static constexpr int kRC = 144; static constexpr int kB4 = 4 * kRC; static constexpr int kQS = 512; };
template <> struct Q4T<T_IQ4_XS> { static constexpr int kRC = 136; static constexpr int kB4 = 4 * kRC; static constexpr int kQS = 512; };
template <> struct Q4T<T_IQ3_S> { static constexpr int kRC = 110; static constexpr int kB4 = 4 * kRC; static constexpr int kQS = 256; };
template <> struct Q4T<T_IQ3_XXS> { static constexpr int kRC = 98; static constexpr int kB4 = 4 * kRC; static constexpr int kQS = 256; };
template <> struct Q4T<T_IQ2_S> { static constexpr int kRC = 82; static constexpr int kB4 = 4 * kRC; static constexpr int kQS = 256; };
template <> struct Q4T<T_IQ2_XS> { static constexpr int kRC = 74; static constexpr int kB4 = 4 * kRC; static constexpr int kQS = 256; };
template <> struct Q4T<T_IQ2_XXS> { static constexpr int kRC = 66; static constexpr int kB4 = 4 * kRC; static constexpr int kQS = 128; };

inline bool q4t_supported(uint32_t type, int64_t K, int64_t N) {
    if ((K & 255) != 0 || (N & 3) != 0 || N <= 0 || K <= 0) return false;
    switch (type) {
        case T_Q8_0: case T_Q4_K: case T_IQ4_XS: case T_IQ3_S:
        case T_IQ3_XXS: case T_IQ2_S: case T_IQ2_XS: case T_IQ2_XXS:
            return true;
        default:
            return false;
    }
}

// ---------------------------------------------------------------------------
// Raw -> Q4T repack (one 128-thread block per 4-row tile; 4 warps stride chunks)
// ---------------------------------------------------------------------------
template <int TYPE, bool PREPACKED = false>
__global__ void __launch_bounds__(128) q4t_repack_kernel(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int64_t K,
    uint64_t src_rb) {
    constexpr int kRC = Q4T<TYPE>::kRC;
    constexpr int kQS = Q4T<TYPE>::kQS;
    constexpr int kB4 = Q4T<TYPE>::kB4;
    const int nb = int(K >> 8);
    const int tile_idx = int(blockIdx.x);
    const int row0 = tile_idx * 4;
    // Wave 6B B4a: optional prefill-packed source layout [rowt=row/64][block]
    // [64 rows][kRC bytes], used by the zero-copy decode hot-cache reload from
    // the prefill module's mapped pinned host copies.
    auto src_block = [&](int rr, int c) -> const uint8_t* {
        if constexpr (PREPACKED) {
            const size_t off =
                ((size_t(rr >> 6) * size_t(nb) + size_t(c)) * 64 + size_t(rr & 63)) *
                size_t(kRC);
            return src + off;
        } else {
            return src + size_t(rr) * src_rb + size_t(c) * size_t(kRC);
        }
    };
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    uint8_t* tile = dst + size_t(tile_idx) * size_t(nb) * kB4;
    uint8_t* f0 = tile;
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    for (int c = warp; c < nb; c += 4) {
        if constexpr (TYPE == T_Q8_0) {
            uint32_t q0[4], q1[4];
            uint16_t dd[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint8_t* p = src_block(row0 + r, c);
                const uint8_t* blk = p + ib32 * 34;
                memcpy(&dd[r], blk, 2);
                const uint16_t* q = reinterpret_cast<const uint16_t*>(blk + 2 + l * 8);
                q0[r] = uint32_t(q[0]) | (uint32_t(q[1]) << 16);
                q1[r] = uint32_t(q[2]) | (uint32_t(q[3]) << 16);
            }
            uint8_t* qs_c = f0 + size_t(c) * 1024;
            *reinterpret_cast<uint4*>(qs_c + lane * 16) =
                make_uint4(q0[0], q1[0], q0[1], q1[1]);
            *reinterpret_cast<uint4*>(qs_c + 512 + lane * 16) =
                make_uint4(q0[2], q1[2], q0[3], q1[3]);
            if (l == 0) {
                uint8_t* scp = f0 + size_t(nb) * 1024 + size_t(c) * 64 + ib32 * 8;
                *reinterpret_cast<uint2*>(scp) =
                    make_uint2(uint32_t(dd[0]) | (uint32_t(dd[1]) << 16),
                               uint32_t(dd[2]) | (uint32_t(dd[3]) << 16));
            }
        } else if constexpr (TYPE == T_Q4_K) {
            uint32_t word[4], pair[4], d2v[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint8_t* p = src_block(row0 + r, c);
                uint32_t d2;
                memcpy(&d2, p, 4);
                d2v[r] = d2;
                const uint8_t* sc = p + 4;
                const uint32_t sb = uint32_t(ib32);
                const uint32_t hi = uint32_t(sb >= 4);
                const uint32_t mhi = uint32_t(-int32_t(hi));
                const uint32_t ba = sc[sb & 3], bb = sc[sb + 4], bc = sc[sb];
                const uint32_t d_lo = ba & 63u, d_hi = (bb & 0xFu) | ((ba >> 6) << 4);
                const uint32_t m_lo = bb & 63u, m_hi = (bb >> 4) | ((bc >> 6) << 4);
                const uint32_t d_scale = (d_lo & ~mhi) | (d_hi & mhi);
                const uint32_t m_ = (m_lo & ~mhi) | (m_hi & mhi);
                pair[r] = d_scale | (m_ << 6);
                const uint2 q = *reinterpret_cast<const uint2*>(
                    p + 16 + (int(ib32) >> 1) * 32 + l * 8);
                const uint32_t shiftb = 4u * uint32_t(sb & 1);
                const uint32_t w0 = (q.x >> shiftb) & 0x0F0F0F0Fu;
                const uint32_t w1 = (q.y >> shiftb) & 0x0F0F0F0Fu;
                word[r] = w0 | (w1 << 4);
            }
            *reinterpret_cast<uint4*>(f0 + size_t(c) * 512 + lane * 16) =
                make_uint4(word[0], word[1], word[2], word[3]);
            if (l == 0) {
                const uint64_t bits = uint64_t(pair[0]) | (uint64_t(pair[1]) << 12) |
                                      (uint64_t(pair[2]) << 24) |
                                      (uint64_t(pair[3]) << 36);
                uint8_t* scp = f0 + size_t(nb) * 512 + size_t(c) * 48 + ib32 * 6;
                uint16_t t0 = uint16_t(bits & 0xFFFFu);
                uint16_t t1 = uint16_t((bits >> 16) & 0xFFFFu);
                uint16_t t2 = uint16_t((bits >> 32) & 0xFFFFu);
                memcpy(scp, &t0, 2); memcpy(scp + 2, &t1, 2); memcpy(scp + 4, &t2, 2);
                *reinterpret_cast<uint4*>(f0 + size_t(nb) * 560 + size_t(c) * 16) =
                    make_uint4(d2v[0], d2v[1], d2v[2], d2v[3]);
            }
        } else if constexpr (TYPE == T_IQ4_XS) {
            uint32_t selw[4], d16s[4], lsv[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint8_t* p = src_block(row0 + r, c);
                uint16_t d16, sh;
                memcpy(&d16, p, 2);
                memcpy(&sh, p + 2, 2);
                d16s[r] = d16;
                const int off = l * 8;
                const uint32_t sl = p[4 + (ib32 >> 1)];
                lsv[r] = ((sl >> (4 * (ib32 & 1))) & 0xf) |
                         (((uint32_t(sh) >> (2 * ib32)) & 3) << 4);
                uint2 q = *reinterpret_cast<const uint2*>(p + 8 + ib32 * 16 + (off & 8));
                uint32_t r0 = q.x, r1 = q.y;
                if (off >= 16) { r0 >>= 4; r1 >>= 4; }
                const uint32_t x0 = r0 & 0x0F0F0F0Fu, x1 = r1 & 0x0F0F0F0Fu;
                const uint32_t y0 = (x0 | (x0 >> 4)) & 0x00FF00FFu;
                const uint32_t y1 = (x1 | (x1 >> 4)) & 0x00FF00FFu;
                const uint32_t z0 = y0 | (y0 >> 8), z1 = y1 | (y1 >> 8);
                selw[r] = (z0 & 0xFFFFu) | ((z1 & 0xFFFFu) << 16);
            }
            *reinterpret_cast<uint4*>(f0 + size_t(c) * 512 + lane * 16) =
                make_uint4(selw[0], selw[1], selw[2], selw[3]);
            if (l == 0) {
                const uint32_t bits = lsv[0] | (lsv[1] << 6) | (lsv[2] << 12) |
                                      (lsv[3] << 18);
                uint8_t* sclop = f0 + size_t(nb) * 512 + size_t(c) * 16 + ib32 * 2;
                uint16_t lo = uint16_t(bits & 0xFFFFu);
                memcpy(sclop, &lo, 2);
                *(f0 + size_t(nb) * 528 + size_t(c) * 8 + ib32) = uint8_t(bits >> 16);
                *reinterpret_cast<uint2*>(f0 + size_t(nb) * 536 + size_t(c) * 8) =
                    make_uint2(uint32_t(d16s[0]) | (uint32_t(d16s[1]) << 16),
                               uint32_t(d16s[2]) | (uint32_t(d16s[3]) << 16));
            }
        } else if constexpr (TYPE == T_IQ3_S) {
            uint32_t q01[4], sgn[4], qh[4], sel[4], d16s[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint8_t* p = src_block(row0 + r, c);
                uint16_t d16, q01v;
                memcpy(&d16, p, 2);
                memcpy(&q01v, p + 2 + 2 * lane, 2);
                d16s[r] = d16;
                q01[r] = q01v;
                sgn[r] = p[74 + lane];
                qh[r] = p[66 + ib32];
                const uint32_t sc = p[106 + (ib32 >> 1)];
                sel[r] = ((ib32 & 1) ? (sc >> 4) : (sc & 0xF));
            }
            *reinterpret_cast<uint2*>(f0 + size_t(c) * 256 + lane * 8) =
                make_uint2(q01[0] | (q01[1] << 16), q01[2] | (q01[3] << 16));
            *reinterpret_cast<uint32_t*>(f0 + size_t(nb) * 256 + size_t(c) * 128 +
                                         lane * 4) =
                sgn[0] | (sgn[1] << 8) | (sgn[2] << 16) | (sgn[3] << 24);
            if (l == 0) {
                *reinterpret_cast<uint32_t*>(f0 + size_t(nb) * 384 + size_t(c) * 32 +
                                             ib32 * 4) =
                    qh[0] | (qh[1] << 8) | (qh[2] << 16) | (qh[3] << 24);
                uint16_t sc16 = uint16_t(sel[0] | (sel[1] << 4) | (sel[2] << 8) |
                                         (sel[3] << 12));
                uint8_t* scp = f0 + size_t(nb) * 416 + size_t(c) * 16 + ib32 * 2;
                memcpy(scp, &sc16, 2);
                *reinterpret_cast<uint2*>(f0 + size_t(nb) * 432 + size_t(c) * 8) =
                    make_uint2(d16s[0] | (d16s[1] << 16), d16s[2] | (d16s[3] << 16));
            }
        } else if constexpr (TYPE == T_IQ3_XXS) {
            uint32_t q01[4], aux[4], d16s[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint8_t* p = src_block(row0 + r, c);
                uint16_t d16, q01v, a0, a1;
                memcpy(&d16, p, 2);
                memcpy(&q01v, p + 2 + 2 * lane, 2);
                memcpy(&a0, p + 66 + 4 * ib32, 2);
                memcpy(&a1, p + 68 + 4 * ib32, 2);
                d16s[r] = d16;
                q01[r] = q01v;
                aux[r] = uint32_t(a0) | (uint32_t(a1) << 16);
            }
            *reinterpret_cast<uint2*>(f0 + size_t(c) * 256 + lane * 8) =
                make_uint2(q01[0] | (q01[1] << 16), q01[2] | (q01[3] << 16));
            if (l == 0) {
                uint8_t* ax = f0 + size_t(nb) * 256 + size_t(c) * 128;
                *reinterpret_cast<uint2*>(ax + ib32 * 8) = make_uint2(aux[0], aux[1]);
                *reinterpret_cast<uint2*>(ax + 64 + ib32 * 8) = make_uint2(aux[2], aux[3]);
                *reinterpret_cast<uint2*>(f0 + size_t(nb) * 384 + size_t(c) * 8) =
                    make_uint2(d16s[0] | (d16s[1] << 16), d16s[2] | (d16s[3] << 16));
            }
        } else if constexpr (TYPE == T_IQ2_S) {
            uint32_t qs2[4], qh[4], scv[4], d16s[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint8_t* p = src_block(row0 + r, c);
                uint16_t d16;
                memcpy(&d16, p, 2);
                d16s[r] = d16;
                const uint8_t qsb = p[2 + 4 * ib32 + l];
                const uint8_t sgn = p[2 + 32 + 4 * ib32 + l];
                qs2[r] = uint32_t(qsb) | (uint32_t(sgn) << 8);
                qh[r] = p[66 + ib32];
                scv[r] = p[74 + ib32];
            }
            *reinterpret_cast<uint2*>(f0 + size_t(c) * 256 + lane * 8) =
                make_uint2(qs2[0] | (qs2[1] << 16), qs2[2] | (qs2[3] << 16));
            if (l == 0) {
                *reinterpret_cast<uint32_t*>(f0 + size_t(nb) * 256 + size_t(c) * 32 +
                                             ib32 * 4) =
                    qh[0] | (qh[1] << 8) | (qh[2] << 16) | (qh[3] << 24);
                *reinterpret_cast<uint32_t*>(f0 + size_t(nb) * 288 + size_t(c) * 32 +
                                             ib32 * 4) =
                    scv[0] | (scv[1] << 8) | (scv[2] << 16) | (scv[3] << 24);
                *reinterpret_cast<uint2*>(f0 + size_t(nb) * 320 + size_t(c) * 8) =
                    make_uint2(d16s[0] | (d16s[1] << 16), d16s[2] | (d16s[3] << 16));
            }
        } else if constexpr (TYPE == T_IQ2_XS) {
            uint32_t qsv[4], scv[4], d16s[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint8_t* p = src_block(row0 + r, c);
                uint16_t d16, q16;
                memcpy(&d16, p, 2);
                memcpy(&q16, p + 2 + 2 * lane, 2);
                d16s[r] = d16;
                qsv[r] = q16;
                scv[r] = p[66 + ib32];
            }
            *reinterpret_cast<uint2*>(f0 + size_t(c) * 256 + lane * 8) =
                make_uint2(qsv[0] | (qsv[1] << 16), qsv[2] | (qsv[3] << 16));
            if (l == 0) {
                *reinterpret_cast<uint32_t*>(f0 + size_t(nb) * 256 + size_t(c) * 32 +
                                             ib32 * 4) =
                    scv[0] | (scv[1] << 8) | (scv[2] << 16) | (scv[3] << 24);
            }
            if (lane == 0) {
                *reinterpret_cast<uint2*>(f0 + size_t(nb) * 288 + size_t(c) * 8) =
                    make_uint2(d16s[0] | (d16s[1] << 16), d16s[2] | (d16s[3] << 16));
            }
        } else if constexpr (TYPE == T_IQ2_XXS) {
            uint32_t idxv[4], aux[4], d16s[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint8_t* p = src_block(row0 + r, c);
                uint16_t d16, a0, a1;
                memcpy(&d16, p, 2);
                const uint8_t* aux8 = p + 2 + 8 * ib32;
                memcpy(&a0, aux8 + 4, 2);
                memcpy(&a1, aux8 + 6, 2);
                d16s[r] = d16;
                idxv[r] = aux8[l];
                aux[r] = uint32_t(a0) | (uint32_t(a1) << 16);
            }
            *reinterpret_cast<uint32_t*>(f0 + size_t(c) * 128 + lane * 4) =
                idxv[0] | (idxv[1] << 8) | (idxv[2] << 16) | (idxv[3] << 24);
            if (l == 0) {
                uint8_t* ax = f0 + size_t(nb) * 128 + size_t(c) * 128;
                *reinterpret_cast<uint2*>(ax + ib32 * 8) = make_uint2(aux[0], aux[1]);
                *reinterpret_cast<uint2*>(ax + 64 + ib32 * 8) = make_uint2(aux[2], aux[3]);
                *reinterpret_cast<uint2*>(f0 + size_t(nb) * 256 + size_t(c) * 8) =
                    make_uint2(d16s[0] | (d16s[1] << 16), d16s[2] | (d16s[3] << 16));
            }
        }
    }
}

inline void q4t_repack(uint32_t type, const uint8_t* src, uint8_t* dst, int64_t K,
                       int64_t N, uint64_t src_rb, cudaStream_t stream = 0) {
    if (!q4t_supported(type, K, N))
        throw std::runtime_error("q4t_repack: unsupported type/shape");
    const int tiles = int(N >> 2);
    switch (type) {
        case T_Q8_0: q4t_repack_kernel<T_Q8_0, false><<<tiles, 128, 0, stream>>>(src, dst, K, src_rb); break;
        case T_Q4_K: q4t_repack_kernel<T_Q4_K, false><<<tiles, 128, 0, stream>>>(src, dst, K, src_rb); break;
        case T_IQ4_XS: q4t_repack_kernel<T_IQ4_XS, false><<<tiles, 128, 0, stream>>>(src, dst, K, src_rb); break;
        case T_IQ3_S: q4t_repack_kernel<T_IQ3_S, false><<<tiles, 128, 0, stream>>>(src, dst, K, src_rb); break;
        case T_IQ3_XXS: q4t_repack_kernel<T_IQ3_XXS, false><<<tiles, 128, 0, stream>>>(src, dst, K, src_rb); break;
        case T_IQ2_S: q4t_repack_kernel<T_IQ2_S, false><<<tiles, 128, 0, stream>>>(src, dst, K, src_rb); break;
        case T_IQ2_XS: q4t_repack_kernel<T_IQ2_XS, false><<<tiles, 128, 0, stream>>>(src, dst, K, src_rb); break;
        case T_IQ2_XXS: q4t_repack_kernel<T_IQ2_XXS, false><<<tiles, 128, 0, stream>>>(src, dst, K, src_rb); break;
        default: break;
    }
}

// Wave 6B B4a: raw Q4T repack directly from the prefill module's prepacked
// pinned-host layout ([rowt][block][64 rows][block bytes]) into a decode pool
// slot (Q4T layout), avoiding the intermediate host memcpy staging pass.
inline void q4t_repack_from_prepacked(uint32_t type, const uint8_t* prepacked,
                                      uint8_t* dst, int64_t K, int64_t N,
                                      cudaStream_t stream = 0) {
    if (!q4t_supported(type, K, N))
        throw std::runtime_error("q4t_repack_from_prepacked: unsupported type/shape");
    const int tiles = int(N >> 2);
    switch (type) {
        case T_Q8_0: q4t_repack_kernel<T_Q8_0, true><<<tiles, 128, 0, stream>>>(prepacked, dst, K, 0); break;
        case T_Q4_K: q4t_repack_kernel<T_Q4_K, true><<<tiles, 128, 0, stream>>>(prepacked, dst, K, 0); break;
        case T_IQ4_XS: q4t_repack_kernel<T_IQ4_XS, true><<<tiles, 128, 0, stream>>>(prepacked, dst, K, 0); break;
        case T_IQ3_S: q4t_repack_kernel<T_IQ3_S, true><<<tiles, 128, 0, stream>>>(prepacked, dst, K, 0); break;
        case T_IQ3_XXS: q4t_repack_kernel<T_IQ3_XXS, true><<<tiles, 128, 0, stream>>>(prepacked, dst, K, 0); break;
        case T_IQ2_S: q4t_repack_kernel<T_IQ2_S, true><<<tiles, 128, 0, stream>>>(prepacked, dst, K, 0); break;
        case T_IQ2_XS: q4t_repack_kernel<T_IQ2_XS, true><<<tiles, 128, 0, stream>>>(prepacked, dst, K, 0); break;
        case T_IQ2_XXS: q4t_repack_kernel<T_IQ2_XXS, true><<<tiles, 128, 0, stream>>>(prepacked, dst, K, 0); break;
        default: break;
    }
}

// ---------------------------------------------------------------------------
// Register fields + load/decode for one 4-row chunk
// ---------------------------------------------------------------------------
struct Q4TReg {
    uint4 v0;        // Q8_0 unit0 / Q4_K qs / IQ4_XS sel
    uint4 v1;        // Q8_0 unit1 / Q4_K d2
    uint2 q0;        // lane qs word (IQ3_S/XXS/IQ2_S)
    uint2 ax0, ax1;  // aux rowpairs (IQ3_XXS/IQ2_XXS) / Q8_0 sc words
    uint2 d4;        // 4 row half d (IQ3_S/XXS/IQ2_S/XXS/IQ4_XS)
    uint32_t u0, u1, u2;
    uint16_t h0;
};

template <int TYPE>
__device__ __forceinline__ void q4t_load(const uint8_t* __restrict__ tile, int c,
                                         int nb, int lane, Q4TReg& R) {
    const int ib32 = lane >> 2;
    if constexpr (TYPE == T_Q8_0) {
        const uint8_t* qs = tile + size_t(c) * 1024;
        R.v0 = *reinterpret_cast<const uint4*>(qs + lane * 16);
        R.v1 = *reinterpret_cast<const uint4*>(qs + 512 + lane * 16);
        R.ax0 = *reinterpret_cast<const uint2*>(
            tile + size_t(nb) * 1024 + size_t(c) * 64 + ib32 * 8);
    } else if constexpr (TYPE == T_Q4_K) {
        R.v0 = *reinterpret_cast<const uint4*>(tile + size_t(c) * 512 + lane * 16);
        const uint8_t* sc = tile + size_t(nb) * 512 + size_t(c) * 48 + ib32 * 6;
        uint16_t t0, t1, t2;
        memcpy(&t0, sc, 2); memcpy(&t1, sc + 2, 2); memcpy(&t2, sc + 4, 2);
        R.u0 = t0; R.u1 = t1; R.u2 = t2;
        R.v1 = *reinterpret_cast<const uint4*>(tile + size_t(nb) * 560 + size_t(c) * 16);
    } else if constexpr (TYPE == T_IQ4_XS) {
        R.v0 = *reinterpret_cast<const uint4*>(tile + size_t(c) * 512 + lane * 16);
        uint16_t lo;
        memcpy(&lo, tile + size_t(nb) * 512 + size_t(c) * 16 + ib32 * 2, 2);
        R.h0 = lo;
        R.u0 = tile[size_t(nb) * 528 + size_t(c) * 8 + ib32];
        R.d4 = *reinterpret_cast<const uint2*>(tile + size_t(nb) * 536 + size_t(c) * 8);
    } else if constexpr (TYPE == T_IQ3_S) {
        R.q0 = *reinterpret_cast<const uint2*>(tile + size_t(c) * 256 + lane * 8);
        R.u0 = *reinterpret_cast<const uint32_t*>(
            tile + size_t(nb) * 256 + size_t(c) * 128 + lane * 4);
        R.u1 = *reinterpret_cast<const uint32_t*>(
            tile + size_t(nb) * 384 + size_t(c) * 32 + ib32 * 4);
        uint16_t scv;
        memcpy(&scv, tile + size_t(nb) * 416 + size_t(c) * 16 + ib32 * 2, 2);
        R.h0 = scv;
        R.d4 = *reinterpret_cast<const uint2*>(tile + size_t(nb) * 432 + size_t(c) * 8);
    } else if constexpr (TYPE == T_IQ3_XXS) {
        R.q0 = *reinterpret_cast<const uint2*>(tile + size_t(c) * 256 + lane * 8);
        const uint8_t* ax = tile + size_t(nb) * 256 + size_t(c) * 128;
        R.ax0 = *reinterpret_cast<const uint2*>(ax + ib32 * 8);
        R.ax1 = *reinterpret_cast<const uint2*>(ax + 64 + ib32 * 8);
        R.d4 = *reinterpret_cast<const uint2*>(tile + size_t(nb) * 384 + size_t(c) * 8);
    } else if constexpr (TYPE == T_IQ2_S) {
        R.q0 = *reinterpret_cast<const uint2*>(tile + size_t(c) * 256 + lane * 8);
        R.u0 = *reinterpret_cast<const uint32_t*>(
            tile + size_t(nb) * 256 + size_t(c) * 32 + ib32 * 4);
        R.u1 = *reinterpret_cast<const uint32_t*>(
            tile + size_t(nb) * 288 + size_t(c) * 32 + ib32 * 4);
        R.d4 = *reinterpret_cast<const uint2*>(tile + size_t(nb) * 320 + size_t(c) * 8);
    } else if constexpr (TYPE == T_IQ2_XS) {
        R.q0 = *reinterpret_cast<const uint2*>(tile + size_t(c) * 256 + lane * 8);
        R.u0 = *reinterpret_cast<const uint32_t*>(
            tile + size_t(nb) * 256 + size_t(c) * 32 + ib32 * 4);
        R.d4 = *reinterpret_cast<const uint2*>(tile + size_t(nb) * 288 + size_t(c) * 8);
    } else if constexpr (TYPE == T_IQ2_XXS) {
        R.u0 = *reinterpret_cast<const uint32_t*>(tile + size_t(c) * 128 + lane * 4);
        const uint8_t* ax = tile + size_t(nb) * 128 + size_t(c) * 128;
        R.ax0 = *reinterpret_cast<const uint2*>(ax + ib32 * 8);
        R.ax1 = *reinterpret_cast<const uint2*>(ax + 64 + ib32 * 8);
        R.d4 = *reinterpret_cast<const uint2*>(tile + size_t(nb) * 256 + size_t(c) * 8);
    }
}

__device__ __forceinline__ float q4t_half_lo(uint32_t w) {
    return __half2float(__ushort_as_half(uint16_t(w & 0xFFFFu)));
}
__device__ __forceinline__ float q4t_half_hi(uint32_t w) {
    return __half2float(__ushort_as_half(uint16_t(w >> 16)));
}

// Shared-memory codebook tables for IQ types (dynamic shared memory sized by
// the host to the max table size among the launched pieces).
template <int TYPE> __device__ __forceinline__ int q4t_table_bytes();
template <> __device__ __forceinline__ int q4t_table_bytes<T_Q8_0>() { return 0; }
template <> __device__ __forceinline__ int q4t_table_bytes<T_Q4_K>() { return 0; }
template <> __device__ __forceinline__ int q4t_table_bytes<T_IQ4_XS>() { return 0; }
template <> __device__ __forceinline__ int q4t_table_bytes<T_IQ3_S>() { return 512 * 4; }
template <> __device__ __forceinline__ int q4t_table_bytes<T_IQ3_XXS>() { return 256 * 4; }
template <> __device__ __forceinline__ int q4t_table_bytes<T_IQ2_S>() { return 1024 * 8; }
template <> __device__ __forceinline__ int q4t_table_bytes<T_IQ2_XS>() { return 512 * 8; }
template <> __device__ __forceinline__ int q4t_table_bytes<T_IQ2_XXS>() { return 256 * 8; }

inline int q4t_table_bytes_host(uint32_t type) {
    switch (type) {
        case T_IQ3_S: return 512 * 4;
        case T_IQ3_XXS: return 256 * 4;
        case T_IQ2_S: return 1024 * 8;
        case T_IQ2_XS: return 512 * 8;
        case T_IQ2_XXS: return 256 * 8;
        default: return 0;
    }
}

template <int TYPE>
__device__ __forceinline__ void q4t_load_table_sh() {
    if constexpr (TYPE == T_IQ3_S || TYPE == T_IQ3_XXS || TYPE == T_IQ2_S ||
                  TYPE == T_IQ2_XS || TYPE == T_IQ2_XXS) {
        extern __shared__ uint8_t q4t_sh[];
        const uint8_t* src;
        if constexpr (TYPE == T_IQ3_S) src = reinterpret_cast<const uint8_t*>(cu::d_iq3s_grid);
        else if constexpr (TYPE == T_IQ3_XXS) src = reinterpret_cast<const uint8_t*>(cu::d_iq3xxs_grid);
        else if constexpr (TYPE == T_IQ2_S) src = reinterpret_cast<const uint8_t*>(cu::d_iq2s_grid);
        else if constexpr (TYPE == T_IQ2_XS) src = reinterpret_cast<const uint8_t*>(cu::d_iq2xs_grid);
        else src = reinterpret_cast<const uint8_t*>(cu::d_iq2xxs_grid);
        const int n4 = q4t_table_bytes<TYPE>() >> 4;
        for (int i = int(threadIdx.x); i < n4; i += int(blockDim.x)) {
            reinterpret_cast<uint4*>(q4t_sh)[i] =
                reinterpret_cast<const uint4*>(src)[i];
        }
        __syncthreads();
    }
}

template <int TYPE, bool SKIP = false>
__device__ __forceinline__ void q4t_decode_row(const Q4TReg& R, int r, int lane,
                                               bool active0, bool active1, uint32_t& w0,
                                               uint32_t& w1, float& s0, float& s1) {
    extern __shared__ uint8_t q4t_sh[];
    if constexpr (TYPE == T_Q8_0) {
        s1 = 0.f;
        uint32_t q0, q1;
        if (r == 0) { q0 = R.v0.x; q1 = R.v0.y; s0 = q4t_half_lo(R.ax0.x); }
        else if (r == 1) { q0 = R.v0.z; q1 = R.v0.w; s0 = q4t_half_hi(R.ax0.x); }
        else if (r == 2) { q0 = R.v1.x; q1 = R.v1.y; s0 = q4t_half_lo(R.ax0.y); }
        else { q0 = R.v1.z; q1 = R.v1.w; s0 = q4t_half_hi(R.ax0.y); }
        w0 = q0;
        w1 = q1;
    } else if constexpr (TYPE == T_Q4_K) {
        const uint32_t word =
            (r == 0) ? R.v0.x : (r == 1) ? R.v0.y : (r == 2) ? R.v0.z : R.v0.w;
        w0 = word & 0x0F0F0F0Fu;
        w1 = (word >> 4) & 0x0F0F0F0Fu;
        const uint64_t bits =
            uint64_t(R.u0) | (uint64_t(R.u1) << 16) | (uint64_t(R.u2) << 32);
        const uint32_t pair = uint32_t((bits >> (12 * r)) & 0xFFFu);
        const uint32_t d2 =
            (r == 0) ? R.v1.x : (r == 1) ? R.v1.y : (r == 2) ? R.v1.z : R.v1.w;
        const float d = q4t_half_lo(d2);
        const float dmin = q4t_half_hi(d2);
        s0 = d * float(pair & 63u);
        s1 = dmin * float(pair >> 6);
    } else if constexpr (TYPE == T_IQ4_XS) {
        s1 = 0.f;
        const uint32_t sel =
            (r == 0) ? R.v0.x : (r == 1) ? R.v0.y : (r == 2) ? R.v0.z : R.v0.w;
        const uint32_t s7 = sel & 0x77777777u;
        const uint32_t T0 = 0xBFAD9881u, T1 = 0xF6EADDCFu, T2 = 0x26190D01u,
                       T3 = 0x71594535u;
        const uint32_t lo0 = __byte_perm(T0, T1, s7), hi0 = __byte_perm(T2, T3, s7);
        const uint32_t lo1 = __byte_perm(T0, T1, s7 >> 16);
        const uint32_t hi1 = __byte_perm(T2, T3, s7 >> 16);
        const uint32_t bit = ((sel >> 3) & 0x11111111u) << 2;
        const uint32_t m0 = __byte_perm(0u, 0xFFFFFFFFu, bit);
        const uint32_t m1 = __byte_perm(0u, 0xFFFFFFFFu, bit >> 16);
        w0 = (lo0 & ~m0) | (hi0 & m0);
        w1 = (lo1 & ~m1) | (hi1 & m1);
        const uint32_t bits = uint32_t(R.h0) | (uint32_t(R.u0) << 16);
        const int ls = int((bits >> (6 * r)) & 0x3Fu);
        float d;
        if (r == 0) d = q4t_half_lo(R.d4.x);
        else if (r == 1) d = q4t_half_hi(R.d4.x);
        else if (r == 2) d = q4t_half_lo(R.d4.y);
        else d = q4t_half_hi(R.d4.y);
        s0 = d * float(ls - 32);
    } else if constexpr (TYPE == T_IQ3_S) {
        s1 = 0.f;
        const uint32_t q01w = (r < 2) ? R.q0.x : R.q0.y;
        const uint32_t q01 = (q01w >> (16 * (r & 1))) & 0xFFFFu;
        const uint32_t sgn = (R.u0 >> (8 * r)) & 0xFFu;
        const uint32_t qhval = (R.u1 >> (8 * r)) & 0xFFu;
        const uint32_t sel = (uint32_t(R.h0) >> (4 * r)) & 0xFu;
        const int l = lane & 3;
        float d;
        if (r == 0) d = q4t_half_lo(R.d4.x);
        else if (r == 1) d = q4t_half_hi(R.d4.x);
        else if (r == 2) d = q4t_half_lo(R.d4.y);
        else d = q4t_half_hi(R.d4.y);
        s0 = d * float(1 + 2 * int(sel));
        const uint32_t* tab = reinterpret_cast<const uint32_t*>(q4t_sh);
        if constexpr (SKIP) {
            w0 = 0; w1 = 0;
            if (active0) {
                const uint32_t i1 = (q01 & 0xFFu) | ((qhval << (8 - 2 * l)) & 256u);
                w0 = applys4(tab[i1], expands4(sgn & 0xF));
            }
            if (active1) {
                const uint32_t i2 = (q01 >> 8) | ((qhval << (7 - 2 * l)) & 256u);
                w1 = applys4(tab[i2], expands4(sgn >> 4));
            }
        } else {
            const uint32_t i1 = (q01 & 0xFFu) | ((qhval << (8 - 2 * l)) & 256u);
            const uint32_t i2 = (q01 >> 8) | ((qhval << (7 - 2 * l)) & 256u);
            w0 = applys4(tab[i1], expands4(sgn & 0xF));
            w1 = applys4(tab[i2], expands4(sgn >> 4));
        }
    } else if constexpr (TYPE == T_IQ3_XXS) {
        s1 = 0.f;
        const uint32_t q01w = (r < 2) ? R.q0.x : R.q0.y;
        const uint32_t q01 = (q01w >> (16 * (r & 1))) & 0xFFFFu;
        const uint32_t aux =
            (r == 0) ? R.ax0.x : (r == 1) ? R.ax0.y : (r == 2) ? R.ax1.x : R.ax1.y;
        const int l = lane & 3;
        float d;
        if (r == 0) d = q4t_half_lo(R.d4.x);
        else if (r == 1) d = q4t_half_hi(R.d4.x);
        else if (r == 2) d = q4t_half_lo(R.d4.y);
        else d = q4t_half_hi(R.d4.y);
        s0 = d * (0.5f + float(aux >> 28)) * 0.5f;
        const uint32_t sidx = (aux >> (7 * l)) & 127u;
        const uint32_t signs = sidx | ((__popc(sidx) & 1u) << 7);
        const uint32_t* tab = reinterpret_cast<const uint32_t*>(q4t_sh);
        if constexpr (SKIP) {
            w0 = 0; w1 = 0;
            if (active0) w0 = applys4(tab[q01 & 0xFFu], expands4(signs & 0xF));
            if (active1) w1 = applys4(tab[q01 >> 8], expands4(signs >> 4));
        } else {
            w0 = applys4(tab[q01 & 0xFFu], expands4(signs & 0xF));
            w1 = applys4(tab[q01 >> 8], expands4(signs >> 4));
        }
    } else if constexpr (TYPE == T_IQ2_S) {
        s1 = 0.f;
        const uint32_t qsw = (r < 2) ? R.q0.x : R.q0.y;
        const uint32_t qs2 = (qsw >> (16 * (r & 1))) & 0xFFFFu;
        const uint32_t qsb = qs2 & 0xFFu;
        const uint32_t sgn = qs2 >> 8;
        const uint32_t qhb = (R.u0 >> (8 * r)) & 0xFFu;
        const uint32_t sc = (R.u1 >> (8 * r)) & 0xFFu;
        const int l = lane & 3;
        const int idx = int(qsb) | ((int(qhb) << (8 - 2 * l)) & 0x300);
        float d;
        if (r == 0) d = q4t_half_lo(R.d4.x);
        else if (r == 1) d = q4t_half_hi(R.d4.x);
        else if (r == 2) d = q4t_half_lo(R.d4.y);
        else d = q4t_half_hi(R.d4.y);
        s0 = d * (0.5f + float((l < 2) ? (sc & 0xf) : (sc >> 4))) * 0.25f;
        const uint2* tab = reinterpret_cast<const uint2*>(q4t_sh);
        if constexpr (SKIP) {
            w0 = 0; w1 = 0;
            if (active0 || active1) {
                const uint2 g = tab[idx];
                if (active0) w0 = applys4(g.x, expands4(sgn & 0xF));
                if (active1) w1 = applys4(g.y, expands4(sgn >> 4));
            }
        } else {
            const uint2 g = tab[idx];
            w0 = applys4(g.x, expands4(sgn & 0xF));
            w1 = applys4(g.y, expands4(sgn >> 4));
        }
    } else if constexpr (TYPE == T_IQ2_XS) {
        s1 = 0.f;
        const uint32_t qsw = (r < 2) ? R.q0.x : R.q0.y;
        const uint32_t qs16 = (qsw >> (16 * (r & 1))) & 0xFFFFu;
        const uint32_t idx = qs16 & 511u;
        const uint32_t sidx = qs16 >> 9;
        const uint32_t sc = (R.u0 >> (8 * r)) & 0xFFu;
        const int l = lane & 3;
        const uint32_t nib = (l < 2) ? (sc & 0xF) : (sc >> 4);
        float d;
        if (r == 0) d = q4t_half_lo(R.d4.x);
        else if (r == 1) d = q4t_half_hi(R.d4.x);
        else if (r == 2) d = q4t_half_lo(R.d4.y);
        else d = q4t_half_hi(R.d4.y);
        s0 = d * (0.5f + float(nib)) * 0.25f;
        const uint32_t signs = sidx | ((__popc(sidx) & 1u) << 7);
        const uint2* tab = reinterpret_cast<const uint2*>(q4t_sh);
        if constexpr (SKIP) {
            w0 = 0; w1 = 0;
            if (active0 || active1) {
                const uint2 g = tab[idx];
                if (active0) w0 = applys4(g.x, expands4(signs & 0xF));
                if (active1) w1 = applys4(g.y, expands4(signs >> 4));
            }
        } else {
            const uint2 g = tab[idx];
            w0 = applys4(g.x, expands4(signs & 0xF));
            w1 = applys4(g.y, expands4(signs >> 4));
        }
    } else if constexpr (TYPE == T_IQ2_XXS) {
        s1 = 0.f;
        const uint32_t idx = (R.u0 >> (8 * r)) & 0xFFu;
        const uint32_t aux1 =
            (r == 0) ? R.ax0.x : (r == 1) ? R.ax0.y : (r == 2) ? R.ax1.x : R.ax1.y;
        const int l = lane & 3;
        float d;
        if (r == 0) d = q4t_half_lo(R.d4.x);
        else if (r == 1) d = q4t_half_hi(R.d4.x);
        else if (r == 2) d = q4t_half_lo(R.d4.y);
        else d = q4t_half_hi(R.d4.y);
        s0 = d * (0.5f + float(aux1 >> 28)) * 0.25f;
        const uint32_t sidx = (aux1 >> (7 * l)) & 127u;
        const uint32_t signs = sidx | ((__popc(sidx) & 1u) << 7);
        const uint2* tab = reinterpret_cast<const uint2*>(q4t_sh);
        if constexpr (SKIP) {
            w0 = 0; w1 = 0;
            if (active0 || active1) {
                const uint2 g = tab[idx];
                if (active0) w0 = applys4(g.x, expands4(signs & 0xF));
                if (active1) w1 = applys4(g.y, expands4(signs >> 4));
            }
        } else {
            const uint2 g = tab[idx];
            w0 = applys4(g.x, expands4(signs & 0xF));
            w1 = applys4(g.y, expands4(signs >> 4));
        }
    }
}

// One row/token contribution helper (matches dp4a_apply rounding).
template <int TYPE>
__device__ __forceinline__ void q4t_acc(float& acc, uint32_t w0, uint32_t w1, float s0,
                                        float s1, uint2 qv, float2 dv) {
    const int di = dp4a_u32(w0, qv.x, dp4a_u32(w1, qv.y, 0));
    if constexpr (TYPE == T_Q4_K) {
        const float w0s = s0 * dv.x;
        const float w1s = s1 * dv.x;
        acc = fmaf(w0s, float(di), acc - w1s * (0.25f * dv.y));
    } else {
        acc = fmaf(s0 * dv.x, float(di), acc);
    }
}

// ---------------------------------------------------------------------------
// Dense q4t GEMV group kernel: block = 32*KS (one 4-row tile per block, warps
// split K chunks).  Supports TT=1..4 tokens and per-piece epilogues.
// ---------------------------------------------------------------------------
constexpr int kQ4TMaxPieces = 8;
struct GemvPieceQ4T {
    const uint8_t* W = nullptr;
    int64_t K = 0, N = 0;
    uint64_t rb = 0;  // original row bytes (tile bytes = 4*rb)
    float* y = nullptr;
    uint32_t type = 0;
    const uint8_t* qx = nullptr;
    const float4* dsx = nullptr;
    const float* add_vec = nullptr;
    float* streams = nullptr;
    const float* mix9 = nullptr;
    const float* write3 = nullptr;
    float alpha = 1.f;
    float beta = 0.f;
};
struct Q4TGemvArg {
    GemvPieceQ4T m[kQ4TMaxPieces];
    int32_t tiles[kQ4TMaxPieces];
    int32_t n;
    int32_t stream_H;
    bool act;
};

template <int TYPE, int TT, int KS, int TW>
__device__ __forceinline__ void q4t_gemv_piece(const GemvPieceQ4T& d, int block_local,
                                               const Q4TGemvArg& g, float* red,
                                               int lane, int warp) {
    q4t_load_table_sh<TYPE>();
    const int nb = int(d.K >> 8);
    const int tiles_total = int(d.N >> 2);
    const int sb = lane >> 2;
#pragma unroll 1
    for (int j = 0; j < TW; ++j) {
        const int tile_local = block_local * TW + j;
        if (tile_local >= tiles_total) break;
        const uint8_t* tile =
            d.W + size_t(tile_local) * size_t(nb) * (4 * Q4T<TYPE>::kRC);
        const int64_t row0 = int64_t(tile_local) * 4;
        float acc[TT][4];
#pragma unroll
        for (int t = 0; t < TT; ++t)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[t][r] = 0.f;
        for (int c = warp; c < nb; c += KS) {
            Q4TReg R;
            q4t_load<TYPE>(tile, c, nb, lane, R);
            uint4 qv[TT];
            float4 dv[TT];
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                qv[t] = *reinterpret_cast<const uint4*>(
                    d.qx + int64_t(t) * 2 * d.K + int64_t(c) * 512 + lane * 16);
                dv[t] = d.dsx[int64_t(t) * (d.K >> 5) + int64_t(c) * 8 + sb];
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                uint32_t w0, w1;
                float s0, s1;
                q4t_decode_row<TYPE, false>(R, r, lane, false, false, w0, w1, s0, s1);
#pragma unroll
                for (int t = 0; t < TT; ++t)
                    q82_acc<TYPE>(acc[t][r], w0, w1, s0, s1, qv[t], dv[t]);
            }
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                float a = acc[t][r];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1)
                    a += __shfl_xor_sync(0xffffffffu, a, o);
                if (lane == 0) red[(warp * TT + t) * 4 + r] = a;
            }
        }
        __syncthreads();
        if (threadIdx.x < TT * 4) {
            const int t = threadIdx.x >> 2;
            const int r = threadIdx.x & 3;
            const int64_t row = row0 + r;
            if (row < d.N) {
                float a = 0.f;
#pragma unroll
                for (int k = 0; k < KS; ++k) a += red[(k * TT + t) * 4 + r];
                q81_epilogue<TT, 1>(t, row, d.N, a, g.act, d.alpha, d.beta, d.y,
                                    d.add_vec, d.streams, d.mix9, d.write3, g.stream_H);
            }
        }
        __syncthreads();
    }
}

template <int TT, int KS>
__global__ void __launch_bounds__(32 * KS) q4t_gemv_kernel(Q4TGemvArg g) {
    int b = int(blockIdx.x);
    int mi = 0;
    while (mi < g.n && b >= g.tiles[mi]) {
        b -= g.tiles[mi];
        ++mi;
    }
    if (mi >= g.n) return;
    const GemvPieceQ4T& d = g.m[mi];
    __shared__ float red[KS * TT * 4];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    constexpr int kTW = 1;
    switch (d.type) {
        case T_Q8_0: q4t_gemv_piece<T_Q8_0, TT, KS, kTW>(d, b, g, red, lane, warp); break;
        case T_Q4_K: q4t_gemv_piece<T_Q4_K, TT, KS, kTW>(d, b, g, red, lane, warp); break;
        case T_IQ2_XXS: q4t_gemv_piece<T_IQ2_XXS, TT, KS, kTW>(d, b, g, red, lane, warp); break;
        case T_IQ2_XS: q4t_gemv_piece<T_IQ2_XS, TT, KS, kTW>(d, b, g, red, lane, warp); break;
        case T_IQ2_S: q4t_gemv_piece<T_IQ2_S, TT, KS, kTW>(d, b, g, red, lane, warp); break;
        case T_IQ3_XXS: q4t_gemv_piece<T_IQ3_XXS, TT, KS, kTW>(d, b, g, red, lane, warp); break;
        case T_IQ3_S: q4t_gemv_piece<T_IQ3_S, TT, KS, kTW>(d, b, g, red, lane, warp); break;
        case T_IQ4_XS: q4t_gemv_piece<T_IQ4_XS, TT, KS, kTW>(d, b, g, red, lane, warp); break;
        default: break;
    }
}

template <int TT>
inline void launch_q4t_gemv_ks(const Q4TGemvArg& g, int total, int ks, int shbytes,
                               cudaStream_t stream) {
    if (ks == 4) q4t_gemv_kernel<TT, 4><<<total, 128, shbytes, stream>>>(g);
    else if (ks == 3) q4t_gemv_kernel<TT, 3><<<total, 96, shbytes, stream>>>(g);
    else if (ks == 2) q4t_gemv_kernel<TT, 2><<<total, 64, shbytes, stream>>>(g);
    else q4t_gemv_kernel<TT, 1><<<total, 32, shbytes, stream>>>(g);
}

inline int q4t_pick_ks(int64_t K) {
    const int nb = int(K >> 8);
    if (nb <= 1) return 1;
    if ((nb % 4) == 0) return 4;
    if ((nb % 3) == 0) return 3;
    return 2;
}

// Host entry: grouped dense Q4T GEMV (TT = 1..4 tokens).
inline void gemv_group_q4t(const GemvPieceQ4T* pieces, int n, int TT, int stream_H = 0,
                           bool act = false, cudaStream_t stream = 0) {
    if (n <= 0) return;
    if (n > kQ4TMaxPieces) throw std::runtime_error("q4t::gemv_group: too many pieces");
    if (TT < 1 || TT > 4) throw std::runtime_error("q4t::gemv_group: TT 1..4");
    Q4TGemvArg g{};
    g.n = n;
    g.stream_H = stream_H;
    g.act = act;
    int total = 0;
    int ks = 4;
    int shbytes = 0;
    for (int i = 0; i < n; ++i) {
        g.m[i] = pieces[i];
        // Pieces in one launch must share K (same ks) for the shared kernel.
        if (i == 0) ks = q4t_pick_ks(pieces[i].K);
        g.tiles[i] = int32_t(pieces[i].N >> 2);
        total += g.tiles[i];
        const int tb = q4t_table_bytes_host(pieces[i].type);
        if (tb > shbytes) shbytes = tb;
    }
    if (total <= 0) return;
    switch (TT) {
        case 1: launch_q4t_gemv_ks<1>(g, total, ks, shbytes, stream); break;
        case 2: launch_q4t_gemv_ks<2>(g, total, ks, shbytes, stream); break;
        case 3: launch_q4t_gemv_ks<3>(g, total, ks, shbytes, stream); break;
        case 4: launch_q4t_gemv_ks<4>(g, total, ks, shbytes, stream); break;
    }
}

// ---------------------------------------------------------------------------
// MoE routed-expert Q4T kernels (up with clamp_relu2, down with weight and
// optional ReLU^2 zero-skip predication using union masks).
// ---------------------------------------------------------------------------
struct Q4TMoeArg {
    const uint8_t* ptr[80];
    int32_t off[80];
    int32_t cnt[80];
    int16_t tok[80];
    int16_t dst[80];
    float wmem[80];
    int32_t ngroups;
    int64_t K, N;
    uint64_t rb;
};

template <int TYPE, int MAXMEM, int TW>
__global__ void __launch_bounds__(256) q4t_moe_up_kernel(
    Q4TMoeArg m, const uint8_t* __restrict__ qx, const float4* __restrict__ dsx,
    float* __restrict__ y) {
    const int g = int(blockIdx.y);
    if (g >= m.ngroups) return;
    q4t_load_table_sh<TYPE>();
    const int nb = int(m.K >> 8);
    const int tiles_total = int(m.N >> 2);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int off = m.off[g];
    const int cnt = m.cnt[g];
    const uint8_t* qr[MAXMEM];
    const float4* dr[MAXMEM];
    int16_t adst[MAXMEM];
#pragma unroll
    for (int i = 0; i < MAXMEM; ++i) {
        if (i < cnt) {
            const int64_t trow = int64_t(m.tok[off + i]);
            qr[i] = qx + trow * 2 * m.K;
            dr[i] = dsx + trow * (m.K >> 5);
            adst[i] = m.dst[off + i];
        } else {
            qr[i] = qx;
            dr[i] = dsx;
            adst[i] = 0;
        }
    }
    const int sb = lane >> 2;
#pragma unroll 1
    for (int j = 0; j < TW; ++j) {
        const int tile_idx = (int(blockIdx.x) * 8 + warp) * TW + j;
        if (tile_idx >= tiles_total) break;
        const uint8_t* tile =
            m.ptr[g] + size_t(tile_idx) * size_t(nb) * (4 * Q4T<TYPE>::kRC);
        const int64_t row0 = int64_t(tile_idx) * 4;
        float acc[MAXMEM][4];
#pragma unroll
        for (int i = 0; i < MAXMEM; ++i)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[i][r] = 0.f;
        for (int c = 0; c < nb; ++c) {
            Q4TReg R;
            q4t_load<TYPE>(tile, c, nb, lane, R);
            uint4 qv[MAXMEM];
            float4 dv[MAXMEM];
#pragma unroll
            for (int i = 0; i < MAXMEM; ++i) {
                if (i < cnt) {
                    qv[i] = *reinterpret_cast<const uint4*>(
                        qr[i] + int64_t(c) * 512 + lane * 16);
                    dv[i] = dr[i][int64_t(c) * 8 + sb];
                }
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                uint32_t w0, w1;
                float s0, s1;
                q4t_decode_row<TYPE, false>(R, r, lane, false, false, w0, w1, s0, s1);
#pragma unroll
                for (int i = 0; i < MAXMEM; ++i) {
                    if (i < cnt) q82_acc<TYPE>(acc[i][r], w0, w1, s0, s1, qv[i], dv[i]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < MAXMEM; ++i) {
            if (i >= cnt) break;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                float a = acc[i][r];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
                if (lane == 0 && row0 + r < m.N)
                    y[int64_t(adst[i]) * m.N + row0 + r] = cu::clamp_relu2_scalar(a);
            }
        }
    }
}

template <int TYPE, int MAXMEM, int TW, bool SKIP>
__global__ void __launch_bounds__(256) q4t_moe_down_kernel(
    Q4TMoeArg m, const uint8_t* __restrict__ qx, const float4* __restrict__ dsx,
    const uint64_t* __restrict__ masks, float* __restrict__ y) {
    const int g = int(blockIdx.y);
    if (g >= m.ngroups) return;
    q4t_load_table_sh<TYPE>();
    const int nb = int(m.K >> 8);
    const int tiles_total = int(m.N >> 2);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int off = m.off[g];
    const int cnt = m.cnt[g];
    const uint8_t* qr[MAXMEM];
    const float4* dr[MAXMEM];
    float aw[MAXMEM];
    int16_t adst[MAXMEM];
#pragma unroll
    for (int i = 0; i < MAXMEM; ++i) {
        if (i < cnt) {
            const int64_t xrow = int64_t(m.dst[off + i]);
            qr[i] = qx + xrow * 2 * m.K;
            dr[i] = dsx + xrow * (m.K >> 5);
            aw[i] = m.wmem[off + i];
            adst[i] = m.dst[off + i];
        } else {
            qr[i] = qx;
            dr[i] = dsx;
            aw[i] = 0.f;
            adst[i] = 0;
        }
    }
    const int sb = lane >> 2;
    const uint64_t* gm = masks + size_t(g) * size_t(nb);
#pragma unroll 1
    for (int j = 0; j < TW; ++j) {
        const int tile_idx = (int(blockIdx.x) * 8 + warp) * TW + j;
        if (tile_idx >= tiles_total) break;
        const uint8_t* tile =
            m.ptr[g] + size_t(tile_idx) * size_t(nb) * (4 * Q4T<TYPE>::kRC);
        const int64_t row0 = int64_t(tile_idx) * 4;
        float acc[MAXMEM][4];
#pragma unroll
        for (int i = 0; i < MAXMEM; ++i)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[i][r] = 0.f;
        for (int c = 0; c < nb; ++c) {
            bool act0 = true, act1 = true;
            if constexpr (SKIP) {
                const uint64_t mk = gm[c];
                if (!mk) continue;
                act0 = ((mk >> (2 * lane)) & 1ull) != 0ull;
                act1 = ((mk >> (2 * lane + 1)) & 1ull) != 0ull;
            }
            Q4TReg R;
            q4t_load<TYPE>(tile, c, nb, lane, R);
            uint4 qv[MAXMEM];
            float4 dv[MAXMEM];
#pragma unroll
            for (int i = 0; i < MAXMEM; ++i) {
                if (i < cnt) {
                    qv[i] = *reinterpret_cast<const uint4*>(
                        qr[i] + int64_t(c) * 512 + lane * 16);
                    dv[i] = dr[i][int64_t(c) * 8 + sb];
                }
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if constexpr (SKIP) {
                    if (!(act0 || act1)) continue;
                }
                uint32_t w0, w1;
                float s0, s1;
                q4t_decode_row<TYPE, SKIP>(R, r, lane, act0, act1, w0, w1, s0, s1);
#pragma unroll
                for (int i = 0; i < MAXMEM; ++i) {
                    if (i < cnt) q82_acc<TYPE>(acc[i][r], w0, w1, s0, s1, qv[i], dv[i]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < MAXMEM; ++i) {
            if (i >= cnt) break;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                float a = acc[i][r];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
                if (lane == 0 && row0 + r < m.N)
                    y[int64_t(adst[i]) * m.N + row0 + r] = aw[i] * a;
            }
        }
    }
}

// Union active 4-K subgroup mask from q8_1 eup rows (variable cnt per group).
__global__ void __launch_bounds__(64) q4t_prep_mask_kernel(
    Q4TMoeArg m, const uint8_t* __restrict__ qx, uint64_t* __restrict__ masks) {
    const int b = int(blockIdx.x);
    const int g = int(blockIdx.y);
    const int nb = int(m.K >> 8);
    if (g >= m.ngroups || b >= nb) return;
    const int e = threadIdx.x;  // subgroup 0..63
    const int off = m.off[g];
    const int cnt = m.cnt[g];
    uint32_t any = 0;
    for (int i = 0; i < cnt; ++i) {
        const int row = m.dst[off + i];
        const int lane = e >> 1;
        const int half = e & 1;
        const uint8_t* p = qx + size_t(row) * size_t(2 * m.K) + size_t(b) * 512 +
                           size_t(lane) * 16;
        uint32_t w1, w2;
        memcpy(&w1, p + half * 4, 4);
        memcpy(&w2, p + 8 + half * 4, 4);
        any |= (w1 | w2);
    }
    const bool nz = (any != 0u);
    const uint32_t bm = __ballot_sync(0xffffffffu, nz);
    __shared__ uint32_t sh[2];
    if ((e & 31) == 0) sh[e >> 5] = bm;
    __syncthreads();
    if (e == 0)
        masks[size_t(g) * size_t(nb) + size_t(b)] =
            uint64_t(sh[0]) | (uint64_t(sh[1]) << 32);
}

inline void q4t_split_arg(const Q4TMoeArg& src, int lo, int hi, Q4TMoeArg& dst) {
    dst = Q4TMoeArg{};
    dst.K = src.K; dst.N = src.N; dst.rb = src.rb;
    dst.ngroups = 0;
    int mem = 0;
    for (int g = 0; g < src.ngroups; ++g) {
        const int c = src.cnt[g];
        if (c < lo || c > hi) continue;
        const int d = dst.ngroups++;
        dst.ptr[d] = src.ptr[g];
        dst.off[d] = mem;
        dst.cnt[d] = c;
        for (int i = 0; i < c; ++i) {
            dst.tok[mem] = src.tok[src.off[g] + i];
            dst.dst[mem] = src.dst[src.off[g] + i];
            dst.wmem[mem] = src.wmem[src.off[g] + i];
            ++mem;
        }
    }
}

template <int TYPE, int MAXMEM, int TW>
inline void launch_q4t_up(const Q4TMoeArg& m, const uint8_t* qx, const float4* dsx,
                          float* y, cudaStream_t stream) {
    if (m.ngroups <= 0) return;
    const int tiles = int(m.N >> 2);
    const int blocks = (tiles + 8 * TW - 1) / (8 * TW);
    dim3 grid(blocks, m.ngroups);
    const int shb = q4t_table_bytes_host(TYPE);
    q4t_moe_up_kernel<TYPE, MAXMEM, TW><<<grid, 256, shb, stream>>>(m, qx, dsx, y);
}
template <int TYPE, int MAXMEM, int TW>
inline void launch_q4t_down(const Q4TMoeArg& m, const uint8_t* qx, const float4* dsx,
                            const uint64_t* masks, float* y, bool skip,
                            cudaStream_t stream) {
    if (m.ngroups <= 0) return;
    const int tiles = int(m.N >> 2);
    const int blocks = (tiles + 8 * TW - 1) / (8 * TW);
    dim3 grid(blocks, m.ngroups);
    const int shb = q4t_table_bytes_host(TYPE);
    if (skip)
        q4t_moe_down_kernel<TYPE, MAXMEM, TW, true>
            <<<grid, 256, shb, stream>>>(m, qx, dsx, masks, y);
    else
        q4t_moe_down_kernel<TYPE, MAXMEM, TW, false>
            <<<grid, 256, shb, stream>>>(m, qx, dsx, masks, y);
}

template <int TYPE, bool UP>
inline void dispatch_q4t_moe_type(const Q4TMoeArg& m, const uint8_t* qx, const float4* dsx,
                                  const uint64_t* masks, float* y, bool skip,
                                  cudaStream_t stream) {
    Q4TMoeArg a1{}, a2{}, a4{};
    q4t_split_arg(m, 1, 1, a1);
    q4t_split_arg(m, 2, 2, a2);
    q4t_split_arg(m, 3, 4, a4);
    constexpr int kUpTW = 2;
    constexpr int kDnTW = 1;
    auto go = [&](const Q4TMoeArg& a, auto maxmem_tag) {
        constexpr int MM = decltype(maxmem_tag)::value;
        if (a.ngroups <= 0) return;
        if constexpr (UP) launch_q4t_up<TYPE, MM, kUpTW>(a, qx, dsx, y, stream);
        else launch_q4t_down<TYPE, MM, kDnTW>(a, qx, dsx, masks, y, skip, stream);
    };
    go(a1, std::integral_constant<int, 1>{});
    go(a2, std::integral_constant<int, 2>{});
    go(a4, std::integral_constant<int, 4>{});
}

template <bool UP>
inline void dispatch_q4t_moe_any(uint32_t type, const Q4TMoeArg& m, const uint8_t* qx,
                                 const float4* dsx, const uint64_t* masks, float* y,
                                 bool skip, cudaStream_t stream) {
    switch (type) {
        case T_Q8_0: dispatch_q4t_moe_type<T_Q8_0, UP>(m, qx, dsx, masks, y, skip, stream); break;
        case T_Q4_K: dispatch_q4t_moe_type<T_Q4_K, UP>(m, qx, dsx, masks, y, skip, stream); break;
        case T_IQ2_XXS: dispatch_q4t_moe_type<T_IQ2_XXS, UP>(m, qx, dsx, masks, y, skip, stream); break;
        case T_IQ2_XS: dispatch_q4t_moe_type<T_IQ2_XS, UP>(m, qx, dsx, masks, y, skip, stream); break;
        case T_IQ2_S: dispatch_q4t_moe_type<T_IQ2_S, UP>(m, qx, dsx, masks, y, skip, stream); break;
        case T_IQ3_XXS: dispatch_q4t_moe_type<T_IQ3_XXS, UP>(m, qx, dsx, masks, y, skip, stream); break;
        case T_IQ3_S: dispatch_q4t_moe_type<T_IQ3_S, UP>(m, qx, dsx, masks, y, skip, stream); break;
        case T_IQ4_XS: dispatch_q4t_moe_type<T_IQ4_XS, UP>(m, qx, dsx, masks, y, skip, stream); break;
        default: throw std::runtime_error("q4t::moe: unsupported type");
    }
}

// Full routed-expert hit path using Q4T tiled expert slots.
struct Q4TMoeScratch {
    uint8_t* qx_up = nullptr;
    float4* ds_up = nullptr;
    uint8_t* qx_eup = nullptr;
    float4* ds_eup = nullptr;
    uint64_t* masks = nullptr;
};

inline void moe_hits_q4t(uint32_t up_type, uint32_t down_type, uint64_t up_rb,
                         uint64_t down_rb, int64_t K_up, int64_t K_down,
                         const uint8_t* const* up_ptrs, const uint8_t* const* down_ptrs,
                         const int16_t* tok, const float* w, int A, int M,
                         const float* x, float* eup, float* edown,
                         const Q4TMoeScratch& sc, bool use_skip = true,
                         cudaStream_t stream = 0) {
    if (A <= 0) return;
    if (A > 80) throw std::runtime_error("q4t::moe_hits: A > 80");
    if ((K_up & 255) || (K_down & 255))
        throw std::runtime_error("q4t::moe_hits: K not multiple of 256");
    quantize_q8_2(x, M, K_up, sc.qx_up, sc.ds_up, false, stream);
    Q4TMoeArg mu{};
    mu.ngroups = 0;
    mu.K = K_up; mu.N = 4096; mu.rb = up_rb;
    int gid[80], cnt[80];
    for (int a = 0; a < A; ++a) {
        int g = -1;
        for (int q = 0; q < mu.ngroups; ++q)
            if (mu.ptr[q] == up_ptrs[a] && cnt[q] < 4) { g = q; break; }
        if (g < 0) { g = mu.ngroups++; mu.ptr[g] = up_ptrs[a]; cnt[g] = 0; }
        gid[a] = g;
        ++cnt[g];
    }
    int cur[80], members = 0;
    for (int g = 0; g < mu.ngroups; ++g) {
        mu.off[g] = members; cur[g] = members; mu.cnt[g] = cnt[g]; members += cnt[g];
    }
    for (int a = 0; a < A; ++a) {
        const int m = cur[gid[a]]++;
        mu.tok[m] = tok[a];
        mu.dst[m] = int16_t(a);
        mu.wmem[m] = w[a];
    }
    dispatch_q4t_moe_any<true>(up_type, mu, sc.qx_up, sc.ds_up, nullptr, eup, false, stream);
    quantize_q8_2(eup, A, K_down, sc.qx_eup, sc.ds_eup, false, stream);
    Q4TMoeArg md{};
    md.ngroups = mu.ngroups;
    md.rb = down_rb; md.K = K_down; md.N = 768;
    for (int g = 0; g < mu.ngroups; ++g) {
        md.ptr[g] = down_ptrs[mu.dst[mu.off[g]]];
        md.off[g] = mu.off[g];
        md.cnt[g] = mu.cnt[g];
    }
    for (int i = 0; i < A; ++i) {
        md.tok[i] = mu.tok[i];
        md.dst[i] = mu.dst[i];
        md.wmem[i] = mu.wmem[i];
    }
    const bool skip = use_skip && sc.masks != nullptr;
    if (skip) {
        const int nb = int(K_down >> 8);
        dim3 pg(nb, md.ngroups);
        q4t_prep_mask_kernel<<<pg, 64, 0, stream>>>(md, sc.qx_eup, sc.masks);
    }
    dispatch_q4t_moe_any<false>(down_type, md, sc.qx_eup, sc.ds_eup, sc.masks, edown, skip,
                                stream);
}

// In-place 0-byte slot repack: up at slot[0..up_b), down at slot[up_b..up_b+dn_b).
// tmp must hold max(up_b, dn_b) bytes.
inline void q4t_repack_slot(uint32_t up_type, uint32_t down_type, uint8_t* slot,
                            uint8_t* tmp, int64_t K_up, int64_t N_up, uint64_t up_rb,
                            int64_t K_dn, int64_t N_dn, uint64_t dn_rb, uint64_t up_b,
                            uint64_t dn_b, cudaStream_t stream = 0) {
    if (up_b > 0 && q4t_supported(up_type, K_up, N_up)) {
        cudaMemcpyAsync(tmp, slot, size_t(up_b), cudaMemcpyDeviceToDevice, stream);
        q4t_repack(up_type, tmp, slot, K_up, N_up, up_rb, stream);
    }
    if (dn_b > 0 && q4t_supported(down_type, K_dn, N_dn)) {
        cudaMemcpyAsync(tmp, slot + up_b, size_t(dn_b), cudaMemcpyDeviceToDevice, stream);
        q4t_repack(down_type, tmp, slot + up_b, K_dn, N_dn, dn_rb, stream);
    }
}

}  // namespace q81
}  // namespace fast
}  // namespace m5
