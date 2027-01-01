#pragma once
// Wave 6B: inverse Q4T repack -> prefill packed layout
// ([rowt = row/64][block c][64 rows][block bytes]). Included only by
// m5_prefill.cu: rematerializes surviving decode-pool expert slots (Q4T
// field-major, 4-row tiles) into the layout the prefill module's light/heavy
// expert kernels consume, entirely on GPU (VRAM->VRAM).
#include <cstdint>
#include <cuda_runtime.h>

namespace m5 {
namespace fast {
namespace q81 {

template <int TYPE> struct UnrcRC;
template <> struct UnrcRC<16> { static constexpr int v = 66; };
template <> struct UnrcRC<17> { static constexpr int v = 74; };
template <> struct UnrcRC<18> { static constexpr int v = 98; };
template <> struct UnrcRC<21> { static constexpr int v = 110; };
template <> struct UnrcRC<22> { static constexpr int v = 82; };
template <int TYPE> constexpr int kUnrc = UnrcRC<TYPE>::v;

// ---------------------------------------------------------------------------
// Wave 6B: inverse Q4T repack -> prefill packed layout
// ([rowt = row/64][block c][64 rows][kRC bytes]). Used to rematerialize
// surviving decode-pool expert slots (Q4T field-major, 4-row tiles) into the
// layout the prefill module's light/heavy expert kernels consume, entirely on
// GPU (VRAM->VRAM), so surviving hot experts need not be re-streamed over PCIe.
// ---------------------------------------------------------------------------
template <int TYPE>
__global__ void __launch_bounds__(128) q4t_unrepack_kernel(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int64_t K) {
    constexpr int kRC = kUnrc<TYPE>;
    constexpr int kB4 = 4 * kUnrc<TYPE>;
    const int nb = int(K >> 8);
    const int tile_idx = int(blockIdx.x);
    const int row0 = tile_idx * 4;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const uint8_t* tile = src + size_t(tile_idx) * size_t(nb) * kB4;
    const size_t grp = size_t(row0 >> 6);
    const int rloc = row0 & 63;
    for (int c = warp; c < nb; c += 4) {
        uint8_t* dbase =
            dst + ((grp * size_t(nb) + size_t(c)) * 64 + size_t(rloc)) * size_t(kRC);
        if constexpr (TYPE == T_IQ3_S) {
            const uint2 q01p =
                *reinterpret_cast<const uint2*>(tile + size_t(c) * 256 + lane * 8);
            const uint32_t sgn4 = *reinterpret_cast<const uint32_t*>(
                tile + size_t(nb) * 256 + size_t(c) * 128 + lane * 4);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                uint8_t* p = dbase + size_t(r) * kRC;
                const uint16_t q01r = uint16_t((r < 2 ? q01p.x : q01p.y) >> (16 * (r & 1)));
                memcpy(p + 2 + 2 * lane, &q01r, 2);
                p[74 + lane] = uint8_t((sgn4 >> (8 * r)) & 0xff);
            }
            if (l == 0) {
                const uint32_t qh4 = *reinterpret_cast<const uint32_t*>(
                    tile + size_t(nb) * 384 + size_t(c) * 32 + ib32 * 4);
                const uint2 d16p = *reinterpret_cast<const uint2*>(
                    tile + size_t(nb) * 432 + size_t(c) * 8);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    uint8_t* p = dbase + size_t(r) * kRC;
                    p[66 + ib32] = uint8_t((qh4 >> (8 * r)) & 0xff);
                    const uint16_t d16v =
                        uint16_t((r < 2 ? d16p.x : d16p.y) >> (16 * (r & 1)));
                    memcpy(p, &d16v, 2);
                }
                if ((ib32 & 1) == 0) {
                    const uint16_t sc_a = *reinterpret_cast<const uint16_t*>(
                        tile + size_t(nb) * 416 + size_t(c) * 16 + ib32 * 2);
                    const uint16_t sc_b = *reinterpret_cast<const uint16_t*>(
                        tile + size_t(nb) * 416 + size_t(c) * 16 + (ib32 + 1) * 2);
                    const int j = ib32 >> 1;
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const uint8_t nib_a = uint8_t((sc_a >> (4 * r)) & 0xF);
                        const uint8_t nib_b = uint8_t((sc_b >> (4 * r)) & 0xF);
                        (dbase + size_t(r) * kRC)[106 + j] = uint8_t(nib_a | (nib_b << 4));
                    }
                }
            }
        } else if constexpr (TYPE == T_IQ3_XXS) {
            const uint2 q01p =
                *reinterpret_cast<const uint2*>(tile + size_t(c) * 256 + lane * 8);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                uint8_t* p = dbase + size_t(r) * kRC;
                const uint16_t q01r = uint16_t((r < 2 ? q01p.x : q01p.y) >> (16 * (r & 1)));
                memcpy(p + 2 + 2 * lane, &q01r, 2);
            }
            if (l == 0) {
                const uint8_t* ax = tile + size_t(nb) * 256 + size_t(c) * 128;
                const uint2 d16p = *reinterpret_cast<const uint2*>(
                    tile + size_t(nb) * 384 + size_t(c) * 8);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    uint8_t* p = dbase + size_t(r) * kRC;
                    const uint32_t auxw = *reinterpret_cast<const uint32_t*>(
                        ax + size_t(r >> 1) * 64 + ib32 * 8 + (r & 1) * 4);
                    memcpy(p + 66 + 4 * ib32, &auxw, 4);
                    if (ib32 == 0) {
                        const uint16_t d16v =
                            uint16_t((r < 2 ? d16p.x : d16p.y) >> (16 * (r & 1)));
                        memcpy(p, &d16v, 2);
                    }
                }
            }
        } else if constexpr (TYPE == T_IQ2_S) {
            const uint2 qs2p =
                *reinterpret_cast<const uint2*>(tile + size_t(c) * 256 + lane * 8);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                uint8_t* p = dbase + size_t(r) * kRC;
                const uint16_t v =
                    uint16_t((r < 2 ? qs2p.x : qs2p.y) >> (16 * (r & 1)));
                p[2 + lane] = uint8_t(v & 0xff);
                p[34 + lane] = uint8_t(v >> 8);
            }
            if (l == 0) {
                const uint32_t qh4 = *reinterpret_cast<const uint32_t*>(
                    tile + size_t(nb) * 256 + size_t(c) * 32 + ib32 * 4);
                const uint32_t sc4 = *reinterpret_cast<const uint32_t*>(
                    tile + size_t(nb) * 288 + size_t(c) * 32 + ib32 * 4);
                const uint2 d16p = *reinterpret_cast<const uint2*>(
                    tile + size_t(nb) * 320 + size_t(c) * 8);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    uint8_t* p = dbase + size_t(r) * kRC;
                    p[66 + ib32] = uint8_t((qh4 >> (8 * r)) & 0xff);
                    p[74 + ib32] = uint8_t((sc4 >> (8 * r)) & 0xff);
                    if (ib32 == 0) {
                        const uint16_t d16v =
                            uint16_t((r < 2 ? d16p.x : d16p.y) >> (16 * (r & 1)));
                        memcpy(p, &d16v, 2);
                    }
                }
            }
        } else if constexpr (TYPE == T_IQ2_XS) {
            const uint2 qsvp =
                *reinterpret_cast<const uint2*>(tile + size_t(c) * 256 + lane * 8);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                uint8_t* p = dbase + size_t(r) * kRC;
                const uint16_t qv =
                    uint16_t((r < 2 ? qsvp.x : qsvp.y) >> (16 * (r & 1)));
                memcpy(p + 2 + 2 * lane, &qv, 2);
            }
            if (l == 0) {
                const uint32_t sc4 = *reinterpret_cast<const uint32_t*>(
                    tile + size_t(nb) * 256 + size_t(c) * 32 + ib32 * 4);
                const uint2 d16p = *reinterpret_cast<const uint2*>(
                    tile + size_t(nb) * 288 + size_t(c) * 8);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    uint8_t* p = dbase + size_t(r) * kRC;
                    p[66 + ib32] = uint8_t((sc4 >> (8 * r)) & 0xff);
                    if (ib32 == 0) {
                        const uint16_t d16v =
                            uint16_t((r < 2 ? d16p.x : d16p.y) >> (16 * (r & 1)));
                        memcpy(p, &d16v, 2);
                    }
                }
            }
        } else if constexpr (TYPE == T_IQ2_XXS) {
            const uint32_t idx4 =
                *reinterpret_cast<const uint32_t*>(tile + size_t(c) * 128 + lane * 4);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                uint8_t* p = dbase + size_t(r) * kRC;
                p[2 + 8 * ib32 + l] = uint8_t((idx4 >> (8 * r)) & 0xff);
            }
            if (l == 0) {
                const uint8_t* ax = tile + size_t(nb) * 128 + size_t(c) * 128;
                const uint2 d16p = *reinterpret_cast<const uint2*>(
                    tile + size_t(nb) * 256 + size_t(c) * 8);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    uint8_t* p = dbase + size_t(r) * kRC;
                    const uint32_t auxw = *reinterpret_cast<const uint32_t*>(
                        ax + size_t(r >> 1) * 64 + ib32 * 8 + (r & 1) * 4);
                    memcpy(p + 6 + 8 * ib32, &auxw, 4);
                    if (ib32 == 0) {
                        const uint16_t d16v =
                            uint16_t((r < 2 ? d16p.x : d16p.y) >> (16 * (r & 1)));
                        memcpy(p, &d16v, 2);
                    }
                }
            }
        }
    }
}

inline bool q4t_unrepack_to_prepacked(uint32_t type, const uint8_t* src_q4t,
                                      uint8_t* dst_prepacked, int64_t K, int64_t N,
                                      cudaStream_t stream = 0) {
    if ((K & 255) != 0 || (N & 3) != 0 || N <= 0 || K <= 0) return false;
    const int tiles = int(N >> 2);
    switch (type) {
        case T_IQ3_S: q4t_unrepack_kernel<T_IQ3_S><<<tiles, 128, 0, stream>>>(src_q4t, dst_prepacked, K); break;
        case T_IQ3_XXS: q4t_unrepack_kernel<T_IQ3_XXS><<<tiles, 128, 0, stream>>>(src_q4t, dst_prepacked, K); break;
        case T_IQ2_S: q4t_unrepack_kernel<T_IQ2_S><<<tiles, 128, 0, stream>>>(src_q4t, dst_prepacked, K); break;
        case T_IQ2_XS: q4t_unrepack_kernel<T_IQ2_XS><<<tiles, 128, 0, stream>>>(src_q4t, dst_prepacked, K); break;
        case T_IQ2_XXS: q4t_unrepack_kernel<T_IQ2_XXS><<<tiles, 128, 0, stream>>>(src_q4t, dst_prepacked, K); break;
        default: return false;
    }
    return true;
}

}  // namespace q81
}  // namespace fast
}  // namespace m5
