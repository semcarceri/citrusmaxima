// 0-byte-overhead 64-row x 256-K super-tile column-major IQ3_S / IQ3_XXS down
// projection with exact-zero skipping on clamped-ReLU^2 sparse inputs.
//
// Tile size equals 64 rows x block bytes (IQ3_S 64*110 = 7040 B, IQ3_XXS
// 64*98 = 6272 B); slot footprint is unchanged. 4-K subgroups are skipped when
// the union active mask for a MoE group has no non-zero input column; exact
// zero addends are omitted (bit-exact for +0.0/-0.0 value semantics). The FP32
// accumulation order differs from the row-major kernel only in grouping by
// 32-K blocks (deterministic); gated by greedy token parity + maxd selftest.
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

// NOTE: this header is included from inside namespace m5::fast
// (m5_fast_kernels.cuh, after MoeArg and the sign helpers are defined).
namespace ct {

constexpr int kRows = 64;
constexpr int kTileIQ3S = 64 * 110;   // 7040
constexpr int kTileIQ3XXS = 64 * 98;  // 6272
constexpr int kGrpIQ3S = 864;
constexpr int kGrpIQ3XXS = 768;

template <int TYPE> struct TileInfo;
template <> struct TileInfo<T_IQ3_S> {
    static constexpr int kTileB = kTileIQ3S;
    static constexpr int kGrpB = kGrpIQ3S;
    static constexpr int kSrcB = 110;
};
template <> struct TileInfo<T_IQ3_XXS> {
    static constexpr int kTileB = kTileIQ3XXS;
    static constexpr int kGrpB = kGrpIQ3XXS;
    static constexpr int kSrcB = 98;
};

inline bool supported(uint32_t type, int64_t K, int64_t N) {
    return (type == T_IQ3_S || type == T_IQ3_XXS) && K == 4096 && N == 768;
}

// ---------------------------------------------------------------------------
// Repack: row-major [N rows][K/256 chunks] -> super-tiles
// tile(row_tile, b) at (row_tile * (K/256) + b) * kTileB
// ---------------------------------------------------------------------------
template <int TYPE>
__global__ void __launch_bounds__(256) repack_kernel(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int64_t K, int64_t N,
    uint64_t src_rb) {
    constexpr int SB = TileInfo<TYPE>::kSrcB;
    constexpr int TB = TileInfo<TYPE>::kTileB;
    constexpr int GB = TileInfo<TYPE>::kGrpB;
    const int64_t nb = K >> 8;
    const int64_t tile_idx = blockIdx.x;
    const int64_t row_tile = tile_idx / nb;
    const int64_t b = tile_idx - row_tile * nb;
    const int64_t row0 = row_tile * 64;
    __shared__ uint8_t sh[64 * SB];
    const int tid = threadIdx.x;
    // Coalesced per-row copy of the 64 source chunks into shared memory.
    for (int r = 0; r < 64; ++r) {
        const int64_t row = row0 + r;
        const uint8_t* s = src + uint64_t(row < N ? row : 0) * src_rb + uint64_t(b) * SB;
        for (int o = tid; o < SB; o += 256)
            sh[r * SB + o] = (row < N) ? s[o] : 0;
    }
    __syncthreads();
    uint8_t* tile = dst + tile_idx * TB;
    // d plane (64 fp16).
    if (tid < 64) {
        tile[tid * 2] = sh[tid * SB];
        tile[tid * 2 + 1] = sh[tid * SB + 1];
    }
    if constexpr (TYPE == T_IQ3_S) {
        // sc plane per group: 32 bytes (byte i = low nibble row 2i, high row 2i+1).
        if (tid < 32) {
            const int r0 = tid * 2, r1 = tid * 2 + 1;
            for (int g = 0; g < 8; ++g) {
                const uint8_t b0 = sh[r0 * SB + 106 + (g >> 1)];
                const uint8_t b1 = sh[r1 * SB + 106 + (g >> 1)];
                const uint32_t n0 = (g & 1) ? (b0 >> 4) : (b0 & 0xF);
                const uint32_t n1 = (g & 1) ? (b1 >> 4) : (b1 & 0xF);
                tile[128 + g * GB + tid] = uint8_t(n0 | (n1 << 4));
            }
        }
        // grid+sign planes: 64 subgroups x 8 row-groups.
        for (int task = tid; task < 64 * 8; task += 256) {
            const int e = task >> 3;       // subgroup 0..63 (group g8 = e>>3, h = e&7)
            const int k = task & 7;        // rows 8k .. 8k+7
            const int g8 = e >> 3;
            const int h = e & 7;
            uint8_t* S = tile + 128 + g8 * GB + 32 + h * 104;
            uint8_t out[9];
#pragma unroll
            for (int i = 0; i < 9; ++i) out[i] = 0;
            uint8_t sgn_out[4];
            for (int i = 0; i < 8; ++i) {
                const int r = k * 8 + i;
                const uint8_t q = sh[r * SB + 2 + e];
                const uint8_t hb = sh[r * SB + 66 + (e >> 3)];
                const uint32_t idx = uint32_t(q) | (uint32_t((hb >> (e & 7)) & 1) << 8);
                const int bit = 9 * i;
                const int bo = bit >> 3;
                const int shb = bit & 7;
                out[bo] |= uint8_t((idx << shb) & 0xFF);
                out[bo + 1] |= uint8_t((idx >> (8 - shb)) & 0xFF);
                const uint8_t sb = sh[r * SB + 74 + (e >> 1)];
                const uint8_t nib = (e & 1) ? (sb >> 4) : (sb & 0xF);
                if ((i & 1) == 0) sgn_out[i >> 1] = nib;
                else sgn_out[i >> 1] |= uint8_t(nib << 4);
            }
#pragma unroll
            for (int i = 0; i < 9; ++i) S[k * 9 + i] = out[i];
#pragma unroll
            for (int i = 0; i < 4; ++i) S[72 + k * 4 + i] = sgn_out[i];
        }
    } else {  // T_IQ3_XXS
        // aux plane: 64 rows x 8 group words (256 B per group).
        if (tid < 64) {
            for (int g = 0; g < 8; ++g) {
                const uint8_t* a = sh + tid * SB + 66 + 4 * g;
                uint8_t* d = tile + 128 + g * GB + tid * 4;
                d[0] = a[0]; d[1] = a[1]; d[2] = a[2]; d[3] = a[3];
            }
        }
        // grid plane: per group 8 subgroups x 64 rows = 512 B.
        for (int t = tid; t < 8 * 8 * 64; t += 256) {
            const int r = t & 63;
            const int h = (t >> 6) & 7;
            const int g = t >> 9;
            const uint8_t* qs = sh + r * SB + 2 + 8 * g;
            tile[128 + g * GB + 256 + h * 64 + r] = qs[h];
        }
    }
}

template <int TYPE>
inline void repack(const uint8_t* src, uint8_t* dst, int64_t K, int64_t N, uint64_t rb,
                   cudaStream_t stream = 0) {
    const int64_t nb = K >> 8;
    const int64_t rt = (N + 63) / 64;
    const int blocks = int(rt * nb);
    repack_kernel<TYPE><<<blocks, 256, 0, stream>>>(src, dst, K, N, rb);
}
inline void repack_any(uint32_t type, const uint8_t* src, uint8_t* dst, int64_t K, int64_t N,
                       uint64_t rb, cudaStream_t stream = 0) {
    if (type == T_IQ3_S) repack<T_IQ3_S>(src, dst, K, N, rb, stream);
    else if (type == T_IQ3_XXS) repack<T_IQ3_XXS>(src, dst, K, N, rb, stream);
}

// ---------------------------------------------------------------------------
// Prep kernel: grid = (nb, ngroups), block = 64 threads (one 4-K subgroup per
// thread). masks[g*16 + b] = 64-bit union active subgroup mask;
// cmasks[(g*16+b)*64 + e] bit (4*j+m) = member m nonzero at K col 4e+j.
// ---------------------------------------------------------------------------
template <int C>
__global__ void __launch_bounds__(64) prep_kernel(
    MoeArg m, const float* __restrict__ x, uint64_t* __restrict__ masks,
    uint16_t* __restrict__ cmasks) {
    const int b = blockIdx.x;
    const int g = blockIdx.y;
    const int nb = int(m.K >> 8);
    if (g >= m.ngroups || b >= nb) return;
    const int e = threadIdx.x;  // 0..63 subgroup
    const int off = m.off[g];
    const float* X[C];
#pragma unroll
    for (int mm = 0; mm < C; ++mm) X[mm] = x + size_t(m.dst[off + mm]) * size_t(m.K);
    const int kbase = b * 256 + e * 4;
    uint16_t cm = 0;
    bool any = false;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int mm = 0; mm < C; ++mm) {
            if (X[mm][kbase + j] != 0.0f) {
                cm |= uint16_t(1u << (4 * j + mm));
                any = true;
            }
        }
    }
    cmasks[(size_t(g) * 16 + b) * 64 + e] = cm;
    const uint32_t bm = __ballot_sync(0xffffffffu, any);
    __shared__ uint32_t sh[2];
    if ((e & 31) == 0) sh[e >> 5] = bm;
    __syncthreads();
    if (e == 0) masks[size_t(g) * 16 + b] = uint64_t(sh[0]) | (uint64_t(sh[1]) << 32);
}

// ---------------------------------------------------------------------------
// Down kernel: grid = (N/64 tiles, ngroups), block = 256 threads (8 warps).
// Warp w handles K-quarter q = w>>1 (blocks b = q, q+4, ...) for rows
// (w&1)*32 + lane of one 64-row tile: 4x parallelism per row over the 128-
// thread design so low-ngroups M=1/M=2 batches still fill the SMs. Partial
// row accumulators are reduced in fixed quarter order (0,1,2,3) in shared
// memory before the weighted write.
// ---------------------------------------------------------------------------
template <int TYPE, int C>
__global__ void __launch_bounds__(256, 1) down_kernel(
    MoeArg m, const float* __restrict__ x, float* __restrict__ y,
    const uint64_t* __restrict__ masks, const uint16_t* __restrict__ cmasks) {
    constexpr int TB = TileInfo<TYPE>::kTileB;
    constexpr int GB = TileInfo<TYPE>::kGrpB;
    const int g = blockIdx.y;
    const int tile_id = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int q = warp >> 1;         // K-block quarter 0..3
    const int r_local = (warp & 1) * 32 + lane;
    const int row = tile_id * 64 + r_local;
    const int nb = int(m.K >> 8);
    const int off = m.off[g];
    const int16_t* dsts = m.dst + off;
    const float* ws = m.wmem + off;
    const float* X[C];
#pragma unroll
    for (int mm = 0; mm < C; ++mm) X[mm] = x + size_t(dsts[mm]) * size_t(m.K);
    float acc[C];
#pragma unroll
    for (int mm = 0; mm < C; ++mm) acc[mm] = 0.f;
    const uint8_t* T = m.ptr[g];
    const uint64_t* gm = masks + size_t(g) * 16;
    const uint16_t* gc = cmasks + size_t(g) * 16 * 64;
    for (int b = q; b < nb; b += 4) {
        const uint64_t sm = gm[b];
        if (!sm) continue;
        const uint8_t* tile = T + (size_t(tile_id) * size_t(nb) + b) * TB;
        const uint16_t d_r_bits = *reinterpret_cast<const uint16_t*>(tile + 2 * r_local);
        const float d_r = __half2float(__ushort_as_half(d_r_bits));
        const uint8_t* gbase = tile + 128;
        for (int g8 = 0; g8 < 8; ++g8) {
            if (((sm >> (8 * g8)) & 0xFFu) == 0) continue;
            const uint8_t* G = gbase + g8 * GB;
            uint32_t aux = 0;
            float scale;
            if constexpr (TYPE == T_IQ3_S) {
                const uint8_t sc = G[r_local >> 1];
                const uint32_t sel = (r_local & 1) ? (sc >> 4) : (sc & 0xF);
                scale = d_r * float(1 + 2 * sel);
            } else {
                aux = *reinterpret_cast<const uint32_t*>(G + 4 * r_local);
                const uint32_t sel = aux >> 28;
                scale = d_r * (0.5f + float(sel)) * 0.5f;
            }
            float dotg[C];
#pragma unroll
            for (int mm = 0; mm < C; ++mm) dotg[mm] = 0.f;
            for (int h = 0; h < 8; ++h) {
                const int e = 8 * g8 + h;
                if (!((sm >> e) & 1u)) continue;
                uint32_t w4;
                if constexpr (TYPE == T_IQ3_S) {
                    const uint8_t* S = G + 32 + 104 * h;
                    const int bit = 9 * r_local;
                    const int bo = bit >> 3;
                    const int shb = bit & 7;
                    const uint32_t u = uint32_t(S[bo]) | (uint32_t(S[bo + 1]) << 8);
                    const int gi = int((u >> shb) & 0x1FFu);
                    const uint32_t g4 = __ldg(&cu::d_iq3s_grid[gi]);
                    const uint8_t sb = S[72 + (r_local >> 1)];
                    const uint32_t nib = (r_local & 1) ? (sb >> 4) : (sb & 0xF);
                    w4 = apply_signs4(g4, expand_signs4(nib));
                } else {
                    const uint8_t gi = G[256 + h * 64 + r_local];
                    const uint32_t g4 = __ldg(&cu::d_iq3xxs_grid[gi]);
                    const uint32_t code = (aux >> (7 * (h >> 1))) & 127u;
                    const uint32_t signs = __ldg(&cu::d_ksigns_iq2xs[code]);
                    const uint32_t nib = (h & 1) ? ((signs >> 4) & 0xF) : (signs & 0xF);
                    w4 = apply_signs4(g4, expand_signs4(nib));
                }
                const uint16_t cm = gc[b * 64 + e];
                const int kbase = b * 256 + g8 * 32 + h * 4;
                // Iterate only active columns (cm has one nibble per column).
                uint32_t nz;
                if constexpr (C == 1)
                    nz = uint32_t(cm) & 0x1111u;
                else
                    nz = (uint32_t(cm) | (uint32_t(cm) >> 1) | (uint32_t(cm) >> 2) |
                          (uint32_t(cm) >> 3)) & 0x1111u;
                while (nz) {
                    const int j = (__ffs(int(nz)) - 1) >> 2;
                    nz &= nz - 1;
                    const float wv = float(int8_t((w4 >> (8 * j)) & 0xFFu));
                    if constexpr (C == 1) {
                        dotg[0] = fmaf(wv, X[0][kbase + j], dotg[0]);
                    } else {
                        const uint32_t bits = (uint32_t(cm) >> (4 * j)) & 0xFu;
#pragma unroll
                        for (int mm = 0; mm < C; ++mm) {
                            if (bits & (1u << mm))
                                dotg[mm] = fmaf(wv, X[mm][kbase + j], dotg[mm]);
                        }
                    }
                }
            }
#pragma unroll
            for (int mm = 0; mm < C; ++mm) acc[mm] = fmaf(scale, dotg[mm], acc[mm]);
        }
    }
    __shared__ float red[C][4][64];
#pragma unroll
    for (int mm = 0; mm < C; ++mm) red[mm][q][r_local] = acc[mm];
    __syncthreads();
    if (q == 0 && row < m.N) {
        const int target_row = r_local;
#pragma unroll
        for (int mm = 0; mm < C; ++mm) {
            const float s01 = red[mm][0][target_row] + red[mm][1][target_row];
            const float s23 = red[mm][2][target_row] + red[mm][3][target_row];
            const float sum = s01 + s23;
            y[size_t(dsts[mm]) * size_t(m.N) + row] = ws[mm] * sum;
        }
    }
}

template <int TYPE, int C>
inline void launch_split(const MoeArg& m, const float* x, float* y, uint64_t* masks,
                         uint16_t* cmasks, cudaStream_t stream) {
    if (m.ngroups <= 0) return;
    const int nb = int(m.K >> 8);
    dim3 pg(nb, m.ngroups);
    prep_kernel<C><<<pg, 64, 0, stream>>>(m, x, masks, cmasks);
    const int tiles = int(m.N / 64);
    dim3 grid(tiles, m.ngroups);
    down_kernel<TYPE, C><<<grid, 256, 0, stream>>>(m, x, y, masks, cmasks);
}

template <int TYPE>
inline void dispatch_split_C(const MoeArg& m, const float* x, float* y, uint64_t* masks,
                             uint16_t* cmasks, int cnt_lo, int cnt_hi, cudaStream_t stream) {
    if (m.ngroups <= 0) return;
    // All groups in a split produced by split_moe_arg have cnt in [lo, hi];
    // split further so each kernel has a compile-time C.
    for (int c = cnt_lo; c <= cnt_hi; ++c) {
        MoeArg sub{};
        sub.K = m.K; sub.N = m.N; sub.rb = m.rb; sub.ngroups = 0;
        int mem = 0;
        for (int g = 0; g < m.ngroups; ++g) {
            if (m.cnt[g] != c) continue;
            const int d = sub.ngroups++;
            sub.ptr[d] = m.ptr[g];
            sub.off[d] = mem;
            sub.cnt[d] = c;
            for (int i = 0; i < c; ++i) {
                sub.tok[mem] = m.tok[m.off[g] + i];
                sub.dst[mem] = m.dst[m.off[g] + i];
                sub.wmem[mem] = m.wmem[m.off[g] + i];
                ++mem;
            }
        }
        if (sub.ngroups <= 0) continue;
        if (c == 1) launch_split<TYPE, 1>(sub, x, y, masks, cmasks, stream);
        else if (c == 2) launch_split<TYPE, 2>(sub, x, y, masks, cmasks, stream);
        else if (c == 3) launch_split<TYPE, 3>(sub, x, y, masks, cmasks, stream);
        else if (c == 4) launch_split<TYPE, 4>(sub, x, y, masks, cmasks, stream);
    }
}

inline void moe_down_hits(uint32_t down_type, const MoeArg& md, const float* x, float* y,
                          uint64_t* masks, uint16_t* cmasks, cudaStream_t stream) {
    if (down_type == T_IQ3_S)
        dispatch_split_C<T_IQ3_S>(md, x, y, masks, cmasks, 1, 4, stream);
    else if (down_type == T_IQ3_XXS)
        dispatch_split_C<T_IQ3_XXS>(md, x, y, masks, cmasks, 1, 4, stream);
}

}  // namespace ct
