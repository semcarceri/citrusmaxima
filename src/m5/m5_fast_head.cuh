// Q4_K output-head 64-row x 256-K SoA tile layout (0-byte overhead: 9216 B =
// 64 rows x 144 B) + coalesced 4B/lane decode, precomputed sx table (H2), and
// 2-chunk software prefetch pipeline (H3). Bit-identical arithmetic/order to
// fast_head_argmax_kernel / ffma_rows_loop<T_Q4_K> (same lane->weight map,
// same dot order, same even/odd chunk parity accumulation).
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace m5 { namespace fast {

constexpr int kHeadTileRows = 64;
constexpr int kHeadTileBytes = 64 * 144;  // 9216
constexpr int kHeadOffD2 = 0;             // 64 * 4  = 256 B
constexpr int kHeadOffSc = 256;           // 64 * 12 = 768 B
constexpr int kHeadOffQs = 1024;          // 64 * 128 = 8192 B

__global__ void __launch_bounds__(256) head_soa_repack_kernel(
    const uint8_t* __restrict__ src, int64_t K, int64_t N, uint64_t src_rb,
    uint8_t* __restrict__ dst) {
    const int64_t row_tile = blockIdx.x;
    const int64_t c = blockIdx.y;
    const int64_t nb = K >> 8;
    const int64_t row0 = row_tile * kHeadTileRows;
    uint8_t* tile = dst + (row_tile * nb + c) * kHeadTileBytes;
    const int tid = threadIdx.x;
    // d2 (64 words) + scales (64*3 words) planes.
    for (int i = tid; i < kHeadTileRows; i += 256) {
        const int64_t row = row0 + i;
        if (row < N) {
            const uint8_t* blk = src + uint64_t(row) * src_rb + uint64_t(c) * 144;
            const uint32_t d2 = *reinterpret_cast<const uint32_t*>(blk);
            *reinterpret_cast<uint32_t*>(tile + kHeadOffD2 + i * 4) = d2;
            const uint32_t* sc = reinterpret_cast<const uint32_t*>(blk + 4);
            uint32_t* dsc = reinterpret_cast<uint32_t*>(tile + kHeadOffSc + i * 12);
            dsc[0] = sc[0];
            dsc[1] = sc[1];
            dsc[2] = sc[2];
        } else {
            *reinterpret_cast<uint32_t*>(tile + kHeadOffD2 + i * 4) = 0;
            uint32_t* dsc = reinterpret_cast<uint32_t*>(tile + kHeadOffSc + i * 12);
            dsc[0] = dsc[1] = dsc[2] = 0;
        }
    }
    // qs plane: 64 rows x 32 words (4 B = 8 nibbles per lane).
    for (int idx = tid; idx < kHeadTileRows * 32; idx += 256) {
        const int r = idx >> 5;
        const int lane = idx & 31;
        const int64_t row = row0 + r;
        uint32_t out = 0;
        if (row < N) {
            const uint8_t* blk = src + uint64_t(row) * src_rb + uint64_t(c) * 144;
            const uint8_t* q = blk + 16;
            auto nib = [&](int w) -> uint32_t {
                const int g = w >> 5;
                const int t = (w >> 3) & 3;
                const int j = w & 7;
                const int ob = (g >> 1) * 32 + t * 8 + j;
                return (g & 1) ? uint32_t((q[ob] >> 4) & 0xF) : uint32_t(q[ob] & 0xF);
            };
            const int w0 = lane * 8;
            out = nib(w0 + 0) | (nib(w0 + 4) << 4) |
                  (nib(w0 + 1) << 8) | (nib(w0 + 5) << 12) |
                  (nib(w0 + 2) << 16) | (nib(w0 + 6) << 20) |
                  (nib(w0 + 3) << 24) | (nib(w0 + 7) << 28);
        }
        *reinterpret_cast<uint32_t*>(tile + kHeadOffQs + r * 128 + lane * 4) = out;
    }
}

inline void head_soa_repack(const uint8_t* src, int64_t K, int64_t N, uint64_t src_rb,
                            uint8_t* dst, cudaStream_t stream = 0) {
    if ((K & 255) != 0) throw std::runtime_error("head_soa_repack: K%256 != 0");
    const int64_t nb = K >> 8;
    const int64_t rt = (N + kHeadTileRows - 1) / kHeadTileRows;
    dim3 grid;
    grid.x = unsigned(rt);
    grid.y = unsigned(nb);
    head_soa_repack_kernel<<<grid, 256, 0, stream>>>(src, K, N, src_rb, dst);
}

// Precomputed per-(token, chunk, lane) x-sum table (H2): exact same expression
// as ffma_rows_loop's Q4_K sx.
__global__ void __launch_bounds__(256) head_sx_kernel(
    const float* __restrict__ x, int64_t K, int nb, int M, float* __restrict__ sx) {
    const int total = M * nb * 32;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < total; i += gridDim.x * 256) {
        const int lane = i & 31;
        const int ci = (i >> 5) % nb;
        const int t = (i >> 5) / nb;
        const float* xp = x + int64_t(t) * K + int64_t(ci) * 256 + lane * 8;
        const float4 xa = *reinterpret_cast<const float4*>(xp);
        const float4 xb = *reinterpret_cast<const float4*>(xp + 4);
        sx[i] = ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
    }
}
inline void head_sx_fill(const float* x, int64_t K, int nchunks, int M, float* sx,
                         cudaStream_t stream = 0) {
    const int total = M * nchunks * 32;
    const int blocks = (total + 255) / 256;
    head_sx_kernel<<<blocks, 256, 0, stream>>>(x, K, nchunks, M, sx);
}

__device__ __forceinline__ void head_soa_decode(uint32_t qword, uint32_t d2,
                                                const uint8_t* __restrict__ sc, int lane,
                                                float v[8], float& s0, float& s1) {
    const float d = __half2float(__ushort_as_half(uint16_t(d2 & 0xFFFFu)));
    const float dmin = __half2float(__ushort_as_half(uint16_t(d2 >> 16)));
    const int sb = lane >> 2;
    const uint32_t mhi = uint32_t(-int32_t(sb >= 4));
    const uint32_t ba = sc[sb & 3];
    const uint32_t bb = sc[sb + 4];
    const uint32_t bc = sc[sb];
    const uint32_t d_lo = ba & 63u, d_hi = (bb & 0xFu) | ((ba >> 6) << 4);
    const uint32_t m_lo = bb & 63u, m_hi = (bb >> 4) | ((bc >> 6) << 4);
    const uint32_t d_scale = (d_lo & ~mhi) | (d_hi & mhi);
    const uint32_t m_ = (m_lo & ~mhi) | (m_hi & mhi);
    s0 = d * float(d_scale);
    s1 = dmin * float(m_);
    const uint32_t lo = qword & 0x0F0F0F0Fu;
    const uint32_t hi = (qword >> 4) & 0x0F0F0F0Fu;
    n4x4_to_f4(lo, v);
    n4x4_to_f4(hi, v + 4);
}

// Shared per-warp row block decode with 2-chunk prefetch and acc parity.
template <int TT, int R, bool CS>
__device__ __forceinline__ void head_soa_rows_body(
    const uint8_t* __restrict__ T, int64_t K, int64_t N, const float* __restrict__ x,
    const float* __restrict__ sx_tab, int64_t row0, int lane, float (*acc0)[R],
    float (*acc1)[R]) {
    const int64_t nb = K >> 8;
    const int64_t row_tile = row0 >> 6;
    const int r_in0 = int(row0 & 63);
    const uint8_t* tile = T + (row_tile * nb) * kHeadTileBytes;
    bool valid[R];
#pragma unroll
    for (int r = 0; r < R; ++r) valid[r] = (row0 + r) < N;
    uint32_t qcur[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const uint8_t* qp = tile + kHeadOffQs + (r_in0 + r) * 128 + lane * 4;
        qcur[r] = valid[r] ? (CS ? __ldcs(reinterpret_cast<const uint32_t*>(qp))
                                 : __ldg(reinterpret_cast<const uint32_t*>(qp)))
                           : 0u;
    }
    auto step = [&](int64_t c, float (*dst)[R]) {
        const uint8_t* tile_c = tile + c * kHeadTileBytes;
        // Issue next chunk's coalesced weight-word loads first.
        uint32_t qnext[R];
        if (c + 1 < nb) {
            const uint8_t* tile_n = tile_c + kHeadTileBytes;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* qp = tile_n + kHeadOffQs + (r_in0 + r) * 128 + lane * 4;
                qnext[r] = valid[r] ? (CS ? __ldcs(reinterpret_cast<const uint32_t*>(qp))
                                          : __ldg(reinterpret_cast<const uint32_t*>(qp)))
                                    : 0u;
            }
        }
        float vv[R][8];
        float s0r[R], s1r[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (!valid[r]) continue;
            const uint32_t d2 = *reinterpret_cast<const uint32_t*>(
                tile_c + kHeadOffD2 + (r_in0 + r) * 4);
            const uint8_t* sc = tile_c + kHeadOffSc + (r_in0 + r) * 12;
            head_soa_decode(qcur[r], d2, sc, lane, vv[r], s0r[r], s1r[r]);
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const float4* xp = reinterpret_cast<const float4*>(
                                   x + int64_t(t) * K + int64_t(c) * 256) +
                               lane * 2;
            const float4 xa = xp[0];
            const float4 xb = xp[1];
            const float sxv = sx_tab
                                  ? sx_tab[(size_t(t) * size_t(nb) + size_t(c)) * 32 +
                                           size_t(lane)]
                                  : (((xa.x + xa.y) + (xa.z + xa.w)) +
                                     ((xb.x + xb.y) + (xb.z + xb.w)));
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (!valid[r]) continue;
                const float dot = ffma_dot8<T_Q4_K>(vv[r], xa, xb);
                dst[t][r] += fmaf(s0r[r], dot, -s1r[r] * sxv);
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) qcur[r] = qnext[r];
    };
    int64_t c = 0;
    for (; c + 1 < nb; c += 2) {
        step(c, acc0);
        step(c + 1, acc1);
    }
    if (c < nb) step(c, acc0);
}

template <int TT, int R, bool CS = false>
__global__ void __launch_bounds__(256) fast_head_argmax_soa_kernel(
    const uint8_t* __restrict__ T, int64_t K, int64_t N, const float* __restrict__ x,
    const float* __restrict__ sx_tab, unsigned long long* __restrict__ keys) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row0 = (int64_t(blockIdx.x) * 8 + warp) * R;
    float bestv[TT];
    int64_t besti[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) { bestv[t] = -INFINITY; besti[t] = -1; }
    __shared__ float sv[8][8];
    __shared__ int64_t si[8][8];
    if (row0 < N) {
        float acc0[TT][R], acc1[TT][R];
#pragma unroll
        for (int t = 0; t < TT; ++t)
#pragma unroll
            for (int r = 0; r < R; ++r) { acc0[t][r] = 0.f; acc1[t][r] = 0.f; }
        head_soa_rows_body<TT, R, CS>(T, K, N, x, sx_tab, row0, lane, acc0, acc1);
#pragma unroll
        for (int t = 0; t < TT; ++t) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (row0 + r >= N) continue;
                float a = acc0[t][r] + acc1[t][r];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    a += __shfl_xor_sync(0xffffffffu, a, off);
                if (lane == 0) {
                    if (a > bestv[t] ||
                        (a == bestv[t] && (besti[t] < 0 || row0 + r < besti[t]))) {
                        bestv[t] = a;
                        besti[t] = row0 + r;
                    }
                }
            }
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            sv[warp][t] = bestv[t];
            si[warp][t] = besti[t];
        }
    }
    __syncthreads();
    if (threadIdx.x < TT) {
        const int t = threadIdx.x;
        float bv = -INFINITY;
        int64_t bi = -1;
        for (int w = 0; w < 8; ++w) {
            const float v = sv[w][t];
            const int64_t idx = si[w][t];
            if (idx >= 0 && (v > bv || (v == bv && (bi < 0 || idx < bi)))) {
                bv = v;
                bi = idx;
            }
        }
        keys[int64_t(t) * gridDim.x + blockIdx.x] = argmax_key(bv, bi);
    }
}

// Full-logits SoA GEMV (used by --logits-out, stochastic sampling all_logits,
// NLL scoring). Same arithmetic/order as the head argmax kernel.
template <int TT, int R, bool CS = false>
__global__ void __launch_bounds__(256) q4k_soa_logits_kernel(
    const uint8_t* __restrict__ T, int64_t K, int64_t N, const float* __restrict__ x,
    const float* __restrict__ sx_tab, float* __restrict__ y) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row0 = (int64_t(blockIdx.x) * 8 + warp) * R;
    if (row0 >= N) return;
    float acc0[TT][R], acc1[TT][R];
#pragma unroll
    for (int t = 0; t < TT; ++t)
#pragma unroll
        for (int r = 0; r < R; ++r) { acc0[t][r] = 0.f; acc1[t][r] = 0.f; }
    head_soa_rows_body<TT, R, CS>(T, K, N, x, sx_tab, row0, lane, acc0, acc1);
#pragma unroll
    for (int t = 0; t < TT; ++t) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r >= N) continue;
            float a = acc0[t][r] + acc1[t][r];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                a += __shfl_xor_sync(0xffffffffu, a, off);
            if (lane == 0) y[int64_t(t) * N + row0 + r] = a;
        }
    }
}

inline float* head_soa_sx_buf(size_t floats) {
    static float* p = nullptr;
    static size_t cap = 0;
    if (floats > cap) {
        if (p) cudaFree(p);
        const size_t want = floats < 4096 ? 4096 : floats;
        if (cudaMalloc(&p, want * sizeof(float)) != cudaSuccess) {
            p = nullptr;
            cap = 0;
            throw std::runtime_error("head_soa sx alloc failed");
        }
        cap = want;
    }
    return p;
}

// SoA head argmax (M = 1..8).
inline void head_argmax_soa(const uint8_t* T, int64_t K, int64_t N, const float* x,
                            int M, int32_t* d_argmax, cudaStream_t stream = 0) {
    if ((K & 255) != 0) throw std::runtime_error("head_argmax_soa: K%256 != 0");
    if (M <= 0 || M > 8) throw std::runtime_error("head_argmax_soa: M 1..8");
    const int nb = int(K >> 8);
    float* sx = head_soa_sx_buf(size_t(M) * size_t(nb) * 32);
    head_sx_fill(x, K, nb, M, sx, stream);
    const int R = (M >= 2 && M <= 4) ? 2 : 1;
    const int blocks = int((N + int64_t(8 * R) - 1) / int64_t(8 * R));
    unsigned long long* keys = head_keys_buf(size_t(M) * size_t(blocks) * sizeof(unsigned long long));
    if (M == 1)
        fast_head_argmax_soa_kernel<1, 1><<<blocks, 256, 0, stream>>>(T, K, N, x, sx, keys);
    else if (M == 2)
        fast_head_argmax_soa_kernel<2, 2><<<blocks, 256, 0, stream>>>(T, K, N, x, sx, keys);
    else if (M == 3)
        fast_head_argmax_soa_kernel<3, 2, true><<<blocks, 256, 0, stream>>>(T, K, N, x, sx, keys);
    else if (M == 4)
        fast_head_argmax_soa_kernel<4, 2, true><<<blocks, 256, 0, stream>>>(T, K, N, x, sx, keys);
    else
        fast_head_argmax_soa_kernel<8, 1><<<blocks, 256, 0, stream>>>(T, K, N, x, sx, keys);
    fast_head_merge_kernel<<<M, 256, 0, stream>>>(keys, blocks, M, d_argmax);
}

// SoA full-logits GEMV for M rows (1..8).
inline void q4k_soa_logits(const uint8_t* T, int64_t K, int64_t N, const float* x,
                           int M, float* y, cudaStream_t stream = 0) {
    if ((K & 255) != 0) throw std::runtime_error("q4k_soa_logits: K%256 != 0");
    if (M <= 0 || M > 8) throw std::runtime_error("q4k_soa_logits: M 1..8");
    const int nb = int(K >> 8);
    float* sx = head_soa_sx_buf(size_t(M) * size_t(nb) * 32);
    head_sx_fill(x, K, nb, M, sx, stream);
    const int R = (M >= 2 && M <= 4) ? 2 : 1;
    const int blocks = int((N + int64_t(8 * R) - 1) / int64_t(8 * R));
    if (M == 1) q4k_soa_logits_kernel<1, 1><<<blocks, 256, 0, stream>>>(T, K, N, x, sx, y);
    else if (M == 2) q4k_soa_logits_kernel<2, 2><<<blocks, 256, 0, stream>>>(T, K, N, x, sx, y);
    else if (M == 3) q4k_soa_logits_kernel<3, 2, true><<<blocks, 256, 0, stream>>>(T, K, N, x, sx, y);
    else if (M == 4) q4k_soa_logits_kernel<4, 2, true><<<blocks, 256, 0, stream>>>(T, K, N, x, sx, y);
    else q4k_soa_logits_kernel<8, 1><<<blocks, 256, 0, stream>>>(T, K, N, x, sx, y);
}

} }  // namespace m5::fast
