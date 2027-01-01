#pragma once
// Q4_K output-head on the 0-byte Q4T 4-row field-major layout + q8_1 dp4a.
// One warp per 4-row tile (block 256 = 8 warps = 32 rows), single-pass
// streaming with 5 weight loads per 4-row chunk; deterministic per-(token,row)
// accumulation independent of TT.
#include "m5/m5_fast_kernels.cuh"
#include "m5/m5_fast_q4t.cuh"

#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>

namespace m5 {
namespace fast {
namespace q81 {

template <int TT, bool LOGITS>
__global__ void __launch_bounds__(256) head_q4t_kernel(
    const uint8_t* __restrict__ T, int64_t K, int64_t N,
    const uint8_t* __restrict__ qx, const float4* __restrict__ dsx,
    unsigned long long* __restrict__ keys, float* __restrict__ y) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t tile_idx = int64_t(blockIdx.x) * 8 + warp;
    const int64_t row0 = tile_idx * 4;
    const int nb = int(K >> 8);
    float bestv[TT];
    int64_t besti[TT];
    if constexpr (!LOGITS) {
#pragma unroll
        for (int t = 0; t < TT; ++t) { bestv[t] = -INFINITY; besti[t] = -1; }
    }
    if (row0 < N) {
        const uint8_t* tile = T + size_t(tile_idx) * size_t(nb) * (4 * Q4T<T_Q4_K>::kRC);
        float acc[TT][4];
#pragma unroll
        for (int t = 0; t < TT; ++t)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[t][r] = 0.f;
        const int sb = lane >> 2;
        for (int c = 0; c < nb; ++c) {
            Q4TReg R;
            q4t_load<T_Q4_K>(tile, c, nb, lane, R);
            uint4 qv[TT];
            float4 dv[TT];
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                qv[t] = *reinterpret_cast<const uint4*>(
                    qx + int64_t(t) * 2 * K + int64_t(c) * 512 + lane * 16);
                dv[t] = dsx[int64_t(t) * (K >> 5) + int64_t(c) * 8 + sb];
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                uint32_t w0, w1;
                float s0, s1;
                q4t_decode_row<T_Q4_K, false>(R, r, lane, false, false, w0, w1, s0, s1);
#pragma unroll
                for (int t = 0; t < TT; ++t)
                    q82_acc<T_Q4_K>(acc[t][r], w0, w1, s0, s1, qv[t], dv[t]);
            }
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (row0 + r >= N) continue;
                float a = acc[t][r];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1)
                    a += __shfl_xor_sync(0xffffffffu, a, o);
                if (lane == 0) {
                    if constexpr (LOGITS) {
                        y[int64_t(t) * N + row0 + r] = a;
                    } else {
                        if (a > bestv[t] ||
                            (a == bestv[t] && (besti[t] < 0 || row0 + r < besti[t]))) {
                            bestv[t] = a;
                            besti[t] = row0 + r;
                        }
                    }
                }
            }
        }
    }
    if constexpr (!LOGITS) {
        __shared__ float sv[8][TT];
        __shared__ int64_t si[8][TT];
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
}

template <int TT>
inline void launch_head_q4t_argmax(const uint8_t* T, int64_t K, int64_t N,
                                   const uint8_t* qx, const float4* dsx,
                                   int32_t* d_argmax, cudaStream_t stream) {
    const int tiles = int(N >> 2);
    const int blocks = (tiles + 7) / 8;
    unsigned long long* keys =
        fast::head_keys_buf(size_t(TT) * size_t(blocks) * sizeof(unsigned long long));
    head_q4t_kernel<TT, false><<<blocks, 256, 0, stream>>>(T, K, N, qx, dsx, keys, nullptr);
    fast_head_merge_kernel<<<TT, 256, 0, stream>>>(keys, blocks, TT, d_argmax);
}

inline void head_argmax_q4t(const uint8_t* T, int64_t K, int64_t N, const float* x, int M,
                            uint8_t* qbuf, float4* dsbuf, int32_t* d_argmax,
                            cudaStream_t stream = 0) {
    if ((K & 255) != 0) throw std::runtime_error("head_argmax_q4t: K % 256 != 0");
    if (M <= 0 || M > 8) throw std::runtime_error("head_argmax_q4t: M 1..8");
    const int rows = (M <= 4) ? M : 8;
    quantize_q8_2(x, rows, K, qbuf, dsbuf, false, stream);
    if (M == 1) launch_head_q4t_argmax<1>(T, K, N, qbuf, dsbuf, d_argmax, stream);
    else if (M == 2) launch_head_q4t_argmax<2>(T, K, N, qbuf, dsbuf, d_argmax, stream);
    else if (M == 3) launch_head_q4t_argmax<3>(T, K, N, qbuf, dsbuf, d_argmax, stream);
    else if (M == 4) launch_head_q4t_argmax<4>(T, K, N, qbuf, dsbuf, d_argmax, stream);
    else {
        launch_head_q4t_argmax<4>(T, K, N, qbuf, dsbuf, d_argmax, stream);
        launch_head_q4t_argmax<4>(T, K, N, qbuf + size_t(4) * size_t(2 * K),
                                  dsbuf + size_t(4) * size_t(K >> 5), d_argmax + 4, stream);
    }
}

template <int TT>
inline void launch_head_q4t_logits(const uint8_t* T, int64_t K, int64_t N,
                                   const uint8_t* qx, const float4* dsx, float* y,
                                   cudaStream_t stream) {
    const int tiles = int(N >> 2);
    const int blocks = (tiles + 7) / 8;
    head_q4t_kernel<TT, true><<<blocks, 256, 0, stream>>>(T, K, N, qx, dsx, nullptr, y);
}

inline void q4k_soa_logits_q4t(const uint8_t* T, int64_t K, int64_t N, const float* x,
                               int M, float* y, uint8_t* qbuf, float4* dsbuf,
                               cudaStream_t stream = 0) {
    if ((K & 255) != 0) throw std::runtime_error("q4k_logits_q4t: K % 256 != 0");
    if (M <= 0 || M > 8) throw std::runtime_error("q4k_logits_q4t: M 1..8");
    const int rows = (M <= 4) ? M : 8;
    quantize_q8_2(x, rows, K, qbuf, dsbuf, false, stream);
    if (M == 1) launch_head_q4t_logits<1>(T, K, N, qbuf, dsbuf, y, stream);
    else if (M == 2) launch_head_q4t_logits<2>(T, K, N, qbuf, dsbuf, y, stream);
    else if (M == 3) launch_head_q4t_logits<3>(T, K, N, qbuf, dsbuf, y, stream);
    else if (M == 4) launch_head_q4t_logits<4>(T, K, N, qbuf, dsbuf, y, stream);
    else {
        launch_head_q4t_logits<4>(T, K, N, qbuf, dsbuf, y, stream);
        launch_head_q4t_logits<4>(T, K, N, qbuf + size_t(4) * size_t(2 * K),
                                  dsbuf + size_t(4) * size_t(K >> 5), y + size_t(4) * size_t(N),
                                  stream);
    }
}

}  // namespace q81
}  // namespace fast
}  // namespace m5
