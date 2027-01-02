#pragma once
// M2B fast IQ4_XS lm_head: 64-row x 256-K SoA tile repack (8,704 B/tile, zero
// padding) + q8_1 dp4a GEMV with fused logit scale / softcap.
//
// SoA tile layout for one 64-row x 256-element chunk (26 chunks for K=6656):
//   [0..255]     d2 plane: 64 x u32 {fp16 d, u16 sh}
//   [256..511]   sl plane: 64 x u32 (4 scale-low bytes)
//   [512..8703]  qs plane: 64 rows x 128 packed nibble bytes (row-major)
// Decoded weights match mg_s8_quant IQ4_XS exactly: A = d*(ls-32),
// W_j = A * kvalues_iq4nl[nibble_j], B = 0.
#pragma once
#include "mg/mg_fast_decode.cuh"
#include "mg/mg_quant.cuh"

#include <cuda_runtime.h>
#include <cstdint>
#include <math_constants.h>

namespace mg {
namespace hd {

constexpr int kTileRows = 64;
constexpr int kTileBytes = kTileRows * 136;  // 8704
constexpr int kOffD2 = 0;
constexpr int kOffSl = 256;
constexpr int kOffQs = 512;

// Repack raw IQ4_XS rows [0, N) into 64-row SoA tiles (K multiple of 256).
__global__ void __launch_bounds__(256) head_soa_repack_iq4xs_kernel(
    const uint8_t* __restrict__ src, uint64_t src_rb, int64_t N, int64_t nb,
    uint8_t* __restrict__ dst) {
    const int64_t rt = int64_t(blockIdx.x);
    const int64_t c = int64_t(blockIdx.y);
    const int64_t row0 = rt * kTileRows;
    uint8_t* tile = dst + (rt * nb + c) * kTileBytes;
    const int tid = int(threadIdx.x);
    // d2 + sl planes: 64 rows each (4 bytes each).
    for (int i = tid; i < kTileRows; i += 256) {
        const int64_t row = row0 + i;
        uint32_t d2 = 0, sl = 0;
        if (row < N) {
            const uint8_t* blk = src + uint64_t(row) * src_rb + uint64_t(c) * 136;
            d2 = *reinterpret_cast<const uint32_t*>(blk);
            sl = *reinterpret_cast<const uint32_t*>(blk + 4);
        }
        *reinterpret_cast<uint32_t*>(tile + kOffD2 + i * 4) = d2;
        *reinterpret_cast<uint32_t*>(tile + kOffSl + i * 4) = sl;
    }
    // qs plane: 64 rows x 16 u64 chunks = 1024 chunks.
    for (int idx = tid; idx < kTileRows * 16; idx += 256) {
        const int r = idx >> 4;
        const int q = idx & 15;
        const int64_t row = row0 + r;
        uint64_t v = 0;
        if (row < N) {
            const uint8_t* blk = src + uint64_t(row) * src_rb + uint64_t(c) * 136;
            v = *reinterpret_cast<const uint64_t*>(blk + 8 + q * 8);
        }
        *reinterpret_cast<uint64_t*>(tile + kOffQs + r * 128 + q * 8) = v;
    }
}

inline void launch_head_soa_repack(const uint8_t* src, uint64_t src_rb, int64_t N, int64_t K,
                                   uint8_t* dst, cudaStream_t stream) {
    const int64_t nb = K >> 8;
    const int64_t rt = (N + kTileRows - 1) / kTileRows;
    dim3 grid;
    grid.x = unsigned(rt);
    grid.y = unsigned(nb);
    grid.z = 1;
    head_soa_repack_iq4xs_kernel<<<grid, 256, 0, stream>>>(src, src_rb, N, nb, dst);
}

// Decode one lane's 8 IQ4_XS weights (SoA tile chunk) into signed int8 words.
// Lane mapping: lane l -> k32 group ib=l>>2, slot e=l&3 (half=e>>1, eh=e&1).
__device__ __forceinline__ void soa_decode8(const uint8_t* __restrict__ tile_c, int r_in,
                                            int lane, uint32_t& w0, uint32_t& w1,
                                            float& A) {
    const int ib = lane >> 2;
    const int e = lane & 3;
    const int half = e >> 1;
    const int eh = e & 1;
    const uint32_t d2 = *reinterpret_cast<const uint32_t*>(tile_c + kOffD2 + r_in * 4);
    const uint32_t sl4 = *reinterpret_cast<const uint32_t*>(tile_c + kOffSl + r_in * 4);
    const float d = __half2float(__ushort_as_half(uint16_t(d2 & 0xFFFFu)));
    const uint32_t sh = d2 >> 16;
    const uint32_t slb = (sl4 >> (8 * (ib >> 1))) & 0xFFu;
    const int ls = int((slb >> (4 * (ib & 1))) & 0x0F) | (int((sh >> (2 * ib)) & 3) << 4);
    A = d * float(ls - 32);
    const uint64_t q64 = *reinterpret_cast<const uint64_t*>(tile_c + kOffQs + r_in * 128 +
                                                            ib * 16 + eh * 8);
    const uint32_t shf = half ? 4u : 0u;
    w0 = s8::lut4_iq4((uint32_t(q64) >> shf) & 0x0F0F0F0Fu);
    w1 = s8::lut4_iq4((uint32_t(q64 >> 32) >> shf) & 0x0F0F0F0Fu);
}

// q8_1 dp4a head GEMV over SoA tiles. Writes post-softcap fp32 logits
// [TT][V]. TT in {1, 16}; grid = ceil(N / (8*R)).
template <int TT, int R>
__global__ void __launch_bounds__(256) head_soa_gemv_kernel(
    const uint8_t* __restrict__ T, int64_t N, int64_t K,
    const int8_t* __restrict__ qx, const float* __restrict__ dx, float* __restrict__ logits,
    int64_t logits_stride) {
    const int lane = int(threadIdx.x) & 31;
    const int warp = int(threadIdx.x) >> 5;
    const int64_t row0 = (int64_t(blockIdx.x) * 8 + warp) * R;
    if (row0 >= N) return;
    const int64_t nb = K >> 8;
    const int64_t row_tile = row0 / kTileRows;
    const int r_in0 = int(row0 % kTileRows);
    const uint8_t* tile0 = T + row_tile * nb * kTileBytes;
    float acc[TT][R];
#pragma unroll
    for (int t = 0; t < TT; ++t)
#pragma unroll
        for (int r = 0; r < R; ++r) acc[t][r] = 0.f;
    bool valid[R];
#pragma unroll
    for (int r = 0; r < R; ++r) valid[r] = (row0 + r) < N;
    // 2-chunk software prefetch of the next chunk's qword would need per-row
    // decode split; rely on occupancy + unrolled chunk loop (UNR=2).
    for (int64_t c0 = 0; c0 < nb; c0 += 2) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int64_t c = c0 + u;
            if (c >= nb) break;
            const uint8_t* tc = tile0 + c * kTileBytes;
            uint32_t w0[R], w1[R];
            float A[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (valid[r]) soa_decode8(tc, r_in0 + r, lane, w0[r], w1[r], A[r]);
                else { w0[r] = w1[r] = 0; A[r] = 0.f; }
            }
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const uint2 xv =
                    *reinterpret_cast<const uint2*>(qx + size_t(t) * K + c * 256 + lane * 8);
                const float dxv = dx[size_t(t) * (K >> 5) + c * 8 + (lane >> 2)];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = fd::dp4a_ss(xv.x, w0[r], 0);
                    isum = fd::dp4a_ss(xv.y, w1[r], isum);
                    const float contrib = (A[r] * dxv) * float(isum);
                    acc[t][r] += contrib;
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < TT; ++t) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float a = acc[t][r];
            a = fd::warp_sum_f(a);
            if (lane == 0 && valid[r]) {
                const float z = a * (kLogitScale / kLogitSoftcap);
                logits[size_t(t) * size_t(logits_stride) + size_t(row0 + r)] =
                    kLogitSoftcap * tanhf(z);
            }
        }
    }
}

// Multi-row argmax (post-softcap logits rows).
__global__ void __launch_bounds__(256) argmax_rows_kernel(const float* __restrict__ x, int M,
                                                          int V, int* __restrict__ out_idx,
                                                          float* __restrict__ out_val) {
    __shared__ float sv[8];
    __shared__ int si[8];
    const int m = int(blockIdx.x);
    if (m >= M) return;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* row = x + size_t(m) * size_t(V);
    float best = -CUDART_INF_F;
    int bi = 0;
    for (int i = tid; i < V; i += 256) {
        const float v = row[i];
        if (v > best) {
            best = v;
            bi = i;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > best || (ov == best && oi < bi)) {
            best = ov;
            bi = oi;
        }
    }
    if (lane == 0) {
        sv[warp] = best;
        si[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        float b = (lane < 8) ? sv[lane] : -CUDART_INF_F;
        int idx = (lane < 8) ? si[lane] : 0;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, b, o);
            const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
            if (ov > b || (ov == b && oi < idx)) {
                b = ov;
                idx = oi;
            }
        }
        if (lane == 0) {
            out_idx[m] = idx;
            if (out_val) out_val[m] = b;
        }
    }
}

inline cudaError_t launch_head_m1(const uint8_t* T, int64_t N, int64_t K, const int8_t* qx,
                                  const float* dx, float* logits, cudaStream_t stream) {
    const int blocks = int((N + 15) / 16);
    head_soa_gemv_kernel<1, 2><<<blocks, 256, 0, stream>>>(T, N, K, qx, dx, logits, N);
    return cudaGetLastError();
}
inline cudaError_t launch_head_m16(const uint8_t* T, int64_t N, int64_t K, const int8_t* qx,
                                   const float* dx, float* logits, cudaStream_t stream) {
    const int blocks = int((N + 7) / 8);
    head_soa_gemv_kernel<16, 1><<<blocks, 256, 0, stream>>>(T, N, K, qx, dx, logits, N);
    return cudaGetLastError();
}

}  // namespace hd
}  // namespace mg

// ---------------------------------------------------------------------------
// M2C fast M=2..16 verify head: direct int8 Tensor-Core GEMM over the IQ4_XS
// SoA repack (BM=32 rows x BN=16 tokens x BK=64, 128 threads = 4 warps,
// 4 wm? 2x2, mma.m16n8k32.s32.s8.s8.s32 full-k32 integer dot, exact FP32
// scale A*(dx) applied in the epilogue, then softcap). 2-stage SMEM pipeline
// with raw-load prefetch; HBM-bound (~2.2 ms over 714.4 MB).
// ---------------------------------------------------------------------------
namespace mg {
namespace hd {

constexpr int kHdBm = 32;
constexpr int kHdSmemStage = (2 * kHdBm * 32) + (16 * 64) + (kHdBm * 2 * 4) + (16 * 2 * 4);
constexpr int kHdSmemTotal = 2 * kHdSmemStage;

struct HeadRaw {
    uint32_t d2, sl4;
    uint32_t q[4];
};

__device__ __forceinline__ void head_mma_s8(int d[4], const uint32_t a[4], uint32_t b0,
                                            uint32_t b1) {
    const uint32_t z = 0u;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(z));
}

__global__ void __launch_bounds__(128, 5) head_s8tc_kernel(
    const uint8_t* __restrict__ T, int64_t N, int64_t K, int Tn,
    const int8_t* __restrict__ qx, const float* __restrict__ dx,
    float* __restrict__ logits, int64_t logits_stride) {
    extern __shared__ __align__(16) uint8_t smem[];
    constexpr int kA = 0;
    constexpr int kB = 2 * kHdBm * 32;                    // 2048
    constexpr int kAw = kB + 16 * 64;                     // 3072
    constexpr int kDx = kAw + kHdBm * 2 * 4;              // 3328
    constexpr int kStage = kDx + 16 * 2 * 4;              // 3456
    static_assert(kStage == kHdSmemStage, "head smem");

    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp & 1;
    const int wn = warp >> 1;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int o0 = int(blockIdx.x) * kHdBm;
    const int drow = tid >> 2;             // 0..31
    const int piece = tid & 3;             // 2*lib + dhalf
    const int lib = piece >> 1;
    const int dhalf = piece & 1;
    const int row = o0 + drow;
    const int row_c = (row < int(N)) ? row : int(N) - 1;
    const int64_t nb = K >> 6;     // 64-element chunks
    const int64_t ntile = K >> 8;  // 256-element SoA tiles
    const int nblk = int(nb >> 2);
    const unsigned sm_base = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    const int a_phys = dhalf ^ ((drow >> 2) & 1);
    const int a_off = lib * 1024 + drow * 32 + (a_phys << 4);

    // SoA tile base for this row's 64-row tile.
    const int64_t row_tile = int64_t(row_c) / kTileRows;
    const int r_in = int(int64_t(row_c) - row_tile * kTileRows);
    const uint8_t* const tile0 = T + row_tile * ntile * kTileBytes;

    auto load_raw = [&](int c, HeadRaw& r) {
        const uint8_t* tc = tile0 + int64_t(c >> 2) * kTileBytes;
        const int ib = 2 * (c & 3) + lib;
        r.d2 = *reinterpret_cast<const uint32_t*>(tc + kOffD2 + r_in * 4);
        r.sl4 = *reinterpret_cast<const uint32_t*>(tc + kOffSl + r_in * 4);
        const uint8_t* q = tc + kOffQs + r_in * 128 + ib * 16;
        const uint2 q0 = *reinterpret_cast<const uint2*>(q);
        const uint2 q1 = *reinterpret_cast<const uint2*>(q + 8);
        r.q[0] = q0.x;
        r.q[1] = q0.y;
        r.q[2] = q1.x;
        r.q[3] = q1.y;
    };
    auto decode_raw = [&](const HeadRaw& r, int c, uint32_t w[4], float& A) {
        const int ib = 2 * (c & 3) + lib;
        const float d = __half2float(__ushort_as_half(uint16_t(r.d2 & 0xFFFFu)));
        const uint32_t sh = r.d2 >> 16;
        const uint32_t slb = (r.sl4 >> (8 * (ib >> 1))) & 0xFFu;
        const int ls = int((slb >> (4 * (ib & 1))) & 0x0Fu) |
                       (int((sh >> (2 * ib)) & 3u) << 4);
        A = d * float(ls - 32);
        const uint32_t shift = dhalf ? 4u : 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            w[i] = s8::lut4_iq4((r.q[i] >> shift) & 0x0F0F0F0Fu);
    };

    const int btok = tid >> 3;          // 0..15
    const int bc8 = (tid & 7) * 8;
    const int bchunk = (tid & 7) >> 1;
    const int bsub = (tid & 1) * 8;
    const int bphys = bchunk ^ ((btok & 7) >> 1);
    const int b_off = btok * 64 + (bphys << 4) + bsub;
    const int dtok = tid >> 1;
    const int dgi = tid & 1;
    const bool dx_ok = (tid < 32);

    auto load_b = [&](int c, uint32_t& w0, uint32_t& w1, float& dxv) {
        const int kb = c * 64;
        w0 = 0u;
        w1 = 0u;
        if (btok < Tn) {
            const uint2 v = *reinterpret_cast<const uint2*>(qx + size_t(btok) * size_t(K) +
                                                           kb + bc8);
            w0 = v.x;
            w1 = v.y;
        }
        dxv = 0.f;
        if (dx_ok && dtok < Tn) dxv = dx[size_t(dtok) * (K >> 5) + c * 2 + dgi];
    };
    auto store_b = [&](uint32_t w0, uint32_t w1, float dxv, int stage) {
        uint8_t* st = smem + stage * kStage;
        *reinterpret_cast<uint2*>(st + kB + b_off) = make_uint2(w0, w1);
        if (dx_ok) reinterpret_cast<float*>(st + kDx)[tid] = dxv;
    };

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    const int r0 = wm * 16 + g;
    const int r1 = r0 + 8;
    const int t0 = wn * 8 + 2 * t4;
    const int t1 = t0 + 1;

    // preload chunk 0
    {
        HeadRaw r;
        uint32_t w[4];
        float A;
        load_raw(0, r);
        decode_raw(r, 0, w, A);
        uint8_t* st = smem;
        *reinterpret_cast<uint4*>(st + kA + a_off) = make_uint4(w[0], w[1], w[2], w[3]);
        if (dhalf == 0) reinterpret_cast<float*>(st + kAw)[drow * 2 + lib] = A;
        uint32_t bw0, bw1;
        float dxv;
        load_b(0, bw0, bw1, dxv);
        store_b(bw0, bw1, dxv, 0);
    }
    __syncthreads();

    const int arl = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ach = (lane >> 4) & 1;
    const int aswz = ach ^ ((arl >> 2) & 1);
    const unsigned a_ld = unsigned((wm * 16 + arl) * 32 + (aswz << 4));
    const int bswz = (lane >> 3) ^ ((lane & 7) >> 1);
    const unsigned b_ld = unsigned((wn * 8 + (lane & 7)) * 64 + (bswz << 4));

    HeadRaw r_cur;
    load_raw(1, r_cur);
    uint32_t bw_cur = 0u, bw1_cur = 0u;
    float dx_cur = 0.f;
    load_b(1, bw_cur, bw1_cur, dx_cur);

    for (int blk = 0; blk < nblk; ++blk) {
#pragma unroll
        for (int cb = 0; cb < 4; ++cb) {
            const int c = blk * 4 + cb;
            const int cur = cb & 1;
            const int nxt = cur ^ 1;
            const bool has_next = (cb < 3) || (blk + 1 < nblk);
            if (has_next) {
                uint32_t w[4];
                float A;
                decode_raw(r_cur, c + 1, w, A);
                uint8_t* st = smem + nxt * kStage;
                *reinterpret_cast<uint4*>(st + kA + a_off) = make_uint4(w[0], w[1], w[2], w[3]);
                if (dhalf == 0) reinterpret_cast<float*>(st + kAw)[drow * 2 + lib] = A;
                store_b(bw_cur, bw1_cur, dx_cur, nxt);
                load_raw(c + 2 < int(nb) ? c + 2 : c + 1, r_cur);
                load_b(c + 2 < int(nb) ? c + 2 : c + 1, bw_cur, bw1_cur, dx_cur);
            }
            // compute stage cur
            {
                const uint8_t* st = smem + cur * kStage;
                const unsigned sm_st = sm_base + unsigned(cur * kStage);
                const unsigned a_addr = sm_st + unsigned(kA) + a_ld;
                const unsigned b_addr = sm_st + unsigned(kB) + b_ld;
                const float* sAw = reinterpret_cast<const float*>(st + kAw);
                const float* sDx = reinterpret_cast<const float*>(st + kDx);
                uint32_t br[4];
                tca::ldm4s(br, b_addr);
#pragma unroll
                for (int sg = 0; sg < 2; ++sg) {
                    uint32_t af[4];
                    tca::ldm4s(af, a_addr + unsigned(sg) * 1024u);
                    int tv[4];
                    head_mma_s8(tv, af, br[2 * sg + 0], br[2 * sg + 1]);
                    const float aw0 = sAw[r0 * 2 + sg];
                    const float aw1 = sAw[r1 * 2 + sg];
                    const float dx0 = sDx[t0 * 2 + sg];
                    const float dx1 = sDx[t1 * 2 + sg];
                    const float s00 = __fmul_rn(aw0, dx0);
                    const float s01 = __fmul_rn(aw0, dx1);
                    const float s10 = __fmul_rn(aw1, dx0);
                    const float s11 = __fmul_rn(aw1, dx1);
                    acc[0] = __fmaf_rn(s00, __int2float_rn(tv[0]), acc[0]);
                    acc[1] = __fmaf_rn(s01, __int2float_rn(tv[1]), acc[1]);
                    acc[2] = __fmaf_rn(s10, __int2float_rn(tv[2]), acc[2]);
                    acc[3] = __fmaf_rn(s11, __int2float_rn(tv[3]), acc[3]);
                }
            }
            __syncthreads();
        }
    }

    auto softcap = [](float a) {
        return kLogitSoftcap * tanhf(a * (kLogitScale / kLogitSoftcap));
    };
    const int64_t rr0 = o0 + r0;
    const int64_t rr1 = o0 + r1;
    if (t0 < Tn) {
        if (rr0 < N) logits[size_t(t0) * size_t(logits_stride) + size_t(rr0)] = softcap(acc[0]);
        if (rr1 < N) logits[size_t(t0) * size_t(logits_stride) + size_t(rr1)] = softcap(acc[2]);
    }
    if (t1 < Tn) {
        if (rr0 < N) logits[size_t(t1) * size_t(logits_stride) + size_t(rr0)] = softcap(acc[1]);
        if (rr1 < N) logits[size_t(t1) * size_t(logits_stride) + size_t(rr1)] = softcap(acc[3]);
    }
}

inline cudaError_t launch_head_verify(const uint8_t* T, int64_t N, int64_t K, int Tn,
                                      const int8_t* qx, const float* dx, float* logits,
                                      cudaStream_t stream) {
    const int blocks = int((N + kHdBm - 1) / kHdBm);
    head_s8tc_kernel<<<blocks, 128, kHdSmemTotal, stream>>>(T, N, K, Tn, qx, dx, logits, N);
    return cudaGetLastError();
}

}  // namespace hd
}  // namespace mg
