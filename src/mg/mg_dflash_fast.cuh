#pragma once
// Milestone 6 — Golden Pack Rank 5: DFlash-2 drafter speedup kernels
// (namespace mg::dfast, header-only CUDA).  Drop-in upgrades for
// src/mg/mg_dflash.cu; no existing file is modified.
//
// 1. q4k_gemm16_fast_kernel
//      Register-prefetched UP=2 raw weight tiles (2 K-blocks in flight),
//      streaming ld.global.cs.v4 weight loads, fully unrolled sb 0..7 loop,
//      two-stage shared X tile (identical arithmetic order to
//      q4k_gemm16_kernel -> bit-identical MMA operand stream).
//      Targets 280-320 GB/s (baseline measured 195.9 GB/s) without extra
//      shared memory (same 35,328 B for NW=8 -> 2 CTAs/SM at <=128 regs).
//
// 2. topk_fused_2pass_kernel
//      Fuses topk_partial_kernel + topk_merge_kernel into one block per
//      selector column (15 blocks, 512 threads): per 4096-row chunk a 4-pass
//      8-bit MSD radix select (keys in registers, 256-bin shared histogram)
//      finds the exact 64th-largest score with deterministic (value desc,
//      token asc) tie-breaking, then a shared-memory bitonic sort of the
//      50 x 64 = 3200 candidates produces the same top-512 ids/vals as the
//      two-kernel pipeline.  Eliminates the 50-chunk partial write/read and
//      the 64-pass repeated-max scan (measured 0.63 + 0.15 ms).
//
// 3. MgDFlashRopeTable + rope_neox_f64tab_kernel + ctx_kv_store_f64tab_kernel
//      FP64-precomputed cos/sin table (matching mg_gpu.cu build_rope():
//      freq_j = 500000^(-j/64), cos/sin rounded to float) so drafter RoPE no
//      longer uses FP32 sincosf(float(pos)*inv_freq) whose phase error grows
//      to ~0.004 rad at 128K.  Table layout [max_pos][64] float32 x2.
//
// Build contract: zero ptxas spills (0 stack / 0 spill stores / 0 spill loads).

#include "mg/mg_config.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace mg {
namespace dfast {

// ---------------------------------------------------------------------------
// Shared device helpers (self-contained; identical math to mg_dflash.cu)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float warp_sum_f(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float ld_f16_dev(const uint8_t* p) {
    uint16_t u;
    std::memcpy(&u, p, 2);
    return __half2float(__ushort_as_half(u));
}

__device__ __forceinline__ void q4k_scale_min(int j, const uint8_t* q, uint32_t& d,
                                               uint32_t& m) {
    if (j < 4) {
        d = uint32_t(q[j] & 63u);
        m = uint32_t(q[j + 4] & 63u);
    } else {
        d = uint32_t((q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4));
        m = uint32_t((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

__device__ __forceinline__ void mma_m16n8k16(float c[4], const uint32_t a[4], uint32_t b0,
                                             uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t q4k_pack_half2(uint16_t bytes, float d1, float m1,
                                                   int shift) {
    const int n0 = int((uint32_t(bytes) >> shift) & 0xFu);
    const int n1 = int((uint32_t(bytes) >> (8 + shift)) & 0xFu);
    const float w0 = fmaf(d1, float(n0), -m1);
    const float w1 = fmaf(d1, float(n1), -m1);
    const __half2 h = __floats2half2_rn(w0, w1);
    uint32_t u;
    std::memcpy(&u, &h, 4);
    return u;
}

__device__ __forceinline__ uint4 ldcs_v4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

// ---------------------------------------------------------------------------
// 1. Q4_K GEMM for fixed BN=16 tokens with UP=2 weight prefetch.
//    Y[T][O] = X[T][K] @ W[O][K]^T.
//    Weights are pre-repacked into 16-row tile-major blocks at load:
//      W[(rt * nbk + kb) * 2304 bytes] = 16 rows x 144-byte Q4_K blocks.
//    Per warp: one 16-row tile; raw 2304-byte tiles are register-prefetched
//    two K-blocks ahead (pref[2][5] uint4), staged into warp-private sW, and
//    consumed by the fully unrolled sb/scale/MMA loop.  Accumulation order
//    (K-blocks ascending, sb ascending, half16 ascending, n-tile 0 then 1) is
//    identical to q4k_gemm16_kernel -> identical draft tokens.
// ---------------------------------------------------------------------------
template <int NW, int MINB = 2>
__global__ void __launch_bounds__(NW * 32, MINB) q4k_gemm16_fast_kernel(
    const uint8_t* __restrict__ W0, const uint8_t* __restrict__ W1,
    const uint8_t* __restrict__ W2, int O0, int O1, int O2, int nt0, int nt1, int K,
    int valid_T, const float* __restrict__ X, float* __restrict__ Y0,
    float* __restrict__ Y1, float* __restrict__ Y2) {
    __shared__ __align__(16) uint16_t sX[2][16][264];
    __shared__ __align__(16) uint8_t sW[NW][2304];

    const int tid = int(threadIdx.x);
    const int bdim = NW * 32;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int gt = int(blockIdx.x) * NW + warp;
    const int nbk = K >> 8;
    const uint8_t* W = W0;
    float* Y = Y0;
    int O = O0;
    int rt = gt;
    if (gt >= nt0) {
        if (W1 != nullptr && gt < nt0 + nt1) {
            W = W1;
            Y = Y1;
            O = O1;
            rt = gt - nt0;
        } else if (W2 != nullptr) {
            W = W2;
            Y = Y2;
            O = O2;
            rt = gt - nt0 - nt1;
        } else {
            rt = 1 << 30;
        }
    }
    const int ntiles = O >> 4;
    const bool warp_active = (W != nullptr && rt < ntiles);

    float acc[2][4];
#pragma unroll
    for (int n = 0; n < 2; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[n][i] = 0.0f;

    // Two-deep raw weight tile registers: pref0 (even kb) / pref1 (odd kb).
    // Kept as two distinct arrays with static indexing so ptxas keeps them in
    // registers (0 bytes stack frame).
    uint4 pref0[5], pref1[5];
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int i = 0; i < 5; ++i) {
        pref0[i] = zero4;
        pref1[i] = zero4;
    }

    auto load_w_into = [&](int kb, uint4 (&dst)[5]) {
        if (!warp_active) return;
        const uint8_t* base = W + (size_t(rt) * size_t(nbk) + size_t(kb)) * 2304;
#pragma unroll
        for (int i = 0; i < 5; ++i) {
            const int chunk = lane + i * 32;
            if (chunk < 144) dst[i] = ldcs_v4(base + size_t(chunk) * 16);
        }
    };
    auto store_w_from = [&](const uint4 (&src)[5]) {
        if (!warp_active) return;
        uint8_t* dst = sW[warp];
#pragma unroll
        for (int i = 0; i < 5; ++i) {
            const int chunk = lane + i * 32;
            if (chunk < 144) {
                *reinterpret_cast<uint4*>(dst + size_t(chunk) * 16) = src[i];
            }
        }
    };
    auto load_w = [&](int kb, int slot) {
        if (slot == 0)
            load_w_into(kb, pref0);
        else
            load_w_into(kb, pref1);
    };
    auto store_w = [&](int slot) {
        if (slot == 0)
            store_w_from(pref0);
        else
            store_w_from(pref1);
    };
    auto load_x = [&](int kb, int buf) {
        const int k0 = kb * 256;
        for (int idx4 = tid; idx4 < 1024; idx4 += bdim) {
            const int t = idx4 >> 6;
            const int k4 = idx4 & 63;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t < valid_T) {
                v = *reinterpret_cast<const float4*>(X + size_t(t) * size_t(K) +
                                                     size_t(k0 + k4 * 4));
            }
            const __half2 h0 = __floats2half2_rn(v.x, v.y);
            const __half2 h1 = __floats2half2_rn(v.z, v.w);
            uint2 pk;
            std::memcpy(&pk.x, &h0, 4);
            std::memcpy(&pk.y, &h1, 4);
            *reinterpret_cast<uint2*>(&sX[buf][t][k4 * 4]) = pk;
        }
    };

    // Prologue: fetch kb=0 and kb=1 into registers, stage kb=0, load X kb=0.
    load_w(0, 0);
    if (nbk > 1) load_w(1, 1);
    __syncwarp();
    store_w(0);
    load_x(0, 0);
    __syncthreads();

    for (int kb = 0; kb < nbk; ++kb) {
        const int buf = kb & 1;
        // Issue the next weight tile (kb+2) into the slot freed by store_w,
        // and the next X tile (kb+1) into the other X buffer.
        if (kb + 2 < nbk) load_w(kb + 2, kb & 1);
        if (kb + 1 < nbk) load_x(kb + 1, buf ^ 1);
        if (warp_active) {
            const uint16_t* xg = &sX[buf][g][0];
            const uint16_t* x8 = &sX[buf][g + 8][0];
            const uint8_t* w0 = sW[warp] + g * 144;
            const uint8_t* w1 = sW[warp] + (g + 8) * 144;
            const float dbase0 = ld_f16_dev(w0);
            const float mbase0 = ld_f16_dev(w0 + 2);
            const float dbase1 = ld_f16_dev(w1);
            const float mbase1 = ld_f16_dev(w1 + 2);
#pragma unroll
            for (int sb = 0; sb < 8; ++sb) {
                uint32_t ds0, ms0, ds1, ms1;
                q4k_scale_min(sb, w0 + 4, ds0, ms0);
                q4k_scale_min(sb, w1 + 4, ds1, ms1);
                const float d0 = dbase0 * float(ds0);
                const float m0 = mbase0 * float(ms0);
                const float d1 = dbase1 * float(ds1);
                const float m1 = mbase1 * float(ms1);
                const int shift = (sb & 1) ? 4 : 0;
                const int base_off = (sb >> 1) * 32 + t4 * 2;
#pragma unroll
                for (int half16 = 0; half16 < 2; ++half16) {
                    const int qoff = base_off + (half16 ? 16 : 0);
                    const uint16_t q0a = *reinterpret_cast<const uint16_t*>(w0 + 16 + qoff);
                    const uint16_t q1a = *reinterpret_cast<const uint16_t*>(w1 + 16 + qoff);
                    const uint16_t q0b =
                        *reinterpret_cast<const uint16_t*>(w0 + 16 + qoff + 8);
                    const uint16_t q1b =
                        *reinterpret_cast<const uint16_t*>(w1 + 16 + qoff + 8);
                    const uint32_t avec[4] = {
                        q4k_pack_half2(q0a, d0, m0, shift),
                        q4k_pack_half2(q1a, d1, m1, shift),
                        q4k_pack_half2(q0b, d0, m0, shift),
                        q4k_pack_half2(q1b, d1, m1, shift),
                    };
                    const int kk = (sb * 2 + half16) * 16 + t4 * 2;
                    const uint32_t b00 =
                        *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(xg) +
                                                           size_t(kk) * 2);
                    const uint32_t b01 = *reinterpret_cast<const uint32_t*>(
                        reinterpret_cast<const uint8_t*>(xg) + size_t(kk + 8) * 2);
                    const uint32_t b10 =
                        *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(x8) +
                                                           size_t(kk) * 2);
                    const uint32_t b11 = *reinterpret_cast<const uint32_t*>(
                        reinterpret_cast<const uint8_t*>(x8) + size_t(kk + 8) * 2);
                    mma_m16n8k16(acc[0], avec, b00, b01);
                    mma_m16n8k16(acc[1], avec, b10, b11);
                }
            }
        }
        if (kb + 1 < nbk) {
            __syncwarp();
            store_w((kb + 1) & 1);
            __syncwarp();
            __syncthreads();
        }
    }

    if (!warp_active) return;
    // Epilogue: stage [16 tokens][16 output rows] in this warp's sW slice.
    float* sh = reinterpret_cast<float*>(&sW[warp][0]);
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        const int tok0 = n * 8 + 2 * t4;
        sh[tok0 * 16 + g] = acc[n][0];
        sh[(tok0 + 1) * 16 + g] = acc[n][1];
        sh[tok0 * 16 + g + 8] = acc[n][2];
        sh[(tok0 + 1) * 16 + g + 8] = acc[n][3];
    }
    __syncwarp();
    const int row_base = rt * 16;
    for (int i = lane; i < 256; i += 32) {
        const int tok = i >> 4;
        const int r = i & 15;
        const int orow = row_base + r;
        if (tok < valid_T && orow < O) {
            Y[size_t(tok) * size_t(O) + size_t(orow)] = sh[i];
        }
    }
}

inline void launch_q4k_gemm16_multi_fast(const uint8_t* W0, const uint8_t* W1,
                                         const uint8_t* W2, int O0, int O1, int O2, int K,
                                         int valid_T, const float* X, float* Y0, float* Y1,
                                         float* Y2, cudaStream_t stream) {
    const int nt = (O0 + O1 + O2) / 16;
    const int nt0 = O0 / 16;
    const int nt1 = O1 / 16;
    if (nt <= 64) {
        const int blocks = (nt + 1) / 2;
        q4k_gemm16_fast_kernel<2, 2><<<blocks, 64, 0, stream>>>(
            W0, W1, W2, O0, O1, O2, nt0, nt1, K, valid_T, X, Y0, Y1, Y2);
    } else if (nt <= 512) {
        const int blocks = (nt + 3) / 4;
        q4k_gemm16_fast_kernel<4, 2><<<blocks, 128, 0, stream>>>(
            W0, W1, W2, O0, O1, O2, nt0, nt1, K, valid_T, X, Y0, Y1, Y2);
    } else {
        const int blocks = (nt + 7) / 8;
        q4k_gemm16_fast_kernel<8, 2><<<blocks, 256, 0, stream>>>(
            W0, W1, W2, O0, O1, O2, nt0, nt1, K, valid_T, X, Y0, Y1, Y2);
    }
}

inline void launch_q4k_gemm16_fast(const uint8_t* W, int O, int K, int valid_T,
                                   const float* X, float* Y, cudaStream_t stream) {
    launch_q4k_gemm16_multi_fast(W, nullptr, nullptr, O, 0, 0, K, valid_T, X, Y, nullptr,
                                 nullptr, stream);
}

// ---------------------------------------------------------------------------
// 2. Fused topk: screen top-64/chunk + top-512 merge in one kernel.
//
//    Deterministic contract (identical output to topk_partial_kernel +
//    topk_merge_kernel):
//      * per 4096-row chunk: exact top-64 by (value desc, row index asc),
//        out-of-range rows padded with -3.4e38f (as the partial kernel does);
//      * union of the 50 x 64 = 3200 candidates sorted by (value desc,
//        token id asc) -> first 512 written to out_vals/out_ids.
//    Proof of tie equivalence: the two-kernel pipeline orders equal values by
//    candidate index (chunk*64 + pass); within a chunk pass order equals
//    ascending local index, and across chunks ascending chunk equals
//    ascending token range, so (value desc, candidate asc) == (value desc,
//    token asc).
// ---------------------------------------------------------------------------
namespace tk {

constexpr int kChunkRows = 4096;
constexpr int kTopKChunk = 64;
constexpr int kPad = 4096;  // >= 50 * 64 = 3200, same pad as topk_merge_kernel
constexpr int kThreads = 512;

__device__ __forceinline__ uint32_t float_to_ordered(float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    if ((b & 0x7FFFFFFFu) == 0u) b = 0u;  // canonicalize -0.0 so ties compare equal
    return (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
}
__device__ __forceinline__ float ordered_to_float(uint32_t k) {
    const uint32_t b = (k & 0x80000000u) ? (k ^ 0x80000000u) : ~k;
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

// Exclusive prefix sum of a 0/1 flag over the whole block (512 threads =
// 16 warps); returns the exclusive rank and writes the block total to
// *total_out (valid on thread 0; broadcast via shared by caller if needed).
__device__ __forceinline__ int block_exclusive_scan01(int v, int tid, uint32_t* warp_sums) {
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int inc = v;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, inc, off);
        if (lane >= off) inc += n;
    }
    if (lane == 31) warp_sums[warp] = uint32_t(inc);
    __syncthreads();
    if (warp == 0) {
        int w = (lane < 16) ? int(warp_sums[lane]) : 0;
        int wi = w;
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const int n = __shfl_up_sync(0xffffffffu, wi, off);
            if (lane >= off) wi += n;
        }
        if (lane < 16) warp_sums[lane] = uint32_t(wi - w);
    }
    __syncthreads();
    return int(warp_sums[warp]) + (inc - v);
}

}  // namespace tk

__global__ void __launch_bounds__(512) topk_fused_2pass_kernel(
    const float* __restrict__ scores, int V, int* __restrict__ out_ids,
    float* __restrict__ out_vals) {
    using namespace tk;
    __shared__ uint32_t shist[256];
    __shared__ uint32_t swarp[16];
    __shared__ uint32_t sres[4];  // [0]=bucket, [1]=above (warp 0 -> all)
    __shared__ int scnt;
    __shared__ float sv[kPad];
    __shared__ uint32_t stag[kPad];

    const int col = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    for (int i = tid; i < kPad; i += kThreads) {
        sv[i] = -3.4e38f;
        stag[i] = 0xFFFFFFFFu;
    }
    __syncthreads();

    const int nchunks = (V + kChunkRows - 1) / kChunkRows;
    // 50 chunks x 64 candidates = 3200 <= kPad (pad region stays sentinel).
    for (int c = 0; c < nchunks; ++c) {
        const int start = c * kChunkRows;
        const int n = (V - start < kChunkRows) ? (V - start) : kChunkRows;
        uint32_t key[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i = tid + j * kThreads;
            const float f = (i < n) ? scores[size_t(col) * size_t(V) + size_t(start + i)]
                                    : -3.4e38f;
            key[j] = float_to_ordered(f);
        }
        // ---- 4-pass 8-bit MSD radix select of the 64th-largest key ----
        uint32_t prefix = 0u;
        int need = kTopKChunk;
        uint32_t active_mask = 0xFFu;  // bit j -> key[j] still active
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - 8 * pass;
            if (tid < 256) shist[tid] = 0u;
            __syncthreads();
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if ((active_mask >> j) & 1u)
                    atomicAdd(&shist[(key[j] >> shift) & 0xFFu], 1u);
            }
            __syncthreads();
            if (tid < 32) {
                const int lane = tid;
                const int base = 255 - 8 * lane;
                uint32_t s = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) s += shist[base - k];
                uint32_t inc = s;
#pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const uint32_t nv = __shfl_up_sync(0xffffffffu, inc, off);
                    if (lane >= off) inc += nv;
                }
                const uint32_t ge = __ballot_sync(0xffffffffu, int(inc) >= need);
                const int lf = (ge != 0u) ? (__ffs(int(ge)) - 1) : 31;
                const uint32_t before_lane =
                    (lf == 0) ? 0u : __shfl_sync(0xffffffffu, inc, lf - 1);
                // Within lane lf: scan its 8 descending bins to find bucket.
                if (lane == lf) {
                    const int b0 = 255 - 8 * lf;
                    uint32_t cum = before_lane;
                    int found = b0;
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const int b = b0 - k;
                        const uint32_t cnt = shist[b];
                        if (cum + cnt >= uint32_t(need)) {
                            found = b;
                            break;
                        }
                        cum += cnt;
                    }
                    sres[0] = uint32_t(found);
                    sres[1] = cum;  // count strictly above found bucket
                }
            }
            __syncthreads();
            const uint32_t b = sres[0];
            const int above = int(sres[1]);
            prefix |= b << shift;
            need -= above;
            // Keep only active keys whose current byte equals b.
            uint32_t nm = 0u;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (((active_mask >> j) & 1u) && ((key[j] >> shift) & 0xFFu) == b)
                    nm |= (1u << j);
            }
            active_mask = nm;
            if (need <= 0) need = 1;
        }
        // prefix = exact key of the 64th-largest value; need = how many of
        // the keys equal to prefix must be selected (the rest come from the
        // strictly-greater keys).
        if (tid == 0) scnt = 0;
        __syncthreads();
        const int base_slot = c * kTopKChunk;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (key[j] > prefix) {
                const int slot = base_slot + atomicAdd(&scnt, 1);
                sv[slot] = ordered_to_float(key[j]);
                stag[slot] = uint32_t(start + tid + j * kThreads);
            }
        }
        // Deterministic tie fill: first `need` keys equal to prefix in row
        // order.  Rows are scanned in 8 sub-blocks of 512 consecutive indices.
        int cum_eq = 0;
        for (int j = 0; j < 8; ++j) {
            const int eq = (key[j] == prefix) ? 1 : 0;
            const int rank = block_exclusive_scan01(eq, tid, swarp);
            __syncthreads();  // swarp consumed by scan; safe to reuse below
            if (eq && cum_eq + rank < need) {
                const int slot = base_slot + atomicAdd(&scnt, 1);
                sv[slot] = ordered_to_float(key[j]);
                stag[slot] = uint32_t(start + tid + j * kThreads);
            }
            // Block total of eq via warp reduction (advance cum_eq).
            int tot = eq;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                tot += __shfl_xor_sync(0xffffffffu, tot, off);
            if ((tid & 31) == 0) swarp[tid >> 5] = uint32_t(tot);
            __syncthreads();
            if (tid == 0) {
                int ssum = 0;
                for (int w = 0; w < 16; ++w) ssum += int(swarp[w]);
                swarp[0] = uint32_t(ssum);
            }
            __syncthreads();
            cum_eq += int(swarp[0]);
            __syncthreads();
        }
    }

    // ---- bitonic sort of the 4096 (value, tag) pairs (value desc, tag asc) ----
    auto better = [](float va, uint32_t ta, float vb, uint32_t tb) {
        return (va > vb) || (va == vb && ta < tb);
    };
    for (int k = 2; k <= kPad; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < kPad; i += kThreads) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const bool pr = better(sv[i], stag[i], sv[ixj], stag[ixj]);
                    const bool asc_block = ((i & k) == 0);
                    if (asc_block ? !pr : pr) {
                        const float tv = sv[i];
                        sv[i] = sv[ixj];
                        sv[ixj] = tv;
                        const uint32_t tt = stag[i];
                        stag[i] = stag[ixj];
                        stag[ixj] = tt;
                    }
                }
            }
            __syncthreads();
        }
    }
    const size_t obase = size_t(col) * 512u;
    if (tid < 512) {
        out_vals[obase + size_t(tid)] = sv[tid];
        out_ids[obase + size_t(tid)] = int(stag[tid] & 0x3FFFFu);
    }
}

inline void launch_topk_fused_2pass(const float* scores, int V, int* out_ids, float* out_vals,
                                    cudaStream_t stream) {
    topk_fused_2pass_kernel<<<15, tk::kThreads, 0, stream>>>(scores, V, out_ids, out_vals);
}

// ---------------------------------------------------------------------------
// 3. FP64-precomputed RoPE cos/sin table for the DFlash-2 drafter.
//    Matches mg_gpu.cu MgGpu::build_rope(): for pos in [0, max_pos),
//    j in [0, 64): freq = 500000^(-j/64), stored as float(cos(pos*freq)),
//    float(sin(pos*freq)) computed in double.
//    Layout: tab_cos/tab_sin are [max_pos][64] float32 (64 KiB per 256 pos).
// ---------------------------------------------------------------------------
constexpr int kRopeFreqs = 64;

struct MgDFlashRopeTable {
    float* cos_dev = nullptr;
    float* sin_dev = nullptr;
    int max_pos = 0;

    bool valid() const { return cos_dev != nullptr && sin_dev != nullptr && max_pos > 0; }

    // Allocate + fill the table (host double sin/cos, upload as float).
    // max_positions must cover the largest absolute position + 15.
    bool init(int max_positions, std::string* err = nullptr) {
        if (max_positions <= 0) {
            if (err) *err = "dflash rope table: max_positions must be > 0";
            return false;
        }
        if (valid() && max_pos >= max_positions) return true;
        free();
        const size_t n = size_t(max_positions) * size_t(kRopeFreqs);
        if (cudaMalloc(reinterpret_cast<void**>(&cos_dev), n * sizeof(float)) != cudaSuccess) {
            cos_dev = nullptr;
            if (err) *err = "dflash rope table: cudaMalloc cos failed";
            return false;
        }
        if (cudaMalloc(reinterpret_cast<void**>(&sin_dev), n * sizeof(float)) != cudaSuccess) {
            cudaFree(cos_dev);
            cos_dev = nullptr;
            sin_dev = nullptr;
            if (err) *err = "dflash rope table: cudaMalloc sin failed";
            return false;
        }
        std::vector<float> hc(n), hs(n);
        const double theta = double(kRopeTheta);
        for (int j = 0; j < kRopeFreqs; ++j) {
            const double freq = std::pow(theta, -double(j) / double(kRopeFreqs));
            for (int pos = 0; pos < max_positions; ++pos) {
                const double ang = double(pos) * freq;
                hc[size_t(pos) * kRopeFreqs + size_t(j)] = float(std::cos(ang));
                hs[size_t(pos) * kRopeFreqs + size_t(j)] = float(std::sin(ang));
            }
        }
        cudaError_t e1 = cudaMemcpy(cos_dev, hc.data(), n * sizeof(float),
                                    cudaMemcpyHostToDevice);
        cudaError_t e2 = cudaMemcpy(sin_dev, hs.data(), n * sizeof(float),
                                    cudaMemcpyHostToDevice);
        if (e1 != cudaSuccess || e2 != cudaSuccess) {
            free();
            if (err) *err = "dflash rope table: cudaMemcpy failed";
            return false;
        }
        max_pos = max_positions;
        return true;
    }

    void free() {
        if (cos_dev) cudaFree(cos_dev);
        if (sin_dev) cudaFree(sin_dev);
        cos_dev = nullptr;
        sin_dev = nullptr;
        max_pos = 0;
    }
};

__device__ __forceinline__ void f64tab_sincos(int pos, int j, const float* __restrict__ tc,
                                              const float* __restrict__ ts, int max_pos,
                                              float& sn, float& cs) {
    if (pos >= 0 && pos < max_pos) {
        const size_t idx = size_t(pos) * size_t(kRopeFreqs) + size_t(j);
        cs = tc[idx];
        sn = ts[idx];
        return;
    }
    // Out-of-table safety fallback (only reachable if the caller sizes the
    // table shorter than max_ctx + 16): single-precision frequency + angle,
    // matching the legacy drafter arithmetic.  Kept float-only so ptxas emits
    // no libdevice double-trig stack frame (0 B stack on both rope kernels).
    const float freq = exp2f(-18.931568569324174f / 64.0f * float(j));
    sincosf(float(pos) * freq, &sn, &cs);
}

// Drop-in replacement for rope_neox_kernel (same row/token mapping and math;
// cos/sin from the FP64-precomputed table).
__global__ void __launch_bounds__(256) rope_neox_f64tab_kernel(
    float* __restrict__ x, int nrows, int rows_per_pos, const float* __restrict__ tab_cos,
    const float* __restrict__ tab_sin, int max_pos, const int* __restrict__ pos_dev,
    int adj) {
    const int row = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    if (row >= nrows) return;
    const int lane = int(threadIdx.x) & 31;
    const int tok = row / rows_per_pos;
    const int pos = *pos_dev + tok;
    float* r = x + size_t(row) * 128;
    if (adj == 0) {
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int i = lane + pass * 32;
            float sn, cs;
            f64tab_sincos(pos, i, tab_cos, tab_sin, max_pos, sn, cs);
            const float x0 = r[i];
            const float x1 = r[i + 64];
            r[i] = x0 * cs - x1 * sn;
            r[i + 64] = x0 * sn + x1 * cs;
        }
    } else {
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int j = lane + pass * 32;
            float sn, cs;
            f64tab_sincos(pos, j, tab_cos, tab_sin, max_pos, sn, cs);
            const float x0 = r[2 * j];
            const float x1 = r[2 * j + 1];
            r[2 * j] = x0 * cs - x1 * sn;
            r[2 * j + 1] = x0 * sn + x1 * cs;
        }
    }
}

// Drop-in replacement for ctx_kv_store_kernel (head norm * direct k_norm +
// RoPE + f16 store into the per-layer 2048-position ring).
__global__ void __launch_bounds__(128) ctx_kv_store_f64tab_kernel(
    const float* __restrict__ kraw, const float* __restrict__ vraw,
    const float* __restrict__ k_gain, const float* __restrict__ tab_cos,
    const float* __restrict__ tab_sin, int max_pos, uint16_t* __restrict__ k_ring,
    uint16_t* __restrict__ v_ring, int pos0, int T, int adj, int centered_gain) {
    const int row = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    const int tok = row >> 3;  // /8 kv heads
    const int g = row & 7;     // kv head
    if (tok >= T) return;
    const int pos = pos0 + tok;
    const int slot = pos & (dflash::kSwaWindow - 1);
    const float* ksrc = kraw + size_t(tok) * 1024 + g * 128;
    const float* vsrc = vraw + size_t(tok) * 1024 + g * 128 + lane * 4;
    // K: load the 4 elements this lane touches in two RoPE pairs.
    const int i0 = adj ? (2 * lane) : lane;
    const int i1 = adj ? (2 * lane + 64) : (lane + 32);
    const int j0 = adj ? (i0 + 1) : (i0 + 64);
    const int j1 = adj ? (i1 + 1) : (i1 + 64);
    const float a0 = ksrc[i0];
    const float b0 = ksrc[j0];
    const float a1 = ksrc[i1];
    const float b1 = ksrc[j1];
    float ss = a0 * a0 + b0 * b0 + a1 * a1 + b1 * b1;
    ss = warp_sum_f(ss);
    const float inv = rsqrtf(ss / 128.0f + 1e-5f);
    const float gadd = centered_gain ? 1.0f : 0.0f;
    const float ga0 = k_gain[i0] + gadd, gb0 = k_gain[j0] + gadd;
    const float ga1 = k_gain[i1] + gadd, gb1 = k_gain[j1] + gadd;
    const float nA0 = a0 * inv * ga0, nB0 = b0 * inv * gb0;
    const float nA1 = a1 * inv * ga1, nB1 = b1 * inv * gb1;
    float s0, c0, s1, c1;
    const int freq0 = adj ? (i0 >> 1) : i0;
    const int freq1 = adj ? (i1 >> 1) : i1;
    f64tab_sincos(pos, freq0, tab_cos, tab_sin, max_pos, s0, c0);
    f64tab_sincos(pos, freq1, tab_cos, tab_sin, max_pos, s1, c1);
    uint16_t* kdst = k_ring + size_t(slot) * 1024 + g * 128;
    kdst[i0] = __half_as_ushort(__float2half_rn(nA0 * c0 - nB0 * s0));
    kdst[j0] = __half_as_ushort(__float2half_rn(nA0 * s0 + nB0 * c0));
    kdst[i1] = __half_as_ushort(__float2half_rn(nA1 * c1 - nB1 * s1));
    kdst[j1] = __half_as_ushort(__float2half_rn(nA1 * s1 + nB1 * c1));
    // V: raw f16 store (4 contiguous dims per lane).
    uint16_t* vdst = v_ring + size_t(slot) * 1024 + g * 128 + lane * 4;
    vdst[0] = __half_as_ushort(__float2half_rn(vsrc[0]));
    vdst[1] = __half_as_ushort(__float2half_rn(vsrc[1]));
    vdst[2] = __half_as_ushort(__float2half_rn(vsrc[2]));
    vdst[3] = __half_as_ushort(__float2half_rn(vsrc[3]));
}

}  // namespace dfast
}  // namespace mg
