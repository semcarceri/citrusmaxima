#pragma once
// M5 speed pack — production coarse-group W8A8 INT8 Tensor-Core prefill GEMM
// (mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32), namespace mg::s8c.
//
// Blocked layouts (BN = 256 fixed for ALL scale groups; K % (64 * GN) == 0):
//   W_s8[ceil(O/128)][K/64][128][64]      int8   (8 KiB per 128x64 tile)
//   S_w [ceil(O/128)][K/(64*GN)][128]     float  (one symmetric scale per
//                                                 G = 64*GN consecutive elems)
//   X_s8[ceil(M/256)][K/64][256][64]      int8   (16 KiB per 256x64 tile)
//   S_x [ceil(M/256)][K/(64*GN)][256]     float
//   Y   [M][O]                            float row-major
//
// Tile: BM=128 (O) x BN=256 (tokens) x BK=64 (K), 8 warps (4 m32 x 2 n128),
// 3-stage cp.async pipeline, dynamic SMEM = 3 * (8192 + 16384 + 512 + 1024) =
// 78,336 B (1 CTA/SM), 255 regs, 0 spills (measured on the M2A-Turbo probe for
// G=64; re-verified here for GN = 1/4/8 and MAGIC = false/true).
//
// Coarse-group support (decoupled from BN):
//   * GN = 1 (G = 64), GN = 4 (G = 256), GN = 8 (G = 512) all use the full
//     BN = 256 tile. Sw/Sx are blocked per group; each BK=64 tile reads the
//     scales of group kg = kb / GN (re-staged into the pipeline stage).
//   * Accumulators: a single FP32 array acc[2][16][4] (128 regs/thread). The two
//     k32 MMA halves of a BK=64 tile are summed exactly in int32 (tmp[2][4]),
//     then scaled by sw * sx of the current group and accumulated in FP32.
//     Note: exact int32 accumulation across GN consecutive BK tiles would need
//     a second 128-reg int32 accumulator array in addition to acc (256 regs =
//     the entire 64K register file before any fragments/addresses), so for
//     GN > 1 the group sum is streamed into FP32 per BK tile under the group
//     scale (mathematically the same quantized contract as the M2A G=256
//     probe, differing only by FP32 summation rounding ~1e-7 rel).
//   * MAGIC = false: exact `__int2float_rn(tmp)` conversion per BK.
//   * MAGIC = true: magic-I2F bias fold: `f = __uint_as_float(uint32_t(tmp) +
//     0x4B400000u)` = bit-exact `float(tmp + 12582912)` (|tmp| <= 64*127*127 =
//     1,032,256, so the integer stays exactly representable below 2^24); the
//     bias `12582912 * s` is subtracted once per GN-tile group via
//     `acc = fmaf(-12582912*GN, s, acc)` at the group boundary. Removes the
//     XU-pipe `cvt.rn.f32.s32` bottleneck (measured 1.958 T elem/s I2F vs
//     7.477 T elem/s fused magic pipeline). Numerically it adds ~1e-5 relative
//     rounding error (documented; gate PPL/teacher-forced before enabling by
//     default).
#include "mg/mg_config.h"

#include <cuda_runtime.h>
#include <cstdint>

namespace mg {
namespace s8c {

constexpr int kBM = 128;
constexpr int kBN = 256;  // fixed for all groups (decoupled from GN)
constexpr int kBK = 64;
constexpr int kStages = 3;
constexpr uint32_t kMagicBiasBits = 0x4B400000u;
constexpr float kMagicBias = 12582912.0f;  // 0x4B400000

inline int ceil_div(int a, int b) { return (a + b - 1) / b; }

inline int s8_group_gn(int group) {
    if (group == 64) return 1;
    if (group == 256) return 4;
    if (group == 512) return 8;
    return 0;
}

inline size_t w_s8_bytes(int O, int K) {
    return size_t(ceil_div(O, kBM)) * size_t(kBM) * size_t(K);
}
inline size_t w_sw_floats(int O, int K, int group) {
    const int B = group > 0 ? group : 64;
    return size_t(ceil_div(O, kBM)) * size_t(kBM) * size_t(K / B);
}
inline size_t x_s8_bytes(int M, int K) {
    return size_t(ceil_div(M, kBN)) * size_t(kBN) * size_t(K);
}
inline size_t x_sx_floats(int M, int K, int group) {
    const int B = group > 0 ? group : 64;
    return size_t(ceil_div(M, kBN)) * size_t(kBN) * size_t(K / B);
}
// Kept for M2A probe API parity: every scale group now uses BN = 256.
inline int x_bn_for_group(int group) {
    (void)group;
    return kBN;
}

__device__ __forceinline__ void cp16s(unsigned sdst, const void* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sdst), "l"(src),
                 "r"(bytes));
}
__device__ __forceinline__ void cpcommit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cpwait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
__device__ __forceinline__ void ldm_x4(uint32_t r[4], unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a)
                 : "memory");
}
__device__ __forceinline__ void ldm_x2(uint32_t r[2], unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(a)
                 : "memory");
}
__device__ __forceinline__ void mma_s8_z(int d[4], const uint32_t a[4], uint32_t b0,
                                         uint32_t b1, int z) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(z));
}
__device__ __forceinline__ void mma_s8_acc(int d[4], const uint32_t a[4], uint32_t b0,
                                           uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Exact or magic int32 -> float conversion (see header comment).
template <bool MAGIC>
__device__ __forceinline__ float s8_to_f32(int v) {
    if constexpr (MAGIC)
        return __uint_as_float(uint32_t(v) + kMagicBiasBits);
    else
        return __int2float_rn(v);
}

// Swizzled byte offset of logical 16-byte chunk `c` (0..3) in row `r` of a
// 64-byte-wide SMEM tile. Conflict-free for ldmatrix 8x16B row blocks.
__device__ __forceinline__ int off64(int r, int c) {
    return r * 64 + ((c ^ ((r >> 1) & 3)) << 4);
}

struct TileInfo {
    int ot, mt;
    bool ok;
};
__device__ __forceinline__ TileInfo map_cta(int bid, int no, int nm, int GO, int GM) {
    TileInfo s;
    s.ok = false;
    s.ot = s.mt = 0;
    const int nsm = (nm + GM - 1) / GM;
    const int st = bid / (GO * GM);
    const int rem = bid - st * (GO * GM);
    const int sto = st / nsm;
    const int stm = st - sto * nsm;
    const int ot = sto * GO + rem / GM;
    const int mt = stm * GM + rem % GM;
    if (ot >= no || mt >= nm) return s;
    s.ot = ot;
    s.mt = mt;
    s.ok = true;
    return s;
}

template <int GN, int BN>
struct Cfg {
    static constexpr int kNT = BN / 16;                 // n8 tiles per warp
    static constexpr int kHalfN = BN / 2;               // tokens per warp n-group
    static constexpr int kSmemA = kBM * kBK;            // 8192 B
    static constexpr int kSmemB = BN * kBK;             // 16384 B @ BN=256
    static constexpr int kSmemSw = kBM * 4;             // 512 B
    static constexpr int kSmemSx = BN * 4;              // 1024 B @ BN=256
    static constexpr int kStage = kSmemA + kSmemB + kSmemSw + kSmemSx;
    static constexpr int kSmem = kStages * kStage;      // 78,336 B @ BN=256
    static constexpr float kMagicNeg = -(kMagicBias * float(GN));
};

// Blocked W8A8 GEMM. GN in {1,4,8} = scale group 64/256/512 elements; BN must
// be a multiple of 64 (256 = blocked activation layout); MAGIC toggles the
// magic-I2F bias-fold conversion.
template <int GN, int BN = kBN, bool MAGIC = false>
__global__ void __launch_bounds__(256, 1) gemm_kernel(
    const int8_t* __restrict__ W, const float* __restrict__ Sw,
    const int8_t* __restrict__ X, const float* __restrict__ Sx, int O, int M, int K,
    float* __restrict__ Y, int GO, int GM) {
    static_assert(GN == 1 || GN == 4 || GN == 8, "GN must be 1, 4 or 8");
    static_assert(BN % 64 == 0, "BN must be a multiple of 64");
    using C = Cfg<GN, BN>;
    constexpr int kNT = C::kNT;
    constexpr int kHalfN = C::kHalfN;
    extern __shared__ __align__(16) uint8_t smem[];
    const int no = (O + kBM - 1) / kBM;
    const int nm = (M + BN - 1) / BN;
    const TileInfo si = map_cta(int(blockIdx.x), no, nm, GO, GM);
    if (!si.ok) return;
    const int o0 = si.ot * kBM;
    const int m0 = si.mt * BN;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nbk = K / kBK;
    const int nkg = nbk / GN;
    const unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(smem));

    const int8_t* const Wtile0 = W + size_t(si.ot) * size_t(nbk) * (kBM * kBK);
    const int8_t* const Xtile0 = X + size_t(si.mt) * size_t(nbk) * (BN * kBK);
    const float* const Swtile0 = Sw + size_t(si.ot) * size_t(nkg) * size_t(kBM);
    const float* const Sxtile0 = Sx + size_t(si.mt) * size_t(nkg) * size_t(BN);

    auto issue = [&](int kb, int st) {
        const unsigned base = sm + unsigned(st) * unsigned(C::kStage);
        const unsigned sa = base;
        const unsigned sb = base + unsigned(C::kSmemA);
        const unsigned ssw = sb + unsigned(C::kSmemB);
        const unsigned ssx = ssw + unsigned(C::kSmemSw);
        const int8_t* wsrc = Wtile0 + size_t(kb) * (kBM * kBK);
        const int8_t* xsrc = Xtile0 + size_t(kb) * (BN * kBK);
        // A: 128x64 = 512 chunks of 16 B.
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int c = tid + i * 256;
            const int row = c >> 2;
            const int ch = c & 3;
            cp16s(sa + unsigned(off64(row, ch)), wsrc + c * 16, 16);
        }
        // B: BNx64 = (BN/64)*256 chunks of 16 B.
#pragma unroll
        for (int i = 0; i < BN / 64; ++i) {
            const int c = tid + i * 256;
            const int row = c >> 2;
            const int ch = c & 3;
            cp16s(sb + unsigned(off64(row, ch)), xsrc + c * 16, 16);
        }
        const int kg = kb / GN;
        if (tid < 32) {
            cp16s(ssw + unsigned(tid) * 16u, Swtile0 + size_t(kg) * kBM + tid * 4, 16);
        }
        if (tid < BN / 4) {
            cp16s(ssx + unsigned(tid) * 16u, Sxtile0 + size_t(kg) * BN + tid * 4, 16);
        }
    };

    issue(0, 0);
    cpcommit();
    if (nbk > 1) {
        issue(1, 1);
        cpcommit();
    }

    // Fragment lane mapping.
    const int g = lane >> 2;                             // 0..7
    const int t4 = lane & 3;                             // 0..3
    const int arl = (lane & 7) + ((lane >> 3) & 1) * 8;  // A row in m16 (0..15)
    const int ach = (lane >> 4) & 1;                     // A byte-half in k32
    const int br = lane & 7;                             // B token row in n8
    const int bch = (lane >> 3) & 1;                     // B byte-half in k32
    const int mg = warp >> 1;                            // 0..3 (32 O rows)
    const int ng = warp & 1;                             // 0..1 (BN/2 tokens)
    int aoff[2][2];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int row = mg * 32 + mt * 16 + arl;
            aoff[mt][s] = off64(row, 2 * s + ach);
        }
    int boff[kNT][2];
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt)
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int row = ng * kHalfN + nt * 8 + br;
            boff[nt][s] = off64(row, 2 * s + bch);
        }

    float acc[2][kNT][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[mt][nt][q] = 0.f;

    const int sw_row0 = mg * 32 + g;
    const int sx_col0 = ng * kHalfN + 2 * t4;

#pragma unroll 1
    for (int kb = 0; kb < nbk; ++kb) {
        if (kb + 1 < nbk) cpwait<1>(); else cpwait<0>();
        __syncthreads();
        const int st = kb % kStages;
        const unsigned base = sm + unsigned(st) * unsigned(C::kStage);
        const unsigned sa = base;
        const unsigned sb = base + unsigned(C::kSmemA);

        uint32_t afrag[2][2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int s = 0; s < 2; ++s)
                ldm_x4(afrag[mt][s], sa + unsigned(aoff[mt][s]));

        const float* const sws = reinterpret_cast<const float*>(
            smem + size_t(st) * size_t(C::kStage) + size_t(C::kSmemA) +
            size_t(C::kSmemB));
        const float* const sxs = sws + (C::kSmemSw / 4);
        const float sw_a0 = sws[sw_row0];
        const float sw_a1 = sws[sw_row0 + 8];
        const float sw_b0 = sws[sw_row0 + 16];
        const float sw_b1 = sws[sw_row0 + 24];
        const bool group_end = ((kb & (GN - 1)) == (GN - 1));

#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
            uint32_t b0[2], b1[2];
            ldm_x2(b0, sb + unsigned(boff[nt][0]));
            ldm_x2(b1, sb + unsigned(boff[nt][1]));
            int tmp[2][4];
            mma_s8_z(tmp[0], afrag[0][0], b0[0], b0[1], 0);
            mma_s8_z(tmp[1], afrag[1][0], b0[0], b0[1], 0);
            mma_s8_acc(tmp[0], afrag[0][1], b1[0], b1[1]);
            mma_s8_acc(tmp[1], afrag[1][1], b1[0], b1[1]);
            const int cx = sx_col0 + nt * 8;
            const float2 sxv = *reinterpret_cast<const float2*>(sxs + cx);
            const float sx0 = sxv.x;
            const float sx1 = sxv.y;
            const float s00 = sw_a0 * sx0;
            const float s01 = sw_a0 * sx1;
            const float s10 = sw_a1 * sx0;
            const float s11 = sw_a1 * sx1;
            const float t00 = sw_b0 * sx0;
            const float t01 = sw_b0 * sx1;
            const float t10 = sw_b1 * sx0;
            const float t11 = sw_b1 * sx1;
            acc[0][nt][0] = fmaf(s8_to_f32<MAGIC>(tmp[0][0]), s00, acc[0][nt][0]);
            acc[0][nt][1] = fmaf(s8_to_f32<MAGIC>(tmp[0][1]), s01, acc[0][nt][1]);
            acc[0][nt][2] = fmaf(s8_to_f32<MAGIC>(tmp[0][2]), s10, acc[0][nt][2]);
            acc[0][nt][3] = fmaf(s8_to_f32<MAGIC>(tmp[0][3]), s11, acc[0][nt][3]);
            acc[1][nt][0] = fmaf(s8_to_f32<MAGIC>(tmp[1][0]), t00, acc[1][nt][0]);
            acc[1][nt][1] = fmaf(s8_to_f32<MAGIC>(tmp[1][1]), t01, acc[1][nt][1]);
            acc[1][nt][2] = fmaf(s8_to_f32<MAGIC>(tmp[1][2]), t10, acc[1][nt][2]);
            acc[1][nt][3] = fmaf(s8_to_f32<MAGIC>(tmp[1][3]), t11, acc[1][nt][3]);
            if constexpr (MAGIC) {
                if (group_end) {
                    // Cancel the +12582912 bias added by each of the GN BK tiles.
                    acc[0][nt][0] = fmaf(C::kMagicNeg, s00, acc[0][nt][0]);
                    acc[0][nt][1] = fmaf(C::kMagicNeg, s01, acc[0][nt][1]);
                    acc[0][nt][2] = fmaf(C::kMagicNeg, s10, acc[0][nt][2]);
                    acc[0][nt][3] = fmaf(C::kMagicNeg, s11, acc[0][nt][3]);
                    acc[1][nt][0] = fmaf(C::kMagicNeg, t00, acc[1][nt][0]);
                    acc[1][nt][1] = fmaf(C::kMagicNeg, t01, acc[1][nt][1]);
                    acc[1][nt][2] = fmaf(C::kMagicNeg, t10, acc[1][nt][2]);
                    acc[1][nt][3] = fmaf(C::kMagicNeg, t11, acc[1][nt][3]);
                }
            }
        }
        if (kb + 2 < nbk) {
            issue(kb + 2, (kb + 2) % kStages);
            cpcommit();
        }
    }
    __syncthreads();

    // Epilogue (same register->SMEM->float4 store scheme as blk::gemm_kernel).
    float* ob = reinterpret_cast<float*>(smem) + size_t(warp) * 128;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
            ob[(2 * t4) * 16 + g] = acc[mt][nt][0];
            ob[(2 * t4 + 1) * 16 + g] = acc[mt][nt][1];
            ob[(2 * t4) * 16 + g + 8] = acc[mt][nt][2];
            ob[(2 * t4 + 1) * 16 + g + 8] = acc[mt][nt][3];
            __syncwarp();
            const int tl = lane >> 2;
            const int roff = (lane & 3) * 4;
            const int tok = m0 + ng * kHalfN + nt * 8 + tl;
            const int gr = o0 + mg * 32 + mt * 16 + roff;
            if (tok < M && gr < O) {
                const float4 v = *reinterpret_cast<const float4*>(ob + tl * 16 + roff);
                float* const dst = Y + size_t(tok) * size_t(O) + size_t(gr);
                if (gr + 4 <= O) {
                    *reinterpret_cast<float4*>(dst) = v;
                } else {
                    const float vf[4] = {v.x, v.y, v.z, v.w};
                    for (int r = 0; r < 4 && gr + r < O; ++r) dst[r] = vf[r];
                }
            }
            __syncwarp();
        }
}

template <int GN, int BN, bool MAGIC>
inline cudaError_t launch_gemm_impl(const int8_t* W, const float* Sw, const int8_t* X,
                                    const float* Sx, int O, int M, int K, float* Y,
                                    cudaStream_t stream) {
    static_assert(GN == 1 || GN == 4 || GN == 8, "GN must be 1, 4 or 8");
    if (M <= 0 || O <= 0 || K <= 0) return cudaSuccess;
    if (K <= 0 || (K & (64 * GN - 1)) != 0) return cudaErrorInvalidValue;
    static bool attr_set = false;
    if (!attr_set) {
        cudaError_t e = cudaFuncSetAttribute(gemm_kernel<GN, BN, MAGIC>,
                                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             Cfg<GN, BN>::kSmem);
        if (e != cudaSuccess) return e;
        attr_set = true;
    }
    const int no = ceil_div(O, kBM);
    const int nm = ceil_div(M, BN);
    int GM = nm < 8 ? nm : 8;
    if (GM < 1) GM = 1;
    int GO = 48 / GM;
    if (GO < 1) GO = 1;
    if (GO > no) GO = no;
    const int grid = ceil_div(no, GO) * ceil_div(nm, GM) * GO * GM;
    gemm_kernel<GN, BN, MAGIC><<<grid, 256, Cfg<GN, BN>::kSmem, stream>>>(
        W, Sw, X, Sx, O, M, K, Y, GO, GM);
    return cudaGetLastError();
}

// Group-directed launcher (static_assert-free runtime dispatch).
template <bool MAGIC>
inline cudaError_t launch_gemm_group(const int8_t* W, const float* Sw, const int8_t* X,
                                     const float* Sx, int O, int M, int K, float* Y,
                                     int group, cudaStream_t stream) {
    if (group == 64)
        return launch_gemm_impl<1, kBN, MAGIC>(W, Sw, X, Sx, O, M, K, Y, stream);
    if (group == 256)
        return launch_gemm_impl<4, kBN, MAGIC>(W, Sw, X, Sx, O, M, K, Y, stream);
    if (group == 512)
        return launch_gemm_impl<8, kBN, MAGIC>(W, Sw, X, Sx, O, M, K, Y, stream);
    return cudaErrorInvalidValue;
}

// Drop-in signature parity with the M2A-Turbo probe: exact I2F conversion.
inline cudaError_t launch_gemm(const int8_t* W, const float* Sw, const int8_t* X,
                               const float* Sx, int O, int M, int K, float* Y, int group,
                               cudaStream_t stream) {
    return launch_gemm_group<false>(W, Sw, X, Sx, O, M, K, Y, group, stream);
}
// Magic-I2F bias-fold variant (see header comment for numerical note).
inline cudaError_t launch_gemm_magic(const int8_t* W, const float* Sw, const int8_t* X,
                                     const float* Sx, int O, int M, int K, float* Y,
                                     int group, cudaStream_t stream) {
    return launch_gemm_group<true>(W, Sw, X, Sx, O, M, K, Y, group, stream);
}

}  // namespace s8c
}  // namespace mg
