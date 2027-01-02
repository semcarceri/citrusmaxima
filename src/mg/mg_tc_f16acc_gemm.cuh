#pragma once
// Diagnostic A/B path requested for M2A: FP16-accumulate Tensor-Core GEMM
// (mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16) with periodic FP32
// flush (K_flush = 64 default, 32/128 selectable).
//
// Step 0 measurement on the target RTX A5000 Laptop (GA104 sm_86, locked
// 1335 MHz) showed HMMA.16816.F16 peaks at 65.36 TFLOPS, equal to
// HMMA.16816.F32 (64.60 TFLOPS), i.e. no 2x FP16-accumulate throughput on
// this GPU. This path therefore delivers no throughput win over the exact
// FP32-accumulate production kernel (mg_tc_blocked_gemm.cuh), adds flush
// instructions and FP16 partial-sum rounding; it is kept selectable
// (--prefill-f16acc) and quality-gated for the M2A audit only.
//
// Tile BM=128 (O rows) x BN=128 (tokens) x BK=32, 8 warps (4 m32 x 2 n64),
// 3-stage cp.async, 48 KiB SMEM, 1 CTA/SM, 0 spills. Inputs use the same
// blocked layouts as mg_tc_blocked_gemm.cuh (Wblk 128x32 tiles, Xblk 256x32
// tiles; this kernel reads the two 128-row halves of each 256x32 tile).
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "mg/mg_tc_blocked_gemm.cuh"

namespace mg {
namespace f16acc {

constexpr int kBM = 128;
constexpr int kBN = 128;
constexpr int kBK = 32;
constexpr int kSmemA = kBM * kBK * 2;          // 8192 B
constexpr int kSmemB = kBN * kBK * 2;          // 8192 B
constexpr int kSmemStage = kSmemA + kSmemB;    // 16384 B
constexpr int kSmem = 3 * kSmemStage;          // 49152 B

__device__ __forceinline__ void cp16s(unsigned sdst, const void* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sdst), "l"(src),
                 "r"(bytes));
}
__device__ __forceinline__ void cpcommit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cpwait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
__device__ __forceinline__ void ldm4s(uint32_t r[4], unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
__device__ __forceinline__ void mma_f16acc(uint32_t& d0, uint32_t& d1, const uint32_t a[4],
                                           uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ int off32(int r, int c) {
    return r * 32 + ((c ^ ((r >> 1) & 3)) << 3);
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

template <int KF>
__global__ void __launch_bounds__(256, 1) f16acc_gemm_kernel(
    const uint16_t* __restrict__ Wblk, const uint16_t* __restrict__ Xblk, int O, int M,
    int K, float* __restrict__ Y, int GO, int GM) {
    constexpr int kMT = 2;
    constexpr int kNT = 8;
    extern __shared__ __align__(16) uint8_t smem[];
    const int no = (O + kBM - 1) / kBM;
    const int nm = (M + kBN - 1) / kBN;
    const TileInfo si = map_cta(int(blockIdx.x), no, nm, GO, GM);
    if (!si.ok) return;
    const int o0 = si.ot * kBM;
    const int m0 = si.mt * kBN;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nbk = K / kBK;
    const uint16_t* Abase = Wblk + size_t(si.ot) * size_t(nbk) * 4096;
    const int mt256 = si.mt >> 1;
    const int halfOff = (si.mt & 1) * 4096;  // 128 rows inside 256-row Xblk tile
    const uint16_t* Bbase =
        Xblk + size_t(mt256) * size_t(nbk) * 8192 + size_t(halfOff);
    const unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    auto issue = [&](int st, int kb) {
        const unsigned sa = sm + unsigned(st) * kSmemStage;
        const unsigned sb = sa + kSmemA;
        const uint16_t* asrc = Abase + size_t(kb) * 4096;
        const uint16_t* bsrc = Bbase + size_t(kb) * 8192;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int c = tid + i * 256;
            const int row = c >> 2;
            const int ch = c & 3;
            cp16s(sa + unsigned(off32(row, ch)) * 2u, asrc + c * 8, 16);
            cp16s(sb + unsigned(off32(row, ch)) * 2u, bsrc + c * 8, 16);
        }
    };
    issue(0, 0);
    cpcommit();
    if (nbk > 1) {
        issue(1, 1);
        cpcommit();
    }
    const int ar = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ac = (lane >> 4) & 1;
    const int br = (lane & 7) + ((lane >> 4) & 1) * 8;
    const int bc = (lane >> 3) & 1;
    const int mg = warp >> 1;
    const int ng = warp & 1;
    uint32_t hacc[kMT][kNT][2];
    float facc[kMT][kNT][4];
#pragma unroll
    for (int mt = 0; mt < kMT; ++mt)
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
            hacc[mt][nt][0] = 0;
            hacc[mt][nt][1] = 0;
#pragma unroll
            for (int q = 0; q < 4; ++q) facc[mt][nt][q] = 0.f;
        }
    int aO[2][kMT];
    int bO[2][4];
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        aO[s][0] = off32(mg * 32 + ar, ac + s * 2);
        aO[s][1] = off32(mg * 32 + 16 + ar, ac + s * 2);
#pragma unroll
        for (int pair = 0; pair < 4; ++pair)
            bO[s][pair] = off32(ng * 64 + pair * 16 + br, bc + s * 2);
    }
#pragma unroll 1
    for (int kb = 0; kb < nbk; ++kb) {
        if (kb + 1 < nbk) cpwait<1>(); else cpwait<0>();
        __syncthreads();
        const int st = kb % 3;
        const unsigned sa = sm + unsigned(st) * kSmemStage;
        const unsigned sb = sa + kSmemA;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            uint32_t a0[4], a1[4], b[4][4];
            ldm4s(a0, sa + unsigned(aO[s][0]) * 2u);
            ldm4s(a1, sa + unsigned(aO[s][1]) * 2u);
#pragma unroll
            for (int pair = 0; pair < 4; ++pair)
                ldm4s(b[pair], sb + unsigned(bO[s][pair]) * 2u);
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const int nt0 = pair * 2;
                mma_f16acc(hacc[0][nt0][0], hacc[0][nt0][1], a0, b[pair][0], b[pair][1]);
                mma_f16acc(hacc[0][nt0 + 1][0], hacc[0][nt0 + 1][1], a0, b[pair][2],
                           b[pair][3]);
                mma_f16acc(hacc[1][nt0][0], hacc[1][nt0][1], a1, b[pair][0], b[pair][1]);
                mma_f16acc(hacc[1][nt0 + 1][0], hacc[1][nt0 + 1][1], a1, b[pair][2],
                           b[pair][3]);
            }
        }
        if ((((kb + 1) & (KF - 1)) == 0) || kb + 1 == nbk) {
#pragma unroll
            for (int mt = 0; mt < kMT; ++mt)
#pragma unroll
                for (int nt = 0; nt < kNT; ++nt) {
                    const float2 v0 = __half22float2(
                        *reinterpret_cast<const __half2*>(&hacc[mt][nt][0]));
                    const float2 v1 = __half22float2(
                        *reinterpret_cast<const __half2*>(&hacc[mt][nt][1]));
                    facc[mt][nt][0] += v0.x;
                    facc[mt][nt][1] += v0.y;
                    facc[mt][nt][2] += v1.x;
                    facc[mt][nt][3] += v1.y;
                    hacc[mt][nt][0] = 0;
                    hacc[mt][nt][1] = 0;
                }
        }
        if (kb + 2 < nbk) {
            issue((kb + 2) % 3, kb + 2);
            cpcommit();
        }
    }
    __syncthreads();
    float* ob = reinterpret_cast<float*>(smem) + size_t(warp) * 128;
    const int g = lane >> 2;
    const int t4 = lane & 3;
#pragma unroll
    for (int mt = 0; mt < kMT; ++mt)
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
            ob[(2 * t4) * 16 + g] = facc[mt][nt][0];
            ob[(2 * t4 + 1) * 16 + g] = facc[mt][nt][1];
            ob[(2 * t4) * 16 + g + 8] = facc[mt][nt][2];
            ob[(2 * t4 + 1) * 16 + g + 8] = facc[mt][nt][3];
            __syncwarp();
            const int tl = lane >> 2;
            const int roff = (lane & 3) * 4;
            const int tok = m0 + ng * 64 + nt * 8 + tl;
            const int gr = o0 + mg * 32 + mt * 16 + roff;
            if (tok < M && gr < O) {
                const float4 v = *reinterpret_cast<const float4*>(ob + tl * 16 + roff);
                *reinterpret_cast<float4*>(Y + size_t(tok) * size_t(O) + size_t(gr)) = v;
            }
            __syncwarp();
        }
}

template <int KF>
cudaError_t launch_kf(const uint16_t* Wblk, const uint16_t* Xblk, int O, int M, int K,
                      float* Y, cudaStream_t stream) {
    static bool attr_set = false;
    if (!attr_set) {
        cudaError_t e = cudaFuncSetAttribute(
            f16acc_gemm_kernel<KF>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
        if (e != cudaSuccess) return e;
        attr_set = true;
    }
    const int no = blk::ceil_div(O, kBM);
    const int nm = blk::ceil_div(M, kBN);
    int GM = nm < 8 ? nm : 8;
    if (GM < 1) GM = 1;
    int GO = 48 / GM;
    if (GO < 1) GO = 1;
    if (GO > no) GO = no;
    const int grid = blk::ceil_div(no, GO) * blk::ceil_div(nm, GM) * GO * GM;
    f16acc_gemm_kernel<KF><<<grid, 256, kSmem, stream>>>(Wblk, Xblk, O, M, K, Y, GO, GM);
    return cudaGetLastError();
}

// k_flush: number of K elements accumulated in fp16 before flushing to fp32
// (must be 32, 64 or 128; default 64).
inline cudaError_t launch_gemm(const uint16_t* Wblk, const uint16_t* Xblk, int O, int M,
                               int K, float* Y, int k_flush, cudaStream_t stream) {
    if (M <= 0 || O <= 0 || K <= 0) return cudaSuccess;
    if ((K & 31) != 0) return cudaErrorInvalidValue;
    if (k_flush == 64) return launch_kf<2>(Wblk, Xblk, O, M, K, Y, stream);
    if (k_flush == 32) return launch_kf<1>(Wblk, Xblk, O, M, K, Y, stream);
    if (k_flush == 128) return launch_kf<4>(Wblk, Xblk, O, M, K, Y, stream);
    return cudaErrorInvalidValue;
}

}  // namespace f16acc
}  // namespace mg
