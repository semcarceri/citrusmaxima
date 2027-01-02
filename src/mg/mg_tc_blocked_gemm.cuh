#pragma once
// M2A production prefill GEMM: blocked-layout FP16 Tensor-Core GEMM with
// FP32 accumulation (mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32).
//
// Hardware note (measured Step 0 on RTX A5000 Laptop, GA104 sm_86, locked
// 1335 MHz): mma.m16n8k16.row.col.f16.f16.f16.f16 (HMMA.16816.F16) peaks at
// 65.36 TFLOPS and mma.m16n8k16.row.col.f32.f16.f16.f32 (HMMA.16816.F32)
// peaks at 64.60 TFLOPS (INT8 IMMA: 130.21 TOPS). GA10x full FP16 rate is
// 1024 FLOP/SM/clk and this workstation SKU is not FP32-accum-clamped, so
// FP16-accumulate has no throughput advantage; FP32-accumulate is exact.
//
// Tile BM=128 (O rows) x BN=256 (tokens) x BK=32, 8 warps arranged
// 4 m32-groups x 2 n128-groups, 3-stage cp.async, 72 KiB dynamic SMEM,
// 1 CTA/SM, 0 spills (measured 53.0-54.1 TFLOPS on [19968x6656]x8192,
// [6656x19968]x8192 and [6656x4096]x8192).
//
// Blocked input layouts (written directly by dequant/norm kernels):
//   Wblk[ceil(O/128)][K/32][128][32]  half (contiguous 128x32 tiles)
//   Xblk[ceil(M/256)][K/32][256][32]  half (contiguous 256x32 tiles)
// Output Y[M][O] float row-major.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace mg {
namespace blk {

constexpr int kBM = 128;
constexpr int kBN = 256;
constexpr int kBK = 32;
constexpr int kSmemA = kBM * kBK * 2;              // 8192 B
constexpr int kSmemB = kBN * kBK * 2;              // 16384 B
constexpr int kSmemStage = kSmemA + kSmemB;        // 24576 B
constexpr int kSmem = 3 * kSmemStage;              // 73728 B (72 KiB)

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
__device__ __forceinline__ void mma32(float c[4], const uint32_t a[4], uint32_t b0,
                                      uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// 8-half chunk index c (0..3) swizzled within a 32-half row (32 B XOR pattern).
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

__global__ void __launch_bounds__(256, 1) gemm_kernel(
    const uint16_t* __restrict__ Wblk, const uint16_t* __restrict__ Xblk, int O, int M,
    int K, float* __restrict__ Y, int GO, int GM) {
    constexpr int kMT = 2;       // m16 tiles per warp
    constexpr int kNT = 16;      // n8 tiles per warp (128 tokens)
    constexpr int kPairs = 8;    // pairs of n8 tiles (16 tokens each)
    constexpr int kHG = 4;       // ldmatrix hoist group (pairs)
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
    constexpr int kChunksA = 2;  // (128*32)/8/256
    constexpr int kChunksB = 4;  // (256*32)/8/256
    const uint16_t* Abase = Wblk + size_t(si.ot) * size_t(nbk) * 4096;
    const uint16_t* Bbase = Xblk + size_t(si.mt) * size_t(nbk) * 8192;
    const uint16_t* asrc = Abase;
    const uint16_t* bsrc = Bbase;
    const unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    auto issue = [&](int st) {
        const unsigned sa = sm + unsigned(st) * kSmemStage;
        const unsigned sb = sa + kSmemA;
#pragma unroll
        for (int i = 0; i < kChunksA; ++i) {
            const int c = tid + i * 256;
            const int row = c >> 2;
            const int ch = c & 3;
            cp16s(sa + unsigned(off32(row, ch)) * 2u, asrc + c * 8, 16);
        }
#pragma unroll
        for (int i = 0; i < kChunksB; ++i) {
            const int c = tid + i * 256;
            const int row = c >> 2;
            const int ch = c & 3;
            cp16s(sb + unsigned(off32(row, ch)) * 2u, bsrc + c * 8, 16);
        }
        asrc += 4096;
        bsrc += 8192;
    };
    issue(0);
    cpcommit();
    if (nbk > 1) {
        issue(1);
        cpcommit();
    }
    const int ar = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ac = (lane >> 4) & 1;
    const int br = (lane & 7) + ((lane >> 4) & 1) * 8;
    const int bc = (lane >> 3) & 1;
    const int mg = warp >> 1;
    const int ng = warp & 1;
    float acc[kMT][kNT][4];
#pragma unroll
    for (int mt = 0; mt < kMT; ++mt)
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[mt][nt][q] = 0.f;
    int aO[2][kMT];
    int bO[2][kPairs];
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        aO[s][0] = off32(mg * 32 + ar, ac + s * 2);
        aO[s][1] = off32(mg * 32 + 16 + ar, ac + s * 2);
#pragma unroll
        for (int pair = 0; pair < kPairs; ++pair)
            bO[s][pair] = off32(ng * 128 + pair * 16 + br, bc + s * 2);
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
            uint32_t a0[4], a1[4];
            ldm4s(a0, sa + unsigned(aO[s][0]) * 2u);
            ldm4s(a1, sa + unsigned(aO[s][1]) * 2u);
#pragma unroll
            for (int pg = 0; pg < kPairs; pg += kHG) {
                uint32_t b[kHG][4];
#pragma unroll
                for (int q = 0; q < kHG; ++q)
                    ldm4s(b[q], sb + unsigned(bO[s][pg + q]) * 2u);
#pragma unroll
                for (int q = 0; q < kHG; ++q) {
                    const int nt0 = (pg + q) * 2;
                    mma32(acc[0][nt0], a0, b[q][0], b[q][1]);
                    mma32(acc[0][nt0 + 1], a0, b[q][2], b[q][3]);
                    mma32(acc[1][nt0], a1, b[q][0], b[q][1]);
                    mma32(acc[1][nt0 + 1], a1, b[q][2], b[q][3]);
                }
            }
        }
        if (kb + 2 < nbk) {
            issue((kb + 2) % 3);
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
            ob[(2 * t4) * 16 + g] = acc[mt][nt][0];
            ob[(2 * t4 + 1) * 16 + g] = acc[mt][nt][1];
            ob[(2 * t4) * 16 + g + 8] = acc[mt][nt][2];
            ob[(2 * t4 + 1) * 16 + g + 8] = acc[mt][nt][3];
            __syncwarp();
            const int tl = lane >> 2;
            const int roff = (lane & 3) * 4;
            const int tok = m0 + ng * 128 + nt * 8 + tl;
            const int gr = o0 + mg * 32 + mt * 16 + roff;
            if (tok < M && gr < O) {
                const float4 v = *reinterpret_cast<const float4*>(ob + tl * 16 + roff);
                *reinterpret_cast<float4*>(Y + size_t(tok) * size_t(O) + size_t(gr)) = v;
            }
            __syncwarp();
        }
}

inline int ceil_div(int a, int b) { return (a + b - 1) / b; }
// Required buffer sizes in half elements.
inline size_t blocked_w_halves(int O, int K) {
    return size_t(ceil_div(O, kBM)) * size_t(kBM) * size_t(K);
}
inline size_t blocked_x_halves(int M, int K) {
    return size_t(ceil_div(M, kBN)) * size_t(kBN) * size_t(K);
}

inline cudaError_t launch_gemm(const uint16_t* Wblk, const uint16_t* Xblk, int O, int M,
                               int K, float* Y, cudaStream_t stream) {
    if (M <= 0 || O <= 0 || K <= 0) return cudaSuccess;
    if ((K & 31) != 0) return cudaErrorInvalidValue;
    static bool attr_set = false;
    if (!attr_set) {
        cudaError_t e = cudaFuncSetAttribute(gemm_kernel,
                                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             kSmem);
        if (e != cudaSuccess) return e;
        attr_set = true;
    }
    const int no = ceil_div(O, kBM);
    const int nm = ceil_div(M, kBN);
    int GM = nm < 8 ? nm : 8;
    if (GM < 1) GM = 1;
    int GO = 48 / GM;
    if (GO < 1) GO = 1;
    if (GO > no) GO = no;
    const int grid = ceil_div(no, GO) * ceil_div(nm, GM) * GO * GM;
    gemm_kernel<<<grid, 256, kSmem, stream>>>(Wblk, Xblk, O, M, K, Y, GO, GM);
    return cudaGetLastError();
}

}  // namespace blk
}  // namespace mg
