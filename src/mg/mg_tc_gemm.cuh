#pragma once
// FP16 tensor-core GEMM for the Muse Glimmer prefill/head path.
// Adapted from CitrusMaxima's own m5_prefill_gemm_v5.cuh (same project):
// BM=128 output rows x BN=128 tokens x BK=32, 8 warps (4x2), 3-stage XOR
// swizzled cp.async pipeline, 49,152 B SMEM -> 2 CTAs/SM on sm_86.
// Y[M,O] (f32) = X[M,K] (f16) @ W[O,K]^T (f16).
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace mg {
namespace tcg {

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
__device__ __forceinline__ void mma_m16n8k16(float c[4], const uint32_t a[4], uint32_t b0,
                                             uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ int off32(int r, int c) {
    return r * 32 + ((c ^ ((r >> 1) & 3)) << 3);
}

constexpr int kSmemA = 128 * 32 * 2;  // 8192 B
constexpr int kSmemB = 128 * 32 * 2;
constexpr int kSmem = 3 * (kSmemA + kSmemB);  // 49152 B -> 2 CTAs/SM

struct SwzInfo {
    int o0, m0;
    bool ok;
};

__device__ __forceinline__ SwzInfo map_cta(int bid, int no, int nm, int GO, int GM) {
    SwzInfo s;
    s.ok = false;
    s.o0 = s.m0 = 0;
    const int nsm = (nm + GM - 1) / GM;
    const int st = bid / (GO * GM);
    const int rem = bid - st * (GO * GM);
    const int sto = st / nsm;
    const int stm = st - sto * nsm;
    const int ot = sto * GO + rem / GM;
    const int mt = stm * GM + rem % GM;
    if (ot >= no || mt >= nm) return s;
    s.o0 = ot * 128;
    s.m0 = mt * 128;
    s.ok = true;
    return s;
}

// Per-warp f32 transpose buffer reused from smem base (matches v5).
__device__ __forceinline__ void epilogue_f32(uint8_t* smem, int warp, int lane, int o0,
                                             int m0, int O, int M, int row_base,
                                             int tok_base, float* Y, float acc[2][8][4]) {
    float* ob = reinterpret_cast<float*>(smem) + size_t(warp) * 128;
    const int g = lane >> 2;
    const int t4 = lane & 3;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            ob[(2 * t4) * 16 + g] = acc[mt][nt][0];
            ob[(2 * t4 + 1) * 16 + g] = acc[mt][nt][1];
            ob[(2 * t4) * 16 + g + 8] = acc[mt][nt][2];
            ob[(2 * t4 + 1) * 16 + g + 8] = acc[mt][nt][3];
            __syncwarp();
            const int tl = lane >> 2;
            const int roff = (lane & 3) * 4;
            const int tok = m0 + tok_base + nt * 8 + tl;
            const int gr = o0 + row_base + mt * 16 + roff;
            if (tok < M && gr < O) {
                const float4 v = *reinterpret_cast<const float4*>(ob + tl * 16 + roff);
                *reinterpret_cast<float4*>(Y + size_t(tok) * size_t(O) + size_t(gr)) = v;
            }
            __syncwarp();
        }
    }
}

__global__ void __launch_bounds__(256, 2) f16_gemm_kernel(
    const uint16_t* __restrict__ W, int O, const uint16_t* __restrict__ X, int M, int K,
    float* __restrict__ Y, int GO, int GM) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int no = (O + 127) >> 7;
    const int nm = (M + 127) >> 7;
    const SwzInfo si = map_cta(int(blockIdx.x), no, nm, GO, GM);
    if (!si.ok) return;
    const int o0 = si.o0;
    const int m0 = si.m0;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nbk = K / 32;
    int aoff[2], boff[2], asz[2], bsz[2];
    const uint16_t* ap[2];
    const uint16_t* bp[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int c = tid + i * 256;
        const int row = c >> 2;
        const int ch = c & 3;
        const int grow = o0 + row;
        asz[i] = (grow < O) ? 16 : 0;
        aoff[i] = off32(row, ch);
        ap[i] = (grow < O ? W + size_t(grow) * size_t(K) : W) + ch * 8;
        const int tok = c >> 2;
        const int gtok = m0 + tok;
        bsz[i] = (gtok < M) ? 16 : 0;
        boff[i] = off32(tok, ch);
        bp[i] = (gtok < M ? X + size_t(gtok) * size_t(K) : X) + ch * 8;
    }
    const unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    auto issue = [&](int st) {
        const unsigned sa = sm + st * kSmemA;
        const unsigned sb = sm + 3 * kSmemA + st * kSmemB;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            cp16s(sa + aoff[i] * 2, ap[i], asz[i]);
            cp16s(sb + boff[i] * 2, bp[i], bsz[i]);
        }
        ap[0] += 32;
        ap[1] += 32;
        bp[0] += 32;
        bp[1] += 32;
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
    float acc[2][8][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[mt][nt][q] = 0.f;
    int aO[2][2], bO[2][4];
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        aO[s][0] = off32(mg * 32 + ar, ac + s * 2);
        aO[s][1] = off32(mg * 32 + 16 + ar, ac + s * 2);
#pragma unroll
        for (int pair = 0; pair < 4; ++pair)
            bO[s][pair] = off32(ng * 64 + pair * 16 + br, bc + s * 2);
    }
    for (int kb = 0; kb < nbk; ++kb) {
        if (kb + 1 < nbk) cpwait<1>(); else cpwait<0>();
        __syncthreads();
        const unsigned sa = sm + (kb % 3) * kSmemA;
        const unsigned sb = sm + 3 * kSmemA + (kb % 3) * kSmemB;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            uint32_t a0[4], a1[4], b[4][4];
            ldm4s(a0, sa + aO[s][0] * 2);
            ldm4s(a1, sa + aO[s][1] * 2);
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) ldm4s(b[pair], sb + bO[s][pair] * 2);
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const int nt0 = pair * 2;
                mma_m16n8k16(acc[0][nt0], a0, b[pair][0], b[pair][1]);
                mma_m16n8k16(acc[0][nt0 + 1], a0, b[pair][2], b[pair][3]);
                mma_m16n8k16(acc[1][nt0], a1, b[pair][0], b[pair][1]);
                mma_m16n8k16(acc[1][nt0 + 1], a1, b[pair][2], b[pair][3]);
            }
        }
        if (kb + 2 < nbk) {
            issue((kb + 2) % 3);
            cpcommit();
        }
    }
    __syncthreads();
    epilogue_f32(smem, warp, lane, o0, m0, O, M, mg * 32, ng * 64, Y, acc);
}

inline void super_tiles(int O, int M, int& GO, int& GM, int& grid) {
    const int no = (O + 127) / 128;
    const int nm = (M + 127) / 128;
    GM = nm < 8 ? nm : 8;
    if (GM < 1) GM = 1;
    GO = 96 / GM;
    if (GO < 1) GO = 1;
    if (GO > no) GO = no;
    if (GO < 1) GO = 1;
    const int nso = (no + GO - 1) / GO;
    const int nsm = (nm + GM - 1) / GM;
    grid = nso * nsm * GO * GM;
    if (grid < 1) grid = 1;
}

inline cudaError_t launch_f16_gemm(const uint16_t* W, int O, const uint16_t* X, int M, int K,
                                   float* Y, cudaStream_t stream) {
    if (M <= 0 || O <= 0 || K <= 0) return cudaSuccess;
    static bool attr_set = false;
    if (!attr_set) {
        cudaError_t e = cudaFuncSetAttribute(
            f16_gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
        if (e != cudaSuccess) return e;
        attr_set = true;
    }
    int GO = 12, GM = 8, grid = 1;
    super_tiles(O, M, GO, GM, grid);
    f16_gemm_kernel<<<grid, 256, kSmem, stream>>>(W, O, X, M, K, Y, GO, GM);
    return cudaGetLastError();
}

}  // namespace tcg
}  // namespace mg
