#pragma once
// M2B v2 batched verify GEMM (M=2..16 tokens):
//   BM = 16 output rows x BN = 16 tokens x BK = 256 (one full GGUF block),
//   8 warps = 8 k32 groups of the chunk; each warp accumulates its k32 group
//   across all chunks with exact per-k32 rescale (same arithmetic contract as
//   the M=1 dp4a GEMV), then 8 partials are reduced once at the end via SMEM.
// Decode phase: 8 warps decode rows 0..7 then 8..15 with the exact M=1 lane
// mapping (lane = ib*4 + e), SMEM codebook tables, streaming loads.
// SMEM layouts are conflict-free: 16x32B swizzled A/X tiles (4 KiB each),
// [kg][row][4] Bw and [kg][token][4] Sx8, [kg][token] dx.
#include "mg/mg_fast_decode.cuh"
#include "mg/mg_fast_decode16.cuh"
#include "mg/mg_tc_attn.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace mg {
namespace fv {

constexpr int kBm = 32;
constexpr int kBn = 16;
constexpr int kBk = 256;
constexpr int kKg = 8;  // k32 groups per BK chunk

__device__ __forceinline__ int off16x32(int r, int c) {
    // r in 0..15 (row/token), c in 0..1 (16-byte chunk)
    return r * 32 + ((c ^ ((r >> 2) & 1)) << 4);
}
__device__ __forceinline__ int off16x32_sts(int r, int c) {
    return off16x32(r, c);
}

__device__ __forceinline__ void ldm4x4(uint32_t r[4], unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
__device__ __forceinline__ void mma_s8_z(int d[4], const uint32_t a[4], uint32_t b0,
                                         uint32_t b1, int z) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(z));
}

template <int QT, bool IQ2_TWO, bool NB>
struct Ver2Smem {
    static constexpr bool kOvf = (QT == T_Q3_K);
    static constexpr bool kHasA2 = IQ2_TWO || kOvf;
    static constexpr int kA = 0;
    static constexpr int kX = kA + 8192;
    static constexpr int kA2 = kX + 4096;
    static constexpr int kAw = kA2 + (kHasA2 ? 8192 : 0);
    static constexpr int kA2w = kAw + 1024;
    static constexpr int kDx = kA2w + (IQ2_TWO ? 1024 : 0);
    static constexpr int kBw = kDx + 512;
    static constexpr int kSx = kBw + (NB ? 4096 : 0);
    static constexpr int kRed = 8 * kBm * kBn * 4;  // 16384
    static constexpr int kTabRaw = kSx + (NB ? 2048 : 0);
    static constexpr int kTab = (kTabRaw > kRed) ? kTabRaw : kRed;
    static constexpr int kBytes = kTab + fd::kTabBytes<QT>();
};

template <int QT, bool IQ2_TWO, bool NB>
__global__ void __launch_bounds__(256, 2) gemm_s8_ver2_kernel(
    const uint8_t* __restrict__ W, int64_t rb, int O, int T, int K,
    const int8_t* __restrict__ qx, const float* __restrict__ dx,
    const float* __restrict__ sx8, float* __restrict__ Y) {
    using SM = Ver2Smem<QT, IQ2_TWO, NB>;
    extern __shared__ __align__(16) uint8_t smem[];
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int o0 = int(blockIdx.x) * kBm;
    const int nbk = K >> 8;
    constexpr int kStepBytes =
        (256 / int(type_block_elems(QT))) * int(type_block_bytes(QT));
    uint8_t* smA = smem + SM::kA;
    uint8_t* smX = smem + SM::kX;
    uint8_t* smA2 = smem + SM::kA2;
    float* smAw = reinterpret_cast<float*>(smem + SM::kAw);
    float* smA2w = reinterpret_cast<float*>(smem + SM::kA2w);
    float* smDx = reinterpret_cast<float*>(smem + SM::kDx);
    float* smBw = reinterpret_cast<float*>(smem + SM::kBw);
    float* smSx = reinterpret_cast<float*>(smem + SM::kSx);
    uint8_t* stab = smem + SM::kTab;
    const unsigned sm_base = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    if constexpr (fd::kTabBytes<QT>() > 0) {
        fd::load_tables_smem<QT>(stab);
        __syncthreads();
    }
    // Lane-16 decode: lanes 0..15 / 16..31 decode two rows per call, two
    // calls cover the CTA's 4 rows per warp: rows warp + rsel*16 + p*8.
    const int l16 = lane & 15;
    const int rsel = lane >> 4;
    const int ib = l16 >> 1;
    const int half = l16 & 1;
    int row_p[2];
    const uint8_t* rp0;
    const uint8_t* rp1;
    {
        const int r0 = warp + rsel * 16;
        const int r1 = r0 + 8;
        row_p[0] = r0;
        row_p[1] = r1;
        rp0 = W + uint64_t(o0 + ((o0 + r0 < O) ? r0 : 0)) * uint64_t(rb);
        rp1 = W + uint64_t(o0 + ((o0 + r1 < O) ? r1 : 0)) * uint64_t(rb);
    }
    const unsigned sm_off_a0 =
        unsigned(SM::kA + ib * 1024 + off16x32(row_p[0], half));
    const unsigned sm_off_a1 = sm_off_a0 + 256u;
    const unsigned sm_off_a20 =
        unsigned(SM::kA2 + ib * 1024 + off16x32(row_p[0], half));
    const unsigned sm_off_a21 = sm_off_a20 + 256u;
    const int aw_base = row_p[0] * kKg + ib;
    const int bw_base = (ib * kBm + row_p[0]) * 4 + 2 * half;
    const int arl = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ach = (lane >> 4) & 1;
    const unsigned sm_x_ld = unsigned(SM::kX + warp * 512 + off16x32(arl, ach));
    const unsigned sm_a0_ld = unsigned(SM::kA + warp * 1024 + off16x32(arl, ach));
    const unsigned sm_a1_ld = unsigned(SM::kA + warp * 1024 + 16 * 32 + off16x32(arl, ach));
    const unsigned sm_a20_ld = unsigned(SM::kA2 + warp * 1024 + off16x32(arl, ach));
    const unsigned sm_a21_ld =
        unsigned(SM::kA2 + warp * 1024 + 16 * 32 + off16x32(arl, ach));
    const int x_t = tid >> 4;
    const int x_ch16 = tid & 15;
    const int x_kg = x_ch16 >> 1;
    const int x_cl = x_ch16 & 1;
    const int8_t* xsrc = qx + size_t(x_t < T ? x_t : 0) * size_t(K) + x_ch16 * 16;
    const unsigned xdst_base =
        sm_base + unsigned(SM::kX + x_kg * 512 + off16x32(x_t, x_cl));
    float* dx_dst = smDx + (tid < 128 ? ((tid & 7) * kBn + (tid >> 3)) : 0);
    const float* dx_src = (tid < 128) ? (dx + size_t(tid >> 3) * (K >> 5) + (tid & 7)) : nullptr;
    float* const sx_dst0 = smSx + ((tid & 3) + (((tid >> 2) & 7) * kBn + (tid >> 5)) * 4);
    float* const sx_dst1 = smSx + ((tid & 3) + (((tid >> 2) & 7) * kBn + 8 + (tid >> 5)) * 4);
    const float* sx_src0 =
        sx8 + size_t(tid >> 5) * (K >> 3) + ((tid >> 2) & 7) * 4 + (tid & 3);
    const float* sx_src1 = sx_src0 + size_t(8) * (K >> 3);
    const int x_t_ok = (x_t < T);
    float acc[2][2][4];
#pragma unroll
    for (int rg = 0; rg < 2; ++rg)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[rg][j][q] = 0.f;

    for (int c = 0; c < nbk; ++c) {
        // ---- lane-16 decode: 2 calls x 2 rows ----
        {
            fd::Lane16 d0, d1;
            uint4 q2a = make_uint4(0, 0, 0, 0), q2b = make_uint4(0, 0, 0, 0);
            if constexpr (IQ2_TWO) {
                fd::decode_lane16_iq2split<QT, true, true>(rp0, stab, ib, half, d0, q2a);
                fd::decode_lane16_iq2split<QT, true, true>(rp1, stab, ib, half, d1, q2b);
            } else {
                fd::decode_lane16<QT, true, true>(rp0, stab, ib, half, d0);
                fd::decode_lane16<QT, true, true>(rp1, stab, ib, half, d1);
            }
            *reinterpret_cast<uint4*>(smem + sm_off_a0) = d0.w;
            *reinterpret_cast<uint4*>(smem + sm_off_a1) = d1.w;
            if constexpr (SM::kHasA2) {
                if constexpr (IQ2_TWO) {
                    *reinterpret_cast<uint4*>(smem + sm_off_a20) = q2a;
                    *reinterpret_cast<uint4*>(smem + sm_off_a21) = q2b;
                } else {
                    uint4 ma, mb;
                    {
                        uint32_t m[4] = {0, 0, 0, 0};
#pragma unroll
                        for (int j = 0; j < 4; ++j)
#pragma unroll
                            for (int k = 0; k < 4; ++k)
                                m[j] |= ((d0.ovf >> (4 * j + k)) & 1u) << (8 * k);
                        ma = make_uint4(m[0], m[1], m[2], m[3]);
                    }
                    {
                        uint32_t m[4] = {0, 0, 0, 0};
#pragma unroll
                        for (int j = 0; j < 4; ++j)
#pragma unroll
                            for (int k = 0; k < 4; ++k)
                                m[j] |= ((d1.ovf >> (4 * j + k)) & 1u) << (8 * k);
                        mb = make_uint4(m[0], m[1], m[2], m[3]);
                    }
                    *reinterpret_cast<uint4*>(smem + sm_off_a20) = ma;
                    *reinterpret_cast<uint4*>(smem + sm_off_a21) = mb;
                }
            }
            if (half == 0) {
                smAw[aw_base] = d0.A;
                smAw[aw_base + 64] = d1.A;
                if constexpr (IQ2_TWO) {
                    smA2w[aw_base] = d0.A2;
                    smA2w[aw_base + 64] = d1.A2;
                }
            }
            if constexpr (NB) {
                smBw[bw_base] = d0.B0;
                smBw[bw_base + 1] = d0.B1;
                smBw[bw_base + 32] = d1.B0;
                smBw[bw_base + 33] = d1.B1;
            }
        }
        // ---- stage activation X (cp.async), dx, sx8 ----
        tca::cp16s(xdst_base, xsrc, x_t_ok ? 16 : 0);
        tca::cpcommit();
        if (tid < 128) *dx_dst = dx_src ? *dx_src : 0.f;
        if constexpr (NB) {
            *sx_dst0 = *sx_src0;
            *sx_dst1 = *sx_src1;
        }
        tca::cpwait<0>();
        __syncthreads();
        // ---- MMA: this warp's k32 group for 2 row groups ----
        {
            const int kg = warp;
            uint32_t bf[4];
            ldm4x4(bf, sm_base + sm_x_ld);
            const float2 dt0 = *reinterpret_cast<const float2*>(&smDx[kg * kBn + 2 * t4]);
            const float2 dt1 = *reinterpret_cast<const float2*>(&smDx[kg * kBn + 8 + 2 * t4]);
            uint32_t af[2][4];
            ldm4x4(af[0], sm_base + sm_a0_ld);
            ldm4x4(af[1], sm_base + sm_a1_ld);
#pragma unroll
            for (int rg = 0; rg < 2; ++rg) {
                int tmp[2][4];
                mma_s8_z(tmp[0], af[rg], bf[0], bf[2], 0);
                mma_s8_z(tmp[1], af[rg], bf[1], bf[3], 0);
                const float aw_g = smAw[(rg * 16 + g) * kKg + kg];
                const float aw_h = smAw[(rg * 16 + g + 8) * kKg + kg];
                const float s00 = aw_g * dt0.x, s01 = aw_g * dt0.y;
                const float s10 = aw_h * dt0.x, s11 = aw_h * dt0.y;
                const float u00 = aw_g * dt1.x, u01 = aw_g * dt1.y;
                const float u10 = aw_h * dt1.x, u11 = aw_h * dt1.y;
                acc[rg][0][0] = fmaf(float(tmp[0][0]), s00, acc[rg][0][0]);
                acc[rg][0][1] = fmaf(float(tmp[0][1]), s01, acc[rg][0][1]);
                acc[rg][0][2] = fmaf(float(tmp[0][2]), s10, acc[rg][0][2]);
                acc[rg][0][3] = fmaf(float(tmp[0][3]), s11, acc[rg][0][3]);
                acc[rg][1][0] = fmaf(float(tmp[1][0]), u00, acc[rg][1][0]);
                acc[rg][1][1] = fmaf(float(tmp[1][1]), u01, acc[rg][1][1]);
                acc[rg][1][2] = fmaf(float(tmp[1][2]), u10, acc[rg][1][2]);
                acc[rg][1][3] = fmaf(float(tmp[1][3]), u11, acc[rg][1][3]);
                if constexpr (SM::kHasA2) {
                    uint32_t af2[4];
                    ldm4x4(af2, sm_base + (rg == 0 ? sm_a20_ld : sm_a21_ld));
                    int t2[2][4];
                    mma_s8_z(t2[0], af2, bf[0], bf[2], 0);
                    mma_s8_z(t2[1], af2, bf[1], bf[3], 0);
                    const float a2_g = IQ2_TWO ? smA2w[(rg * 16 + g) * kKg + kg] : aw_g;
                    const float a2_h = IQ2_TWO ? smA2w[(rg * 16 + g + 8) * kKg + kg] : aw_h;
                    const float w00 = a2_g * dt0.x, w01 = a2_g * dt0.y;
                    const float w10 = a2_h * dt0.x, w11 = a2_h * dt0.y;
                    const float v00 = a2_g * dt1.x, v01 = a2_g * dt1.y;
                    const float v10 = a2_h * dt1.x, v11 = a2_h * dt1.y;
                    acc[rg][0][0] = fmaf(float(t2[0][0]), w00, acc[rg][0][0]);
                    acc[rg][0][1] = fmaf(float(t2[0][1]), w01, acc[rg][0][1]);
                    acc[rg][0][2] = fmaf(float(t2[0][2]), w10, acc[rg][0][2]);
                    acc[rg][0][3] = fmaf(float(t2[0][3]), w11, acc[rg][0][3]);
                    acc[rg][1][0] = fmaf(float(t2[1][0]), v00, acc[rg][1][0]);
                    acc[rg][1][1] = fmaf(float(t2[1][1]), v01, acc[rg][1][1]);
                    acc[rg][1][2] = fmaf(float(t2[1][2]), v10, acc[rg][1][2]);
                    acc[rg][1][3] = fmaf(float(t2[1][3]), v11, acc[rg][1][3]);
                }
                if constexpr (NB) {
                    const float4 bw_g = *reinterpret_cast<const float4*>(
                        &smBw[((kg * kBm) + (rg * 16 + g)) * 4]);
                    const float4 bw_h = *reinterpret_cast<const float4*>(
                        &smBw[((kg * kBm) + (rg * 16 + g + 8)) * 4]);
                    const int t0 = 2 * t4, t1 = t0 + 1, t2i = 8 + t0, t3 = t2i + 1;
                    const float4 sx0 =
                        *reinterpret_cast<const float4*>(&smSx[(kg * kBn + t0) * 4]);
                    const float4 sx1 =
                        *reinterpret_cast<const float4*>(&smSx[(kg * kBn + t1) * 4]);
                    const float4 sx2 =
                        *reinterpret_cast<const float4*>(&smSx[(kg * kBn + t2i) * 4]);
                    const float4 sx3 =
                        *reinterpret_cast<const float4*>(&smSx[(kg * kBn + t3) * 4]);
                    auto dot4 = [](float4 b, float4 s) {
                        return fmaf(b.x, s.x, fmaf(b.y, s.y, fmaf(b.z, s.z, b.w * s.w)));
                    };
                    acc[rg][0][0] = fmaf(-1.f, dot4(bw_g, sx0), acc[rg][0][0]);
                    acc[rg][0][1] = fmaf(-1.f, dot4(bw_g, sx1), acc[rg][0][1]);
                    acc[rg][0][2] = fmaf(-1.f, dot4(bw_h, sx0), acc[rg][0][2]);
                    acc[rg][0][3] = fmaf(-1.f, dot4(bw_h, sx1), acc[rg][0][3]);
                    acc[rg][1][0] = fmaf(-1.f, dot4(bw_g, sx2), acc[rg][1][0]);
                    acc[rg][1][1] = fmaf(-1.f, dot4(bw_g, sx3), acc[rg][1][1]);
                    acc[rg][1][2] = fmaf(-1.f, dot4(bw_h, sx2), acc[rg][1][2]);
                    acc[rg][1][3] = fmaf(-1.f, dot4(bw_h, sx3), acc[rg][1][3]);
                }
            }
        }
        __syncthreads();
        rp0 += kStepBytes;
        rp1 += kStepBytes;
        xsrc += 256;
        if (tid < 128) dx_src += 8;
        if constexpr (NB) {
            sx_src0 += 32;
            sx_src1 += 32;
        }
    }
    // ---- reduce 8 warp partials (red = smem[0..16383]) ----
    float* red = reinterpret_cast<float*>(smem);
    {
        const int t0 = 2 * t4, t1 = t0 + 1, t2i = 8 + t0, t3 = t2i + 1;
        auto st = [&](int row, int tok, float v) { red[(warp * kBm + row) * kBn + tok] = v; };
#pragma unroll
        for (int rg = 0; rg < 2; ++rg) {
            const int r0 = rg * 16 + g;
            st(r0, t0, acc[rg][0][0]);
            st(r0, t1, acc[rg][0][1]);
            st(r0 + 8, t0, acc[rg][0][2]);
            st(r0 + 8, t1, acc[rg][0][3]);
            st(r0, t2i, acc[rg][1][0]);
            st(r0, t3, acc[rg][1][1]);
            st(r0 + 8, t2i, acc[rg][1][2]);
            st(r0 + 8, t3, acc[rg][1][3]);
        }
    }
    __syncthreads();
    {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 256;
            const int row = idx >> 4;
            const int tok = idx & 15;
            if (tok < T && (o0 + row) < O) {
                float s = 0.f;
#pragma unroll
                for (int w = 0; w < 8; ++w) s += red[(w * kBm + row) * kBn + tok];
                Y[size_t(tok) * size_t(O) + size_t(o0 + row)] = s;
            }
        }
    }
}

template <int QT>
void launch_ver2_t(const uint8_t* W, int64_t N, int64_t K, int T, const int8_t* qx,
                   const float* dx, const float* sx8, float* y, cudaStream_t stream) {
    constexpr bool kIQ2 = s8::Trait<QT>::kIq2;
    constexpr bool kNB = s8::Trait<QT>::kNB > 0;
    const int64_t rb = int64_t(row_bytes(QT, uint64_t(K)));
    const int smem = Ver2Smem<QT, kIQ2, kNB>::kBytes;
    const int blocks = int((N + kBm - 1) / kBm);
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(gemm_s8_ver2_kernel<QT, kIQ2, kNB>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        cudaFuncSetAttribute(gemm_s8_ver2_kernel<QT, kIQ2, kNB>,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
        attr_set = true;
    }
    gemm_s8_ver2_kernel<QT, kIQ2, kNB><<<blocks, 256, smem, stream>>>(
        W, rb, int(N), T, int(K), qx, dx, sx8, y);
}

}  // namespace fv
}  // namespace mg
