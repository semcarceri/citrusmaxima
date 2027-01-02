#pragma once
// RETIRED (M2A architectural pivot): this 320-thread warp-specialized s8
// online-decode prefill GEMM experiment spilled (160 B stack / 132 B spill
// stores+loads) and topped out at ~40 TOPS. It is NOT included by mg_gpu.cu
// or any build target; kept on disk unmodified for history only.
//
// Milestone 2A Stage 1: online-decode s8 Tensor-Core prefill GEMM
// (mma.m16n8k32.s32.s8.s8.s32) + fused q8_1 activation quantizers.
//
// Tile: BM=64 output rows x BN=128 tokens x BK=64 (2 k32 groups), 8 warps
// arranged 2 out-groups (32 rows each) x 4 token-groups (32 tokens each),
// each warp computing 2 m16 x 4 n8 tiles (8 MMAs per k32 group).
// 2-stage SMEM pipeline: A_s8 decoded on the fly from raw GGUF blocks
// (every thread decodes one 16-element piece), B_s8 cp.async prefetched,
// d_x / Sx8 / A_w / B_w staged per BK=64. <= 40 KiB SMEM / CTA -> 2 CTA/SM.
// Exact per-k32 arithmetic:
//   dot(W[o,g], x[t,g]) = (A_w*d_x)*float(acc_i32) - sum_e B_w*Sx8[e]
// (B_w stored negated in SMEM so the epilogue adds B_w*Sx8; Q3_K +128 uses
// the exact 1-bit ovf_mask correction adding A_w*d_x*q_x[j] per flagged bit;
// IQ2_XS/IQ2_S default exact hi/lo split = two MMAs, optional full-range
// single-MMA rescale controlled by IQ2_SINGLE.)
#include "mg/mg_s8_quant.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace mg {
namespace s8gemm {

__device__ __forceinline__ void cp16s(unsigned sdst, const void* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sdst),
                 "l"(src), "r"(bytes));
}
__device__ __forceinline__ void cpcommit() {
    asm volatile("cp.async.commit_group;\n" ::);
}
template <int N>
__device__ __forceinline__ void cpwait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__device__ __forceinline__ void ldm_x4(uint32_t r[4], unsigned saddr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(saddr)
        : "memory");
}

__device__ __forceinline__ void mma_s8_zero(int d[4], const uint32_t a[4],
                                            uint32_t b0, uint32_t b1, int z) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(z));
}

__device__ __forceinline__ void ldm_a_s8(uint32_t r[4], unsigned sA, int row_base,
                                         int kg, int lane) {
    const int rl = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int chunk = 2 * kg + ((lane >> 4) & 1);
    const int row = row_base + rl;
    const int phys = chunk ^ ((row >> 1) & 3);
    ldm_x4(r, sA + unsigned(row * 64 + phys * 16));
}

__device__ __forceinline__ void ldm_b_s8(uint32_t r[4], unsigned sB, int tok_base,
                                         int kg, int lane) {
    const int rl = (lane & 7) + ((lane >> 4) & 1) * 8;
    const int chunk = 2 * kg + ((lane >> 3) & 1);
    const int row = tok_base + rl;
    const int phys = chunk ^ ((row >> 1) & 3);
    ldm_x4(r, sB + unsigned(row * 64 + phys * 16));
}

__device__ __forceinline__ void ldm_b_s8_x2(uint32_t r[2], unsigned sB, int tok_base,
                                             int kg, int lane) {
    const int l16 = lane & 15;
    const int rl = l16 & 7;
    const int chunk = 2 * kg + ((l16 >> 3) & 1);
    const int row = tok_base + rl;
    const int phys = chunk ^ ((row >> 1) & 3);
    const unsigned addr = sB + unsigned(row * 64 + phys * 16);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(addr)
                 : "memory");
}

// Scale + accumulate one 16x8 int32 MMA result into 4 fp32 accumulators.
template <int NB>
__device__ __forceinline__ void scale_add4(float* acc, const int d[4], float a_lo,
                                           float a_hi, float dx0, float dx1,
                                           const float* nb_lo, const float* nb_hi,
                                           const float* sx) {
    const float s00 = a_lo * dx0;
    const float s01 = a_lo * dx1;
    const float s10 = a_hi * dx0;
    const float s11 = a_hi * dx1;
    acc[0] = fmaf(float(d[0]), s00, acc[0]);
    acc[1] = fmaf(float(d[1]), s01, acc[1]);
    acc[2] = fmaf(float(d[2]), s10, acc[2]);
    acc[3] = fmaf(float(d[3]), s11, acc[3]);
    if constexpr (NB > 0) {
#pragma unroll
        for (int e = 0; e < NB; ++e) {
            const float sx0 = sx[2 * e];
            const float sx1 = sx[2 * e + 1];
            acc[0] = fmaf(nb_lo[e], sx0, acc[0]);
            acc[1] = fmaf(nb_lo[e], sx1, acc[1]);
            acc[2] = fmaf(nb_hi[e], sx0, acc[2]);
            acc[3] = fmaf(nb_hi[e], sx1, acc[3]);
        }
    }
}

template <int QT, bool IQ2_SINGLE>
struct S8KernelCfg {
    static constexpr int kNBT = s8::Trait<QT>::kNB;
    static constexpr bool kIq2Exact =
        s8::Trait<QT>::kIq2 && !IQ2_SINGLE;
    static constexpr bool kOvf = s8::Trait<QT>::kOvf;
    static constexpr int kOffA = 0;
    static constexpr int kA2Bytes = kIq2Exact ? 4096 : 0;
    static constexpr int kOffA2 = 4096;
    static constexpr int kOffB = 4096 + kA2Bytes;
    static constexpr int kOffAw = kOffB + 8192;
    static constexpr int kOffAw2 = kOffAw + 512;
    static constexpr int kAw2Bytes = kIq2Exact ? 512 : 0;
    static constexpr int kOffBw = kOffAw + 512 + kAw2Bytes;
    static constexpr int kBwBytes = 512 * kNBT;
    static constexpr int kOffDx = kOffBw + kBwBytes;
    static constexpr int kOffSx = kOffDx + 1024;
    static constexpr int kSxBytes = 1024 * kNBT;
    static constexpr int kOffOvf = kOffSx + kSxBytes;
    static constexpr int kOvfBytes = kOvf ? 512 : 0;
    static constexpr int kStageBytes = kOffOvf + kOvfBytes;
    static constexpr int kSmemBytes = 2 * kStageBytes;
};

struct S8Tile {
    int o0, m0;
    bool ok;
};

__device__ __forceinline__ S8Tile map_cta_s8(int bid, int no, int nm, int GO, int GM) {
    S8Tile s;
    s.ok = false;
    s.o0 = 0;
    s.m0 = 0;
    const int nsm = (nm + GM - 1) / GM;
    const int st = bid / (GO * GM);
    const int rem = bid - st * (GO * GM);
    const int sto = st / nsm;
    const int stm = st - sto * nsm;
    const int ot = sto * GO + rem / GM;
    const int mt = stm * GM + rem % GM;
    if (ot >= no || mt >= nm) return s;
    s.o0 = ot * 64;
    s.m0 = mt * 128;
    s.ok = true;
    return s;
}

template <int BAR>
__device__ __forceinline__ void named_bar_sync(int cnt) {
    asm volatile("bar.sync %0, %1;" ::"n"(BAR), "r"(cnt) : "memory");
}
template <int BAR>
__device__ __forceinline__ void named_bar_arrive(int cnt) {
    asm volatile("bar.arrive %0, %1;" ::"n"(BAR), "r"(cnt) : "memory");
}

// Warp-specialized kernel: warps 0..7 are MMA consumers (2 out-groups x 4 token
// groups, 2 m16 x 4 n8 per warp), warps 8..9 (64 threads) are producers that
// decode A_s8, load scales and cp.async B_s8 into a 2-stage SMEM ring.
// Named barriers: 1/2 = full[stage], 3/4 = empty[stage], count 320.
template <int QT, bool IQ2_SINGLE>
__global__ void __launch_bounds__(320, 2) s8_gemm_kernel(
    const uint8_t* __restrict__ W, int O, const int8_t* __restrict__ Xs8,
    const float* __restrict__ dX, const float* __restrict__ sX8, int T, int K,
    float* __restrict__ Y, int GO, int GM) {
    using Cfg = S8KernelCfg<QT, IQ2_SINGLE>;
    constexpr int kNB = Cfg::kNBT;
    constexpr int kStageBytes = Cfg::kStageBytes;
    constexpr int kBlockThreads = 320;

    extern __shared__ __align__(128) uint8_t smem[];
    const int no = (O + 63) >> 6;
    const int nm = (T + 127) >> 7;
    const S8Tile tile = map_cta_s8(int(blockIdx.x), no, nm, GO, GM);
    if (!tile.ok) return;
    const int o0 = tile.o0;
    const int m0 = tile.m0;
    const int lane = int(threadIdx.x) & 31;
    const int warp = int(threadIdx.x) >> 5;
    const int nbk = K / 64;
    const unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    constexpr int BE = int(type_block_elems(QT));
    constexpr int BB = int(type_block_bytes(QT));

    if (warp >= 8) {
        // ---------------- Producer warps (64 threads) ----------------
        const int p = int(threadIdx.x) - 256;  // 0..63
        const int drow0 = p >> 2;              // 0..15 (rows drow0 + 16*i)
        const int dp = p & 3;
        const int dkg = dp >> 1;
        const int dhalf = dp & 1;
        const uint64_t rb = (uint64_t(K) / uint64_t(BE)) * uint64_t(BB);
        const uint64_t stride16 = rb * 16u;
        const uint8_t* wbase = W + uint64_t(o0 + drow0) * rb;
        const int drow_phys = dp ^ (((drow0 >> 1) & 3));
        const int cp_tok0 = p >> 2;
        const int cp_ch = p & 3;
        const int cp_phys = cp_ch ^ (((cp_tok0 >> 1) & 3));
        const int64_t K32 = K >> 5;

        for (int kb = 0; kb < nbk; ++kb) {
            const int stage = kb & 1;
            if (kb >= 2) {
                if (stage == 0) named_bar_sync<3>(kBlockThreads);
                else named_bar_sync<4>(kBlockThreads);
            }
            uint8_t* base = smem + stage * kStageBytes;
            // ---- B_s8 cp.async: 8 chunks per producer thread ----
            {
                const unsigned offB = sm + unsigned(stage * kStageBytes + Cfg::kOffB);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int tok = cp_tok0 + i * 16;
                    const int gtok = m0 + tok;
                    const bool valid = gtok < T;
                    const int8_t* src =
                        Xs8 + (valid ? size_t(gtok) * size_t(K) : size_t(0)) +
                        size_t(kb) * 64 + cp_ch * 16;
                    cp16s(offB + unsigned(tok * 64 + cp_phys * 16), src,
                          valid ? 16 : 0);
                }
                cpcommit();
            }
            // ---- Decode 4 pieces of A_s8 (rows drow0 + 16*i) ----
            {
                const int64_t k32 = int64_t(kb) * 2 + dkg;
                const uint8_t* wrow = wbase;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int row = drow0 + i * 16;
                    s8::Piece16 pc;
                    s8::decode_piece16<QT>(wrow, k32, dhalf, IQ2_SINGLE, pc);
                    uint4 q;
                    q.x = pc.qw[0];
                    q.y = pc.qw[1];
                    q.z = pc.qw[2];
                    q.w = pc.qw[3];
                    *reinterpret_cast<uint4*>(base + Cfg::kOffA + row * 64 +
                                              drow_phys * 16) = q;
                    if constexpr (Cfg::kIq2Exact) {
                        uint4 q2;
                        q2.x = pc.qw2[0];
                        q2.y = pc.qw2[1];
                        q2.z = pc.qw2[2];
                        q2.w = pc.qw2[3];
                        *reinterpret_cast<uint4*>(base + Cfg::kOffA2 + row * 64 +
                                                  drow_phys * 16) = q2;
                    }
                    if (dhalf == 0) {
                        float* sAw = reinterpret_cast<float*>(base + Cfg::kOffAw);
                        sAw[dkg * 64 + row] = pc.A;
                        if constexpr (Cfg::kIq2Exact) {
                            float* sAw2 =
                                reinterpret_cast<float*>(base + Cfg::kOffAw2);
                            sAw2[dkg * 64 + row] = pc.A2;
                        }
                    }
                    if constexpr (kNB > 0) {
                        float* sBw = reinterpret_cast<float*>(base + Cfg::kOffBw);
                        if constexpr (kNB == 1) {
                            if (dhalf == 0) sBw[dkg * 64 + row] = -pc.B[0];
                        } else if constexpr (kNB == 2) {
                            sBw[(dkg * 64 + row) * 2 + dhalf] = -pc.B[0];
                        } else {
#pragma unroll
                            for (int e = 0; e < 2; ++e)
                                sBw[(dkg * 64 + row) * 4 + dhalf * 2 + e] =
                                    -pc.B[e];
                        }
                    }
                    if constexpr (Cfg::kOvf) {
                        uint16_t* sOvf =
                            reinterpret_cast<uint16_t*>(base + Cfg::kOffOvf);
                        sOvf[(dkg * 64 + row) * 2 + dhalf] = uint16_t(pc.ovf);
                    }
                    wrow += stride16;
                }
            }
            // ---- Scales: 4 (token, kg) pairs per producer thread ----
            {
                float* sDx = reinterpret_cast<float*>(base + Cfg::kOffDx);
                float* sSx = reinterpret_cast<float*>(base + Cfg::kOffSx);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int idx = p + i * 64;
                    const int kg = idx >> 7;
                    const int tok = idx & 127;
                    const int gtok = m0 + tok;
                    sDx[kg * 128 + tok] =
                        (gtok < T)
                            ? dX[size_t(gtok) * size_t(K32) + size_t(kb * 2 + kg)]
                            : 0.f;
                    if constexpr (kNB > 0) {
                        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                        if (gtok < T) {
                            const float* sp =
                                sX8 + size_t(gtok) * size_t(K >> 3) +
                                size_t(kb) * 8 + size_t(kg) * 4;
                            v = *reinterpret_cast<const float4*>(sp);
                        }
                        if constexpr (kNB == 1) {
                            sSx[kg * 128 + tok] =
                                (v.x + v.y) + (v.z + v.w);
                        } else if constexpr (kNB == 2) {
                            sSx[(kg * 2 + 0) * 128 + tok] = v.x + v.y;
                            sSx[(kg * 2 + 1) * 128 + tok] = v.z + v.w;
                        } else {
                            sSx[(kg * 4 + 0) * 128 + tok] = v.x;
                            sSx[(kg * 4 + 1) * 128 + tok] = v.y;
                            sSx[(kg * 4 + 2) * 128 + tok] = v.z;
                            sSx[(kg * 4 + 3) * 128 + tok] = v.w;
                        }
                    }
                }
            }
            cpwait<0>();
            if (stage == 0) named_bar_arrive<1>(kBlockThreads);
            else named_bar_arrive<2>(kBlockThreads);
        }
        __syncthreads();
        return;
    }

    // ---------------- Consumer warps 0..7 ----------------
    const int tg = warp & 3;
    const int og = warp >> 2;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int arl = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ach0 = (lane >> 4) & 1;
    const unsigned offA0 =
        unsigned(og * 2048 + arl * 64 + ((ach0 ^ ((arl >> 1) & 3)) * 16));
    const unsigned offA1 = offA0 + 1024u;
    const int brl = (lane & 7) + ((lane >> 4) & 1) * 8;
    const int bch0 = (lane >> 3) & 1;
    const unsigned offB0 =
        unsigned(tg * 2048 + brl * 64 + ((bch0 ^ ((brl >> 1) & 3)) * 16));
    const unsigned offB1 = offB0 + 1024u;
    const int dx_tok0 = tg * 32 + 2 * tig;
    const int aw_row0 = og * 32 + g;
    const int z = 0;

    float acc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[mi][j][e] = 0.f;

#pragma unroll 1
    for (int kb = 0; kb < nbk; ++kb) {
        const int stage = kb & 1;
        if (stage == 0) named_bar_sync<1>(kBlockThreads);
        else named_bar_sync<2>(kBlockThreads);
        uint8_t* base = smem + stage * kStageBytes;
        const unsigned sA = sm + unsigned(stage * kStageBytes + 0);
        const unsigned sB = sm + unsigned(stage * kStageBytes + Cfg::kOffB);
        const float* sAw = reinterpret_cast<const float*>(base + Cfg::kOffAw);
        const float* sDx = reinterpret_cast<const float*>(base + Cfg::kOffDx);

        if constexpr (Cfg::kIq2Exact) {
            const unsigned sA2 = sm + unsigned(stage * kStageBytes + Cfg::kOffA2);
            const float* sAw2 = reinterpret_cast<const float*>(base + Cfg::kOffAw2);
#pragma unroll
            for (int kg = 0; kg < 2; ++kg) {
                const unsigned kflip = unsigned(kg) << 5;
                const int kg64 = kg * 64;
                const int kg128 = kg * 128;
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const unsigned offAmi = (mi == 0) ? offA0 : offA1;
#pragma unroll
                    for (int phase = 0; phase < 2; ++phase) {
                        uint32_t a[4];
                        const unsigned sAx = phase == 0 ? sA : sA2;
                        const float* sAwx = phase == 0 ? sAw : sAw2;
                        ldm_x4(a, sAx + (offAmi ^ kflip));
                        const float alo = sAwx[kg64 + aw_row0 + mi * 16 + 0];
                        const float ahi = sAwx[kg64 + aw_row0 + mi * 16 + 8];
#pragma unroll
                        for (int tile_j = 0; tile_j < 4; ++tile_j) {
                            const int tok0 = dx_tok0 + tile_j * 8;
                            const int br = tg * 32 + tile_j * 8 + (lane & 7);
                            const int ch2 = 2 * kg + ((lane >> 3) & 1);
                            const int ph2 = ch2 ^ ((br >> 1) & 3);
                            const unsigned baddr = sB + unsigned(br * 64 + ph2 * 16);
                            uint32_t b0, b1;
                            asm volatile(
                                "ldmatrix.sync.aligned.m8n8.x2.shared.b16 "
                                "{%0,%1}, [%2];\n"
                                : "=r"(b0), "=r"(b1)
                                : "r"(baddr)
                                : "memory");
                            const float2 dxp = *reinterpret_cast<const float2*>(
                                &sDx[kg128 + tok0]);
                            int di[4];
                            mma_s8_zero(di, a, b0, b1, z);
                            scale_add4<0>(acc[mi][tile_j], di, alo, ahi, dxp.x,
                                          dxp.y, nullptr, nullptr, nullptr);
                        }
                    }
                }
            }
        } else {
            const float* sBw = reinterpret_cast<const float*>(base + Cfg::kOffBw);
            const float* sSx = reinterpret_cast<const float*>(base + Cfg::kOffSx);
#pragma unroll
            for (int kg = 0; kg < 2; ++kg) {
                const unsigned kflip = unsigned(kg) << 5;
                const int kg64 = kg * 64;
                const int kg128 = kg * 128;
                uint32_t a0[4], a1[4];
                ldm_x4(a0, sA + (offA0 ^ kflip));
                ldm_x4(a1, sA + (offA1 ^ kflip));
                const int r_base = aw_row0;
                float aw[4];
                aw[0] = sAw[kg64 + r_base + 0];
                aw[1] = sAw[kg64 + r_base + 8];
                aw[2] = sAw[kg64 + r_base + 16];
                aw[3] = sAw[kg64 + r_base + 24];
                float bw[4][kNB > 0 ? kNB : 1];
                if constexpr (kNB == 1) {
                    bw[0][0] = sBw[kg64 + r_base + 0];
                    bw[1][0] = sBw[kg64 + r_base + 8];
                    bw[2][0] = sBw[kg64 + r_base + 16];
                    bw[3][0] = sBw[kg64 + r_base + 24];
                } else if constexpr (kNB == 2) {
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const float2 t = *reinterpret_cast<const float2*>(
                            &sBw[(kg64 + r_base + 8 * r) * 2]);
                        bw[r][0] = t.x;
                        bw[r][1] = t.y;
                    }
                } else if constexpr (kNB == 4) {
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const float4 t = *reinterpret_cast<const float4*>(
                            &sBw[(kg64 + r_base + 8 * r) * 4]);
                        bw[r][0] = t.x;
                        bw[r][1] = t.y;
                        bw[r][2] = t.z;
                        bw[r][3] = t.w;
                    }
                }
                uint32_t ovfm[Cfg::kOvf ? 4 : 1];
                if constexpr (Cfg::kOvf) {
                    const uint16_t* sOvf =
                        reinterpret_cast<const uint16_t*>(base + Cfg::kOffOvf);
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int off = (kg64 + r_base + 8 * r) * 2;
                        ovfm[r] = uint32_t(sOvf[off]) |
                                  (uint32_t(sOvf[off + 1]) << 16);
                    }
                }
#pragma unroll
                for (int tp = 0; tp < 2; ++tp) {
                    uint32_t bf[4];
                    ldm_x4(bf, sB + ((tp == 0 ? offB0 : offB1) ^ kflip));
#pragma unroll
                    for (int jj = 0; jj < 2; ++jj) {
                        const int tile_j = tp * 2 + jj;
                        const int tok0 = dx_tok0 + tile_j * 8;
                        const float2 dxp = *reinterpret_cast<const float2*>(
                            &sDx[kg128 + tok0]);
                        const uint32_t b0 = bf[2 * jj + 0];
                        const uint32_t b1 = bf[2 * jj + 1];
                        if constexpr (kNB > 0) {
                            float sx[kNB * 2];
#pragma unroll
                            for (int e = 0; e < kNB; ++e) {
                                const float2 sv = *reinterpret_cast<const float2*>(
                                    &sSx[(kg * kNB + e) * 128 + tok0]);
                                sx[2 * e] = sv.x;
                                sx[2 * e + 1] = sv.y;
                            }
                            {
                                int di[4];
                                mma_s8_zero(di, a0, b0, b1, z);
                                scale_add4<kNB>(acc[0][tile_j], di, aw[0], aw[1],
                                                dxp.x, dxp.y, bw[0], bw[1], sx);
                            }
                            {
                                int di[4];
                                mma_s8_zero(di, a1, b0, b1, z);
                                scale_add4<kNB>(acc[1][tile_j], di, aw[2], aw[3],
                                                dxp.x, dxp.y, bw[2], bw[3], sx);
                            }
                        } else {
                            {
                                int di[4];
                                mma_s8_zero(di, a0, b0, b1, z);
                                scale_add4<0>(acc[0][tile_j], di, aw[0], aw[1],
                                              dxp.x, dxp.y, nullptr, nullptr, nullptr);
                            }
                            {
                                int di[4];
                                mma_s8_zero(di, a1, b0, b1, z);
                                scale_add4<0>(acc[1][tile_j], di, aw[2], aw[3],
                                              dxp.x, dxp.y, nullptr, nullptr, nullptr);
                            }
                        }
                        if constexpr (Cfg::kOvf) {
#pragma unroll
                            for (int r = 0; r < 4; ++r) {
                                const uint32_t m = ovfm[r];
                                if (m == 0) continue;
                                const int mi = r >> 1;
                                const int hi = r & 1;
                                const float awr = sAw[kg64 + r_base + 8 * r];
                                float q0 = 0.f, q1 = 0.f;
                                uint32_t mm = m;
                                while (mm) {
                                    const int j = __ffs(int(mm)) - 1;
                                    mm &= mm - 1;
                                    const int kk = kg * 32 + j;
                                    const int chunk = kk >> 4;
                                    const int off = kk & 15;
                                    const int c0 = chunk ^ ((tok0 >> 1) & 3);
                                    const int c1 = chunk ^ (((tok0 + 1) >> 1) & 3);
                                    const int8_t v0 =
                                        *reinterpret_cast<const int8_t*>(
                                            base + Cfg::kOffB + tok0 * 64 + c0 * 16 +
                                            off);
                                    const int8_t v1 =
                                        *reinterpret_cast<const int8_t*>(
                                            base + Cfg::kOffB + (tok0 + 1) * 64 +
                                            c1 * 16 + off);
                                    q0 += float(v0);
                                    q1 += float(v1);
                                }
                                const float s0 = awr * dxp.x;
                                const float s1 = awr * dxp.y;
                                acc[mi][tile_j][hi ? 2 : 0] =
                                    fmaf(s0, q0, acc[mi][tile_j][hi ? 2 : 0]);
                                acc[mi][tile_j][hi ? 3 : 1] =
                                    fmaf(s1, q1, acc[mi][tile_j][hi ? 3 : 1]);
                            }
                        }
                    }
                }
            }
        }
        if (stage == 0) named_bar_arrive<3>(kBlockThreads);
        else named_bar_arrive<4>(kBlockThreads);
    }
    __syncthreads();
    if (warp >= 8) return;

    // Epilogue: transpose per warp via 512 B scratch (reuse SMEM).
    float* ob = reinterpret_cast<float*>(smem) + size_t(warp) * 128;
    const int tl = lane >> 2;
    const int roff = (lane & 3) * 4;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int tile_j = 0; tile_j < 4; ++tile_j) {
            const float* a = acc[mi][tile_j];
            ob[(2 * tig) * 16 + g] = a[0];
            ob[(2 * tig + 1) * 16 + g] = a[1];
            ob[(2 * tig) * 16 + g + 8] = a[2];
            ob[(2 * tig + 1) * 16 + g + 8] = a[3];
            __syncwarp();
            const int tok = m0 + tg * 32 + tile_j * 8 + tl;
            const int gr = o0 + og * 32 + mi * 16 + roff;
            if (tok < T && gr < O) {
                const float4 v =
                    *reinterpret_cast<const float4*>(ob + tl * 16 + roff);
                *reinterpret_cast<float4*>(Y + size_t(tok) * size_t(O) + gr) = v;
            }
            __syncwarp();
        }
    }
}

// ---------------------------------------------------------------------------
// Fused q8_1 activation quantizers (per-32 scale, exact Sx8 sums)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Quantize one 32-element group from a warp (lane l holds element l).
template <bool WRITE_SX>
__device__ __forceinline__ void quantize_group_warp(float y, int lane, int8_t* dst,
                                                    float* dx_dst, float* sx_dst) {
    float amax = fabsf(y);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = (amax > 0.f) ? (amax / 127.0f) : 1.0f;
    const float inv = (amax > 0.f) ? (127.0f / amax) : 0.f;
    int q = __float2int_rn(y * inv);
    q = q > 127 ? 127 : (q < -127 ? -127 : q);
    dst[lane] = int8_t(q);
    float s = y;
#pragma unroll
    for (int o = 1; o <= 4; o <<= 1)
        s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) dx_dst[0] = d;
    if constexpr (WRITE_SX) {
        if ((lane & 7) == 0) sx_dst[lane >> 3] = s;
    }
}

// Centered RMSNorm (direct stored w) + q8_1: one CTA per token, 8 warps.
template <bool WRITE_SX>
__global__ void __launch_bounds__(256) centered_rmsnorm_q8_1_kernel(
    const float* __restrict__ x, const float* __restrict__ w, int8_t* __restrict__ Xs8,
    float* __restrict__ dX, float* __restrict__ sX8, int T, int K, float eps) {
    __shared__ float swarp[8];
    const int t = int(blockIdx.x);
    if (t >= T) return;
    const int tid = int(threadIdx.x);
    const int lane = int(threadIdx.x) & 31;
    const int warp = int(threadIdx.x) >> 5;
    const float* xr = x + size_t(t) * K;
    float sum = 0.f;
    for (int j = tid; j < K; j += 256) {
        const float v = xr[j];
        sum += v * v;
    }
    sum = warp_sum_f32(sum);
    if (lane == 0) swarp[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float total = (lane < 8) ? swarp[lane] : 0.f;
        total = warp_sum_f32(total);
        if (lane == 0) swarp[0] = total;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(swarp[0] / float(K) + eps);
    int8_t* dst = Xs8 + size_t(t) * K;
    const int ng = K / 32;
    for (int gi = warp; gi < ng; gi += 8) {
        const int j = gi * 32 + lane;
        const float y = xr[j] * inv * w[j];
        quantize_group_warp<WRITE_SX>(
            y, lane, dst + gi * 32, dX + size_t(t) * size_t(ng) + gi,
            WRITE_SX ? (sX8 + size_t(t) * size_t(K >> 3) + gi * 4) : nullptr);
    }
}

// attn_out * sigmoid(gate) + q8_1 (K = 4096 per token).
template <bool WRITE_SX>
__global__ void __launch_bounds__(256) attn_gate_sigmoid_q8_1_kernel(
    const float* __restrict__ attn, const float* __restrict__ gate,
    int8_t* __restrict__ Xs8, float* __restrict__ dX, float* __restrict__ sX8, int T,
    int K) {
    const int t = int(blockIdx.x);
    if (t >= T) return;
    const int tid = int(threadIdx.x);
    const int lane = int(threadIdx.x) & 31;
    const int warp = int(threadIdx.x) >> 5;
    const float* ap = attn + size_t(t) * K;
    const float* gp = gate + size_t(t) * K;
    int8_t* dst = Xs8 + size_t(t) * K;
    const int ng = K / 32;
    for (int gi = warp; gi < ng; gi += 8) {
        const int j = gi * 32 + lane;
        const float gv = 1.0f / (1.0f + expf(-gp[j]));
        const float y = ap[j] * gv;
        quantize_group_warp<WRITE_SX>(
            y, lane, dst + gi * 32, dX + size_t(t) * size_t(ng) + gi,
            WRITE_SX ? (sX8 + size_t(t) * size_t(K >> 3) + gi * 4) : nullptr);
    }
}

// SwiGLU(gate, up) + q8_1 (K = 19968 per token).
template <bool WRITE_SX>
__global__ void __launch_bounds__(256) swiglu_q8_1_kernel(
    const float* __restrict__ g, const float* __restrict__ u,
    int8_t* __restrict__ Xs8, float* __restrict__ dX, float* __restrict__ sX8, int T,
    int K) {
    const int t = int(blockIdx.x);
    if (t >= T) return;
    const int tid = int(threadIdx.x);
    const int lane = int(threadIdx.x) & 31;
    const int warp = int(threadIdx.x) >> 5;
    const float* gp = g + size_t(t) * K;
    const float* up = u + size_t(t) * K;
    int8_t* dst = Xs8 + size_t(t) * K;
    const int ng = K / 32;
    for (int gi = warp; gi < ng; gi += 8) {
        const int j = gi * 32 + lane;
        const float gv = gp[j];
        const float y = (gv / (1.0f + expf(-gv))) * up[j];
        quantize_group_warp<WRITE_SX>(
            y, lane, dst + gi * 32, dX + size_t(t) * size_t(ng) + gi,
            WRITE_SX ? (sX8 + size_t(t) * size_t(K >> 3) + gi * 4) : nullptr);
    }
}

// Plain q8_1 quantization of an existing f32 matrix (head path).
template <bool WRITE_SX>
__global__ void __launch_bounds__(256) quantize_rows_q8_1_kernel(
    const float* __restrict__ x, int8_t* __restrict__ Xs8, float* __restrict__ dX,
    float* __restrict__ sX8, int T, int K) {
    const int t = int(blockIdx.x);
    if (t >= T) return;
    const int tid = int(threadIdx.x);
    const int lane = int(threadIdx.x) & 31;
    const int warp = int(threadIdx.x) >> 5;
    const float* xr = x + size_t(t) * K;
    int8_t* dst = Xs8 + size_t(t) * K;
    const int ng = K / 32;
    for (int gi = warp; gi < ng; gi += 8) {
        const int j = gi * 32 + lane;
        quantize_group_warp<WRITE_SX>(
            xr[j], lane, dst + gi * 32, dX + size_t(t) * size_t(ng) + gi,
            WRITE_SX ? (sX8 + size_t(t) * size_t(K >> 3) + gi * 4) : nullptr);
    }
}

// ---------------------------------------------------------------------------
// Host launchers
// ---------------------------------------------------------------------------
inline void s8_super_tiles(int O, int T, int& GO, int& GM, int& grid) {
    const int no = (O + 63) / 64;
    const int nm = (T + 127) / 128;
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

template <int QT, bool IQ2_SINGLE>
inline cudaError_t launch_s8_gemm_t(const uint8_t* W, int O, const int8_t* Xs8,
                                    const float* dX, const float* sX8, int T, int K,
                                    float* Y, cudaStream_t stream) {
    if (O <= 0 || T <= 0 || K <= 0) return cudaSuccess;
    using Cfg = S8KernelCfg<QT, IQ2_SINGLE>;
    static bool attr_set = false;
    if (!attr_set) {
        cudaError_t e = cudaFuncSetAttribute(
            s8_gemm_kernel<QT, IQ2_SINGLE>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, Cfg::kSmemBytes);
        if (e != cudaSuccess) return e;
        attr_set = true;
    }
    if (getenv("MG_S8_DEBUG")) {
        int occ = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &occ, (const void*)s8_gemm_kernel<QT, IQ2_SINGLE>, 320, Cfg::kStageBytes * 2);
        std::printf("s8_gemm QT=%d single=%d smem=%d occ=%d\n", QT, int(IQ2_SINGLE),
                    Cfg::kStageBytes * 2, occ);
    }
    int GO = 12, GM = 8, grid = 1;
    s8_super_tiles(O, T, GO, GM, grid);
    s8_gemm_kernel<QT, IQ2_SINGLE><<<grid, 320, Cfg::kStageBytes * 2, stream>>>(
        W, O, Xs8, dX, sX8, T, K, Y, GO, GM);
    return cudaGetLastError();
}

inline cudaError_t launch_s8_gemm(uint32_t type, const uint8_t* W, int O,
                                  const int8_t* Xs8, const float* dX,
                                  const float* sX8, int T, int K, float* Y,
                                  bool iq2_single, cudaStream_t stream) {
    switch (type) {
        case T_Q8_0:
            return launch_s8_gemm_t<T_Q8_0, false>(W, O, Xs8, dX, sX8, T, K, Y, stream);
        case T_Q2_0:
            return launch_s8_gemm_t<T_Q2_0, false>(W, O, Xs8, dX, sX8, T, K, Y, stream);
        case T_Q2_K:
            return launch_s8_gemm_t<T_Q2_K, false>(W, O, Xs8, dX, sX8, T, K, Y, stream);
        case T_Q3_K:
            return launch_s8_gemm_t<T_Q3_K, false>(W, O, Xs8, dX, sX8, T, K, Y, stream);
        case T_Q4_K:
            return launch_s8_gemm_t<T_Q4_K, false>(W, O, Xs8, dX, sX8, T, K, Y, stream);
        case T_IQ2_XXS:
            return launch_s8_gemm_t<T_IQ2_XXS, false>(W, O, Xs8, dX, sX8, T, K, Y,
                                                     stream);
        case T_IQ2_XS:
            if (iq2_single)
                return launch_s8_gemm_t<T_IQ2_XS, true>(W, O, Xs8, dX, sX8, T, K, Y,
                                                        stream);
            return launch_s8_gemm_t<T_IQ2_XS, false>(W, O, Xs8, dX, sX8, T, K, Y,
                                                     stream);
        case T_IQ3_XXS:
            return launch_s8_gemm_t<T_IQ3_XXS, false>(W, O, Xs8, dX, sX8, T, K, Y,
                                                      stream);
        case T_IQ1_S:
            return launch_s8_gemm_t<T_IQ1_S, false>(W, O, Xs8, dX, sX8, T, K, Y, stream);
        case T_IQ3_S:
            return launch_s8_gemm_t<T_IQ3_S, false>(W, O, Xs8, dX, sX8, T, K, Y, stream);
        case T_IQ2_S:
            if (iq2_single)
                return launch_s8_gemm_t<T_IQ2_S, true>(W, O, Xs8, dX, sX8, T, K, Y,
                                                       stream);
            return launch_s8_gemm_t<T_IQ2_S, false>(W, O, Xs8, dX, sX8, T, K, Y,
                                                    stream);
        case T_IQ4_XS:
            return launch_s8_gemm_t<T_IQ4_XS, false>(W, O, Xs8, dX, sX8, T, K, Y, stream);
        case T_IQ1_M:
            return launch_s8_gemm_t<T_IQ1_M, false>(W, O, Xs8, dX, sX8, T, K, Y, stream);
        default:
            return cudaErrorInvalidValue;
    }
}

}  // namespace s8gemm
}  // namespace mg
