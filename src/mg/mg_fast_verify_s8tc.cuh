#pragma once
// M2C bit-exact INT8 Tensor-Core verify GEMM (M = 2..16).
//
// Arithmetic contract: bit-identical per-element result to the M=1 lane-16
// dp4a GEMV (mg_fast_decode16.cuh) for every quantized type:
//   - per 16-element piece: isum = exact integer dot of the 16 raw weight
//     codes (int8) with the qx int8 activation codes, computed with
//     mma.m16n8k32.s32.s8.s8.s32 by zeroing one K half (exact integer);
//   - contrib per piece (matching the M=1 FMA/RNE order):
//       scale = fmul_rn(A_piece, dx)
//       c     = fmul_rn(scale, float(isum))
//       kNB:  c = fmaf_rn(-B0, sx8[2s], c); c = fmaf_rn(-B1, sx8[2s+1], c)
//       Q3_K: c = fmaf_rn(scale, float(oc16), c)   (oc16 = ovf-mask dot)
//   - per 256-element block: balanced pairwise tree over the 16 sequential
//     pieces (pairs adjacent pieces first, exactly the M=1 shuffle tree
//     xor 1,2,4,8), then accumulate the block sum into the chunk-parity
//     accumulator (gemv16c: block index parity, final E + O; Q3_K/gemv16:
//     single accumulator).
// Exact int32->float conversion uses the 0x4B400000 magic (IADD3 + FADD) so
// there is no I2F/XU bottleneck.
//
// Tile: BM = 64 rows x BN = 16 tokens x BK = 64 K (2 k32 groups), 256
// threads = 8 warps (4 wm x 2 wn, 8-token warp tiles).  A tile is int8
// (4096 B/stage) with the ver2-style XOR swizzle; B tile int8 (1024 B/stage)
// with chunk XOR swizzle; 2-stage SMEM pipeline with one __syncthreads()
// per 64-K chunk and the 4 sub-chunks of each 256-block unrolled so the piece
// index is a compile-time constant (tree merges and decode offsets fold).
#include "mg/mg_fast_decode_raw16.cuh"
#include "mg/mg_tc_attn.cuh"

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace mg {
namespace fvs8 {

constexpr int kBM = 32;
constexpr int kBN = 16;

__device__ __forceinline__ void mma_s8_z(int d[4], const uint32_t a[4], uint32_t b0,
                                         uint32_t b1) {
    const uint32_t z = 0u;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(z));
}

// Exact int32 -> float for |v| <= 2^22 via 1.5*2^23 magic (IADD3 + FADD).
__device__ __forceinline__ float i2f_exact(int v) { return __int2float_rn(v); }

template <int QT>
struct SmemLayout {
    static constexpr bool kNB = s8::Trait<QT>::kNB > 0;
    static constexpr bool kHalfA = (QT == T_IQ2_XS || QT == T_IQ2_S);
    static constexpr int kA = 0;
    static constexpr int kABytes = 2 * kBM * 32;          // 2048
    static constexpr int kB = kA + kABytes;
    static constexpr int kBBytes = kBN * 64;              // 1024
    static constexpr int kAw = kB + kBBytes;
    static constexpr int kAwBytes = kBM * (kHalfA ? 4 : 2) * 4;
    static constexpr int kDx = kAw + kAwBytes;
    static constexpr int kDxBytes = kBN * 2 * 4;          // 128
    static constexpr int kBoff = kDx + kDxBytes;
    static constexpr int kBoffBytes = kNB ? (kBM * 8 * 4) : 0;  // 2048
    static constexpr int kSx = kBoff + kBoffBytes;
    static constexpr int kSxBytes = kNB ? (kBN * 8 * 4) : 0;    // 512
    static constexpr int kAovf = kSx + kSxBytes;          // Q3_K ovf mask tile
    static constexpr bool kQ3 = (QT == T_Q3_K);
    static constexpr int kAovfBytes = kQ3 ? kABytes : 0;
    static constexpr int kStage = kAovf + kAovfBytes;
    static constexpr int kTab = 2 * kStage;
    static constexpr int kTotal = kTab + fd::kTabBytes<QT>();
};


template <int QT, bool SMEMTAB, bool SPLITK_MODE>
__global__ void __launch_bounds__(128, 4)
gemm_s8tc_kernel(
    const uint8_t* __restrict__ W, int64_t rb, int O, int T, int K,
    const int8_t* __restrict__ qx, const float* __restrict__ dx,
    const float* __restrict__ sx8, float* __restrict__ Y,
    float* __restrict__ P) {
    using SM = SmemLayout<QT>;
    constexpr bool kNB = SM::kNB;
    constexpr bool kQ3 = SM::kQ3;
    constexpr int kStepBytes =
        (256 / int(type_block_elems(QT))) * int(type_block_bytes(QT));

    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* const stab = smem + SM::kTab;
    if constexpr (SMEMTAB) {
        fd::load_tables_smem<QT>(stab);
        __syncthreads();
    }

    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;  // 0..3
    const int wm = warp & 1;    // 16-row M block
    const int wn = warp >> 1;   // 8-token N half
    const int g = lane >> 2;    // 0..7
    const int t4 = lane & 3;
    const int o0 = int(blockIdx.x) * kBM;
    const int drow = tid >> 2;  // 0..63 decoded row
    const int piece = tid & 3;  // 2*lib + dhalf
    const int lib = piece >> 1;
    const int dhalf = piece & 1;
    const int64_t row_c = (o0 + drow < O) ? int64_t(o0 + drow) : int64_t(O - 1);
    const uint8_t* const Wrow = W + uint64_t(row_c) * uint64_t(rb);
    const int nbk = K >> 6;     // 64-K chunks
    const int nblk = nbk >> 2;  // 256-element blocks
    const unsigned sm_base = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    const int a_phys = dhalf ^ ((drow >> 2) & 1);
    const int a_off = lib * 1024 + drow * 32 + (a_phys << 4);

    auto store_w = [&](const fd::Lane16& o, int stage) {
        uint8_t* st = smem + stage * SM::kStage;
        *reinterpret_cast<uint4*>(st + SM::kA + a_off) = o.w;
        if constexpr (kQ3) {
            uint4 m = make_uint4(0u, 0u, 0u, 0u);
            if (o.ovf != 0u) {
                m.x = ((o.ovf >> 0) & 1u) | (((o.ovf >> 1) & 1u) << 8) |
                      (((o.ovf >> 2) & 1u) << 16) | (((o.ovf >> 3) & 1u) << 24);
                m.y = ((o.ovf >> 4) & 1u) | (((o.ovf >> 5) & 1u) << 8) |
                      (((o.ovf >> 6) & 1u) << 16) | (((o.ovf >> 7) & 1u) << 24);
                m.z = ((o.ovf >> 8) & 1u) | (((o.ovf >> 9) & 1u) << 8) |
                      (((o.ovf >> 10) & 1u) << 16) | (((o.ovf >> 11) & 1u) << 24);
                m.w = ((o.ovf >> 12) & 1u) | (((o.ovf >> 13) & 1u) << 8) |
                      (((o.ovf >> 14) & 1u) << 16) | (((o.ovf >> 15) & 1u) << 24);
            }
            *reinterpret_cast<uint4*>(st + SM::kAovf + a_off) = m;
        }
        if constexpr (SM::kHalfA) {
            reinterpret_cast<float*>(st + SM::kAw)[drow * 4 + piece] = o.A;
        } else {
            if (dhalf == 0) reinterpret_cast<float*>(st + SM::kAw)[drow * 2 + lib] = o.A;
        }
        if constexpr (kNB) {
            float* sB = reinterpret_cast<float*>(st + SM::kBoff);
            sB[drow * 8 + piece * 2 + 0] = o.B0;
            sB[drow * 8 + piece * 2 + 1] = o.B1;
        }
    };

    // ---- activation staging ----
    const int btok = tid >> 3;          // 0..15
    const int bc8 = (tid & 7) * 8;      // byte offset 0..56
    const int bchunk = (tid & 7) >> 1;
    const int bsub = (tid & 1) * 8;
    const int bphys = bchunk ^ ((btok & 7) >> 1);
    const int b_off = btok * 64 + (bphys << 4) + bsub;
    const int dtok = tid >> 1;
    const int dgi = tid & 1;
    const bool dx_ok = (tid < 32);
    const bool sx_ok = kNB;
    const int stok = tid >> 3;
    const int sei = tid & 7;

    auto load_b = [&](int c, uint32_t& w0, uint32_t& w1, float& dxv, float& sxv) {
        const int kb = c * 64;
        w0 = 0u;
        w1 = 0u;
        if (btok < T) {
            const uint2 v = *reinterpret_cast<const uint2*>(qx + size_t(btok) * size_t(K) + kb +
                                                           bc8);
            w0 = v.x;
            w1 = v.y;
        }
        dxv = 0.f;
        if (dx_ok && dtok < T) dxv = dx[size_t(dtok) * (K >> 5) + c * 2 + dgi];
        sxv = 0.f;
        if constexpr (kNB) {
            if (sx_ok && stok < T) sxv = sx8[size_t(stok) * (K >> 3) + c * 8 + sei];
        }
    };
    auto store_b = [&](uint32_t w0, uint32_t w1, float dxv, float sxv, int stage) {
        uint8_t* st = smem + stage * SM::kStage;
        *reinterpret_cast<uint2*>(st + SM::kB + b_off) = make_uint2(w0, w1);
        if (dx_ok) reinterpret_cast<float*>(st + SM::kDx)[tid] = dxv;
        if constexpr (kNB) {
            if (sx_ok) reinterpret_cast<float*>(st + SM::kSx)[tid] = sxv;
        }
    };

    // ---- output state: per-output balanced-tree slots + parity accumulators ----
    // 4 outputs per thread (rows g/g+8 x tokens 2t4/2t4+1).
    // slot[o][0..3] hold partial tree nodes; acc_e/acc_o hold block sums.
    float s0[4], s1[4], s2[4], s3[4];
    float acc0[4], acc1[4], acc2[4], acc3[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        s0[j] = s1[j] = s2[j] = s3[j] = 0.f;
        acc0[j] = acc1[j] = acc2[j] = acc3[j] = 0.f;
    }

    const int split = SPLITK_MODE ? int(blockIdx.y) : 0;
    const int blk_stride = SPLITK_MODE ? 4 : 1;
    const int64_t blk_step_bytes = int64_t(blk_stride) * kStepBytes;
    const int split_c = (split < nblk) ? split : 0;
    const uint8_t* rp_blk = Wrow + uint64_t(split_c) * uint64_t(kStepBytes);
    const int base_c = split_c * 4;

    // ---- preload chunk 0 ----
    {
        fd::Raw16<QT> r0 = fd::load_raw16<QT, SMEMTAB, 0>(rp_blk, lib, dhalf);
        fd::Lane16 o;
        fd::decode_raw16<QT, SMEMTAB, 0>(r0, stab, lib, dhalf, o);
        store_w(o, 0);
        uint32_t w0, w1;
        float dxv, sxv;
        load_b(base_c, w0, w1, dxv, sxv);
        store_b(w0, w1, dxv, sxv, 0);
    }
    fd::Raw16<QT> r_cur = fd::load_raw16<QT, SMEMTAB, 1>(rp_blk, lib, dhalf);
    uint32_t bw_cur = 0u, bw1_cur = 0u;
    float dx_cur = 0.f, sx_cur = 0.f;
    load_b(base_c + 1, bw_cur, bw1_cur, dx_cur, sx_cur);
    __syncthreads();

    // ldsm address precompute
    const int arl = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ach = (lane >> 4) & 1;
    const int aswz = ach ^ ((arl >> 2) & 1);
    const unsigned a_ld = unsigned((wm * 16 + arl) * 32 + (aswz << 4));
    const int bswz = (lane >> 3) ^ ((lane & 7) >> 1);
    const unsigned b_ld = unsigned((wn * 8 + (lane & 7)) * 64 + (bswz << 4));
    const int r0 = wm * 16 + g;
    const int r1 = r0 + 8;
    const int t0 = wn * 8 + 2 * t4;
    const int t1 = t0 + 1;

    for (int blk = split; blk < nblk; blk += blk_stride) {
#pragma unroll
        for (int cb = 0; cb < 4; ++cb) {
            const int c = blk * 4 + cb;
            const int cur = cb & 1;
            const int nxt = cur ^ 1;
            const bool has_next_blk = (blk + blk_stride < nblk);
            const bool has_next = (cb < 3) || has_next_blk;
            const bool has_next2 = (cb < 2) || has_next_blk;
            // (0) decode the chunk whose raw loads were issued last iteration
            if (has_next) {
                fd::Lane16 o;
                const int cbn1 = (cb + 1) & 3;
                if (cbn1 == 0) fd::decode_raw16<QT, SMEMTAB, 0>(r_cur, stab, lib, dhalf, o);
                else if (cbn1 == 1) fd::decode_raw16<QT, SMEMTAB, 1>(r_cur, stab, lib, dhalf, o);
                else if (cbn1 == 2) fd::decode_raw16<QT, SMEMTAB, 2>(r_cur, stab, lib, dhalf, o);
                else fd::decode_raw16<QT, SMEMTAB, 3>(r_cur, stab, lib, dhalf, o);
                store_w(o, nxt);
                store_b(bw_cur, bw1_cur, dx_cur, sx_cur, nxt);
            }
            // (1) issue global loads for chunk c+2 (consumed next iteration)
            if (has_next2) {
                const uint8_t* rp_n = (cb >= 2) ? (rp_blk + blk_step_bytes) : rp_blk;
                const int cbn = (cb + 2) & 3;
                const int nc = (cb >= 2) ? ((blk + blk_stride) * 4 + cbn) : (c + 2);
                if (cbn == 0) r_cur = fd::load_raw16<QT, SMEMTAB, 0>(rp_n, lib, dhalf);
                else if (cbn == 1) r_cur = fd::load_raw16<QT, SMEMTAB, 1>(rp_n, lib, dhalf);
                else if (cbn == 2) r_cur = fd::load_raw16<QT, SMEMTAB, 2>(rp_n, lib, dhalf);
                else r_cur = fd::load_raw16<QT, SMEMTAB, 3>(rp_n, lib, dhalf);
                load_b(nc, bw_cur, bw1_cur, dx_cur, sx_cur);
            }

            // ---- compute stage cur: 2 k32 groups x 2 k16 pieces ----
            {
                const uint8_t* st = smem + cur * SM::kStage;
                const unsigned sm_st = sm_base + unsigned(cur * SM::kStage);
                const unsigned a_addr = sm_st + unsigned(SM::kA) + a_ld;
                const unsigned aovf_addr = sm_st + unsigned(SM::kAovf) + a_ld;
                const unsigned b_addr = sm_st + unsigned(SM::kB) + b_ld;
                const float* sAw = reinterpret_cast<const float*>(st + SM::kAw);
                const float* sDx = reinterpret_cast<const float*>(st + SM::kDx);
                const float* sBoff = reinterpret_cast<const float*>(st + SM::kBoff);
                const float* sSx = reinterpret_cast<const float*>(st + SM::kSx);

                uint32_t br[4];
                tca::ldm4s(br, b_addr);
                const uint32_t zr = 0u;

#pragma unroll
                for (int sg = 0; sg < 2; ++sg) {
                    uint32_t af[4];
                    tca::ldm4s(af, a_addr + unsigned(sg) * 1024u);
                    uint32_t afm[4];
                    if constexpr (kQ3) tca::ldm4s(afm, aovf_addr + unsigned(sg) * 1024u);
                    const float dx0 = sDx[t0 * 2 + sg];
                    const float dx1 = sDx[t1 * 2 + sg];
                    float sq0, sq1, sq2, sq3;
                    if constexpr (!SM::kHalfA) {
                        const float aw_r0 = sAw[r0 * 2 + sg];
                        const float aw_r1 = sAw[r1 * 2 + sg];
                        sq0 = __fmul_rn(aw_r0, dx0);
                        sq1 = __fmul_rn(aw_r0, dx1);
                        sq2 = __fmul_rn(aw_r1, dx0);
                        sq3 = __fmul_rn(aw_r1, dx1);
                    }
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int s = 2 * sg + h;
                        const int l = 4 * cb + s;  // sequential piece index 0..15
                        int tv[4];
                        if (h == 0) mma_s8_z(tv, af, br[2 * sg + 0], zr);
                        else mma_s8_z(tv, af, zr, br[2 * sg + 1]);
                        int ov[4];
                        if constexpr (kQ3) {
                            if (h == 0) mma_s8_z(ov, afm, br[2 * sg + 0], zr);
                            else mma_s8_z(ov, afm, zr, br[2 * sg + 1]);
                        }
                        if constexpr (SM::kHalfA) {
                            const float aw_r0 = sAw[r0 * 4 + s];
                            const float aw_r1 = sAw[r1 * 4 + s];
                            sq0 = __fmul_rn(aw_r0, dx0);
                            sq1 = __fmul_rn(aw_r0, dx1);
                            sq2 = __fmul_rn(aw_r1, dx0);
                            sq3 = __fmul_rn(aw_r1, dx1);
                        }
                        float c0 = __fmul_rn(sq0, i2f_exact(tv[0]));
                        float c1 = __fmul_rn(sq1, i2f_exact(tv[1]));
                        float c2 = __fmul_rn(sq2, i2f_exact(tv[2]));
                        float c3 = __fmul_rn(sq3, i2f_exact(tv[3]));
                        if constexpr (kQ3) {
                            c0 = __fmaf_rn(sq0, i2f_exact(ov[0]), c0);
                            c1 = __fmaf_rn(sq1, i2f_exact(ov[1]), c1);
                            c2 = __fmaf_rn(sq2, i2f_exact(ov[2]), c2);
                            c3 = __fmaf_rn(sq3, i2f_exact(ov[3]), c3);
                        }
                        if constexpr (kNB) {
                            const float bo0 = sBoff[r0 * 8 + 2 * s];
                            const float bo1 = sBoff[r0 * 8 + 2 * s + 1];
                            const float bo2 = sBoff[r1 * 8 + 2 * s];
                            const float bo3 = sBoff[r1 * 8 + 2 * s + 1];
                            const float sx0 = sSx[t0 * 8 + 2 * s];
                            const float sx1 = sSx[t0 * 8 + 2 * s + 1];
                            const float sy0 = sSx[t1 * 8 + 2 * s];
                            const float sy1 = sSx[t1 * 8 + 2 * s + 1];
                            c0 = __fmaf_rn(-bo0, sx0, c0);
                            c0 = __fmaf_rn(-bo1, sx1, c0);
                            c1 = __fmaf_rn(-bo0, sy0, c1);
                            c1 = __fmaf_rn(-bo1, sy1, c1);
                            c2 = __fmaf_rn(-bo2, sx0, c2);
                            c2 = __fmaf_rn(-bo3, sx1, c2);
                            c3 = __fmaf_rn(-bo2, sy0, c3);
                            c3 = __fmaf_rn(-bo3, sy1, c3);
                        }
                        const float cj[4] = {c0, c1, c2, c3};
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            float v = cj[j];
                            if ((l & 1) == 1) v = __fadd_rn(s0[j], v);
                            if ((l & 3) == 3) v = __fadd_rn(s1[j], v);
                            if ((l & 7) == 7) v = __fadd_rn(s2[j], v);
                            if ((l & 15) == 15) v = __fadd_rn(s3[j], v);
                            if (l == 15) {
                                if constexpr (SPLITK_MODE) {
                                    const int r = blk & 3;
                                    if (r == 0) acc0[j] = __fadd_rn(acc0[j], v);
                                    else if (r == 1) acc1[j] = __fadd_rn(acc1[j], v);
                                    else if (r == 2) acc2[j] = __fadd_rn(acc2[j], v);
                                    else acc3[j] = __fadd_rn(acc3[j], v);
                                } else if constexpr (kQ3) {
                                    acc0[j] = __fadd_rn(acc0[j], v);
                                } else {
                                    if (blk & 1) acc1[j] = __fadd_rn(acc1[j], v);
                                    else acc0[j] = __fadd_rn(acc0[j], v);
                                }
                            } else {
                                if ((l & 1) == 0) s0[j] = v;
                                else if ((l & 3) != 3) s1[j] = v;
                                else if ((l & 7) != 7) s2[j] = v;
                                else s3[j] = v;
                            }
                        }
                    }
                }
            }

            __syncthreads();
        }
        rp_blk += blk_step_bytes;
    }

    // ---- final combine + output ----
    float res[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if constexpr (SPLITK_MODE) {
            res[j] = __fadd_rn(__fadd_rn(acc0[j], acc1[j]),
                               __fadd_rn(acc2[j], acc3[j]));
        } else if constexpr (kQ3) {
            res[j] = acc0[j];
        } else {
            res[j] = __fadd_rn(acc0[j], acc1[j]);
        }
    }
    const int rr0 = o0 + r0;
    const int rr1 = o0 + r1;
    auto put = [&](int t, int rr, float v) {
        if (rr >= O) return;
        if constexpr (SPLITK_MODE)
            P[(size_t(split) * size_t(T) + size_t(t)) * size_t(O) + size_t(rr)] = v;
        else
            Y[size_t(t) * size_t(O) + size_t(rr)] = v;
    };
    if (t0 < T) {
        put(t0, rr0, res[0]);
        put(t0, rr1, res[2]);
    }
    if (t1 < T) {
        put(t1, rr0, res[1]);
        put(t1, rr1, res[3]);
    }
}

__global__ void __launch_bounds__(256) split_combine_kernel(const float* __restrict__ P,
                                                            int total,
                                                            float* __restrict__ Y) {
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i >= total) return;
    const float p0 = P[i];
    const float p1 = P[size_t(total) + i];
    const float p2 = P[size_t(2) * size_t(total) + i];
    const float p3 = P[size_t(3) * size_t(total) + i];
    Y[i] = __fadd_rn(__fadd_rn(p0, p1), __fadd_rn(p2, p3));
}

template <int QT, bool SMEMTAB, bool SPLITK_MODE>
inline void launch_impl(const uint8_t* W, int64_t N, int64_t K, int T, const int8_t* qx,
                        const float* dx, const float* sx8, float* y, float* split_scratch,
                        cudaStream_t stream) {
    const int64_t rb = int64_t(row_bytes(QT, uint64_t(K)));
    const int smem = SmemLayout<QT>::kTotal;
    static bool attr_set = false;
    if (!attr_set) {
        if (smem > 48 * 1024) {
            cudaFuncSetAttribute(gemm_s8tc_kernel<QT, SMEMTAB, SPLITK_MODE>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        }
        if (getenv("MG_TC_DEBUG")) {
            cudaFuncAttributes fa;
            cudaFuncGetAttributes(&fa, gemm_s8tc_kernel<QT, SMEMTAB, SPLITK_MODE>);
            int occ = 0;
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &occ, gemm_s8tc_kernel<QT, SMEMTAB, SPLITK_MODE>, 128, smem);
            fprintf(stderr, "[fvs8] QT=%d sk=%d smem=%d regs=%d local=%d occ=%d blks\n",
                    QT, int(SPLITK_MODE), smem, fa.numRegs, int(fa.localSizeBytes), occ);
        }
        attr_set = true;
    }
    const int blocks = int((N + kBM - 1) / kBM);
    dim3 grid;
    grid.x = unsigned(blocks);
    grid.y = SPLITK_MODE ? 4u : 1u;
    grid.z = 1;
    gemm_s8tc_kernel<QT, SMEMTAB, SPLITK_MODE><<<grid, 128, smem, stream>>>(
        W, rb, int(N), T, int(K), qx, dx, sx8, y, split_scratch);
    if constexpr (SPLITK_MODE) {
        const int total = T * int(N);
        const int cblocks = (total + 255) / 256;
        split_combine_kernel<<<cblocks, 256, 0, stream>>>(split_scratch, total, y);
    }
}

template <int QT>
inline void launch_verify_s8tc(const uint8_t* W, int64_t N, int64_t K, int T,
                               const int8_t* qx, const float* dx, const float* sx8,
                               float* y, float* split_scratch, cudaStream_t stream) {
    constexpr bool kSM = fd::kTabBytes<QT>() > 0;
    if (N <= 512)
        launch_impl<QT, kSM, true>(W, N, K, T, qx, dx, sx8, y, split_scratch, stream);
    else
        launch_impl<QT, kSM, false>(W, N, K, T, qx, dx, sx8, y, split_scratch, stream);
}

}  // namespace fvs8
}  // namespace mg
