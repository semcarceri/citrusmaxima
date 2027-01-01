#pragma once
// Wave M5-2 prefill kernel: chunk-parallel exact WY/block-delta GDP (GDN)
// recurrence for Mistral 5 (3 Householder updates per token, 24 heads,
// qk=128, v=64). Two CTAs per head (48 CTAs total = 100% occupancy on the
// 48-SM RTX A5000): each CTA owns 32 of the 64 v rows of the head state.
// Chunks of C=16 tokens are processed sequentially per (head, v-half) with
// the state resident in registers across all chunks of a micro-batch.
//
// Algebra (identical to the sequential kernel up to f32 rounding; numerically
// stable for arbitrarily small per-token decays, including dec underflow):
//   Sequential per token t:  S <- dec_t * S; then for u=0..2:
//     d = S k_{t,u};  delta = beta_{t,u} (v_{t,u} - d);  S += delta k_{t,u}^T
//   Let gamma_t = prod_{s<=t} dec_s (per chunk), rprod[a][b] = prod_{s=a+1..b}
//   dec_s (all ratios in [0,1]; no division by gamma). For updates i = 3t+u
//   (M = 3C = 48) with physical displacements delta_i (v-dim vectors):
//     G = K K^T (48x48), P = K S0^T (48x64)
//     c_ij = 1 (same token) else rprod[t_j][t_i];  L[i][j] = -beta_i c_ij G_ij
//     delta_i = beta_i (v_i - gamma_{t_i} P_i) + sum_{j<i} L[i][j] delta_j
//     S_end = gamma_{C-1} S0 + sum_i rprod[t_i][C-1] delta_i k_i^T
//     o_t = gamma_t S0 q_t + sum_{i<=3t+2} rprod[t_i][t] delta_i (k_i . q_t),
//           scaled by out_scale * silu(gate_t)
// All tensor-core matmuls use hi+lo split f16 operands (22-bit precision)
// accumulated in f32 (3 terms: Whi*Xhi + Whi*Xlo + Wlo*Xhi), matching the
// sequential kernel to ~1e-6 relative.
//
// v-row split: all v-dependent phases (conv v, state split, G1 = [K;Q] S^T,
// triangular solve, delta split, S_delta update, O2T) operate on the CTA's
// 32 local v rows (global v rows vhalf*32 .. +31). k-side phases (conv q/k,
// rprod, G = K K^T, KQ, MoutT) are independent of v and duplicated per CTA.
// Every output element uses the same arithmetic order as the unsplit kernel.
//
// Included inside m5_prefill.cu's anonymous namespace after the shared
// helper definitions. Fast mode only; accurate_mode keeps gdn_fused_kernel.

namespace m5pf_w1 {

constexpr int kGdChunk = 16;
constexpr int kGdM = 3 * kGdChunk;  // 48 updates per chunk
constexpr int kGdVH = 32;           // v rows per CTA (two CTAs per head)
constexpr int kGdAStride = 136;     // halfs per row for K/Q/S (128 + 8 pad)
constexpr int kGdDStride = 56;      // halfs per row for delta^T (48 + 8 pad)

// Shared memory layout (all 16B aligned, total 99,648 B).
constexpr int kGdAHi = 0;                                   // [64][136] f16 (K 0..47, Q 48..63)
constexpr int kGdALo = 64 * kGdAStride * 2;                // 17408
constexpr int kGdR2 = 2 * 64 * kGdAStride * 2;             // 34816 overlay 34816 B
// R2 sub-offsets:
constexpr int kGdSSHi = 0;                                  // [64][136] f16 17408 B (use rows 0..31)
constexpr int kGdSSLo = 64 * kGdAStride * 2;               // 17408
constexpr int kGdPOff = 0;                                  // [48][68] f32 13056 B (cols 0..31 used)
constexpr int kGdDTHi = 16384;                              // [64][56] f16 7168 B (rows 0..31 used)
constexpr int kGdDTLo = kGdDTHi + 64 * kGdDStride * 2;     // 23552 (+7168=30720)
constexpr int kGdL = kGdR2 + 64 * kGdAStride * 2 * 2;       // 69632: [48][48] f32 9216 B
constexpr int kGdMoutHi = kGdL + 48 * 48 * 4;               // 78848: [16][48] f16 1536
constexpr int kGdMoutLo = kGdMoutHi + 16 * 48 * 2;          // 80384: 1536
constexpr int kGdO1 = kGdMoutLo + 16 * 48 * 2;              // 81920: [16][64] f32 4096 (cols 0..31 used)
constexpr int kGdV = kGdO1 + 16 * 64 * 4;                   // 86016: [48][64] f32 12288 (cols 0..31 used)
constexpr int kGdSmall = kGdV + 48 * 64 * 4;                // 98304
constexpr int kGdBeta = kGdSmall;                           // 48 f32 (192 B)
constexpr int kGdGamma = kGdBeta + 48 * 4;                  // 16 f32 (64 B)
constexpr int kGdDec = kGdGamma + 16 * 4;                   // 16 f32 (64 B)
constexpr int kGdRprod = kGdDec + 16 * 4;                   // [16][16] f32 (1024 B)
constexpr int kGdSmem = kGdRprod + 16 * 16 * 4;             // 99648 B

__global__ void __launch_bounds__(256, 1) gdn_chunk_kernel(
    int M, const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const float* __restrict__ gate,
    const float* __restrict__ conv_w, float* __restrict__ hist,
    const float* __restrict__ alpha, const float* __restrict__ beta,
    const float* __restrict__ ssm_a, const float* __restrict__ ssm_dt,
    float* __restrict__ Sbase, float* __restrict__ raw_out) {
    if (M <= 0) return;
    extern __shared__ __align__(16) uint8_t smem_gd[];
    const int h = int(blockIdx.x) % kNG;
    const int vhalf = int(blockIdx.x) / kNG;  // 0..1
    const int vbase = vhalf * kGdVH;          // global v-row base (0 or 32)
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t4 = lane & 3;

    uint16_t* sA_hi = reinterpret_cast<uint16_t*>(smem_gd + kGdAHi);
    uint16_t* sA_lo = reinterpret_cast<uint16_t*>(smem_gd + kGdALo);
    uint8_t* r2 = smem_gd + kGdR2;
    uint16_t* sS_hi = reinterpret_cast<uint16_t*>(r2 + kGdSSHi);
    uint16_t* sS_lo = reinterpret_cast<uint16_t*>(r2 + kGdSSLo);
    float* Pbuf = reinterpret_cast<float*>(r2 + kGdPOff);
    uint16_t* dT_hi = reinterpret_cast<uint16_t*>(r2 + kGdDTHi);
    uint16_t* dT_lo = reinterpret_cast<uint16_t*>(r2 + kGdDTLo);
    float* Lbuf = reinterpret_cast<float*>(smem_gd + kGdL);
    // Decay-weighted delta^T hi/lo for the state update reuses the dead Lbuf
    // (hi, 3.6 KB of 9.2 KB) and Vbuf (lo, 3.6 KB of 12.3 KB) regions.
    uint16_t* sdt_hi = reinterpret_cast<uint16_t*>(smem_gd + kGdL);
    uint16_t* sdt_lo = reinterpret_cast<uint16_t*>(smem_gd + kGdV);
    uint16_t* Mout_hi = reinterpret_cast<uint16_t*>(smem_gd + kGdMoutHi);
    uint16_t* Mout_lo = reinterpret_cast<uint16_t*>(smem_gd + kGdMoutLo);
    float* O1T = reinterpret_cast<float*>(smem_gd + kGdO1);
    float* Vbuf = reinterpret_cast<float*>(smem_gd + kGdV);
    float* beta_s = reinterpret_cast<float*>(smem_gd + kGdBeta);
    float* gamma_s = reinterpret_cast<float*>(smem_gd + kGdGamma);
    float* dec_s = reinterpret_cast<float*>(smem_gd + kGdDec);
    float* rprod = reinterpret_cast<float*>(smem_gd + kGdRprod);

    // ---- State registers (layout matches S_delta accumulators) ----
    // warp mg=warp>>2 (0..1): 16 local v rows; ngrp=warp&3 (0..3): 32 key
    // dims (4 n8 tiles). st[4][4] per lane.
    const int smg = warp >> 2;  // 0..1 (16 local v rows)
    const int sng = warp & 3;   // 0..3 (32 key dims)
    float* Sg = Sbase + size_t(h) * (kVD * kKD);
    float st[4][4];
#pragma unroll
    for (int tt = 0; tt < 4; ++tt) {
        const int col = sng * 32 + tt * 8 + 2 * t4;
        const int r0 = smg * 16 + g;
        const int r1 = r0 + 8;
        const int g0 = vbase + r0;
        const int g1 = vbase + r1;
        st[tt][0] = Sg[size_t(g0) * kKD + col];
        st[tt][1] = Sg[size_t(g0) * kKD + col + 1];
        st[tt][2] = Sg[size_t(g1) * kKD + col];
        st[tt][3] = Sg[size_t(g1) * kKD + col + 1];
    }

    // ---- Conv history in registers ----
    // Warps 0..3: q (warp 0) and k u=0..2 (warps 1..3), 4 dims/lane.
    // Warps 4..6: v u=0..2, 1 dim/lane (32 local v dims). Warp 7: beta/dec/gamma.
    int gch[4];
    float ch[4][3];
    float cw[4][4];
    int nchan = 0;
    if (warp < 4) {
        nchan = 4;
        const int d0 = lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = d0 + i;
            int gc;
            if (warp == 0) {
                gc = h * kKD + d;
            } else {
                const int u = warp - 1;
                gc = kQDim + (u * kNG + h) * kKD + d;
            }
            gch[i] = gc;
            ch[i][0] = hist[gc];
            ch[i][1] = hist[kConvCh + gc];
            ch[i][2] = hist[2 * kConvCh + gc];
            const float4 w4 = *reinterpret_cast<const float4*>(conv_w + size_t(gc) * 4);
            cw[i][0] = w4.x;
            cw[i][1] = w4.y;
            cw[i][2] = w4.z;
            cw[i][3] = w4.w;
        }
    } else if (warp < 7) {
        nchan = 1;
        const int u = warp - 4;
        const int d = vbase + lane;  // 1 dim per lane over this half's 32 v dims
        const int gc = kQDim + kKDim + (u * kNG + h) * kVD + d;
        gch[0] = gc;
        ch[0][0] = hist[gc];
        ch[0][1] = hist[kConvCh + gc];
        ch[0][2] = hist[2 * kConvCh + gc];
        const float4 w4 = *reinterpret_cast<const float4*>(conv_w + size_t(gc) * 4);
        cw[0][0] = w4.x;
        cw[0][1] = w4.y;
        cw[0][2] = w4.z;
        cw[0][3] = w4.w;
    }
    const float ssm_a_h = ssm_a[h];
    const float ssm_dt_h = ssm_dt[h];

    for (int t0 = 0; t0 < M; t0 += kGdChunk) {
        const int nt = (M - t0 < kGdChunk) ? (M - t0) : kGdChunk;
        (void)nt;
        // ---------------- Phase 0: conv + SiLU + L2 norm ----------------
        // Token-parallel: each 4-token group is computed independently from
        // the explicit history taps (no serial shift dependency), exposing
        // 16 independent SiLU evaluations per group while preserving the
        // exact convolution arithmetic order and history semantics.
        if (warp < 4) {
            const bool is_q = (warp == 0);
            const int u = is_q ? -1 : (warp - 1);
            const int d0 = lane * 4;
            const float* base_src = is_q
                ? (q + size_t(h) * kKD + d0)
                : (k + size_t(u * kNG + h) * kKD + d0);
            const size_t tstride = is_q ? size_t(kQDim) : size_t(kKDim);
            for (int g0 = 0; g0 < kGdChunk; g0 += 4) {
                const int tbase = t0 + g0;
                int nv = M - tbase;
                if (nv < 0) nv = 0;
                if (nv > 4) nv = 4;
                float raw[4][4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float4 x4 = make_float4(0.f, 0.f, 0.f, 0.f);
                    if (j < nv)
                        x4 = *reinterpret_cast<const float4*>(base_src +
                                                              size_t(tbase + j) * tstride);
                    raw[j][0] = x4.x; raw[j][1] = x4.y; raw[j][2] = x4.z; raw[j][3] = x4.w;
                }
                float sil[4][4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (j < nv) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float a = (j >= 3) ? raw[j - 3][i] : ch[i][j];
                            const float b = (j >= 2) ? raw[j - 2][i] : ch[i][j + 1];
                            const float c = (j >= 1) ? raw[j - 1][i] : ch[i][2];
                            const float d = raw[j][i];
                            const float acc = cw[i][0] * a + cw[i][1] * b +
                                              cw[i][2] * c + cw[i][3] * d;
                            sil[j][i] = __fdividef(acc, 1.0f + __expf(-acc));
                        }
                    } else {
#pragma unroll
                        for (int i = 0; i < 4; ++i) sil[j][i] = 0.f;
                    }
                }
                float ss[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (j < nv) {
#pragma unroll
                        for (int i = 0; i < 4; ++i)
                            ss[j] = fmaf(sil[j][i], sil[j][i], ss[j]);
                    }
                }
                for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (j < nv)
                            ss[j] += __shfl_xor_sync(0xffffffffu, ss[j], off);
                    }
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int tloc = g0 + j;
                    const int row = is_q ? (48 + tloc) : (3 * tloc + u);
                    uint16_t* dsth = sA_hi + size_t(row) * kGdAStride + d0;
                    uint16_t* dstl = sA_lo + size_t(row) * kGdAStride + d0;
                    if (j < nv) {
                        const float inv = 1.0f / sqrtf(ss[j] + 1e-6f);
                        __half hh[4], ll[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i)
                            split_hi_lo(sil[j][i] * inv, hh[i], ll[i]);
                        uint2 wh, wl;
                        const __half2 ph0 = __halves2half2(hh[0], hh[1]);
                        const __half2 ph1 = __halves2half2(hh[2], hh[3]);
                        const __half2 pl0 = __halves2half2(ll[0], ll[1]);
                        const __half2 pl1 = __halves2half2(ll[2], ll[3]);
                        wh.x = *reinterpret_cast<const uint32_t*>(&ph0);
                        wh.y = *reinterpret_cast<const uint32_t*>(&ph1);
                        wl.x = *reinterpret_cast<const uint32_t*>(&pl0);
                        wl.y = *reinterpret_cast<const uint32_t*>(&pl1);
                        *reinterpret_cast<uint2*>(dsth) = wh;
                        *reinterpret_cast<uint2*>(dstl) = wl;
                    } else {
                        const uint2 z = make_uint2(0u, 0u);
                        *reinterpret_cast<uint2*>(dsth) = z;
                        *reinterpret_cast<uint2*>(dstl) = z;
                    }
                }
                // Advance conv history by the valid tokens of this group.
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (nv == 4) {
                        ch[i][0] = raw[1][i]; ch[i][1] = raw[2][i]; ch[i][2] = raw[3][i];
                    } else if (nv == 3) {
                        ch[i][0] = raw[0][i]; ch[i][1] = raw[1][i]; ch[i][2] = raw[2][i];
                    } else if (nv == 2) {
                        ch[i][0] = ch[i][2]; ch[i][1] = raw[0][i]; ch[i][2] = raw[1][i];
                    } else if (nv == 1) {
                        ch[i][0] = ch[i][1]; ch[i][1] = ch[i][2]; ch[i][2] = raw[0][i];
                    }
                }
            }
        } else if (warp < 7) {
            const int u = warp - 4;
            const int d = vbase + lane;
            const float* vsrc = v + size_t(u * kNG + h) * kVD + d;
            for (int g0 = 0; g0 < kGdChunk; g0 += 4) {
                const int tbase = t0 + g0;
                int nv = M - tbase;
                if (nv < 0) nv = 0;
                if (nv > 4) nv = 4;
                float raw[4];
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    raw[j] = (j < nv) ? vsrc[size_t(tbase + j) * kVDim] : 0.f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float* dstv = Vbuf + size_t(3 * (g0 + j) + u) * 64 + lane;
                    if (j < nv) {
                        const float a = (j >= 3) ? raw[j - 3] : ch[0][j];
                        const float b = (j >= 2) ? raw[j - 2] : ch[0][j + 1];
                        const float c = (j >= 1) ? raw[j - 1] : ch[0][2];
                        const float dd = raw[j];
                        const float acc = cw[0][0] * a + cw[0][1] * b +
                                          cw[0][2] * c + cw[0][3] * dd;
                        *dstv = __fdividef(acc, 1.0f + __expf(-acc));
                    } else {
                        *dstv = 0.f;
                    }
                }
                if (nv == 4) {
                    ch[0][0] = raw[1]; ch[0][1] = raw[2]; ch[0][2] = raw[3];
                } else if (nv == 3) {
                    ch[0][0] = raw[0]; ch[0][1] = raw[1]; ch[0][2] = raw[2];
                } else if (nv == 2) {
                    ch[0][0] = ch[0][2]; ch[0][1] = raw[0]; ch[0][2] = raw[1];
                } else if (nv == 1) {
                    ch[0][0] = ch[0][1]; ch[0][1] = ch[0][2]; ch[0][2] = raw[0];
                }
            }
        } else {
            // warp 7: beta, dec, cumulative gamma and decay-ratio table
            if (lane < kGdChunk) {
                const int t = lane;
                const int tt = t0 + t;
                if (tt < M) {
                    const float x = alpha[size_t(tt) * kNG + h] + ssm_dt_h;
                    dec_s[t] = expf(ssm_a_h * pf_softplus(x));
#pragma unroll
                    for (int u = 0; u < kR; ++u)
                        beta_s[3 * t + u] =
                            pf_sigmoid(beta[size_t(tt) * kNG * kR + u * kNG + h]);
                } else {
                    dec_s[t] = 1.0f;
#pragma unroll
                    for (int u = 0; u < kR; ++u) beta_s[3 * t + u] = 0.f;
                }
            }
            __syncwarp();
            if (lane < kGdChunk) {
                float acc = 1.0f;
                rprod[lane * kGdChunk + lane] = 1.0f;
                for (int b = lane + 1; b < kGdChunk; ++b) {
                    acc *= dec_s[b];
                    rprod[lane * kGdChunk + b] = acc;
                }
            }
            if (lane == kGdChunk) {
                float gg = 1.0f;
#pragma unroll
                for (int t = 0; t < kGdChunk; ++t) {
                    gg *= dec_s[t];
                    gamma_s[t] = gg;
                }
            }
        }
        __syncthreads();

        // ---------------- Phase 1: G = K K^T -> Lbuf (Lneg) ----------------
        if (warp < 6) {
            const int gm = warp % 3;      // m16 row tile (K rows)
            const int gh = warp / 3;      // 0..1: 24-col half
            const int ncol0 = gh * 24;
            float accG[3][4];
#pragma unroll
            for (int tt = 0; tt < 3; ++tt)
#pragma unroll
                for (int qq = 0; qq < 4; ++qq) accG[tt][qq] = 0.f;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t ah[4], al[4], bh[4], bl[4], bh2[2], bl2[2];
                ldm_a_x4(ah, sA_hi, gm * 16, ks * 16, kGdAStride);
                ldm_a_x4(al, sA_lo, gm * 16, ks * 16, kGdAStride);
                ldm_b_x4(bh, sA_hi, ncol0, ks * 16, kGdAStride);
                ldm_b_x4(bl, sA_lo, ncol0, ks * 16, kGdAStride);
                ldm_b_x2(bh2, sA_hi, ncol0 + 16, ks * 16, kGdAStride);
                ldm_b_x2(bl2, sA_lo, ncol0 + 16, ks * 16, kGdAStride);
                pf_mma_m16n8k16(accG[0], ah, bh[0], bh[1]);
                pf_mma_m16n8k16(accG[0], ah, bl[0], bl[1]);
                pf_mma_m16n8k16(accG[0], al, bh[0], bh[1]);
                pf_mma_m16n8k16(accG[1], ah, bh[2], bh[3]);
                pf_mma_m16n8k16(accG[1], ah, bl[2], bl[3]);
                pf_mma_m16n8k16(accG[1], al, bh[2], bh[3]);
                pf_mma_m16n8k16(accG[2], ah, bh2[0], bh2[1]);
                pf_mma_m16n8k16(accG[2], ah, bl2[0], bl2[1]);
                pf_mma_m16n8k16(accG[2], al, bh2[0], bh2[1]);
            }
            const int i0 = gm * 16 + g;
            const int i1 = i0 + 8;
            const int ti0 = i0 / 3;
            const int ti1 = i1 / 3;
            const float bi0 = -beta_s[i0];
            const float bi1 = -beta_s[i1];
            auto lw = [&](int i, int ti, float bi, int j, float v) {
                if (j < i) {
                    const int tj = j / 3;
                    const float c = (tj == ti) ? 1.0f : rprod[tj * kGdChunk + ti];
                    Lbuf[i * 48 + j] = bi * c * v;
                }
            };
#pragma unroll
            for (int tt = 0; tt < 3; ++tt) {
                const int j0 = ncol0 + tt * 8 + 2 * t4;
                lw(i0, ti0, bi0, j0, accG[tt][0]);
                lw(i0, ti0, bi0, j0 + 1, accG[tt][1]);
                lw(i1, ti1, bi1, j0, accG[tt][2]);
                lw(i1, ti1, bi1, j0 + 1, accG[tt][3]);
            }
        }

        // ---------------- Phase 2: KQ = K Q^T -> MoutT hi/lo ----------------
        if (warp < 6) {
            const int gm = warp % 3;
            const int gh = warp / 3;  // 0..1: 8-token half
            float accQ[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t ah[4], al[4], bh2[2], bl2[2];
                ldm_a_x4(ah, sA_hi, gm * 16, ks * 16, kGdAStride);
                ldm_a_x4(al, sA_lo, gm * 16, ks * 16, kGdAStride);
                ldm_b_x2(bh2, sA_hi, 48 + gh * 8, ks * 16, kGdAStride);
                ldm_b_x2(bl2, sA_lo, 48 + gh * 8, ks * 16, kGdAStride);
                pf_mma_m16n8k16(accQ, ah, bh2[0], bh2[1]);
                pf_mma_m16n8k16(accQ, ah, bl2[0], bl2[1]);
                pf_mma_m16n8k16(accQ, al, bh2[0], bh2[1]);
            }
            const int it[2] = {gm * 16 + g, gm * 16 + g + 8};
            const int tt0 = gh * 8 + 2 * t4;
            const float vals[4] = {accQ[0], accQ[1], accQ[2], accQ[3]};
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int ii = it[rr];
#pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    const int tcol = tt0 + cc;
                    const float raw = vals[rr * 2 + cc];
                    const int ti = ii / 3;
                    const float val =
                        (ii <= 3 * tcol + 2) ? raw * rprod[ti * kGdChunk + tcol] : 0.f;
                    __half hh, ll;
                    split_hi_lo(val, hh, ll);
                    Mout_hi[tcol * 48 + ii] = __half_as_ushort(hh);
                    Mout_lo[tcol * 48 + ii] = __half_as_ushort(ll);
                }
            }
        }
        __syncthreads();

        // ---------------- Phase 3: split state -> sS hi/lo (32 local rows) --
#pragma unroll
        for (int tt = 0; tt < 4; ++tt) {
            const int col = sng * 32 + tt * 8 + 2 * t4;
            const int r0 = smg * 16 + g;
            const int r1 = r0 + 8;
            __half h0, l0, h1, l1;
            split_hi_lo(st[tt][0], h0, l0);
            split_hi_lo(st[tt][1], h1, l1);
            *reinterpret_cast<__half2*>(sS_hi + size_t(r0) * kGdAStride + col) =
                __halves2half2(h0, h1);
            *reinterpret_cast<__half2*>(sS_lo + size_t(r0) * kGdAStride + col) =
                __halves2half2(l0, l1);
            split_hi_lo(st[tt][2], h0, l0);
            split_hi_lo(st[tt][3], h1, l1);
            *reinterpret_cast<__half2*>(sS_hi + size_t(r1) * kGdAStride + col) =
                __halves2half2(h0, h1);
            *reinterpret_cast<__half2*>(sS_lo + size_t(r1) * kGdAStride + col) =
                __halves2half2(l0, l1);
        }
        __syncthreads();

        // ---------------- Phase 4: G1 = [K;Q] @ S0^T -> P, O1T ----------------
        // gm = warp>>1 (0..3: 16 rows of [K;Q]); gn = warp&1 (0..1: 16 local
        // v cols = 2 n8 tiles). acc1[2][4] per lane.
        {
            const int gm = warp >> 1;
            const int gn = warp & 1;
            float acc1[2][4];
#pragma unroll
            for (int tt = 0; tt < 2; ++tt)
#pragma unroll
                for (int qq = 0; qq < 4; ++qq) acc1[tt][qq] = 0.f;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t ah[4], al[4], bh[4], bl[4];
                ldm_a_x4(ah, sA_hi, gm * 16, ks * 16, kGdAStride);
                ldm_a_x4(al, sA_lo, gm * 16, ks * 16, kGdAStride);
                ldm_b_x4(bh, sS_hi, gn * 16, ks * 16, kGdAStride);
                ldm_b_x4(bl, sS_lo, gn * 16, ks * 16, kGdAStride);
                pf_mma_m16n8k16(acc1[0], ah, bh[0], bh[1]);
                pf_mma_m16n8k16(acc1[0], ah, bl[0], bl[1]);
                pf_mma_m16n8k16(acc1[0], al, bh[0], bh[1]);
                pf_mma_m16n8k16(acc1[1], ah, bh[2], bh[3]);
                pf_mma_m16n8k16(acc1[1], ah, bl[2], bl[3]);
                pf_mma_m16n8k16(acc1[1], al, bh[2], bh[3]);
            }
            __syncthreads();  // sS reads finished before overwriting R2 with P
            const int r0 = gm * 16 + g;
            const int r1 = r0 + 8;
#pragma unroll
            for (int tt = 0; tt < 2; ++tt) {
                const int col = gn * 16 + tt * 8 + 2 * t4;
                if (gm < 3) {
                    *reinterpret_cast<float2*>(Pbuf + r0 * 68 + col) =
                        make_float2(acc1[tt][0], acc1[tt][1]);
                    *reinterpret_cast<float2*>(Pbuf + r1 * 68 + col) =
                        make_float2(acc1[tt][2], acc1[tt][3]);
                } else {
                    *reinterpret_cast<float2*>(O1T + (r0 - 48) * 64 + col) =
                        make_float2(acc1[tt][0], acc1[tt][1]);
                    *reinterpret_cast<float2*>(O1T + (r1 - 48) * 64 + col) =
                        make_float2(acc1[tt][2], acc1[tt][3]);
                }
            }
        }
        __syncthreads();

        // ---------------- Phase 5: f32 triangular solve for delta ----------
        // Blocked forward substitution (4-row blocks): off-diagonal updates
        // use all 4*32 threads per block, diagonal 4x4 solves use one thread
        // per v column. 1.9x faster than the scalar solve.
        {
            for (int idx = tid; idx < kGdM * kGdVH; idx += 256) {
                const int i = idx >> 5;
                const int c = idx & 31;
                const int tok = i / 3;
                Pbuf[i * 68 + c] = beta_s[i] * (Vbuf[i * 64 + c] -
                                                gamma_s[tok] * Pbuf[i * 68 + c]);
            }
            __syncthreads();
            for (int b = 0; b < 12; ++b) {
                const int b0 = b * 4;
                if (tid < 4 * 32) {
                    const int ii = tid >> 5;
                    const int c = tid & 31;
                    const int i = b0 + ii;
                    const float* Lrow = Lbuf + i * 48;
                    float s = 0.f;
                    for (int j = 0; j < b0; ++j)
                        s = fmaf(Lrow[j], Pbuf[j * 68 + c], s);
                    Pbuf[i * 68 + c] += s;
                }
                __syncthreads();
                if (tid < 32) {
                    const int c = tid;
                    for (int ii = 0; ii < 4; ++ii) {
                        const int i = b0 + ii;
                        const float* Lrow = Lbuf + i * 48;
                        float s = Pbuf[i * 68 + c];
                        for (int j = b0; j < i; ++j)
                            s = fmaf(Lrow[j], Pbuf[j * 68 + c], s);
                        Pbuf[i * 68 + c] = s;
                    }
                }
                __syncthreads();
            }
        }
        __syncthreads();

        // ---------------- Phase 6: split delta^T -> dT (output) and
        // F_i-weighted sdt (state update) hi/lo ----------------------------
        for (int idx = tid; idx < kGdM * kGdVH; idx += 256) {
            const int i = idx / kGdVH;
            const int vcol = idx - i * kGdVH;
            const int tok = i / 3;
            const float dv = Pbuf[i * 68 + vcol];
            __half hh, ll;
            split_hi_lo(dv, hh, ll);
            const int off_dt = vcol * kGdDStride + i;
            dT_hi[off_dt] = __half_as_ushort(hh);
            dT_lo[off_dt] = __half_as_ushort(ll);
            const float sv = dv * rprod[tok * kGdChunk + (kGdChunk - 1)];
            split_hi_lo(sv, hh, ll);
            sdt_hi[off_dt] = __half_as_ushort(hh);
            sdt_lo[off_dt] = __half_as_ushort(ll);
        }
        __syncthreads();

        // ---------------- Phase 7: S_delta = delta^T @ K, update state ----
        // smg = warp>>2 (0..1: 16 local v rows); sng = warp&3 (0..3: 32 key
        // dims = 4 n8 tiles). accS[4][4] matches st[4][4] layout.
        {
            float accS[4][4];
#pragma unroll
            for (int tt = 0; tt < 4; ++tt)
#pragma unroll
                for (int qq = 0; qq < 4; ++qq) accS[tt][qq] = 0.f;
#pragma unroll
            for (int ks = 0; ks < 3; ++ks) {
                uint32_t ah[4], al[4];
                ldm_a_x4(ah, sdt_hi, smg * 16, ks * 16, kGdDStride);
                ldm_a_x4(al, sdt_lo, smg * 16, ks * 16, kGdDStride);
#pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    const int n0d = sng * 32 + pair * 16;
                    uint32_t bh[4], bl[4];
                    ldm_b_x4_trans(bh, sA_hi, ks * 16, n0d, kGdAStride);
                    ldm_b_x4_trans(bl, sA_lo, ks * 16, n0d, kGdAStride);
                    const int tt0 = pair * 2;
                    pf_mma_m16n8k16(accS[tt0], ah, bh[0], bh[1]);
                    pf_mma_m16n8k16(accS[tt0], ah, bl[0], bl[1]);
                    pf_mma_m16n8k16(accS[tt0], al, bh[0], bh[1]);
                    pf_mma_m16n8k16(accS[tt0 + 1], ah, bh[2], bh[3]);
                    pf_mma_m16n8k16(accS[tt0 + 1], ah, bl[2], bl[3]);
                    pf_mma_m16n8k16(accS[tt0 + 1], al, bh[2], bh[3]);
                }
            }
            const float gl = gamma_s[kGdChunk - 1];
#pragma unroll
            for (int tt = 0; tt < 4; ++tt) {
                st[tt][0] = gl * st[tt][0] + accS[tt][0];
                st[tt][1] = gl * st[tt][1] + accS[tt][1];
                st[tt][2] = gl * st[tt][2] + accS[tt][2];
                st[tt][3] = gl * st[tt][3] + accS[tt][3];
            }
        }

        // ---------------- Phase 8: O2T = MoutT @ delta^T; epilogue ---------
        if (warp < 4) {
            float acc2[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks = 0; ks < 3; ++ks) {
                uint32_t ah[4], al[4], bh[2], bl[2];
                ldm_a_x4(ah, Mout_hi, 0, ks * 16, 48);
                ldm_a_x4(al, Mout_lo, 0, ks * 16, 48);
                ldm_b_x2(bh, dT_hi, warp * 8, ks * 16, kGdDStride);
                ldm_b_x2(bl, dT_lo, warp * 8, ks * 16, kGdDStride);
                pf_mma_m16n8k16(acc2, ah, bh[0], bh[1]);
                pf_mma_m16n8k16(acc2, ah, bl[0], bl[1]);
                pf_mma_m16n8k16(acc2, al, bh[0], bh[1]);
            }
            constexpr float out_scale = 0.08838834764831845f;
            const int r0 = warp * 8 + 2 * t4;  // local v col 0..31
            const int trows[2] = {g, g + 8};
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int t = trows[rr];
                const int tt = t0 + t;
                if (t >= 16 || tt >= M) continue;
                const float gmul = out_scale;
                const float g1 = gamma_s[t];
                const size_t obase = size_t(tt) * kGDim + size_t(h) * kVD + vbase + r0;
                const float gv0 = gate[obase];
                const float gv1 = gate[obase + 1];
                const float s0 =
                    (acc2[rr * 2 + 0] + g1 * O1T[t * 64 + r0]) * gmul * pf_silu(gv0);
                const float s1 =
                    (acc2[rr * 2 + 1] + g1 * O1T[t * 64 + r0 + 1]) * gmul * pf_silu(gv1);
                *reinterpret_cast<float2*>(raw_out + obase) = make_float2(s0, s1);
            }
        }
        __syncthreads();
    }

    // ---- Store state and conv history ----
#pragma unroll
    for (int tt = 0; tt < 4; ++tt) {
        const int col = sng * 32 + tt * 8 + 2 * t4;
        const int r0 = smg * 16 + g;
        const int r1 = r0 + 8;
        const int g0 = vbase + r0;
        const int g1 = vbase + r1;
        Sg[size_t(g0) * kKD + col] = st[tt][0];
        Sg[size_t(g0) * kKD + col + 1] = st[tt][1];
        Sg[size_t(g1) * kKD + col] = st[tt][2];
        Sg[size_t(g1) * kKD + col + 1] = st[tt][3];
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < nchan) {
            // q/k channels are identical across both v-half CTAs: write once.
            if (warp >= 4 || vhalf == 0) {
                const int gc = gch[i];
                hist[gc] = ch[i][0];
                hist[kConvCh + gc] = ch[i][1];
                hist[2 * kConvCh + gc] = ch[i][2];
            }
        }
    }
}

inline void gdn_chunk_launch(int M, const float* q, const float* k, const float* v,
                             const float* gate, const float* conv_w, float* hist,
                             const float* alpha, const float* beta, const float* ssm_a,
                             const float* ssm_dt, float* Sbase, float* raw_out,
                             cudaStream_t stream = 0) {
    if (M <= 0) return;
    static bool attr_set = false;
    if (!attr_set) {
        M5PF_TRY(cudaFuncSetAttribute(gdn_chunk_kernel,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, kGdSmem));
        attr_set = true;
    }
    gdn_chunk_kernel<<<kNG * 2, 256, kGdSmem, stream>>>(M, q, k, v, gate, conv_w, hist,
                                                       alpha, beta, ssm_a, ssm_dt, Sbase,
                                                       raw_out);
}

}  // namespace m5pf_w1
