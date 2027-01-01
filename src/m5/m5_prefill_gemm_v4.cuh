#pragma once
// Wave M5-2 prefill kernels: F16 tensor-core GEMM v4 (tile 128 outputs x
// 256 tokens x BK=32, 3-stage cp.async ring) and split-hi/lo exact-FP32-
// accumulation TC GEMM for FP32 router gate / alpha+beta projections.
//
// Included inside m5_prefill.cu's anonymous namespace after the shared
// cp.async/mma/ldmatrix helpers (pf_cp_async_16, pf_mma_m16n8k16, ...).
// Does not touch accurate_mode code paths (callers gate on !hp_dense_).

namespace m5pf_w1 {

// ---------------------------------------------------------------------------
// F16 GEMM v4: BM=128 output rows, BN=256 tokens, BK=32, 8 warps, 3-stage
// cp.async. Registers: 2 m16 x 16 n8 = 128 fp32 accumulators per lane.
// Semantics/epilogues identical to f16_gemm_kernel (EPI 0..4), bit-exact
// per output element (same K order of m16n8k16 accumulation).
// ---------------------------------------------------------------------------
constexpr int kG4BM = 128;
constexpr int kG4BN = 256;
constexpr int kG4BK = 32;
constexpr int kG4Stride = 20;  // uint32 per row (32 halfs + 4 pad, 16B aligned)
constexpr int kG4A = kG4BM * kG4Stride * 4;
constexpr int kG4B = kG4BN * kG4Stride * 4;
constexpr int kG4Smem = 3 * (kG4A + kG4B);

template <int EPI, bool SWAP = false>
__global__ void __launch_bounds__(256, 1) f16_gemm_v4_kernel(
    const uint16_t* __restrict__ W, int O, const uint16_t* __restrict__ X, int M, int K,
    void* __restrict__ Y, const float* __restrict__ add_src) {
    extern __shared__ __align__(16) uint8_t smem_g4[];
    const int o0 = int(SWAP ? blockIdx.y : blockIdx.x) * kG4BM;
    const int m0 = int(SWAP ? blockIdx.x : blockIdx.y) * kG4BN;
    if (o0 >= O || m0 >= M) return;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int mg = warp >> 1;  // 0..3: 32-row group (2 m16 tiles)
    const int ng = warp & 1;   // 0..1: 128-token group (16 n8 tiles)
    const int nbk = K / kG4BK;
    auto raw_a = [&](int stage) {
        return reinterpret_cast<uint32_t*>(smem_g4 + stage * kG4A);
    };
    auto raw_b = [&](int stage) {
        return reinterpret_cast<uint32_t*>(smem_g4 + 3 * kG4A + stage * kG4B);
    };
    auto issue = [&](int kb, int stage) {
        uint32_t* sa = raw_a(stage);
        uint32_t* sb = raw_b(stage);
        // A: 128 output rows x 4 chunks of 16B = 512 chunks (2 per thread).
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int c = tid + i * 256;
            const int row = c >> 2;
            const int ch = c & 3;
            const int grow = o0 + row;
            if (grow < O)
                pf_cp_async_16(sa + row * kG4Stride + ch * 4,
                               W + size_t(grow) * size_t(K) + size_t(kb) * kG4BK + ch * 8);
            else
                pf_cp_async_16_zfill(sa + row * kG4Stride + ch * 4,
                                     W + size_t(kb) * kG4BK + ch * 8, 0);
        }
        // B: 256 token rows x 4 chunks of 16B = 1024 chunks (4 per thread).
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = tid + i * 256;
            const int tok = c >> 2;
            const int ch = c & 3;
            const int gtok = m0 + tok;
            if (gtok < M)
                pf_cp_async_16(sb + tok * kG4Stride + ch * 4,
                               X + size_t(gtok) * size_t(K) + size_t(kb) * kG4BK + ch * 8);
            else
                pf_cp_async_16_zfill(sb + tok * kG4Stride + ch * 4,
                                     X + size_t(kb) * kG4BK + ch * 8, 0);
        }
    };
    issue(0, 0);
    pf_cp_async_commit();
    if (nbk > 1) {
        issue(1, 1);
        pf_cp_async_commit();
    }
    float acc[2][16][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 16; ++nt)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[mt][nt][q] = 0.f;
    const int ld_row = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ld_col = ((lane >> 4) & 1) * 4;
    const int b_tok_off = (lane & 7) + ((lane >> 4) & 1) * 8;
    const int b_koff = ((lane >> 3) & 1) * 4;
    for (int kb = 0; kb < nbk; ++kb) {
        const int stage = kb % 3;
        if (kb + 1 < nbk)
            pf_cp_async_wait<1>();
        else
            pf_cp_async_wait<0>();
        __syncthreads();
        const uint32_t* sa = raw_a(stage);
        const uint32_t* sb = raw_b(stage);
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            uint32_t a0[4], a1[4];
            pf_ldmatrix_x4(a0, sa + (mg * 32 + ld_row) * kG4Stride + s * 8 + ld_col);
            pf_ldmatrix_x4(a1, sa + (mg * 32 + 16 + ld_row) * kG4Stride + s * 8 + ld_col);
#pragma unroll
            for (int pair = 0; pair < 8; ++pair) {
                const int nt0 = pair * 2;
                uint32_t b[4];
                pf_ldmatrix_x4(b, sb + (ng * 128 + nt0 * 8 + b_tok_off) * kG4Stride +
                                      s * 8 + b_koff);
                pf_mma_m16n8k16(acc[0][nt0], a0, b[0], b[1]);
                pf_mma_m16n8k16(acc[0][nt0 + 1], a0, b[2], b[3]);
                pf_mma_m16n8k16(acc[1][nt0], a1, b[0], b[1]);
                pf_mma_m16n8k16(acc[1][nt0 + 1], a1, b[2], b[3]);
            }
        }
        __syncthreads();
        if (kb + 2 < nbk) {
            issue(kb + 2, (kb + 2) % 3);
            pf_cp_async_commit();
        }
    }
    // Epilogue: reuse smem base as per-warp [8 tokens][16 rows] transpose buf.
    float* ob = reinterpret_cast<float*>(smem_g4) + size_t(warp) * 128;
    const int g = lane >> 2;
    const int t4 = lane & 3;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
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
                float4 v = *reinterpret_cast<const float4*>(ob + tl * 16 + roff);
                if constexpr (EPI == 2 || EPI == 3) {
                    v.x = pf_clamp_relu2(v.x);
                    v.y = pf_clamp_relu2(v.y);
                    v.z = pf_clamp_relu2(v.z);
                    v.w = pf_clamp_relu2(v.w);
                }
                if constexpr (EPI == 4) {
                    const float4 a = *reinterpret_cast<const float4*>(
                        add_src + size_t(tok) * size_t(O) + size_t(gr));
                    v.x += a.x;
                    v.y += a.y;
                    v.z += a.z;
                    v.w += a.w;
                }
                if constexpr (EPI == 0 || EPI == 3 || EPI == 4) {
                    *reinterpret_cast<float4*>(reinterpret_cast<float*>(Y) +
                                               size_t(tok) * size_t(O) + size_t(gr)) = v;
                } else {
                    const __half2 h0 = __floats2half2_rn(v.x, v.y);
                    const __half2 h1 = __floats2half2_rn(v.z, v.w);
                    uint2 o;
                    o.x = *reinterpret_cast<const uint32_t*>(&h0);
                    o.y = *reinterpret_cast<const uint32_t*>(&h1);
                    *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(Y) +
                                              size_t(tok) * size_t(O) + size_t(gr)) = o;
                }
            }
            __syncwarp();
        }
    }
}

template <int EPI, bool SWAP = false>
void f16_gemm_v4_epi(const uint16_t* W, int O, const uint16_t* X, int M, int K, void* Y,
                     const float* add_src, cudaStream_t stream) {
    if (M <= 0 || O <= 0 || K <= 0) return;
    static bool attr_set = false;
    if (!attr_set) {
        M5PF_TRY(cudaFuncSetAttribute(f16_gemm_v4_kernel<EPI, SWAP>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, kG4Smem));
        attr_set = true;
    }
    const int no = (O + kG4BM - 1) / kG4BM;
    const int nm = (M + kG4BN - 1) / kG4BN;
    dim3 grid = SWAP ? dim3(nm, no) : dim3(no, nm);
    f16_gemm_v4_kernel<EPI, SWAP><<<grid, 256, kG4Smem, stream>>>(W, O, X, M, K, Y, add_src);
}

inline void f16_gemm_v4(const uint16_t* W, int O, const uint16_t* X, int M, int K, void* Y,
                        int epi, const float* add_src = nullptr,
                        cudaStream_t stream = 0) {
    switch (epi) {
        case 0: f16_gemm_v4_epi<0>(W, O, X, M, K, Y, add_src, stream); break;
        case 1: f16_gemm_v4_epi<1>(W, O, X, M, K, Y, add_src, stream); break;
        case 2: f16_gemm_v4_epi<2>(W, O, X, M, K, Y, add_src, stream); break;
        case 3: f16_gemm_v4_epi<3>(W, O, X, M, K, Y, add_src, stream); break;
        case 4: f16_gemm_v4_epi<4>(W, O, X, M, K, Y, add_src, stream); break;
        default: throw std::runtime_error("f16_gemm_v4: bad epi");
    }
}

// Heuristic dispatch between v3 (128x128) and v4 (128x256). v4 is used once
// M >= 768 (micro-batches of 1024) or exact 256-multiple medium M with enough
// CTAs to fill the GPU.
inline bool use_gemm_v4(int O, int M) {
    if (M >= 768) {
        const int ctas = ((O + 127) / 128) * ((M + 255) / 256);
        return ctas >= 92;  // need enough 1-CTA/SM blocks to fill the GPU
    }
    if (M >= 512 && (M % 256) == 0) {
        const int ctas = ((O + 127) / 128) * (M / 256);
        if (ctas >= 92) return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Split hi+lo F16 TC GEMM for FP32 operands (router gate_inp, GDN alpha/beta).
// Computes Y = W_hi*X_hi + W_hi*X_lo + W_lo*X_hi with FP32 mma accumulation.
// W_hi/lo are precomputed [N][K] f16; X_hi/lo are [M][K] f16 produced by
// convert_split_kernel. Tile BM=64 output rows x BN=64 tokens x BK=32,
// 8 warps, 3-stage cp.async (enough CTAs at M=1024 to fill 46 SMs).
// EPI=0: Y f32 [M][N] (row-major token x output), bounds row<N.
// EPI=1: narrow packed alpha/beta: N=128 padded, columns <24 -> alpha
//        [M][24], columns 24..95 -> beta [M][72], columns >=96 dropped.
// ---------------------------------------------------------------------------
constexpr int kS3BM = 64;
constexpr int kS3BN = 64;
constexpr int kS3BK = 32;
constexpr int kS3Stride = 20;
constexpr int kS3A = kS3BM * kS3Stride * 4;   // one of W_hi/W_lo
constexpr int kS3B = kS3BN * kS3Stride * 4;   // one of X_hi/X_lo
constexpr int kS3Smem = 3 * 2 * (kS3A + kS3B);

template <int EPI>
__global__ void __launch_bounds__(256, 1) split3_gemm_kernel(
    const uint16_t* __restrict__ Whi, const uint16_t* __restrict__ Wlo,
    const uint16_t* __restrict__ Xhi, const uint16_t* __restrict__ Xlo, int M, int N,
    int K, void* __restrict__ Y0, void* __restrict__ Y1) {
    extern __shared__ __align__(16) uint8_t smem_s3[];
    const int o0 = int(blockIdx.x) * kS3BM;
    const int m0 = int(blockIdx.y) * kS3BN;
    if (o0 >= N || m0 >= M) return;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int mg = warp >> 1;  // 0..3: 16 output rows (1 m16 tile)
    const int ng = warp & 1;   // 0..1: 32 tokens (4 n8 tiles)
    const int nbk = K / kS3BK;
    // Stage layout: [stage][2 (hi,lo)][A then B]
    auto raw_w = [&](int stage, int hl) {
        return reinterpret_cast<uint32_t*>(smem_s3 + stage * 2 * (kS3A + kS3B) +
                                          hl * (kS3A + kS3B));
    };
    auto raw_x = [&](int stage, int hl) {
        return reinterpret_cast<uint32_t*>(smem_s3 + stage * 2 * (kS3A + kS3B) +
                                          hl * (kS3A + kS3B) + kS3A);
    };
    auto issue = [&](int kb, int stage) {
#pragma unroll
        for (int hl = 0; hl < 2; ++hl) {
            const uint16_t* Wp = hl ? Wlo : Whi;
            const uint16_t* Xp = hl ? Xlo : Xhi;
            uint32_t* sw = raw_w(stage, hl);
            uint32_t* sx = raw_x(stage, hl);
            // A (weights): 64 rows x 4 chunks = 256 chunks (1 per thread).
            {
                const int c = tid;
                const int row = c >> 2;
                const int ch = c & 3;
                const int grow = o0 + row;
                if (grow < N)
                    pf_cp_async_16(sw + row * kS3Stride + ch * 4,
                                   Wp + size_t(grow) * size_t(K) + size_t(kb) * kS3BK +
                                       ch * 8);
                else
                    pf_cp_async_16_zfill(sw + row * kS3Stride + ch * 4,
                                         Wp + size_t(kb) * kS3BK + ch * 8, 0);
            }
            // B (tokens): 64 rows x 4 chunks = 256 chunks (1 per thread).
            {
                const int c = tid;
                const int row = c >> 2;
                const int ch = c & 3;
                const int gtok = m0 + row;
                if (gtok < M)
                    pf_cp_async_16(sx + row * kS3Stride + ch * 4,
                                   Xp + size_t(gtok) * size_t(K) + size_t(kb) * kS3BK +
                                       ch * 8);
                else
                    pf_cp_async_16_zfill(sx + row * kS3Stride + ch * 4,
                                         Xp + size_t(kb) * kS3BK + ch * 8, 0);
            }
        }
    };
    issue(0, 0);
    pf_cp_async_commit();
    if (nbk > 1) {
        issue(1, 1);
        pf_cp_async_commit();
    }
    float acc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[nt][q] = 0.f;
    const int ld_row = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ld_col = ((lane >> 4) & 1) * 4;
    const int b_tok_off = (lane & 7) + ((lane >> 4) & 1) * 8;
    const int b_koff = ((lane >> 3) & 1) * 4;
    for (int kb = 0; kb < nbk; ++kb) {
        const int stage = kb % 3;
        if (kb + 1 < nbk)
            pf_cp_async_wait<1>();
        else
            pf_cp_async_wait<0>();
        __syncthreads();
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            uint32_t ah[4], al[4];
            {
                const uint32_t* swh = raw_w(stage, 0);
                const uint32_t* swl = raw_w(stage, 1);
                pf_ldmatrix_x4(ah, swh + (mg * 16 + ld_row) * kS3Stride + s * 8 + ld_col);
                pf_ldmatrix_x4(al, swl + (mg * 16 + ld_row) * kS3Stride + s * 8 + ld_col);
            }
            const uint32_t* sxh = raw_x(stage, 0);
            const uint32_t* sxl = raw_x(stage, 1);
#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                const int nt0 = pair * 2;
                uint32_t bh[4], bl[4];
                pf_ldmatrix_x4(bh, sxh + (ng * 32 + nt0 * 8 + b_tok_off) * kS3Stride +
                                       s * 8 + b_koff);
                pf_ldmatrix_x4(bl, sxl + (ng * 32 + nt0 * 8 + b_tok_off) * kS3Stride +
                                       s * 8 + b_koff);
                // 3-term: Whi*Xhi + Whi*Xlo + Wlo*Xhi
                pf_mma_m16n8k16(acc[nt0], ah, bh[0], bh[1]);
                pf_mma_m16n8k16(acc[nt0], ah, bl[0], bl[1]);
                pf_mma_m16n8k16(acc[nt0], al, bh[0], bh[1]);
                pf_mma_m16n8k16(acc[nt0 + 1], ah, bh[2], bh[3]);
                pf_mma_m16n8k16(acc[nt0 + 1], ah, bl[2], bl[3]);
                pf_mma_m16n8k16(acc[nt0 + 1], al, bh[2], bh[3]);
            }
        }
        __syncthreads();
        if (kb + 2 < nbk) {
            issue(kb + 2, (kb + 2) % 3);
            pf_cp_async_commit();
        }
    }
    // Epilogue via per-warp [8 tokens][16 rows] f32 transpose buffer.
    float* ob = reinterpret_cast<float*>(smem_s3) + size_t(warp) * 128;
    const int g = lane >> 2;
    const int t4 = lane & 3;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        ob[(2 * t4) * 16 + g] = acc[nt][0];
        ob[(2 * t4 + 1) * 16 + g] = acc[nt][1];
        ob[(2 * t4) * 16 + g + 8] = acc[nt][2];
        ob[(2 * t4 + 1) * 16 + g + 8] = acc[nt][3];
        __syncwarp();
        const int tl = lane >> 2;
        const int roff = (lane & 3) * 4;
        const int tok = m0 + ng * 32 + nt * 8 + tl;
        const int gr = o0 + mg * 16 + roff;
        if (tok < M && gr < N) {
            const float4 v = *reinterpret_cast<const float4*>(ob + tl * 16 + roff);
            if constexpr (EPI == 0) {
                *reinterpret_cast<float4*>(reinterpret_cast<float*>(Y0) +
                                           size_t(tok) * size_t(N) + size_t(gr)) = v;
            } else {
                if (gr < 24) {
                    if (gr + 3 < 24)
                        *reinterpret_cast<float4*>(reinterpret_cast<float*>(Y0) +
                                                   size_t(tok) * 24 + size_t(gr)) = v;
                } else if (gr < 96) {
                    if (gr + 3 < 96)
                        *reinterpret_cast<float4*>(reinterpret_cast<float*>(Y1) +
                                                   size_t(tok) * 72 + size_t(gr - 24)) = v;
                }
            }
        }
        __syncwarp();
    }
}

// ---------------------------------------------------------------------------
// Wave M5-2c split-hi/lo 3-term GEMM v2: 64x64x32 tile, 8 warps, XOR-swizzled
// 3-stage cp.async (48 KB smem -> 2 CTA/SM vs 1 CTA/SM for the padded v1),
// issue-after-compute single-barrier pipeline. Same 3-term arithmetic order.
// ---------------------------------------------------------------------------
constexpr int kS3v2Mat = 64 * 32 * 2;         // 4096 B per matrix tile
constexpr int kS3v2Stage = 4 * kS3v2Mat;      // Whi,Wlo,Xhi,Xlo
constexpr int kS3v2Smem = 3 * kS3v2Stage;     // 49152 B

template <int EPI>
__global__ void __launch_bounds__(256, 2) split3_gemm_v2_kernel(
    const uint16_t* __restrict__ Whi, const uint16_t* __restrict__ Wlo,
    const uint16_t* __restrict__ Xhi, const uint16_t* __restrict__ Xlo, int M, int N,
    int K, void* __restrict__ Y0, void* __restrict__ Y1) {
    extern __shared__ __align__(16) uint8_t smem_s3v2[];
    const int o0 = int(blockIdx.x) * 64;
    const int m0 = int(blockIdx.y) * 64;
    if (o0 >= N || m0 >= M) return;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int ntid = int(blockDim.x);  // 256
    const int nbk = K / 32;
    // One 16B chunk per matrix per thread: 256 chunks = 64 rows x 4 chunks.
    const int row = tid >> 2;
    const int ch = tid & 3;
    const int off = m5pf_w1::pf_off32(row, ch);
    const int grow = o0 + row;
    const int gtok = m0 + row;
    const int wsz = (grow < N) ? 16 : 0;
    const int xsz = (gtok < M) ? 16 : 0;
    const uint16_t* wp_hi = (grow < N ? Whi + size_t(grow) * size_t(K) : Whi) + ch * 8;
    const uint16_t* wp_lo = (grow < N ? Wlo + size_t(grow) * size_t(K) : Wlo) + ch * 8;
    const uint16_t* xp_hi = (gtok < M ? Xhi + size_t(gtok) * size_t(K) : Xhi) + ch * 8;
    const uint16_t* xp_lo = (gtok < M ? Xlo + size_t(gtok) * size_t(K) : Xlo) + ch * 8;
    const unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(smem_s3v2));
    auto issue = [&](int st) {
        const unsigned base = sm + st * kS3v2Stage;
        m5pf_w1::pf_cp16s(base + 0 * kS3v2Mat + off * 2, wp_hi, wsz);
        m5pf_w1::pf_cp16s(base + 1 * kS3v2Mat + off * 2, wp_lo, wsz);
        m5pf_w1::pf_cp16s(base + 2 * kS3v2Mat + off * 2, xp_hi, xsz);
        m5pf_w1::pf_cp16s(base + 3 * kS3v2Mat + off * 2, xp_lo, xsz);
        // Note: batch has 64 rows per tile; 256 threads = one chunk each.
        (void)ntid;
    };
    // Advance source pointers by 32 halfs per K tile.
    auto adv = [&]() {
        wp_hi += 32; wp_lo += 32; xp_hi += 32; xp_lo += 32;
    };
    issue(0); adv(); m5pf_w1::pf_cpcommit();
    if (nbk > 1) { issue(1); adv(); m5pf_w1::pf_cpcommit(); }
    float acc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[nt][q] = 0.f;
    const int mg = warp >> 1;  // 0..3: 16 rows
    const int ng = warp & 1;   // 0..1: 32 tokens
    const int ar = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ab = (lane >> 4) & 1;
    const int br = (lane & 7) + ((lane >> 4) & 1) * 8;
    const int bb = (lane >> 3) & 1;
    int aO[2], bO[2][2];
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        aO[s] = m5pf_w1::pf_off32(mg * 16 + ar, ab + s * 2);
        bO[s][0] = m5pf_w1::pf_off32(ng * 32 + br, bb + s * 2);
        bO[s][1] = m5pf_w1::pf_off32(ng * 32 + 16 + br, bb + s * 2);
    }
    for (int kb = 0; kb < nbk; ++kb) {
        if (kb + 1 < nbk) m5pf_w1::pf_cpwait<1>(); else m5pf_w1::pf_cpwait<0>();
        __syncthreads();
        const int st = kb % 3;
        const unsigned base = sm + st * kS3v2Stage;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            uint32_t ah[4], al[4], bh0[4], bl0[4], bh1[4], bl1[4];
            m5pf_w1::pf_ldm4s(ah, base + 0 * kS3v2Mat + aO[s] * 2);
            m5pf_w1::pf_ldm4s(al, base + 1 * kS3v2Mat + aO[s] * 2);
            m5pf_w1::pf_ldm4s(bh0, base + 2 * kS3v2Mat + bO[s][0] * 2);
            m5pf_w1::pf_ldm4s(bl0, base + 3 * kS3v2Mat + bO[s][0] * 2);
            m5pf_w1::pf_ldm4s(bh1, base + 2 * kS3v2Mat + bO[s][1] * 2);
            m5pf_w1::pf_ldm4s(bl1, base + 3 * kS3v2Mat + bO[s][1] * 2);
            pf_mma_m16n8k16(acc[0], ah, bh0[0], bh0[1]);
            pf_mma_m16n8k16(acc[0], ah, bl0[0], bl0[1]);
            pf_mma_m16n8k16(acc[0], al, bh0[0], bh0[1]);
            pf_mma_m16n8k16(acc[1], ah, bh0[2], bh0[3]);
            pf_mma_m16n8k16(acc[1], ah, bl0[2], bl0[3]);
            pf_mma_m16n8k16(acc[1], al, bh0[2], bh0[3]);
            pf_mma_m16n8k16(acc[2], ah, bh1[0], bh1[1]);
            pf_mma_m16n8k16(acc[2], ah, bl1[0], bl1[1]);
            pf_mma_m16n8k16(acc[2], al, bh1[0], bh1[1]);
            pf_mma_m16n8k16(acc[3], ah, bh1[2], bh1[3]);
            pf_mma_m16n8k16(acc[3], ah, bl1[2], bl1[3]);
            pf_mma_m16n8k16(acc[3], al, bh1[2], bh1[3]);
        }
        if (kb + 2 < nbk) {
            issue((kb + 2) % 3);
            adv();
            m5pf_w1::pf_cpcommit();
        }
    }
    __syncthreads();
    float* ob = reinterpret_cast<float*>(smem_s3v2) + size_t(warp) * 128;
    const int g = lane >> 2;
    const int t4 = lane & 3;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        ob[(2 * t4) * 16 + g] = acc[nt][0];
        ob[(2 * t4 + 1) * 16 + g] = acc[nt][1];
        ob[(2 * t4) * 16 + g + 8] = acc[nt][2];
        ob[(2 * t4 + 1) * 16 + g + 8] = acc[nt][3];
        __syncwarp();
        const int tl = lane >> 2;
        const int roff = (lane & 3) * 4;
        const int tok = m0 + ng * 32 + nt * 8 + tl;
        const int gr = o0 + mg * 16 + roff;
        if (tok < M && gr < N) {
            const float4 v = *reinterpret_cast<const float4*>(ob + tl * 16 + roff);
            if constexpr (EPI == 0) {
                *reinterpret_cast<float4*>(reinterpret_cast<float*>(Y0) +
                                           size_t(tok) * size_t(N) + size_t(gr)) = v;
            } else {
                if (gr < 24) {
                    if (gr + 3 < 24)
                        *reinterpret_cast<float4*>(reinterpret_cast<float*>(Y0) +
                                                   size_t(tok) * 24 + size_t(gr)) = v;
                } else if (gr < 96) {
                    if (gr + 3 < 96)
                        *reinterpret_cast<float4*>(reinterpret_cast<float*>(Y1) +
                                                   size_t(tok) * 72 + size_t(gr - 24)) = v;
                }
            }
        }
        __syncwarp();
    }
}

// Wave M5-2c split3 v3: 2-stage pipeline (32 KB smem) -> 3 CTA/SM (24 warps),
// improves small-M gate shape (M=1024,N=512 -> 128 blocks fit one 144-slot wave).
constexpr int kS3v3Smem = 2 * kS3v2Stage;  // 32768 B

template <int EPI>
__global__ void __launch_bounds__(256, 3) split3_gemm_v3_kernel(
    const uint16_t* __restrict__ Whi, const uint16_t* __restrict__ Wlo,
    const uint16_t* __restrict__ Xhi, const uint16_t* __restrict__ Xlo, int M, int N,
    int K, void* __restrict__ Y0, void* __restrict__ Y1) {
    extern __shared__ __align__(16) uint8_t smem_s3v3[];
    const int o0 = int(blockIdx.x) * 64;
    const int m0 = int(blockIdx.y) * 64;
    if (o0 >= N || m0 >= M) return;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nbk = K / 32;
    const int row = tid >> 2;
    const int ch = tid & 3;
    const int off = m5pf_w1::pf_off32(row, ch);
    const int grow = o0 + row;
    const int gtok = m0 + row;
    const int wsz = (grow < N) ? 16 : 0;
    const int xsz = (gtok < M) ? 16 : 0;
    const uint16_t* wp_hi = (grow < N ? Whi + size_t(grow) * size_t(K) : Whi) + ch * 8;
    const uint16_t* wp_lo = (grow < N ? Wlo + size_t(grow) * size_t(K) : Wlo) + ch * 8;
    const uint16_t* xp_hi = (gtok < M ? Xhi + size_t(gtok) * size_t(K) : Xhi) + ch * 8;
    const uint16_t* xp_lo = (gtok < M ? Xlo + size_t(gtok) * size_t(K) : Xlo) + ch * 8;
    const unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(smem_s3v3));
    auto issue = [&](int st) {
        const unsigned base = sm + st * kS3v2Stage;
        m5pf_w1::pf_cp16s(base + 0 * kS3v2Mat + off * 2, wp_hi, wsz);
        m5pf_w1::pf_cp16s(base + 1 * kS3v2Mat + off * 2, wp_lo, wsz);
        m5pf_w1::pf_cp16s(base + 2 * kS3v2Mat + off * 2, xp_hi, xsz);
        m5pf_w1::pf_cp16s(base + 3 * kS3v2Mat + off * 2, xp_lo, xsz);
    };
    auto adv = [&]() {
        wp_hi += 32; wp_lo += 32; xp_hi += 32; xp_lo += 32;
    };
    issue(0);
    adv();
    m5pf_w1::pf_cpcommit();
    float acc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[nt][q] = 0.f;
    const int mg = warp >> 1;
    const int ng = warp & 1;
    const int ar = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ab = (lane >> 4) & 1;
    const int br = (lane & 7) + ((lane >> 4) & 1) * 8;
    const int bb = (lane >> 3) & 1;
    int aO[2], bO[2][2];
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        aO[s] = m5pf_w1::pf_off32(mg * 16 + ar, ab + s * 2);
        bO[s][0] = m5pf_w1::pf_off32(ng * 32 + br, bb + s * 2);
        bO[s][1] = m5pf_w1::pf_off32(ng * 32 + 16 + br, bb + s * 2);
    }
    for (int kb = 0; kb < nbk; ++kb) {
        m5pf_w1::pf_cpwait<0>();
        __syncthreads();
        if (kb + 1 < nbk) {
            issue((kb + 1) & 1);
            adv();
            m5pf_w1::pf_cpcommit();
        }
        const int st = kb & 1;
        const unsigned base = sm + st * kS3v2Stage;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            uint32_t ah[4], al[4], bh0[4], bl0[4], bh1[4], bl1[4];
            m5pf_w1::pf_ldm4s(ah, base + 0 * kS3v2Mat + aO[s] * 2);
            m5pf_w1::pf_ldm4s(al, base + 1 * kS3v2Mat + aO[s] * 2);
            m5pf_w1::pf_ldm4s(bh0, base + 2 * kS3v2Mat + bO[s][0] * 2);
            m5pf_w1::pf_ldm4s(bl0, base + 3 * kS3v2Mat + bO[s][0] * 2);
            m5pf_w1::pf_ldm4s(bh1, base + 2 * kS3v2Mat + bO[s][1] * 2);
            m5pf_w1::pf_ldm4s(bl1, base + 3 * kS3v2Mat + bO[s][1] * 2);
            pf_mma_m16n8k16(acc[0], ah, bh0[0], bh0[1]);
            pf_mma_m16n8k16(acc[0], ah, bl0[0], bl0[1]);
            pf_mma_m16n8k16(acc[0], al, bh0[0], bh0[1]);
            pf_mma_m16n8k16(acc[1], ah, bh0[2], bh0[3]);
            pf_mma_m16n8k16(acc[1], ah, bl0[2], bl0[3]);
            pf_mma_m16n8k16(acc[1], al, bh0[2], bh0[3]);
            pf_mma_m16n8k16(acc[2], ah, bh1[0], bh1[1]);
            pf_mma_m16n8k16(acc[2], ah, bl1[0], bl1[1]);
            pf_mma_m16n8k16(acc[2], al, bh1[0], bh1[1]);
            pf_mma_m16n8k16(acc[3], ah, bh1[2], bh1[3]);
            pf_mma_m16n8k16(acc[3], ah, bl1[2], bl1[3]);
            pf_mma_m16n8k16(acc[3], al, bh1[2], bh1[3]);
        }
    }
    __syncthreads();
    float* ob = reinterpret_cast<float*>(smem_s3v3) + size_t(warp) * 128;
    const int g = lane >> 2;
    const int t4 = lane & 3;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        ob[(2 * t4) * 16 + g] = acc[nt][0];
        ob[(2 * t4 + 1) * 16 + g] = acc[nt][1];
        ob[(2 * t4) * 16 + g + 8] = acc[nt][2];
        ob[(2 * t4 + 1) * 16 + g + 8] = acc[nt][3];
        __syncwarp();
        const int tl = lane >> 2;
        const int roff = (lane & 3) * 4;
        const int tok = m0 + ng * 32 + nt * 8 + tl;
        const int gr = o0 + mg * 16 + roff;
        if (tok < M && gr < N) {
            const float4 v = *reinterpret_cast<const float4*>(ob + tl * 16 + roff);
            if constexpr (EPI == 0) {
                *reinterpret_cast<float4*>(reinterpret_cast<float*>(Y0) +
                                           size_t(tok) * size_t(N) + size_t(gr)) = v;
            } else {
                if (gr < 24) {
                    if (gr + 3 < 24)
                        *reinterpret_cast<float4*>(reinterpret_cast<float*>(Y0) +
                                                   size_t(tok) * 24 + size_t(gr)) = v;
                } else if (gr < 96) {
                    if (gr + 3 < 96)
                        *reinterpret_cast<float4*>(reinterpret_cast<float*>(Y1) +
                                                   size_t(tok) * 72 + size_t(gr - 24)) = v;
                }
            }
        }
        __syncwarp();
    }
}

template <int EPI>
void split3_gemm_epi(const uint16_t* Whi, const uint16_t* Wlo, const uint16_t* Xhi,
                     const uint16_t* Xlo, int M, int N, int K, void* Y0, void* Y1,
                     cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    static const bool legacy = []() {
        const char* e = std::getenv("M5PF_NO_SPLIT3V2");
        return e && std::atoi(e) != 0;
    }();
    if (legacy) {
        static bool attr_set = false;
        if (!attr_set) {
            M5PF_TRY(cudaFuncSetAttribute(split3_gemm_kernel<EPI>,
                                          cudaFuncAttributeMaxDynamicSharedMemorySize, kS3Smem));
            attr_set = true;
        }
        dim3 grid((N + kS3BM - 1) / kS3BM, (M + kS3BN - 1) / kS3BN);
        split3_gemm_kernel<EPI><<<grid, 256, kS3Smem, stream>>>(Whi, Wlo, Xhi, Xlo, M, N, K,
                                                                Y0, Y1);
        return;
    }
    static bool attr_set = false;
    if (!attr_set) {
        M5PF_TRY(cudaFuncSetAttribute(split3_gemm_v3_kernel<EPI>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, kS3v3Smem));
        attr_set = true;
    }
    dim3 grid((N + 63) / 64, (M + 63) / 64);
    split3_gemm_v3_kernel<EPI><<<grid, 256, kS3v3Smem, stream>>>(Whi, Wlo, Xhi, Xlo, M, N,
                                                                 K, Y0, Y1);
}

// Split an FP32 matrix [N][K] into f16 hi + lo (for router gate weights).
__global__ void __launch_bounds__(256) split_f32_to_f16_kernel(
    const float* __restrict__ src, size_t n, uint16_t* __restrict__ hi,
    uint16_t* __restrict__ lo) {
    const size_t i = size_t(blockIdx.x) * 256 + size_t(threadIdx.x);
    if (i >= n) return;
    const float x = src[i];
    const __half h = __float2half_rn(x);
    const float hf = __half2float(h);
    hi[i] = __half_as_ushort(h);
    lo[i] = __half_as_ushort(__float2half_rn(x - hf));
}

// Pack GDN alpha [24][K] and beta [72][K] (f32) into a padded [128][K] f16
// hi/lo pair (rows 0..23 alpha, 24..95 beta, 96..127 zero).
__global__ void __launch_bounds__(256) pack_alpha_beta_split_kernel(
    const float* __restrict__ alpha_f32, const float* __restrict__ beta_f32, int K,
    uint16_t* __restrict__ hi, uint16_t* __restrict__ lo) {
    const int idx = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int total = 128 * K;
    if (idx >= total) return;
    const int r = idx / K;
    const int k = idx - r * K;
    float x = 0.f;
    if (r < 24)
        x = alpha_f32[size_t(r) * size_t(K) + k];
    else if (r < 96)
        x = beta_f32[size_t(r - 24) * size_t(K) + k];
    const __half h = __float2half_rn(x);
    const float hf = __half2float(h);
    hi[idx] = __half_as_ushort(h);
    lo[idx] = __half_as_ushort(__float2half_rn(x - hf));
}

}  // namespace m5pf_w1
