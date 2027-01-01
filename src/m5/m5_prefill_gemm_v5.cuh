#pragma once
// Wave M5-2c prefill kernels: high-occupancy (2-3 CTA/SM, <=128 reg budget)
// FP16 tensor-core GEMM family with XOR-swizzled shared memory (zero bank
// conflicts, no row padding), 3-stage cp.async pipeline with a single
// __syncthreads per K tile and L2 CTA supertile swizzling.
//
//   v5  : BM=128 x BN=128 x BK=32, 8 warps (4x2), 3-stage, 2 CTA/SM.
//   v5w : same tile but 2x4 warp layout (each warp 64 rows x 32 tokens).
//         Better for small-O / K=768 expert up-projections.
//   v11 : BM=64 x BN=128 x BK=32, 8 warps (4x2), 2-stage, 3 CTA/SM.
//         Used for small output dims (expert down O=768, O<=512 dense).
//
// Operand order matches f16_gemm_kernel (m16n8k16 f32 accumulation in k order),
// so outputs are bit-identical to v3 for identical inputs. Epilogues follow
// the same EPI 0/2/4 semantics (0 f32, 2 clamp_relu2->f16, 4 f32+add_src).
//
// Included inside m5_prefill.cu's anonymous namespace after the shared
// helpers (pf_cp_async_*, pf_mma_m16n8k16, pf_ldmatrix_* / ldm4s).

namespace m5pf_w1 {

__device__ __forceinline__ void pf_cp16s(unsigned sdst, const void* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sdst), "l"(src),
                 "r"(bytes));
}
__device__ __forceinline__ void pf_cpcommit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void pf_cpwait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
__device__ __forceinline__ void pf_ldm4s(uint32_t r[4], unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
// Row-major 32-half (BK=32) layout: XOR chunk with ((row>>1)&3).
__device__ __forceinline__ int pf_off32(int r, int c) {
    return r * 32 + ((c ^ ((r >> 1) & 3)) << 3);
}
// Row-major 64-half (BK=64) layout: XOR chunk with (row&7).
__device__ __forceinline__ int pf_off64(int r, int c) {
    return r * 64 + ((c ^ (r & 7)) << 3);
}

struct PfSwzInfo {
    int o0, m0;
    bool ok;
};

// CTA supertile swizzle: grid covers GO output tiles x GM token tiles per
// supertile; concurrent CTAs share weight/activation L2 lines.
__device__ __forceinline__ PfSwzInfo pf_map_cta(int bid, int no, int nm, int GO, int GM,
                                                int bm, int bn) {
    PfSwzInfo s;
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
    s.o0 = ot * bm;
    s.m0 = mt * bn;
    s.ok = true;
    return s;
}

// Epilogue helper: per-warp f32 transpose buffer reused from smem base.
template <int EPI, int MT, int NT>
__device__ __forceinline__ void pf_gemm_epilogue(uint8_t* smem, int warp, int lane, int o0,
                                                 int m0, int O, int M, int row_base, int tok_base,
                                                 void* Y, const float* add_src,
                                                 const float (&acc)[MT][NT][4]) {
    float* ob = reinterpret_cast<float*>(smem) + size_t(warp) * 128;
    const int g = lane >> 2;
    const int t4 = lane & 3;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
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
                float4 v = *reinterpret_cast<const float4*>(ob + tl * 16 + roff);
                if constexpr (EPI == 2) {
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
                if constexpr (EPI == 0 || EPI == 4) {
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

// ---------------------------------------------------------------------------
// v5/v5w: 128x128x32, 3-stage XOR, 1 barrier/kb, issue-after-compute.
// W24=false: warp mg=warp>>1 (0..3, 32 rows), ng=warp&1 (0..1, 64 tokens).
// W24=true : warp mg=warp>>2 (0..1, 64 rows), ng=warp&3 (0..3, 32 tokens).
// ---------------------------------------------------------------------------
constexpr int kV5A = 128 * 32 * 2;  // 8192 B
constexpr int kV5B = 128 * 32 * 2;
constexpr int kV5Smem = 3 * (kV5A + kV5B);  // 49152 B -> 2 CTA/SM

template <int EPI, bool W24>
__global__ void __launch_bounds__(256, 2) f16_gemm_v5_kernel(
    const uint16_t* __restrict__ W, int O, const uint16_t* __restrict__ X, int M, int K,
    void* __restrict__ Y, const float* __restrict__ add_src, int GO, int GM) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int no = (O + 127) >> 7;
    const int nm = (M + 127) >> 7;
    PfSwzInfo si = pf_map_cta(int(blockIdx.x), no, nm, GO, GM, 128, 128);
    if (!si.ok) return;
    const int o0 = si.o0;
    const int m0 = si.m0;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nbk = K / 32;
    // Issue-block metadata: 2 A chunks + 2 B chunks per thread (256 threads).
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
        aoff[i] = pf_off32(row, ch);
        ap[i] = (grow < O ? W + size_t(grow) * size_t(K) : W) + ch * 8;
        const int tok = c >> 2;
        const int gtok = m0 + tok;
        bsz[i] = (gtok < M) ? 16 : 0;
        boff[i] = pf_off32(tok, ch);
        bp[i] = (gtok < M ? X + size_t(gtok) * size_t(K) : X) + ch * 8;
    }
    const unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    auto issue = [&](int st) {
        const unsigned sa = sm + st * kV5A;
        const unsigned sb = sm + 3 * kV5A + st * kV5B;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            pf_cp16s(sa + aoff[i] * 2, ap[i], asz[i]);
            pf_cp16s(sb + boff[i] * 2, bp[i], bsz[i]);
        }
        ap[0] += 32; ap[1] += 32;
        bp[0] += 32; bp[1] += 32;
    };
    issue(0);
    pf_cpcommit();
    if (nbk > 1) {
        issue(1);
        pf_cpcommit();
    }
    // Warp layout dependent accumulators and fragment offsets.
    const int ar = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ac = (lane >> 4) & 1;
    const int br = (lane & 7) + ((lane >> 4) & 1) * 8;
    const int bc = (lane >> 3) & 1;
    if constexpr (!W24) {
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
            aO[s][0] = pf_off32(mg * 32 + ar, ac + s * 2);
            aO[s][1] = pf_off32(mg * 32 + 16 + ar, ac + s * 2);
#pragma unroll
            for (int pair = 0; pair < 4; ++pair)
                bO[s][pair] = pf_off32(ng * 64 + pair * 16 + br, bc + s * 2);
        }
        for (int kb = 0; kb < nbk; ++kb) {
            if (kb + 1 < nbk) pf_cpwait<1>(); else pf_cpwait<0>();
            __syncthreads();
            const unsigned sa = sm + (kb % 3) * kV5A;
            const unsigned sb = sm + 3 * kV5A + (kb % 3) * kV5B;
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                uint32_t a0[4], a1[4], b[4][4];
                pf_ldm4s(a0, sa + aO[s][0] * 2);
                pf_ldm4s(a1, sa + aO[s][1] * 2);
#pragma unroll
                for (int pair = 0; pair < 4; ++pair)
                    pf_ldm4s(b[pair], sb + bO[s][pair] * 2);
#pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    const int nt0 = pair * 2;
                    pf_mma_m16n8k16(acc[0][nt0], a0, b[pair][0], b[pair][1]);
                    pf_mma_m16n8k16(acc[0][nt0 + 1], a0, b[pair][2], b[pair][3]);
                    pf_mma_m16n8k16(acc[1][nt0], a1, b[pair][0], b[pair][1]);
                    pf_mma_m16n8k16(acc[1][nt0 + 1], a1, b[pair][2], b[pair][3]);
                }
            }
            if (kb + 2 < nbk) {
                issue((kb + 2) % 3);
                pf_cpcommit();
            }
        }
        __syncthreads();
        pf_gemm_epilogue<EPI, 2, 8>(smem, warp, lane, o0, m0, O, M, mg * 32, ng * 64, Y,
                                    add_src, acc);
    } else {
        const int mg = warp >> 2;  // 0..1: 64 rows (4 m16)
        const int ng = warp & 3;   // 0..3: 32 tokens (4 n8)
        float acc[4][4][4];
#pragma unroll
        for (int mt = 0; mt < 4; ++mt)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[mt][nt][q] = 0.f;
        int aO[2][4], bO[2][2];
#pragma unroll
        for (int s = 0; s < 2; ++s) {
#pragma unroll
            for (int q4 = 0; q4 < 4; ++q4)
                aO[s][q4] = pf_off32(mg * 64 + q4 * 16 + ar, ac + s * 2);
#pragma unroll
            for (int q4 = 0; q4 < 2; ++q4)
                bO[s][q4] = pf_off32(ng * 32 + q4 * 16 + br, bc + s * 2);
        }
        for (int kb = 0; kb < nbk; ++kb) {
            if (kb + 1 < nbk) pf_cpwait<1>(); else pf_cpwait<0>();
            __syncthreads();
            const unsigned sa = sm + (kb % 3) * kV5A;
            const unsigned sb = sm + 3 * kV5A + (kb % 3) * kV5B;
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                uint32_t a[4][4], b[2][4];
#pragma unroll
                for (int q4 = 0; q4 < 4; ++q4) pf_ldm4s(a[q4], sa + aO[s][q4] * 2);
                pf_ldm4s(b[0], sb + bO[s][0] * 2);
                pf_ldm4s(b[1], sb + bO[s][1] * 2);
#pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    const int nt0 = pair * 2;
#pragma unroll
                    for (int mt = 0; mt < 4; ++mt) {
                        pf_mma_m16n8k16(acc[mt][nt0], a[mt], b[pair][0], b[pair][1]);
                        pf_mma_m16n8k16(acc[mt][nt0 + 1], a[mt], b[pair][2], b[pair][3]);
                    }
                }
            }
            if (kb + 2 < nbk) {
                issue((kb + 2) % 3);
                pf_cpcommit();
            }
        }
        __syncthreads();
        pf_gemm_epilogue<EPI, 4, 4>(smem, warp, lane, o0, m0, O, M, mg * 64, ng * 32, Y,
                                    add_src, acc);
    }
}

// ---------------------------------------------------------------------------
// v11: 64x128x32, 2-stage XOR, 8 warps (4x2), 3 CTA/SM.
// ---------------------------------------------------------------------------
constexpr int kV11A = 64 * 32 * 2;   // 4096 B
constexpr int kV11B = 128 * 32 * 2;  // 8192 B
constexpr int kV11Smem = 2 * (kV11A + kV11B);  // 24576 B -> 3 CTA/SM

template <int EPI>
__global__ void __launch_bounds__(256, 3) f16_gemm_v11_kernel(
    const uint16_t* __restrict__ W, int O, const uint16_t* __restrict__ X, int M, int K,
    void* __restrict__ Y, const float* __restrict__ add_src, int GO, int GM) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int no = (O + 63) >> 6;
    const int nm = (M + 127) >> 7;
    PfSwzInfo si = pf_map_cta(int(blockIdx.x), no, nm, GO, GM, 64, 128);
    if (!si.ok) return;
    const int o0 = si.o0;
    const int m0 = si.m0;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int mg = warp >> 1;  // 0..3: 16 rows
    const int ng = warp & 1;   // 0..1: 64 tokens
    const int nbk = K / 32;
    // 256 threads; A chunks = 64*4=256 (1/thread), B chunks = 128*4=512 (2/thread).
    int aoff[1], boff[2], asz[1], bsz[2];
    const uint16_t* ap[1];
    const uint16_t* bp[2];
    {
        const int c = tid;
        const int row = c >> 2;
        const int ch = c & 3;
        const int grow = o0 + row;
        asz[0] = (grow < O) ? 16 : 0;
        aoff[0] = pf_off32(row, ch);
        ap[0] = (grow < O ? W + size_t(grow) * size_t(K) : W) + ch * 8;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int cc = tid + i * 256;
            const int tok = cc >> 2;
            const int ch2 = cc & 3;
            const int gtok = m0 + tok;
            bsz[i] = (gtok < M) ? 16 : 0;
            boff[i] = pf_off32(tok, ch2);
            bp[i] = (gtok < M ? X + size_t(gtok) * size_t(K) : X) + ch2 * 8;
        }
    }
    const unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    auto issue = [&](int st) {
        const unsigned sa = sm + st * kV11A;
        const unsigned sb = sm + 2 * kV11A + st * kV11B;
        pf_cp16s(sa + aoff[0] * 2, ap[0], asz[0]);
        pf_cp16s(sb + boff[0] * 2, bp[0], bsz[0]);
        pf_cp16s(sb + boff[1] * 2, bp[1], bsz[1]);
        ap[0] += 32;
        bp[0] += 32;
        bp[1] += 32;
    };
    issue(0);
    pf_cpcommit();
    float acc[1][8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[0][nt][q] = 0.f;
    const int ar = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ac = (lane >> 4) & 1;
    const int br = (lane & 7) + ((lane >> 4) & 1) * 8;
    const int bc = (lane >> 3) & 1;
    int aO[2], bO[2][4];
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        aO[s] = pf_off32(mg * 16 + ar, ac + s * 2);
#pragma unroll
        for (int q4 = 0; q4 < 4; ++q4)
            bO[s][q4] = pf_off32(ng * 64 + q4 * 16 + br, bc + s * 2);
    }
    for (int kb = 0; kb < nbk; ++kb) {
        pf_cpwait<0>();
        __syncthreads();
        if (kb + 1 < nbk) {
            issue((kb + 1) & 1);
            pf_cpcommit();
        }
        const int st = kb & 1;
        const unsigned sa = sm + st * kV11A;
        const unsigned sb = sm + 2 * kV11A + st * kV11B;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            uint32_t a0[4], b[4][4];
            pf_ldm4s(a0, sa + aO[s] * 2);
#pragma unroll
            for (int q4 = 0; q4 < 4; ++q4) pf_ldm4s(b[q4], sb + bO[s][q4] * 2);
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const int nt0 = pair * 2;
                pf_mma_m16n8k16(acc[0][nt0], a0, b[pair][0], b[pair][1]);
                pf_mma_m16n8k16(acc[0][nt0 + 1], a0, b[pair][2], b[pair][3]);
            }
        }
    }
    __syncthreads();
    pf_gemm_epilogue<EPI, 1, 8>(smem, warp, lane, o0, m0, O, M, mg * 16, ng * 64, Y,
                                add_src, acc);
}

// ---------------------------------------------------------------------------
// Launchers
// ---------------------------------------------------------------------------
inline void pf_super_tiles(int O, int M, int bm, int bn, int nconc, int& GO, int& GM,
                           int& grid) {
    const int no = (O + bm - 1) / bm;
    const int nm = (M + bn - 1) / bn;
    const int max_gm = (bm == 128) ? 8 : 8;
    GM = nm < max_gm ? nm : max_gm;
    if (GM < 1) GM = 1;
    GO = nconc / GM;
    if (GO < 1) GO = 1;
    if (GO > no) GO = no;
    if (GO < 1) GO = 1;
    const int nso = (no + GO - 1) / GO;
    const int nsm = (nm + GM - 1) / GM;
    grid = nso * nsm * GO * GM;
    if (grid < 1) grid = 1;
}

template <int EPI, bool W24>
void f16_gemm_v5_epi(const uint16_t* W, int O, const uint16_t* X, int M, int K, void* Y,
                     const float* add_src, cudaStream_t stream) {
    if (M <= 0 || O <= 0 || K <= 0) return;
    static bool attr_set = false;
    if (!attr_set) {
        M5PF_TRY(cudaFuncSetAttribute(f16_gemm_v5_kernel<EPI, W24>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, kV5Smem));
        attr_set = true;
    }
    int GO = 12, GM = 8, grid = 1;
    pf_super_tiles(O, M, 128, 128, 96, GO, GM, grid);
    f16_gemm_v5_kernel<EPI, W24><<<grid, 256, kV5Smem, stream>>>(W, O, X, M, K, Y, add_src,
                                                                 GO, GM);
}

template <int EPI>
void f16_gemm_v11_epi(const uint16_t* W, int O, const uint16_t* X, int M, int K, void* Y,
                      const float* add_src, cudaStream_t stream) {
    if (M <= 0 || O <= 0 || K <= 0) return;
    static bool attr_set = false;
    if (!attr_set) {
        M5PF_TRY(cudaFuncSetAttribute(f16_gemm_v11_kernel<EPI>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, kV11Smem));
        attr_set = true;
    }
    int GO = 18, GM = 8, grid = 1;
    pf_super_tiles(O, M, 64, 128, 144, GO, GM, grid);
    f16_gemm_v11_kernel<EPI><<<grid, 256, kV11Smem, stream>>>(W, O, X, M, K, Y, add_src, GO,
                                                              GM);
}

}  // namespace m5pf_w1
