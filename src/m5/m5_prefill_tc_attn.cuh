#pragma once
// Wave M5-2 prefill kernels: exact-FP32-accumulated Tensor-Core DSA attention
// (online softmax in f32, hi+lo 22-bit f16 operand splitting so QK and PV are
// equivalent to f32 operands up to mma accumulation order) and split-hi/lo
// Tensor-Core indexer scoring.
//
// Included inside m5_prefill.cu's anonymous namespace after the cp.async/mma/
// ldmatrix helpers. Fast mode only; accurate_mode keeps the reference kernels.

namespace m5pf_w1 {

// ---------------------------------------------------------------------------
// ldmatrix helpers (all addresses in half elements; strides in halfs;
// each row segment is 8 halfs = 16B aligned).
// ---------------------------------------------------------------------------

// A operand (16 rows x 16 k) row-major -> 4 regs.
// NOTE: ldmatrix reads shared memory. It must be emitted as volatile with a
// memory clobber so the compiler cannot LICM-hoist it out of the tile loop or
// reorder it across smem stores / barriers (which produced stale/garbage P/V
// reads in the KV16 path).
__device__ __forceinline__ void ldm_a_x4(uint32_t a[4], const void* base, int row0, int k0,
                                         int stride) {
    const int lane = int(threadIdx.x) & 31;
    const int r = row0 + (lane & 7) + ((lane >> 3) & 1) * 8;
    const int c = k0 + ((lane >> 4) & 1) * 8;
    const uint16_t* p = reinterpret_cast<const uint16_t*>(base) + size_t(r) * stride + c;
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"(addr));
}

// B operand (N rows x K cols) row-major: loads two n8 tiles (16 rows x 16 k).
// b[0],b[1] = fragment of rows row0..row0+7; b[2],b[3] = rows row0+8..+15.
__device__ __forceinline__ void ldm_b_x4(uint32_t b[4], const void* base, int row0, int k0,
                                         int stride) {
    const int lane = int(threadIdx.x) & 31;
    const int r = row0 + (lane & 7) + ((lane >> 4) & 1) * 8;
    const int c = k0 + ((lane >> 3) & 1) * 8;
    const uint16_t* p = reinterpret_cast<const uint16_t*>(base) + size_t(r) * stride + c;
    pf_ldmatrix_x4(b, p);
}

// B operand single n8 tile (8 rows x 16 k): 2 regs.
__device__ __forceinline__ void ldm_b_x2(uint32_t b[2], const void* base, int row0, int k0,
                                         int stride) {
    const int lane = int(threadIdx.x) & 31;
    const int idx = lane & 15;
    const int r = row0 + (idx & 7);
    const int c = k0 + ((idx >> 3) & 1) * 8;
    const uint16_t* p = reinterpret_cast<const uint16_t*>(base) + size_t(r) * stride + c;
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(b[0]), "=r"(b[1])
                 : "r"(addr));
}

// B operand transposed: source stored as K rows x N cols row-major (e.g. V[key]
// [dim] or K[key][dim]); loads two n8 N-tiles for 16 K rows via .trans.
// b[0],b[1] = fragment for n0..n0+7; b[2],b[3] = n0+8..n0+15 (K step k0..k0+15).
__device__ __forceinline__ void ldm_b_x4_trans(uint32_t b[4], const void* base, int k0,
                                               int n0, int stride) {
    const int lane = int(threadIdx.x) & 31;
    const int r = k0 + (lane & 15);
    const int c = n0 + ((lane >> 4) & 1) * 8;
    const uint16_t* p = reinterpret_cast<const uint16_t*>(base) + size_t(r) * stride + c;
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
                 : "r"(addr));
}

__device__ __forceinline__ void split_hi_lo(float x, __half& hi, __half& lo) {
    hi = __float2half_rn(x);
    lo = __float2half_rn(x - __half2float(hi));
}

// ---------------------------------------------------------------------------
// DSA attention FlashAttention-style TC kernel.
// One CTA (128 threads, 4 warps) per query token; all 16 heads attend to the
// single shared KV head (dim 256). BK=32 keys per tile; KV16 double-buffered
// via cp.async; KV f32 converted hi/lo in smem single-buffered.
// Operand precision: Q = Qhi+Qlo (22-bit), P = Phi+Plo (22-bit); KV16 K/V are
// exact f16 (as stored), KV f32 K/V = Khi+Klo / Vhi+Vlo (3-term). All
// accumulation in f32 mma accumulators; online softmax in f32 with expf.
// Output matches reference attn_query_kernel to ~1e-6 relative.
// ---------------------------------------------------------------------------
constexpr int kAtQH = 16;
constexpr int kAtHD = 256;
constexpr int kAtKV = 512;
constexpr int kAtBK = 32;
constexpr int kAtStride = 264;  // halfs per row (256 + 8 pad; conflict-free)
constexpr int kAtPStride = 40;  // halfs per row for P (32 + 8 pad)
constexpr int kAtKBytes = kAtBK * kAtStride * 2;  // 16896 B per K/V matrix
constexpr int kAtQBytes = kAtQH * kAtStride * 2;  // 8448 B
constexpr int kAtQOff = 0;
constexpr int kAtKvOff = 2 * kAtQBytes;  // 16896; 4 matrices of kAtKBytes = 67584
constexpr int kAtPOff = kAtKvOff + 4 * kAtKBytes;  // 84480
constexpr int kAtRedOff = kAtPOff + 2 * kAtQH * kAtPStride * 2;  // 87296
constexpr int kAtSmem = kAtRedOff + 4 * 16 * 4;  // +256 = 87552

template <bool KV16>
__global__ void __launch_bounds__(128, 1) attn_tc_kernel(
    const float* __restrict__ q, float* __restrict__ attn_out,
    const void* __restrict__ kv_g, int t0, int qcount, int base_pos,
    const int32_t* __restrict__ sel_tile, int sel_stride) {
    extern __shared__ __align__(16) uint8_t smem_at[];
    const int qb = int(blockIdx.x);
    if (qb >= qcount) return;
    const int t = t0 + qb;
    const int pos = base_pos + t;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* qrow = q + size_t(t) * (kAtQH * kAtHD);
    const bool use_sel = (sel_tile != nullptr) && (pos >= kIdxTopK);
    const int32_t* sel = use_sel ? (sel_tile + size_t(t) * sel_stride) : nullptr;
    const int nsel = sel ? kIdxTopK : (pos + 1);

    uint16_t* sQh = reinterpret_cast<uint16_t*>(smem_at + kAtQOff);
    uint16_t* sQl = reinterpret_cast<uint16_t*>(smem_at + kAtQOff + kAtQBytes);
    // KV16: stage0 K,V; stage1 K,V at offsets 0,1,2,3 * kAtKBytes.
    // f32: sKh,sKl,sVh,sVl at offsets 0,1,2,3 * kAtKBytes (single buffer).
    uint16_t* kvBuf = reinterpret_cast<uint16_t*>(smem_at + kAtKvOff);
    uint16_t* sPh = reinterpret_cast<uint16_t*>(smem_at + kAtPOff);
    uint16_t* sPl = sPh + kAtQH * kAtPStride;
    float* sRed = reinterpret_cast<float*>(smem_at + kAtRedOff);  // [4][16]

    const uint16_t* kvh = reinterpret_cast<const uint16_t*>(kv_g);
    const float* kvf = reinterpret_cast<const float*>(kv_g);

    // ---- Load Q (f32 -> hi/lo f16) into smem ----
    {
        const int n4 = kAtQH * (kAtHD / 4);  // 1024 float4
        for (int i = tid; i < n4; i += 128) {
            const int h = i >> 6;
            const int c4 = i & 63;
            const float4 v = *reinterpret_cast<const float4*>(qrow + h * kAtHD + c4 * 4);
            __half h0, l0, h1, l1, h2, l2, h3, l3;
            split_hi_lo(v.x, h0, l0);
            split_hi_lo(v.y, h1, l1);
            split_hi_lo(v.z, h2, l2);
            split_hi_lo(v.w, h3, l3);
            uint2 wh, wl;
            const __half2 ph0 = __halves2half2(h0, h1);
            const __half2 ph1 = __halves2half2(h2, h3);
            const __half2 pl0 = __halves2half2(l0, l1);
            const __half2 pl1 = __halves2half2(l2, l3);
            wh.x = *reinterpret_cast<const uint32_t*>(&ph0);
            wh.y = *reinterpret_cast<const uint32_t*>(&ph1);
            wl.x = *reinterpret_cast<const uint32_t*>(&pl0);
            wl.y = *reinterpret_cast<const uint32_t*>(&pl1);
            *reinterpret_cast<uint2*>(sQh + h * kAtStride + c4 * 4) = wh;
            *reinterpret_cast<uint2*>(sQl + h * kAtStride + c4 * 4) = wl;
        }
    }

    // ---- KV tile issue ----
    const int nTiles = (nsel + kAtBK - 1) / kAtBK;
    auto issue_kv16 = [&](int tile, int stage) {
        uint16_t* sK = kvBuf + size_t(stage * 2 + 0) * (kAtKBytes / 2);
        uint16_t* sV = kvBuf + size_t(stage * 2 + 1) * (kAtKBytes / 2);
        const int j0 = tile * kAtBK;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int c = tid + i * 128;
            const int kk = c >> 6;
            const int ch = c & 63;
            const int j = j0 + kk;
            const bool valid = (j < nsel);
            const int key = valid ? (sel ? sel[j] : j) : 0;
            const int isv = ch >> 5;
            const int chh = ch & 31;  // 16B chunk within 256-half half-row
            const uint16_t* src = kvh + size_t(key) * kAtKV + (isv ? 256 : 0) + chh * 8;
            uint16_t* dst = (isv ? sV : sK) + kk * kAtStride + chh * 8;
            if (valid)
                pf_cp_async_16(dst, src);
            else
                pf_cp_async_16_zfill(dst, kvh, 0);
        }
    };
    auto load_kv_f32 = [&](int tile) {
        uint16_t* sKh = kvBuf;
        uint16_t* sKl = kvBuf + (kAtKBytes / 2);
        uint16_t* sVh = kvBuf + 2 * (kAtKBytes / 2);
        uint16_t* sVl = kvBuf + 3 * (kAtKBytes / 2);
        const int j0 = tile * kAtBK;
        const int n4 = kAtBK * (kAtKV / 4);  // 32 * 128 = 4096 float4
        for (int i = tid; i < n4; i += 128) {
            const int kk = i >> 7;
            const int c4 = i & 127;
            const int j = j0 + kk;
            const bool valid = (j < nsel);
            const int key = valid ? (sel ? sel[j] : j) : 0;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (valid) v = *reinterpret_cast<const float4*>(kvf + size_t(key) * kAtKV + c4 * 4);
            __half h0, l0, h1, l1, h2, l2, h3, l3;
            split_hi_lo(v.x, h0, l0);
            split_hi_lo(v.y, h1, l1);
            split_hi_lo(v.z, h2, l2);
            split_hi_lo(v.w, h3, l3);
            uint2 wh, wl;
            const __half2 ph0 = __halves2half2(h0, h1);
            const __half2 ph1 = __halves2half2(h2, h3);
            const __half2 pl0 = __halves2half2(l0, l1);
            const __half2 pl1 = __halves2half2(l2, l3);
            wh.x = *reinterpret_cast<const uint32_t*>(&ph0);
            wh.y = *reinterpret_cast<const uint32_t*>(&ph1);
            wl.x = *reinterpret_cast<const uint32_t*>(&pl0);
            wl.y = *reinterpret_cast<const uint32_t*>(&pl1);
            const bool isv = (c4 >= 64);
            const int off = kk * kAtStride + (c4 & 63) * 4;
            if (isv) {
                *reinterpret_cast<uint2*>(sVh + off) = wh;
                *reinterpret_cast<uint2*>(sVl + off) = wl;
            } else {
                *reinterpret_cast<uint2*>(sKh + off) = wh;
                *reinterpret_cast<uint2*>(sKl + off) = wl;
            }
        }
    };

    if constexpr (KV16) {
        if (nTiles > 0) {
            issue_kv16(0, 0);
            pf_cp_async_commit();
        }
    }

    // ---- Online softmax state (per lane owns rows g and g+8) ----
    const int g = lane >> 2;
    const int t4 = lane & 3;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
    // O accumulators: warp owns 64 dims = 8 n8 tiles.
    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) acc[i][qq] = 0.f;

    for (int tile = 0; tile < nTiles; ++tile) {
        const int j0 = tile * kAtBK;
        if constexpr (KV16) {
            const int stage = tile & 1;
            if (tile + 1 < nTiles) {
                issue_kv16(tile + 1, stage ^ 1);
                pf_cp_async_commit();
                pf_cp_async_wait<1>();
            } else {
                pf_cp_async_wait<0>();
            }
            __syncthreads();
        } else {
            load_kv_f32(tile);
            __syncthreads();
        }
        if constexpr (KV16) {
            const int stage = tile & 1;
            const uint16_t* sKh = kvBuf + size_t(stage * 2 + 0) * (kAtKBytes / 2);
            const uint16_t* sVh = kvBuf + size_t(stage * 2 + 1) * (kAtKBytes / 2);
            // ---- QK: each warp computes its 8-key n8 tile ----
            float sc[4] = {0.f, 0.f, 0.f, 0.f};
            const int n0 = warp * 8;
#pragma unroll 2
            for (int kk = 0; kk < 16; ++kk) {
                uint32_t ah[4], al[4], b[2];
                ldm_a_x4(ah, sQh, 0, kk * 16, kAtStride);
                ldm_a_x4(al, sQl, 0, kk * 16, kAtStride);
                ldm_b_x2(b, sKh, n0, kk * 16, kAtStride);
                pf_mma_m16n8k16(sc, ah, b[0], b[1]);
                pf_mma_m16n8k16(sc, al, b[0], b[1]);
            }
            // scale + mask + online softmax (shared with f32 path below)
            const float scale = 1.0f / 16.0f;
            const int key0 = j0 + warp * 8 + 2 * t4;
            const bool v0 = (key0 < nsel);
            const bool v1 = (key0 + 1 < nsel);
            float s0 = v0 ? sc[0] * scale : -1e30f;
            float s1 = v1 ? sc[1] * scale : -1e30f;
            float s2 = v0 ? sc[2] * scale : -1e30f;
            float s3 = v1 ? sc[3] * scale : -1e30f;
            // local max for rows g (s0,s1) and g+8 (s2,s3)
            float mx0 = fmaxf(s0, s1);
            float mx1 = fmaxf(s2, s3);
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
            if (t4 == 0) {
                sRed[warp * 16 + g] = mx0;
                sRed[warp * 16 + g + 8] = mx1;
            }
            __syncthreads();
            float tmax0 = fmaxf(fmaxf(sRed[0 * 16 + g], sRed[1 * 16 + g]),
                                fmaxf(sRed[2 * 16 + g], sRed[3 * 16 + g]));
            float tmax1 = fmaxf(fmaxf(sRed[0 * 16 + g + 8], sRed[1 * 16 + g + 8]),
                                fmaxf(sRed[2 * 16 + g + 8], sRed[3 * 16 + g + 8]));
            const float nm0 = fmaxf(m0, tmax0);
            const float nm1 = fmaxf(m1, tmax1);
            const float al0 = expf(m0 - nm0);
            const float al1 = expf(m1 - nm1);
            m0 = nm0;
            m1 = nm1;
            l0 *= al0;
            l1 *= al1;
            __syncthreads();  // done reading max partials
            // rescale O
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[i][0] *= al0;
                acc[i][1] *= al0;
                acc[i][2] *= al1;
                acc[i][3] *= al1;
            }
            const float p0 = (s0 > -1e29f) ? expf(s0 - nm0) : 0.f;
            const float p1 = (s1 > -1e29f) ? expf(s1 - nm0) : 0.f;
            const float p2 = (s2 > -1e29f) ? expf(s2 - nm1) : 0.f;
            const float p3 = (s3 > -1e29f) ? expf(s3 - nm1) : 0.f;
            // store P hi/lo f16
            {
                __half h0, lo0, h1, lo1;
                split_hi_lo(p0, h0, lo0);
                split_hi_lo(p1, h1, lo1);
                const __half2 hh = __halves2half2(h0, h1);
                const __half2 ll = __halves2half2(lo0, lo1);
                const int col = warp * 8 + 2 * t4;
                *reinterpret_cast<__half2*>(sPh + g * kAtPStride + col) = hh;
                *reinterpret_cast<__half2*>(sPl + g * kAtPStride + col) = ll;
                __half h2, lo2, h3, lo3;
                split_hi_lo(p2, h2, lo2);
                split_hi_lo(p3, h3, lo3);
                const __half2 hh2 = __halves2half2(h2, h3);
                const __half2 ll2 = __halves2half2(lo2, lo3);
                *reinterpret_cast<__half2*>(sPh + (g + 8) * kAtPStride + col) = hh2;
                *reinterpret_cast<__half2*>(sPl + (g + 8) * kAtPStride + col) = ll2;
            }
            // row sum reduction
            float sm0 = p0 + p1;
            float sm1 = p2 + p3;
            sm0 += __shfl_xor_sync(0xffffffffu, sm0, 1);
            sm0 += __shfl_xor_sync(0xffffffffu, sm0, 2);
            sm1 += __shfl_xor_sync(0xffffffffu, sm1, 1);
            sm1 += __shfl_xor_sync(0xffffffffu, sm1, 2);
            if (t4 == 0) {
                sRed[warp * 16 + g] = sm0;
                sRed[warp * 16 + g + 8] = sm1;
            }
            __syncthreads();
            l0 += sRed[0 * 16 + g] + sRed[1 * 16 + g] + sRed[2 * 16 + g] + sRed[3 * 16 + g];
            l1 += sRed[0 * 16 + g + 8] + sRed[1 * 16 + g + 8] + sRed[2 * 16 + g + 8] +
                  sRed[3 * 16 + g + 8];
            // ---- PV: warp computes 64 dims (8 n8 tiles) ----
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t ah[4], al[4];
                ldm_a_x4(ah, sPh, 0, ks * 16, kAtPStride);
                ldm_a_x4(al, sPl, 0, ks * 16, kAtPStride);
#pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    const int n0d = warp * 64 + pair * 16;
                    uint32_t b[4];
                    ldm_b_x4_trans(b, sVh, ks * 16, n0d, kAtStride);
                    pf_mma_m16n8k16(acc[pair * 2], ah, b[0], b[1]);
                    pf_mma_m16n8k16(acc[pair * 2], al, b[0], b[1]);
                    pf_mma_m16n8k16(acc[pair * 2 + 1], ah, b[2], b[3]);
                    pf_mma_m16n8k16(acc[pair * 2 + 1], al, b[2], b[3]);
                }
            }
            __syncthreads();  // stage safe for reuse / red buffer safe
        } else {
            const uint16_t* sKh = kvBuf;
            const uint16_t* sKl = kvBuf + (kAtKBytes / 2);
            const uint16_t* sVh = kvBuf + 2 * (kAtKBytes / 2);
            const uint16_t* sVl = kvBuf + 3 * (kAtKBytes / 2);
            float sc[4] = {0.f, 0.f, 0.f, 0.f};
            const int n0 = warp * 8;
#pragma unroll 2
            for (int kk = 0; kk < 16; ++kk) {
                uint32_t ah[4], al[4], bh[2], bl[2];
                ldm_a_x4(ah, sQh, 0, kk * 16, kAtStride);
                ldm_a_x4(al, sQl, 0, kk * 16, kAtStride);
                ldm_b_x2(bh, sKh, n0, kk * 16, kAtStride);
                ldm_b_x2(bl, sKl, n0, kk * 16, kAtStride);
                pf_mma_m16n8k16(sc, ah, bh[0], bh[1]);
                pf_mma_m16n8k16(sc, ah, bl[0], bl[1]);
                pf_mma_m16n8k16(sc, al, bh[0], bh[1]);
            }
            const float scale = 1.0f / 16.0f;
            const int key0 = j0 + warp * 8 + 2 * t4;
            const bool v0 = (key0 < nsel);
            const bool v1 = (key0 + 1 < nsel);
            float s0 = v0 ? sc[0] * scale : -1e30f;
            float s1 = v1 ? sc[1] * scale : -1e30f;
            float s2 = v0 ? sc[2] * scale : -1e30f;
            float s3 = v1 ? sc[3] * scale : -1e30f;
            float mx0 = fmaxf(s0, s1);
            float mx1 = fmaxf(s2, s3);
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
            if (t4 == 0) {
                sRed[warp * 16 + g] = mx0;
                sRed[warp * 16 + g + 8] = mx1;
            }
            __syncthreads();
            float tmax0 = fmaxf(fmaxf(sRed[0 * 16 + g], sRed[1 * 16 + g]),
                                fmaxf(sRed[2 * 16 + g], sRed[3 * 16 + g]));
            float tmax1 = fmaxf(fmaxf(sRed[0 * 16 + g + 8], sRed[1 * 16 + g + 8]),
                                fmaxf(sRed[2 * 16 + g + 8], sRed[3 * 16 + g + 8]));
            const float nm0 = fmaxf(m0, tmax0);
            const float nm1 = fmaxf(m1, tmax1);
            const float al0 = expf(m0 - nm0);
            const float al1 = expf(m1 - nm1);
            m0 = nm0;
            m1 = nm1;
            l0 *= al0;
            l1 *= al1;
            __syncthreads();
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[i][0] *= al0;
                acc[i][1] *= al0;
                acc[i][2] *= al1;
                acc[i][3] *= al1;
            }
            const float p0 = (s0 > -1e29f) ? expf(s0 - nm0) : 0.f;
            const float p1 = (s1 > -1e29f) ? expf(s1 - nm0) : 0.f;
            const float p2 = (s2 > -1e29f) ? expf(s2 - nm1) : 0.f;
            const float p3 = (s3 > -1e29f) ? expf(s3 - nm1) : 0.f;
            {
                __half h0, lo0, h1, lo1, h2, lo2, h3, lo3;
                split_hi_lo(p0, h0, lo0);
                split_hi_lo(p1, h1, lo1);
                split_hi_lo(p2, h2, lo2);
                split_hi_lo(p3, h3, lo3);
                const int col = warp * 8 + 2 * t4;
                *reinterpret_cast<__half2*>(sPh + g * kAtPStride + col) =
                    __halves2half2(h0, h1);
                *reinterpret_cast<__half2*>(sPl + g * kAtPStride + col) =
                    __halves2half2(lo0, lo1);
                *reinterpret_cast<__half2*>(sPh + (g + 8) * kAtPStride + col) =
                    __halves2half2(h2, h3);
                *reinterpret_cast<__half2*>(sPl + (g + 8) * kAtPStride + col) =
                    __halves2half2(lo2, lo3);
            }
            float sm0 = p0 + p1;
            float sm1 = p2 + p3;
            sm0 += __shfl_xor_sync(0xffffffffu, sm0, 1);
            sm0 += __shfl_xor_sync(0xffffffffu, sm0, 2);
            sm1 += __shfl_xor_sync(0xffffffffu, sm1, 1);
            sm1 += __shfl_xor_sync(0xffffffffu, sm1, 2);
            if (t4 == 0) {
                sRed[warp * 16 + g] = sm0;
                sRed[warp * 16 + g + 8] = sm1;
            }
            __syncthreads();
            l0 += sRed[0 * 16 + g] + sRed[1 * 16 + g] + sRed[2 * 16 + g] + sRed[3 * 16 + g];
            l1 += sRed[0 * 16 + g + 8] + sRed[1 * 16 + g + 8] + sRed[2 * 16 + g + 8] +
                  sRed[3 * 16 + g + 8];
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t ah[4], al[4];
                ldm_a_x4(ah, sPh, 0, ks * 16, kAtPStride);
                ldm_a_x4(al, sPl, 0, ks * 16, kAtPStride);
#pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    const int n0d = warp * 64 + pair * 16;
                    uint32_t bh[4], bl[4];
                    ldm_b_x4_trans(bh, sVh, ks * 16, n0d, kAtStride);
                    ldm_b_x4_trans(bl, sVl, ks * 16, n0d, kAtStride);
                    pf_mma_m16n8k16(acc[pair * 2], ah, bh[0], bh[1]);
                    pf_mma_m16n8k16(acc[pair * 2], ah, bl[0], bl[1]);
                    pf_mma_m16n8k16(acc[pair * 2], al, bh[0], bh[1]);
                    pf_mma_m16n8k16(acc[pair * 2 + 1], ah, bh[2], bh[3]);
                    pf_mma_m16n8k16(acc[pair * 2 + 1], ah, bl[2], bl[3]);
                    pf_mma_m16n8k16(acc[pair * 2 + 1], al, bh[2], bh[3]);
                }
            }
            __syncthreads();
        }
    }

    // ---- Epilogue: normalize by lsum, transpose via smem, coalesced store ----
    __syncthreads();
    const float inv0 = (l0 > 0.f) ? (1.0f / l0) : 0.f;
    const float inv1 = (l1 > 0.f) ? (1.0f / l1) : 0.f;
    float* ob = reinterpret_cast<float*>(smem_at);  // [16][260] f32 = 16640 B
    constexpr int kObStride = 260;
#pragma unroll
    for (int tt = 0; tt < 8; ++tt) {
        const int col = warp * 64 + tt * 8 + 2 * t4;
        float2 v0 = make_float2(acc[tt][0] * inv0, acc[tt][1] * inv0);
        float2 v1 = make_float2(acc[tt][2] * inv1, acc[tt][3] * inv1);
        *reinterpret_cast<float2*>(ob + g * kObStride + col) = v0;
        *reinterpret_cast<float2*>(ob + (g + 8) * kObStride + col) = v1;
    }
    __syncthreads();
    float* orow = attn_out + size_t(t) * (kAtQH * kAtHD);
    const int n4 = kAtQH * (kAtHD / 4);
    for (int i = tid; i < n4; i += 128) {
        const int hh = i >> 6;
        const int c4 = i & 63;
        const float4 v = *reinterpret_cast<const float4*>(ob + hh * kObStride + c4 * 4);
        *reinterpret_cast<float4*>(orow + hh * kAtHD + c4 * 4) = v;
    }
}

// Wave 5B C4: 256-thread (8-warp) warp-specialized KV16 attention TC kernel.
// Warps 0-3 produce QK scores for tile t into a shared score buffer; warps 4-7
// consume the scores (online softmax + PV MMA) for tile t while the QK warps
// prefetch tile t+1's K/V. Per-warp MMA accumulation order, softmax reduction
// tree, P hi/lo split and epilogue arithmetic are identical to attn_tc_kernel
// => bit-identical outputs, while 8 warps/SM (vs 4) hide KV memory latency.

constexpr int kAtScoreBytes = 4 * 32 * 4 * sizeof(float);  // [4 warps][32][4]
constexpr int kAtPipeSmem = kAtSmem + kAtScoreBytes;

__device__ __forceinline__ void attn_pipe_bar_sync(int id, int count) {
    asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(count) : "memory");
}
__device__ __forceinline__ void attn_pipe_bar_arrive(int id, int count) {
    asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(count) : "memory");
}

__global__ void __launch_bounds__(256, 1) attn_tc16_pipe_kernel(
    const float* __restrict__ q, float* __restrict__ attn_out,
    const void* __restrict__ kv_g, int t0, int qcount, int base_pos,
    const int32_t* __restrict__ sel_tile, int sel_stride) {
    extern __shared__ __align__(16) uint8_t smem_at[];
    const int qb = int(blockIdx.x);
    if (qb >= qcount) return;
    const int t = t0 + qb;
    const int pos = base_pos + t;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const bool is_qk = (warp < 4);
    const int wg = warp & 3;
    const int tidg = tid & 127;
    const float* qrow = q + size_t(t) * (kAtQH * kAtHD);
    const bool use_sel = (sel_tile != nullptr) && (pos >= kIdxTopK);
    const int32_t* sel = use_sel ? (sel_tile + size_t(t) * sel_stride) : nullptr;
    const int nsel = sel ? kIdxTopK : (pos + 1);
    const int nTiles = (nsel + kAtBK - 1) / kAtBK;

    uint16_t* sQh = reinterpret_cast<uint16_t*>(smem_at + kAtQOff);
    uint16_t* sQl = reinterpret_cast<uint16_t*>(smem_at + kAtQOff + kAtQBytes);
    uint16_t* kvBuf = reinterpret_cast<uint16_t*>(smem_at + kAtKvOff);
    uint16_t* sPh = reinterpret_cast<uint16_t*>(smem_at + kAtPOff);
    uint16_t* sPl = sPh + kAtQH * kAtPStride;
    float* sRed = reinterpret_cast<float*>(smem_at + kAtRedOff);
    float* sScore = reinterpret_cast<float*>(smem_at + kAtSmem);
    const uint16_t* kvh = reinterpret_cast<const uint16_t*>(kv_g);

    // ---- Load Q (f32 -> hi/lo f16) into smem (all 256 threads) ----
    {
        const int n4 = kAtQH * (kAtHD / 4);
        for (int i = tid; i < n4; i += 256) {
            const int h = i >> 6;
            const int c4 = i & 63;
            const float4 v = *reinterpret_cast<const float4*>(qrow + h * kAtHD + c4 * 4);
            __half h0, l0, h1, l1, h2, l2, h3, l3;
            split_hi_lo(v.x, h0, l0);
            split_hi_lo(v.y, h1, l1);
            split_hi_lo(v.z, h2, l2);
            split_hi_lo(v.w, h3, l3);
            uint2 wh, wl;
            const __half2 ph0 = __halves2half2(h0, h1);
            const __half2 ph1 = __halves2half2(h2, h3);
            const __half2 pl0 = __halves2half2(l0, l1);
            const __half2 pl1 = __halves2half2(l2, l3);
            wh.x = *reinterpret_cast<const uint32_t*>(&ph0);
            wh.y = *reinterpret_cast<const uint32_t*>(&ph1);
            wl.x = *reinterpret_cast<const uint32_t*>(&pl0);
            wl.y = *reinterpret_cast<const uint32_t*>(&pl1);
            *reinterpret_cast<uint2*>(sQh + h * kAtStride + c4 * 4) = wh;
            *reinterpret_cast<uint2*>(sQl + h * kAtStride + c4 * 4) = wl;
        }
    }

    auto issue_kv16 = [&](int tile, int stage) {
        uint16_t* sK = kvBuf + size_t(stage * 2 + 0) * (kAtKBytes / 2);
        uint16_t* sV = kvBuf + size_t(stage * 2 + 1) * (kAtKBytes / 2);
        const int j0 = tile * kAtBK;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int c = tidg + i * 128;
            const int kk = c >> 6;
            const int ch = c & 63;
            const int j = j0 + kk;
            const bool valid = (j < nsel);
            const int key = valid ? (sel ? sel[j] : j) : 0;
            const int isv = ch >> 5;
            const int chh = ch & 31;
            const uint16_t* src = kvh + size_t(key) * kAtKV + (isv ? 256 : 0) + chh * 8;
            uint16_t* dst = (isv ? sV : sK) + kk * kAtStride + chh * 8;
            if (valid)
                pf_cp_async_16(dst, src);
            else
                pf_cp_async_16_zfill(dst, kvh, 0);
        }
    };

    __syncthreads();  // Q ready
    if (is_qk) {
        issue_kv16(0, 0);
        pf_cp_async_commit();
        pf_cp_async_wait<0>();
    }
    __syncthreads();  // stage 0 K/V visible to both groups

    if (is_qk) {
        // ---- Producer: QK tiles, prefetching next K/V stage ----
        for (int tile = 0; tile < nTiles; ++tile) {
            const int stage = tile & 1;
            if (tile > 0) {
                pf_cp_async_wait<0>();
                attn_pipe_bar_sync(1, 128);
            }
            const uint16_t* sKh = kvBuf + size_t(stage * 2 + 0) * (kAtKBytes / 2);
            float sc[4] = {0.f, 0.f, 0.f, 0.f};
            const int n0 = wg * 8;
#pragma unroll 2
            for (int kk = 0; kk < 16; ++kk) {
                uint32_t ah[4], al[4], b[2];
                ldm_a_x4(ah, sQh, 0, kk * 16, kAtStride);
                ldm_a_x4(al, sQl, 0, kk * 16, kAtStride);
                ldm_b_x2(b, sKh, n0, kk * 16, kAtStride);
                pf_mma_m16n8k16(sc, ah, b[0], b[1]);
                pf_mma_m16n8k16(sc, al, b[0], b[1]);
            }
            if (tile > 0) attn_pipe_bar_sync(4, 256);  // score slot consumed
            *reinterpret_cast<float4*>(sScore + (size_t(wg) * 32 + lane) * 4) =
                make_float4(sc[0], sc[1], sc[2], sc[3]);
            attn_pipe_bar_arrive(3, 256);  // scores ready
            if (tile + 1 < nTiles) {
                if (tile >= 1) {
                    // stage (tile+1)&1 == (tile-1)&1: wait until PV finished
                    // tile-1 before overwriting it.
                    const int sid = ((tile - 1) & 1) ? 6 : 5;
                    attn_pipe_bar_sync(sid, 256);
                }
                issue_kv16(tile + 1, (tile + 1) & 1);
                pf_cp_async_commit();
            }
        }
        return;
    }

    // ---- Consumer (warps 4..7): softmax + PV for each tile ----
    const int w = warp - 4;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) acc[i][qq] = 0.f;
    for (int tile = 0; tile < nTiles; ++tile) {
        const int stage = tile & 1;
        const int j0 = tile * kAtBK;
        attn_pipe_bar_sync(3, 256);  // scores ready
        const float4 sc4 =
            *reinterpret_cast<const float4*>(sScore + (size_t(w) * 32 + lane) * 4);
        if (tile + 1 < nTiles) attn_pipe_bar_arrive(4, 256);  // score slot free
        const float scale = 1.0f / 16.0f;
        const int key0 = j0 + w * 8 + 2 * t4;
        const bool v0 = (key0 < nsel);
        const bool v1 = (key0 + 1 < nsel);
        const float s0 = v0 ? sc4.x * scale : -1e30f;
        const float s1 = v1 ? sc4.y * scale : -1e30f;
        const float s2 = v0 ? sc4.z * scale : -1e30f;
        const float s3 = v1 ? sc4.w * scale : -1e30f;
        float mx0 = fmaxf(s0, s1);
        float mx1 = fmaxf(s2, s3);
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        if (t4 == 0) {
            sRed[w * 16 + g] = mx0;
            sRed[w * 16 + g + 8] = mx1;
        }
        attn_pipe_bar_sync(2, 128);
        float tmax0 = fmaxf(fmaxf(sRed[0 * 16 + g], sRed[1 * 16 + g]),
                            fmaxf(sRed[2 * 16 + g], sRed[3 * 16 + g]));
        float tmax1 = fmaxf(fmaxf(sRed[0 * 16 + g + 8], sRed[1 * 16 + g + 8]),
                            fmaxf(sRed[2 * 16 + g + 8], sRed[3 * 16 + g + 8]));
        const float nm0 = fmaxf(m0, tmax0);
        const float nm1 = fmaxf(m1, tmax1);
        const float al0 = expf(m0 - nm0);
        const float al1 = expf(m1 - nm1);
        m0 = nm0;
        m1 = nm1;
        l0 *= al0;
        l1 *= al1;
        attn_pipe_bar_sync(2, 128);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i][0] *= al0;
            acc[i][1] *= al0;
            acc[i][2] *= al1;
            acc[i][3] *= al1;
        }
        const float p0 = (s0 > -1e29f) ? expf(s0 - nm0) : 0.f;
        const float p1 = (s1 > -1e29f) ? expf(s1 - nm0) : 0.f;
        const float p2 = (s2 > -1e29f) ? expf(s2 - nm1) : 0.f;
        const float p3 = (s3 > -1e29f) ? expf(s3 - nm1) : 0.f;
        {
            __half h0, lo0, h1, lo1;
            split_hi_lo(p0, h0, lo0);
            split_hi_lo(p1, h1, lo1);
            const __half2 hh = __halves2half2(h0, h1);
            const __half2 ll = __halves2half2(lo0, lo1);
            const int col = w * 8 + 2 * t4;
            *reinterpret_cast<__half2*>(sPh + g * kAtPStride + col) = hh;
            *reinterpret_cast<__half2*>(sPl + g * kAtPStride + col) = ll;
            __half h2, lo2, h3, lo3;
            split_hi_lo(p2, h2, lo2);
            split_hi_lo(p3, h3, lo3);
            const __half2 hh2 = __halves2half2(h2, h3);
            const __half2 ll2 = __halves2half2(lo2, lo3);
            *reinterpret_cast<__half2*>(sPh + (g + 8) * kAtPStride + col) = hh2;
            *reinterpret_cast<__half2*>(sPl + (g + 8) * kAtPStride + col) = ll2;
        }
        float sm0 = p0 + p1;
        float sm1 = p2 + p3;
        sm0 += __shfl_xor_sync(0xffffffffu, sm0, 1);
        sm0 += __shfl_xor_sync(0xffffffffu, sm0, 2);
        sm1 += __shfl_xor_sync(0xffffffffu, sm1, 1);
        sm1 += __shfl_xor_sync(0xffffffffu, sm1, 2);
        if (t4 == 0) {
            sRed[w * 16 + g] = sm0;
            sRed[w * 16 + g + 8] = sm1;
        }
        attn_pipe_bar_sync(2, 128);
        l0 += sRed[0 * 16 + g] + sRed[1 * 16 + g] + sRed[2 * 16 + g] + sRed[3 * 16 + g];
        l1 += sRed[0 * 16 + g + 8] + sRed[1 * 16 + g + 8] + sRed[2 * 16 + g + 8] +
              sRed[3 * 16 + g + 8];
        const uint16_t* sVh = kvBuf + size_t(stage * 2 + 1) * (kAtKBytes / 2);
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t ah[4], al[4];
            ldm_a_x4(ah, sPh, 0, ks * 16, kAtPStride);
            ldm_a_x4(al, sPl, 0, ks * 16, kAtPStride);
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const int n0d = w * 64 + pair * 16;
                uint32_t b[4];
                ldm_b_x4_trans(b, sVh, ks * 16, n0d, kAtStride);
                pf_mma_m16n8k16(acc[pair * 2], ah, b[0], b[1]);
                pf_mma_m16n8k16(acc[pair * 2], al, b[0], b[1]);
                pf_mma_m16n8k16(acc[pair * 2 + 1], ah, b[2], b[3]);
                pf_mma_m16n8k16(acc[pair * 2 + 1], al, b[2], b[3]);
            }
        }
        attn_pipe_bar_sync(2, 128);
        if (tile + 2 < nTiles) {
            const int sid = (tile & 1) ? 6 : 5;
            attn_pipe_bar_arrive(sid, 256);
        }
    }

    // ---- Epilogue (PV group only; same arithmetic/layout) ----
    attn_pipe_bar_sync(2, 128);
    const float inv0 = (l0 > 0.f) ? (1.0f / l0) : 0.f;
    const float inv1 = (l1 > 0.f) ? (1.0f / l1) : 0.f;
    float* ob = reinterpret_cast<float*>(smem_at);
    constexpr int kObStride = 260;
#pragma unroll
    for (int tt = 0; tt < 8; ++tt) {
        const int col = w * 64 + tt * 8 + 2 * t4;
        float2 v0 = make_float2(acc[tt][0] * inv0, acc[tt][1] * inv0);
        float2 v1 = make_float2(acc[tt][2] * inv1, acc[tt][3] * inv1);
        *reinterpret_cast<float2*>(ob + g * kObStride + col) = v0;
        *reinterpret_cast<float2*>(ob + (g + 8) * kObStride + col) = v1;
    }
    attn_pipe_bar_sync(2, 128);
    float* orow = attn_out + size_t(t) * (kAtQH * kAtHD);
    const int n4 = kAtQH * (kAtHD / 4);
    for (int i = tidg; i < n4; i += 128) {
        const int hh = i >> 6;
        const int c4 = i & 63;
        const float4 v = *reinterpret_cast<const float4*>(ob + hh * kObStride + c4 * 4);
        *reinterpret_cast<float4*>(orow + hh * kAtHD + c4 * 4) = v;
    }
}

template <bool KV16>
void attn_tc_launch(const float* q, float* attn_out, const void* kv, int t0, int qcount,
                    int base_pos, const int32_t* sel_tile, int sel_stride,
                    cudaStream_t stream = 0) {
    if (qcount <= 0) return;
    if constexpr (KV16) {
        static bool attr_set16 = false;
        if (!attr_set16) {
            M5PF_TRY(cudaFuncSetAttribute(attn_tc16_pipe_kernel,
                                          cudaFuncAttributeMaxDynamicSharedMemorySize,
                                          kAtPipeSmem));
            attr_set16 = true;
        }
        attn_tc16_pipe_kernel<<<qcount, 256, kAtPipeSmem, stream>>>(
            q, attn_out, kv, t0, qcount, base_pos, sel_tile, sel_stride);
    } else {
        static bool attr_set = false;
        if (!attr_set) {
            M5PF_TRY(cudaFuncSetAttribute(attn_tc_kernel<KV16>,
                                          cudaFuncAttributeMaxDynamicSharedMemorySize,
                                          kAtSmem));
            attr_set = true;
        }
        attn_tc_kernel<KV16><<<qcount, 128, kAtSmem, stream>>>(
            q, attn_out, kv, t0, qcount, base_pos, sel_tile, sel_stride);
    }
}

// ---------------------------------------------------------------------------
// Tensor-Core indexer score kernel (split hi/lo 3-term): 16 queries x 64 keys
// per CTA, 256 threads (8 warps = 4 heads x 2 key halves of 32 keys).
// Computes scores[q][j] = sum_h iw[q][h] * relu(qi[q][h] . ic[j]).
// FP32 operand precision ~22 bits per operand, f32 mma accumulation.
// ---------------------------------------------------------------------------
constexpr int kIxQT = 16;
constexpr int kIxBK = 64;
constexpr int kIxStride = 136;  // halfs per row (128 + 8 pad; conflict-free)
constexpr int kIxQBytes = kIxQT * kIxStride * 2;   // 4352 B per (head, hi/lo)
constexpr int kIxKBytes = kIxBK * kIxStride * 2;   // 17408 B per (hi/lo)
constexpr int kIxQBlock = 4 * 2 * kIxQBytes;       // 34816 B
constexpr int kIxKOff = kIxQBlock;
constexpr int kIxRedOff = kIxKOff + 2 * kIxKBytes;  // +34816
constexpr int kIxIwOff = kIxRedOff + 8 * kIxQT * 33 * 4;  // +16896
constexpr int kIxSmem = kIxIwOff + 64 * 4;         // +256 = 86784 B

__global__ void __launch_bounds__(256) idx_score_tc_kernel(
    const float* __restrict__ qi, const float* __restrict__ iw,
    const float* __restrict__ idx_cache, int q0, int qcount, int M, int base_pos,
    int max_ctx, int nkey, int score_stride, float* __restrict__ scores) {
    extern __shared__ __align__(16) uint8_t smem_ix[];
    const int tid = int(threadIdx.x);
    const int qb = int(blockIdx.x) * kIxQT;
    const int j0 = int(blockIdx.y) * kIxBK;
    if (qb >= qcount) return;
    uint16_t* sQ = reinterpret_cast<uint16_t*>(smem_ix);  // [4 heads][2][16][136]
    uint16_t* sK = reinterpret_cast<uint16_t*>(smem_ix + kIxKOff);  // [2][32][136]
    float* sRed = reinterpret_cast<float*>(smem_ix + kIxRedOff);    // [8 warps][16][17]
    float* sIw = reinterpret_cast<float*>(smem_ix + kIxIwOff);      // [16][4]
    auto sQp = [&](int h, int hl) -> uint16_t* {
        return sQ + (size_t(h * 2 + hl) * kIxQT * kIxStride);
    };
    auto sKp = [&](int hl) -> uint16_t* {
        return sK + size_t(hl) * kIxBK * kIxStride;
    };
    // Load queries: 16 reqs x 4 heads x 128 dims f32 -> hi/lo f16.
    {
        const int n4 = kIxQT * 128;  // 16 * (512/4) = 2048 float4
        for (int i = tid; i < n4; i += 256) {
            const int qr = i >> 7;
            const int c4 = i & 127;
            const int h = c4 >> 5;
            const int d4 = c4 & 31;
            const int gt = q0 + qb + qr;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (qb + qr < qcount && gt < M)
                v = *reinterpret_cast<const float4*>(qi + size_t(gt) * 512 + c4 * 4);
            __half h0, l0, h1, l1, h2, l2, h3, l3;
            split_hi_lo(v.x, h0, l0);
            split_hi_lo(v.y, h1, l1);
            split_hi_lo(v.z, h2, l2);
            split_hi_lo(v.w, h3, l3);
            uint2 wh, wl;
            const __half2 ph0 = __halves2half2(h0, h1);
            const __half2 ph1 = __halves2half2(h2, h3);
            const __half2 pl0 = __halves2half2(l0, l1);
            const __half2 pl1 = __halves2half2(l2, l3);
            wh.x = *reinterpret_cast<const uint32_t*>(&ph0);
            wh.y = *reinterpret_cast<const uint32_t*>(&ph1);
            wl.x = *reinterpret_cast<const uint32_t*>(&pl0);
            wl.y = *reinterpret_cast<const uint32_t*>(&pl1);
            *reinterpret_cast<uint2*>(sQp(h, 0) + qr * kIxStride + d4 * 4) = wh;
            *reinterpret_cast<uint2*>(sQp(h, 1) + qr * kIxStride + d4 * 4) = wl;
        }
        if (tid < kIxQT * 4) {
            const int qr = tid >> 2;
            const int h = tid & 3;
            const int gt = q0 + qb + qr;
            sIw[tid] = (qb + qr < qcount && gt < M) ? iw[size_t(gt) * 4 + h] : 0.f;
        }
    }
    // Load keys: 32 keys x 128 dims f32 -> hi/lo f16.
    {
        const int n4 = kIxBK * 32;  // 1024 float4
        for (int i = tid; i < n4; i += 256) {
            const int kk = i >> 5;
            const int d4 = i & 31;
            const int j = j0 + kk;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (j < max_ctx && j < nkey)
                v = *reinterpret_cast<const float4*>(idx_cache + size_t(j) * 128 + d4 * 4);
            __half h0, l0, h1, l1, h2, l2, h3, l3;
            split_hi_lo(v.x, h0, l0);
            split_hi_lo(v.y, h1, l1);
            split_hi_lo(v.z, h2, l2);
            split_hi_lo(v.w, h3, l3);
            uint2 wh, wl;
            const __half2 ph0 = __halves2half2(h0, h1);
            const __half2 ph1 = __halves2half2(h2, h3);
            const __half2 pl0 = __halves2half2(l0, l1);
            const __half2 pl1 = __halves2half2(l2, l3);
            wh.x = *reinterpret_cast<const uint32_t*>(&ph0);
            wh.y = *reinterpret_cast<const uint32_t*>(&ph1);
            wl.x = *reinterpret_cast<const uint32_t*>(&pl0);
            wl.y = *reinterpret_cast<const uint32_t*>(&pl1);
            *reinterpret_cast<uint2*>(sKp(0) + kk * kIxStride + d4 * 4) = wh;
            *reinterpret_cast<uint2*>(sKp(1) + kk * kIxStride + d4 * 4) = wl;
        }
    }
    __syncthreads();
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int head = warp & 3;
    const int khalf = warp >> 2;  // 0..1 (32 keys = 4 n8 tiles)
    const int n0 = khalf * 32;
    float acc[4][4];
#pragma unroll
    for (int t = 0; t < 4; ++t)
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) acc[t][qq] = 0.f;
    const uint16_t* qh = sQp(head, 0);
    const uint16_t* ql = sQp(head, 1);
    const uint16_t* kh = sKp(0);
    const uint16_t* kl = sKp(1);
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        uint32_t ah[4], al[4], bh0[4], bl0[4], bh1[4], bl1[4];
        ldm_a_x4(ah, qh, 0, ks * 16, kIxStride);
        ldm_a_x4(al, ql, 0, ks * 16, kIxStride);
        ldm_b_x4(bh0, kh, n0, ks * 16, kIxStride);
        ldm_b_x4(bl0, kl, n0, ks * 16, kIxStride);
        ldm_b_x4(bh1, kh, n0 + 16, ks * 16, kIxStride);
        ldm_b_x4(bl1, kl, n0 + 16, ks * 16, kIxStride);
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
    // Apply relu + iw per head; store into red[warp][q][key_global_in_tile]
    const int g = lane >> 2;
    const int t4 = lane & 3;
    float* redw = sRed + size_t(warp) * (kIxQT * 33);
    const float w_g = sIw[g * 4 + head];
    const float w_g8 = sIw[(g + 8) * 4 + head];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int k0 = t * 8 + 2 * t4;  // local key within this warp's 32 keys
        const float v0 = acc[t][0] > 0.f ? acc[t][0] * w_g : 0.f;
        const float v1 = acc[t][1] > 0.f ? acc[t][1] * w_g : 0.f;
        const float v2 = acc[t][2] > 0.f ? acc[t][2] * w_g8 : 0.f;
        const float v3 = acc[t][3] > 0.f ? acc[t][3] * w_g8 : 0.f;
        redw[g * 33 + k0] = v0;
        redw[g * 33 + k0 + 1] = v1;
        redw[(g + 8) * 33 + k0] = v2;
        redw[(g + 8) * 33 + k0 + 1] = v3;
    }
    __syncthreads();
    // Final reduction across 4 heads and write scores.
    for (int i = tid; i < kIxQT * kIxBK; i += 256) {
        const int qr = i >> 6;
        const int kloc = i & 63;
        const int kh = kloc >> 5;
        const int ksub = kloc & 31;
        const int j = j0 + kloc;
        const int qr_t = qb + qr;
        if (qr_t >= qcount || j >= score_stride || j >= max_ctx) continue;
        const int gt = q0 + qr_t;
        if (gt >= M) continue;
        const int pos = base_pos + gt;
        if (j > pos) continue;
        float s = 0.f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float* rw = sRed + size_t(h + 4 * kh) * (kIxQT * 33);
            s += rw[qr * 33 + ksub];
        }
        scores[size_t(qr_t) * size_t(score_stride) + j] = s;
    }
}

// ---------------------------------------------------------------------------
// Wave 4B Q6 indexer score kernel (v3): 32 queries x 32 keys per key tile,
// 512 threads (16 warps = 2 q-groups x 4 key n8 tiles x 2 head pairs) for
// 2x warp occupancy (16 warps/SM at 1 CTA/SM, same 90 KB SMEM footprint as
// v2's 98 KB). Q (4 heads hi/lo, 64 KB) and K (hi/lo, 16 KB) are XOR-swizzled;
// the next key tile's raw f32 keys are prefetched into registers during the
// current tile's MMA compute (no separate raw SMEM buffer), then converted
// into the K hi/lo block after a barrier. Head-pair partial sums are combined
// through an 8 KB shared buffer in exact h0+h1+h2+h3 order, so scores are
// bit-identical to v2.
// ---------------------------------------------------------------------------
constexpr int kIx2Q = 32;
constexpr int kIx2BK = 32;
constexpr int kIx2QBytes = 4 * 2 * kIx2Q * 128 * 2;       // 65536 B
constexpr int kIx2KBytes = 2 * kIx2BK * 128 * 2;          // 16384 B
constexpr int kIx2RedOff = kIx2QBytes + kIx2KBytes;       // 81920 B
constexpr int kIx2Smem = kIx2RedOff + 8 * 2 * 128 * 4;    // 90112 B

__device__ __forceinline__ int ix2_off(int row, int chunk) {
    const int phys = chunk ^ (row & 7);
    return row * 128 + phys * 8;
}

__device__ __forceinline__ void ix2_ldm2(uint32_t b[2], unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(b[0]), "=r"(b[1])
                 : "r"(addr));
}

__device__ __forceinline__ float4 ix2_ldg4(const float* p) {
    float4 v;
    asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p));
    return v;
}

__global__ void __launch_bounds__(512, 1) idx_score_tc2_kernel(
    const float* __restrict__ qi, const float* __restrict__ iw,
    const float* __restrict__ idx_cache, int q0, int qcount, int M, int base_pos,
    int max_ctx, int nkey, int score_stride, float* __restrict__ scores, int KN) {
    extern __shared__ __align__(16) uint8_t smem_ix2[];
    const int tid = int(threadIdx.x);
    const int qb = int(blockIdx.x) * kIx2Q;
    const int run = int(blockIdx.y);
    const int qmax = min(qcount - 1, qb + kIx2Q - 1);
    if (qb >= qcount || qmax < 0) return;
    const int pos_max = base_pos + q0 + qmax;
    const int keytiles = (nkey + kIx2BK - 1) / kIx2BK;
    const int jmax_tiles = (min(nkey, pos_max + 1) + kIx2BK - 1) / kIx2BK;
    const int t_end = min((run + 1) * KN, min(keytiles, jmax_tiles));
    const int t_start = run * KN;
    if (t_start >= t_end) return;

    uint16_t* sQ = reinterpret_cast<uint16_t*>(smem_ix2);
    uint16_t* sK = reinterpret_cast<uint16_t*>(smem_ix2 + kIx2QBytes);
    float* sRed = reinterpret_cast<float*>(smem_ix2 + kIx2RedOff);
    __shared__ float sIw_s[kIx2Q * 4];

    // ---- Load Q once (f32 -> hi/lo f16) + iw ----
    {
        const int n4 = kIx2Q * 128;  // 32 queries * 512 floats / 4
        for (int i = tid; i < n4; i += 512) {
            const int qr = i >> 7;
            const int c4 = i & 127;
            const int h = c4 >> 5;
            const int d4 = c4 & 31;
            const int gt = q0 + qb + qr;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (qb + qr < qcount && gt < M)
                v = *reinterpret_cast<const float4*>(qi + size_t(gt) * 512 + c4 * 4);
            __half h0, l0, h1, l1, h2, l2, h3, l3;
            split_hi_lo(v.x, h0, l0);
            split_hi_lo(v.y, h1, l1);
            split_hi_lo(v.z, h2, l2);
            split_hi_lo(v.w, h3, l3);
            uint2 wh, wl;
            const __half2 ph0 = __halves2half2(h0, h1);
            const __half2 ph1 = __halves2half2(h2, h3);
            const __half2 pl0 = __halves2half2(l0, l1);
            const __half2 pl1 = __halves2half2(l2, l3);
            wh.x = *reinterpret_cast<const uint32_t*>(&ph0);
            wh.y = *reinterpret_cast<const uint32_t*>(&ph1);
            wl.x = *reinterpret_cast<const uint32_t*>(&pl0);
            wl.y = *reinterpret_cast<const uint32_t*>(&pl1);
            const int off = ix2_off(qr, d4 >> 1) + (d4 & 1) * 4;
            *reinterpret_cast<uint2*>(sQ + (h * 2 + 0) * (kIx2Q * 128) + off) = wh;
            *reinterpret_cast<uint2*>(sQ + (h * 2 + 1) * (kIx2Q * 128) + off) = wl;
        }
        if (tid < kIx2Q * 4) {
            const int qr = tid >> 2;
            const int h = tid & 3;
            const int gt = q0 + qb + qr;
            sIw_s[tid] = (qb + qr < qcount && gt < M) ? iw[size_t(gt) * 4 + h] : 0.f;
        }
    }

    // Load a key tile from global into registers (2 float4 per thread).
    auto load_tile_regs = [&](int tile, float4 out[2]) {
        const int j0 = tile * kIx2BK;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int c = tid + i * 512;  // 1024 float4 = 32 keys x 128 floats
            const int kk = c >> 5;
            const int ch = c & 31;
            const int j = j0 + kk;
            const bool valid = (j < max_ctx && j < nkey);
            out[i] = valid ? ix2_ldg4(idx_cache + size_t(j) * 128 + ch * 4)
                           : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    // Convert registers -> XOR-swizzled hi/lo f16 key block.
    auto store_tile_k = [&](const float4 v[2]) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int c = tid + i * 512;
            const int kk = c >> 5;
            const int ch = c & 31;
            float4 x = v[i];
            __half h0, l0, h1, l1, h2, l2, h3, l3;
            split_hi_lo(x.x, h0, l0);
            split_hi_lo(x.y, h1, l1);
            split_hi_lo(x.z, h2, l2);
            split_hi_lo(x.w, h3, l3);
            uint2 wh, wl;
            const __half2 ph0 = __halves2half2(h0, h1);
            const __half2 ph1 = __halves2half2(h2, h3);
            const __half2 pl0 = __halves2half2(l0, l1);
            const __half2 pl1 = __halves2half2(l2, l3);
            wh.x = *reinterpret_cast<const uint32_t*>(&ph0);
            wh.y = *reinterpret_cast<const uint32_t*>(&ph1);
            wl.x = *reinterpret_cast<const uint32_t*>(&pl0);
            wl.y = *reinterpret_cast<const uint32_t*>(&pl1);
            const int off = ix2_off(kk, ch >> 1) + (ch & 1) * 4;
            *reinterpret_cast<uint2*>(sK + off) = wh;
            *reinterpret_cast<uint2*>(sK + kIx2BK * 128 + off) = wl;
        }
    };

    {
        float4 k0[2];
        load_tile_regs(t_start, k0);
        store_tile_k(k0);
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qgrp = warp >> 3;        // 0..1 (16-query group)
    const int rem = warp & 7;
    const int ktile = rem & 3;         // 0..3: 8-key n8 tile within BK=32
    const int hp = rem >> 2;           // 0..1: head pair (0: h0,h1; 1: h2,h3)
    const int qbase = qgrp * 16;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int ar = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int abit = (lane >> 4) & 1;
    const int krow = ktile * 8 + (lane & 7);
    const int kchb = (lane >> 3) & 1;
    const int qrow = qbase + ar;
    const int h0 = hp * 2;
    const int qr0 = qbase + g;
    const int qr1 = qbase + g + 8;
    const float scale = 1.0f / 16.0f;  // unused here; kept semantics in store
    (void)scale;
    const int pair_id = qgrp * 4 + ktile;

    for (int tile = t_start; tile < t_end; ++tile) {
        const int j0 = tile * kIx2BK;
        float4 nraw[2];
        if (tile + 1 < t_end) load_tile_regs(tile + 1, nraw);

        float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int qch = s * 2 + abit;
            const int kch = s * 2 + kchb;
            const unsigned kh = static_cast<unsigned>(__cvta_generic_to_shared(
                sK + ix2_off(krow, kch)));
            const unsigned kl = kh + kIx2BK * 128 * 2;
            uint32_t bh[2], bl[2];
            ix2_ldm2(bh, kh);
            ix2_ldm2(bl, kl);
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const int h = h0 + hh;
                const uint16_t* qp = sQ + (h * 2) * (kIx2Q * 128);
                const unsigned qh = static_cast<unsigned>(__cvta_generic_to_shared(
                    qp + ix2_off(qrow, qch)));
                const unsigned ql = qh + kIx2Q * 128 * 2;
                uint32_t a[4], al[4];
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                    : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                    : "r"(qh));
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                    : "=r"(al[0]), "=r"(al[1]), "=r"(al[2]), "=r"(al[3])
                    : "r"(ql));
                pf_mma_m16n8k16(acc[hh], a, bh[0], bh[1]);
                pf_mma_m16n8k16(acc[hh], a, bl[0], bl[1]);
                pf_mma_m16n8k16(acc[hh], al, bh[0], bh[1]);
            }
        }
        float sum[4] = {0.f, 0.f, 0.f, 0.f};
        if (hp == 0) {
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const int h = h0 + hh;
                const float wg = sIw_s[qr0 * 4 + h];
                const float wg8 = sIw_s[qr1 * 4 + h];
                sum[0] += acc[hh][0] > 0.f ? acc[hh][0] * wg : 0.f;
                sum[1] += acc[hh][1] > 0.f ? acc[hh][1] * wg : 0.f;
                sum[2] += acc[hh][2] > 0.f ? acc[hh][2] * wg8 : 0.f;
                sum[3] += acc[hh][3] > 0.f ? acc[hh][3] * wg8 : 0.f;
            }
        } else {
            float r0[4], r1[4];
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const int h = h0 + hh;
                const float wg = sIw_s[qr0 * 4 + h];
                const float wg8 = sIw_s[qr1 * 4 + h];
                float* rr = hh == 0 ? r0 : r1;
                rr[0] = acc[hh][0] > 0.f ? acc[hh][0] * wg : 0.f;
                rr[1] = acc[hh][1] > 0.f ? acc[hh][1] * wg : 0.f;
                rr[2] = acc[hh][2] > 0.f ? acc[hh][2] * wg8 : 0.f;
                rr[3] = acc[hh][3] > 0.f ? acc[hh][3] * wg8 : 0.f;
            }
            float* rd = sRed + size_t(pair_id) * 256 + size_t(lane) * 4;
            *reinterpret_cast<float4*>(rd) =
                make_float4(r0[0], r0[1], r0[2], r0[3]);
            *reinterpret_cast<float4*>(rd + 128) =
                make_float4(r1[0], r1[1], r1[2], r1[3]);
        }
        __syncthreads();  // red ready; sK free for next tile
        if (hp == 0) {
            const float* rd = sRed + size_t(pair_id) * 256 + size_t(lane) * 4;
            const float4 r2 = *reinterpret_cast<const float4*>(rd);
            const float4 r3 = *reinterpret_cast<const float4*>(rd + 128);
            sum[0] += r2.x; sum[0] += r3.x;
            sum[1] += r2.y; sum[1] += r3.y;
            sum[2] += r2.z; sum[2] += r3.z;
            sum[3] += r2.w; sum[3] += r3.w;
            const int key0 = j0 + ktile * 8 + 2 * t4;
            const int key1 = key0 + 1;
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int q = rr == 0 ? qr0 : qr1;
                const int qr_t = qb + q;
                if (qr_t >= qcount) continue;
                const int gt = q0 + qr_t;
                if (gt >= M) continue;
                const int pos = base_pos + gt;
                const float s0 = sum[rr * 2];
                const float s1 = sum[rr * 2 + 1];
                const bool ok0 = (key0 <= pos) && key0 < score_stride &&
                                 key0 < max_ctx && key0 < nkey;
                const bool ok1 = (key1 <= pos) && key1 < score_stride &&
                                 key1 < max_ctx && key1 < nkey;
                float* row = scores + size_t(qr_t) * size_t(score_stride);
                if (ok0) row[key0] = s0;
                if (ok1) row[key1] = s1;
            }
        }
        if (tile + 1 < t_end) store_tile_k(nraw);
        __syncthreads();  // next K ready; red reads complete
    }
}

inline void idx_score_tc_launch(const float* qi, const float* iw, const float* idx_cache,
                                int q0, int qcount, int M, int base_pos, int max_ctx,
                                int nkey, int score_stride, float* scores,
                                cudaStream_t stream = 0) {
    if (qcount <= 0 || nkey <= 0) return;
    static bool attr_set = false;
    if (!attr_set) {
        M5PF_TRY(cudaFuncSetAttribute(idx_score_tc2_kernel,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, kIx2Smem));
        attr_set = true;
    }
    const int nq_tiles = (qcount + kIx2Q - 1) / kIx2Q;
    const int keytiles = (nkey + kIx2BK - 1) / kIx2BK;
    static const int ix2_target = []() {
        const char* e = std::getenv("M5PF_IX2_TARGET");
        const int v = e ? std::atoi(e) : 96;
        return v >= 8 ? v : 96;
    }();
    static const int ix2_kn_cap = []() {
        const char* e = std::getenv("M5PF_IX2_KN_CAP");
        const int v = e ? std::atoi(e) : 64;
        return v >= 4 ? v : 64;
    }();
    const int target = ix2_target;
    int nruns_t = (target + nq_tiles - 1) / nq_tiles;
    if (nruns_t < 1) nruns_t = 1;
    int KN = keytiles / nruns_t;
    if (KN < 1) KN = 1;
    if (KN > ix2_kn_cap) KN = ix2_kn_cap;
    int nruns = (keytiles + KN - 1) / KN;
    // Wave 6B: round the block grid up to whole SM waves so the last wave
    // does not leave SMs idle. Pure scheduling change: every key tile is
    // still computed by exactly one block with unchanged per-key math/order.
    static const int nsm_ = []() {
        int dev = 0, v = 0;
        if (cudaGetDevice(&dev) == cudaSuccess)
            (void)cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev);
        return v > 0 ? v : 48;
    }();
    if ((nq_tiles * nruns) % nsm_ != 0) {
        int nr2 = nruns;
        for (int add = 1; add <= nsm_; ++add) {
            if ((nq_tiles * (nruns + add)) % nsm_ == 0) {
                nr2 = nruns + add;
                break;
            }
        }
        if (nr2 > nruns && nr2 <= keytiles) {
            const int kn2 = (keytiles + nr2 - 1) / nr2;
            if (kn2 >= 1 && kn2 <= KN) {
                KN = kn2;
                nruns = (keytiles + KN - 1) / KN;
            }
        }
    }
    dim3 grid(nq_tiles, nruns);
    idx_score_tc2_kernel<<<grid, 512, kIx2Smem, stream>>>(
        qi, iw, idx_cache, q0, qcount, M, base_pos, max_ctx, nkey, score_stride, scores, KN);
}
}  // namespace m5pf_w1
