#pragma once
// M2A unified Tensor-Core GQA (16:1) FlashAttention for Muse Glimmer prefill.
//
// One kernel handles both 39 SWA layers (RoPE, 2048 ring + cur_kv) and 13
// global NoPE layers (linear fp16 cache, or the k8v4rot cache after the
// per-layer lossless expansion into the aliased scratch buffer).
//
// Geometry: CTA = 8 tokens x 16 Q heads of one KV head -> M = 128 query rows
// (8 warps, warp w owns token t0+w, rows = 16 Q heads of that token -> causal
// masks and SWA bounds are warp-uniform). Bk = 32 keys per tile, Dh = 128.
// QK^T: M=128 x N=32 x K=128, PV: M=128 x N=128 x K=32, both via
// mma.m16n8k16.row.col.f32.f16.f16.f32 into exact FP32 online softmax
// (m, l, O_f32) -- FP16-accumulate has the same 65.6 TFLOPS peak on this GPU
// (Step 0) so the exact FP32-accumulate form is used directly.
// SMEM: 2 stages K+V (32 keys x 136-half padded rows) = 34,816 B; the same
// region stages Q (128 rows x 136 halves) before the KV loop. Padded row
// stride 136 halves makes ldmatrix conflict-free and ldmatrix.x4.trans loads
// V^T directly (no SMEM transpose). 0 spills.
#include "mg/mg_config.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <math_constants.h>

namespace mg {
namespace tca {

constexpr int kBq = 8;              // tokens per CTA (= warps)
constexpr int kBk = 32;             // keys per KV tile
constexpr int kDh = 128;            // head dim
constexpr int kRowStride = 136;     // padded halves per SMEM row (128 + 8)
constexpr int kTileK = kBk * kRowStride;        // 4352 halves (K or V tile)
constexpr int kStageHalves = 2 * kTileK;        // 8704 halves (K + V)
constexpr int kSmemHalves = 2 * kStageHalves;   // 17408 halves = 34816 B
constexpr int kSmemBytes = kSmemHalves * 2;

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
__device__ __forceinline__ void ldm4t(uint32_t r[4], unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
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
__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// SWA = true: sliding-window layers (cache = [2][2048][256] ring, cur_kv =
//             [T][2][256] current chunk, keys [max(0,p-2047), p]).
// SWA = false: global NoPE layers (cache = [2][stride][256] linear, keys
//              [0, p]).
template <bool SWA>
__global__ void __launch_bounds__(256, 1) attn_tc_kernel(
    const float* __restrict__ q,             // [T][32][128] f32
    const uint16_t* __restrict__ cache,      // [2][cache_stride][256] fp16
    int cache_stride,                        // 2048 for SWA ring, max_ctx linear
    const uint16_t* __restrict__ cur_kv,     // SWA only: [T][2][256] fp16
    int T, int p0, int q_skip, float* __restrict__ out)  // [T][32][128] f32
{
    const int bid = int(blockIdx.x);
    const int hkv = bid & 1;
    const int t0 = (bid >> 1) * kBq;
    const int T_ext = T + q_skip;
    if (t0 >= T_ext) return;
    const int nvalid = (T_ext - t0 < kBq) ? (T_ext - t0) : kBq;
    // M8 prefix reuse: q_skip aligns this chunk's 8-token CTA grouping to the
    // absolute 8-token grid (p0-q_skip) used by a cold prefill from position 0,
    // so online-softmax tiles and reductions are bit-identical to cold prefill
    // for every token in [p0, p0+T) even when a warm delta starts mid-grid.
    const int p_base = p0 - q_skip;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    extern __shared__ __align__(16) uint8_t smem_raw[];
    uint16_t* const qkv = reinterpret_cast<uint16_t*>(smem_raw);
    const unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(smem_raw));

    // ---- 1. Stage Q (scaled by 1/sqrt(128)) as fp16 into the SMEM region ----
    {
        constexpr float kScale = kAttnScale;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int c = tid + i * 256;   // 0..2047 chunks of 8 dims
            const int row = c >> 4;        // 0..127 (token*16 + head)
            const int ch = c & 15;         // 0..15 (8-dim chunk)
            const int lt = row >> 4;
            const int lh = row & 15;
            uint16_t* dst = qkv + row * kRowStride + ch * 8;
            const int ext_t = t0 + lt;
            const int gt = ext_t - q_skip;
            if (ext_t < T_ext && gt >= 0) {
                const int gh = hkv * 16 + lh;
                const float* src = q + (size_t(gt) * 32 + gh) * 128 + ch * 8;
                const float4 a0 = *reinterpret_cast<const float4*>(src);
                const float4 a1 = *reinterpret_cast<const float4*>(src + 4);
                uint4 h;
                h.x = pack_h2(a0.x * kScale, a0.y * kScale);
                h.y = pack_h2(a0.z * kScale, a0.w * kScale);
                h.z = pack_h2(a1.x * kScale, a1.y * kScale);
                h.w = pack_h2(a1.z * kScale, a1.w * kScale);
                *reinterpret_cast<uint4*>(dst) = h;
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
        }
    }
    __syncthreads();
    // ---- 2. Q A-fragments into registers (8 k16 steps x 4 regs) ----
    uint32_t qreg[8][4];
    {
        const int ar = (lane & 7) + ((lane >> 3) & 1) * 8;
        const int ac = (lane >> 4) & 1;
        const int qrow = warp * 16;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const unsigned addr =
                sm + unsigned((qrow + ar) * kRowStride + (2 * s + ac) * 8) * 2u;
            ldm4s(qreg[s], addr);
        }
    }
    __syncthreads();

    // ---- 3. Warp state ----
    const int t_loc = warp;
    const bool warp_active = (t_loc < nvalid) && (t0 + t_loc >= q_skip);
    const int p_w = p_base + t0 + t_loc;
    const int kstart_w = SWA ? ((p_w - (kSwaWindow - 1) > 0) ? p_w - (kSwaWindow - 1) : 0) : 0;
    const int k_begin = SWA ? (((p_base + t0) - (kSwaWindow - 1) > 0)
                                   ? (p_base + t0) - (kSwaWindow - 1)
                                   : 0)
                            : 0;
    const int k_end = p_base + t0 + nvalid;
    const int ntiles = (k_end - k_begin + kBk - 1) / kBk;

    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F;
    float l0 = 0.f, l1 = 0.f;
    float O[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        O[j][0] = 0.f;
        O[j][1] = 0.f;
        O[j][2] = 0.f;
        O[j][3] = 0.f;
    }

    const int kr = (lane & 7) + ((lane >> 4) & 1) * 8;
    const int kc = (lane >> 3) & 1;
    const int vr = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int vc = (lane >> 4) & 1;
    const int t4 = lane & 3;

    auto issue_tile = [&](int tile, int stage) {
        const int k0 = k_begin + tile * kBk;
        const unsigned sm_stage = sm + unsigned(stage) * (kStageHalves * 2u);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = tid + i * 256;   // 0..1023: K 0..511, V 512..1023
            const bool is_v = (c >= 512);
            const int cc = is_v ? (c - 512) : c;
            const int row = cc >> 4;       // key row 0..31
            const int ch = cc & 15;        // 8-half chunk within 128-dim row
            const int kpos = k0 + row;
            const bool ok = (kpos >= 0) && (kpos < k_end);
            const uint16_t* srcrow = cache;
            if (ok) {
                if (SWA) {
                    if (kpos < p0) {
                        const int slot = kpos & (kSwaWindow - 1);
                        srcrow =
                            cache + (size_t(hkv) * size_t(cache_stride) + size_t(slot)) * 256;
                    } else {
                        const int tt = kpos - p0;
                        srcrow = cur_kv + (size_t(tt) * 2 + size_t(hkv)) * 256;
                    }
                } else {
                    srcrow =
                        cache + (size_t(hkv) * size_t(cache_stride) + size_t(kpos)) * 256;
                }
            }
            const uint16_t* src = srcrow + (is_v ? 128 : 0) + ch * 8;
            const unsigned dst = sm_stage +
                                 unsigned((is_v ? kTileK : 0) + row * kRowStride + ch * 8) * 2u;
            cp16s(dst, src, ok ? 16 : 0);
        }
    };

    if (ntiles > 0) {
        issue_tile(0, 0);
        cpcommit();
    }
    for (int tile = 0; tile < ntiles; ++tile) {
        if (tile + 1 < ntiles) {
            issue_tile(tile + 1, (tile + 1) & 1);
            cpcommit();
            cpwait<1>();
        } else {
            cpwait<0>();
        }
        __syncthreads();
        const int k0 = k_begin + tile * kBk;
        const int stage = tile & 1;
        const unsigned sm_k = sm + unsigned(stage) * (kStageHalves * 2u);
        const unsigned sm_v = sm_k + unsigned(kTileK) * 2u;
        const bool tile_hit =
            warp_active && (k0 + kBk - 1 >= kstart_w) && (k0 <= p_w);
        if (tile_hit) {
            // ---- QK^T: S[4][4] (32 keys) ----
            float S[4][4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                S[j][0] = 0.f;
                S[j][1] = 0.f;
                S[j][2] = 0.f;
                S[j][3] = 0.f;
            }
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const unsigned off = unsigned(kr * kRowStride + (2 * s + kc) * 8) * 2u;
                uint32_t kb0[4], kb1[4];
                ldm4s(kb0, sm_k + off);
                ldm4s(kb1, sm_k + off + unsigned(16 * kRowStride) * 2u);
                mma32(S[0], qreg[s], kb0[0], kb0[1]);
                mma32(S[1], qreg[s], kb0[2], kb0[3]);
                mma32(S[2], qreg[s], kb1[0], kb1[1]);
                mma32(S[3], qreg[s], kb1[2], kb1[3]);
            }
            // ---- Mask + online softmax (uniform mask for both rows) ----
            float rmax0 = -CUDART_INF_F;
            float rmax1 = -CUDART_INF_F;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int ka = k0 + j * 8 + 2 * t4;
                const bool va = (ka >= kstart_w) && (ka <= p_w);
                const bool vb = (ka + 1 >= kstart_w) && (ka + 1 <= p_w);
                if (!va) {
                    S[j][0] = -CUDART_INF_F;
                    S[j][2] = -CUDART_INF_F;
                }
                if (!vb) {
                    S[j][1] = -CUDART_INF_F;
                    S[j][3] = -CUDART_INF_F;
                }
                rmax0 = fmaxf(rmax0, fmaxf(S[j][0], S[j][1]));
                rmax1 = fmaxf(rmax1, fmaxf(S[j][2], S[j][3]));
            }
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));
            const float mnew0 = fmaxf(m0, rmax0);
            const float mnew1 = fmaxf(m1, rmax1);
            const float alpha0 = (m0 == -CUDART_INF_F) ? 0.f : __expf(m0 - mnew0);
            const float alpha1 = (m1 == -CUDART_INF_F) ? 0.f : __expf(m1 - mnew1);
            m0 = mnew0;
            m1 = mnew1;
            uint32_t pa[2][4];
            float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e00 = (S[j][0] == -CUDART_INF_F) ? 0.f : __expf(S[j][0] - mnew0);
                const float e01 = (S[j][1] == -CUDART_INF_F) ? 0.f : __expf(S[j][1] - mnew0);
                const float e10 = (S[j][2] == -CUDART_INF_F) ? 0.f : __expf(S[j][2] - mnew1);
                const float e11 = (S[j][3] == -CUDART_INF_F) ? 0.f : __expf(S[j][3] - mnew1);
                sum0 += e00 + e01;
                sum1 += e10 + e11;
                pa[j >> 1][(j & 1) * 2 + 0] = pack_h2(e00, e01);
                pa[j >> 1][(j & 1) * 2 + 1] = pack_h2(e10, e11);
            }
            sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
            sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
            sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
            sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
            l0 = l0 * alpha0 + sum0;
            l1 = l1 * alpha1 + sum1;
            // Rescale running O (skip when no row updated its max; warp-uniform)
            if (__any_sync(0xffffffffu, (alpha0 != 1.f) || (alpha1 != 1.f))) {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    O[j][0] *= alpha0;
                    O[j][1] *= alpha0;
                    O[j][2] *= alpha1;
                    O[j][3] *= alpha1;
                }
            }
            // ---- PV: O += P[16x32] @ V^T ----
#pragma unroll
            for (int kp = 0; kp < 2; ++kp) {
#pragma unroll
                for (int dg = 0; dg < 8; ++dg) {
                    const unsigned addr =
                        sm_v + unsigned((16 * kp + vr) * kRowStride + 16 * dg + vc * 8) * 2u;
                    uint32_t vb[4];
                    ldm4t(vb, addr);
                    mma32(O[2 * dg], pa[kp], vb[0], vb[1]);
                    mma32(O[2 * dg + 1], pa[kp], vb[2], vb[3]);
                }
            }
        }
        __syncthreads();
    }

    // ---- 4. Epilogue: out = O / l ----
    if (warp_active) {
        const int t = t0 + t_loc - q_skip;
        const float inv0 = (l0 > 0.f) ? (1.f / l0) : 0.f;
        const float inv1 = (l1 > 0.f) ? (1.f / l1) : 0.f;
        const int g = lane >> 2;
        const int h0 = hkv * 16 + g;
        const int h1 = h0 + 8;
        float* o0p = out + (size_t(t) * 32 + size_t(h0)) * 128 + 2 * t4;
        float* o1p = out + (size_t(t) * 32 + size_t(h1)) * 128 + 2 * t4;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            *reinterpret_cast<float2*>(o0p + j * 8) =
                make_float2(O[j][0] * inv0, O[j][1] * inv0);
            *reinterpret_cast<float2*>(o1p + j * 8) =
                make_float2(O[j][2] * inv1, O[j][3] * inv1);
        }
    }
}

inline cudaError_t launch_attn_tc(bool swa, const float* q, const uint16_t* cache,
                                  int cache_stride, const uint16_t* cur_kv, int T, int p0,
                                  float* out, cudaStream_t stream, int q_skip = 0) {
    if (T <= 0) return cudaSuccess;
    const int T_ext = T + q_skip;
    const int grid = ((T_ext + kBq - 1) / kBq) * 2;
    if (swa) {
        attn_tc_kernel<true><<<grid, 256, kSmemBytes, stream>>>(q, cache, cache_stride,
                                                                cur_kv, T, p0, q_skip, out);
    } else {
        attn_tc_kernel<false><<<grid, 256, kSmemBytes, stream>>>(q, cache, cache_stride,
                                                                 nullptr, T, p0, q_skip, out);
    }
    return cudaGetLastError();
}

}  // namespace tca
}  // namespace mg
