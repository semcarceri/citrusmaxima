#pragma once
// M2B fast decode/verify attention kernels:
//  - natural TC FlashDecoding for SWA (fp16 ring) and fp16 global caches
//  - fused k8v4rot TC FlashDecoding (rotated 256-dim Q/O, compressed K/V rows
//    decoded in-CTA; no k8v4_expand during decode/verify)
//  - split-K partial combine (+ inverse FWHT for the rotated path)
// All kernels: FP16 TC mma with FP32 accumulation, log2-domain exact softmax,
// exact causal / SWA-window masks.
#include "mg/mg_config.h"
#include "mg/mg_fast_decode.cuh"
#include "mg/mg_kernels.cuh"
#include "mg/mg_tc_attn.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <math_constants.h>

namespace mg {
namespace fkv {

constexpr float kLog2e = 1.4426950408889634f;
constexpr float kLn2 = 0.6931471805599453f;
constexpr float kQScaleL2 = kAttnScale * kLog2e;
constexpr float kNibBias = 8388616.0f;   // 2^23 + 8
constexpr float kS8Bias = 8388736.0f;    // 2^23 + 128

__device__ __forceinline__ float exp2a(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ float warp_max_f(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    return v;
}
__device__ __forceinline__ float warp_sum4_f(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
}

// s8x4 -> 4 floats (signed byte values) via PRMT magic.
__device__ __forceinline__ void s8x4_to_f4(uint32_t w, float* v) {
    w ^= 0x80808080u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t bits = __byte_perm(w, 0x4B000000u, 0x7440u + j);
        v[j] = __uint_as_float(bits) - kS8Bias;
    }
}

// ---------------------------------------------------------------------------
// Rotate Q for global (NoPE) layers: q_f32 [T][32][128] -> q_rot fp16
// [T][32][256], zero-padded to the head's KV group half and scaled by
// kAttnScale*log2(e). One warp per (token, head).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) fwht_q_global_kernel(
    const float* __restrict__ q, __half* __restrict__ q_rot, int T) {
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int g = int(blockIdx.x) * 8 + warp;
    const int total = T * 32;
    if (g >= total) return;
    const int h = g & 31;
    const int grp = h >> 4;  // 0: q into dims 0..127, 1: dims 128..255
    float x[8];
    const int own_half = lane >> 4;
    if (own_half == grp) {
        const float* src = q + size_t(g) * 128 + (lane & 15) * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) x[j] = src[j] * kQScaleL2;
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) x[j] = 0.f;
    }
    cu::fwht256_warp(x, lane);
    uint4 pk;
    pk.x = tca::pack_h2(x[0], x[1]);
    pk.y = tca::pack_h2(x[2], x[3]);
    pk.z = tca::pack_h2(x[4], x[5]);
    pk.w = tca::pack_h2(x[6], x[7]);
    *reinterpret_cast<uint4*>(q_rot + size_t(g) * 256 + lane * 8) = pk;
}

inline cudaError_t launch_fwht_q_global(const float* q, __half* q_rot, int T,
                                        cudaStream_t stream) {
    if (T <= 0) return cudaSuccess;
    const int blocks = (T * 32 + 7) / 8;
    fwht_q_global_kernel<<<blocks, 256, 0, stream>>>(q, q_rot, T);
    return cudaGetLastError();
}

// ---------------------------------------------------------------------------
// M=1 natural TC FlashDecoding (SWA ring or fp16-global linear cache).
// One CTA per (split, kv head); 8 warps each own a 16-key stripe of every
// 64-key tile; CTA-level partial written to [32][S][130].
// ---------------------------------------------------------------------------
constexpr int kDecBk = 128;
constexpr int kNatStride = 136;
constexpr int kNatKByte = kDecBk * kNatStride * 2;  // 17408
constexpr int kDecNatSmem = 2 * kNatKByte;          // 34816

template <bool SWA>
__global__ void __launch_bounds__(256) attn_dec_nat_kernel(
    const float* __restrict__ q, const uint16_t* __restrict__ cache, int cache_stride,
    const int* __restrict__ pos_dev, int S, float* __restrict__ partial) {
    const int p0 = *pos_dev;
    extern __shared__ __align__(16) uint8_t smem_raw[];
    __shared__ float smeta[8][16][2];
    __shared__ float swrow[16][8];
    __shared__ float smlout[16][2];
    const int split = int(blockIdx.x);
    const int hkv = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int klo = SWA ? ((p0 - (kSwaWindow - 1) > 0) ? p0 - (kSwaWindow - 1) : 0) : 0;
    const int khi = p0 + 1;
    const int chunk = (khi - klo + S - 1) / S;
    const int ks = klo + split * chunk;
    const int ke = (ks + chunk < khi) ? ks + chunk : khi;
    uint16_t* const Ksm = reinterpret_cast<uint16_t*>(smem_raw);
    uint16_t* const Vsm = Ksm + kDecBk * kNatStride;

    // Stage Q (16 rows of this kv head) scaled by kQScaleL2.
    {
        const int row = tid >> 4;      // 0..15
        const int ch = tid & 15;       // 8-half chunk
        const float* src = q + (hkv * 16 + row) * 128 + ch * 8;
        const float4 a0 = *reinterpret_cast<const float4*>(src);
        const float4 a1 = *reinterpret_cast<const float4*>(src + 4);
        uint4 pk;
        pk.x = tca::pack_h2(a0.x * kQScaleL2, a0.y * kQScaleL2);
        pk.y = tca::pack_h2(a0.z * kQScaleL2, a0.w * kQScaleL2);
        pk.z = tca::pack_h2(a1.x * kQScaleL2, a1.y * kQScaleL2);
        pk.w = tca::pack_h2(a1.z * kQScaleL2, a1.w * kQScaleL2);
        *reinterpret_cast<uint4*>(Ksm + row * kNatStride + ch * 8) = pk;
    }
    __syncthreads();
    uint32_t qreg[8][4];
    {
        const int ar = (lane & 7) + ((lane >> 3) & 1) * 8;
        const int ac = (lane >> 4) & 1;
#pragma unroll
        for (int s = 0; s < 8; ++s)
            tca::ldm4s(qreg[s], static_cast<unsigned>(__cvta_generic_to_shared(
                                    Ksm + ar * kNatStride + (2 * s + ac) * 8)));
    }
    __syncthreads();

    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F;
    float l0 = 0.f, l1 = 0.f;
    float O[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        O[j][0] = O[j][1] = O[j][2] = O[j][3] = 0.f;
    }
    const int kr = (lane & 7) + ((lane >> 4) & 1) * 8;
    const int kc = (lane >> 3) & 1;
    const int vr = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int vc = (lane >> 4) & 1;
    const unsigned smK = static_cast<unsigned>(__cvta_generic_to_shared(Ksm));
    const unsigned smV = static_cast<unsigned>(__cvta_generic_to_shared(Vsm));

    for (int k0 = ks; k0 < ke; k0 += kDecBk) {
        // Load K/V tile (64 keys x 128 halves each).
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int c = tid + i * 256;   // 0..4095
            const bool is_v = c >= 2048;
            const int cc = is_v ? c - 2048 : c;
            const int row = cc >> 4;
            const int ch = cc & 15;
            const int kpos = k0 + row;
            const bool ok = (kpos >= ks) && (kpos < ke);
            int slot = SWA ? (kpos & (cache_stride - 1)) : kpos;
            if (!ok) slot = 0;
            const uint16_t* src = cache + (size_t(hkv) * size_t(cache_stride) + size_t(slot)) * 256 +
                                  (is_v ? 128 : 0) + ch * 8;
            const unsigned dst = __cvta_generic_to_shared(Ksm + (is_v ? kDecBk * kNatStride : 0) +
                                                          row * kNatStride + ch * 8);
            tca::cp16s(static_cast<unsigned>(dst), src, ok ? 16 : 0);
        }
        tca::cpcommit();
        tca::cpwait<0>();
        __syncthreads();

        // QK^T for this warp's 16 keys.
        float A[2][4];
#pragma unroll
        for (int j = 0; j < 2; ++j) A[j][0] = A[j][1] = A[j][2] = A[j][3] = 0.f;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            uint32_t kb[4];
            tca::ldm4s(kb, smK + unsigned(((warp * 16 + kr) * kNatStride + (2 * s + kc) * 8) * 2));
            tca::mma32(A[0], qreg[s], kb[0], kb[1]);
            tca::mma32(A[1], qreg[s], kb[2], kb[3]);
        }
        // Mask + online softmax (log2 domain).
        const int kbase = k0 + warp * 16;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int ka = kbase + nt * 8 + 2 * t4;
            const bool va = (ka >= ks) && (ka < ke);
            const bool vb = (ka + 1 >= ks) && (ka + 1 < ke);
            if (!va) {
                A[nt][0] = -CUDART_INF_F;
                A[nt][2] = -CUDART_INF_F;
            }
            if (!vb) {
                A[nt][1] = -CUDART_INF_F;
                A[nt][3] = -CUDART_INF_F;
            }
        }
        float rmax0 = -CUDART_INF_F, rmax1 = -CUDART_INF_F;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            rmax0 = fmaxf(rmax0, fmaxf(A[nt][0], A[nt][1]));
            rmax1 = fmaxf(rmax1, fmaxf(A[nt][2], A[nt][3]));
        }
        rmax0 = warp_max_f(rmax0);
        rmax1 = warp_max_f(rmax1);
        const float m0n = fmaxf(m0, rmax0);
        const float m1n = fmaxf(m1, rmax1);
        const float al0 = (m0 == -CUDART_INF_F) ? 0.f : exp2a(m0 - m0n);
        const float al1 = (m1 == -CUDART_INF_F) ? 0.f : exp2a(m1 - m1n);
        m0 = m0n;
        m1 = m1n;
        uint32_t pa[4];
        float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const float e00 = (A[nt][0] == -CUDART_INF_F) ? 0.f : exp2a(A[nt][0] - m0n);
            const float e01 = (A[nt][1] == -CUDART_INF_F) ? 0.f : exp2a(A[nt][1] - m0n);
            const float e10 = (A[nt][2] == -CUDART_INF_F) ? 0.f : exp2a(A[nt][2] - m1n);
            const float e11 = (A[nt][3] == -CUDART_INF_F) ? 0.f : exp2a(A[nt][3] - m1n);
            sum0 += e00 + e01;
            sum1 += e10 + e11;
            pa[nt * 2 + 0] = tca::pack_h2(e00, e01);
            pa[nt * 2 + 1] = tca::pack_h2(e10, e11);
        }
        sum0 = warp_sum4_f(sum0);
        sum1 = warp_sum4_f(sum1);
        l0 = l0 * al0 + sum0;
        l1 = l1 * al1 + sum1;
        if (__any_sync(0xffffffffu, (al0 != 1.f) || (al1 != 1.f))) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                O[j][0] *= al0;
                O[j][1] *= al0;
                O[j][2] *= al1;
                O[j][3] *= al1;
            }
        }
        // PV for 16 keys.
#pragma unroll
        for (int dg = 0; dg < 8; ++dg) {
            uint32_t vb[4];
            tca::ldm4t(vb, smV + unsigned(((warp * 16 + vr) * kNatStride + 16 * dg + vc * 8) * 2));
            tca::mma32(O[2 * dg], pa, vb[0], vb[1]);
            tca::mma32(O[2 * dg + 1], pa, vb[2], vb[3]);
        }
        __syncthreads();
    }

    // Warp-state -> SMEM metadata; reduce 8 warps into CTA partial.
    if (t4 == 0) {
        smeta[warp][g][0] = m0;
        smeta[warp][g][1] = l0;
        smeta[warp][g + 8][0] = m1;
        smeta[warp][g + 8][1] = l1;
    }
    float* red = reinterpret_cast<float*>(smem_raw);  // [8 warps][16 rows][64 dims]
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int jbase = half * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int jj = jbase + j;
            float* r0 = red + ((warp * 16 + g) * 64 + 8 * j + 2 * t4);
            float* r1 = red + ((warp * 16 + g + 8) * 64 + 8 * j + 2 * t4);
            *reinterpret_cast<float2*>(r0) = make_float2(O[jj][0], O[jj][1]);
            *reinterpret_cast<float2*>(r1) = make_float2(O[jj][2], O[jj][3]);
        }
        __syncthreads();
        if (half == 0) {
            if (tid < 16) {
                const int row = tid;
                float M = -CUDART_INF_F;
#pragma unroll
                for (int s = 0; s < 8; ++s) M = fmaxf(M, smeta[s][row][0]);
                float ltot = 0.f;
#pragma unroll
                for (int s = 0; s < 8; ++s) {
                    const float ws = (M == -CUDART_INF_F) ? 0.f
                                                         : exp2a(smeta[s][row][0] - M);
                    swrow[row][s] = ws;
                    ltot += smeta[s][row][1] * ws;
                }
                smlout[row][0] = (M == -CUDART_INF_F) ? -CUDART_INF_F : M * kLn2;
                smlout[row][1] = ltot;
            }
            __syncthreads();
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int idx = tid + k * 256;
            const int row = idx >> 6;
            const int d = idx & 63;
            float val = 0.f;
#pragma unroll
            for (int s = 0; s < 8; ++s) val = fmaf(swrow[row][s], red[(s * 16 + row) * 64 + d], val);
            float* pd = partial + (size_t(hkv * 16 + row) * size_t(S) + size_t(split)) * 130;
            pd[half * 64 + d] = val;
            if (half == 0 && d == 0) {
                pd[128] = smlout[row][0];
                pd[129] = smlout[row][1];
            }
        }
        __syncthreads();
    }
}

inline cudaError_t launch_attn_dec_nat(bool swa, const float* q, const uint16_t* cache,
                                       int cache_stride, const int* pos_dev, int S, float* partial,
                                       cudaStream_t stream) {
    if (S < 1) S = 1;
    if (S > 64) S = 64;
    static bool attr_set = false;
    if (!attr_set) {
        cudaError_t e1 = cudaFuncSetAttribute(
            attn_dec_nat_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kDecNatSmem);
        cudaError_t e2 = cudaFuncSetAttribute(
            attn_dec_nat_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kDecNatSmem);
        if (e1 != cudaSuccess) return e1;
        if (e2 != cudaSuccess) return e2;
        attr_set = true;
    }
    dim3 grid;
    grid.x = unsigned(S);
    grid.y = 2;
    grid.z = 1;
    if (swa)
        attn_dec_nat_kernel<true><<<grid, 256, kDecNatSmem, stream>>>(q, cache, cache_stride,
                                                                      pos_dev, S, partial);
    else
        attn_dec_nat_kernel<false><<<grid, 256, kDecNatSmem, stream>>>(q, cache, cache_stride,
                                                                       pos_dev, S, partial);
    return cudaGetLastError();
}

// ---------------------------------------------------------------------------
// Token-shared k8v4rot decode / verify attention over the 416-byte compressed
// K/V rows (rotated 256-dim, FWHT domain, log2 softmax).
//
// SMEM rows use unpadded stride 256 halfs (512 B) with a 16-byte-chunk XOR
// swizzle `phys_chunk = chunk16 ^ (row & 7)` so every ldmatrix.x4/.trans is
// bank-conflict free while keeping the Q/head-half footprint at exactly 16 KiB.
// M=1 decode: 4 warps, 32 Q heads, 32-key K_s8 / V_nib tile decoded once into
// 48 KiB SMEM (2 CTAs/SM), 16 keys per warp in 8-key prefetch batches.
// M=2..16 verify: 2 tokens x 32 heads per 128-thread CTA, 16-key K/V tile
// (48 KiB SMEM, 2 CTAs/SM), next-tile raw prefetch across the MMA/softmax.
// ---------------------------------------------------------------------------
__device__ __forceinline__ unsigned k8sw_byte(int row, int chunk16) {
    return unsigned(row * 512 + ((chunk16 ^ (row & 7)) << 4));
}

// Decode one 256-element k8v4 row slice (lane 0..31 -> 8 elements) to 8 fp16.
// Split into raw loads + decode so tiles can be prefetched (in-flight loads
// overlap other tasks' decode ALU / the MMA+softmax compute phase).
struct K8RawK { uint2 cw; uint16_t sc; };
struct K8RawV { uint32_t nw; uint16_t sc; };

__device__ __forceinline__ K8RawK k8_load_k(const uint8_t* __restrict__ row, int lane) {
    K8RawK r;
    r.sc = *reinterpret_cast<const uint16_t*>(row + 2 * (lane >> 2));
    r.cw = *reinterpret_cast<const uint2*>(row + 16 + lane * 8);
    return r;
}
__device__ __forceinline__ K8RawV k8_load_v(const uint8_t* __restrict__ row, int lane) {
    K8RawV r;
    r.sc = *reinterpret_cast<const uint16_t*>(row + 272 + 2 * (lane >> 2));
    r.nw = *reinterpret_cast<const uint32_t*>(row + 288 + lane * 4);
    return r;
}
__device__ __forceinline__ uint4 k8_dec_k(const K8RawK& r) {
    const float sc = __half2float(__ushort_as_half(r.sc));
    float f0[4], f1[4];
    s8x4_to_f4(r.cw.x, f0);
    s8x4_to_f4(r.cw.y, f1);
    f0[0] *= sc; f0[1] *= sc; f0[2] *= sc; f0[3] *= sc;
    f1[0] *= sc; f1[1] *= sc; f1[2] *= sc; f1[3] *= sc;
    uint4 pk;
    pk.x = tca::pack_h2(f0[0], f0[1]);
    pk.y = tca::pack_h2(f0[2], f0[3]);
    pk.z = tca::pack_h2(f1[0], f1[1]);
    pk.w = tca::pack_h2(f1[2], f1[3]);
    return pk;
}
__device__ __forceinline__ uint4 k8_dec_v(const K8RawV& r) {
    const float sc = __half2float(__ushort_as_half(r.sc));
    const uint32_t lo = r.nw & 0x0F0F0F0Fu;
    const uint32_t hi = (r.nw >> 4) & 0x0F0F0F0Fu;
    float f[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t b0 = __byte_perm(lo, 0x4B000000u, 0x7440u + j);
        const uint32_t b1 = __byte_perm(hi, 0x4B000000u, 0x7440u + j);
        f[2 * j] = (__uint_as_float(b0) - kNibBias) * sc;
        f[2 * j + 1] = (__uint_as_float(b1) - kNibBias) * sc;
    }
    uint4 pk;
    pk.x = tca::pack_h2(f[0], f[1]);
    pk.y = tca::pack_h2(f[2], f[3]);
    pk.z = tca::pack_h2(f[4], f[5]);
    pk.w = tca::pack_h2(f[6], f[7]);
    return pk;
}

// ---------------------------------------------------------------------------
// M=1 token-shared k8v4rot FlashDecoding: all 32 Q heads staged in 16 KiB
// SMEM; 4 warps = 2 head-halves x 2 key stripes of 16 keys over a 32-key tile
// (Q 16 KiB + K 16 KiB + V 16 KiB = 48 KiB dynamic -> 2 CTAs/SM). Each CTA
// reads/decodes each k8 row once for all 32 heads; partial [32][S][260] log2 m.
// ---------------------------------------------------------------------------
constexpr int kK8ShDecBk = 32;
constexpr int kK8ShDecSmem = 3 * 32 * 512;  // Q + K + V = 49152

__global__ void __launch_bounds__(128) attn_dec_k8v4_shared_kernel(
    const __half* __restrict__ q_rot, const uint8_t* __restrict__ k8,
    const int* __restrict__ pos_dev, int S, float* __restrict__ partial) {
    const int p0 = *pos_dev;
    extern __shared__ __align__(16) uint8_t smem_raw[];
    uint8_t* const Qsm = smem_raw;
    uint8_t* const Ksm = smem_raw + 32 * 512;
    uint8_t* const Vsm = smem_raw + 2 * 32 * 512;
    const unsigned smQ = static_cast<unsigned>(__cvta_generic_to_shared(Qsm));
    const unsigned smK = static_cast<unsigned>(__cvta_generic_to_shared(Ksm));
    const unsigned smV = static_cast<unsigned>(__cvta_generic_to_shared(Vsm));
    const int split = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int hh = warp & 1;       // head half (rows 0..15 or 16..31)
    const int stripe = warp >> 1;  // 0..1 (16-key stripe)
    const int t4 = lane & 3;
    const int g = lane >> 2;
    const int khi = p0 + 1;
    const int chunk = (khi + S - 1) / S;
    const int ks = split * chunk;
    const int ke = (ks + chunk < khi) ? (ks + chunk) : khi;

    // Stage all 32 Q heads: 32 rows x 32 chunks of 16 B.
    for (int idx = tid; idx < 32 * 32; idx += 128) {
        const int row = idx >> 5;
        const int ch = idx & 31;
        const uint4 v = *reinterpret_cast<const uint4*>(q_rot + row * 256 + ch * 8);
        *reinterpret_cast<uint4*>(Qsm + k8sw_byte(row, ch)) = v;
    }
    __syncthreads();

    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F;
    float l0 = 0.f, l1 = 0.f;
    float O[32][4];
#pragma unroll
    for (int j = 0; j < 32; ++j) O[j][0] = O[j][1] = O[j][2] = O[j][3] = 0.f;
    const int ar = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ac = (lane >> 4) & 1;
    const int kr = (lane & 7) + ((lane >> 4) & 1) * 8;
    const int kc = (lane >> 3) & 1;
    const int vr = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int vc = (lane >> 4) & 1;
    const unsigned q_row_off = unsigned((hh * 16 + ar) * 512);
    const int q_xor = ar & 7;
    const int k_xor = kr & 7;
    const int v_xor = vr & 7;
    const int k_row_off = (stripe * 16 + kr) * 512;
    const int v_row_off = (stripe * 16 + vr) * 512;

    for (int k0 = ks; k0 < ke; k0 += kK8ShDecBk) {
        // Warp-uniform K/V type; each warp decodes 16 keys (stride 2) in two
        // 8-key prefetch batches so global load latency overlaps decode ALU.
        const int kb = warp >> 1;  // 0 or 1
        if ((warp & 1) == 0) {
#pragma unroll
            for (int i0 = 0; i0 < 16; i0 += 8) {
                K8RawK raw[8];
                bool okv[8];
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const int key_local = kb + 2 * (i0 + u);
                    const int kpos = k0 + key_local;
                    okv[u] = (kpos >= ks) && (kpos < ke);
                    if (okv[u]) raw[u] = k8_load_k(k8 + size_t(kpos) * 416, lane);
                }
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const int key_local = kb + 2 * (i0 + u);
                    uint4 pk = make_uint4(0, 0, 0, 0);
                    if (okv[u]) pk = k8_dec_k(raw[u]);
                    *reinterpret_cast<uint4*>(Ksm + k8sw_byte(key_local, lane)) = pk;
                }
            }
        } else {
#pragma unroll
            for (int i0 = 0; i0 < 16; i0 += 8) {
                K8RawV raw[8];
                bool okv[8];
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const int key_local = kb + 2 * (i0 + u);
                    const int kpos = k0 + key_local;
                    okv[u] = (kpos >= ks) && (kpos < ke);
                    if (okv[u]) raw[u] = k8_load_v(k8 + size_t(kpos) * 416, lane);
                }
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const int key_local = kb + 2 * (i0 + u);
                    uint4 pk = make_uint4(0, 0, 0, 0);
                    if (okv[u]) pk = k8_dec_v(raw[u]);
                    *reinterpret_cast<uint4*>(Vsm + k8sw_byte(key_local, lane)) = pk;
                }
            }
        }
        __syncthreads();

        float A[2][4];
#pragma unroll
        for (int j = 0; j < 2; ++j) A[j][0] = A[j][1] = A[j][2] = A[j][3] = 0.f;
#pragma unroll
        for (int s = 0; s < 16; ++s) {
            uint32_t qf[4], kb[4];
            const int qch = ((2 * s + ac) ^ q_xor);
            tca::ldm4s(qf, smQ + q_row_off + unsigned(qch << 4));
            const int kch = ((2 * s + kc) ^ k_xor);
            tca::ldm4s(kb, smK + unsigned(k_row_off + (kch << 4)));
            tca::mma32(A[0], qf, kb[0], kb[1]);
            tca::mma32(A[1], qf, kb[2], kb[3]);
        }
        const int kbase = k0 + stripe * 16;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int ka = kbase + nt * 8 + 2 * t4;
            const bool va = (ka >= ks) && (ka < ke) && (ka <= p0);
            const bool vb = (ka + 1 >= ks) && (ka + 1 < ke) && (ka + 1 <= p0);
            if (!va) {
                A[nt][0] = -CUDART_INF_F;
                A[nt][2] = -CUDART_INF_F;
            }
            if (!vb) {
                A[nt][1] = -CUDART_INF_F;
                A[nt][3] = -CUDART_INF_F;
            }
        }
        float rmax0 = -CUDART_INF_F, rmax1 = -CUDART_INF_F;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            rmax0 = fmaxf(rmax0, fmaxf(A[nt][0], A[nt][1]));
            rmax1 = fmaxf(rmax1, fmaxf(A[nt][2], A[nt][3]));
        }
        rmax0 = warp_max_f(rmax0);
        rmax1 = warp_max_f(rmax1);
        const float m0n = fmaxf(m0, rmax0);
        const float m1n = fmaxf(m1, rmax1);
        const float al0 = (m0 == -CUDART_INF_F) ? 0.f : exp2a(m0 - m0n);
        const float al1 = (m1 == -CUDART_INF_F) ? 0.f : exp2a(m1 - m1n);
        m0 = m0n;
        m1 = m1n;
        uint32_t pa[4];
        float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const float e00 = (A[nt][0] == -CUDART_INF_F) ? 0.f : exp2a(A[nt][0] - m0n);
            const float e01 = (A[nt][1] == -CUDART_INF_F) ? 0.f : exp2a(A[nt][1] - m0n);
            const float e10 = (A[nt][2] == -CUDART_INF_F) ? 0.f : exp2a(A[nt][2] - m1n);
            const float e11 = (A[nt][3] == -CUDART_INF_F) ? 0.f : exp2a(A[nt][3] - m1n);
            sum0 += e00 + e01;
            sum1 += e10 + e11;
            pa[nt * 2 + 0] = tca::pack_h2(e00, e01);
            pa[nt * 2 + 1] = tca::pack_h2(e10, e11);
        }
        sum0 = warp_sum4_f(sum0);
        sum1 = warp_sum4_f(sum1);
        l0 = l0 * al0 + sum0;
        l1 = l1 * al1 + sum1;
        if (__any_sync(0xffffffffu, (al0 != 1.f) || (al1 != 1.f))) {
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                O[j][0] *= al0;
                O[j][1] *= al0;
                O[j][2] *= al1;
                O[j][3] *= al1;
            }
        }
#pragma unroll
        for (int dg = 0; dg < 16; ++dg) {
            uint32_t vb[4];
            const int vch = ((dg << 1) | vc) ^ v_xor;
            tca::ldm4t(vb, smV + unsigned(v_row_off + (vch << 4)));
            tca::mma32(O[2 * dg], pa, vb[0], vb[1]);
            tca::mma32(O[2 * dg + 1], pa, vb[2], vb[3]);
        }
        __syncthreads();
    }

    // Stripes -> SMEM reduction buffers (reuse the dead K/V/Q region).
    __syncthreads();
    float* red = reinterpret_cast<float*>(smem_raw);  // [2 stripes][16 rows][256]
    float* meta = red + 8192;                         // [2 hh][2 stripes][16 rows][2]
    auto metap = [&](int h_, int st_, int row_) -> float* {
        return meta + (((h_ * 2 + st_) * 16 + row_) * 2);
    };
    if (t4 == 0) {
        float* a0 = metap(hh, stripe, g);
        a0[0] = m0;
        a0[1] = l0;
        float* a1 = metap(hh, stripe, g + 8);
        a1[0] = m1;
        a1[1] = l1;
    }
    __syncthreads();
    for (int hh_t = 0; hh_t < 2; ++hh_t) {
        if (hh == hh_t) {
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                *reinterpret_cast<float2*>(red + (stripe * 16 + g) * 256 + 8 * j + 2 * t4) =
                    make_float2(O[j][0], O[j][1]);
                *reinterpret_cast<float2*>(red + (stripe * 16 + g + 8) * 256 + 8 * j +
                                           2 * t4) = make_float2(O[j][2], O[j][3]);
            }
        }
        __syncthreads();
        for (int k = 0; k < 32; ++k) {
            const int idx = tid + k * 128;
            const int row = idx >> 8;
            const int d = idx & 255;
            const float m_0 = metap(hh_t, 0, row)[0];
            const float m_1 = metap(hh_t, 1, row)[0];
            const float M = fmaxf(m_0, m_1);
            float val = 0.f, ltot = 0.f;
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const float ms = metap(hh_t, s, row)[0];
                const float ws =
                    (ms == -CUDART_INF_F || M == -CUDART_INF_F) ? 0.f : exp2a(ms - M);
                val = fmaf(ws, red[(s * 16 + row) * 256 + d], val);
                ltot += metap(hh_t, s, row)[1] * ws;
            }
            float* pd = partial + (size_t(hh_t * 16 + row) * size_t(S) + size_t(split)) * 260;
            pd[d] = val;
            if (d == 0) {
                pd[256] = (M == -CUDART_INF_F) ? -CUDART_INF_F : M;
                pd[257] = ltot;
            }
        }
        __syncthreads();
    }
}

inline cudaError_t launch_attn_dec_k8v4(const __half* q_rot, const uint8_t* k8,
                                        const int* pos_dev, int S, float* partial,
                                        cudaStream_t stream) {
    if (S < 1) S = 1;
    if (S > 96) S = 96;
    static bool attr_set = false;
    if (!attr_set) {
        cudaError_t e = cudaFuncSetAttribute(attn_dec_k8v4_shared_kernel,
                                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             kK8ShDecSmem);
        if (e != cudaSuccess) return e;
        attr_set = true;
    }
    attn_dec_k8v4_shared_kernel<<<S, 128, kK8ShDecSmem, stream>>>(q_rot, k8, pos_dev, S,
                                                                    partial);
    return cudaGetLastError();
}

// Combine k8v4 partials ([32][S][258], log2 m) + inverse FWHT -> natural
// attn_out [T][32][128] (one warp per (token, head)).
__global__ void __launch_bounds__(256) attn_combine_fwht_kernel(
    const float* __restrict__ partial, int S, int T, float* __restrict__ out) {
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int t = int(blockIdx.y);
    if (t >= T) return;
    const int h = int(blockIdx.x) * 8 + warp;
    if (h >= 32) return;
    float acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.f;
    float M = -CUDART_INF_F;
    for (int s = 0; s < S; ++s) {
        const float* pd = partial + (size_t(t * 32 + h) * size_t(S) + size_t(s)) * 260;
        M = fmaxf(M, pd[256]);
    }
    float ltot = 0.f;
    for (int s = 0; s < S; ++s) {
        const float* pd = partial + (size_t(t * 32 + h) * size_t(S) + size_t(s)) * 260;
        const float ms = pd[256];
        const float ws = (ms == -CUDART_INF_F || M == -CUDART_INF_F) ? 0.f : exp2a(ms - M);
        ltot += pd[257] * ws;
        const float4 a0 = *reinterpret_cast<const float4*>(pd + lane * 8);
        const float4 a1 = *reinterpret_cast<const float4*>(pd + lane * 8 + 4);
        acc[0] = fmaf(ws, a0.x, acc[0]);
        acc[1] = fmaf(ws, a0.y, acc[1]);
        acc[2] = fmaf(ws, a0.z, acc[2]);
        acc[3] = fmaf(ws, a0.w, acc[3]);
        acc[4] = fmaf(ws, a1.x, acc[4]);
        acc[5] = fmaf(ws, a1.y, acc[5]);
        acc[6] = fmaf(ws, a1.z, acc[6]);
        acc[7] = fmaf(ws, a1.w, acc[7]);
    }
    const float inv = (ltot > 0.f) ? (1.f / ltot) : 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] *= inv;
    cu::fwht256_warp(acc, lane);
    const int grp = h >> 4;
    if ((lane >> 4) == grp) {
        float* dst = out + (size_t(t) * 32 + size_t(h)) * 128 + (lane & 15) * 8;
        *reinterpret_cast<float4*>(dst) = make_float4(acc[0], acc[1], acc[2], acc[3]);
        *reinterpret_cast<float4*>(dst + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
    }
}

inline cudaError_t launch_combine_fwht(const float* partial, int S, int T, float* out,
                                       cudaStream_t stream) {
    if (T <= 0) return cudaSuccess;
    dim3 grid;
    grid.x = 4;
    grid.y = unsigned(T);
    grid.z = 1;
    attn_combine_fwht_kernel<<<grid, 256, 0, stream>>>(partial, S, T, out);
    return cudaGetLastError();
}

// Natural split-K combine for T tokens ([T][32][S][130], m stored in natural
// log units) -> attn_out [T][32][128].
__global__ void __launch_bounds__(128) attn_combine_t_kernel(
    const float* __restrict__ partial, int S, float* __restrict__ out) {
    const int h = int(blockIdx.x);
    const int t = int(blockIdx.y);
    const int d = int(threadIdx.x);
    const float* base = partial + (size_t(t * 32 + h) * size_t(S)) * 130;
    float gmax = -CUDART_INF_F;
    for (int s = 0; s < S; ++s) {
        const float* pd = base + size_t(s) * 130;
        if (pd[129] > 0.f) gmax = fmaxf(gmax, pd[128]);
    }
    float suml = 0.f, sumacc = 0.f;
    for (int s = 0; s < S; ++s) {
        const float* pd = base + size_t(s) * 130;
        if (pd[129] > 0.f) {
            const float e = expf(pd[128] - gmax);
            suml += pd[129] * e;
            sumacc += pd[d] * e;
        }
    }
    out[(size_t(t) * 32 + size_t(h)) * 128 + d] = (suml > 0.f) ? (sumacc / suml) : 0.f;
}

inline cudaError_t launch_combine_t(const float* partial, int S, int T, float* out,
                                    cudaStream_t stream) {
    if (T <= 0) return cudaSuccess;
    dim3 grid;
    grid.x = 32;
    grid.y = unsigned(T);
    grid.z = 1;
    attn_combine_t_kernel<<<grid, 128, 0, stream>>>(partial, S, out);
    return cudaGetLastError();
}

// ---------------------------------------------------------------------------
// Verify (T tokens, causal batch) attention kernels.
// ---------------------------------------------------------------------------
// Natural (SWA / fp16-global): one CTA per (split, token-block of 8, kv head);
// 8 warps own 8 tokens (16 rows each), Bk=32 double-buffered cp.async tiles;
// partial written to [T][32][S][130] (m natural-log).
constexpr int kVerBk = 32;
constexpr int kVerNatStageHalf = 2 * kVerBk * kNatStride;  // K+V
constexpr int kVerNatSmem = 2 * kVerNatStageHalf * 2;      // 34816 B

template <bool SWA>
__global__ void __launch_bounds__(256) attn_ver_nat_kernel(
    const float* __restrict__ q, const uint16_t* __restrict__ cache, int cache_stride, int T,
    const int* __restrict__ pos_dev, const uint16_t* __restrict__ cur_kv, int S,
    float* __restrict__ partial) {
    const int p0 = *pos_dev;
    extern __shared__ __align__(16) uint8_t smem_raw[];
    const int split = int(blockIdx.x);
    const int t0 = int(blockIdx.y) * 8;
    const int hkv = int(blockIdx.z);
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    if (t0 >= T) return;
    const int nvalid = (T - t0 < 8) ? (T - t0) : 8;
    const int p_max = p0 + T - 1;
    const int klo = SWA ? ((p0 - (kSwaWindow - 1) > 0) ? p0 - (kSwaWindow - 1) : 0) : 0;
    const int khi = p_max + 1;
    const int chunk = (khi - klo + S - 1) / S;
    const int ks = klo + split * chunk;
    const int ke = (ks + chunk < khi) ? ks + chunk : khi;
    uint16_t* const sm = reinterpret_cast<uint16_t*>(smem_raw);
    const unsigned sm_base = static_cast<unsigned>(__cvta_generic_to_shared(smem_raw));

    // Stage Q: 8 tokens x 16 heads = 128 rows, stride 136.
    for (int i = 0; i < 8; ++i) {
        const int c = tid + i * 256;
        const int row = c >> 4;
        const int ch = c & 15;
        const int lt = row >> 4;
        const int lh = row & 15;
        uint4 pk = make_uint4(0, 0, 0, 0);
        if (lt < nvalid) {
            const float* src = q + (size_t(t0 + lt) * 32 + hkv * 16 + lh) * 128 + ch * 8;
            const float4 a0 = *reinterpret_cast<const float4*>(src);
            const float4 a1 = *reinterpret_cast<const float4*>(src + 4);
            pk.x = tca::pack_h2(a0.x * kQScaleL2, a0.y * kQScaleL2);
            pk.y = tca::pack_h2(a0.z * kQScaleL2, a0.w * kQScaleL2);
            pk.z = tca::pack_h2(a1.x * kQScaleL2, a1.y * kQScaleL2);
            pk.w = tca::pack_h2(a1.z * kQScaleL2, a1.w * kQScaleL2);
        }
        *reinterpret_cast<uint4*>(sm + row * kNatStride + ch * 8) = pk;
    }
    __syncthreads();
    uint32_t qreg[8][4];
    {
        const int ar = (lane & 7) + ((lane >> 3) & 1) * 8;
        const int ac = (lane >> 4) & 1;
        const int qrow = warp * 16;
#pragma unroll
        for (int s = 0; s < 8; ++s)
            tca::ldm4s(qreg[s], sm_base + unsigned(((qrow + ar) * kNatStride + (2 * s + ac) * 8) * 2));
    }
    __syncthreads();
    const int t_loc = warp;
    const bool warp_active = t_loc < nvalid;
    const int p_w = p0 + t0 + t_loc;
    const int kstart_w = SWA ? ((p_w - (kSwaWindow - 1) > 0) ? p_w - (kSwaWindow - 1) : 0) : 0;

    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F;
    float l0 = 0.f, l1 = 0.f;
    float O[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) O[j][0] = O[j][1] = O[j][2] = O[j][3] = 0.f;
    const int kr = (lane & 7) + ((lane >> 4) & 1) * 8;
    const int kc = (lane >> 3) & 1;
    const int vr = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int vc = (lane >> 4) & 1;
    const int stage_halves = kVerNatStageHalf;

    auto issue_tile = [&](int k0, int stage) {
        const unsigned sb = sm_base + unsigned(stage) * unsigned(stage_halves * 2);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = tid + i * 256;  // 0..1023
            const bool is_v = c >= 512;
            const int cc = is_v ? c - 512 : c;
            const int row = cc >> 4;
            const int ch = cc & 15;
            const int kpos = k0 + row;
            const bool ok = (kpos >= ks) && (kpos < ke);
            const uint16_t* srcbase = cache;
            if (ok) {
                if (SWA) {
                    // Verify attends BEFORE appending the batch to the 2048-slot
                    // SWA ring: old keys [p0-2047, p0) live in the ring, new keys
                    // [p0, p0+T) live in cur_kv (identical key data to M=1 decode).
                    if (kpos < p0) {
                        const int slot = kpos & (cache_stride - 1);
                        srcbase = cache + (size_t(hkv) * size_t(cache_stride) + size_t(slot)) * 256;
                    } else {
                        const int tt = kpos - p0;
                        srcbase = cur_kv + (size_t(tt) * 2 + size_t(hkv)) * 256;
                    }
                } else {
                    srcbase = cache + (size_t(hkv) * size_t(cache_stride) + size_t(kpos)) * 256;
                }
            }
            const uint16_t* src = srcbase + (is_v ? 128 : 0) + ch * 8;
            const unsigned dst = sb + unsigned(((is_v ? kVerBk * kNatStride : 0) + row * kNatStride + ch * 8) * 2);
            tca::cp16s(dst, src, ok ? 16 : 0);
        }
    };
    const int ntiles = (ke > ks) ? (ke - ks + kVerBk - 1) / kVerBk : 0;
    if (ntiles > 0) {
        issue_tile(ks, 0);
        tca::cpcommit();
    }
    for (int tile = 0; tile < ntiles; ++tile) {
        if (tile + 1 < ntiles) {
            issue_tile(ks + (tile + 1) * kVerBk, (tile + 1) & 1);
            tca::cpcommit();
            tca::cpwait<1>();
        } else {
            tca::cpwait<0>();
        }
        __syncthreads();
        const int k0 = ks + tile * kVerBk;
        const int stage = tile & 1;
        const unsigned sb = sm_base + unsigned(stage) * unsigned(stage_halves * 2);
        const unsigned smk = sb;
        const unsigned smv = sb + unsigned(kVerBk * kNatStride * 2);
        // warp_key_base: warp owns token (not keys!) in verify natural.
        // Each warp processes all 32 keys in the tile for its token (16 rows).
        if (warp_active) {
            // QK: S[4][4] (32 keys).
            float A[4][4];
#pragma unroll
            for (int j = 0; j < 4; ++j) A[j][0] = A[j][1] = A[j][2] = A[j][3] = 0.f;
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                uint32_t kb0[4], kb1[4];
                const unsigned off = unsigned((kr * kNatStride + (2 * s + kc) * 8) * 2);
                tca::ldm4s(kb0, smk + off);
                tca::ldm4s(kb1, smk + off + unsigned(16 * kNatStride * 2));
                tca::mma32(A[0], qreg[s], kb0[0], kb0[1]);
                tca::mma32(A[1], qreg[s], kb0[2], kb0[3]);
                tca::mma32(A[2], qreg[s], kb1[0], kb1[1]);
                tca::mma32(A[3], qreg[s], kb1[2], kb1[3]);
            }
            // Mask (per token causal + SWA + split range).
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int ka = k0 + j * 8 + 2 * t4;
                const bool va = (ka >= ks) && (ka < ke) && (ka >= kstart_w) && (ka <= p_w);
                const bool vb = (ka + 1 >= ks) && (ka + 1 < ke) && (ka + 1 >= kstart_w) &&
                                (ka + 1 <= p_w);
                if (!va) {
                    A[j][0] = -CUDART_INF_F;
                    A[j][2] = -CUDART_INF_F;
                }
                if (!vb) {
                    A[j][1] = -CUDART_INF_F;
                    A[j][3] = -CUDART_INF_F;
                }
            }
            float rmax0 = -CUDART_INF_F, rmax1 = -CUDART_INF_F;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                rmax0 = fmaxf(rmax0, fmaxf(A[j][0], A[j][1]));
                rmax1 = fmaxf(rmax1, fmaxf(A[j][2], A[j][3]));
            }
            rmax0 = warp_max_f(rmax0);
            rmax1 = warp_max_f(rmax1);
            const float m0n = fmaxf(m0, rmax0);
            const float m1n = fmaxf(m1, rmax1);
            const float al0 = (m0 == -CUDART_INF_F) ? 0.f : exp2a(m0 - m0n);
            const float al1 = (m1 == -CUDART_INF_F) ? 0.f : exp2a(m1 - m1n);
            m0 = m0n;
            m1 = m1n;
            uint32_t pa[2][4];
            float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e00 = (A[j][0] == -CUDART_INF_F) ? 0.f : exp2a(A[j][0] - m0n);
                const float e01 = (A[j][1] == -CUDART_INF_F) ? 0.f : exp2a(A[j][1] - m0n);
                const float e10 = (A[j][2] == -CUDART_INF_F) ? 0.f : exp2a(A[j][2] - m1n);
                const float e11 = (A[j][3] == -CUDART_INF_F) ? 0.f : exp2a(A[j][3] - m1n);
                sum0 += e00 + e01;
                sum1 += e10 + e11;
                pa[j >> 1][(j & 1) * 2 + 0] = tca::pack_h2(e00, e01);
                pa[j >> 1][(j & 1) * 2 + 1] = tca::pack_h2(e10, e11);
            }
            sum0 = warp_sum4_f(sum0);
            sum1 = warp_sum4_f(sum1);
            l0 = l0 * al0 + sum0;
            l1 = l1 * al1 + sum1;
            if (__any_sync(0xffffffffu, (al0 != 1.f) || (al1 != 1.f))) {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    O[j][0] *= al0;
                    O[j][1] *= al0;
                    O[j][2] *= al1;
                    O[j][3] *= al1;
                }
            }
#pragma unroll
            for (int kp = 0; kp < 2; ++kp) {
#pragma unroll
                for (int dg = 0; dg < 8; ++dg) {
                    uint32_t vb[4];
                    tca::ldm4t(vb, smv + unsigned(((16 * kp + vr) * kNatStride + 16 * dg + vc * 8) * 2));
                    tca::mma32(O[2 * dg], pa[kp], vb[0], vb[1]);
                    tca::mma32(O[2 * dg + 1], pa[kp], vb[2], vb[3]);
                }
            }
        }
        __syncthreads();
    }
    // Write warp partial for token t0+warp.
    if (warp_active) {
        const int t = t0 + warp;
        const int h0 = hkv * 16 + g;
        const int h1 = h0 + 8;
        float* p0p = partial + (size_t(t * 32 + h0) * size_t(S) + size_t(split)) * 130;
        float* p1p = partial + (size_t(t * 32 + h1) * size_t(S) + size_t(split)) * 130;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            *reinterpret_cast<float2*>(p0p + j * 8 + 2 * t4) = make_float2(O[j][0], O[j][1]);
            *reinterpret_cast<float2*>(p1p + j * 8 + 2 * t4) = make_float2(O[j][2], O[j][3]);
        }
    }
    if (warp_active && t4 == 0) {
        const int t = t0 + warp;
        const int h0 = hkv * 16 + g;
        const int h1 = h0 + 8;
        float* p0p = partial + (size_t(t * 32 + h0) * size_t(S) + size_t(split)) * 130;
        float* p1p = partial + (size_t(t * 32 + h1) * size_t(S) + size_t(split)) * 130;
        // Stored from the lane whose row == g; m values must be the row's m:
        // row g values live in lanes with same g (t4 0..3) — all equal.
        p0p[128] = (m0 == -CUDART_INF_F) ? -CUDART_INF_F : m0 * kLn2;
        p0p[129] = l0;
        p1p[128] = (m1 == -CUDART_INF_F) ? -CUDART_INF_F : m1 * kLn2;
        p1p[129] = l1;
    }
}

inline cudaError_t launch_attn_ver_nat(bool swa, const float* q, const uint16_t* cache,
                                       int cache_stride, int T, const int* pos_dev,
                                       const uint16_t* cur_kv, int S, float* partial,
                                       cudaStream_t stream) {
    if (T <= 0) return cudaSuccess;
    if (S < 1) S = 1;
    if (S > 16) S = 16;
    dim3 grid;
    grid.x = unsigned(S);
    grid.y = unsigned((T + 7) / 8);
    grid.z = 2;
    if (swa)
        attn_ver_nat_kernel<true><<<grid, 256, kVerNatSmem, stream>>>(
            q, cache, cache_stride, T, pos_dev, cur_kv, S, partial);
    else
        attn_ver_nat_kernel<false><<<grid, 256, kVerNatSmem, stream>>>(
            q, cache, cache_stride, T, pos_dev, nullptr, S, partial);
    return cudaGetLastError();
}



// ---------------------------------------------------------------------------
// M=2..16 token-shared k8v4rot verify attention (2 CTAs/SM):
// grid (S, ceil(T/2)) CTAs x 128 threads (4 warps = 2 tokens x 2 head-halves);
// each CTA stages 2 tokens x 32 heads of Q in 32 KiB and decodes each 16-key
// K_s8 / V_nib tile ONCE into 16 KiB SMEM (48 KiB total -> 2 CTAs/SM on the
// 100 KiB/SM sm_86 budget, ~230 regs/thread), reusing it across all 64
// (token, head) query rows. K/V decode is prefetched in 4-key batches to hide
// global load latency; two resident CTAs overlap one CTA's decode/barrier with
// the other's MMA. Partial [T][32][S][260].
// ---------------------------------------------------------------------------
constexpr int kK8ShVerBk = 16;
constexpr int kK8ShVerSmem = 2 * 32 * 512 + 2 * kK8ShVerBk * 512;  // Q 32 KiB + K/V 16 KiB

__global__ void __launch_bounds__(128) attn_ver_k8v4_shared_kernel(
    const __half* __restrict__ q_rot, const uint8_t* __restrict__ k8, int T,
    const int* __restrict__ pos_dev, int S, float* __restrict__ partial) {
    const int p0 = *pos_dev;
    extern __shared__ __align__(16) uint8_t smem_raw[];
    uint8_t* const Qsm = smem_raw;
    uint8_t* const Ksm = smem_raw + 2 * 32 * 512;
    uint8_t* const Vsm = Ksm + kK8ShVerBk * 512;
    const unsigned smQ = static_cast<unsigned>(__cvta_generic_to_shared(Qsm));
    const unsigned smK = static_cast<unsigned>(__cvta_generic_to_shared(Ksm));
    const unsigned smV = static_cast<unsigned>(__cvta_generic_to_shared(Vsm));
    const int split = int(blockIdx.x);
    const int t0 = int(blockIdx.y) * 2;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int tloc = warp >> 1;  // 0..1
    const int hh = warp & 1;     // head half
    const int g = lane >> 2;
    const int t4 = lane & 3;
    if (t0 >= T) return;
    const int nvalid = (T - t0 < 2) ? (T - t0) : 2;
    const int p_max = p0 + T - 1;
    const int khi = p_max + 1;
    const int chunk = (khi + S - 1) / S;
    const int ks = split * chunk;
    const int ke = (ks + chunk < khi) ? (ks + chunk) : khi;

    // Stage Q: 64 rows (2 tokens x 32 heads) x 32 chunks of 16 B.
    for (int idx = tid; idx < 64 * 32; idx += 128) {
        const int row = idx >> 5;
        const int ch = idx & 31;
        const int tl = row >> 5;
        const int hl = row & 31;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (tl < nvalid) {
            v = *reinterpret_cast<const uint4*>(q_rot +
                                                (size_t(t0 + tl) * 32 + hl) * 256 + ch * 8);
        }
        *reinterpret_cast<uint4*>(Qsm + k8sw_byte(row, ch)) = v;
    }
    __syncthreads();

    const int p_w = p0 + t0 + tloc;
    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F;
    float l0 = 0.f, l1 = 0.f;
    float O[32][4];
#pragma unroll
    for (int j = 0; j < 32; ++j) O[j][0] = O[j][1] = O[j][2] = O[j][3] = 0.f;
    const int ar = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ac = (lane >> 4) & 1;
    const int kr = (lane & 7) + ((lane >> 4) & 1) * 8;
    const int kc = (lane >> 3) & 1;
    const int vr = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int vc = (lane >> 4) & 1;
    const unsigned q_row_off = unsigned((tloc * 32 + hh * 16 + ar) * 512);
    const int q_xor = ar & 7;
    const int k_xor = kr & 7;
    const int v_xor = vr & 7;
    const int k_row_off = kr * 512;
    const int v_row_off = vr * 512;

    // Prefetch raw K/V rows (8 keys per warp of one K/V type) for the next
    // tile before the compute phase so global load latency and DRAM streaming
    // overlap the MMA/softmax below (decode is otherwise perfectly additive).
    const int kb = warp >> 1;
    const bool is_k = (warp & 1) == 0;
    K8RawK rk[8];
    K8RawV rv[8];
    auto load_tile_raw = [&](int kt) {
        if (is_k) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int kpos = kt + kb + 2 * i;
                if ((kpos >= ks) && (kpos < ke))
                    rk[i] = k8_load_k(k8 + size_t(kpos) * 416, lane);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int kpos = kt + kb + 2 * i;
                if ((kpos >= ks) && (kpos < ke))
                    rv[i] = k8_load_v(k8 + size_t(kpos) * 416, lane);
            }
        }
    };
    if (ks < ke) load_tile_raw(ks);

    for (int k0 = ks; k0 < ke; k0 += kK8ShVerBk) {
        // Decode this tile's already-prefetched raw rows into Ksm/Vsm.
        if (is_k) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int key_local = kb + 2 * i;
                const int kpos = k0 + key_local;
                uint4 pk = make_uint4(0, 0, 0, 0);
                if ((kpos >= ks) && (kpos < ke)) pk = k8_dec_k(rk[i]);
                *reinterpret_cast<uint4*>(Ksm + k8sw_byte(key_local, lane)) = pk;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int key_local = kb + 2 * i;
                const int kpos = k0 + key_local;
                uint4 pk = make_uint4(0, 0, 0, 0);
                if ((kpos >= ks) && (kpos < ke)) pk = k8_dec_v(rv[i]);
                *reinterpret_cast<uint4*>(Vsm + k8sw_byte(key_local, lane)) = pk;
            }
        }
        __syncthreads();
        if (k0 + kK8ShVerBk < ke) load_tile_raw(k0 + kK8ShVerBk);
        if (tloc < nvalid) {
            float A[2][4];
#pragma unroll
            for (int j = 0; j < 2; ++j) A[j][0] = A[j][1] = A[j][2] = A[j][3] = 0.f;
#pragma unroll
            for (int s = 0; s < 16; ++s) {
                uint32_t qf[4], kb[4];
                const int qch = ((2 * s + ac) ^ q_xor);
                tca::ldm4s(qf, smQ + q_row_off + unsigned(qch << 4));
                const int kch = ((2 * s + kc) ^ k_xor);
                tca::ldm4s(kb, smK + unsigned(k_row_off + (kch << 4)));
                tca::mma32(A[0], qf, kb[0], kb[1]);
                tca::mma32(A[1], qf, kb[2], kb[3]);
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int ka = k0 + j * 8 + 2 * t4;
                const bool va = (ka >= ks) && (ka < ke) && (ka <= p_w);
                const bool vb = (ka + 1 >= ks) && (ka + 1 < ke) && (ka + 1 <= p_w);
                if (!va) {
                    A[j][0] = -CUDART_INF_F;
                    A[j][2] = -CUDART_INF_F;
                }
                if (!vb) {
                    A[j][1] = -CUDART_INF_F;
                    A[j][3] = -CUDART_INF_F;
                }
            }
            float rmax0 = -CUDART_INF_F, rmax1 = -CUDART_INF_F;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                rmax0 = fmaxf(rmax0, fmaxf(A[j][0], A[j][1]));
                rmax1 = fmaxf(rmax1, fmaxf(A[j][2], A[j][3]));
            }
            rmax0 = warp_max_f(rmax0);
            rmax1 = warp_max_f(rmax1);
            const float m0n = fmaxf(m0, rmax0);
            const float m1n = fmaxf(m1, rmax1);
            const float al0 = (m0 == -CUDART_INF_F) ? 0.f : exp2a(m0 - m0n);
            const float al1 = (m1 == -CUDART_INF_F) ? 0.f : exp2a(m1 - m1n);
            m0 = m0n;
            m1 = m1n;
            uint32_t pa[4];
            float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float e00 = (A[j][0] == -CUDART_INF_F) ? 0.f : exp2a(A[j][0] - m0n);
                const float e01 = (A[j][1] == -CUDART_INF_F) ? 0.f : exp2a(A[j][1] - m0n);
                const float e10 = (A[j][2] == -CUDART_INF_F) ? 0.f : exp2a(A[j][2] - m1n);
                const float e11 = (A[j][3] == -CUDART_INF_F) ? 0.f : exp2a(A[j][3] - m1n);
                sum0 += e00 + e01;
                sum1 += e10 + e11;
                pa[j * 2 + 0] = tca::pack_h2(e00, e01);
                pa[j * 2 + 1] = tca::pack_h2(e10, e11);
            }
            sum0 = warp_sum4_f(sum0);
            sum1 = warp_sum4_f(sum1);
            l0 = l0 * al0 + sum0;
            l1 = l1 * al1 + sum1;
            if (__any_sync(0xffffffffu, (al0 != 1.f) || (al1 != 1.f))) {
#pragma unroll
                for (int j = 0; j < 32; ++j) {
                    O[j][0] *= al0;
                    O[j][1] *= al0;
                    O[j][2] *= al1;
                    O[j][3] *= al1;
                }
            }
#pragma unroll
            for (int dg = 0; dg < 16; ++dg) {
                uint32_t vb[4];
                const int vch = ((dg << 1) | vc) ^ v_xor;
                tca::ldm4t(vb, smV + unsigned(v_row_off + (vch << 4)));
                tca::mma32(O[2 * dg], pa, vb[0], vb[1]);
                tca::mma32(O[2 * dg + 1], pa, vb[2], vb[3]);
            }
        }
        __syncthreads();
    }
    if (tloc < nvalid) {
        const int t = t0 + tloc;
        const int h0 = hh * 16 + g;
        const int h1 = h0 + 8;
        float* p0p = partial + (size_t(t * 32 + h0) * size_t(S) + size_t(split)) * 260;
        float* p1p = partial + (size_t(t * 32 + h1) * size_t(S) + size_t(split)) * 260;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            *reinterpret_cast<float2*>(p0p + j * 8 + 2 * t4) = make_float2(O[j][0], O[j][1]);
            *reinterpret_cast<float2*>(p1p + j * 8 + 2 * t4) = make_float2(O[j][2], O[j][3]);
        }
        if (t4 == 0) {
            p0p[256] = m0;
            p0p[257] = l0;
            p1p[256] = m1;
            p1p[257] = l1;
        }
    }
}

inline cudaError_t launch_attn_ver_k8v4(const __half* q_rot, const uint8_t* k8, int T,
                                        const int* pos_dev, int S, float* partial,
                                        cudaStream_t stream) {
    if (T <= 0) return cudaSuccess;
    if (S < 1) S = 1;
    if (S > 48) S = 48;
    static bool attr_set = false;
    if (!attr_set) {
        cudaError_t e = cudaFuncSetAttribute(attn_ver_k8v4_shared_kernel,
                                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             kK8ShVerSmem);
        if (e != cudaSuccess) return e;
        attr_set = true;
    }
    dim3 grid;
    grid.x = unsigned(S);
    grid.y = unsigned((T + 1) / 2);
    grid.z = 1;
    attn_ver_k8v4_shared_kernel<<<grid, 128, kK8ShVerSmem, stream>>>(q_rot, k8, T, pos_dev, S,
                                                                     partial);
    return cudaGetLastError();
}

}  // namespace fkv
}  // namespace mg
