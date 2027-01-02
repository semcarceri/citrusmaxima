#pragma once
// Milestone 6 — Golden Pack Rank 1: token-shared FP16-TC M=16 k8v4rot global
// attention, namespace mg::kvv2 (drop-in replacement for
// fkv::launch_attn_ver_k8v4).
//
// What changes vs attn_ver_k8v4_shared_kernel (grid (S, ceil(T/2)), 128 thr,
// 2 tokens x 2 head-halves per CTA -> 8x KV over-read at T=16):
//   * CTA = 256 threads = 8 warps = 4 tokens x 2 head-halves (tloc = warp>>1,
//     hh = warp&1).  Every CTA shares each decoded 16-key K/V tile across 4
//     tokens x 32 Q heads = 128 query rows.
//   * grid = (S, ceil(T/4)): KV amplification = ceil(T/4) ->
//       1x for T <= 4, 2x for T <= 8, 4x for T <= 16 (2x less than the old
//       8x at T=16: 2.834 GB instead of 5.671 GB at 128K).
//     S = clamp(ceil(96 / (2 * grid.y)), 4, 48) keeps 48 CTAs = one full wave
//     on the 48-SM A5000 at 1 CTA/SM for every T in [1..16].
//   * Warps 0-3 decode K and warps 4-7 decode V for each 16-key tile (each
//     warp decodes 4 keys x 32 lanes = 128 rotated elements per key) into a
//     2-stage double-buffered 32 KiB SMEM tile (K 8 KiB + V 8 KiB per stage),
//     with next-tile raw prefetch overlapping compute.  Reuses fkv::k8_load_k,
//     k8_load_v, k8_dec_k, k8_dec_v and the XOR swizzle k8sw_byte.
//   * Each warp owns M=16 Q heads (one head-half) of one token across the
//     256-dim rotated space: exact FP32 mma.m16n8k16 accumulation and the
//     same log2-domain FWHT online softmax as the old kernel.  Output partial
//     format [T][32][S][260] and launch_combine_fwht are unchanged.
//   * Two Q-staging variants are provided:
//       QREG=true  : qreg[16][4] + O[32][4] in registers, 32 KiB SMEM
//                    (1 CTA/SM, 0 spills if ptxas fits <=255 regs).
//       QREG=false : Q staged once into a 64 KiB SMEM region (+32 KiB KV
//                    double-buffer = 96 KiB <= 99 KiB opt-in, 1 CTA/SM,
//                    0 spills).
//     kKvv2QInRegs below records which variant the ptxas probe selected.
//
// Physical-limit note (honest deviation from HY41 §3.1 "2x at T=16"):
//   Reaching 2x KV amplification at T=16 would require one CTA to hold 8
//   tokens x 32 Q heads x 256 dims of exact FP32 output accumulators =
//   8 * 32 * 256 * 4 B = 256 KiB, i.e. the entire 64K-register file of an
//   SM, leaving zero registers for MMA/softmax state.  Even with FP16 O in
//   SMEM it would need 128 KiB > 99 KiB opt-in.  4 tokens/CTA (8 half-tile
//   warps) is the exact-FP32 maximum: O = 128 KiB in registers + 96 KiB SMEM
//   (Q 64 KiB + KV 32 KiB), which is also precisely the 99 KiB fallback
//   budget and the 56,832-register estimate (222 regs x 256 threads) quoted
//   in the blueprint.  At T <= 4 the KV read is a single pass (1x).
#include "mg/mg_fast_kv_decode.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <math_constants.h>

namespace mg {
namespace kvv2 {

// Selected by the ptxas probe (see M6_GOLDEN_PACK_PREP_REPORT.md): true when
// the Q-in-registers kernel compiles with 0 stack / 0 spills.
constexpr bool kKvv2QInRegs = true;

constexpr int kTile = 16;                    // keys per tile
constexpr int kKvTileHalf = kTile * 512;     // 8 KiB K or V tile
constexpr int kKvStageBytes = 2 * kKvTileHalf;  // 16 KiB per stage
constexpr int kKvSmemBytes = 2 * kKvStageBytes;  // 32 KiB double buffer
constexpr int kQsmBytes = 4 * 32 * 512;      // 64 KiB (4 tokens x 32 heads)
constexpr int kSmemQReg = kKvSmemBytes;      // 32768
constexpr int kSmemQsm = kQsmBytes + kKvSmemBytes;  // 98304

// Default split count for a given T: S = clamp(ceil(96/(2*ceil(T/4))),4,48).
inline int default_S(int T) {
    if (T <= 0) return 4;
    const int gridy = (T + 3) / 4;
    int S = (96 + 2 * gridy - 1) / (2 * gridy);
    if (S < 4) S = 4;
    if (S > 48) S = 48;
    return S;
}

template <bool QREG>
__global__ void __launch_bounds__(256, 1) attn_ver_k8v4_v2_kernel(
    const __half* __restrict__ q_rot, const uint8_t* __restrict__ k8, int T,
    const int* __restrict__ pos_dev, int S, float* __restrict__ partial) {
    const int p0 = *pos_dev;
    extern __shared__ __align__(16) uint8_t smem_raw[];
    const unsigned sm_base = static_cast<unsigned>(__cvta_generic_to_shared(smem_raw));
    const unsigned smQ = sm_base;

    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int tloc = warp >> 1;  // 0..3 token within group
    const int hh = warp & 1;     // 0..1 head half (16 Q heads)
    const int split = int(blockIdx.x);
    const int t0 = int(blockIdx.y) * 4;
    if (t0 >= T) return;
    const int nvalid = (T - t0 < 4) ? (T - t0) : 4;
    const bool valid = (tloc < nvalid);
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int p_w = p0 + t0 + tloc;
    const int p_max = p0 + T - 1;
    const int khi = p_max + 1;
    const int chunk = (khi + S - 1) / S;
    const int ks = split * chunk;
    const int ke = (ks + chunk < khi) ? (ks + chunk) : khi;

    // ---- Q staging ----
    uint32_t qreg[16][4];
    if constexpr (QREG) {
        // 4 phases: phase ph stages token (t0+ph), 32 heads x 512 B = 16 KiB
        // into the (still unused) KV region; the 2 warps with tloc == ph load
        // their 16 k16-step A fragments into qreg.
        const int ar = (lane & 7) + ((lane >> 3) & 1) * 8;
        const int ac = (lane >> 4) & 1;
        for (int ph = 0; ph < 4; ++ph) {
            for (int idx = tid; idx < 32 * 32; idx += 256) {
                const int head = idx >> 5;
                const int ch = idx & 31;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (ph < nvalid) {
                    v = *reinterpret_cast<const uint4*>(
                        q_rot + (size_t(t0 + ph) * 32 + head) * 256 + ch * 8);
                }
                *reinterpret_cast<uint4*>(smem_raw + fkv::k8sw_byte(head, ch)) = v;
            }
            __syncthreads();
            if (tloc == ph) {
                const int qrow = hh * 16 + ar;
#pragma unroll
                for (int s = 0; s < 16; ++s) {
                    const unsigned addr =
                        sm_base + unsigned(qrow * 512 + (((2 * s + ac) ^ (ar & 7)) << 4));
                    tca::ldm4s(qreg[s], addr);
                }
            }
            __syncthreads();
        }
    } else {
        // Stage all 4 tokens x 32 heads once into the 64 KiB Q region.
        for (int idx = tid; idx < 4 * 32 * 32; idx += 256) {
            const int row = idx >> 5;  // token*32 + head
            const int ch = idx & 31;
            const int tl = row >> 5;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (tl < nvalid) {
                const int head = row & 31;
                v = *reinterpret_cast<const uint4*>(
                    q_rot + (size_t(t0 + tl) * 32 + head) * 256 + ch * 8);
            }
            *reinterpret_cast<uint4*>(smem_raw + fkv::k8sw_byte(row, ch)) = v;
        }
        __syncthreads();
    }

    // ---- Decode role: warps 0-3 decode K, warps 4-7 decode V ----
    const bool dec_k = (warp < 4);
    const int kb = warp & 3;  // 0..3
    fkv::K8RawK rk[4];
    fkv::K8RawV rv[4];
    auto load_tile_raw = [&](int kt) {
        if (dec_k) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int kpos = kt + kb + 4 * i;
                if ((kpos >= ks) && (kpos < ke))
                    rk[i] = fkv::k8_load_k(k8 + size_t(kpos) * 416, lane);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int kpos = kt + kb + 4 * i;
                if ((kpos >= ks) && (kpos < ke))
                    rv[i] = fkv::k8_load_v(k8 + size_t(kpos) * 416, lane);
            }
        }
    };
    if (ks < ke) load_tile_raw(ks);

    // ---- MMA / softmax lane constants (identical to the 1/2-token kernel) ----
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

    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F;
    float l0 = 0.f, l1 = 0.f;
    float O[32][4];
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        O[j][0] = O[j][1] = O[j][2] = O[j][3] = 0.f;
    }

    int tile = 0;
    for (int k0 = ks; k0 < ke; k0 += kTile, ++tile) {
        const int stage = tile & 1;
        uint8_t* const Ksm = smem_raw + (QREG ? 0 : kQsmBytes) + stage * kKvStageBytes;
        uint8_t* const Vsm = Ksm + kKvTileHalf;
        // ---- decode this tile's prefetched raw rows into SMEM ----
        if (dec_k) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int key_local = kb + 4 * i;
                const int kpos = k0 + key_local;
                uint4 pk = make_uint4(0u, 0u, 0u, 0u);
                if ((kpos >= ks) && (kpos < ke)) pk = fkv::k8_dec_k(rk[i]);
                *reinterpret_cast<uint4*>(Ksm + fkv::k8sw_byte(key_local, lane)) = pk;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int key_local = kb + 4 * i;
                const int kpos = k0 + key_local;
                uint4 pk = make_uint4(0u, 0u, 0u, 0u);
                if ((kpos >= ks) && (kpos < ke)) pk = fkv::k8_dec_v(rv[i]);
                *reinterpret_cast<uint4*>(Vsm + fkv::k8sw_byte(key_local, lane)) = pk;
            }
        }
        __syncthreads();
        if (k0 + kTile < ke) load_tile_raw(k0 + kTile);
        const unsigned smK = sm_base + unsigned(QREG ? 0 : kQsmBytes) +
                             unsigned(stage * kKvStageBytes);
        const unsigned smV = smK + unsigned(kKvTileHalf);
        if (valid) {
            float A[2][4];
#pragma unroll
            for (int j = 0; j < 2; ++j) A[j][0] = A[j][1] = A[j][2] = A[j][3] = 0.f;
#pragma unroll
            for (int s = 0; s < 16; ++s) {
                uint32_t qf[4], kbuf[4];
                if constexpr (QREG) {
                    qf[0] = qreg[s][0];
                    qf[1] = qreg[s][1];
                    qf[2] = qreg[s][2];
                    qf[3] = qreg[s][3];
                } else {
                    const int qch = (2 * s + ac) ^ q_xor;
                    tca::ldm4s(qf, smQ + q_row_off + unsigned(qch << 4));
                }
                const int kch = (2 * s + kc) ^ k_xor;
                tca::ldm4s(kbuf, smK + unsigned(k_row_off + (kch << 4)));
                tca::mma32(A[0], qf, kbuf[0], kbuf[1]);
                tca::mma32(A[1], qf, kbuf[2], kbuf[3]);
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
            rmax0 = fkv::warp_max_f(rmax0);
            rmax1 = fkv::warp_max_f(rmax1);
            const float m0n = fmaxf(m0, rmax0);
            const float m1n = fmaxf(m1, rmax1);
            const float al0 = (m0 == -CUDART_INF_F) ? 0.f : fkv::exp2a(m0 - m0n);
            const float al1 = (m1 == -CUDART_INF_F) ? 0.f : fkv::exp2a(m1 - m1n);
            m0 = m0n;
            m1 = m1n;
            uint32_t pa[4];
            float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float e00 = (A[j][0] == -CUDART_INF_F) ? 0.f : fkv::exp2a(A[j][0] - m0n);
                const float e01 = (A[j][1] == -CUDART_INF_F) ? 0.f : fkv::exp2a(A[j][1] - m0n);
                const float e10 = (A[j][2] == -CUDART_INF_F) ? 0.f : fkv::exp2a(A[j][2] - m1n);
                const float e11 = (A[j][3] == -CUDART_INF_F) ? 0.f : fkv::exp2a(A[j][3] - m1n);
                sum0 += e00 + e01;
                sum1 += e10 + e11;
                pa[j * 2 + 0] = tca::pack_h2(e00, e01);
                pa[j * 2 + 1] = tca::pack_h2(e10, e11);
            }
            sum0 = fkv::warp_sum4_f(sum0);
            sum1 = fkv::warp_sum4_f(sum1);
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
    }

    if (valid) {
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

// Drop-in launch helper (same signature and partial buffer [T][32][S][260]
// as fkv::launch_attn_ver_k8v4; combine with fkv::launch_combine_fwht).
inline cudaError_t launch_attn_ver_k8v4_v2(const __half* q_rot, const uint8_t* k8, int T,
                                           const int* pos_dev, int S, float* partial,
                                           cudaStream_t stream) {
    if (T <= 0) return cudaSuccess;
    if (S <= 0) S = default_S(T);
    if (S < 1) S = 1;
    if (S > 48) S = 48;
    dim3 grid;
    grid.x = unsigned(S);
    grid.y = unsigned((T + 3) / 4);
    grid.z = 1;
    if (kKvv2QInRegs) {
        static bool attr_set = false;
        if (!attr_set) {
            cudaError_t e = cudaFuncSetAttribute(
                attn_ver_k8v4_v2_kernel<true>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemQReg);
            if (e != cudaSuccess) return e;
            attr_set = true;
        }
        attn_ver_k8v4_v2_kernel<true><<<grid, 256, kSmemQReg, stream>>>(q_rot, k8, T,
                                                                        pos_dev, S, partial);
    } else {
        static bool attr_set = false;
        if (!attr_set) {
            cudaError_t e = cudaFuncSetAttribute(
                attn_ver_k8v4_v2_kernel<false>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemQsm);
            if (e != cudaSuccess) return e;
            attr_set = true;
        }
        attn_ver_k8v4_v2_kernel<false><<<grid, 256, kSmemQsm, stream>>>(q_rot, k8, T,
                                                                        pos_dev, S, partial);
    }
    return cudaGetLastError();
}

}  // namespace kvv2
}  // namespace mg
