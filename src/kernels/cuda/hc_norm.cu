#include "kernels/cuda/hc_norm.h"

#include "format/qwen4_model.h"
#include "kernels/cuda/dense_ops.h"
#include "kernels/cuda/dense_pack.cuh"
#include "kernels/cuda/exl3_math.cuh"
#include "kernels/cuda/subprof.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace q4 {
namespace {

// Wave 8B: HC weight streams get a 256B L2 prefetch hint.
__device__ __forceinline__ uint4 hc_ld_cs_l2_v4(const void* p) {
    uint4 r;
    asm volatile("ld.global.cs.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
    return r;
}


constexpr int kHC = 4, kE = 2048, kH = 8192, kR = 256;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

// P8C: GPU-scope acquire polling and release atomics for the fused HC decode
// kernel's cross-CTA phase handshakes (CTA-resident grid).
__device__ __forceinline__ int ld_acquire_s32(const int* p) {
    int v;
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ void wait_ge_s32(const int* p, int target) {
    while (ld_acquire_s32(p) < target) { }
}
__device__ __forceinline__ void red_add_release(int* p) {
    asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(p) : "memory");
}
__device__ __forceinline__ int atom_add_acqrel(int* p) {
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;"
                 : "=r"(old)
                 : "l"(p)
                 : "memory");
    return old;
}

__device__ __forceinline__ float block_sum(float v, float* sh) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int w = tid >> 5;
    v = warp_sum(v);
    if (lane == 0) sh[w] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < kWarps; ++i) s += sh[i];
    return s;
}

// P2d fused previous-combine + RMSNorm, P5B-2A fused with activation Q8
// quantization: writes xn once and packs the identical Q8 bpack/bscale bytes
// that q8_quantize_packed_launch produced (same per-32-block max / inv /
// rounding / packed lane layout) without reading xn back.
// P5D: fuses the 4-stream HC inject dot product (previously TT extra blocks
// in hc_up_q8_kernel that re-read xn from global) directly after the norm:
// each block owns one (t, stream s) and knits its 2048 normalized values
// through shared memory sxn so 64 threads (2 warps) evaluate the same
// 32-element sequential fmaf chains, byte order, per-32-block scales and
// butterfly warp reduction as the old inject blocks (bit-identical). Writes
// 8 deterministic partials per (t, s_out) [stream s -> warp 0/1 in fixed
// order] to inj_part; hc_up_q8_kernel block 0 sums them in fixed order and
// applies the 2*sigmoid(0.25*v) epilogue. No extra xn global read, no extra
// kernel launch, no TT inject blocks.
// One block per (t, stream), 256 threads x 8 floats.
template <int TT>
__global__ void __launch_bounds__(256) hc_combine_norm_q8_kernel(
    float* __restrict__ res, const float* __restrict__ block_out,
    const float* __restrict__ prev_inj, const __half* __restrict__ norm_w,
    float* __restrict__ xn, uint2* __restrict__ bpack, float* __restrict__ bscale,
    const int8_t* __restrict__ inj_w, const uint16_t* __restrict__ inj_sc,
    float* __restrict__ inj_part) {
    __shared__ float sh[kWarps + 1];
    // P5D: 64 blocks of 32 normalized values padded to 36 floats so both the
    // float4 (tid&3) stores and the lane-per-block inject reads are bank-
    // conflict-free on sm_86 (stride 144 B rotates by 4 banks per lane).
    __shared__ __align__(16) float sxn[(kE / 32) * 36];
    const int b = blockIdx.x;
    const int t = b >> 2;
    const int s = b & 3;
    if (t >= TT) return;
    const int tid = threadIdx.x;
    const int i0 = tid * 8;
    const size_t roff = size_t(t) * kH + size_t(s) * kE + i0;
    // P5G-1: prefetch norm weight and this thread's inject weight/scales
    // alongside the res/block_out loads so their latency overlaps the RMSNorm
    // block reduction instead of sitting on the post-sync critical path.
    const uint4 nw = *reinterpret_cast<const uint4*>(norm_w + size_t(s) * kE + i0);
    const int so_pre = tid >> 6;
    const int blk_pre = tid & 63;
    const int bglob_pre = s * (kE / 32) + blk_pre;
    uint4 inj_r0 = make_uint4(0, 0, 0, 0), inj_r1 = make_uint4(0, 0, 0, 0);
    uint16_t inj_scale_raw = 0;
    if (inj_w != nullptr) {
        const int8_t* wp = inj_w + size_t(so_pre) * kH + size_t(bglob_pre) * 32;
        inj_r0 = *reinterpret_cast<const uint4*>(wp);
        inj_r1 = *reinterpret_cast<const uint4*>(wp + 16);
        inj_scale_raw = inj_sc[size_t(so_pre) * (kH / 32) + bglob_pre];
    }
    float v[8];
    {
        const float4 a0 = *reinterpret_cast<const float4*>(res + roff);
        const float4 a1 = *reinterpret_cast<const float4*>(res + roff + 4);
        v[0] = a0.x; v[1] = a0.y; v[2] = a0.z; v[3] = a0.w;
        v[4] = a1.x; v[5] = a1.y; v[6] = a1.z; v[7] = a1.w;
    }
    if (block_out != nullptr) {
        const float p = prev_inj[size_t(t) * kHC + s];
        const size_t boff = size_t(t) * kE + i0;
        const float4 b0 = *reinterpret_cast<const float4*>(block_out + boff);
        const float4 b1 = *reinterpret_cast<const float4*>(block_out + boff + 4);
        v[0] = fmaf(b0.x, p, v[0]);
        v[1] = fmaf(b0.y, p, v[1]);
        v[2] = fmaf(b0.z, p, v[2]);
        v[3] = fmaf(b0.w, p, v[3]);
        v[4] = fmaf(b1.x, p, v[4]);
        v[5] = fmaf(b1.y, p, v[5]);
        v[6] = fmaf(b1.z, p, v[6]);
        v[7] = fmaf(b1.w, p, v[7]);
        *reinterpret_cast<float4*>(res + roff) = make_float4(v[0], v[1], v[2], v[3]);
        *reinterpret_cast<float4*>(res + roff + 4) = make_float4(v[4], v[5], v[6], v[7]);
    }
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss = fmaf(v[i], v[i], ss);
    const float total = block_sum(ss, sh);
    const float inv = rsqrtf(total / float(kE) + 1e-6f);
    const __half2* nh = reinterpret_cast<const __half2*>(&nw);
    float outv[8];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float2 f = __half22float2(nh[k]);
        outv[2 * k] = v[2 * k] * inv * (1.0f + f.x);
        outv[2 * k + 1] = v[2 * k + 1] * inv * (1.0f + f.y);
    }
    float* op = xn + roff;
    *reinterpret_cast<float4*>(op) = make_float4(outv[0], outv[1], outv[2], outv[3]);
    *reinterpret_cast<float4*>(op + 4) = make_float4(outv[4], outv[5], outv[6], outv[7]);
    if (inj_w != nullptr) {
        const int srow = tid >> 2;          // 32-element block index 0..63
        const int scol = (tid & 3) << 3;    // 8-float slice within the block
        float* sp = sxn + srow * 36 + scol;
        *reinterpret_cast<float4*>(sp) = make_float4(outv[0], outv[1], outv[2], outv[3]);
        *reinterpret_cast<float4*>(sp + 4) =
            make_float4(outv[4], outv[5], outv[6], outv[7]);
        __syncthreads();
        // All 256 threads evaluate one 32-element dot product: warps 0/1 ->
        // so=0 (blocks 0..31 / 32..63), warps 2/3 -> so=1, etc. Each thread's
        // 32-element sequential fmaf chain, per-block scale and butterfly warp
        // reduction order are identical to the old 2-warp-per-stream inject,
        // so inj_part ordering and values stay bit-identical.
        const int so = tid >> 6;
        const int ilane = tid & 31;
        const float* xp = sxn + blk_pre * 36;
        const int bglob = bglob_pre;
        const uint32_t words[8] = {inj_r0.x, inj_r0.y, inj_r0.z, inj_r0.w,
                                   inj_r1.x, inj_r1.y, inj_r1.z, inj_r1.w};
        float d = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float4 xf = *reinterpret_cast<const float4*>(xp + k * 4);
            const uint32_t u = words[k];
            d = fmaf(xf.x, float(int(int8_t(u & 0xff))), d);
            d = fmaf(xf.y, float(int(int8_t((u >> 8) & 0xff))), d);
            d = fmaf(xf.z, float(int(int8_t((u >> 16) & 0xff))), d);
            d = fmaf(xf.w, float(int(int8_t(u >> 24))), d);
        }
        const float sc = __half2float(__ushort_as_half(inj_scale_raw));
        float v = d * sc;
        v += __shfl_xor_sync(0xffffffffu, v, 16);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (ilane == 0)
            inj_part[(size_t(t) * kHC + so) * 8 + s * 2 + ((tid >> 5) & 1)] = v;
    }
    // Fused Q8_0 block quantization for this (token, 32-element block group).
    constexpr int kNB = kH / 32;  // 256
    const int j = tid & 3;
    const int lane = tid & 31;
    float mx = fmaxf(fmaxf(fabsf(outv[0]), fabsf(outv[1])), fmaxf(fabsf(outv[2]), fabsf(outv[3])));
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(outv[4]), fabsf(outv[5])),
                         fmaxf(fabsf(outv[6]), fabsf(outv[7]))));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    const float qinv = mx > 0.0f ? 127.0f / mx : 0.0f;
    const float sc = mx / 127.0f;
    auto pack4 = [&](const float* w) -> uint32_t {
        int q0 = __float2int_rn(w[0] * qinv);
        int q1 = __float2int_rn(w[1] * qinv);
        int q2 = __float2int_rn(w[2] * qinv);
        int q3 = __float2int_rn(w[3] * qinv);
        q0 = max(-127, min(127, q0));
        q1 = max(-127, min(127, q1));
        q2 = max(-127, min(127, q2));
        q3 = max(-127, min(127, q3));
        return uint32_t(uint8_t(int8_t(q0))) | (uint32_t(uint8_t(int8_t(q1))) << 8) |
               (uint32_t(uint8_t(int8_t(q2))) << 16) | (uint32_t(uint8_t(int8_t(q3))) << 24);
    };
    const uint32_t w_lo = pack4(outv);
    const uint32_t w_hi = pack4(outv + 4);
    const int grp = lane & ~3;
    const int srcA = grp + (j >> 1);
    const int srcB = grp + 2 + (j >> 1);
    const uint32_t alo = __shfl_sync(0xffffffffu, w_lo, srcA);
    const uint32_t ahi = __shfl_sync(0xffffffffu, w_hi, srcA);
    const uint32_t blo = __shfl_sync(0xffffffffu, w_lo, srcB);
    const uint32_t bhi = __shfl_sync(0xffffffffu, w_hi, srcB);
    const uint32_t qa = (j & 1) ? ahi : alo;
    const uint32_t qb = (j & 1) ? bhi : blo;
    const int b_glob = s * (kE / 32) + (tid >> 2);
    const int nt = t >> 3;
    const int gtok = t & 7;
    bpack[(size_t(nt) * size_t(kNB) + size_t(b_glob)) * 32 + size_t(gtok * 4 + j)] =
        make_uint2(qa, qb);
    if (j == 0) bscale[size_t(b_glob) * 16 + size_t(t)] = sc;
}

// P5H-1: 48-SM split-K hc down [256, 8192] x xn -> lo [T][256] with
// 0.25 scale + SiLU epilogue. Grid = 16 output tiles x 6 K-splits = 96 CTAs
// (2 CTAs/SM x 48 SMs, 8 warps each = 16 warps/SM) instead of 16 CTAs on 16
// of 48 SMs. Each warp prefetches its 5-6 packed weight tiles (uint4 + scale)
// before issuing mma, giving ~48 KiB in flight per SM. Partials are reduced
// deterministically (shared reduction over 8 warps, then the last-arriving
// split CTA for each tile sums the 6 split partials in fixed order and runs
// the epilogue). Scratch reuses the unused GpuHcContext::gate_buf; per-tile
// counters are reset by the last CTA so no extra kernel/launch is needed.
constexpr int kHcDownSplits = 6;
constexpr int kHcDownWarps = 8;
constexpr int kHcDownMaxIter = 6;

template <int TT>
__global__ void __launch_bounds__(256, 2) hc_down_q8_kernel(
    const uint4* __restrict__ wpack, const uint32_t* __restrict__ wsc_pack,
    const uint2* __restrict__ bpack, const float* __restrict__ bscale,
    float* __restrict__ lo, float* __restrict__ partial, int* __restrict__ counters) {
    constexpr int kNT = (TT <= 8) ? 1 : 2;
    constexpr int kNB = kH / 32;  // 256
    __shared__ float smem[kHcDownWarps][kNT * 8][16];
    __shared__ int s_last;
    const int tile = blockIdx.x;   // 0..15 (kR/16)
    const int split = blockIdx.y;  // 0..5
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int ks = (split * kNB) / kHcDownSplits;
    const int ke = ((split + 1) * kNB) / kHcDownSplits;
    const size_t tile_base = size_t(tile) * size_t(kNB);
    uint4 wav[kHcDownMaxIter];
    uint32_t wsv[kHcDownMaxIter];
#pragma unroll
    for (int it = 0; it < kHcDownMaxIter; ++it) {
        const int b = ks + warp + it * kHcDownWarps;
        if (b < ke) {
            const size_t idx = tile_base + size_t(b);
            wav[it] = hc_ld_cs_l2_v4(wpack + idx * 32 + lane);
            wsv[it] = wsc_pack[idx * 8 + g];
        }
    }
    float acc[kNT][4];
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt)
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[nt][k] = 0.0f;
#pragma unroll
    for (int it = 0; it < kHcDownMaxIter; ++it) {
        const int b = ks + warp + it * kHcDownWarps;
        if (b < ke) {
            const uint4 av = wav[it];
            const uint32_t wsvr = wsv[it];
            const float2 ws = __half22float2(*reinterpret_cast<const __half2*>(&wsvr));
            const uint32_t a[4] = {av.x, av.y, av.z, av.w};
#pragma unroll
            for (int nt = 0; nt < kNT; ++nt) {
                const uint2 bpv =
                    bpack[(size_t(nt) * size_t(kNB) + size_t(b)) * 32 + lane];
                const float xs0 = bscale[size_t(b) * 16 + nt * 8 + t4 * 2];
                const float xs1 = bscale[size_t(b) * 16 + nt * 8 + t4 * 2 + 1];
                int32_t c[4] = {0, 0, 0, 0};
                q4cuda::mma_m16n8k32_s8(c, a, bpv.x, bpv.y, c);
                acc[nt][0] = fmaf(float(c[0]), ws.x * xs0, acc[nt][0]);
                acc[nt][1] = fmaf(float(c[1]), ws.x * xs1, acc[nt][1]);
                acc[nt][2] = fmaf(float(c[2]), ws.y * xs0, acc[nt][2]);
                acc[nt][3] = fmaf(float(c[3]), ws.y * xs1, acc[nt][3]);
            }
        }
    }
    // Transpose lane partials into [warp][token][row] shared memory.
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
        const int r0 = t4 * 2;
        const int n = nt * 8;
        smem[warp][n + r0][g] = acc[nt][0];
        smem[warp][n + r0 + 1][g] = acc[nt][1];
        smem[warp][n + r0][g + 8] = acc[nt][2];
        smem[warp][n + r0 + 1][g + 8] = acc[nt][3];
    }
    __syncthreads();
    // Reduce 8 warps in fixed order -> this split's global partial.
    constexpr int kOut = kNT * 8 * 16;  // 128 or 256 outputs per tile
    float* split_dst =
        partial + size_t(tile * kHcDownSplits + split) * size_t(kOut);
    if (tid < kOut) {
        const int n = tid >> 4;
        const int r = tid & 15;
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < kHcDownWarps; ++w) v += smem[w][n][r];
        split_dst[tid] = v;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const int old = atomicAdd(&counters[tile], 1);
        s_last = (old == kHcDownSplits - 1) ? 1 : 0;
    }
    __syncthreads();
    if (s_last) {
        // Last split for this tile: deterministic sum over splits + SiLU.
        if (tid < kOut) {
            const int n = tid >> 4;
            const int r = tid & 15;
            float v = 0.0f;
#pragma unroll
            for (int sp = 0; sp < kHcDownSplits; ++sp) {
                const float* src =
                    partial + size_t(tile * kHcDownSplits + sp) * size_t(kOut);
                v += __ldcg(src + tid);
            }
            const float z = v * 0.25f;
            lo[size_t(n) * kR + size_t(tile) * 16 + r] =
                __fdividef(z, 1.0f + __expf(-z));
        }
        __syncthreads();
        if (tid == 0) counters[tile] = 0;
    }
}

// P5A-Core Q8_0 HC up [8192, 256] x lo -> sigmoid gates -> gated mean over 4
// streams. Each block owns 16 columns across ALL 4 streams (64 up rows = 4
// tiles); 8 warps each own one kblock (K=256); the 4-stream gates share the
// same B fragment. Epilogue writes mixed = 0.25 * sum_s sigmoid(gate)*xn.
// P5D: the inject dot product moved into hc_combine_norm_q8_kernel (partials
// in inj_part); block 0 sums the 8 partials in fixed order and writes the
// 2*sigmoid(0.25*v) gate into inj. No TT extra inject blocks in this grid.
// P5B-3A: for TT<=8 each main block quantizes lo [TT][256] into shared memory
// with the exact quantize_pack_kernel<1> byte layout/rounding (warp kb owns
// kblock kb), eliminating the separate hc.quantize_lo launch; the shared
// buffer aliases the reduction smem (union) to keep smem unchanged.
template <int TT>
__global__ void __launch_bounds__(256) hc_up_q8_kernel(
    const uint4* __restrict__ up_pack, const uint32_t* __restrict__ up_sc,
    const uint2* __restrict__ bpack, const float* __restrict__ bscale,
    const float* __restrict__ lo, const float* __restrict__ xn,
    const float* __restrict__ inj_part, float* __restrict__ inj,
    float* __restrict__ mixed) {
    constexpr int kNT = (TT <= 8) ? 1 : 2;
    constexpr int kColTiles = kE / 16;  // 128
    constexpr int kNB = kR / 32;        // 8
    const int b = blockIdx.x;
    if (b >= kColTiles) return;
    // P5H-1: TT<=8 quantizes lo directly into per-lane registers (same byte
    // layout/rounding as the old shared q buffer, bit-identical), removing the
    // shared round-trip and two __syncthreads() barriers; only the mma
    // reduction buffer remains in shared memory.
    // P5H-1 polish: pad the [16] row stride to 20 floats (80 B, bank stride
    // 8 per token pair) so the 4-way bank conflicts of the m16n8k32 store
    // transpose disappear; reduction loads stay deterministic and outputs
    // bit-identical (verified by the hc_up kernel microbench).
    __shared__ float smem[8][4][kNT * 8][20];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int kb = warp;  // kNB == 8 == kWarps
    // P5G-1: prefetch all 4 stream weight tiles (4 x 16B uint4 + scales per
    // lane) before the lo quantization block, so the 128 blocks' 2 MiB up
    // weight stream is in flight while quantize lo executes.
    uint4 wav[4];
    uint32_t wsc[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int tile_row = s * kColTiles + b;
        const size_t key = size_t(tile_row) * size_t(kNB) + size_t(kb);
        wav[s] = hc_ld_cs_l2_v4(up_pack + key * 32 + lane);
        wsc[s] = up_sc[key * 8 + g];
    }
    uint2 bv[kNT];
    float xs0[kNT], xs1[kNT];
    if constexpr (TT <= 8) {
        // Bit-exact quantize_pack_kernel<NT=1> clone for lo [TT][256].
        const bool valid = g < TT;
        float4 x0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 x1 = x0;
        if (valid) {
            const float* p = lo + size_t(g) * size_t(kR) + size_t(kb) * 32 + size_t(t4) * 4;
            x0 = *reinterpret_cast<const float4*>(p);
            x1 = *reinterpret_cast<const float4*>(p + 16);
        }
        float mx = fmaxf(fmaxf(fabsf(x0.x), fabsf(x0.y)), fmaxf(fabsf(x0.z), fabsf(x0.w)));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(x1.x), fabsf(x1.y)),
                             fmaxf(fabsf(x1.z), fabsf(x1.w))));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
        const float sc = mx / 127.0f;
        auto pack4 = [&](const float4& v) -> uint32_t {
            int q0 = __float2int_rn(v.x * inv);
            int q1 = __float2int_rn(v.y * inv);
            int q2 = __float2int_rn(v.z * inv);
            int q3 = __float2int_rn(v.w * inv);
            q0 = max(-127, min(127, q0));
            q1 = max(-127, min(127, q1));
            q2 = max(-127, min(127, q2));
            q3 = max(-127, min(127, q3));
            return uint32_t(uint8_t(int8_t(q0))) |
                   (uint32_t(uint8_t(int8_t(q1))) << 8) |
                   (uint32_t(uint8_t(int8_t(q2))) << 16) |
                   (uint32_t(uint8_t(int8_t(q3))) << 24);
        };
        const uint32_t w0 = pack4(x0);
        const uint32_t w1 = pack4(x1);
        bv[0] = valid ? make_uint2(w0, w1) : make_uint2(0u, 0u);
        const float scv = valid ? sc : 0.0f;
        // Old shared buffer bs[kb][g] was written by every token's 4-lane
        // group (all four lanes hold the same sc); mma lane t4 consumes
        // scales for tokens 2*t4 and 2*t4+1 -> shfl from lanes 8*t4 / +4.
        xs0[0] = __shfl_sync(0xffffffffu, scv, 8 * t4);
        xs1[0] = __shfl_sync(0xffffffffu, scv, 8 * t4 + 4);
    } else {
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
            bv[nt] = bpack[(size_t(nt) * size_t(kNB) + size_t(kb)) * 32 + lane];
            xs0[nt] = bscale[size_t(kb) * 16 + nt * 8 + t4 * 2];
            xs1[nt] = bscale[size_t(kb) * 16 + nt * 8 + t4 * 2 + 1];
        }
    }
    float acc[4][kNT][4];
#pragma unroll
    for (int s = 0; s < 4; ++s)
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt)
#pragma unroll
            for (int k = 0; k < 4; ++k) acc[s][nt][k] = 0.0f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float2 ws = __half22float2(*reinterpret_cast<const __half2*>(&wsc[s]));
        const uint32_t a[4] = {wav[s].x, wav[s].y, wav[s].z, wav[s].w};
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
            int32_t c[4] = {0, 0, 0, 0};
            q4cuda::mma_m16n8k32_s8(c, a, bv[nt].x, bv[nt].y, c);
            acc[s][nt][0] = fmaf(float(c[0]), ws.x * xs0[nt], acc[s][nt][0]);
            acc[s][nt][1] = fmaf(float(c[1]), ws.x * xs1[nt], acc[s][nt][1]);
            acc[s][nt][2] = fmaf(float(c[2]), ws.y * xs0[nt], acc[s][nt][2]);
            acc[s][nt][3] = fmaf(float(c[3]), ws.y * xs1[nt], acc[s][nt][3]);
        }
    }
#pragma unroll
    for (int s = 0; s < 4; ++s)
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
            const int n0 = nt * 8 + t4 * 2;
            smem[warp][s][n0][g] = acc[s][nt][0];
            smem[warp][s][n0 + 1][g] = acc[s][nt][1];
            smem[warp][s][n0][g + 8] = acc[s][nt][2];
            smem[warp][s][n0 + 1][g + 8] = acc[s][nt][3];
        }
    __syncthreads();
    if (tid < TT * 16) {
        const int n = tid >> 4;
        const int r = tid & 15;
        const int ec = b * 16 + r;
        float m = 0.0f;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) v += smem[w][s][n][r];
            const float gt = __fdividef(1.0f, 1.0f + __expf(-v));
            m = fmaf(gt, xn[size_t(n) * kH + size_t(s) * kE + ec], m);
        }
        mixed[size_t(n) * kE + ec] = 0.25f * m;
    }
    if (b == 0 && inj_part != nullptr && tid < TT * kHC) {
        const int t = tid >> 2;
        const int so = tid & 3;
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) v += inj_part[(size_t(t) * kHC + so) * 8 + w];
        const float z = v * 0.25f;
        inj[size_t(t) * kHC + so] = __fdividef(2.0f, 1.0f + __expf(-z));
    }
}

template <int TT>
__global__ void __launch_bounds__(256) hc_combine_kernel(const float* __restrict__ res,
                                                         const float* __restrict__ block_out,
                                                         const float* __restrict__ inj,
                                                         float* __restrict__ res_new) {
    const int b = blockIdx.x;
    const int t = b >> 2;
    const int s = b & 3;
    if (t >= TT) return;
    const int tid = threadIdx.x;
    const float w = inj[size_t(t) * kHC + s];
    const float* rbase = res + size_t(t) * kH + size_t(s) * kE;
    const float* bbase = block_out + size_t(t) * kE;
    float* obase = res_new + size_t(t) * kH + size_t(s) * kE;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int idx = k * 1024 + tid * 4;
        const float4 rv = *reinterpret_cast<const float4*>(rbase + idx);
        const float4 bv = *reinterpret_cast<const float4*>(bbase + idx);
        float4 ov;
        ov.x = fmaf(bv.x, w, rv.x);
        ov.y = fmaf(bv.y, w, rv.y);
        ov.z = fmaf(bv.z, w, rv.z);
        ov.w = fmaf(bv.w, w, rv.w);
        *reinterpret_cast<float4*>(obase + idx) = ov;
    }
}

// ===========================================================================
// P8C: single-launch persistent fused HC decode mixer (cnorm + down + up),
// TT = 1..8. One grid of NC co-resident CTAs (96 or 128, host-checked <=
// occupancy * SMs) replaces the three sequential decode kernels. Every task
// runs the exact same per-thread math and FP32 reduction order as the old
// hc_combine_norm_q8_kernel / hc_down_q8_kernel / hc_up_q8_kernel bodies, so
// all outputs (xn, lo, bpack/bscale, mixed, inj, res) are bit-identical:
//   phase A: cta < TT*4            -> cnorm task (t = cta>>2, s = cta&3)
//   phase B: 96 tasks              -> down split task (tile = dtask&15, split = dtask>>4)
//   phase C: cta, cta+NC, ... <128 -> up col-tile task
// With 128 CTAs the 96 down tasks are shifted onto CTAs ncn..ncn+95 so cnorm
// CTAs never block a down weight stream. Handshakes use GPU-scope release
// atomics + acquire polling through fctl[5] at gate_buf+24576 (zeroed at
// scratch init, reset by the last exiting CTA):
//   fctl[0] = cnorm bpack/xn/res tasks done, fctl[1] = down tile reductions
//   done, fctl[3] = exiting CTAs, fctl[4] = cnorm inject partials done.
// Down weights are prefetched 2 k-blocks deep while phase A runs and the
// remaining 4 k-blocks are pipelined 2-ahead through the down mma loop; the
// first 3 up weight streams are prefetched after each CTA's down task while
// the down->up handshake completes, and the 4th stream is loaded inside the
// up mma loop. cnorm's inject dot runs after releasing bpack to phase B so it
// overlaps the down stream; only up block 0 consumes its partials via
// fctl[4]. This keeps DRAM streaming continuously across kernel phases and
// removes two launches plus the xn/lo/bpack cross-kernel stalls.
// ===========================================================================
template <int TT>
__global__ void __launch_bounds__(256, 3) hc_fused_q8_kernel(
    float* __restrict__ res, const float* __restrict__ block_out,
    const float* __restrict__ prev_inj, const __half* __restrict__ norm_w,
    float* __restrict__ xn, uint2* __restrict__ bpack, float* __restrict__ bscale,
    const uint4* __restrict__ down_pack, const uint32_t* __restrict__ down_sc,
    const uint4* __restrict__ up_pack, const uint32_t* __restrict__ up_sc,
    const int8_t* __restrict__ inj_w, const uint16_t* __restrict__ inj_sc,
    float* __restrict__ lo, float* __restrict__ inj,
    float* __restrict__ inj_part, float* __restrict__ mixed,
    float* __restrict__ gate_buf) {
    static_assert(TT >= 1 && TT <= 8, "fused HC mixer supports TT <= 8");
    constexpr int kNT = 1;
    constexpr int kNB = kH / 32;        // 256
    constexpr int kColTiles = kE / 16;  // 128
    constexpr int kLoNB = kR / 32;      // 8
    constexpr int kOut = kNT * 8 * 16;  // 128
    constexpr int kDownPre = 2;         // k-blocks prefetched before phase B wait
    constexpr int kUpPre = 3;           // up streams prefetched before phase C wait
    union SmemUnion {
        float up[8][4][kNT * 8][20];
        float down[kHcDownWarps][kNT * 8][16];
        float sxn[(kE / 32) * 36];
    };
    __shared__ __align__(16) SmemUnion smu;
    __shared__ float sh_red[kWarps + 1];
    __shared__ int s_last;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int cta = int(blockIdx.x);
    const int ncta = int(gridDim.x);
    const int ncn = TT * kHC;
    int* fctl = reinterpret_cast<int*>(gate_buf + 24576);
    int* tile_ctr = reinterpret_cast<int*>(gate_buf + 32768);
    float* partial = gate_buf;

    // ---- Phase A: cnorm task (exact clone of hc_combine_norm_q8_kernel) ----
    if (cta < ncn) {
        const int b = cta;
        const int t = b >> 2;
        const int s = b & 3;
        const int i0 = tid * 8;
        const size_t roff = size_t(t) * kH + size_t(s) * kE + i0;
        const uint4 nw = *reinterpret_cast<const uint4*>(norm_w + size_t(s) * kE + i0);
        float v[8];
        {
            const float4 a0 = *reinterpret_cast<const float4*>(res + roff);
            const float4 a1 = *reinterpret_cast<const float4*>(res + roff + 4);
            v[0] = a0.x; v[1] = a0.y; v[2] = a0.z; v[3] = a0.w;
            v[4] = a1.x; v[5] = a1.y; v[6] = a1.z; v[7] = a1.w;
        }
        if (block_out != nullptr) {
            const float p = prev_inj[size_t(t) * kHC + s];
            const size_t boff = size_t(t) * kE + i0;
            const float4 b0 = *reinterpret_cast<const float4*>(block_out + boff);
            const float4 b1 = *reinterpret_cast<const float4*>(block_out + boff + 4);
            v[0] = fmaf(b0.x, p, v[0]);
            v[1] = fmaf(b0.y, p, v[1]);
            v[2] = fmaf(b0.z, p, v[2]);
            v[3] = fmaf(b0.w, p, v[3]);
            v[4] = fmaf(b1.x, p, v[4]);
            v[5] = fmaf(b1.y, p, v[5]);
            v[6] = fmaf(b1.z, p, v[6]);
            v[7] = fmaf(b1.w, p, v[7]);
            *reinterpret_cast<float4*>(res + roff) = make_float4(v[0], v[1], v[2], v[3]);
            *reinterpret_cast<float4*>(res + roff + 4) = make_float4(v[4], v[5], v[6], v[7]);
        }
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) ss = fmaf(v[i], v[i], ss);
        const float total = block_sum(ss, sh_red);
        const float inv = rsqrtf(total / float(kE) + 1e-6f);
        const __half2* nh = reinterpret_cast<const __half2*>(&nw);
        float outv[8];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f = __half22float2(nh[k]);
            outv[2 * k] = v[2 * k] * inv * (1.0f + f.x);
            outv[2 * k + 1] = v[2 * k + 1] * inv * (1.0f + f.y);
        }
        float* op = xn + roff;
        *reinterpret_cast<float4*>(op) = make_float4(outv[0], outv[1], outv[2], outv[3]);
        *reinterpret_cast<float4*>(op + 4) = make_float4(outv[4], outv[5], outv[6], outv[7]);
        const int j = tid & 3;
        float mx = fmaxf(fmaxf(fabsf(outv[0]), fabsf(outv[1])),
                         fmaxf(fabsf(outv[2]), fabsf(outv[3])));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(outv[4]), fabsf(outv[5])),
                             fmaxf(fabsf(outv[6]), fabsf(outv[7]))));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float qinv = mx > 0.0f ? 127.0f / mx : 0.0f;
        const float sc = mx / 127.0f;
        auto pack4 = [&](const float* w) -> uint32_t {
            int q0 = __float2int_rn(w[0] * qinv);
            int q1 = __float2int_rn(w[1] * qinv);
            int q2 = __float2int_rn(w[2] * qinv);
            int q3 = __float2int_rn(w[3] * qinv);
            q0 = max(-127, min(127, q0));
            q1 = max(-127, min(127, q1));
            q2 = max(-127, min(127, q2));
            q3 = max(-127, min(127, q3));
            return uint32_t(uint8_t(int8_t(q0))) | (uint32_t(uint8_t(int8_t(q1))) << 8) |
                   (uint32_t(uint8_t(int8_t(q2))) << 16) |
                   (uint32_t(uint8_t(int8_t(q3))) << 24);
        };
        const uint32_t w_lo = pack4(outv);
        const uint32_t w_hi = pack4(outv + 4);
        const int grp = lane & ~3;
        const int srcA = grp + (j >> 1);
        const int srcB = grp + 2 + (j >> 1);
        const uint32_t alo = __shfl_sync(0xffffffffu, w_lo, srcA);
        const uint32_t ahi = __shfl_sync(0xffffffffu, w_hi, srcA);
        const uint32_t blo = __shfl_sync(0xffffffffu, w_lo, srcB);
        const uint32_t bhi = __shfl_sync(0xffffffffu, w_hi, srcB);
        const uint32_t qa = (j & 1) ? ahi : alo;
        const uint32_t qb = (j & 1) ? bhi : blo;
        const int b_glob = s * (kE / 32) + (tid >> 2);
        const int nt = t >> 3;
        const int gtok = t & 7;
        bpack[(size_t(nt) * size_t(kNB) + size_t(b_glob)) * 32 + size_t(gtok * 4 + j)] =
            make_uint2(qa, qb);
        if (j == 0) bscale[size_t(b_glob) * 16 + size_t(t)] = sc;
        // Release bpack/bscale/xn/res to the down phase before running the
        // inject dot (only the up epilogue consumes its partials).
        __syncthreads();
        if (tid == 0) red_add_release(&fctl[0]);
        if (inj_w != nullptr) {
            const int so_pre = tid >> 6;
            const int blk_pre = tid & 63;
            const int bglob_pre = s * (kE / 32) + blk_pre;
            const int8_t* wp = inj_w + size_t(so_pre) * kH + size_t(bglob_pre) * 32;
            const uint4 inj_r0 = *reinterpret_cast<const uint4*>(wp);
            const uint4 inj_r1 = *reinterpret_cast<const uint4*>(wp + 16);
            const uint16_t inj_scale_raw = inj_sc[size_t(so_pre) * (kH / 32) + bglob_pre];
            const int srow = tid >> 2;
            const int scol = (tid & 3) << 3;
            float* sp = smu.sxn + srow * 36 + scol;
            *reinterpret_cast<float4*>(sp) = make_float4(outv[0], outv[1], outv[2], outv[3]);
            *reinterpret_cast<float4*>(sp + 4) =
                make_float4(outv[4], outv[5], outv[6], outv[7]);
            __syncthreads();
            const int so = tid >> 6;
            const int ilane = tid & 31;
            const float* xp = smu.sxn + blk_pre * 36;
            const uint32_t words[8] = {inj_r0.x, inj_r0.y, inj_r0.z, inj_r0.w,
                                       inj_r1.x, inj_r1.y, inj_r1.z, inj_r1.w};
            float d = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float4 xf = *reinterpret_cast<const float4*>(xp + k * 4);
                const uint32_t u = words[k];
                d = fmaf(xf.x, float(int(int8_t(u & 0xff))), d);
                d = fmaf(xf.y, float(int(int8_t((u >> 8) & 0xff))), d);
                d = fmaf(xf.z, float(int(int8_t((u >> 16) & 0xff))), d);
                d = fmaf(xf.w, float(int(int8_t(u >> 24))), d);
            }
            const float sc_i = __half2float(__ushort_as_half(inj_scale_raw));
            float vv = d * sc_i;
            vv += __shfl_xor_sync(0xffffffffu, vv, 16);
            vv += __shfl_xor_sync(0xffffffffu, vv, 8);
            vv += __shfl_xor_sync(0xffffffffu, vv, 4);
            vv += __shfl_xor_sync(0xffffffffu, vv, 2);
            vv += __shfl_xor_sync(0xffffffffu, vv, 1);
            if (ilane == 0)
                inj_part[(size_t(t) * kHC + so) * 8 + s * 2 + ((tid >> 5) & 1)] = vv;
            __syncthreads();
            if (tid == 0) red_add_release(&fctl[4]);
        }
    }

    // ---- Phase B: down split task (exact clone of hc_down_q8_kernel) ----
    // With 128 CTAs, shift the 96 down tasks onto CTAs ncn..ncn+95 so cnorm
    // CTAs never hold a down stream; the 96-CTA fallback keeps dtask = cta.
    const int dtask = (ncta >= ncn + 96) ? (cta - ncn) : cta;
    if (dtask >= 0 && dtask < 96) {
        const int tile = dtask & 15;
        const int split = dtask >> 4;
        const int ks = (split * kNB) / kHcDownSplits;
        const int ke = ((split + 1) * kNB) / kHcDownSplits;
        const size_t tile_base = size_t(tile) * size_t(kNB);
        uint4 wav[kHcDownMaxIter];
        uint32_t wsv[kHcDownMaxIter];
#pragma unroll
        for (int it = 0; it < kDownPre; ++it) {
            const int b = ks + warp + it * kHcDownWarps;
            if (b < ke) {
                const size_t idx = tile_base + size_t(b);
                wav[it] = hc_ld_cs_l2_v4(down_pack + idx * 32 + lane);
                wsv[it] = down_sc[idx * 8 + g];
            }
        }
        if (tid == 0) wait_ge_s32(&fctl[0], ncn);
        __syncthreads();
        float acc[kNT][4];
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt)
#pragma unroll
            for (int k = 0; k < 4; ++k) acc[nt][k] = 0.0f;
#pragma unroll
        for (int it = 0; it < kHcDownMaxIter; ++it) {
            if (it + kDownPre < kHcDownMaxIter) {
                const int itn = it + kDownPre;
                const int bn = ks + warp + itn * kHcDownWarps;
                if (bn < ke) {
                    const size_t idx = tile_base + size_t(bn);
                    wav[itn] = hc_ld_cs_l2_v4(down_pack + idx * 32 + lane);
                    wsv[itn] = down_sc[idx * 8 + g];
                }
            }
            const int b = ks + warp + it * kHcDownWarps;
            if (b < ke) {
                const uint4 av = wav[it];
                const uint32_t wsvr = wsv[it];
                const float2 ws = __half22float2(*reinterpret_cast<const __half2*>(&wsvr));
                const uint32_t a[4] = {av.x, av.y, av.z, av.w};
#pragma unroll
                for (int nt = 0; nt < kNT; ++nt) {
                    const uint2 bpv =
                        bpack[(size_t(nt) * size_t(kNB) + size_t(b)) * 32 + lane];
                    const float xs0 = bscale[size_t(b) * 16 + nt * 8 + t4 * 2];
                    const float xs1 = bscale[size_t(b) * 16 + nt * 8 + t4 * 2 + 1];
                    int32_t c[4] = {0, 0, 0, 0};
                    q4cuda::mma_m16n8k32_s8(c, a, bpv.x, bpv.y, c);
                    acc[nt][0] = fmaf(float(c[0]), ws.x * xs0, acc[nt][0]);
                    acc[nt][1] = fmaf(float(c[1]), ws.x * xs1, acc[nt][1]);
                    acc[nt][2] = fmaf(float(c[2]), ws.y * xs0, acc[nt][2]);
                    acc[nt][3] = fmaf(float(c[3]), ws.y * xs1, acc[nt][3]);
                }
            }
        }
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
            const int r0 = t4 * 2;
            const int n = nt * 8;
            smu.down[warp][n + r0][g] = acc[nt][0];
            smu.down[warp][n + r0 + 1][g] = acc[nt][1];
            smu.down[warp][n + r0][g + 8] = acc[nt][2];
            smu.down[warp][n + r0 + 1][g + 8] = acc[nt][3];
        }
        __syncthreads();
        float* split_dst =
            partial + size_t(tile * kHcDownSplits + split) * size_t(kOut);
        if (tid < kOut) {
            const int n = tid >> 4;
            const int r = tid & 15;
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < kHcDownWarps; ++w) v += smu.down[w][n][r];
            split_dst[tid] = v;
        }
        __syncthreads();
        if (tid == 0) {
            const int old = atom_add_acqrel(&tile_ctr[tile]);
            s_last = (old == kHcDownSplits - 1) ? 1 : 0;
        }
        __syncthreads();
        if (s_last) {
            if (tid < kOut) {
                const int n = tid >> 4;
                const int r = tid & 15;
                float v = 0.0f;
#pragma unroll
                for (int sp = 0; sp < kHcDownSplits; ++sp) {
                    const float* src =
                        partial + size_t(tile * kHcDownSplits + sp) * size_t(kOut);
                    v += __ldcg(src + tid);
                }
                const float z = v * 0.25f;
                lo[size_t(n) * kR + size_t(tile) * 16 + r] =
                    __fdividef(z, 1.0f + __expf(-z));
            }
            __syncthreads();
            if (tid == 0) {
                tile_ctr[tile] = 0;
                red_add_release(&fctl[1]);
            }
        }
    }

    // ---- Phase C: up col-tile task(s) (exact clone of hc_up_q8_kernel) ----
    {
        // No-down CTAs (only present with 128 CTAs) hold their up prefetch
        // until cnorm is done so the cnorm load phase stays DRAM-prioritized.
        if (cta >= ncn && !(dtask >= 0 && dtask < 96)) {
            if (tid == 0) wait_ge_s32(&fctl[0], ncn);
            __syncthreads();
        }
        uint4 u_wav[4];
        uint32_t u_wsc[4];
        {
            const int b0 = cta;
#pragma unroll
            for (int s = 0; s < kUpPre; ++s) {
                const int tile_row = s * kColTiles + b0;
                const size_t key = size_t(tile_row) * size_t(kLoNB) + size_t(warp);
                u_wav[s] = hc_ld_cs_l2_v4(up_pack + key * 32 + lane);
                u_wsc[s] = up_sc[key * 8 + g];
            }
        }
        if (tid == 0) wait_ge_s32(&fctl[1], 16);
        __syncthreads();
        for (int b = cta; b < kColTiles; b += ncta) {
            if (b != cta) {
#pragma unroll
                for (int s = 0; s < kUpPre; ++s) {
                    const int tile_row = s * kColTiles + b;
                    const size_t key = size_t(tile_row) * size_t(kLoNB) + size_t(warp);
                    u_wav[s] = hc_ld_cs_l2_v4(up_pack + key * 32 + lane);
                    u_wsc[s] = up_sc[key * 8 + g];
                }
            }
            const bool valid = g < TT;
            float4 x0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 x1 = x0;
            if (valid) {
                const float* p = lo + size_t(g) * size_t(kR) + size_t(warp) * 32 + size_t(t4) * 4;
                x0 = *reinterpret_cast<const float4*>(p);
                x1 = *reinterpret_cast<const float4*>(p + 16);
            }
            float mx = fmaxf(fmaxf(fabsf(x0.x), fabsf(x0.y)), fmaxf(fabsf(x0.z), fabsf(x0.w)));
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(x1.x), fabsf(x1.y)),
                                 fmaxf(fabsf(x1.z), fabsf(x1.w))));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
            const float sc = mx / 127.0f;
            auto pack4 = [&](const float4& v) -> uint32_t {
                int q0 = __float2int_rn(v.x * inv);
                int q1 = __float2int_rn(v.y * inv);
                int q2 = __float2int_rn(v.z * inv);
                int q3 = __float2int_rn(v.w * inv);
                q0 = max(-127, min(127, q0));
                q1 = max(-127, min(127, q1));
                q2 = max(-127, min(127, q2));
                q3 = max(-127, min(127, q3));
                return uint32_t(uint8_t(int8_t(q0))) |
                       (uint32_t(uint8_t(int8_t(q1))) << 8) |
                       (uint32_t(uint8_t(int8_t(q2))) << 16) |
                       (uint32_t(uint8_t(int8_t(q3))) << 24);
            };
            const uint32_t w0 = pack4(x0);
            const uint32_t w1 = pack4(x1);
            const uint2 bv = valid ? make_uint2(w0, w1) : make_uint2(0u, 0u);
            const float scv = valid ? sc : 0.0f;
            const float xs0 = __shfl_sync(0xffffffffu, scv, 8 * t4);
            const float xs1 = __shfl_sync(0xffffffffu, scv, 8 * t4 + 4);
            float accs[4][4];
#pragma unroll
            for (int s = 0; s < 4; ++s)
#pragma unroll
                for (int k = 0; k < 4; ++k) accs[s][k] = 0.0f;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                if (s + kUpPre < 4) {
                    const int sn = s + kUpPre;
                    const int tile_row = sn * kColTiles + b;
                    const size_t key = size_t(tile_row) * size_t(kLoNB) + size_t(warp);
                    u_wav[sn] = hc_ld_cs_l2_v4(up_pack + key * 32 + lane);
                    u_wsc[sn] = up_sc[key * 8 + g];
                }
                const float2 ws = __half22float2(*reinterpret_cast<const __half2*>(&u_wsc[s]));
                const uint32_t a[4] = {u_wav[s].x, u_wav[s].y, u_wav[s].z, u_wav[s].w};
                int32_t c[4] = {0, 0, 0, 0};
                q4cuda::mma_m16n8k32_s8(c, a, bv.x, bv.y, c);
                accs[s][0] = fmaf(float(c[0]), ws.x * xs0, accs[s][0]);
                accs[s][1] = fmaf(float(c[1]), ws.x * xs1, accs[s][1]);
                accs[s][2] = fmaf(float(c[2]), ws.y * xs0, accs[s][2]);
                accs[s][3] = fmaf(float(c[3]), ws.y * xs1, accs[s][3]);
            }
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int n0 = t4 * 2;
                smu.up[warp][s][n0][g] = accs[s][0];
                smu.up[warp][s][n0 + 1][g] = accs[s][1];
                smu.up[warp][s][n0][g + 8] = accs[s][2];
                smu.up[warp][s][n0 + 1][g + 8] = accs[s][3];
            }
            __syncthreads();
            if (tid < TT * 16) {
                const int n = tid >> 4;
                const int r = tid & 15;
                const int ec = b * 16 + r;
                float m = 0.0f;
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    float v = 0.0f;
#pragma unroll
                    for (int w = 0; w < 8; ++w) v += smu.up[w][s][n][r];
                    const float gt = __fdividef(1.0f, 1.0f + __expf(-v));
                    m = fmaf(gt, xn[size_t(n) * kH + size_t(s) * kE + ec], m);
                }
                mixed[size_t(n) * kE + ec] = 0.25f * m;
            }
            if (b == 0 && inj_part != nullptr) {
                if (tid == 0) wait_ge_s32(&fctl[4], ncn);
                __syncthreads();
                if (tid < TT * kHC) {
                    const int t = tid >> 2;
                    const int so = tid & 3;
                    float v = 0.0f;
#pragma unroll
                    for (int w = 0; w < 8; ++w) v += inj_part[(size_t(t) * kHC + so) * 8 + w];
                    const float z = v * 0.25f;
                    inj[size_t(t) * kHC + so] = __fdividef(2.0f, 1.0f + __expf(-z));
                }
            }
            if (b + ncta < kColTiles) __syncthreads();
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const int old = atomicAdd(&fctl[3], 1);
        if (old == ncta - 1) {
            fctl[0] = 0;
            fctl[1] = 0;
            fctl[2] = 0;
            fctl[3] = 0;
            fctl[4] = 0;
            __threadfence();
        }
    }
}


// ===========================================================================
// Phase 8F: SM-aware fused HC split-stream kernel for larger GPUs.
// Same persistent fused pipeline as hc_fused_q8_kernel, but phase C splits
// each up col-tile into 2 stream-pair tasks (256 tasks total) dynamically
// claimed by up to 256 co-resident CTAs. This keeps 82-SM (RTX 3090) and
// 128-SM (RTX 4090) GPUs at full occupancy; the 48-SM reference host keeps the classic
// 128-CTA kernel. Per-stream gate values are stored in gate_buf scratch and
// the 4-stream epilogue runs in fixed s=0..3 order, so outputs are bit-exact
// with hc_fused_q8_kernel.
// ===========================================================================
template <int TT>
__global__ void __launch_bounds__(256, 3) hc_fused_q8_split_kernel(
    float* __restrict__ res, const float* __restrict__ block_out,
    const float* __restrict__ prev_inj, const __half* __restrict__ norm_w,
    float* __restrict__ xn, uint2* __restrict__ bpack, float* __restrict__ bscale,
    const uint4* __restrict__ down_pack, const uint32_t* __restrict__ down_sc,
    const uint4* __restrict__ up_pack, const uint32_t* __restrict__ up_sc,
    const int8_t* __restrict__ inj_w, const uint16_t* __restrict__ inj_sc,
    float* __restrict__ lo, float* __restrict__ inj,
    float* __restrict__ inj_part, float* __restrict__ mixed,
    float* __restrict__ gate_buf) {
    static_assert(TT >= 1 && TT <= 8, "fused HC split mixer supports TT <= 8");
    constexpr int kNT = 1;
    constexpr int kNB = kH / 32;        // 256
    constexpr int kColTiles = kE / 16;  // 128
    constexpr int kLoNB = kR / 32;      // 8
    constexpr int kOut = kNT * 8 * 16;  // 128
    constexpr int kDownPre = 2;
    union SmemUnion {
        float up[8][2][kNT * 8][20];
        float down[kHcDownWarps][kNT * 8][16];
        float sxn[(kE / 32) * 36];
    };
    __shared__ __align__(16) SmemUnion smu;
    __shared__ float sh_red[kWarps + 1];
    __shared__ int s_last;
    __shared__ int s_task;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int cta = int(blockIdx.x);
    const int ncta = int(gridDim.x);
    const int ncn = TT * kHC;
    int* fctl = reinterpret_cast<int*>(gate_buf + 24576);
    int* tile_ctr = reinterpret_cast<int*>(gate_buf + 32768);
    int* up_ctr = reinterpret_cast<int*>(gate_buf + 32784);
    float* up_gates = gate_buf + 33024;
    float* partial = gate_buf;

    // ---- Phase A: cnorm task (exact clone of hc_combine_norm_q8_kernel) ----
    if (cta < ncn) {
        const int b = cta;
        const int t = b >> 2;
        const int s = b & 3;
        const int i0 = tid * 8;
        const size_t roff = size_t(t) * kH + size_t(s) * kE + i0;
        const uint4 nw = *reinterpret_cast<const uint4*>(norm_w + size_t(s) * kE + i0);
        float v[8];
        {
            const float4 a0 = *reinterpret_cast<const float4*>(res + roff);
            const float4 a1 = *reinterpret_cast<const float4*>(res + roff + 4);
            v[0] = a0.x; v[1] = a0.y; v[2] = a0.z; v[3] = a0.w;
            v[4] = a1.x; v[5] = a1.y; v[6] = a1.z; v[7] = a1.w;
        }
        if (block_out != nullptr) {
            const float p = prev_inj[size_t(t) * kHC + s];
            const size_t boff = size_t(t) * kE + i0;
            const float4 b0 = *reinterpret_cast<const float4*>(block_out + boff);
            const float4 b1 = *reinterpret_cast<const float4*>(block_out + boff + 4);
            v[0] = fmaf(b0.x, p, v[0]);
            v[1] = fmaf(b0.y, p, v[1]);
            v[2] = fmaf(b0.z, p, v[2]);
            v[3] = fmaf(b0.w, p, v[3]);
            v[4] = fmaf(b1.x, p, v[4]);
            v[5] = fmaf(b1.y, p, v[5]);
            v[6] = fmaf(b1.z, p, v[6]);
            v[7] = fmaf(b1.w, p, v[7]);
            *reinterpret_cast<float4*>(res + roff) = make_float4(v[0], v[1], v[2], v[3]);
            *reinterpret_cast<float4*>(res + roff + 4) = make_float4(v[4], v[5], v[6], v[7]);
        }
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) ss = fmaf(v[i], v[i], ss);
        const float total = block_sum(ss, sh_red);
        const float inv = rsqrtf(total / float(kE) + 1e-6f);
        const __half2* nh = reinterpret_cast<const __half2*>(&nw);
        float outv[8];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f = __half22float2(nh[k]);
            outv[2 * k] = v[2 * k] * inv * (1.0f + f.x);
            outv[2 * k + 1] = v[2 * k + 1] * inv * (1.0f + f.y);
        }
        float* op = xn + roff;
        *reinterpret_cast<float4*>(op) = make_float4(outv[0], outv[1], outv[2], outv[3]);
        *reinterpret_cast<float4*>(op + 4) = make_float4(outv[4], outv[5], outv[6], outv[7]);
        const int j = tid & 3;
        float mx = fmaxf(fmaxf(fabsf(outv[0]), fabsf(outv[1])),
                         fmaxf(fabsf(outv[2]), fabsf(outv[3])));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(outv[4]), fabsf(outv[5])),
                             fmaxf(fabsf(outv[6]), fabsf(outv[7]))));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float qinv = mx > 0.0f ? 127.0f / mx : 0.0f;
        const float sc = mx / 127.0f;
        auto pack4 = [&](const float* w) -> uint32_t {
            int q0 = __float2int_rn(w[0] * qinv);
            int q1 = __float2int_rn(w[1] * qinv);
            int q2 = __float2int_rn(w[2] * qinv);
            int q3 = __float2int_rn(w[3] * qinv);
            q0 = max(-127, min(127, q0));
            q1 = max(-127, min(127, q1));
            q2 = max(-127, min(127, q2));
            q3 = max(-127, min(127, q3));
            return uint32_t(uint8_t(int8_t(q0))) | (uint32_t(uint8_t(int8_t(q1))) << 8) |
                   (uint32_t(uint8_t(int8_t(q2))) << 16) |
                   (uint32_t(uint8_t(int8_t(q3))) << 24);
        };
        const uint32_t w_lo = pack4(outv);
        const uint32_t w_hi = pack4(outv + 4);
        const int grp = lane & ~3;
        const int srcA = grp + (j >> 1);
        const int srcB = grp + 2 + (j >> 1);
        const uint32_t alo = __shfl_sync(0xffffffffu, w_lo, srcA);
        const uint32_t ahi = __shfl_sync(0xffffffffu, w_hi, srcA);
        const uint32_t blo = __shfl_sync(0xffffffffu, w_lo, srcB);
        const uint32_t bhi = __shfl_sync(0xffffffffu, w_hi, srcB);
        const uint32_t qa = (j & 1) ? ahi : alo;
        const uint32_t qb = (j & 1) ? bhi : blo;
        const int b_glob = s * (kE / 32) + (tid >> 2);
        const int nt = t >> 3;
        const int gtok = t & 7;
        bpack[(size_t(nt) * size_t(kNB) + size_t(b_glob)) * 32 + size_t(gtok * 4 + j)] =
            make_uint2(qa, qb);
        if (j == 0) bscale[size_t(b_glob) * 16 + size_t(t)] = sc;
        // Release bpack/bscale/xn/res to the down phase before running the
        // inject dot (only the up epilogue consumes its partials).
        __syncthreads();
        if (tid == 0) red_add_release(&fctl[0]);
        if (inj_w != nullptr) {
            const int so_pre = tid >> 6;
            const int blk_pre = tid & 63;
            const int bglob_pre = s * (kE / 32) + blk_pre;
            const int8_t* wp = inj_w + size_t(so_pre) * kH + size_t(bglob_pre) * 32;
            const uint4 inj_r0 = *reinterpret_cast<const uint4*>(wp);
            const uint4 inj_r1 = *reinterpret_cast<const uint4*>(wp + 16);
            const uint16_t inj_scale_raw = inj_sc[size_t(so_pre) * (kH / 32) + bglob_pre];
            const int srow = tid >> 2;
            const int scol = (tid & 3) << 3;
            float* sp = smu.sxn + srow * 36 + scol;
            *reinterpret_cast<float4*>(sp) = make_float4(outv[0], outv[1], outv[2], outv[3]);
            *reinterpret_cast<float4*>(sp + 4) =
                make_float4(outv[4], outv[5], outv[6], outv[7]);
            __syncthreads();
            const int so = tid >> 6;
            const int ilane = tid & 31;
            const float* xp = smu.sxn + blk_pre * 36;
            const uint32_t words[8] = {inj_r0.x, inj_r0.y, inj_r0.z, inj_r0.w,
                                       inj_r1.x, inj_r1.y, inj_r1.z, inj_r1.w};
            float d = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float4 xf = *reinterpret_cast<const float4*>(xp + k * 4);
                const uint32_t u = words[k];
                d = fmaf(xf.x, float(int(int8_t(u & 0xff))), d);
                d = fmaf(xf.y, float(int(int8_t((u >> 8) & 0xff))), d);
                d = fmaf(xf.z, float(int(int8_t((u >> 16) & 0xff))), d);
                d = fmaf(xf.w, float(int(int8_t(u >> 24))), d);
            }
            const float sc_i = __half2float(__ushort_as_half(inj_scale_raw));
            float vv = d * sc_i;
            vv += __shfl_xor_sync(0xffffffffu, vv, 16);
            vv += __shfl_xor_sync(0xffffffffu, vv, 8);
            vv += __shfl_xor_sync(0xffffffffu, vv, 4);
            vv += __shfl_xor_sync(0xffffffffu, vv, 2);
            vv += __shfl_xor_sync(0xffffffffu, vv, 1);
            if (ilane == 0)
                inj_part[(size_t(t) * kHC + so) * 8 + s * 2 + ((tid >> 5) & 1)] = vv;
            __syncthreads();
            if (tid == 0) red_add_release(&fctl[4]);
        }
    }

    // ---- Phase B: down split task (exact clone of hc_down_q8_kernel) ----
    // With 128 CTAs, shift the 96 down tasks onto CTAs ncn..ncn+95 so cnorm
    // CTAs never hold a down stream; the 96-CTA fallback keeps dtask = cta.
    const int dtask = (ncta >= ncn + 96) ? (cta - ncn) : cta;
    if (dtask >= 0 && dtask < 96) {
        const int tile = dtask & 15;
        const int split = dtask >> 4;
        const int ks = (split * kNB) / kHcDownSplits;
        const int ke = ((split + 1) * kNB) / kHcDownSplits;
        const size_t tile_base = size_t(tile) * size_t(kNB);
        uint4 wav[kHcDownMaxIter];
        uint32_t wsv[kHcDownMaxIter];
#pragma unroll
        for (int it = 0; it < kDownPre; ++it) {
            const int b = ks + warp + it * kHcDownWarps;
            if (b < ke) {
                const size_t idx = tile_base + size_t(b);
                wav[it] = hc_ld_cs_l2_v4(down_pack + idx * 32 + lane);
                wsv[it] = down_sc[idx * 8 + g];
            }
        }
        if (tid == 0) wait_ge_s32(&fctl[0], ncn);
        __syncthreads();
        float acc[kNT][4];
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt)
#pragma unroll
            for (int k = 0; k < 4; ++k) acc[nt][k] = 0.0f;
#pragma unroll
        for (int it = 0; it < kHcDownMaxIter; ++it) {
            if (it + kDownPre < kHcDownMaxIter) {
                const int itn = it + kDownPre;
                const int bn = ks + warp + itn * kHcDownWarps;
                if (bn < ke) {
                    const size_t idx = tile_base + size_t(bn);
                    wav[itn] = hc_ld_cs_l2_v4(down_pack + idx * 32 + lane);
                    wsv[itn] = down_sc[idx * 8 + g];
                }
            }
            const int b = ks + warp + it * kHcDownWarps;
            if (b < ke) {
                const uint4 av = wav[it];
                const uint32_t wsvr = wsv[it];
                const float2 ws = __half22float2(*reinterpret_cast<const __half2*>(&wsvr));
                const uint32_t a[4] = {av.x, av.y, av.z, av.w};
#pragma unroll
                for (int nt = 0; nt < kNT; ++nt) {
                    const uint2 bpv =
                        bpack[(size_t(nt) * size_t(kNB) + size_t(b)) * 32 + lane];
                    const float xs0 = bscale[size_t(b) * 16 + nt * 8 + t4 * 2];
                    const float xs1 = bscale[size_t(b) * 16 + nt * 8 + t4 * 2 + 1];
                    int32_t c[4] = {0, 0, 0, 0};
                    q4cuda::mma_m16n8k32_s8(c, a, bpv.x, bpv.y, c);
                    acc[nt][0] = fmaf(float(c[0]), ws.x * xs0, acc[nt][0]);
                    acc[nt][1] = fmaf(float(c[1]), ws.x * xs1, acc[nt][1]);
                    acc[nt][2] = fmaf(float(c[2]), ws.y * xs0, acc[nt][2]);
                    acc[nt][3] = fmaf(float(c[3]), ws.y * xs1, acc[nt][3]);
                }
            }
        }
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
            const int r0 = t4 * 2;
            const int n = nt * 8;
            smu.down[warp][n + r0][g] = acc[nt][0];
            smu.down[warp][n + r0 + 1][g] = acc[nt][1];
            smu.down[warp][n + r0][g + 8] = acc[nt][2];
            smu.down[warp][n + r0 + 1][g + 8] = acc[nt][3];
        }
        __syncthreads();
        float* split_dst =
            partial + size_t(tile * kHcDownSplits + split) * size_t(kOut);
        if (tid < kOut) {
            const int n = tid >> 4;
            const int r = tid & 15;
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < kHcDownWarps; ++w) v += smu.down[w][n][r];
            split_dst[tid] = v;
        }
        __syncthreads();
        if (tid == 0) {
            const int old = atom_add_acqrel(&tile_ctr[tile]);
            s_last = (old == kHcDownSplits - 1) ? 1 : 0;
        }
        __syncthreads();
        if (s_last) {
            if (tid < kOut) {
                const int n = tid >> 4;
                const int r = tid & 15;
                float v = 0.0f;
#pragma unroll
                for (int sp = 0; sp < kHcDownSplits; ++sp) {
                    const float* src =
                        partial + size_t(tile * kHcDownSplits + sp) * size_t(kOut);
                    v += __ldcg(src + tid);
                }
                const float z = v * 0.25f;
                lo[size_t(n) * kR + size_t(tile) * 16 + r] =
                    __fdividef(z, 1.0f + __expf(-z));
            }
            __syncthreads();
            if (tid == 0) {
                tile_ctr[tile] = 0;
                red_add_release(&fctl[1]);
            }
        }
    }


    // ---- Phase C: dynamic stream-pair up tasks (256 tasks over ncta CTAs) ----
    if (tid == 0) wait_ge_s32(&fctl[1], 16);
    __syncthreads();
    int* up_next = fctl + 5;
    for (;;) {
        if (tid == 0) s_task = atomicAdd(up_next, 1);
        __syncthreads();
        const int task = s_task;
        if (task >= 2 * kColTiles) break;
        const int b = task >> 1;
        const int h = task & 1;
        uint4 u_wav[2];
        uint32_t u_wsc[2];
#pragma unroll
        for (int s2 = 0; s2 < 2; ++s2) {
            const int srow = 2 * h + s2;
            const int tile_row = srow * kColTiles + b;
            const size_t key = size_t(tile_row) * size_t(kLoNB) + size_t(warp);
            u_wav[s2] = hc_ld_cs_l2_v4(up_pack + key * 32 + lane);
            u_wsc[s2] = up_sc[key * 8 + g];
        }
        const bool valid = g < TT;
        float4 x0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 x1 = x0;
        if (valid) {
            const float* p = lo + size_t(g) * size_t(kR) + size_t(warp) * 32 + size_t(t4) * 4;
            x0 = *reinterpret_cast<const float4*>(p);
            x1 = *reinterpret_cast<const float4*>(p + 16);
        }
        float mx = fmaxf(fmaxf(fabsf(x0.x), fabsf(x0.y)), fmaxf(fabsf(x0.z), fabsf(x0.w)));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(x1.x), fabsf(x1.y)),
                             fmaxf(fabsf(x1.z), fabsf(x1.w))));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
        const float sc = mx / 127.0f;
        auto pack4 = [&](const float4& v) -> uint32_t {
            int q0 = __float2int_rn(v.x * inv);
            int q1 = __float2int_rn(v.y * inv);
            int q2 = __float2int_rn(v.z * inv);
            int q3 = __float2int_rn(v.w * inv);
            q0 = max(-127, min(127, q0));
            q1 = max(-127, min(127, q1));
            q2 = max(-127, min(127, q2));
            q3 = max(-127, min(127, q3));
            return uint32_t(uint8_t(int8_t(q0))) |
                   (uint32_t(uint8_t(int8_t(q1))) << 8) |
                   (uint32_t(uint8_t(int8_t(q2))) << 16) |
                   (uint32_t(uint8_t(int8_t(q3))) << 24);
        };
        const uint32_t w0 = pack4(x0);
        const uint32_t w1 = pack4(x1);
        const uint2 bv = valid ? make_uint2(w0, w1) : make_uint2(0u, 0u);
        const float scv = valid ? sc : 0.0f;
        const float xs0 = __shfl_sync(0xffffffffu, scv, 8 * t4);
        const float xs1 = __shfl_sync(0xffffffffu, scv, 8 * t4 + 4);
        float accs[2][4];
#pragma unroll
        for (int s2 = 0; s2 < 2; ++s2) {
            const float2 ws = __half22float2(*reinterpret_cast<const __half2*>(&u_wsc[s2]));
            const uint32_t a[4] = {u_wav[s2].x, u_wav[s2].y, u_wav[s2].z, u_wav[s2].w};
            int32_t c[4] = {0, 0, 0, 0};
            q4cuda::mma_m16n8k32_s8(c, a, bv.x, bv.y, c);
            accs[s2][0] = fmaf(float(c[0]), ws.x * xs0, 0.0f);
            accs[s2][1] = fmaf(float(c[1]), ws.x * xs1, 0.0f);
            accs[s2][2] = fmaf(float(c[2]), ws.y * xs0, 0.0f);
            accs[s2][3] = fmaf(float(c[3]), ws.y * xs1, 0.0f);
        }
#pragma unroll
        for (int s2 = 0; s2 < 2; ++s2) {
            const int n0 = t4 * 2;
            smu.up[warp][s2][n0][g] = accs[s2][0];
            smu.up[warp][s2][n0 + 1][g] = accs[s2][1];
            smu.up[warp][s2][n0][g + 8] = accs[s2][2];
            smu.up[warp][s2][n0 + 1][g + 8] = accs[s2][3];
        }
        __syncthreads();
        if (tid < TT * 16) {
            const int n = tid >> 4;
            const int r = tid & 15;
#pragma unroll
            for (int s2 = 0; s2 < 2; ++s2) {
                float v = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) v += smu.up[w][s2][n][r];
                const float gt = __fdividef(1.0f, 1.0f + __expf(-v));
                up_gates[(size_t(b) * 4 + size_t(2 * h + s2)) * size_t(TT * 16) +
                         size_t(n) * 16 + size_t(r)] = gt;
            }
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const int old = atom_add_acqrel(&up_ctr[b]);
            s_last = (old == 1) ? 1 : 0;
        }
        __syncthreads();
        if (s_last) {
            if (tid < TT * 16) {
                const int n = tid >> 4;
                const int r = tid & 15;
                const int ec = b * 16 + r;
                float m = 0.0f;
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const float gt =
                        up_gates[(size_t(b) * 4 + size_t(s)) * size_t(TT * 16) +
                                 size_t(n) * 16 + size_t(r)];
                    m = fmaf(gt, xn[size_t(n) * kH + size_t(s) * kE + ec], m);
                }
                mixed[size_t(n) * kE + ec] = 0.25f * m;
            }
            __syncthreads();
            if (tid == 0) up_ctr[b] = 0;
        }
        if (b == 0 && h == 0 && inj_part != nullptr) {
            if (tid == 0) wait_ge_s32(&fctl[4], ncn);
            __syncthreads();
            if (tid < TT * kHC) {
                const int t = tid >> 2;
                const int so = tid & 3;
                float v = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) v += inj_part[(size_t(t) * kHC + so) * 8 + w];
                const float z = v * 0.25f;
                inj[size_t(t) * kHC + so] = __fdividef(2.0f, 1.0f + __expf(-z));
            }
        }
        __syncthreads();
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const int old = atomicAdd(&fctl[3], 1);
        if (old == ncta - 1) {
            fctl[0] = 0;
            fctl[1] = 0;
            fctl[2] = 0;
            fctl[3] = 0;
            fctl[4] = 0;
            fctl[5] = 0;
            __threadfence();
        }
    }
}

// Host-side co-residency check for the fused kernel (cached per TT): 128 CTAs
// (one per up col tile) when occupancy >= 3 blocks/SM on 48 SMs, else 96
// (one per down split task), else 0 -> fall back to the 3-kernel path.
template <int TT>
int hc_fused_grid() {
    static const int nc = []() {
        int occ = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, hc_fused_q8_kernel<TT>, kThreads, 0);
        int dev = 0, sms = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        const long cap = long(occ) * long(sms);
        if (cap >= 128) return 128;
        if (cap >= 96) return 96;
        return 0;
    }();
    return nc;
}

// Phase 8F: SM-aware split-stream fused grid selection.
// Enabled automatically on >= 64-SM GPUs (RTX 3090/4090/...) and can be
// forced for testing with Q4_HC_SPLIT=1 (Q4_HC_SPLIT=0 forces classic).
// The 48-SM reference host default keeps hc_fused_grid() (exact 128-CTA P8E path).
template <int TT>
int hc_fused_split_grid() {
    static const int nc = []() {
        const char* e = std::getenv("Q4_HC_SPLIT");
        const bool force_on = e && e[0] == '1';
        const bool force_off = e && e[0] == '0';
        if (force_off) return 0;
        int occ = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, hc_fused_q8_split_kernel<TT>,
                                                      kThreads, 0);
        int dev = 0, sms = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        if (!force_on && sms < 64) return 0;
        const long cap = long(occ) * long(sms);
        const int ncn = TT * kHC;
        if (cap < long(ncn + 96)) return 0;
        if (cap > 256) return 256;  // 256 up stream-pair tasks
        return int(cap);
    }();
    return nc;
}

// P5B-4: HC down/up packed Q8_0 dispatch (locked Q8_0; inject stays row-major).
// P5H-1: down is split-K 16 tiles x 6 splits = 96 CTAs (2/SM). Scratch views
// into ctx.gate_buf (unused in the decode T<=16 path): partials at offset 0
// ([16 tiles][6 splits][kNT*8][16] <= 96 KiB) and per-tile counters at
// +32768 floats (zero-initialized at scratch init, reset by the last CTA).
template <int TT>
void launch_hc_down(GpuHcContext& ctx, cudaStream_t stream) {
    float* partial = ctx.gate_buf;
    int* counters = reinterpret_cast<int*>(ctx.gate_buf + 32768);
    hc_down_q8_kernel<TT><<<dim3(kR / 16, kHcDownSplits), 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(ctx.down_w),
        reinterpret_cast<const uint32_t*>(ctx.down_sc), ctx.bpack, ctx.bscale, ctx.lo,
        partial, counters);
}

template <int TT>
void launch_hc_up(GpuHcContext& ctx, float* mixed, cudaStream_t stream) {
    const float* ipart = (ctx.inject_w != nullptr) ? ctx.partial : nullptr;
    hc_up_q8_kernel<TT><<<kE / 16, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(ctx.up_w),
        reinterpret_cast<const uint32_t*>(ctx.up_sc), ctx.bpack, ctx.bscale, ctx.lo, ctx.xn,
        ipart, ctx.inj, mixed);
}

template <int TT>
void launch_mix_combine(GpuHcContext& ctx, float* res_io, const float* block_out,
                        const float* prev_inj, float* mixed, cudaStream_t stream) {
    if constexpr (TT <= 8) {
        static const bool fused_enabled = []() {
            const char* e = std::getenv("Q4_HC_FUSED");
            return !(e && e[0] == '0');
        }();
        const int split_nc = fused_enabled ? hc_fused_split_grid<TT>() : 0;
        if (split_nc > 0) {
            subprof_begin("hc.fused_split", stream);
            float* ipart = (ctx.inject_w != nullptr) ? ctx.partial : nullptr;
            hc_fused_q8_split_kernel<TT><<<split_nc, kThreads, 0, stream>>>(
                res_io, block_out, prev_inj, ctx.norm, ctx.xn, ctx.bpack, ctx.bscale,
                reinterpret_cast<const uint4*>(ctx.down_w),
                reinterpret_cast<const uint32_t*>(ctx.down_sc),
                reinterpret_cast<const uint4*>(ctx.up_w),
                reinterpret_cast<const uint32_t*>(ctx.up_sc), ctx.inject_w, ctx.inject_sc,
                ctx.lo, ctx.inj, ipart, mixed, ctx.gate_buf);
            subprof_end("hc.fused_split", stream);
            return;
        }
        const int nc = fused_enabled ? hc_fused_grid<TT>() : 0;
        if (nc > 0) {
            subprof_begin("hc.fused", stream);
            float* ipart = (ctx.inject_w != nullptr) ? ctx.partial : nullptr;
            hc_fused_q8_kernel<TT><<<nc, kThreads, 0, stream>>>(
                res_io, block_out, prev_inj, ctx.norm, ctx.xn, ctx.bpack, ctx.bscale,
                reinterpret_cast<const uint4*>(ctx.down_w),
                reinterpret_cast<const uint32_t*>(ctx.down_sc),
                reinterpret_cast<const uint4*>(ctx.up_w),
                reinterpret_cast<const uint32_t*>(ctx.up_sc), ctx.inject_w, ctx.inject_sc,
                ctx.lo, ctx.inj, ipart, mixed, ctx.gate_buf);
            subprof_end("hc.fused", stream);
            return;
        }
    }
    subprof_begin("hc.cnorm", stream);
    const float* inj_part = (ctx.inject_w != nullptr) ? ctx.partial : nullptr;
    hc_combine_norm_q8_kernel<TT><<<TT * kHC, kThreads, 0, stream>>>(
        res_io, block_out, prev_inj, ctx.norm, ctx.xn, ctx.bpack, ctx.bscale,
        ctx.inject_w, ctx.inject_sc, const_cast<float*>(inj_part));
    subprof_end("hc.cnorm", stream);
    subprof_begin("hc.down", stream);
    launch_hc_down<TT>(ctx, stream);
    subprof_end("hc.down", stream);
    if constexpr (TT > 8) {
        subprof_begin("hc.quantize_lo", stream);
        q8_quantize_packed_launch(ctx.lo, TT, kR, ctx.bpack, ctx.bscale, stream);
        subprof_end("hc.quantize_lo", stream);
    }
    subprof_begin("hc.up", stream);
    launch_hc_up<TT>(ctx, mixed, stream);
    subprof_end("hc.up", stream);
}

template <int TT>
void launch_combine_only(GpuHcContext& ctx, const float* res, const float* block_out,
                         float* res_new, cudaStream_t stream) {
    hc_combine_kernel<TT><<<TT * kHC, kThreads, 0, stream>>>(res, block_out, ctx.inj, res_new);
}

}  // namespace

bool hc_gpu_scratch_init(GpuHcContext& ctx, int Tmax, cudaStream_t stream, std::string& err) {
    (void)stream;
    try {
        if (Tmax < 1 || Tmax > 16) throw std::runtime_error("hc scratch Tmax out of range");
        ctx.R = kR; ctx.E = kE; ctx.HC = kHC; ctx.Tmax = Tmax;
        cudaMalloc(&ctx.xn, size_t(Tmax) * kH * sizeof(float));
        cudaMalloc(&ctx.lo, size_t(Tmax) * kR * sizeof(float));
        cudaMalloc(&ctx.inj, size_t(Tmax) * kHC * sizeof(float));
        // P5H-1: gate_buf also backs split-K down partials (<=24576 floats)
        // and 16 per-tile counters at +32768 floats. Phase 8F split-stream up
        // scratch: 128 up-tile counters at +32784 and up gate values at +33024
        // (65536 floats max) -> need >= 98560 floats (Tmax=16 already allocates
        // 131072, so zero extra VRAM for the production engine; smaller Tmax
        // test contexts grow only ~128 KiB).
        const size_t need = size_t(Tmax) * kH;
        const size_t gate_floats = need > 98560 ? need : 98560;
        cudaMalloc(&ctx.gate_buf, gate_floats * sizeof(float));
        cudaMalloc(&ctx.partial, size_t(Tmax) * kR * sizeof(float));
        cudaMalloc(&ctx.bpack, size_t(2) * size_t(kH / 32) * 32 * sizeof(uint2));
        cudaMalloc(&ctx.bscale, size_t(kH / 32) * 16 * sizeof(float));
        // P5H-1: zero the split-K down per-tile counters (reused gate_buf).
        if (ctx.gate_buf != nullptr &&
            cudaMemset(ctx.gate_buf, 0, 33024 * sizeof(float)) != cudaSuccess)
            throw std::runtime_error("hc_gpu_scratch_init gate_buf memset failed");
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        return false;
    }
}

void hc_gpu_scratch_free(GpuHcContext& ctx) {
    cudaFree(ctx.xn); ctx.xn = nullptr;
    cudaFree(ctx.lo); ctx.lo = nullptr;
    cudaFree(ctx.inj); ctx.inj = nullptr;
    cudaFree(ctx.gate_buf); ctx.gate_buf = nullptr;
    cudaFree(ctx.partial); ctx.partial = nullptr;
    cudaFree(ctx.bpack); ctx.bpack = nullptr;
    cudaFree(ctx.bscale); ctx.bscale = nullptr;
}

bool hc_gpu_init(GpuHcContext& ctx, const HcHost& hc, cudaStream_t stream, std::string& err) {
    try {
        if (!hc_gpu_scratch_init(ctx, 16, stream, err)) return false;
        ctx.down_w = nullptr; ctx.down_sc = nullptr;
        ctx.up_w = nullptr; ctx.up_sc = nullptr;
        ctx.inject_w = nullptr; ctx.inject_sc = nullptr;
        ctx.norm = nullptr;
        const int Rs = Qwen4Config::kHcRank;
        const int Hs = Qwen4Config::kFullDim;
        auto upload_q8 = [&](const uint16_t* src, int O, int I, bool packed, const int8_t*& dw,
                             const uint16_t*& dsc) {
            std::vector<int8_t> hw(size_t(O) * size_t(I));
            std::vector<uint16_t> hs(size_t(O) * size_t(I / 32));
            quantize_f16_matrix_to_q8_host(src, O, I, hw.data(), hs.data(), packed);
            void* pw = nullptr;
            void* ps = nullptr;
            if (cudaMalloc(&pw, hw.size()) != cudaSuccess ||
                cudaMalloc(&ps, hs.size() * 2) != cudaSuccess) {
                err = "hc_gpu_init Q8 weight alloc failed";
                return false;
            }
            if (cudaMemcpyAsync(pw, hw.data(), hw.size(), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                cudaMemcpyAsync(ps, hs.data(), hs.size() * 2, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                err = "hc_gpu_init Q8 weight upload failed";
                return false;
            }
            dw = reinterpret_cast<const int8_t*>(pw);
            dsc = reinterpret_cast<const uint16_t*>(ps);
            return true;
        };
        if (!upload_q8(hc.down, Rs, Hs, true, ctx.down_w, ctx.down_sc)) return false;
        if (!upload_q8(hc.up, Hs, Rs, true, ctx.up_w, ctx.up_sc)) return false;
        if (hc.inject) {
            if (!upload_q8(hc.inject, kHC, Hs, false, ctx.inject_w, ctx.inject_sc)) return false;
        }
        __half* nm = nullptr;
        if (cudaMalloc(&nm, size_t(Hs) * sizeof(__half)) != cudaSuccess) {
            err = "hc_gpu_init norm alloc failed";
            return false;
        }
        if (cudaMemcpyAsync(nm, hc.norm, size_t(Hs) * sizeof(__half), cudaMemcpyHostToDevice,
                            stream) != cudaSuccess) {
            err = "hc_gpu_init norm upload failed";
            return false;
        }
        ctx.norm = nm;
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        return false;
    }
}

void hc_gpu_free(GpuHcContext& ctx) {
    if (ctx.down_w) cudaFree(const_cast<int8_t*>(ctx.down_w));
    if (ctx.down_sc) cudaFree(const_cast<uint16_t*>(ctx.down_sc));
    if (ctx.up_w) cudaFree(const_cast<int8_t*>(ctx.up_w));
    if (ctx.up_sc) cudaFree(const_cast<uint16_t*>(ctx.up_sc));
    if (ctx.inject_w) cudaFree(const_cast<int8_t*>(ctx.inject_w));
    if (ctx.inject_sc) cudaFree(const_cast<uint16_t*>(ctx.inject_sc));
    if (ctx.norm) cudaFree(const_cast<__half*>(ctx.norm));
    ctx.down_w = nullptr; ctx.down_sc = nullptr;
    ctx.up_w = nullptr; ctx.up_sc = nullptr;
    ctx.inject_w = nullptr; ctx.inject_sc = nullptr;
    ctx.norm = nullptr;
    hc_gpu_scratch_free(ctx);
}

void hc_gpu_launch(GpuHcContext& ctx, const float* res_dev, const float* block_out_dev,
                   int T, float* mixed_dev, float* res_new_dev,
                   float* xn_out_dev, float* inj_out_dev, cudaStream_t stream) {
    (void)ctx; (void)res_dev; (void)block_out_dev; (void)T; (void)mixed_dev; (void)res_new_dev;
    (void)xn_out_dev; (void)inj_out_dev; (void)stream;
    std::fprintf(stderr, "hc_gpu_launch legacy path removed in P2d; use mix_combine_launch\n");
    std::abort();
}

void hc_gpu_mix_launch(GpuHcContext& ctx, const float* res_dev, int T, float* mixed_dev,
                       cudaStream_t stream) {
    switch (T) {
        case 1: launch_mix_combine<1>(ctx, const_cast<float*>(res_dev), nullptr, nullptr, mixed_dev, stream); break;
        case 2: launch_mix_combine<2>(ctx, const_cast<float*>(res_dev), nullptr, nullptr, mixed_dev, stream); break;
        case 3: launch_mix_combine<3>(ctx, const_cast<float*>(res_dev), nullptr, nullptr, mixed_dev, stream); break;
        case 4: launch_mix_combine<4>(ctx, const_cast<float*>(res_dev), nullptr, nullptr, mixed_dev, stream); break;
        case 5: launch_mix_combine<5>(ctx, const_cast<float*>(res_dev), nullptr, nullptr, mixed_dev, stream); break;
        case 6: launch_mix_combine<6>(ctx, const_cast<float*>(res_dev), nullptr, nullptr, mixed_dev, stream); break;
        case 7: launch_mix_combine<7>(ctx, const_cast<float*>(res_dev), nullptr, nullptr, mixed_dev, stream); break;
        case 8: launch_mix_combine<8>(ctx, const_cast<float*>(res_dev), nullptr, nullptr, mixed_dev, stream); break;
        case 9: launch_mix_combine<9>(ctx, const_cast<float*>(res_dev), nullptr, nullptr, mixed_dev, stream); break;
        case 10: launch_mix_combine<10>(ctx, const_cast<float*>(res_dev), nullptr, nullptr, mixed_dev, stream); break;
        case 11: launch_mix_combine<11>(ctx, const_cast<float*>(res_dev), nullptr, nullptr, mixed_dev, stream); break;
        case 12: launch_mix_combine<12>(ctx, const_cast<float*>(res_dev), nullptr, nullptr, mixed_dev, stream); break;
        case 13: launch_mix_combine<13>(ctx, const_cast<float*>(res_dev), nullptr, nullptr, mixed_dev, stream); break;
        case 14: launch_mix_combine<14>(ctx, const_cast<float*>(res_dev), nullptr, nullptr, mixed_dev, stream); break;
        case 15: launch_mix_combine<15>(ctx, const_cast<float*>(res_dev), nullptr, nullptr, mixed_dev, stream); break;
        case 16: launch_mix_combine<16>(ctx, const_cast<float*>(res_dev), nullptr, nullptr, mixed_dev, stream); break;
        default: break;
    }
}

void hc_gpu_mix_combine_launch(GpuHcContext& ctx, float* res_io, const float* block_out,
                               const float* prev_inj, int T, float* mixed,
                               cudaStream_t stream) {
    switch (T) {
        case 1: launch_mix_combine<1>(ctx, res_io, block_out, prev_inj, mixed, stream); break;
        case 2: launch_mix_combine<2>(ctx, res_io, block_out, prev_inj, mixed, stream); break;
        case 3: launch_mix_combine<3>(ctx, res_io, block_out, prev_inj, mixed, stream); break;
        case 4: launch_mix_combine<4>(ctx, res_io, block_out, prev_inj, mixed, stream); break;
        case 5: launch_mix_combine<5>(ctx, res_io, block_out, prev_inj, mixed, stream); break;
        case 6: launch_mix_combine<6>(ctx, res_io, block_out, prev_inj, mixed, stream); break;
        case 7: launch_mix_combine<7>(ctx, res_io, block_out, prev_inj, mixed, stream); break;
        case 8: launch_mix_combine<8>(ctx, res_io, block_out, prev_inj, mixed, stream); break;
        case 9: launch_mix_combine<9>(ctx, res_io, block_out, prev_inj, mixed, stream); break;
        case 10: launch_mix_combine<10>(ctx, res_io, block_out, prev_inj, mixed, stream); break;
        case 11: launch_mix_combine<11>(ctx, res_io, block_out, prev_inj, mixed, stream); break;
        case 12: launch_mix_combine<12>(ctx, res_io, block_out, prev_inj, mixed, stream); break;
        case 13: launch_mix_combine<13>(ctx, res_io, block_out, prev_inj, mixed, stream); break;
        case 14: launch_mix_combine<14>(ctx, res_io, block_out, prev_inj, mixed, stream); break;
        case 15: launch_mix_combine<15>(ctx, res_io, block_out, prev_inj, mixed, stream); break;
        case 16: launch_mix_combine<16>(ctx, res_io, block_out, prev_inj, mixed, stream); break;
        default: break;
    }
}

void hc_gpu_combine_launch(GpuHcContext& ctx, const float* res_dev, const float* block_out_dev,
                           int T, float* res_new_dev, cudaStream_t stream) {
    switch (T) {
        case 1: launch_combine_only<1>(ctx, res_dev, block_out_dev, res_new_dev, stream); break;
        case 2: launch_combine_only<2>(ctx, res_dev, block_out_dev, res_new_dev, stream); break;
        case 3: launch_combine_only<3>(ctx, res_dev, block_out_dev, res_new_dev, stream); break;
        case 4: launch_combine_only<4>(ctx, res_dev, block_out_dev, res_new_dev, stream); break;
        case 5: launch_combine_only<5>(ctx, res_dev, block_out_dev, res_new_dev, stream); break;
        case 6: launch_combine_only<6>(ctx, res_dev, block_out_dev, res_new_dev, stream); break;
        case 7: launch_combine_only<7>(ctx, res_dev, block_out_dev, res_new_dev, stream); break;
        case 8: launch_combine_only<8>(ctx, res_dev, block_out_dev, res_new_dev, stream); break;
        case 9: launch_combine_only<9>(ctx, res_dev, block_out_dev, res_new_dev, stream); break;
        case 10: launch_combine_only<10>(ctx, res_dev, block_out_dev, res_new_dev, stream); break;
        case 11: launch_combine_only<11>(ctx, res_dev, block_out_dev, res_new_dev, stream); break;
        case 12: launch_combine_only<12>(ctx, res_dev, block_out_dev, res_new_dev, stream); break;
        case 13: launch_combine_only<13>(ctx, res_dev, block_out_dev, res_new_dev, stream); break;
        case 14: launch_combine_only<14>(ctx, res_dev, block_out_dev, res_new_dev, stream); break;
        case 15: launch_combine_only<15>(ctx, res_dev, block_out_dev, res_new_dev, stream); break;
        case 16: launch_combine_only<16>(ctx, res_dev, block_out_dev, res_new_dev, stream); break;
        default: break;
    }
}

// ===========================================================================
// Phase 5C-2: large-M chunked prefill HC mixer kernels
// ===========================================================================
namespace {

__global__ void __launch_bounds__(256) hc_combine_norm_q8_prefill_kernel(
    float* __restrict__ res, const float* __restrict__ block_out,
    const float* __restrict__ prev_inj, const __half* __restrict__ norm_w,
    float* __restrict__ xn, uint2* __restrict__ bpack, float* __restrict__ bscale, int M,
    int Mmax, const int8_t* __restrict__ inj_w, const uint16_t* __restrict__ inj_sc,
    float* __restrict__ inj_part) {
    __shared__ float sh[kWarps + 1];
    // P13K: padded 64x33 tile (bank-conflict-free stores and chain reads) for
    // the exact 32-element inject block-dot chains; each block owns one
    // (t, stream), so it produces the two 32-block tree partials of that
    // stream for all 4 inject outputs.
    __shared__ float s_xn[64 * 33];
    const int b = blockIdx.x;
    const int t = b >> 2;
    const int s = b & 3;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int i0 = tid * 8;
    const size_t roff = size_t(t) * kH + size_t(s) * kE + i0;
    float v[8];
    {
        const float4 a0 = *reinterpret_cast<const float4*>(res + roff);
        const float4 a1 = *reinterpret_cast<const float4*>(res + roff + 4);
        v[0] = a0.x; v[1] = a0.y; v[2] = a0.z; v[3] = a0.w;
        v[4] = a1.x; v[5] = a1.y; v[6] = a1.z; v[7] = a1.w;
    }
    if (block_out != nullptr) {
        const float p = prev_inj[size_t(t) * kHC + s];
        const size_t boff = size_t(t) * kE + i0;
        const float4 b0 = *reinterpret_cast<const float4*>(block_out + boff);
        const float4 b1 = *reinterpret_cast<const float4*>(block_out + boff + 4);
        v[0] = fmaf(b0.x, p, v[0]);
        v[1] = fmaf(b0.y, p, v[1]);
        v[2] = fmaf(b0.z, p, v[2]);
        v[3] = fmaf(b0.w, p, v[3]);
        v[4] = fmaf(b1.x, p, v[4]);
        v[5] = fmaf(b1.y, p, v[5]);
        v[6] = fmaf(b1.z, p, v[6]);
        v[7] = fmaf(b1.w, p, v[7]);
        *reinterpret_cast<float4*>(res + roff) = make_float4(v[0], v[1], v[2], v[3]);
        *reinterpret_cast<float4*>(res + roff + 4) = make_float4(v[4], v[5], v[6], v[7]);
    }
    // P5L-3B: prefetch the norm weight slice before the block reduction so
    // its latency overlaps the RMSNorm sum (same math; decode P5G-1 order).
    const uint4 nw = *reinterpret_cast<const uint4*>(norm_w + size_t(s) * kE + i0);
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss = fmaf(v[i], v[i], ss);
    float wsum = warp_sum(ss);
    if (lane == 0) sh[warp] = wsum;
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int i = 0; i < kWarps; ++i) total += sh[i];
    const float inv = rsqrtf(total / float(kE) + 1e-6f);
    const __half2* nh = reinterpret_cast<const __half2*>(&nw);
    float outv[8];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float2 f = __half22float2(nh[k]);
        outv[2 * k] = v[2 * k] * inv * (1.0f + f.x);
        outv[2 * k + 1] = v[2 * k + 1] * inv * (1.0f + f.y);
    }
    float* op = xn + roff;
    *reinterpret_cast<float4*>(op) = make_float4(outv[0], outv[1], outv[2], outv[3]);
    *reinterpret_cast<float4*>(op + 4) = make_float4(outv[4], outv[5], outv[6], outv[7]);
    constexpr int kNB = kH / 32;
    const int j = tid & 3;
    float mx = fmaxf(fmaxf(fabsf(outv[0]), fabsf(outv[1])), fmaxf(fabsf(outv[2]), fabsf(outv[3])));
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(outv[4]), fabsf(outv[5])),
                         fmaxf(fabsf(outv[6]), fabsf(outv[7]))));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    const float qinv = mx > 0.0f ? 127.0f / mx : 0.0f;
    const float sc = mx / 127.0f;
    auto pack4 = [&](const float* w) -> uint32_t {
        int q0 = __float2int_rn(w[0] * qinv);
        int q1 = __float2int_rn(w[1] * qinv);
        int q2 = __float2int_rn(w[2] * qinv);
        int q3 = __float2int_rn(w[3] * qinv);
        q0 = max(-127, min(127, q0));
        q1 = max(-127, min(127, q1));
        q2 = max(-127, min(127, q2));
        q3 = max(-127, min(127, q3));
        return uint32_t(uint8_t(int8_t(q0))) | (uint32_t(uint8_t(int8_t(q1))) << 8) |
               (uint32_t(uint8_t(int8_t(q2))) << 16) |
               (uint32_t(uint8_t(int8_t(q3))) << 24);
    };
    const uint32_t w_lo = pack4(outv);
    const uint32_t w_hi = pack4(outv + 4);
    const int grp = lane & ~3;
    const int srcA = grp + (j >> 1);
    const int srcB = grp + 2 + (j >> 1);
    const uint32_t alo = __shfl_sync(0xffffffffu, w_lo, srcA);
    const uint32_t ahi = __shfl_sync(0xffffffffu, w_hi, srcA);
    const uint32_t blo = __shfl_sync(0xffffffffu, w_lo, srcB);
    const uint32_t bhi = __shfl_sync(0xffffffffu, w_hi, srcB);
    const uint32_t qa = (j & 1) ? ahi : alo;
    const uint32_t qb = (j & 1) ? bhi : blo;
    const int b_glob = s * (kE / 32) + (tid >> 2);
    const int nt = t >> 3;
    const int gtok = t & 7;
    bpack[(size_t(nt) * size_t(kNB) + size_t(b_glob)) * 32 + size_t(gtok * 4 + j)] =
        make_uint2(qa, qb);
    if (j == 0) bscale[size_t(b_glob) * size_t(Mmax) + size_t(t)] = sc;
    if (inj_w != nullptr) {
        // Store the normalized stream slice to shared (64 blocks of 32 padded
        // to stride 33) and evaluate the exact sequential 32-element fmaf
        // chains: thread tid -> (so = tid>>6, blk = tid&63); warp w maps to
        // (so = w>>1, half = w&1) so the xor-butterfly over 32 consecutive
        // blocks is exactly one warp of the baseline inject tree.
        const int bsh = tid >> 2;
        const int jsh = (tid & 3) * 8;
        float* sp = s_xn + bsh * 33 + jsh;
#pragma unroll
        for (int k = 0; k < 8; ++k) sp[k] = outv[k];
        __syncthreads();
        const int so = tid >> 6;
        const int blk = tid & 63;
        const int8_t* wp = inj_w + size_t(so) * kH + size_t(s) * kE + blk * 32;
        const uint4 r0 = *reinterpret_cast<const uint4*>(wp);
        const uint4 r1 = *reinterpret_cast<const uint4*>(wp + 16);
        const uint32_t words[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
        const float* xb = s_xn + blk * 33;
        float d = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t u = words[k];
            d = fmaf(xb[4 * k + 0], float(int(int8_t(u & 0xff))), d);
            d = fmaf(xb[4 * k + 1], float(int(int8_t((u >> 8) & 0xff))), d);
            d = fmaf(xb[4 * k + 2], float(int(int8_t((u >> 16) & 0xff))), d);
            d = fmaf(xb[4 * k + 3], float(int(int8_t(u >> 24))), d);
        }
        const float scv = __half2float(__ushort_as_half(
            inj_sc[size_t(so) * (kH / 32) + size_t(s) * (kE / 32) + blk]));
        float v = d * scv;
        v += __shfl_xor_sync(0xffffffffu, v, 16);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (lane == 0) {
            const int wglob = 2 * s + (warp & 1);
            inj_part[size_t(t) * (2 * kHC * 4) + size_t(wglob) * 4 + size_t(warp >> 1)] = v;
        }
    }
}

// L7: 4-stream fused combine+norm+quantize+inject-partial prefill kernel.
// One block per token: loads block_out ONCE into registers (shared across all
// 4 streams -> 4x less block_out traffic), loops streams sequentially with the
// exact per-stream arithmetic order of hc_combine_norm_q8_prefill_kernel, and
// emits the per-(token,stream) RMSNorm inverse scale inv_out instead of the
// full [M][8192] fp32 xn activation. The up kernel recomputes the normalized
// value from the already-updated res + inv_out + norm_w with identical ops,
// eliminating the 32 KB/token xn global write (and xn read) entirely.
// xn != nullptr is test-only emission for parity validation.
__global__ void __launch_bounds__(256) hc_combine_norm_q8_prefill4_inv_kernel(
    float* __restrict__ res, const float* __restrict__ block_out,
    const float* __restrict__ prev_inj, const __half* __restrict__ norm_w,
    float* __restrict__ xn, uint2* __restrict__ bpack, float* __restrict__ bscale,
    float* __restrict__ inv_out, int M, int Mmax, const int8_t* __restrict__ inj_w,
    const uint16_t* __restrict__ inj_sc, float* __restrict__ inj_part) {
    __shared__ float sh[kWarps + 1];
    __shared__ float s_xn[64 * 33];
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int i0 = tid * 8;
    float bv[8];
    if (block_out != nullptr) {
        const size_t boff = size_t(t) * kE + i0;
        const float4 b0 = *reinterpret_cast<const float4*>(block_out + boff);
        const float4 b1 = *reinterpret_cast<const float4*>(block_out + boff + 4);
        bv[0] = b0.x; bv[1] = b0.y; bv[2] = b0.z; bv[3] = b0.w;
        bv[4] = b1.x; bv[5] = b1.y; bv[6] = b1.z; bv[7] = b1.w;
    }
    constexpr int kNB = kH / 32;
    const int j = tid & 3;
    const int grp = lane & ~3;
    const int srcA = grp + (j >> 1);
    const int srcB = grp + 2 + (j >> 1);
    const int nt = t >> 3;
    const int gtok = t & 7;
    for (int s = 0; s < kHC; ++s) {
        const size_t roff = size_t(t) * kH + size_t(s) * kE + i0;
        float v[8];
        {
            const float4 a0 = *reinterpret_cast<const float4*>(res + roff);
            const float4 a1 = *reinterpret_cast<const float4*>(res + roff + 4);
            v[0] = a0.x; v[1] = a0.y; v[2] = a0.z; v[3] = a0.w;
            v[4] = a1.x; v[5] = a1.y; v[6] = a1.z; v[7] = a1.w;
        }
        if (block_out != nullptr) {
            const float p = prev_inj[size_t(t) * kHC + s];
            v[0] = fmaf(bv[0], p, v[0]);
            v[1] = fmaf(bv[1], p, v[1]);
            v[2] = fmaf(bv[2], p, v[2]);
            v[3] = fmaf(bv[3], p, v[3]);
            v[4] = fmaf(bv[4], p, v[4]);
            v[5] = fmaf(bv[5], p, v[5]);
            v[6] = fmaf(bv[6], p, v[6]);
            v[7] = fmaf(bv[7], p, v[7]);
            *reinterpret_cast<float4*>(res + roff) = make_float4(v[0], v[1], v[2], v[3]);
            *reinterpret_cast<float4*>(res + roff + 4) =
                make_float4(v[4], v[5], v[6], v[7]);
        }
        const uint4 nw = *reinterpret_cast<const uint4*>(norm_w + size_t(s) * kE + i0);
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) ss = fmaf(v[i], v[i], ss);
        float wsum = warp_sum(ss);
        if (lane == 0) sh[warp] = wsum;
        __syncthreads();
        float total = 0.0f;
#pragma unroll
        for (int i = 0; i < kWarps; ++i) total += sh[i];
        const float inv = rsqrtf(total / float(kE) + 1e-6f);
        if (tid == 0) inv_out[size_t(t) * kHC + s] = inv;
        const __half2* nh = reinterpret_cast<const __half2*>(&nw);
        float outv[8];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f = __half22float2(nh[k]);
            outv[2 * k] = v[2 * k] * inv * (1.0f + f.x);
            outv[2 * k + 1] = v[2 * k + 1] * inv * (1.0f + f.y);
        }
        if (xn != nullptr) {
            *reinterpret_cast<float4*>(xn + roff) =
                make_float4(outv[0], outv[1], outv[2], outv[3]);
            *reinterpret_cast<float4*>(xn + roff + 4) =
                make_float4(outv[4], outv[5], outv[6], outv[7]);
        }
        float mx = fmaxf(fmaxf(fabsf(outv[0]), fabsf(outv[1])),
                         fmaxf(fabsf(outv[2]), fabsf(outv[3])));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(outv[4]), fabsf(outv[5])),
                             fmaxf(fabsf(outv[6]), fabsf(outv[7]))));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float qinv = mx > 0.0f ? 127.0f / mx : 0.0f;
        const float sc = mx / 127.0f;
        auto pack4 = [&](const float* w) -> uint32_t {
            int q0 = __float2int_rn(w[0] * qinv);
            int q1 = __float2int_rn(w[1] * qinv);
            int q2 = __float2int_rn(w[2] * qinv);
            int q3 = __float2int_rn(w[3] * qinv);
            q0 = max(-127, min(127, q0));
            q1 = max(-127, min(127, q1));
            q2 = max(-127, min(127, q2));
            q3 = max(-127, min(127, q3));
            return uint32_t(uint8_t(int8_t(q0))) | (uint32_t(uint8_t(int8_t(q1))) << 8) |
                   (uint32_t(uint8_t(int8_t(q2))) << 16) |
                   (uint32_t(uint8_t(int8_t(q3))) << 24);
        };
        const uint32_t w_lo = pack4(outv);
        const uint32_t w_hi = pack4(outv + 4);
        const uint32_t alo = __shfl_sync(0xffffffffu, w_lo, srcA);
        const uint32_t ahi = __shfl_sync(0xffffffffu, w_hi, srcA);
        const uint32_t blo = __shfl_sync(0xffffffffu, w_lo, srcB);
        const uint32_t bhi = __shfl_sync(0xffffffffu, w_hi, srcB);
        const uint32_t qa = (j & 1) ? ahi : alo;
        const uint32_t qb = (j & 1) ? bhi : blo;
        const int b_glob = s * (kE / 32) + (tid >> 2);
        bpack[(size_t(nt) * size_t(kNB) + size_t(b_glob)) * 32 + size_t(gtok * 4 + j)] =
            make_uint2(qa, qb);
        if (j == 0) bscale[size_t(b_glob) * size_t(Mmax) + size_t(t)] = sc;
        if (inj_w != nullptr) {
            const int bsh = tid >> 2;
            const int jsh = (tid & 3) * 8;
            float* sp = s_xn + bsh * 33 + jsh;
#pragma unroll
            for (int k = 0; k < 8; ++k) sp[k] = outv[k];
            __syncthreads();
            const int so = tid >> 6;
            const int blk = tid & 63;
            const int8_t* wp = inj_w + size_t(so) * kH + size_t(s) * kE + blk * 32;
            const uint4 r0 = *reinterpret_cast<const uint4*>(wp);
            const uint4 r1 = *reinterpret_cast<const uint4*>(wp + 16);
            const uint32_t words[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
            const float* xb = s_xn + blk * 33;
            float d = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t u = words[k];
                d = fmaf(xb[4 * k + 0], float(int(int8_t(u & 0xff))), d);
                d = fmaf(xb[4 * k + 1], float(int(int8_t((u >> 8) & 0xff))), d);
                d = fmaf(xb[4 * k + 2], float(int(int8_t((u >> 16) & 0xff))), d);
                d = fmaf(xb[4 * k + 3], float(int(int8_t(u >> 24))), d);
            }
            const float scv = __half2float(__ushort_as_half(
                inj_sc[size_t(so) * (kH / 32) + size_t(s) * (kE / 32) + blk]));
            float vv = d * scv;
            vv += __shfl_xor_sync(0xffffffffu, vv, 16);
            vv += __shfl_xor_sync(0xffffffffu, vv, 8);
            vv += __shfl_xor_sync(0xffffffffu, vv, 4);
            vv += __shfl_xor_sync(0xffffffffu, vv, 2);
            vv += __shfl_xor_sync(0xffffffffu, vv, 1);
            if (lane == 0) {
                const int wglob = 2 * s + (warp & 1);
                inj_part[size_t(t) * (2 * kHC * 4) + size_t(wglob) * 4 + size_t(warp >> 1)] =
                    vv;
            }
        }
        if (s + 1 < kHC) __syncthreads();
    }
}

// Phase 8D (O5): 4-stream fused combine+norm+quantize prefill kernel. One
// block per token; loads block_out once (shared across the 4 streams) and
// loops streams sequentially with the exact per-stream arithmetic order of
// hc_combine_norm_q8_prefill_kernel (bit-identical outputs, 4x fewer blocks,
// 4x less block_out traffic).
__global__ void __launch_bounds__(256) hc_combine_norm_q8_prefill4_kernel(
    float* __restrict__ res, const float* __restrict__ block_out,
    const float* __restrict__ prev_inj, const __half* __restrict__ norm_w,
    float* __restrict__ xn, uint2* __restrict__ bpack, float* __restrict__ bscale, int M,
    int Mmax) {
    __shared__ float sh[kWarps + 1];
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int i0 = tid * 8;
    constexpr int kNB = kH / 32;
    const int j = tid & 3;
    const int grp = lane & ~3;
    const int srcA = grp + (j >> 1);
    const int srcB = grp + 2 + (j >> 1);
    const int nt = t >> 3;
    const int gtok = t & 7;
    float bv[8];
    if (block_out != nullptr) {
        const size_t boff = size_t(t) * kE + i0;
        const float4 b0 = *reinterpret_cast<const float4*>(block_out + boff);
        const float4 b1 = *reinterpret_cast<const float4*>(block_out + boff + 4);
        bv[0] = b0.x; bv[1] = b0.y; bv[2] = b0.z; bv[3] = b0.w;
        bv[4] = b1.x; bv[5] = b1.y; bv[6] = b1.z; bv[7] = b1.w;
    }
    for (int s = 0; s < kHC; ++s) {
        const size_t roff = size_t(t) * kH + size_t(s) * kE + i0;
        float v[8];
        {
            const float4 a0 = *reinterpret_cast<const float4*>(res + roff);
            const float4 a1 = *reinterpret_cast<const float4*>(res + roff + 4);
            v[0] = a0.x; v[1] = a0.y; v[2] = a0.z; v[3] = a0.w;
            v[4] = a1.x; v[5] = a1.y; v[6] = a1.z; v[7] = a1.w;
        }
        if (block_out != nullptr) {
            const float p = prev_inj[size_t(t) * kHC + s];
            v[0] = fmaf(bv[0], p, v[0]);
            v[1] = fmaf(bv[1], p, v[1]);
            v[2] = fmaf(bv[2], p, v[2]);
            v[3] = fmaf(bv[3], p, v[3]);
            v[4] = fmaf(bv[4], p, v[4]);
            v[5] = fmaf(bv[5], p, v[5]);
            v[6] = fmaf(bv[6], p, v[6]);
            v[7] = fmaf(bv[7], p, v[7]);
            *reinterpret_cast<float4*>(res + roff) = make_float4(v[0], v[1], v[2], v[3]);
            *reinterpret_cast<float4*>(res + roff + 4) =
                make_float4(v[4], v[5], v[6], v[7]);
        }
        const uint4 nw = *reinterpret_cast<const uint4*>(norm_w + size_t(s) * kE + i0);
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) ss = fmaf(v[i], v[i], ss);
        float wsum = warp_sum(ss);
        if (lane == 0) sh[warp] = wsum;
        __syncthreads();
        float total = 0.0f;
#pragma unroll
        for (int i = 0; i < kWarps; ++i) total += sh[i];
        const float inv = rsqrtf(total / float(kE) + 1e-6f);
        const __half2* nh = reinterpret_cast<const __half2*>(&nw);
        float outv[8];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f = __half22float2(nh[k]);
            outv[2 * k] = v[2 * k] * inv * (1.0f + f.x);
            outv[2 * k + 1] = v[2 * k + 1] * inv * (1.0f + f.y);
        }
        float* op = xn + roff;
        *reinterpret_cast<float4*>(op) = make_float4(outv[0], outv[1], outv[2], outv[3]);
        *reinterpret_cast<float4*>(op + 4) =
            make_float4(outv[4], outv[5], outv[6], outv[7]);
        float mx = fmaxf(fmaxf(fabsf(outv[0]), fabsf(outv[1])),
                         fmaxf(fabsf(outv[2]), fabsf(outv[3])));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(outv[4]), fabsf(outv[5])),
                             fmaxf(fabsf(outv[6]), fabsf(outv[7]))));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float qinv = mx > 0.0f ? 127.0f / mx : 0.0f;
        const float sc = mx / 127.0f;
        auto pack4 = [&](const float* w) -> uint32_t {
            int q0 = __float2int_rn(w[0] * qinv);
            int q1 = __float2int_rn(w[1] * qinv);
            int q2 = __float2int_rn(w[2] * qinv);
            int q3 = __float2int_rn(w[3] * qinv);
            q0 = max(-127, min(127, q0));
            q1 = max(-127, min(127, q1));
            q2 = max(-127, min(127, q2));
            q3 = max(-127, min(127, q3));
            return uint32_t(uint8_t(int8_t(q0))) | (uint32_t(uint8_t(int8_t(q1))) << 8) |
                   (uint32_t(uint8_t(int8_t(q2))) << 16) |
                   (uint32_t(uint8_t(int8_t(q3))) << 24);
        };
        const uint32_t w_lo = pack4(outv);
        const uint32_t w_hi = pack4(outv + 4);
        const uint32_t alo = __shfl_sync(0xffffffffu, w_lo, srcA);
        const uint32_t ahi = __shfl_sync(0xffffffffu, w_hi, srcA);
        const uint32_t blo = __shfl_sync(0xffffffffu, w_lo, srcB);
        const uint32_t bhi = __shfl_sync(0xffffffffu, w_hi, srcB);
        const uint32_t qa = (j & 1) ? ahi : alo;
        const uint32_t qb = (j & 1) ? bhi : blo;
        const int b_glob = s * (kE / 32) + (tid >> 2);
        bpack[(size_t(nt) * size_t(kNB) + size_t(b_glob)) * 32 + size_t(gtok * 4 + j)] =
            make_uint2(qa, qb);
        if (j == 0) bscale[size_t(b_glob) * size_t(Mmax) + size_t(t)] = sc;
        __syncthreads();
    }
}

__global__ void hc_up_epilogue_prefill_kernel(const float* __restrict__ gate_buf,
                                              const float* __restrict__ xn,
                                              float* __restrict__ mixed, int M) {
    const int ec = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y;
    if (ec >= kE || t >= M) return;
    float m = 0.0f;
#pragma unroll
    for (int s = 0; s < kHC; ++s) {
        const float v = gate_buf[size_t(t) * kH + size_t(s) * kE + ec];
        const float gt = __fdividef(1.0f, 1.0f + __expf(-v));
        m = fmaf(gt, xn[size_t(t) * kH + size_t(s) * kE + ec], m);
    }
    mixed[size_t(t) * kE + ec] = 0.25f * m;
}

__global__ void __launch_bounds__(256) hc_inject_prefill_kernel(
    const int8_t* __restrict__ inj_w, const uint16_t* __restrict__ inj_sc,
    const float* __restrict__ xn, float* __restrict__ inj, int M) {
    __shared__ float sdot[8][4];
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int w = tid >> 5;
    const int j0 = tid * 32;
    const float* xp = xn + size_t(t) * kH + j0;
    float xv[32];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float4 f = *reinterpret_cast<const float4*>(xp + k * 4);
        xv[4 * k] = f.x; xv[4 * k + 1] = f.y; xv[4 * k + 2] = f.z; xv[4 * k + 3] = f.w;
    }
    float ss[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int8_t* wp = inj_w + size_t(s) * kH + j0;
        const uint4 r0 = *reinterpret_cast<const uint4*>(wp);
        const uint4 r1 = *reinterpret_cast<const uint4*>(wp + 16);
        const uint32_t words[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
        float d = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t u = words[k];
            d = fmaf(xv[4 * k + 0], float(int(int8_t(u & 0xff))), d);
            d = fmaf(xv[4 * k + 1], float(int(int8_t((u >> 8) & 0xff))), d);
            d = fmaf(xv[4 * k + 2], float(int(int8_t((u >> 16) & 0xff))), d);
            d = fmaf(xv[4 * k + 3], float(int(int8_t(u >> 24))), d);
        }
        const float sc = __half2float(__ushort_as_half(inj_sc[size_t(s) * (kH / 32) + tid]));
        ss[s] = d * sc;
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        float v = ss[s];
        v += __shfl_xor_sync(0xffffffffu, v, 16);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        ss[s] = v;
    }
    if (lane == 0) {
#pragma unroll
        for (int s = 0; s < 4; ++s) sdot[w][s] = ss[s];
    }
    __syncthreads();
    if (tid < 4) {
        float v = 0.0f;
#pragma unroll
        for (int w2 = 0; w2 < 8; ++w2) v += sdot[w2][tid];
        const float z = v * 0.25f;
        inj[size_t(t) * kHC + tid] = __fdividef(2.0f, 1.0f + __expf(-z));
    }
}

// ===========================================================================
// P5L-3B: fused prefill-only HC kernels (M-token chunks, sm_86).
//   1. hc_down_split_prefill_kernel: Q8 down [256,8192] split into the same 8
//      K segments as the old kPrefillEpiSilu025 path (32 b-blocks/segment),
//      writing per-segment raw partials into scratch (deterministic 8-way
//      reduce order preserved bit-for-bit; 8x more CTAs for GPU fill).
//   2. hc_down_reduce_q8_prefill_kernel: deterministic 8-segment sum + 0.25f
//      SiLU + fused Q8_0 quantization of lo into dense.bpack/bscale (exact
//      clone of q8_quantize_prefill_kernel's per-32-block max/scale/round),
//      eliminating the separate p.hc.qlo launch.
//   3. hc_up_mix_inject_prefill_kernel: fused up [8192,256] + HC epilogue +
//      inject block dots. Each CTA owns 32 columns x 4 streams (128 rows)
//      and 64 tokens so every 32-element inject block is complete inside the
//      CTA: mixed = 0.25*sum_s sigmoid(gate)*xn is computed in the same
//      s=0..3 fmaf order as hc_up_epilogue_prefill_kernel (no gate_buf),
//      and inject block partials are computed with the exact sequential
//      32-element fmaf chain + per-block f16 scale of hc_inject_prefill_kernel.
//   4. hc_inject_reduce_prefill_kernel: per-token 256-block butterfly +
//      warp-sum + 2*sigmoid(0.25*v) gate (bit-identical to old inject).
// The old kernels below stay compiled only as the unit-test reference path
// (hc_prefill_mix_combine_legacy_launch).
// ===========================================================================
constexpr int kHcSplitSeg = 8;

__global__ void __launch_bounds__(256, 2) hc_down_split_prefill_kernel(
    const uint4* __restrict__ wpack, const uint32_t* __restrict__ wsc_pack,
    const uint2* __restrict__ bpack, const float* __restrict__ bscale,
    float* __restrict__ part, int M, int Mmax) {
    constexpr int NT = 4;
    constexpr int kNB = kH / 32;         // 256
    constexpr int kSegBlk = kNB / kHcSplitSeg;  // 32
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int rg = warp >> 2;
    const int tg = warp & 3;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int tile0 = blockIdx.x;  // 0..3 (64 lo rows)
    const int tblock = blockIdx.y;
    const int seg = blockIdx.z;    // 0..7
    const int m0 = tblock * 128;
    if (m0 >= M) return;
    const int ntmax = (M + 7) >> 3;
    int bp_base[NT];
    int bs_tok[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int ntg_true = tblock * 16 + tg * 4 + nt;
        const int ntg = (ntg_true < ntmax) ? ntg_true : (ntmax - 1);
        bp_base[nt] = int(size_t(ntg) * size_t(kNB) * 32 + size_t(lane));
        bs_tok[nt] = ntg * 8 + t4 * 2;
    }
    const int gtile_base = tile0 * 4 + rg * 2;
    int gtil[2];
    gtil[0] = gtile_base;
    gtil[1] = gtile_base + 1;
    const int b0 = seg * kSegBlk;
    const int b1 = b0 + kSegBlk;
    float acc[2][NT][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int k = 0; k < 4; ++k) acc[mt][nt][k] = 0.0f;
    auto ld_a = [&](int b, uint4 ra[2], uint32_t sa[2]) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const size_t tbase = size_t(gtil[mt]) * size_t(kNB);
            ra[mt] = ld_global_v4_u32(wpack + (tbase + size_t(b)) * 32 + lane);
            sa[mt] = wsc_pack[(tbase + size_t(b)) * 8 + g];
        }
    };
    auto ld_b = [&](int b, uint2 bvv[NT], float xss[NT][2]) {
        const float* bs = bscale + size_t(b) * size_t(Mmax);
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            bvv[nt] = bpack[bp_base[nt] + size_t(b) * 32];
            // bs_tok is even and Mmax is 8-aligned -> float2 load is aligned.
            const float2 x2 = *reinterpret_cast<const float2*>(bs + bs_tok[nt]);
            xss[nt][0] = x2.x;
            xss[nt][1] = x2.y;
        }
    };
    uint4 rawA[2];
    uint32_t sA[2];
    uint2 bv[NT];
    float xs[NT][2];
    ld_a(b0, rawA, sA);
    ld_b(b0, bv, xs);
    for (int b = b0; b < b1; ++b) {
        uint4 nA[2];
        uint32_t nsA[2];
        uint2 nbv[NT];
        float nxs[NT][2];
        if (b + 1 < b1) {
            ld_a(b + 1, nA, nsA);
            ld_b(b + 1, nbv, nxs);
        }
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const float2 ws =
                __half22float2(*reinterpret_cast<const __half2*>(&sA[mt]));
            uint32_t a[4];
            unpack_w_raw<Q8>(rawA[mt], a);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                int32_t c[4] = {0, 0, 0, 0};
                q4cuda::mma_m16n8k32_s8(c, a, bv[nt].x, bv[nt].y, c);
                acc[mt][nt][0] = fmaf(float(c[0]), ws.x * xs[nt][0], acc[mt][nt][0]);
                acc[mt][nt][1] = fmaf(float(c[1]), ws.x * xs[nt][1], acc[mt][nt][1]);
                acc[mt][nt][2] = fmaf(float(c[2]), ws.y * xs[nt][0], acc[mt][nt][2]);
                acc[mt][nt][3] = fmaf(float(c[3]), ws.y * xs[nt][1], acc[mt][nt][3]);
            }
        }
        if (b + 1 < b1) {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                rawA[mt] = nA[mt];
                sA[mt] = nsA[mt];
            }
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                bv[nt] = nbv[nt];
                xs[nt][0] = nxs[nt][0];
                xs[nt][1] = nxs[nt][1];
            }
        }
    }
    const size_t seg_off = size_t(seg) * size_t(M) * size_t(kR);
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int row = gtil[mt] * 16 + g;
        const int r8 = row + 8;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int t0 = m0 + tg * 32 + nt * 8 + t4 * 2;
            if (t0 < M) {
                part[seg_off + size_t(t0) * kR + row] = acc[mt][nt][0];
                part[seg_off + size_t(t0) * kR + r8] = acc[mt][nt][2];
            }
            if (t0 + 1 < M) {
                part[seg_off + size_t(t0 + 1) * kR + row] = acc[mt][nt][1];
                part[seg_off + size_t(t0 + 1) * kR + r8] = acc[mt][nt][3];
            }
        }
    }
}

__global__ void __launch_bounds__(256) hc_down_reduce_q8_prefill_kernel(
    const float* __restrict__ part, int M, int Mmax, float* __restrict__ lo,
    uint2* __restrict__ bpack, float* __restrict__ bscale) {
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int b = tid >> 5;  // lo k-block 0..7
    const size_t stride_s = size_t(M) * size_t(kR);
    const size_t base = size_t(t) * kR + size_t(tid);
    float v = 0.0f;
#pragma unroll
    for (int s = 0; s < kHcSplitSeg; ++s) v += part[size_t(s) * stride_s + base];
    const float z = v * 0.25f;
    const float lv = __fdividef(z, 1.0f + __expf(-z));
    if (lo != nullptr) lo[size_t(t) * kR + size_t(tid)] = lv;
    float mx = fabsf(lv);
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    const float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
    const float sc = mx / 127.0f;
    int q = __float2int_rn(lv * inv);
    q = max(-127, min(127, q));
    uint32_t w0 = 0u, w1 = 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int qa = __shfl_sync(0xffffffffu, q, 4 * (lane & 3) + j);
        const int qb = __shfl_sync(0xffffffffu, q, 16 + 4 * (lane & 3) + j);
        w0 |= uint32_t(uint8_t(int8_t(qa))) << (8 * j);
        w1 |= uint32_t(uint8_t(int8_t(qb))) << (8 * j);
    }
    const int nt = t >> 3;
    const int g = t & 7;
    constexpr int kLoNB = kR / 32;  // 8
    if (lane < 4) {
        bpack[(size_t(nt) * kLoNB + size_t(b)) * 32 + size_t(g * 4 + lane)] =
            make_uint2(w0, w1);
    }
    if (lane == 0) bscale[size_t(b) * size_t(Mmax) + size_t(t)] = sc;
    // Zero the unused token lanes of the final 8-token group (one CTA only;
    // the other CTAs of the same nt group must not touch those lanes).
    const int rem = M & 7;
    if (t == M - 1 && rem != 0) {
        for (int g2 = rem; g2 < 8; ++g2) {
            if (lane < 4)
                bpack[(size_t(nt) * kLoNB + size_t(b)) * 32 + size_t(g2 * 4 + lane)] =
                    make_uint2(0u, 0u);
            if (lane == 0) bscale[size_t(b) * size_t(Mmax) + size_t(nt * 8 + g2)] = 0.0f;
        }
    }
}

// P13C: single-xn-read fused up + HC epilogue + inject partials.
// Each CTA owns 32 columns x 4 streams x 64 tokens. After the Q8 up GEMM
// writes its gates into shared memory (exact baseline accumulation order:
// peeled b=0, per-b p = fmaf(float(c), ws*xs, 0) then acc += p), the epilogue
// loads the xn tile ONCE into registers, computes mixed with the baseline
// s=0..3 fmaf order, then caches xn in the same shared buffer (layout
// xc[col][tl*4+s], stride 257 floats, bank-conflict-free) for the inject
// block-dot phase. Inject block partials are written as one float4 per
// (token, block) in [t][blk][so] layout, eliminating the scattered scalar
// stores, and hc_inject_reduce_prefill_kernel reads them with one float4 per
// block while preserving the exact butterfly + shared reduction order.
__global__ void __launch_bounds__(256, 2) hc_up_mix_prefill_kernel(
    const uint4* __restrict__ up_pack, const uint32_t* __restrict__ up_sc,
    const uint2* __restrict__ lo_pack, const float* __restrict__ lo_scale, int Mmax,
    const float* __restrict__ res, const __half* __restrict__ norm_w,
    const float* __restrict__ inv_rms, int M, float* __restrict__ mixed,
    const float* __restrict__ inj_part, float* __restrict__ inj) {
    constexpr int BM = 128;  // 4 streams x 32 columns
    constexpr int BN = 64;   // tokens per CTA
    constexpr int NT = 4;    // n-tiles per warp (32 tokens)
    constexpr int kLoNB = kR / 32;  // 8
    constexpr int kUpNB = kR / 32;  // 8 (I=256)
    // s_gate[64][132] (8448 floats) and the xn cache xc[32][257] (8224
    // floats) share the same 33792-byte buffer across a barrier.
    __shared__ __align__(16) float smem[8448];
    __shared__ float s_inv[BN][4];
    float (*s_gate)[BM + 4] = reinterpret_cast<float (*)[BM + 4]>(smem);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int rg = warp >> 1;  // stream 0..3
    const int tg = warp & 1;   // token group 0..1
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int tile_col = blockIdx.y;  // 0..63 -> 32 columns
    const int col0 = tile_col * 32;
    const int tblock = blockIdx.x;
    const int m0 = tblock * BN;
    if (m0 >= M) return;
    const int ntmax = (M + 7) >> 3;
    int bp_base[NT];
    int bs_tok[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int ntg_true = tblock * 8 + tg * 4 + nt;
        const int ntg = (ntg_true < ntmax) ? ntg_true : (ntmax - 1);
        bp_base[nt] = int(size_t(ntg) * size_t(kLoNB) * 32 + size_t(lane));
        bs_tok[nt] = ntg * 8 + t4 * 2;
    }
    const int gtile0 = rg * 128 + tile_col * 2;  // row tile for mt=0; mt=1 -> +1
    const size_t keyA0 = size_t(gtile0) * size_t(kUpNB);
    const size_t keyA1 = size_t(gtile0 + 1) * size_t(kUpNB);
    auto ld_a = [&](int b, uint4 ra[2], uint32_t sa[2]) {
        const size_t bb = size_t(b);
        // P12B: L2-swizzled + cached weight loads (2 MiB up matrix reused
        // across the token tiles of the same 32-column group).
        ra[0] = ld_global_v4_u32(up_pack + (keyA0 + bb) * 32 + lane);
        ra[1] = ld_global_v4_u32(up_pack + (keyA1 + bb) * 32 + lane);
        sa[0] = up_sc[(keyA0 + bb) * 8 + g];
        sa[1] = up_sc[(keyA1 + bb) * 8 + g];
    };
    auto ld_b = [&](int b, uint2 bv[NT], float xs[NT][2]) {
        const float* bs = lo_scale + size_t(b) * size_t(Mmax);
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            bv[nt] = lo_pack[bp_base[nt] + size_t(b) * 32];
            // bs_tok is even and Mmax is 8-aligned -> float2 load is aligned.
            const float2 x2 = *reinterpret_cast<const float2*>(bs + bs_tok[nt]);
            xs[nt][0] = x2.x;
            xs[nt][1] = x2.y;
        }
    };
    float acc[2][NT][4];
    uint4 rawA[2];
    uint32_t sA[2];
    uint2 bv[NT];
    float xs[NT][2];
    uint4 nrawA[2];
    uint32_t nsA[2];
    uint2 nbv[NT];
    float nxs[NT][2];
    ld_a(0, rawA, sA);
    ld_b(0, bv, xs);
    ld_a(1, nrawA, nsA);
    ld_b(1, nbv, nxs);
    // b = 0 peeled: acc = fmaf(float(c), ws*xs, 0.0f) (bit-exact baseline order).
    {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const float2 ws =
                __half22float2(*reinterpret_cast<const __half2*>(&sA[mt]));
            uint32_t a[4];
            unpack_w_raw<Q8>(rawA[mt], a);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                int32_t c[4] = {0, 0, 0, 0};
                q4cuda::mma_m16n8k32_s8(c, a, bv[nt].x, bv[nt].y, c);
                acc[mt][nt][0] = fmaf(float(c[0]), ws.x * xs[nt][0], 0.0f);
                acc[mt][nt][1] = fmaf(float(c[1]), ws.x * xs[nt][1], 0.0f);
                acc[mt][nt][2] = fmaf(float(c[2]), ws.y * xs[nt][0], 0.0f);
                acc[mt][nt][3] = fmaf(float(c[3]), ws.y * xs[nt][1], 0.0f);
            }
        }
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        rawA[mt] = nrawA[mt];
        sA[mt] = nsA[mt];
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        bv[nt] = nbv[nt];
        xs[nt][0] = nxs[nt][0];
        xs[nt][1] = nxs[nt][1];
    }
    // P13K: software-pipelined b loop (prefetch b+1 before computing b),
    // preserving the exact per-block fmaf/acc order.
#pragma unroll 1
    for (int b = 1; b < kUpNB; ++b) {
        if (b + 1 < kUpNB) {
            ld_a(b + 1, nrawA, nsA);
            ld_b(b + 1, nbv, nxs);
        }
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const float2 ws =
                __half22float2(*reinterpret_cast<const __half2*>(&sA[mt]));
            uint32_t a[4];
            unpack_w_raw<Q8>(rawA[mt], a);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                int32_t c[4] = {0, 0, 0, 0};
                q4cuda::mma_m16n8k32_s8(c, a, bv[nt].x, bv[nt].y, c);
                const float p0 = fmaf(float(c[0]), ws.x * xs[nt][0], 0.0f);
                const float p1 = fmaf(float(c[1]), ws.x * xs[nt][1], 0.0f);
                const float p2 = fmaf(float(c[2]), ws.y * xs[nt][0], 0.0f);
                const float p3 = fmaf(float(c[3]), ws.y * xs[nt][1], 0.0f);
                acc[mt][nt][0] += p0;
                acc[mt][nt][1] += p1;
                acc[mt][nt][2] += p2;
                acc[mt][nt][3] += p3;
            }
        }
        if (b + 1 < kUpNB) {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                rawA[mt] = nrawA[mt];
                sA[mt] = nsA[mt];
            }
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                bv[nt] = nbv[nt];
                xs[nt][0] = nxs[nt][0];
                xs[nt][1] = nxs[nt][1];
            }
        }
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int r0 = rg * 32 + mt * 16 + g;
        const int r8 = r0 + 8;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int tl = tg * 32 + nt * 8 + t4 * 2;
            s_gate[tl][r0] = acc[mt][nt][0];
            s_gate[tl + 1][r0] = acc[mt][nt][1];
            s_gate[tl][r8] = acc[mt][nt][2];
            s_gate[tl + 1][r8] = acc[mt][nt][3];
        }
    }
    if (tid < BN) {
        const int tt = m0 + tid;
        float4 iv = make_float4(0.f, 0.f, 0.f, 0.f);
        if (tt < M) iv = *reinterpret_cast<const float4*>(inv_rms + size_t(tt) * 4);
        s_inv[tid][0] = iv.x;
        s_inv[tid][1] = iv.y;
        s_inv[tid][2] = iv.z;
        s_inv[tid][3] = iv.w;
    }
    __syncthreads();
    // Fused HC epilogue: mixed = 0.25 * sum_{s=0..3} sigmoid(gate_s) * xn_s.
    // L7: xn_s is recomputed from the updated res + inv_rms + norm_w with the
    // exact cnorm arithmetic order ((res * inv) * (1 + w)), eliminating the
    // [M][8192] fp32 xn global write/read round-trip.
    const int cl = lane;
    const int ec = col0 + cl;
    float nmul[kHC];
#pragma unroll
    for (int s = 0; s < kHC; ++s)
        nmul[s] = 1.0f + __half2float(norm_w[size_t(s) * kE + ec]);
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int tl = warp + it * 8;
        const int t = m0 + tl;
        if (t < M) {
            float m = 0.0f;
#pragma unroll
            for (int s = 0; s < kHC; ++s) {
                const float x = __ldcs(res + size_t(t) * kH + size_t(s) * kE + ec);
                const float xn = (x * s_inv[tl][s]) * nmul[s];
                const float v = s_gate[tl][s * 32 + cl];
                const float gt = __fdividef(1.0f, 1.0f + __expf(-v));
                m = fmaf(gt, xn, m);
            }
            mixed[size_t(t) * kE + ec] = 0.25f * m;
        }
    }
    // P13L: fuse the 8-partial inject reduce + gate into the column-tile-0
    // CTAs (8 CTAs cover all 64-token blocks); each thread owns one
    // (token, output) pair, exact same sum order and gate as
    // hc_inject_reduce_prefill_kernel (eliminates one launch per mixer).
    if (inj_part != nullptr && tile_col == 0) {
        const int t = m0 + (tid >> 2);
        const int so = tid & 3;
        if (t < M) {
            const float* pp = inj_part + size_t(t) * (2 * kHC * 4) + size_t(so);
            float x = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) x += pp[w * 4];
            const float z = x * 0.25f;
            inj[size_t(t) * kHC + so] = __fdividef(2.0f, 1.0f + __expf(-z));
        }
    }
}

// P13K: sums the 8 exact warp partials (2 per stream, fixed tree order from
// cnorm) and applies the 2*sigmoid(0.25*v) gate, bit-identical to the old
// 256-block reduce.
__global__ void hc_inject_reduce_prefill_kernel(
    const float* __restrict__ inj_part, float* __restrict__ inj, int M) {
    const int idx = blockIdx.x * 128 + threadIdx.x;
    if (idx >= M * kHC) return;
    const int t = idx >> 2;
    const int so = idx & 3;
    const float* pp = inj_part + size_t(t) * (2 * kHC * 4) + size_t(so);
    float x = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) x += pp[w * 4];
    const float z = x * 0.25f;
    inj[size_t(t) * kHC + so] = __fdividef(2.0f, 1.0f + __expf(-z));
}

__global__ void __launch_bounds__(256) hc_combine_prefill_kernel(
    const float* __restrict__ res, const float* __restrict__ block_out,
    const float* __restrict__ inj, float* __restrict__ res_new, int M) {
    const int b = blockIdx.x;
    const int t = b >> 2;
    const int s = b & 3;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const float w = inj[size_t(t) * kHC + s];
    const float* rbase = res + size_t(t) * kH + size_t(s) * kE;
    const float* bbase = block_out + size_t(t) * kE;
    float* obase = res_new + size_t(t) * kH + size_t(s) * kE;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int idx = k * 1024 + tid * 4;
        const float4 rv = *reinterpret_cast<const float4*>(rbase + idx);
        const float4 bv = *reinterpret_cast<const float4*>(bbase + idx);
        float4 ov;
        ov.x = fmaf(bv.x, w, rv.x);
        ov.y = fmaf(bv.y, w, rv.y);
        ov.z = fmaf(bv.z, w, rv.z);
        ov.w = fmaf(bv.w, w, rv.w);
        *reinterpret_cast<float4*>(obase + idx) = ov;
    }
}

void hc_prefill_run_gemm(const int8_t* w, const uint16_t* sc, int O, int I, int M,
                         PrefillDenseScratch& dense, float* y, int epi, cudaStream_t stream) {
    Q8MatrixGpu W{};
    W.w = const_cast<int8_t*>(w);
    W.scale = const_cast<uint16_t*>(sc);
    W.O = O;
    W.I = I;
    W.packed = true;
    W.quant = Q8;
    q8_gemm_prefill_launch(W, M, dense, y, epi, stream);
}

}  // namespace

bool hc_prefill_context_init(HcPrefillContext& pc, int max_M, cudaStream_t stream,
                             std::string& err) {
    (void)stream;
    try {
        pc = HcPrefillContext{};
        if (max_M < 1 || max_M > 512)
            throw std::runtime_error("hc_prefill_context_init: max_M out of range");
        pc.max_M = max_M;
        cudaError_t e = cudaSuccess;
        e = cudaMalloc(&pc.xn, size_t(max_M) * kH * sizeof(float));
        if (e == cudaSuccess) e = cudaMalloc(&pc.lo, size_t(max_M) * kR * sizeof(float));
        if (e == cudaSuccess) e = cudaMalloc(&pc.inj, size_t(max_M) * kHC * sizeof(float));
        if (e == cudaSuccess) e = cudaMalloc(&pc.gate_buf, size_t(max_M) * kH * sizeof(float));
        if (e != cudaSuccess)
            throw std::runtime_error(std::string("hc_prefill_context_init cudaMalloc: ") +
                                     cudaGetErrorString(e));
        pc.initialized = true;
        pc.owns_xn = true;
        pc.owns_gate = true;
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        hc_prefill_context_free(pc);
        return false;
    }
}

void hc_prefill_context_free(HcPrefillContext& pc) {
    if (pc.owns_xn && pc.xn) cudaFree(pc.xn);
    if (pc.lo) cudaFree(pc.lo);
    if (pc.inj) cudaFree(pc.inj);
    if (pc.owns_gate && pc.gate_buf) cudaFree(pc.gate_buf);
    pc = HcPrefillContext{};
}

void hc_prefill_context_alias(HcPrefillContext& pc, float* xn_alias, float* gate_alias) {
    if (xn_alias && xn_alias != pc.xn) {
        if (pc.owns_xn && pc.xn) cudaFree(pc.xn);
        pc.xn = xn_alias;
        pc.owns_xn = false;
    }
    if (gate_alias && gate_alias != pc.gate_buf) {
        if (pc.owns_gate && pc.gate_buf) cudaFree(pc.gate_buf);
        pc.gate_buf = gate_alias;
        pc.owns_gate = false;
    }
}

void hc_prefill_mix_combine_launch(GpuHcContext& ctx, HcPrefillContext& pc,
                                   PrefillDenseScratch& dense, float* res_io,
                                   const float* block_out, const float* prev_inj, int M,
                                   float* mixed, cudaStream_t stream) {
    // P13K/L7: gate_buf backs the 8-segment down partials (<= 8*M*256 floats),
    // the 8 exact inject warp partials per token (32 floats), and the
    // per-(token,stream) RMSNorm inverse scales (4 floats) at the tail of the
    // same call-sized region (non-overlapping; 2084*M <= 8192*M floats).
    float* scratch = pc.gate_buf;
    float* inj_part = scratch + size_t(8) * size_t(M) * size_t(kR);
    float* inv_rms = inj_part + size_t(M) * size_t(2 * kHC * 4);
    subprof_begin("p.hc.cnorm", stream);
    hc_combine_norm_q8_prefill4_inv_kernel<<<M, 256, 0, stream>>>(
        res_io, block_out, prev_inj, ctx.norm, pc.emit_xn ? pc.xn : nullptr, dense.bpack,
        dense.bscale, inv_rms, M, dense.max_M, ctx.inject_w, ctx.inject_sc, inj_part);
    subprof_end("p.hc.cnorm", stream);
    subprof_begin("p.hc.down", stream);
    {
        const dim3 grid(kR / 64, (M + 127) / 128, kHcSplitSeg);
        hc_down_split_prefill_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(ctx.down_w),
            reinterpret_cast<const uint32_t*>(ctx.down_sc), dense.bpack, dense.bscale,
            scratch, M, dense.max_M);
    }
    subprof_end("p.hc.down", stream);
    subprof_begin("p.hc.qlo", stream);
    hc_down_reduce_q8_prefill_kernel<<<M, 256, 0, stream>>>(
        scratch, M, dense.max_M, pc.lo, dense.bpack, dense.bscale);
    subprof_end("p.hc.qlo", stream);
    subprof_begin("p.hc.up", stream);
    {
        const dim3 grid((M + 63) / 64, kE / 32);
        hc_up_mix_prefill_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(ctx.up_w),
            reinterpret_cast<const uint32_t*>(ctx.up_sc), dense.bpack, dense.bscale,
            dense.max_M, res_io, ctx.norm, inv_rms, M, mixed,
            ctx.inject_w != nullptr ? inj_part : nullptr,
            ctx.inject_w != nullptr ? pc.inj : nullptr);
    }
    subprof_end("p.hc.up", stream);
}

void hc_prefill_mix_combine_legacy_launch(GpuHcContext& ctx, HcPrefillContext& pc,
                                          PrefillDenseScratch& dense, float* res_io,
                                          const float* block_out, const float* prev_inj, int M,
                                          float* mixed, cudaStream_t stream) {
    hc_combine_norm_q8_prefill_kernel<<<M * kHC, 256, 0, stream>>>(
        res_io, block_out, prev_inj, ctx.norm, pc.xn, dense.bpack, dense.bscale, M,
        dense.max_M, nullptr, nullptr, nullptr);
    hc_prefill_run_gemm(ctx.down_w, ctx.down_sc, kR, kH, M, dense, pc.lo,
                        kPrefillEpiSilu025, stream);
    q8_quantize_prefill_launch(pc.lo, M, kR, dense, stream);
    hc_prefill_run_gemm(ctx.up_w, ctx.up_sc, kH, kR, M, dense, pc.gate_buf, kPrefillEpiNone,
                        stream);
    hc_up_epilogue_prefill_kernel<<<dim3(kE / 256, M), 256, 0, stream>>>(pc.gate_buf, pc.xn,
                                                                        mixed, M);
    if (ctx.inject_w != nullptr)
        hc_inject_prefill_kernel<<<M, 256, 0, stream>>>(ctx.inject_w, ctx.inject_sc, pc.xn,
                                                        pc.inj, M);
}

void hc_prefill_combine_launch(HcPrefillContext& pc, const float* res,
                               const float* block_out, int M, float* res_new,
                               cudaStream_t stream) {
    subprof_begin("p.hc.combine", stream);
    hc_combine_prefill_kernel<<<M * kHC, 256, 0, stream>>>(res, block_out, pc.inj, res_new, M);
    subprof_end("p.hc.combine", stream);
}

}  // namespace q4
