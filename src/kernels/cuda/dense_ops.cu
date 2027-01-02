#include "kernels/cuda/dense_ops.h"

#include "format/gguf_loader.h"
#include "kernels/cuda/dense_pack.cuh"
#include "kernels/cuda/exl3_math.cuh"
#include "kernels/cuda/subprof.h"
#include "kernels/cuda/router_topk_dev.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace q4 {
namespace {

// Runtime mode flag for the fused lm_head forward+argmax kernels. 0 (default)
// keeps the Wave 8 greedy path (no [T][V] logits writes); 1 materializes full
// logits for stochastic sampling without a second lm_head pass or graph
// recapture. Read by kernels at execution time (device symbol, updated by
// lm_head_set_materialize_logits).
__constant__ int g_lm_head_materialize_logits = 0;

// P5B-3A: default draft-selector lm_head shortlist prefix blocks (plus the 3
// trailing special-token blocks). Overridable at init via
// Q4_DRAFT_SHORTLIST_BLOCKS for A/B (0 = full vocab scan).
constexpr int kDraftShortlistPrefixDefault = 768;

// P5B-3B-1/P8A O3: packed Q8/Q4/Q5/Q6 GEMM weight prefetch depth
// (1 = one-ahead / 2-stage, 2 = two-ahead / 3-stage [also supports 3/4 = 4/5
// live fragments in the A/B harness]). Default 1.
// P8A O3 A/B (RTX A5000, cold 30/10-copy weight arrays defeating L2):
//   * AHEAD=2/3/4 slower on every decode shape: gdn.out Q5 16.33 -> 16.78 /
//     17.36 / 17.57 us; gdn.qkvz Q4 35.38 -> 37.21 / 39.35 / 38.40 us;
//     qsa.qkv Q8 48.97 -> 49.42 / 49.70 / 49.69 us; qsa.out Q6 18.58 -> 19.18
//     / 19.87 / 20.44 us (register pressure beats the extra MLP; already at
//     80-95% of the measured 433.9 GB/s streaming-read ceiling).
//   * warps/block 16 and 4: no gain (gdn.out 16.59 / 20.58 us vs 16.54 us).
//   * load cache hints: ld.global.cs (current) strictly best (.ca 17.59 us,
//     .cg 17.29 us vs .cs 16.33 us on gdn.out).
//   * deterministic fused split-K (S=2/3/4/6, W=2/4/8, fixed-order partial
//     reduction via atomic counter): slower everywhere (e.g. gdn.out best
//     W2 S=4 17.21 us vs 16.29 us baseline; the 128-tile wave imbalance is
//     ~11% and reduction/threadfence overhead exceeds it).
//   * kept change: float2 bscale load (bit-exact, -0.24 us on gdn.out).
#ifndef Q4_PACKED_GEMM_PREFETCH_AHEAD
#define Q4_PACKED_GEMM_PREFETCH_AHEAD 1
#endif

#define Q4_CUDA_TRY(expr)                                                                 \
    do {                                                                                  \
        cudaError_t q4_err__ = (expr);                                                    \
        if (q4_err__ != cudaSuccess)                                                      \
            throw std::runtime_error(std::string(#expr " failed: ") + cudaGetErrorString(q4_err__)); \
    } while (0)

__device__ __forceinline__ float warp_max_f(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

// Descending-key comparator for top-k (ties lower index first).
__device__ __forceinline__ bool key_better(float va, int ia, float vb, int ib) {
    if (va != vb) return va > vb;
    if (ia < 0) return false;
    if (ib < 0) return true;
    return ia < ib;
}

__device__ __forceinline__ float ld_global_cg_f32(const float* p) {
    float r;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(r) : "l"(p));
    return r;
}

__device__ __forceinline__ float warp_sum_f(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ double warp_sum_d(double v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float block_sum_f(float v, float* sh) {
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    v = warp_sum_f(v);
    if (lane == 0) sh[w] = v;
    __syncthreads();
    if (tid == 0) {
        float s = 0.f;
        for (int i = 0; i < (int)(blockDim.x >> 5); ++i) s += sh[i];
        sh[0] = s;
    }
    __syncthreads();
    const float out = sh[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_dst, const void* gmem_src) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem_src));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

// ---------------------------------------------------------------------------
// Q8_0 packed mma.sync.m16n8k32.s8 GEMM + single-pass activation quantizer
// ---------------------------------------------------------------------------
// Packed weight layout (Q8MatrixGpu.packed=true, O%16==0, I%32==0):
//   w:     [O/16][nb][32 lanes] uint4  (O*I bytes, same footprint as row-major)
//          lane l = 4*g + t (g=l>>2, t=l&3), uint4 = {a0,a1,a2,a3}:
//            a0 = W[g  ][32b + 4t .. +3], a1 = W[g+8][32b + 4t .. +3],
//            a2 = W[g  ][32b + 16 + 4t .. +3], a3 = W[g+8][32b + 16 + 4t .. +3]
//   scale: [O/16][nb][8] uint32 (half2) = { scale(row g), scale(row g+8) }
// Packed activation layout (DenseScratch.bpack/bscale):
//   bpack[nt][nb][32] uint2: lane l = 4*g+t holds token nt*8+g bytes
//     b0 = int8 x[token][32b+4t .. +3], b1 = x[token][32b+16+4t .. +3]
//   bscale[nb][16] f32 = per-token per-block activation scale (padded to 16).
// The m16n8k32 fragment mapping was verified 128/128 on the RTX A5000:
//   A rows {g,g+8}, B cols {g}, C row {g,g+8} x col {2t,2t+1}.
// Single pass: no xq2/xsc2 activation residual.
// P5B-3A: bit-exact fused per-block Q8_0 activation quantization matching
// quantize_pack_kernel<NT=1> (used for TT <= 8). For kblock b, lane
// (g = lane>>2, t4 = lane&3) loads the same 8 floats of token g that
// quantize_pack_kernel reads and produces the packed B fragment plus the two
// activation scales used by the MMA C-fragment rows (tokens 2*t4, 2*t4+1).
// For g >= T the loads are zeroed (matches quantize_pack_kernel's `valid`
// guard: mx=0 -> sc=0, packed bytes 0).
__device__ __forceinline__ void q8_quantize_block_fused(
    const float* __restrict__ x, int T, int I, int b, int lane,
    uint2& bv, float& xs0, float& xs1) {
    const int g = lane >> 2;
    const int t4 = lane & 3;
    float4 x0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 x1 = x0;
    if (g < T) {
        const float* p = x + size_t(g) * size_t(I) + size_t(b) * 32 + size_t(t4) * 4;
        x0 = *reinterpret_cast<const float4*>(p);
        x1 = *reinterpret_cast<const float4*>(p + 16);
    }
    float mx = fmaxf(fmaxf(fabsf(x0.x), fabsf(x0.y)), fmaxf(fabsf(x0.z), fabsf(x0.w)));
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(x1.x), fabsf(x1.y)), fmaxf(fabsf(x1.z), fabsf(x1.w))));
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
        return uint32_t(uint8_t(int8_t(q0))) | (uint32_t(uint8_t(int8_t(q1))) << 8) |
               (uint32_t(uint8_t(int8_t(q2))) << 16) | (uint32_t(uint8_t(int8_t(q3))) << 24);
    };
    const uint32_t w0 = pack4(x0);
    const uint32_t w1 = pack4(x1);
    bv = (g < T) ? make_uint2(w0, w1) : make_uint2(0u, 0u);
    xs0 = __shfl_sync(0xffffffffu, sc, t4 * 8);
    xs1 = __shfl_sync(0xffffffffu, sc, t4 * 8 + 4);
}


template <int NT>
__global__ void __launch_bounds__(32) quantize_pack_kernel(
    const float* __restrict__ x, int T, int I, int nb, uint2* __restrict__ bpack,
    float* __restrict__ bscale, int8_t* __restrict__ xq, float* __restrict__ xsc) {
    const int b = blockIdx.x;
    if (b >= nb) return;
    const int lane = threadIdx.x;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int kbase = b * 32 + t4 * 4;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int tok = nt * 8 + g;
        const bool valid = tok < T;
        float4 x0 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 x1 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (valid) {
            const float* p = x + size_t(tok) * size_t(I) + kbase;
            x0 = *reinterpret_cast<const float4*>(p);
            x1 = *reinterpret_cast<const float4*>(p + 16);
        }
        float mx = fmaxf(fmaxf(fabsf(x0.x), fabsf(x0.y)), fmaxf(fabsf(x0.z), fabsf(x0.w)));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(x1.x), fabsf(x1.y)), fmaxf(fabsf(x1.z), fabsf(x1.w))));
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
            return uint32_t(uint8_t(int8_t(q0))) | (uint32_t(uint8_t(int8_t(q1))) << 8) |
                   (uint32_t(uint8_t(int8_t(q2))) << 16) | (uint32_t(uint8_t(int8_t(q3))) << 24);
        };
        const uint32_t w0 = pack4(x0);
        const uint32_t w1 = pack4(x1);
        bpack[(size_t(nt) * size_t(nb) + size_t(b)) * 32 + lane] =
            valid ? make_uint2(w0, w1) : make_uint2(0u, 0u);
        if (t4 == 0) bscale[size_t(b) * 16 + tok] = valid ? sc : 0.0f;
        if (xq != nullptr && valid) {
            const size_t off = size_t(tok) * size_t(I) + kbase;
            *reinterpret_cast<uint32_t*>(xq + off) = w0;
            *reinterpret_cast<uint32_t*>(xq + off + 16) = w1;
            if (t4 == 0) xsc[size_t(tok) * size_t(nb) + b] = sc;
        }
    }
}

template <int TT, int NT, DenseQuant Q>
__global__ void __launch_bounds__(256) q8_gemm_packed_kernel(
    const uint4* __restrict__ wpack, const uint8_t* __restrict__ whip,
    const uint32_t* __restrict__ wsc_pack, int O, int I, int nb,
    const uint2* __restrict__ bpack, const float* __restrict__ bscale, float* __restrict__ y) {
    constexpr int kWarps = 8;
    __shared__ float smem[kWarps][NT * 8][16];
    const int tile = blockIdx.x;
    if (tile * 16 >= O) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    // Contiguous K range per warp; deterministic in-order reduction below.
    const int b0 = (warp * nb) / kWarps;
    const int b1 = ((warp + 1) * nb) / kWarps;
    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[nt][k] = 0.0f;
    const size_t tile_base = size_t(tile) * size_t(nb);
    // P5B-2A/3B-1: software prefetch of packed weight tiles hiding DRAM
    // latency; arithmetic order unchanged (bit-identical). Depth
    // Q4_PACKED_GEMM_PREFETCH_AHEAD (2 = two-ahead 3-stage, 1 = one-ahead).
    if (b0 < b1) {
        typename WFragT<Q>::type raw0 =
            load_w_raw<Q>(wpack, whip, (tile_base + size_t(b0)) * 32 + lane);
        uint32_t s0 = wsc_pack[(tile_base + size_t(b0)) * 8 + g];
#if Q4_PACKED_GEMM_PREFETCH_AHEAD >= 2
        typename WFragT<Q>::type raw1{};
        uint32_t s1 = 0u;
        if (b0 + 1 < b1) {
            raw1 = load_w_raw<Q>(wpack, whip, (tile_base + size_t(b0 + 1)) * 32 + lane);
            s1 = wsc_pack[(tile_base + size_t(b0 + 1)) * 8 + g];
        }
        for (int b = b0; b < b1; ++b) {
            typename WFragT<Q>::type raw2{};
            uint32_t s2 = 0u;
            if (b + 2 < b1) {
                raw2 = load_w_raw<Q>(wpack, whip, (tile_base + size_t(b + 2)) * 32 + lane);
                s2 = wsc_pack[(tile_base + size_t(b + 2)) * 8 + g];
            }
            const float2 ws = __half22float2(*reinterpret_cast<const __half2*>(&s0));
            uint32_t a[4];
            unpack_w_raw<Q>(raw0, a);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const uint2 bv = bpack[(size_t(nt) * size_t(nb) + size_t(b)) * 32 + lane];
                int32_t c[4] = {0, 0, 0, 0};
                q4cuda::mma_m16n8k32_s8(c, a, bv.x, bv.y, c);
                const float2 xs =
                    *reinterpret_cast<const float2*>(bscale + size_t(b) * 16 + nt * 8 + t4 * 2);
                acc[nt][0] = fmaf(float(c[0]), ws.x * xs.x, acc[nt][0]);
                acc[nt][1] = fmaf(float(c[1]), ws.x * xs.y, acc[nt][1]);
                acc[nt][2] = fmaf(float(c[2]), ws.y * xs.x, acc[nt][2]);
                acc[nt][3] = fmaf(float(c[3]), ws.y * xs.y, acc[nt][3]);
            }
            raw0 = raw1;
            s0 = s1;
            raw1 = raw2;
            s1 = s2;
        }
#else
        for (int b = b0; b < b1; ++b) {
            typename WFragT<Q>::type raw1{};
            uint32_t s1 = 0u;
            if (b + 1 < b1) {
                raw1 = load_w_raw<Q>(wpack, whip, (tile_base + size_t(b + 1)) * 32 + lane);
                s1 = wsc_pack[(tile_base + size_t(b + 1)) * 8 + g];
            }
            const float2 ws = __half22float2(*reinterpret_cast<const __half2*>(&s0));
            uint32_t a[4];
            unpack_w_raw<Q>(raw0, a);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const uint2 bv = bpack[(size_t(nt) * size_t(nb) + size_t(b)) * 32 + lane];
                int32_t c[4] = {0, 0, 0, 0};
                q4cuda::mma_m16n8k32_s8(c, a, bv.x, bv.y, c);
                const float2 xs =
                    *reinterpret_cast<const float2*>(bscale + size_t(b) * 16 + nt * 8 + t4 * 2);
                acc[nt][0] = fmaf(float(c[0]), ws.x * xs.x, acc[nt][0]);
                acc[nt][1] = fmaf(float(c[1]), ws.x * xs.y, acc[nt][1]);
                acc[nt][2] = fmaf(float(c[2]), ws.y * xs.x, acc[nt][2]);
                acc[nt][3] = fmaf(float(c[3]), ws.y * xs.y, acc[nt][3]);
            }
            raw0 = raw1;
            s0 = s1;
        }
#endif
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int n0 = nt * 8 + t4 * 2;
        smem[warp][n0][g] = acc[nt][0];
        smem[warp][n0 + 1][g] = acc[nt][1];
        smem[warp][n0][g + 8] = acc[nt][2];
        smem[warp][n0 + 1][g + 8] = acc[nt][3];
    }
    __syncthreads();
    if (tid < TT * 16) {
        const int n = tid >> 4;
        const int r = tid & 15;
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) v += smem[w][n][r];
        y[size_t(n) * size_t(O) + size_t(tile) * 16 + r] = v;
    }
}

// P5B-3B-1: fused GDN in_proj_qkv + in_proj_z packed GEMM over a single
// contiguous [O0+O1][I] weight layout (tiles 0..O0/16-1 -> y0 [T][O0], the
// rest -> y1 [T][O1]). Per-output arithmetic identical to q8_gemm_packed_kernel.
// P5B-4: Q4 selects packed Q4_0 weight fragments (uint2, WFragT/unpack_w_raw)
// with the same scale table and MMA math.
template <int TT, int NT, DenseQuant Q>
__global__ void __launch_bounds__(256) q8_gemm_packed_qkvz_kernel(
    const uint4* __restrict__ wpack, const uint8_t* __restrict__ whip,
    const uint32_t* __restrict__ wsc_pack, int O0,
    float* __restrict__ y0, int O1, float* __restrict__ y1, int nb,
    const uint2* __restrict__ bpack, const float* __restrict__ bscale) {
    constexpr int kWarps = 8;
    __shared__ float smem[kWarps][NT * 8][16];
    const int blk = blockIdx.x;
    const int n0 = O0 >> 4;
    int O;
    float* y;
    int tile;
    if (blk < n0) {
        O = O0; y = y0; tile = blk;
    } else {
        O = O1; y = y1; tile = blk - n0;
    }
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int b0 = (warp * nb) / kWarps;
    const int b1 = ((warp + 1) * nb) / kWarps;
    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[nt][k] = 0.0f;
    // Combined weight tile index equals the global block index.
    const size_t wtile_base = size_t(blk) * size_t(nb);
    if (b0 < b1) {
        typename WFragT<Q>::type raw0 =
            load_w_raw<Q>(wpack, whip, (wtile_base + size_t(b0)) * 32 + lane);
        uint32_t s0 = wsc_pack[(wtile_base + size_t(b0)) * 8 + g];
#if Q4_PACKED_GEMM_PREFETCH_AHEAD >= 2
        typename WFragT<Q>::type raw1{};
        uint32_t s1 = 0u;
        if (b0 + 1 < b1) {
            raw1 = load_w_raw<Q>(wpack, whip, (wtile_base + size_t(b0 + 1)) * 32 + lane);
            s1 = wsc_pack[(wtile_base + size_t(b0 + 1)) * 8 + g];
        }
        for (int b = b0; b < b1; ++b) {
            typename WFragT<Q>::type raw2{};
            uint32_t s2 = 0u;
            if (b + 2 < b1) {
                raw2 = load_w_raw<Q>(wpack, whip, (wtile_base + size_t(b + 2)) * 32 + lane);
                s2 = wsc_pack[(wtile_base + size_t(b + 2)) * 8 + g];
            }
            const float2 ws = __half22float2(*reinterpret_cast<const __half2*>(&s0));
            uint32_t a[4];
            unpack_w_raw<Q>(raw0, a);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const uint2 bv = bpack[(size_t(nt) * size_t(nb) + size_t(b)) * 32 + lane];
                int32_t c[4] = {0, 0, 0, 0};
                q4cuda::mma_m16n8k32_s8(c, a, bv.x, bv.y, c);
                const float2 xs =
                    *reinterpret_cast<const float2*>(bscale + size_t(b) * 16 + nt * 8 + t4 * 2);
                acc[nt][0] = fmaf(float(c[0]), ws.x * xs.x, acc[nt][0]);
                acc[nt][1] = fmaf(float(c[1]), ws.x * xs.y, acc[nt][1]);
                acc[nt][2] = fmaf(float(c[2]), ws.y * xs.x, acc[nt][2]);
                acc[nt][3] = fmaf(float(c[3]), ws.y * xs.y, acc[nt][3]);
            }
            raw0 = raw1;
            s0 = s1;
            raw1 = raw2;
            s1 = s2;
        }
#else
        for (int b = b0; b < b1; ++b) {
            typename WFragT<Q>::type raw1{};
            uint32_t s1 = 0u;
            if (b + 1 < b1) {
                raw1 = load_w_raw<Q>(wpack, whip, (wtile_base + size_t(b + 1)) * 32 + lane);
                s1 = wsc_pack[(wtile_base + size_t(b + 1)) * 8 + g];
            }
            const float2 ws = __half22float2(*reinterpret_cast<const __half2*>(&s0));
            uint32_t a[4];
            unpack_w_raw<Q>(raw0, a);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const uint2 bv = bpack[(size_t(nt) * size_t(nb) + size_t(b)) * 32 + lane];
                int32_t c[4] = {0, 0, 0, 0};
                q4cuda::mma_m16n8k32_s8(c, a, bv.x, bv.y, c);
                const float2 xs =
                    *reinterpret_cast<const float2*>(bscale + size_t(b) * 16 + nt * 8 + t4 * 2);
                acc[nt][0] = fmaf(float(c[0]), ws.x * xs.x, acc[nt][0]);
                acc[nt][1] = fmaf(float(c[1]), ws.x * xs.y, acc[nt][1]);
                acc[nt][2] = fmaf(float(c[2]), ws.y * xs.x, acc[nt][2]);
                acc[nt][3] = fmaf(float(c[3]), ws.y * xs.y, acc[nt][3]);
            }
            raw0 = raw1;
            s0 = s1;
        }
#endif
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int n0c = nt * 8 + t4 * 2;
        smem[warp][n0c][g] = acc[nt][0];
        smem[warp][n0c + 1][g] = acc[nt][1];
        smem[warp][n0c][g + 8] = acc[nt][2];
        smem[warp][n0c + 1][g + 8] = acc[nt][3];
    }
    __syncthreads();
    if (tid < TT * 16) {
        const int n = tid >> 4;
        const int r = tid & 15;
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) v += smem[w][n][r];
        y[size_t(n) * size_t(O) + size_t(tile) * 16 + r] = v;
    }
}


// P5K-2C-1: single-launch fused QSA q+k+v packed GEMM. Grid spans all output
// tiles of the three independent packed matrices (Oq/16 + Ok/16 + Ov/16
// blocks); each block selects its weight/scale/output pointers and O stride
// by blockIdx. No weight repacking, no extra VRAM; per-output arithmetic is
// identical to three q8_gemm_packed_kernel launches (bit-exact).
template <int TT, int NT, DenseQuant Q>
__global__ void __launch_bounds__(256) q8_gemm_packed_qkv3_kernel(
    const uint4* __restrict__ wq, const uint8_t* __restrict__ hq,
    const uint32_t* __restrict__ sq, int Oq, float* __restrict__ yq,
    const uint4* __restrict__ wk, const uint8_t* __restrict__ hk,
    const uint32_t* __restrict__ sk, int Ok, float* __restrict__ yk,
    const uint4* __restrict__ wv, const uint8_t* __restrict__ hv,
    const uint32_t* __restrict__ sv, int Ov, float* __restrict__ yv,
    int nb, const uint2* __restrict__ bpack, const float* __restrict__ bscale) {
    constexpr int kWarps = 8;
    __shared__ float smem[kWarps][NT * 8][16];
    const int blk = blockIdx.x;
    const int nq = Oq >> 4;
    const int nk = Ok >> 4;
    const uint4* wpack;
    const uint8_t* whip;
    const uint32_t* wsc_pack;
    int O;
    float* y;
    int tile;
    if (blk < nq) {
        wpack = wq; whip = hq; wsc_pack = sq; O = Oq; y = yq; tile = blk;
    } else if (blk < nq + nk) {
        wpack = wk; whip = hk; wsc_pack = sk; O = Ok; y = yk; tile = blk - nq;
    } else {
        wpack = wv; whip = hv; wsc_pack = sv; O = Ov; y = yv; tile = blk - nq - nk;
    }
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int b0 = (warp * nb) / kWarps;
    const int b1 = ((warp + 1) * nb) / kWarps;
    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[nt][k] = 0.0f;
    const size_t tile_base = size_t(tile) * size_t(nb);
    if (b0 < b1) {
        typename WFragT<Q>::type raw0 =
            load_w_raw<Q>(wpack, whip, (tile_base + size_t(b0)) * 32 + lane);
        uint32_t s0 = wsc_pack[(tile_base + size_t(b0)) * 8 + g];
#if Q4_PACKED_GEMM_PREFETCH_AHEAD >= 2
        typename WFragT<Q>::type raw1{};
        uint32_t s1 = 0u;
        if (b0 + 1 < b1) {
            raw1 = load_w_raw<Q>(wpack, whip, (tile_base + size_t(b0 + 1)) * 32 + lane);
            s1 = wsc_pack[(tile_base + size_t(b0 + 1)) * 8 + g];
        }
        for (int b = b0; b < b1; ++b) {
            typename WFragT<Q>::type raw2{};
            uint32_t s2 = 0u;
            if (b + 2 < b1) {
                raw2 = load_w_raw<Q>(wpack, whip, (tile_base + size_t(b + 2)) * 32 + lane);
                s2 = wsc_pack[(tile_base + size_t(b + 2)) * 8 + g];
            }
            const float2 ws = __half22float2(*reinterpret_cast<const __half2*>(&s0));
            uint32_t a[4];
            unpack_w_raw<Q>(raw0, a);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const uint2 bv = bpack[(size_t(nt) * size_t(nb) + size_t(b)) * 32 + lane];
                int32_t c[4] = {0, 0, 0, 0};
                q4cuda::mma_m16n8k32_s8(c, a, bv.x, bv.y, c);
                const float2 xs =
                    *reinterpret_cast<const float2*>(bscale + size_t(b) * 16 + nt * 8 + t4 * 2);
                acc[nt][0] = fmaf(float(c[0]), ws.x * xs.x, acc[nt][0]);
                acc[nt][1] = fmaf(float(c[1]), ws.x * xs.y, acc[nt][1]);
                acc[nt][2] = fmaf(float(c[2]), ws.y * xs.x, acc[nt][2]);
                acc[nt][3] = fmaf(float(c[3]), ws.y * xs.y, acc[nt][3]);
            }
            raw0 = raw1;
            s0 = s1;
            raw1 = raw2;
            s1 = s2;
        }
#else
        for (int b = b0; b < b1; ++b) {
            typename WFragT<Q>::type raw1{};
            uint32_t s1 = 0u;
            if (b + 1 < b1) {
                raw1 = load_w_raw<Q>(wpack, whip, (tile_base + size_t(b + 1)) * 32 + lane);
                s1 = wsc_pack[(tile_base + size_t(b + 1)) * 8 + g];
            }
            const float2 ws = __half22float2(*reinterpret_cast<const __half2*>(&s0));
            uint32_t a[4];
            unpack_w_raw<Q>(raw0, a);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const uint2 bv = bpack[(size_t(nt) * size_t(nb) + size_t(b)) * 32 + lane];
                int32_t c[4] = {0, 0, 0, 0};
                q4cuda::mma_m16n8k32_s8(c, a, bv.x, bv.y, c);
                const float2 xs =
                    *reinterpret_cast<const float2*>(bscale + size_t(b) * 16 + nt * 8 + t4 * 2);
                acc[nt][0] = fmaf(float(c[0]), ws.x * xs.x, acc[nt][0]);
                acc[nt][1] = fmaf(float(c[1]), ws.x * xs.y, acc[nt][1]);
                acc[nt][2] = fmaf(float(c[2]), ws.y * xs.x, acc[nt][2]);
                acc[nt][3] = fmaf(float(c[3]), ws.y * xs.y, acc[nt][3]);
            }
            raw0 = raw1;
            s0 = s1;
        }
#endif
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int n0 = nt * 8 + t4 * 2;
        smem[warp][n0][g] = acc[nt][0];
        smem[warp][n0 + 1][g] = acc[nt][1];
        smem[warp][n0][g + 8] = acc[nt][2];
        smem[warp][n0 + 1][g + 8] = acc[nt][3];
    }
    __syncthreads();
    if (tid < TT * 16) {
        const int n = tid >> 4;
        const int r = tid & 15;
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) v += smem[w][n][r];
        y[size_t(n) * size_t(O) + size_t(tile) * 16 + r] = v;
    }
}


// P5B-2B: multi-matrix packed Q8 GEMM for T=8 (DFlash2 q/k/v, gate/up).
// Block ranges of 16 output rows map to up to 3 packed matrices sharing the
// same T=8 activation bpack/bscale and input width I (O2==0 -> 2 matrices).
template <DenseQuant Q>
__global__ void __launch_bounds__(256)
q8_gemm_packed_multi_t8_kernel(
    const uint4* __restrict__ w0, const uint8_t* __restrict__ h0,
    const uint32_t* __restrict__ s0, int O0, float* __restrict__ y0,
    const uint4* __restrict__ w1, const uint8_t* __restrict__ h1,
    const uint32_t* __restrict__ s1, int O1, float* __restrict__ y1,
    const uint4* __restrict__ w2, const uint8_t* __restrict__ h2,
    const uint32_t* __restrict__ s2, int O2, float* __restrict__ y2,
    const uint2* __restrict__ bpack, const float* __restrict__ bscale, int I) {
    constexpr int kWarps = 8;
    __shared__ float smem[kWarps][8][16];
    const int nb = I >> 5;
    const int n0 = O0 >> 4;
    const int n1 = O1 > 0 ? (O1 >> 4) : 0;
    const int blk = blockIdx.x;
    const uint4* wpack;
    const uint8_t* whip;
    const uint32_t* wsc_pack;
    int O;
    float* y;
    int tile;
    if (blk < n0) {
        wpack = w0; whip = h0; wsc_pack = s0; O = O0; y = y0; tile = blk;
    } else if (blk < n0 + n1) {
        wpack = w1; whip = h1; wsc_pack = s1; O = O1; y = y1; tile = blk - n0;
    } else {
        wpack = w2; whip = h2; wsc_pack = s2; O = O2; y = y2; tile = blk - n0 - n1;
    }
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int b0 = (warp * nb) / kWarps;
    const int b1 = ((warp + 1) * nb) / kWarps;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const size_t tile_base = size_t(tile) * size_t(nb);
    if (b0 < b1) {
        typename WFragT<Q>::type raw =
            load_w_raw<Q>(wpack, whip, (tile_base + size_t(b0)) * 32 + lane);
        uint32_t wsv = wsc_pack[(tile_base + size_t(b0)) * 8 + g];
        for (int b = b0; b < b1; ++b) {
            typename WFragT<Q>::type raw_next{};
            uint32_t wsv_next = 0u;
            if (b + 1 < b1) {
                raw_next = load_w_raw<Q>(wpack, whip, (tile_base + size_t(b + 1)) * 32 + lane);
                wsv_next = wsc_pack[(tile_base + size_t(b + 1)) * 8 + g];
            }
            const float2 ws = __half22float2(*reinterpret_cast<const __half2*>(&wsv));
            uint32_t a[4];
            unpack_w_raw<Q>(raw, a);
            const uint2 bv = bpack[size_t(b) * 32 + lane];
            int32_t c[4] = {0, 0, 0, 0};
            q4cuda::mma_m16n8k32_s8(c, a, bv.x, bv.y, c);
            const float xs0 = bscale[size_t(b) * 16 + t4 * 2];
            const float xs1 = bscale[size_t(b) * 16 + t4 * 2 + 1];
            acc[0] = fmaf(float(c[0]), ws.x * xs0, acc[0]);
            acc[1] = fmaf(float(c[1]), ws.x * xs1, acc[1]);
            acc[2] = fmaf(float(c[2]), ws.y * xs0, acc[2]);
            acc[3] = fmaf(float(c[3]), ws.y * xs1, acc[3]);
            raw = raw_next;
            wsv = wsv_next;
        }
    }
    const int n0c = t4 * 2;
    smem[warp][n0c][g] = acc[0];
    smem[warp][n0c + 1][g] = acc[1];
    smem[warp][n0c][g + 8] = acc[2];
    smem[warp][n0c + 1][g + 8] = acc[3];
    __syncthreads();
    if (tid < 8 * 16) {
        const int n = tid >> 4;
        const int r = tid & 15;
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) v += smem[w][n][r];
        y[size_t(n) * size_t(O) + size_t(tile) * 16 + r] = v;
    }
}

// P5B-2B: packed Q8 GEMM + grouped dynamic residual conv epilogue for T=8:
//   hidden[t,e] += c0(t,e) * proj[t,e] + (t>0 ? c1(t,e) * proj[t-1,e] : 0)
// (which selects the layer's conv bank; base/dyn as in draft_conv_kernel).
template <DenseQuant Q>
__global__ void __launch_bounds__(256)
q8_gemm_packed_conv_t8_kernel(
    const uint4* __restrict__ wpack, const uint8_t* __restrict__ whip,
    const uint32_t* __restrict__ wsc_pack, int O, int I,
    const uint2* __restrict__ bpack, const float* __restrict__ bscale,
    const float* __restrict__ base, const float* __restrict__ dyn, int which,
    float* __restrict__ hidden) {
    constexpr int kWarps = 8;
    constexpr int kH = 2048;
    __shared__ float smem[kWarps][8][16];
    __shared__ float sconv[8][16];
    const int nb = I >> 5;
    const int tile = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int b0 = (warp * nb) / kWarps;
    const int b1 = ((warp + 1) * nb) / kWarps;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const size_t tile_base = size_t(tile) * size_t(nb);
    if (b0 < b1) {
        typename WFragT<Q>::type raw =
            load_w_raw<Q>(wpack, whip, (tile_base + size_t(b0)) * 32 + lane);
        uint32_t wsv = wsc_pack[(tile_base + size_t(b0)) * 8 + g];
        for (int b = b0; b < b1; ++b) {
            typename WFragT<Q>::type raw_next{};
            uint32_t wsv_next = 0u;
            if (b + 1 < b1) {
                raw_next = load_w_raw<Q>(wpack, whip, (tile_base + size_t(b + 1)) * 32 + lane);
                wsv_next = wsc_pack[(tile_base + size_t(b + 1)) * 8 + g];
            }
            const float2 ws = __half22float2(*reinterpret_cast<const __half2*>(&wsv));
            uint32_t a[4];
            unpack_w_raw<Q>(raw, a);
            const uint2 bv = bpack[size_t(b) * 32 + lane];
            int32_t c[4] = {0, 0, 0, 0};
            q4cuda::mma_m16n8k32_s8(c, a, bv.x, bv.y, c);
            const float xs0 = bscale[size_t(b) * 16 + t4 * 2];
            const float xs1 = bscale[size_t(b) * 16 + t4 * 2 + 1];
            acc[0] = fmaf(float(c[0]), ws.x * xs0, acc[0]);
            acc[1] = fmaf(float(c[1]), ws.x * xs1, acc[1]);
            acc[2] = fmaf(float(c[2]), ws.y * xs0, acc[2]);
            acc[3] = fmaf(float(c[3]), ws.y * xs1, acc[3]);
            raw = raw_next;
            wsv = wsv_next;
        }
    }
    const int n0c = t4 * 2;
    smem[warp][n0c][g] = acc[0];
    smem[warp][n0c + 1][g] = acc[1];
    smem[warp][n0c][g + 8] = acc[2];
    smem[warp][n0c + 1][g + 8] = acc[3];
    __syncthreads();
    if (tid < 8 * 16) {
        const int n = tid >> 4;
        const int r = tid & 15;
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) v += smem[w][n][r];
        sconv[n][r] = v;
    }
    __syncthreads();
    if (tid < 8 * 16) {
        const int n = tid >> 4;
        const int r = tid & 15;
        const int e = tile * 16 + r;
        const int dbase = which * 256;
        const int base_w = which * 4096;
        const float d0 = dyn[size_t(n) * 512 + dbase + tile];
        const float d1 = dyn[size_t(n) * 512 + dbase + 128 + tile];
        const float c0 = base[base_w + e] + d0;
        const float c1 = base[base_w + kH + e] + d1;
        const float xv = sconv[n][r];
        const float xp = n > 0 ? sconv[n - 1][r] : 0.0f;
        float* dst = hidden + size_t(n) * kH + e;
        const float res = *dst;
        *dst = res + fmaf(c0, xv, c1 * xp);
    }
}

// P5a clean per-32-block Q8_0 GEMM/GEMV (no weight residual).
// No per-block shared-memory staging of the activation: the Q8 activation
// fits in the 128 KiB L1 and is shared across every warp/block on the SM;
// streaming (cs) weight loads use evict-first so they do not thrash it.
// Each warp owns ROWS output rows (2 for T<=8, 1 above) and reuses every
// activation load across the rows, halving L1 activation traffic. Weights
// (16B/lane + 1 f16 scale per 2 lanes) are software-prefetched one 512-K
// chunk ahead to hide DRAM latency.
template <int ROWS>
__device__ __forceinline__ void q8_load_chunk(const int8_t* __restrict__ w,
                                              const uint16_t* __restrict__ ws, int O, int I,
                                              int nb, int o0, int ch, int lane,
                                              uint32_t wv[ROWS][4], float sc[ROWS]) {
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const int o = o0 + r;
        if (o < O) {
            const size_t roff = size_t(o) * size_t(I);
            const int off = ch * 512 + lane * 16;
            uint32_t a, b, c, d;
            q4cuda::ld_global_cs_v4_b32(
                reinterpret_cast<const uint32_t*>(w + roff + off), a, b, c, d);
            wv[r][0] = a; wv[r][1] = b; wv[r][2] = c; wv[r][3] = d;
            sc[r] = __half2float(__ushort_as_half(ws[size_t(o) * size_t(nb) + ch * 16 + (lane >> 1)]));
        } else {
            wv[r][0] = wv[r][1] = wv[r][2] = wv[r][3] = 0u;
            sc[r] = 0.0f;
        }
    }
}

template <int TT, int ROWS>
__global__ void __launch_bounds__(256) q8_gemm_v2_kernel(
    const int8_t* __restrict__ w, const uint16_t* __restrict__ ws, int O, int I,
    const int8_t* __restrict__ xq, const float* __restrict__ xsc, float* __restrict__ y) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int o0 = (blockIdx.x * 8 + warp) * ROWS;
    if (o0 >= O) return;
    const int nb = I >> 5;
    const int nch = I >> 9;  // 512-element chunks
    float acc[ROWS][TT];
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int t = 0; t < TT; ++t) acc[r][t] = 0.0f;
    uint32_t wcur[ROWS][4];
    float sccur[ROWS];
    q8_load_chunk<ROWS>(w, ws, O, I, nb, o0, 0, lane, wcur, sccur);
    for (int ch = 0; ch < nch; ++ch) {
        uint32_t wnxt[ROWS][4];
        float scnxt[ROWS];
        if (ch + 1 < nch)
            q8_load_chunk<ROWS>(w, ws, O, I, nb, o0, ch + 1, lane, wnxt, scnxt);
        const int off = ch * 512 + lane * 16;
        const int blk = ch * 16 + (lane >> 1);
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const size_t xo = size_t(t) * size_t(I) + off;
            const uint4 a1v = *reinterpret_cast<const uint4*>(xq + xo);
            const float xs1 = xsc[size_t(t) * size_t(nb) + blk];
            const uint32_t a1[4] = {a1v.x, a1v.y, a1v.z, a1v.w};
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                int s1 = 0;
#pragma unroll
                for (int k = 0; k < 4; ++k) s1 = __dp4a(int(wcur[r][k]), int(a1[k]), s1);
                acc[r][t] = fmaf(float(s1), sccur[r] * xs1, acc[r][t]);
            }
        }
        if (ch + 1 < nch) {
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                wcur[r][0] = wnxt[r][0];
                wcur[r][1] = wnxt[r][1];
                wcur[r][2] = wnxt[r][2];
                wcur[r][3] = wnxt[r][3];
                sccur[r] = scnxt[r];
            }
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const int o = o0 + r;
        if (o >= O) continue;
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            float v = acc[r][t];
            v += __shfl_xor_sync(0xffffffffu, v, 16);
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (lane == 0) y[size_t(t) * size_t(O) + o] = v;
        }
    }
}

template <int TT>
void launch_q8(const Q8MatrixGpu& W, const DenseScratch& sc, float* y, cudaStream_t stream) {
    if (W.packed) {
        constexpr int NT = (TT <= 8) ? 1 : 2;
#define Q8_PACKED_CASE(QB)                                                       \
    q8_gemm_packed_kernel<TT, NT, QB><<<W.O / 16, 256, 0, stream>>>(             \
        reinterpret_cast<const uint4*>(W.w), W.hi,                               \
        reinterpret_cast<const uint32_t*>(W.scale), W.O, W.I, W.I / 32, sc.bpack, \
        sc.bscale, y)
        switch (W.quant) {
            case Q4: Q8_PACKED_CASE(Q4); break;
            case Q5: Q8_PACKED_CASE(Q5); break;
            case Q6: Q8_PACKED_CASE(Q6); break;
            default: Q8_PACKED_CASE(Q8); break;
        }
#undef Q8_PACKED_CASE
        return;
    }
    constexpr int ROWS = (TT <= 8) ? 2 : 1;
    const int blocks = (W.O + 8 * ROWS - 1) / (8 * ROWS);
    q8_gemm_v2_kernel<TT, ROWS><<<blocks, 256, 0, stream>>>(W.w, W.scale, W.O, W.I, sc.xq, sc.xsc,
                                                            y);
}

// ---------------------------------------------------------------------------
// F16 linear (warp-per-output-row, 4-warp K-split, 16B vector weight loads)
// ---------------------------------------------------------------------------
// P5a F16 GEMV/GEMV-batched: warp-per-ROWS rows, 8 warps/block, 8 halfs per
// lane per 256-element K chunk, no shared reductions or barriers. Chosen grid
// spreads the few hundred row-warps over ~33-48 blocks so x stays L1/L2-hot.
template <int TT, int ROWS>
__global__ void __launch_bounds__(256) f16_gemv_v3_kernel(
    const uint16_t* __restrict__ w, int O, int I, const float* __restrict__ x,
    float* __restrict__ y) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int r0 = (blockIdx.x * 8 + warp) * ROWS;
    if (r0 >= O) return;
    const int nch = I >> 8;  // 256 elements per warp chunk; I multiple of 256
    float acc[ROWS][TT];
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int t = 0; t < TT; ++t) acc[r][t] = 0.0f;
    for (int ch = 0; ch < nch; ++ch) {
        const int off = ch * 256 + lane * 8;
        float wf[ROWS][8];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const int o = r0 + r;
            uint32_t a = 0, b = 0, c = 0, d = 0;
            if (o < O) {
                q4cuda::ld_global_cs_v4_b32(
                    reinterpret_cast<const uint32_t*>(w + size_t(o) * size_t(I) + off),
                    a, b, c, d);
            }
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&a));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&b));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&c));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&d));
            wf[r][0] = f0.x; wf[r][1] = f0.y; wf[r][2] = f1.x; wf[r][3] = f1.y;
            wf[r][4] = f2.x; wf[r][5] = f2.y; wf[r][6] = f3.x; wf[r][7] = f3.y;
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const float* xp = x + size_t(t) * size_t(I) + off;
            const float4 xa = *reinterpret_cast<const float4*>(xp);
            const float4 xb = *reinterpret_cast<const float4*>(xp + 4);
            const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
#pragma unroll
                for (int k = 0; k < 8; ++k) acc[r][t] = fmaf(wf[r][k], xv[k], acc[r][t]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const int o = r0 + r;
        if (o >= O) continue;
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            float v = acc[r][t];
            v += __shfl_xor_sync(0xffffffffu, v, 16);
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (lane == 0) y[size_t(t) * size_t(O) + o] = v;
        }
    }
}

template <int TT>
void launch_f16_v2(const uint16_t* W, int O, int I, const float* x, float* y,
                   cudaStream_t stream) {
    const int ROWS = (O >= 1024) ? 2 : 1;
    const int warps = (O + ROWS - 1) / ROWS;
    const int blocks = (warps + 7) / 8;
    if (ROWS == 2)
        f16_gemv_v3_kernel<TT, 2><<<blocks, 256, 0, stream>>>(W, O, I, x, y);
    else
        f16_gemv_v3_kernel<TT, 1><<<blocks, 256, 0, stream>>>(W, O, I, x, y);
}

// P5K-1A router/shared-gate F16 linear [257, 2048] x float x: 4 output rows
// per block (65 blocks), 4 warps/block = 4 K-splits of 512 elements (2
// 256-wide chunks each). Each warp prefetches all its weight chunks for all
// 4 rows with ld.global.cs.v4.b32 before the FMA loop; the 4 K-splits are
// reduced through shared memory in fixed order 0..3. Per-(row,token) fmaf
// order (chunk ch0 then ch1, 8 elements) and split-sum order are identical
// to the previous ROWS=2 x KSPLIT=4 kernel (bit-identical outputs).
template <int TT>
__global__ void __launch_bounds__(128) f16_router_linear_kernel(
    const uint16_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y) {
    constexpr int O = 257;
    constexpr int I = Qwen4Config::kHidden;  // 2048
    constexpr int kSplits = 4;
    constexpr int kRows = 1;
    constexpr int kChunks = I / 256;  // 8
    __shared__ float sp[kRows][kSplits][TT];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;  // K split 0..3
    const int lane = tid & 31;
    const int row0 = blockIdx.x * kRows;
    const int ch0 = (warp * kChunks) / kSplits;
    float acc[kRows][TT];
#pragma unroll
    for (int r = 0; r < kRows; ++r)
#pragma unroll
        for (int t = 0; t < TT; ++t) acc[r][t] = 0.0f;
    // Prefetch all K-chunks for this warp's split (ch1 - ch0 == 2) and all
    // rows before any FMA, issuing all global loads up front.
    uint32_t wraw[2][kRows][4];
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        const int off = (ch0 + c) * 256 + lane * 8;
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            const int row = row0 + r;
            if (row < O) {
                q4cuda::ld_global_cs_v4_b32(
                    reinterpret_cast<const uint32_t*>(w + size_t(row) * size_t(I) + off),
                    wraw[c][r][0], wraw[c][r][1], wraw[c][r][2], wraw[c][r][3]);
            } else {
                wraw[c][r][0] = 0u; wraw[c][r][1] = 0u;
                wraw[c][r][2] = 0u; wraw[c][r][3] = 0u;
            }
        }
    }
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        const int off = (ch0 + c) * 256 + lane * 8;
        float wf[kRows][8];
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&wraw[c][r][0]));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&wraw[c][r][1]));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&wraw[c][r][2]));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&wraw[c][r][3]));
            wf[r][0] = f0.x; wf[r][1] = f0.y; wf[r][2] = f1.x; wf[r][3] = f1.y;
            wf[r][4] = f2.x; wf[r][5] = f2.y; wf[r][6] = f3.x; wf[r][7] = f3.y;
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const float* xp = x + size_t(t) * size_t(I) + off;
            const float4 xa = *reinterpret_cast<const float4*>(xp);
            const float4 xb = *reinterpret_cast<const float4*>(xp + 4);
            const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
#pragma unroll
                for (int k = 0; k < 8; ++k) acc[r][t] = fmaf(wf[r][k], xv[k], acc[r][t]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            float v = acc[r][t];
            v += __shfl_xor_sync(0xffffffffu, v, 16);
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (lane == 0) sp[r][warp][t] = v;
        }
    }
    __syncthreads();
    if (tid < kRows * TT) {
        const int r = tid / TT;
        const int t = tid % TT;
        const int row = row0 + r;
        if (row < O) {
            float v = sp[r][0][t];
            v += sp[r][1][t];
            v += sp[r][2][t];
            v += sp[r][3][t];
            y[size_t(t) * size_t(O) + size_t(row)] = v;
        }
    }
}

// P5A-Core shared expert gate+up+SwiGLU on packed Q8_0 mma.sync.m16n8k32:
// one block per 16 output columns (O=512 -> 32 blocks x 256 threads), 8 warps
// split K=2048 contiguously (8 kblocks each); gate and up share the same
// activation fragment; deterministic in-order shared-memory reduction.
// P5B-3A: for TT<=8 the x activation Q8_0 quantization is fused into each
// block/warp (bit-exact match to quantize_pack_kernel<1>), eliminating the
// separate q8_quantize_launch kernel; TT>8 keeps the pre-quantized bpack path.
// P5B-4b: shared expert gate/up/down use the same packed lo4 + hi + scale
// dense quantization modes as GDN/QSA (template parameter Q) via the shared
// WFragT<Q>/load_w_raw<Q>/unpack_w_raw<Q> helpers (dense_pack.cuh).
template <int TT, DenseQuant Q>
__global__ void __launch_bounds__(256) q8_gate_up_swiglu_kernel(
    const uint4* __restrict__ gw, const uint8_t* __restrict__ ghi,
    const uint32_t* __restrict__ gsc, const uint4* __restrict__ uw,
    const uint8_t* __restrict__ uhi, const uint32_t* __restrict__ usc, int I, int nb,
    const float* __restrict__ x, const uint2* __restrict__ bpack,
    const float* __restrict__ bscale, float* __restrict__ hidden) {
    constexpr int kWarps = 8;
    constexpr int NT = (TT <= 8) ? 1 : 2;
    __shared__ float sg[kWarps][NT * 8][16];
    __shared__ float su[kWarps][NT * 8][16];
    const int tile = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int b0 = (warp * nb) / kWarps;
    const int b1 = ((warp + 1) * nb) / kWarps;
    float ag[NT][4];
    float au[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            ag[nt][k] = 0.0f;
            au[nt][k] = 0.0f;
        }
    const size_t tile_base = size_t(tile) * size_t(nb);
    if (b0 < b1) {
        const size_t off0 = (tile_base + size_t(b0)) * 32 + size_t(lane);
        typename WFragT<Q>::type graw = load_w_raw<Q>(gw, ghi, off0);
        typename WFragT<Q>::type uraw = load_w_raw<Q>(uw, uhi, off0);
        uint32_t gsv = gsc[(tile_base + size_t(b0)) * 8 + g];
        uint32_t usv = usc[(tile_base + size_t(b0)) * 8 + g];
        for (int b = b0; b < b1; ++b) {
            typename WFragT<Q>::type gnext{}, unext{};
            uint32_t gsv_next = 0u, usv_next = 0u;
            if (b + 1 < b1) {
                const size_t offn = (tile_base + size_t(b + 1)) * 32 + size_t(lane);
                gnext = load_w_raw<Q>(gw, ghi, offn);
                unext = load_w_raw<Q>(uw, uhi, offn);
                gsv_next = gsc[(tile_base + size_t(b + 1)) * 8 + g];
                usv_next = usc[(tile_base + size_t(b + 1)) * 8 + g];
            }
            const float2 wsg = __half22float2(*reinterpret_cast<const __half2*>(&gsv));
            const float2 wsu = __half22float2(*reinterpret_cast<const __half2*>(&usv));
            uint32_t ga[4], ua[4];
            unpack_w_raw<Q>(graw, ga);
            unpack_w_raw<Q>(uraw, ua);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                uint2 bv;
                float xs0, xs1;
                if constexpr (TT <= 8) {
                    q8_quantize_block_fused(x, TT, I, b, lane, bv, xs0, xs1);
                } else {
                    bv = bpack[(size_t(nt) * size_t(nb) + size_t(b)) * 32 + lane];
                    xs0 = bscale[size_t(b) * 16 + nt * 8 + t4 * 2];
                    xs1 = bscale[size_t(b) * 16 + nt * 8 + t4 * 2 + 1];
                }
                int32_t cg[4] = {0, 0, 0, 0};
                int32_t cu[4] = {0, 0, 0, 0};
                q4cuda::mma_m16n8k32_s8(cg, ga, bv.x, bv.y, cg);
                q4cuda::mma_m16n8k32_s8(cu, ua, bv.x, bv.y, cu);
                ag[nt][0] = fmaf(float(cg[0]), wsg.x * xs0, ag[nt][0]);
                ag[nt][1] = fmaf(float(cg[1]), wsg.x * xs1, ag[nt][1]);
                ag[nt][2] = fmaf(float(cg[2]), wsg.y * xs0, ag[nt][2]);
                ag[nt][3] = fmaf(float(cg[3]), wsg.y * xs1, ag[nt][3]);
                au[nt][0] = fmaf(float(cu[0]), wsu.x * xs0, au[nt][0]);
                au[nt][1] = fmaf(float(cu[1]), wsu.x * xs1, au[nt][1]);
                au[nt][2] = fmaf(float(cu[2]), wsu.y * xs0, au[nt][2]);
                au[nt][3] = fmaf(float(cu[3]), wsu.y * xs1, au[nt][3]);
            }
            graw = gnext;
            uraw = unext;
            gsv = gsv_next;
            usv = usv_next;
        }
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int n0 = nt * 8 + t4 * 2;
        sg[warp][n0][g] = ag[nt][0];
        sg[warp][n0 + 1][g] = ag[nt][1];
        sg[warp][n0][g + 8] = ag[nt][2];
        sg[warp][n0 + 1][g + 8] = ag[nt][3];
        su[warp][n0][g] = au[nt][0];
        su[warp][n0 + 1][g] = au[nt][1];
        su[warp][n0][g + 8] = au[nt][2];
        su[warp][n0 + 1][g + 8] = au[nt][3];
    }
    __syncthreads();
    if (tid < TT * 16) {
        const int n = tid >> 4;
        const int r = tid & 15;
        float gv = 0.0f, uv = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            gv += sg[w][n][r];
            uv += su[w][n][r];
        }
        hidden[size_t(n) * 512 + size_t(tile) * 16 + r] = (gv / (1.0f + expf(-gv))) * uv;
    }
}

// P5A-Core shared down_proj (Q8_0 packed mma, I=512) + fused sigmoid gate:
// one block per 16 output rows (2048/16 = 128 blocks), 8 warps contiguous K
// split (2 kblocks each), deterministic reduction, gate gamma multiplies the
// down result into gated [T][2048].
// P5B-3A: for TT<=8 the hidden activation Q8_0 quantization is fused into
// each warps' 2 kblocks (bit-exact match to quantize_pack_kernel<1>).
template <int TT, DenseQuant Q, bool FUSE_COMBINE = false>
__global__ void __launch_bounds__(256) q8_down_gated_kernel(
    const uint4* __restrict__ wpack, const uint8_t* __restrict__ whip,
    const uint32_t* __restrict__ wsc_pack, int O, int I, int nb,
    const float* __restrict__ gate_vals, int gate_stride,
    const float* __restrict__ x, const uint2* __restrict__ bpack,
    const float* __restrict__ bscale, float* __restrict__ gated,
    const float* __restrict__ combine_partial = nullptr,
    float* __restrict__ combine_out = nullptr) {
    constexpr int kWarps = 8;
    constexpr int NT = (TT <= 8) ? 1 : 2;
    __shared__ float smem[kWarps][NT * 8][16];
    __shared__ float sgamma[TT];
    const int tile = blockIdx.x;
    const int tid = threadIdx.x;
    if (tid < TT)
        sgamma[tid] = 1.0f / (1.0f + expf(-gate_vals[size_t(tid) * size_t(gate_stride)]));
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int b0 = (warp * nb) / kWarps;
    const int b1 = ((warp + 1) * nb) / kWarps;
    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[nt][k] = 0.0f;
    const size_t tile_base = size_t(tile) * size_t(nb);
    if (b0 < b1) {
        typename WFragT<Q>::type araw =
            load_w_raw<Q>(wpack, whip, (tile_base + size_t(b0)) * 32 + lane);
        uint32_t wsv = wsc_pack[(tile_base + size_t(b0)) * 8 + g];
        for (int b = b0; b < b1; ++b) {
            typename WFragT<Q>::type anext{};
            uint32_t wsv_next = 0u;
            if (b + 1 < b1) {
                anext = load_w_raw<Q>(wpack, whip, (tile_base + size_t(b + 1)) * 32 + lane);
                wsv_next = wsc_pack[(tile_base + size_t(b + 1)) * 8 + g];
            }
            const float2 ws = __half22float2(*reinterpret_cast<const __half2*>(&wsv));
            uint32_t a[4];
            unpack_w_raw<Q>(araw, a);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                uint2 bv;
                float xs0, xs1;
                if constexpr (TT <= 8) {
                    q8_quantize_block_fused(x, TT, I, b, lane, bv, xs0, xs1);
                } else {
                    bv = bpack[(size_t(nt) * size_t(nb) + size_t(b)) * 32 + lane];
                    xs0 = bscale[size_t(b) * 16 + nt * 8 + t4 * 2];
                    xs1 = bscale[size_t(b) * 16 + nt * 8 + t4 * 2 + 1];
                }
                int32_t c[4] = {0, 0, 0, 0};
                q4cuda::mma_m16n8k32_s8(c, a, bv.x, bv.y, c);
                acc[nt][0] = fmaf(float(c[0]), ws.x * xs0, acc[nt][0]);
                acc[nt][1] = fmaf(float(c[1]), ws.x * xs1, acc[nt][1]);
                acc[nt][2] = fmaf(float(c[2]), ws.y * xs0, acc[nt][2]);
                acc[nt][3] = fmaf(float(c[3]), ws.y * xs1, acc[nt][3]);
            }
            araw = anext;
            wsv = wsv_next;
        }
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int n0 = nt * 8 + t4 * 2;
        smem[warp][n0][g] = acc[nt][0];
        smem[warp][n0 + 1][g] = acc[nt][1];
        smem[warp][n0][g + 8] = acc[nt][2];
        smem[warp][n0 + 1][g + 8] = acc[nt][3];
    }
    __syncthreads();
    if (tid < TT * 16) {
        const int n = tid >> 4;
        const int r = tid & 15;
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) v += smem[w][n][r];
        const float sh = __fmul_rn(v, sgamma[n]);
        const int col = tile * 16 + r;
        if constexpr (!FUSE_COMBINE) {
            gated[size_t(n) * size_t(O) + col] = sh;
        } else {
            // P7C-5A cold==0 fused combine: sum the 8 routed partial rows in
            // canonical k=0..7 order, then add the shared-expert output.
            // Explicit rn ops prevent contraction into FMA so the result is
            // bit-identical to moe_combine_add_kernel's (rounded sh_gated) add.
            const float* prow = combine_partial + size_t(n * 8) * 2048 + col;
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) sum = __fadd_rn(sum, prow[size_t(k) * 2048]);
            combine_out[size_t(n) * size_t(O) + col] = __fadd_rn(sum, sh);
        }
    }
}

// ---------------------------------------------------------------------------
// 5-bit EXL3 lm_head
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t mul1_pair_packed(uint32_t s0, uint32_t s1) {
    const uint32_t p0 = s0 * q4cuda::kMul1;
    const uint32_t p1 = s1 * q4cuda::kMul1;
    uint32_t h0, h1;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(h0) : "r"(p0), "r"(0x01010101u), "r"(0x6400u));
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(h1) : "r"(p1), "r"(0x01010101u), "r"(0x6400u));
    const uint32_t packed = __byte_perm(h0, h1, 0x5410);
    uint32_t out;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(out) : "r"(packed), "r"(0x1eee1eeeu), "r"(0xc931c931u));
    return out;
}

// P5K-2C-1 / P5L-3B: lane-local EXL3 state fetch templated on rate K.
// For lane L, state j (0..7) is the 16-bit window ending at bit
// (K*(8L + j + 1) + 256K) of the circular 256K-bit tile stream (MSB-first
// words). The 8 windows span 16 + 7K bits inside 3 consecutive 16*K/4-word
// tile words W[u], W[u+1], W[u+2] (u = (A>>5) mod W, A = 8K*L + 256K + K - 16):
// a single 64-bit window Q = P96 >> o holds all 8 states at fixed offsets
// K*(7-j) from the low end (o = 80 - 7K - (A & 31)). Verified bit-identical
// to the reference per-p state extraction for K=5 (40 words) and K=6
// (48 words) on all 32 lanes.
template <int K>
struct LmHeadFetch {
    int u, u1, u2;
    bool ohi;
    int osh, oadd;
};

template <int K>
__device__ __forceinline__ LmHeadFetch<K> lm_head_fetch_init(int lane) {
    constexpr int W = 8 * K;
    const int A = 8 * K * lane + 256 * K + K - 16;
    LmHeadFetch<K> f;
    f.u = (A >> 5) % W;
    f.u1 = (f.u == W - 1) ? 0 : (f.u + 1);
    f.u2 = (f.u1 == W - 1) ? 0 : (f.u1 + 1);
    const int o = 80 - 7 * K - (A & 31);
    f.ohi = o >= 32;
    f.osh = f.ohi ? (o - 32) : o;
    f.oadd = 64 - o;
    return f;
}

template <int K>
__device__ __forceinline__ void lm_head_fetch_states(const uint32_t* tile,
                                                     const LmHeadFetch<K>& f, uint32_t st[8]) {
    const uint32_t w0 = tile[f.u];
    const uint32_t w1 = tile[f.u1];
    const uint32_t w2 = tile[f.u2];
    const uint64_t m12 = (uint64_t(w1) << 32) | uint64_t(w2);
    const uint64_t m01 = (uint64_t(w0) << 32) | uint64_t(w1);
    const uint64_t base = f.ohi ? m01 : m12;
    uint64_t Q = base >> f.osh;
    Q |= f.ohi ? 0ull : (uint64_t(w0) << f.oadd);
    const uint32_t qlo = uint32_t(Q);
    const uint32_t qhi = uint32_t(Q >> 32);
    if constexpr (K == 5) {
        st[0] = (qhi >> 3) & 0xFFFFu;
        st[1] = __funnelshift_r(qlo, qhi, 30) & 0xFFFFu;
        st[2] = __funnelshift_r(qlo, qhi, 25) & 0xFFFFu;
        st[3] = __funnelshift_r(qlo, qhi, 20) & 0xFFFFu;
        st[4] = __funnelshift_r(qlo, qhi, 15) & 0xFFFFu;
        st[5] = __funnelshift_r(qlo, qhi, 10) & 0xFFFFu;
        st[6] = __funnelshift_r(qlo, qhi, 5) & 0xFFFFu;
        st[7] = qlo & 0xFFFFu;
    } else {
        static_assert(K == 6, "lm_head_fetch_states: unsupported K");
        st[0] = (qhi >> 10) & 0xFFFFu;
        st[1] = (qhi >> 4) & 0xFFFFu;
        st[2] = __funnelshift_r(qlo, qhi, 30) & 0xFFFFu;
        st[3] = __funnelshift_r(qlo, qhi, 24) & 0xFFFFu;
        st[4] = __funnelshift_r(qlo, qhi, 18) & 0xFFFFu;
        st[5] = __funnelshift_r(qlo, qhi, 12) & 0xFFFFu;
        st[6] = __funnelshift_r(qlo, qhi, 6) & 0xFFFFu;
        st[7] = qlo & 0xFFFFu;
    }
}

__global__ void lm_head_rotate_kernel(const float* __restrict__ x,
                                      const uint16_t* __restrict__ suh,
                                      uint16_t* __restrict__ xh, int T) {
    __shared__ float s[128];
    const int tb = blockIdx.x;
    const int t = tb >> 4;
    const int ib = tb & 15;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int idx = ib * 128 + tid;
    s[tid] = x[size_t(t) * 2048 + idx] * __half2float(__ushort_as_half(suh[idx]));
    __syncthreads();
    for (int len = 1; len < 128; len <<= 1) {
        if (tid < 64) {
            const int blk = tid / len;
            const int j = tid % len;
            const int i0 = blk * 2 * len + j;
            const int i1 = i0 + len;
            const float a = s[i0], b = s[i1];
            s[i0] = a + b;
            s[i1] = a - b;
        }
        __syncthreads();
    }
    xh[size_t(t) * 2048 + idx] = __half_as_ushort(__float2half_rn(s[tid] * q4cuda::kHadScale));
}

// Pack rotated activations xh [T<=8][2048] (uint16) into the m16n8k16
// A-fragment layout consumed by lm_head_kernel<true> and
// lm_head_topk16_fused_kernel: xpack[K-tile][reg][lane], 128 K-tiles x 2 regs
// x 32 lanes u32 (32 KiB). For lane L: row = L>>2, cols 2*(L&3)+{0,1} (+0..7)
// in reg 0 and +8 halves in reg 1; rows >= T are zeroed. Each warp writes two
// fully coalesced 128 B lines per K-tile.
__global__ void lm_head_pack_x_kernel(const uint16_t* __restrict__ xh, int T,
                                      uint32_t* __restrict__ xpack) {
    const int ta = blockIdx.x;    // 0..127
    const int lane = threadIdx.x; // 0..31
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int p0 = ta * 8 + tid4;
    const uint32_t* xh32 = reinterpret_cast<const uint32_t*>(xh);
    uint32_t r0 = 0u, r1 = 0u;
    if (gid < T) {
        r0 = xh32[size_t(gid) * 1024 + p0];
        r1 = xh32[size_t(gid) * 1024 + p0 + 4];
    }
    uint32_t* dst = xpack + size_t(ta) * 64;
    dst[lane] = r0;
    dst[32 + lane] = r1;
}

// One block per 128-output vocab block; 8 warps, warp w handles 16 outputs.
// Weight tiles are 16B cp.async 3-deep pipelined (4 stages) to hide DRAM
// latency; A fragments come from the pre-converted half activation xh
// (PACKED=false, T>8) or the coalesced fragment buffer xpack (PACKED=true,
// T<=8; 32 KiB L1-resident, identical A-fragment bits so results match
// bit-for-bit).
// P5D: FUSED_ARGMAX=true skips the [T][V] logits materialization and reduces
// each warp's 128 output logits to one block-local max (val, idx) written to
// pv/pi [T][nb] (nb = O/128). Tie-break (max value, lower index wins) matches
// argmax_partial_kernel + argmax_final_kernel exactly; the final reduction
// over nb partials is argmax_final_kernel. The 5-bit extraction indices are
// packed 3-per-uint32 (8 regs instead of 24) to raise occupancy 4 -> 6 blocks
// per SM on sm_86.
template <int K, bool PACKED, bool FUSED_ARGMAX = false>
__global__ void __launch_bounds__(256) lm_head_kernel(
    const uint32_t* __restrict__ trellis, const uint16_t* __restrict__ xh,
    const uint32_t* __restrict__ xpack, const uint16_t* __restrict__ svh, int T,
    float* __restrict__ logits, int V, float* __restrict__ pv,
    int32_t* __restrict__ pi, int nb) {
    constexpr int kTi = 128;
    constexpr int kWords = 8 * K;
    constexpr int kChunks = 2 * K;  // 16B cp.async chunks per 16x16 tile
    constexpr int kStages = 4;
    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int ob = blockIdx.x;
    __shared__ __align__(16) uint32_t stiles[kStages][8][kWords];
    __shared__ float obuf[16 * 128];

    // P5K-2C-1: lane-local sequential window fetch (3 smem words + funnel
    // shifts, fixed offset schedule) replaces the 16 smem loads + 24 index
    // regs of the per-j idx0/idx1/shift extraction.
    const LmHeadFetch<K> lmf = lm_head_fetch_init<K>(lane);
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    float clo[4] = {0.f, 0.f, 0.f, 0.f};
    float chi[4] = {0.f, 0.f, 0.f, 0.f};
    const int tb = ob * 8 + w;
    const bool row0 = gid < T;
    const bool row8 = !PACKED && ((gid + 8) < T);
    const uint32_t* xh32 = reinterpret_cast<const uint32_t*>(xh);

    auto tile_ptr = [&](int ta) -> const uint32_t* {
        return trellis + (size_t(ta) * 15520 + tb) * kWords;
    };
#pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
        if (lane < kChunks) cp_async_cg_16(&stiles[s][w][lane * 4], tile_ptr(s) + lane * 4);
        cp_async_commit();
    }

    for (int ta = 0; ta < kTi; ++ta) {
        const int cur = ta & (kStages - 1);
        const int pf = ta + (kStages - 1);
        if (pf < kTi && lane < kChunks)
            cp_async_cg_16(&stiles[pf & (kStages - 1)][w][lane * 4], tile_ptr(pf) + lane * 4);
        cp_async_commit();
        cp_async_wait<kStages - 1>();
        __syncwarp();
        uint32_t st[8];
        lm_head_fetch_states<K>(stiles[cur][w], lmf, st);
        const uint32_t bh[4] = {mul1_pair_packed(st[0], st[1]), mul1_pair_packed(st[2], st[3]),
                                mul1_pair_packed(st[4], st[5]), mul1_pair_packed(st[6], st[7])};
        uint32_t a[4];
        if constexpr (PACKED) {
            const uint32_t* xp = xpack + size_t(ta) * 64;
            a[0] = xp[lane];
            a[1] = 0u;
            a[2] = xp[32 + lane];
            a[3] = 0u;
        } else {
            const int p0 = ta * 8 + tid4;
            a[0] = row0 ? xh32[size_t(gid) * 1024 + p0] : 0u;
            a[1] = row8 ? xh32[size_t(gid + 8) * 1024 + p0] : 0u;
            a[2] = row0 ? xh32[size_t(gid) * 1024 + p0 + 4] : 0u;
            a[3] = row8 ? xh32[size_t(gid + 8) * 1024 + p0 + 4] : 0u;
        }
        q4cuda::mma_m16n8k16_f32(clo, a, bh[0], bh[1], clo);
        q4cuda::mma_m16n8k16_f32(chi, a, bh[2], bh[3], chi);
        __syncwarp();
    }

    const int col0 = w * 16 + 2 * tid4;
    if (row0) {
        obuf[gid * 128 + col0] = clo[0];
        obuf[gid * 128 + col0 + 1] = clo[1];
        obuf[gid * 128 + col0 + 8] = chi[0];
        obuf[gid * 128 + col0 + 9] = chi[1];
    }
    if (row8) {
        obuf[(gid + 8) * 128 + col0] = clo[2];
        obuf[(gid + 8) * 128 + col0 + 1] = clo[3];
        obuf[(gid + 8) * 128 + col0 + 8] = chi[2];
        obuf[(gid + 8) * 128 + col0 + 9] = chi[3];
    }
    __syncthreads();
    for (int it = 0; it < 2; ++it) {
        const int tok = w * 2 + it;
        if (tok >= T) continue;
        float v[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) v[k] = obuf[tok * 128 + lane * 4 + k];
        q4cuda::fwht128_warp(v, lane);
        if constexpr (FUSED_ARGMAX) {
            float vv[4];
            int32_t ii[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int idx = ob * 128 + lane * 4 + k;
                vv[k] = v[k] * __half2float(__ushort_as_half(svh[idx]));
                ii[k] = idx;
            }
            if (g_lm_head_materialize_logits != 0 && logits != nullptr) {
                const float4 ov = make_float4(vv[0], vv[1], vv[2], vv[3]);
                *reinterpret_cast<float4*>(logits + size_t(tok) * size_t(V) +
                                           size_t(ob) * 128 + size_t(lane) * 4) = ov;
            }
            float bv = -INFINITY;
            int32_t bi = -1;
#pragma unroll
            for (int k = 0; k < 4; ++k)
                if (key_better(vv[k], ii[k], bv, bi)) {
                    bv = vv[k];
                    bi = ii[k];
                }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (key_better(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                pv[size_t(tok) * size_t(nb) + ob] = bv;
                pi[size_t(tok) * size_t(nb) + ob] = bi;
            }
        } else {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int idx = ob * 128 + lane * 4 + k;
                logits[size_t(tok) * size_t(V) + idx] =
                    v[k] * __half2float(__ushort_as_half(svh[idx]));
            }
        }
    }
    (void)nb;
}

// ---------------------------------------------------------------------------
// Phase 7C-2: GGUF Q6_K lm_head Tensor Core kernels (raw GGML Q6_K blocks).
// One CTA (8 warps) covers 128 output rows (16 per warp) across all T tokens
// (NTOK=8 for T<=8, NTOK=16 for T<=16): the 417 MiB Q6_K table is read once
// per slice with streaming ld.global.cs, then each lane decodes exact
// (q-32) A fragments and mma.sync.m16n8k16.f32.f16 runs against hi+lo f16
// x tiles (fp32-accurate activations, relL2 ~2.8e-7). All T=1..8 use NTOK=8.
// ---------------------------------------------------------------------------
constexpr int kQ6KMaxT = 16;
constexpr int kQ6KWStride = 60;   // u32 per row (240B; padded for bank-free u16 reads)
constexpr int kQ6KRawWords = 53;  // 212B loaded per row per 210B block

__device__ __forceinline__ uint32_t q6k_ld_cs_u32(const void* p) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void q6k_mma_f16(float d[4], const uint32_t a[4], uint32_t b0,
                                            uint32_t b1, const float z[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(z[0]),
          "f"(z[1]), "f"(z[2]), "f"(z[3]));
}

__device__ __forceinline__ float q6k_half_bits_to_float(uint32_t bits) {
    return __half2float(__ushort_as_half(uint16_t(bits)));
}

template <int NTOK>
__device__ __forceinline__ void q6k_stage_x_tile(const float* __restrict__ x, int T, int kb,
                                                 int tid, uint32_t* __restrict__ sxb) {
    constexpr int NT = NTOK / 8;
    constexpr int Tpad = NTOK;
    constexpr int kHalfWords = NT * 16 * 64;  // u32 words for hi (or lo)
    for (int p = tid; p < Tpad * 128; p += 256) {
        const int tok = p >> 7;
        const int pair = p & 127;
        float2 v = make_float2(0.f, 0.f);
        if (tok < T)
            v = *reinterpret_cast<const float2*>(x + size_t(tok) * 2048 + kb * 256 + 2 * pair);
        const __half2 h2 = __floats2half2_rn(v.x, v.y);
        const float2 hf = __half22float2(h2);
        const __half2 l2 = __floats2half2_rn(v.x - hf.x, v.y - hf.y);
        const int nt = tok >> 3;
        const int rowg = tok & 7;
        const int ktile = pair >> 3;
        const int p8 = pair & 7;
        const int q = p8 >> 1;
        const int word = p8 & 1;
        const int lane = rowg * 4 + q;
        const int idx = (nt * 16 + ktile) * 64 + lane * 2 + word;
        sxb[idx] = *reinterpret_cast<const uint32_t*>(&h2);
        sxb[kHalfWords + idx] = *reinterpret_cast<const uint32_t*>(&l2);
    }
}

__device__ __forceinline__ void q6k_stage_w(const uint8_t* __restrict__ raw, uint64_t row_bytes,
                                            int o0, int O, int kb, int lane,
                                            uint32_t* __restrict__ wb, int stride_u32) {
    const int align = (kb * 210) & 3;
    const uint8_t* base = raw + size_t(o0) * row_bytes + size_t(kb) * 210 - align;
    if (align == 0) {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            uint32_t v0[8], v1[8];
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int rr = g * 8 + r;
                if (o0 + rr < O) {
                    const uint8_t* p = base + size_t(rr) * row_bytes;
                    v0[r] = q6k_ld_cs_u32(p + lane * 4);
                    v1[r] = (lane < 21) ? q6k_ld_cs_u32(p + (32 + lane) * 4) : 0u;
                } else {
                    v0[r] = 0u; v1[r] = 0u;
                }
            }
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int rr = g * 8 + r;
                uint32_t* d = wb + rr * stride_u32;
                d[lane] = v0[r];
                if (lane < 21) d[32 + lane] = v1[r];
            }
        }
    } else {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            uint32_t v0[8], v1[8];
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int rr = g * 8 + r;
                if (o0 + rr < O) {
                    const uint8_t* p = base + size_t(rr) * row_bytes;
                    v0[r] = q6k_ld_cs_u32(p + lane * 4);
                    v1[r] = (lane < 21) ? q6k_ld_cs_u32(p + (32 + lane) * 4) : 0u;
                } else {
                    v0[r] = 0u; v1[r] = 0u;
                }
            }
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int rr = g * 8 + r;
                uint32_t* d = wb + rr * stride_u32;
                const uint32_t dn0 = __shfl_down_sync(0xffffffffu, v0[r], 1);
                const uint32_t last0 = __shfl_sync(0xffffffffu, v1[r], 0);
                const uint32_t wnext0 = (lane == 31) ? last0 : dn0;
                d[lane] = __byte_perm(v0[r], wnext0, 0x5432u);
                const uint32_t dn1 = __shfl_down_sync(0xffffffffu, v1[r], 1);
                if (lane < 20) d[32 + lane] = __byte_perm(v1[r], dn1, 0x5432u);
                else if (lane == 20) d[52] = v1[r] >> 16;
            }
        }
    }
}

// q bytes (0..63) packed in 4 bytes -> two half2 (q-32) exact via 1024+q bit trick.
__device__ __forceinline__ void q6k_bytes_to_h2(uint32_t qb, uint32_t& o0, uint32_t& o1,
                                                __half2 k1056) {
    const uint32_t lo = __byte_perm(qb, 0u, 0x4140u) | 0x64006400u;
    const uint32_t hi = __byte_perm(qb, 0u, 0x4342u) | 0x64006400u;
    const __half2 h0 = __hsub2(*reinterpret_cast<const __half2*>(&lo), k1056);
    const __half2 h1 = __hsub2(*reinterpret_cast<const __half2*>(&hi), k1056);
    o0 = *reinterpret_cast<const uint32_t*>(&h0);
    o1 = *reinterpret_cast<const uint32_t*>(&h1);
}

template <int NTOK>
__device__ __forceinline__ void q6k_tc_block(const uint8_t* __restrict__ raw, uint64_t row_bytes,
                                             int O, const float* __restrict__ x, int T,
                                             int ob, int tid, int lane, int warp,
                                             uint32_t* __restrict__ sxb,
                                             uint32_t* __restrict__ sw,
                                             float (&acc)[NTOK / 8][4]) {
    constexpr int NT = NTOK / 8;
    const int rowg = lane >> 2, q = lane & 3;
    const int o0 = (ob * 8 + warp) * 16;
    uint32_t* wb = sw + warp * (16 * kQ6KWStride);
    const int stride_bytes = kQ6KWStride * 4;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[nt][j] = 0.0f;
    const float zf[4] = {0.f, 0.f, 0.f, 0.f};
    constexpr int kHalfWords = NT * 16 * 64;
    for (int kb = 0; kb < 8; ++kb) {
        __syncthreads();  // previous kb reads of sxb complete
        q6k_stage_x_tile<NTOK>(x, T, kb, tid, sxb);
        q6k_stage_w(raw, row_bytes, o0, O, kb, lane, wb, kQ6KWStride);
        __syncwarp();
        __syncthreads();  // sxb ready
        const __half2 k1056 = __halves2half2(__ushort_as_half(0x6420), __ushort_as_half(0x6420));
        const uint8_t* r0 = reinterpret_cast<const uint8_t*>(wb) + rowg * stride_bytes;
        const uint8_t* r8 = reinterpret_cast<const uint8_t*>(wb) + (rowg + 8) * stride_bytes;
        const float d0 = q6k_half_bits_to_float(*reinterpret_cast<const uint16_t*>(r0 + 208));
        const float d8 = q6k_half_bits_to_float(*reinterpret_cast<const uint16_t*>(r8 + 208));
#pragma unroll
        for (int sb = 0; sb < 16; ++sb) {
            const int ql_off = ((sb >> 3) << 6) + (((sb >> 1) & 1) << 5) + ((sb & 1) << 4);
            const int qh_off = 128 + ((sb >> 3) << 5) + ((sb & 1) << 4);
            const int sh = 2 * ((sb >> 1) & 3);
            const int hsh = ((sb & 4) != 0) ? 4 : 0;
            const uint32_t ql0 = *reinterpret_cast<const uint32_t*>(r0 + ql_off + 4 * q);
            const uint32_t qh0 = *reinterpret_cast<const uint32_t*>(r0 + qh_off + 4 * q);
            const uint32_t ql8 = *reinterpret_cast<const uint32_t*>(r8 + ql_off + 4 * q);
            const uint32_t qh8 = *reinterpret_cast<const uint32_t*>(r8 + qh_off + 4 * q);
            const uint32_t nib0 = (ql0 >> hsh) & 0x0F0F0F0Fu;
            const uint32_t nib8 = (ql8 >> hsh) & 0x0F0F0F0Fu;
            const uint32_t hi0 = ((qh0 >> sh) & 0x03030303u) << 4;
            const uint32_t hi8 = ((qh8 >> sh) & 0x03030303u) << 4;
            uint32_t a[4];
            q6k_bytes_to_h2(nib0 | hi0, a[0], a[2], k1056);
            q6k_bytes_to_h2(nib8 | hi8, a[1], a[3], k1056);
            const float sc0 = float(*reinterpret_cast<const int8_t*>(r0 + 192 + sb));
            const float sc8 = float(*reinterpret_cast<const int8_t*>(r8 + 192 + sb));
            const float al0 = d0 * sc0;
            const float al8 = d8 * sc8;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const uint32_t* bh = sxb + (nt * 16 + sb) * 64 + lane * 2;
                const uint32_t* bl = sxb + kHalfWords + (nt * 16 + sb) * 64 + lane * 2;
                const uint2 vh = *reinterpret_cast<const uint2*>(bh);
                const uint2 vl = *reinterpret_cast<const uint2*>(bl);
                float tmp[4];
                q6k_mma_f16(tmp, a, vh.x, vh.y, zf);
                q6k_mma_f16(tmp, a, vl.x, vl.y, tmp);
                acc[nt][0] += al0 * tmp[0];
                acc[nt][1] += al0 * tmp[1];
                acc[nt][2] += al8 * tmp[2];
                acc[nt][3] += al8 * tmp[3];
            }
        }
    }
}

// shared output transpose buffer: reuse sxb after all kb done
template <int NTOK>
__device__ __forceinline__ void q6k_store_logits_tc(
    float (&acc)[NTOK / 8][4], int T, int ob, int O, int V, int tid, int lane, int warp,
    uint32_t* __restrict__ sxb, float* __restrict__ out, int out_row_stride,
    int out_col_base) {
    constexpr int NT = NTOK / 8;
    const int rowg = lane >> 2, q = lane & 3;
    float* sbuf = reinterpret_cast<float*>(sxb);
    __syncthreads();
    const int jr = warp * 16 + rowg;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int t0 = nt * 8 + 2 * q;
        const int t1 = t0 + 1;
        if (t0 < T) {
            sbuf[t0 * 128 + jr] = acc[nt][0];
            sbuf[t0 * 128 + jr + 8] = acc[nt][2];
        }
        if (t1 < T) {
            sbuf[t1 * 128 + jr] = acc[nt][1];
            sbuf[t1 * 128 + jr + 8] = acc[nt][3];
        }
    }
    __syncthreads();
    const int base_o = ob * 128;
    if (base_o + 128 <= O) {
        const int total4 = T * 32;
        for (int i = tid; i < total4; i += 256) {
            const int t = i >> 5;
            const int j4 = i & 31;
            const float4 v = reinterpret_cast<const float4*>(sbuf + t * 128)[j4];
            reinterpret_cast<float4*>(out + size_t(t) * size_t(out_row_stride) + out_col_base +
                                      j4 * 4)[0] = v;
        }
    } else {
        const int total = T * 128;
        for (int i = tid; i < total; i += 256) {
            const int t = i >> 7;
            const int j = i & 127;
            if (base_o + j < O)
                out[size_t(t) * size_t(out_row_stride) + out_col_base + j] = sbuf[i];
        }
    }
    (void)V;
}

template <int NTOK>
__global__ void __launch_bounds__(256) lm_head_q6k_tc_forward_kernel(
    const uint8_t* __restrict__ raw, uint64_t row_bytes, int O,
    const float* __restrict__ x, int T, float* __restrict__ logits, int V) {
    __shared__ __align__(16) uint32_t sxb[2 * (NTOK / 8) * 16 * 64];
    __shared__ __align__(16) uint32_t sw[8 * 16 * kQ6KWStride];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float acc[NTOK / 8][4];
    q6k_tc_block<NTOK>(raw, row_bytes, O, x, T, blockIdx.x, tid, lane, warp, sxb, sw, acc);
    q6k_store_logits_tc<NTOK>(acc, T, blockIdx.x, O, V, tid, lane, warp, sxb, logits, V,
                              blockIdx.x * 128);
}

template <int NTOK>
__global__ void __launch_bounds__(256, 2) lm_head_q6k_tc_compact_logits_kernel(
    const uint8_t* __restrict__ raw, uint64_t row_bytes, int O,
    const float* __restrict__ x, int T, int V2,
    const int32_t* __restrict__ short_map, float* __restrict__ clogits) {
    __shared__ __align__(16) uint32_t sxb[2 * (NTOK / 8) * 16 * 64];
    __shared__ __align__(16) uint32_t sw[8 * 16 * kQ6KWStride];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int slot = blockIdx.x;
    const int ob = (short_map != nullptr) ? short_map[slot] : slot;
    float acc[NTOK / 8][4];
    q6k_tc_block<NTOK>(raw, row_bytes, O, x, T, ob, tid, lane, warp, sxb, sw, acc);
    q6k_store_logits_tc<NTOK>(acc, T, ob, O, V2, tid, lane, warp, sxb, clogits, V2,
                              slot * 128);
}

template <int NTOK>
__global__ void __launch_bounds__(256) lm_head_q6k_tc_argmax_kernel(
    const uint8_t* __restrict__ raw, uint64_t row_bytes, int O,
    const float* __restrict__ x, int T, float* __restrict__ pv, int32_t* __restrict__ pi,
    int nb, float* __restrict__ logits, int V) {
    __shared__ __align__(16) uint32_t sxb[2 * (NTOK / 8) * 16 * 64];
    __shared__ __align__(16) uint32_t sw[8 * 16 * kQ6KWStride];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int ob = blockIdx.x;
    const bool write_logits = (g_lm_head_materialize_logits != 0) && (logits != nullptr);
    float acc[NTOK / 8][4];
    q6k_tc_block<NTOK>(raw, row_bytes, O, x, T, ob, tid, lane, warp, sxb, sw, acc);
    constexpr int NT = NTOK / 8;
    const int rowg = lane >> 2, q = lane & 3;
    float* sbuf = reinterpret_cast<float*>(sxb);
    __syncthreads();
    const int jr = warp * 16 + rowg;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int t0 = nt * 8 + 2 * q;
        const int t1 = t0 + 1;
        if (t0 < T) { sbuf[t0 * 128 + jr] = acc[nt][0]; sbuf[t0 * 128 + jr + 8] = acc[nt][2]; }
        if (t1 < T) { sbuf[t1 * 128 + jr] = acc[nt][1]; sbuf[t1 * 128 + jr + 8] = acc[nt][3]; }
    }
    __syncthreads();
    const int o_base = ob * 128;
    for (int t = warp; t < T; t += 8) {
        const float* row = sbuf + t * 128;
        if (write_logits) {
            const float4 v = reinterpret_cast<const float4*>(row)[lane];
            reinterpret_cast<float4*>(logits + size_t(t) * size_t(V) + size_t(o_base) +
                                      size_t(lane) * 4)[0] = v;
        }
        float bv = -INFINITY;
        int32_t bi = -1;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int j = lane + it * 32;
            const int o = o_base + j;
            if (o < O && key_better(row[j], o, bv, bi)) { bv = row[j]; bi = o; }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (key_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            pv[size_t(t) * size_t(nb) + ob] = bv;
            pi[size_t(t) * size_t(nb) + ob] = bi;
        }
    }
}

// P5K-2C-1: branchless u64 key for lm_head top-16 (descending float value,
// ties lower vocab index first; matches key_better, with -0.0 canonicalized
// to +0.0). High 32 bits = order-preserving float bits, low 32 = ~idx.
__device__ __forceinline__ uint64_t lm_topk_key64(float v, int32_t idx) {
    const uint32_t u = (v == 0.0f) ? 0u : __float_as_uint(v);
    const uint32_t ord = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return (uint64_t(ord) << 32) | uint64_t(0xFFFFFFFFu - uint32_t(idx));
}

__device__ __forceinline__ float lm_topk_key64_val(uint64_t k) {
    const uint32_t ord = uint32_t(k >> 32);
    const uint32_t u = (ord & 0x80000000u) ? (ord & 0x7FFFFFFFu) : ~ord;
    return __uint_as_float(u);
}

__device__ __forceinline__ void lm_topk_cmpx(uint64_t& a, uint64_t& b) {
    const uint64_t hi = a > b ? a : b;
    const uint64_t lo = a > b ? b : a;
    a = hi;
    b = lo;
}

// P5K-2C-1: compact-logits hot kernel. Identical 5-bit K-loop and epilogue
// math to lm_head_kernel<true,false> (bit-exact logits), but writes the
// rotated/scaled 128 logits per scanned block to a dense [T][scan_blocks*128]
// buffer using coalesced float4 stores (one warp per token, 20 SHFL each)
// instead of computing a per-block top-16 in the hot kernel. The exact top-16
// reduction moves to topk16_compact_stage2_kernel (grid = T tiny blocks).
template <int K>
__global__ void __launch_bounds__(256) lm_head_compact_logits_kernel(
    const uint32_t* __restrict__ trellis, const uint32_t* __restrict__ xpack,
    const uint16_t* __restrict__ svh, int T, int V2,
    const int32_t* __restrict__ short_map, float* __restrict__ clogits) {
    constexpr int kTi = 128;
    constexpr int kWords = 8 * K;
    constexpr int kChunks = 2 * K;
    constexpr int kStages = 4;
    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int slot = blockIdx.x;
    const int ob = (short_map != nullptr) ? short_map[slot] : slot;
    __shared__ __align__(16) uint32_t stiles[kStages][8][kWords];
    __shared__ float obuf[8 * 128];

    const LmHeadFetch<K> lmf = lm_head_fetch_init<K>(lane);
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    float clo[4] = {0.f, 0.f, 0.f, 0.f};
    float chi[4] = {0.f, 0.f, 0.f, 0.f};
    const int tb = ob * 8 + w;
    const bool row0 = gid < T;

    auto tile_ptr = [&](int ta) -> const uint32_t* {
        return trellis + (size_t(ta) * 15520 + tb) * kWords;
    };
#pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
        if (lane < kChunks) cp_async_cg_16(&stiles[s][w][lane * 4], tile_ptr(s) + lane * 4);
        cp_async_commit();
    }

    for (int ta = 0; ta < kTi; ++ta) {
        const int cur = ta & (kStages - 1);
        const int pf = ta + (kStages - 1);
        if (pf < kTi && lane < kChunks)
            cp_async_cg_16(&stiles[pf & (kStages - 1)][w][lane * 4], tile_ptr(pf) + lane * 4);
        cp_async_commit();
        cp_async_wait<kStages - 1>();
        __syncwarp();
        uint32_t st[8];
        lm_head_fetch_states<K>(stiles[cur][w], lmf, st);
        const uint32_t bh[4] = {mul1_pair_packed(st[0], st[1]), mul1_pair_packed(st[2], st[3]),
                                mul1_pair_packed(st[4], st[5]), mul1_pair_packed(st[6], st[7])};
        const uint32_t* xp = xpack + size_t(ta) * 64;
        uint32_t a[4];
        a[0] = xp[lane];
        a[1] = 0u;
        a[2] = xp[32 + lane];
        a[3] = 0u;
        q4cuda::mma_m16n8k16_f32(clo, a, bh[0], bh[1], clo);
        q4cuda::mma_m16n8k16_f32(chi, a, bh[2], bh[3], chi);
        __syncwarp();
    }

    const int col0 = w * 16 + 2 * tid4;
    if (row0) {
        obuf[gid * 128 + col0] = clo[0];
        obuf[gid * 128 + col0 + 1] = clo[1];
        obuf[gid * 128 + col0 + 8] = chi[0];
        obuf[gid * 128 + col0 + 9] = chi[1];
    }
    __syncthreads();
    if (w >= T) return;
    {
        float v[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) v[k] = obuf[w * 128 + lane * 4 + k];
        q4cuda::fwht128_warp(v, lane);
        const int base = ob * 128 + lane * 4;
        const __half2* h2 = reinterpret_cast<const __half2*>(svh + base);
        const float2 f0 = __half22float2(h2[0]);
        const float2 f1 = __half22float2(h2[1]);
        float4 out;
        out.x = v[0] * f0.x;
        out.y = v[1] * f0.y;
        out.z = v[2] * f1.x;
        out.w = v[3] * f1.y;
        *reinterpret_cast<float4*>(clogits + size_t(w) * size_t(V2) + size_t(slot) * 128 +
                                   size_t(lane) * 4) = out;
    }
}

// P5K-2C-1 stage 2a: per-(token, split) top-16 from compact logits. Grid
// (T, S) spreads the scan over S*T blocks so the 2.8 MB compact logits read
// saturates DRAM. Each block scans its contiguous split range with 2-ahead
// float4 loads, keeps a per-thread sorted top-16 of branchless uint64 keys
// (descending value, lower global id first), then runs 16 block argmax rounds
// with register pop -> part [T][S][16].
__global__ void __launch_bounds__(256) topk16_compact_split_kernel(
    const float* __restrict__ clogits, const int32_t* __restrict__ short_map,
    int scan_blocks, int S, float* __restrict__ part_vals,
    int32_t* __restrict__ part_ids) {
    __shared__ uint64_t sw[8];
    __shared__ uint64_t s_win;
    const int t = blockIdx.x;
    const int sp = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int b0 = (sp * scan_blocks) / S;
    const int b1 = ((sp + 1) * scan_blocks) / S;
    const int i0 = b0 * 128;
    const int n = (b1 - b0) * 128;
    const int N = scan_blocks * 128;
    const float* row = clogits + size_t(t) * size_t(N) + i0;
    uint64_t key[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) key[k] = 0ull;
    auto insert = [&](float v, int32_t id) {
        const uint64_t kk = lm_topk_key64(v, id);
        if (kk <= key[15]) return;
        key[15] = kk;
#pragma unroll
        for (int k = 15; k > 0; --k) lm_topk_cmpx(key[k - 1], key[k]);
    };
    const int n4 = n >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    const float4 ninf4 = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
    int j = tid;
    float4 cur = (j < n4) ? row4[j] : ninf4;
    float4 nxt = (j + 256 < n4) ? row4[j + 256] : ninf4;
    for (; j < n4; j += 256) {
        const float4 nxt2 = (j + 512 < n4) ? row4[j + 512] : ninf4;
        const int pos = i0 + j * 4;
        const int32_t idb = short_map != nullptr
                                ? (short_map[pos >> 7] * 128 + (pos & 127))
                                : pos;
        insert(cur.x, idb);
        insert(cur.y, idb + 1);
        insert(cur.z, idb + 2);
        insert(cur.w, idb + 3);
        cur = nxt;
        nxt = nxt2;
    }
    const size_t pbase = (size_t(t) * size_t(S) + size_t(sp)) * 16;
    for (int r = 0; r < 16; ++r) {
        uint64_t best = key[0];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint64_t o = __shfl_xor_sync(0xffffffffu, best, off);
            best = o > best ? o : best;
        }
        if (lane == 0) sw[warp] = best;
        __syncthreads();
        if (tid == 0) {
            uint64_t gb = sw[0];
            for (int ww = 1; ww < 8; ++ww) gb = sw[ww] > gb ? sw[ww] : gb;
            part_vals[pbase + r] = lm_topk_key64_val(gb);
            part_ids[pbase + r] = int32_t(0xFFFFFFFFu - uint32_t(gb));
            s_win = gb;
        }
        __syncthreads();
        const bool win = (key[0] == s_win);
#pragma unroll
        for (int k = 0; k < 15; ++k) key[k] = win ? key[k + 1] : key[k];
        key[15] = win ? 0ull : key[15];
        __syncthreads();
    }
}

// P5K-2C-1 stage 2b: merge S*16 partial candidates per token (M <= 256) with
// one warp per token: each lane loads up to 8 keys, Batcher odd-even sorts
// them, then 16 rounds of branchless warp max-pop (no barriers).
__global__ void __launch_bounds__(32) topk16_compact_merge_kernel(
    const float* __restrict__ part_vals, const int32_t* __restrict__ part_ids, int M,
    int32_t* __restrict__ out_ids, float* __restrict__ out_vals) {
    const int t = blockIdx.x;
    const int lane = threadIdx.x;
    uint64_t key[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int idx = lane + 32 * k;
        key[k] = (idx < M) ? lm_topk_key64(part_vals[size_t(t) * size_t(M) + idx],
                                           part_ids[size_t(t) * size_t(M) + idx])
                           : 0ull;
    }
    lm_topk_cmpx(key[0], key[1]); lm_topk_cmpx(key[2], key[3]);
    lm_topk_cmpx(key[4], key[5]); lm_topk_cmpx(key[6], key[7]);
    lm_topk_cmpx(key[0], key[2]); lm_topk_cmpx(key[1], key[3]);
    lm_topk_cmpx(key[4], key[6]); lm_topk_cmpx(key[5], key[7]);
    lm_topk_cmpx(key[1], key[2]); lm_topk_cmpx(key[5], key[6]);
    lm_topk_cmpx(key[0], key[4]); lm_topk_cmpx(key[1], key[5]);
    lm_topk_cmpx(key[2], key[6]); lm_topk_cmpx(key[3], key[7]);
    lm_topk_cmpx(key[2], key[4]); lm_topk_cmpx(key[3], key[5]);
    lm_topk_cmpx(key[1], key[2]); lm_topk_cmpx(key[3], key[4]);
    lm_topk_cmpx(key[5], key[6]);
    for (int r = 0; r < 16; ++r) {
        uint64_t best = key[0];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint64_t o = __shfl_xor_sync(0xffffffffu, best, off);
            best = o > best ? o : best;
        }
        if (key[0] == best) {
            out_vals[size_t(t) * 16 + r] = lm_topk_key64_val(best);
            out_ids[size_t(t) * 16 + r] = int32_t(0xFFFFFFFFu - uint32_t(best));
        }
        const bool win = (key[0] == best);
#pragma unroll
        for (int k = 0; k < 7; ++k) key[k] = win ? key[k + 1] : key[k];
        key[7] = win ? 0ull : key[7];
    }
}

// ---------------------------------------------------------------------------
// Two-stage argmax (matches original tie-break: max value, lower index wins).
// ---------------------------------------------------------------------------
constexpr int kArgmaxBlocks = 128;

__global__ void argmax_partial_kernel(const float* __restrict__ logits, int T, int V,
                                      int nb, float* __restrict__ pv,
                                      int32_t* __restrict__ pi) {
    const int t = blockIdx.y;
    const int b = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int w = tid >> 5;
    const float* row = logits + size_t(t) * size_t(V);
    float best = -INFINITY;
    int bi = 0;
    const int stride = nb * blockDim.x;
    for (int i = b * blockDim.x + tid; i < V; i += stride) {
        const float v = row[i];
        if (v > best || (v == best && i < bi)) { best = v; bi = i; }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best, off);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (key_better(ov, oi, best, bi)) { best = ov; bi = oi; }
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    if (lane == 0) { sv[w] = best; si[w] = bi; }
    __syncthreads();
    if (tid == 0) {
        float bb = sv[0];
        int32_t ii = si[0];
        for (int k = 1; k < (int)(blockDim.x >> 5); ++k) {
            if (key_better(sv[k], si[k], bb, ii)) { bb = sv[k]; ii = si[k]; }
        }
        pv[size_t(t) * nb + b] = bb;
        pi[size_t(t) * nb + b] = ii;
    }
}

__global__ void argmax_final_kernel(const float* __restrict__ pv,
                                    const int32_t* __restrict__ pi, int T, int nb,
                                    int32_t* __restrict__ out) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int lane = threadIdx.x & 31;
    float best = -INFINITY;
    int bi = 0;
    for (int b = lane; b < nb; b += 32) {
        const float v = pv[size_t(t) * nb + b];
        const int i = pi[size_t(t) * nb + b];
        if (key_better(v, i, best, bi)) { best = v; bi = i; }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best, off);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (key_better(ov, oi, best, bi)) { best = ov; bi = oi; }
    }
    if (lane == 0) out[t] = bi;
}

// Global argmax partial scratch (allocated in lm_head_context_init, reused).
float* g_argmax_pv = nullptr;
int32_t* g_argmax_pi = nullptr;
int g_argmax_tmax = 0;

void ensure_argmax_scratch(int Tmax, std::string& err) {
    if (g_argmax_pv && g_argmax_tmax >= Tmax) return;
    if (g_argmax_pv) { cudaFree(g_argmax_pv); g_argmax_pv = nullptr; }
    if (g_argmax_pi) { cudaFree(g_argmax_pi); g_argmax_pi = nullptr; }
    const int nt = std::max(Tmax, 16);
    cudaError_t e1 = cudaMalloc(&g_argmax_pv, size_t(nt) * kArgmaxBlocks * sizeof(float));
    cudaError_t e2 = cudaMalloc(&g_argmax_pi, size_t(nt) * kArgmaxBlocks * sizeof(int32_t));
    if (e1 != cudaSuccess || e2 != cudaSuccess) {
        err = "argmax scratch alloc failed";
        if (e1 != cudaSuccess) cudaGetLastError();
        if (e2 != cudaSuccess) cudaGetLastError();
        throw std::runtime_error(err);
    }
    g_argmax_tmax = nt;
}

__global__ void topk_kernel(const float* __restrict__ logits, int T, int V, int k,
                            int32_t* __restrict__ out_ids, float* __restrict__ out_vals) {
    __shared__ float shv[256 * 8];
    __shared__ int32_t shi[256 * 8];
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    float lv[8];
    int32_t li[8];
    int nloc = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) { lv[i] = -INFINITY; li[i] = -1; }
    const float* row = logits + size_t(t) * V;
    for (int i = tid; i < V; i += blockDim.x) {
        const float v = row[i];
        if (nloc == 8 && !(v > lv[7] || (v == lv[7] && i < li[7]))) continue;
        int pos = nloc < 8 ? nloc : 7;
        while (pos > 0 && (v > lv[pos - 1] || (v == lv[pos - 1] && i < li[pos - 1]))) {
            lv[pos] = lv[pos - 1];
            li[pos] = li[pos - 1];
            --pos;
        }
        lv[pos] = v;
        li[pos] = i;
        if (nloc < 8) ++nloc;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        shv[tid * 8 + i] = lv[i];
        shi[tid * 8 + i] = li[i];
    }
    __syncthreads();
    if (tid == 0) {
        float gv[8];
        int32_t gi[8];
        int gn = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) { gv[i] = -INFINITY; gi[i] = -1; }
        const int n = blockDim.x * 8;
        for (int i = 0; i < n; ++i) {
            const float v = shv[i];
            const int32_t idx = shi[i];
            if (idx < 0) continue;
            if (gn == k && !(v > gv[k - 1] || (v == gv[k - 1] && idx < gi[k - 1]))) continue;
            int pos = gn < k ? gn : k - 1;
            while (pos > 0 && (v > gv[pos - 1] || (v == gv[pos - 1] && idx < gi[pos - 1]))) {
                gv[pos] = gv[pos - 1];
                gi[pos] = gi[pos - 1];
                --pos;
            }
            gv[pos] = v;
            gi[pos] = idx;
            if (gn < k) ++gn;
        }
        for (int i = 0; i < k; ++i) {
            out_ids[size_t(t) * 8 + i] = gi[i];
            out_vals[size_t(t) * 8 + i] = gv[i];
        }
    }
}

// ---------------------------------------------------------------------------
// Router + shared expert (legacy topk + fused P2c fast path)
// ---------------------------------------------------------------------------
__global__ void topk16_kernel(const float* __restrict__ logits, int T, int V,
                              int32_t* __restrict__ out_ids, float* __restrict__ out_vals) {
    __shared__ float shv[256 * 16];
    __shared__ int32_t shi[256 * 16];
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    float lv[16];
    int32_t li[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        lv[i] = -INFINITY;
        li[i] = -1;
    }
    const float* row = logits + size_t(t) * V;
    for (int i = tid; i < V; i += blockDim.x) {
        const float v = row[i];
        if (!(v > lv[15] || (v == lv[15] && i < li[15]))) continue;
        int pos = 15;
        while (pos > 0 && (v > lv[pos - 1] || (v == lv[pos - 1] && i < li[pos - 1]))) {
            lv[pos] = lv[pos - 1];
            li[pos] = li[pos - 1];
            --pos;
        }
        lv[pos] = v;
        li[pos] = i;
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        shv[tid * 16 + i] = lv[i];
        shi[tid * 16 + i] = li[i];
    }
    __syncthreads();
    if (tid == 0) {
        float gv[16];
        int32_t gi[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            gv[i] = -INFINITY;
            gi[i] = -1;
        }
        const int n = blockDim.x * 16;
        for (int i = 0; i < n; ++i) {
            const float v = shv[i];
            const int32_t idx = shi[i];
            if (idx < 0) continue;
            if (!(v > gv[15] || (v == gv[15] && idx < gi[15]))) continue;
            int pos = 15;
            while (pos > 0 && (v > gv[pos - 1] || (v == gv[pos - 1] && idx < gi[pos - 1]))) {
                gv[pos] = gv[pos - 1];
                gi[pos] = gi[pos - 1];
                --pos;
            }
            gv[pos] = v;
            gi[pos] = idx;
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            out_ids[size_t(t) * 16 + i] = gi[i];
            out_vals[size_t(t) * 16 + i] = gv[i];
        }
    }
}
__global__ void __launch_bounds__(256) router_topk_kernel(
    const float* __restrict__ logits, int T, const uint8_t* __restrict__ expert_hot,
    int32_t* __restrict__ top_ids, float* __restrict__ top_weights,
    uint8_t* __restrict__ is_cold) {
    __shared__ float sp[256];
    __shared__ float shf[8];
    __shared__ double shd[8];
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const float* row = logits + size_t(t) * 256;
    const float lv = tid < 256 ? row[tid] : -INFINITY;
    __shared__ float bmax;
    float wm = warp_max_f(lv);
    if ((tid & 31) == 0) shf[tid >> 5] = wm;
    __syncthreads();
    if (tid == 0) {
        float m = -INFINITY;
        for (int i = 0; i < 8; ++i) m = fmaxf(m, shf[i]);
        shf[0] = m;
    }
    __syncthreads();
    const float mx = shf[0];
    const float e = tid < 256 ? expf(lv - mx) : 0.0f;
    if (tid < 256) sp[tid] = e;
    double we = (double)e;
    we = warp_sum_d(we);
    if ((tid & 31) == 0) shd[tid >> 5] = we;
    __syncthreads();
    if (tid == 0) {
        double s = 0.0;
        for (int i = 0; i < 8; ++i) s += shd[i];
        shd[0] = s;
    }
    __syncthreads();
    const float inv = float(1.0 / shd[0]);
    const float p = e * inv;
    if (tid < 256) sp[tid] = p;
    __syncthreads();
    if (tid == 0) {
        bool used[256];
        for (int i = 0; i < 256; ++i) used[i] = false;
        int32_t ids[8];
        float ws[8];
        double sum = 0.0;
        for (int r = 0; r < 8; ++r) {
            float best = -1.0f;
            int bi = -1;
            for (int i = 0; i < 256; ++i) {
                if (used[i]) continue;
                const float v = sp[i];
                if (v > best || (v == best && (bi < 0 || i < bi))) { best = v; bi = i; }
            }
            used[bi] = true;
            ids[r] = bi;
            ws[r] = best;
            sum += (double)best;
        }
        float S = float(sum);
        if (S < 6.103515625e-5f) S = 6.103515625e-5f;
        for (int r = 0; r < 8; ++r) {
            top_ids[size_t(t) * 8 + r] = ids[r];
            top_weights[size_t(t) * 8 + r] = ws[r] / S;
            if (is_cold) is_cold[size_t(t) * 8 + r] =
                (expert_hot == nullptr) ? 0 : (expert_hot[ids[r]] ? 0 : 1);
        }
    }
}

// P5K-1A: 1-warp-per-token router top-8 (replaces router_topk_fast_kernel).
// Softmax arithmetic is bit-identical to the old 256-thread kernel: each lane
// owns 8 strided columns (lane + 32*k); the 8 warp butterfly sums reproduce
// the old per-warp sums (same tree/order), summed sequentially in warp order
// 0..7, then inv = 1/s and p = e * inv. Selection uses 64-bit branchless keys
// (prob bits << 32 | ~idx, ties -> lower idx), a local Batcher odd-even merge
// sort per lane and 8 rounds of warp max-pop. Handles any T (grid = T, 32t).
__global__ void __launch_bounds__(32) router_topk_warp_kernel(
    const float* __restrict__ logits, int T, int stride,
    const int16_t* __restrict__ hot_map, const int16_t* __restrict__ cold_map,
    int32_t* __restrict__ top_ids, float* __restrict__ top_weights,
    int16_t* __restrict__ route_hot_slot, int16_t* __restrict__ route_cold_slot,
    int16_t* __restrict__ route_ids_out) {
    const int t = blockIdx.x;
    if (t >= T) return;
    router_topk_warp_impl(logits, t, stride, hot_map, cold_map, top_ids, top_weights,
                          route_hot_slot, route_cold_slot, route_ids_out, threadIdx.x);
}

__global__ void swiglu512_kernel(const float* __restrict__ g, const float* __restrict__ u,
                                 float* __restrict__ out, int T) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = T * 512;
    if (idx >= total) return;
    const float gv = g[idx];
    const float silu = gv / (1.0f + expf(-gv));
    out[idx] = silu * u[idx];
}

__global__ void shared_gate_epilogue_kernel(const float* __restrict__ s,
                                            const float* __restrict__ dots,
                                            float* __restrict__ out, int T) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(T) * 2048;
    if (idx >= total) return;
    const int t = int(idx / 2048);
    const float gamma = 1.0f / (1.0f + expf(-dots[t]));
    out[idx] = s[idx] * gamma;
}

}  // namespace

// ===========================================================================
// Public API
// ===========================================================================
bool dense_scratch_init(DenseScratch& s, int max_T, int max_I, cudaStream_t stream, std::string& err) {
    (void)stream;
    try {
        s = DenseScratch{};
        s.max_T = max_T;
        s.max_I = max_I;
        Q4_CUDA_TRY(cudaMalloc(&s.xq, size_t(max_T) * size_t(max_I)));
        Q4_CUDA_TRY(cudaMalloc(&s.xsc, size_t(max_T) * size_t(max_I / 32) * sizeof(float)));
        const int nbmax = max_I / 32;
        Q4_CUDA_TRY(cudaMalloc(&s.bpack, size_t(2) * size_t(nbmax) * 32 * sizeof(uint2)));
        Q4_CUDA_TRY(cudaMalloc(&s.bscale, size_t(nbmax) * 16 * sizeof(float)));
        s.need_rowmajor = true;
        s.initialized = true;
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        dense_scratch_free(s);
        return false;
    }
}

void dense_scratch_free(DenseScratch& s) {
    if (s.xq) cudaFree(s.xq);
    if (s.xsc) cudaFree(s.xsc);
    if (s.bpack) cudaFree(s.bpack);
    if (s.bscale) cudaFree(s.bscale);
    s = DenseScratch{};
}

void q8_quantize_packed_launch(const float* x, int T, int I, uint2* bpack, float* bscale,
                               cudaStream_t stream) {
    const int nb = I >> 5;
    if (T <= 8)
        quantize_pack_kernel<1><<<nb, 32, 0, stream>>>(x, T, I, nb, bpack, bscale, nullptr,
                                                       nullptr);
    else
        quantize_pack_kernel<2><<<nb, 32, 0, stream>>>(x, T, I, nb, bpack, bscale, nullptr,
                                                       nullptr);
}

void q8_quantize_launch(const float* x, int T, int I, const DenseScratch& sc,
                        cudaStream_t stream) {
    const int nb = I >> 5;
    int8_t* xq = sc.need_rowmajor ? sc.xq : nullptr;
    float* xsc = sc.need_rowmajor ? sc.xsc : nullptr;
    subprof_begin("q8.quantize", stream);
    if (T <= 8)
        quantize_pack_kernel<1><<<nb, 32, 0, stream>>>(x, T, I, nb, sc.bpack, sc.bscale, xq, xsc);
    else
        quantize_pack_kernel<2><<<nb, 32, 0, stream>>>(x, T, I, nb, sc.bpack, sc.bscale, xq, xsc);
    subprof_end("q8.quantize", stream);
}

void q8_gemm_launch(const Q8MatrixGpu& W, int T, const DenseScratch& sc, float* y,
                    cudaStream_t stream) {
    subprof_begin("q8.gemm", stream);
    switch (T) {
        case 1: launch_q8<1>(W, sc, y, stream); break;
        case 2: launch_q8<2>(W, sc, y, stream); break;
        case 3: launch_q8<3>(W, sc, y, stream); break;
        case 4: launch_q8<4>(W, sc, y, stream); break;
        case 5: launch_q8<5>(W, sc, y, stream); break;
        case 6: launch_q8<6>(W, sc, y, stream); break;
        case 7: launch_q8<7>(W, sc, y, stream); break;
        case 8: launch_q8<8>(W, sc, y, stream); break;
        case 9: launch_q8<9>(W, sc, y, stream); break;
        case 10: launch_q8<10>(W, sc, y, stream); break;
        case 11: launch_q8<11>(W, sc, y, stream); break;
        case 12: launch_q8<12>(W, sc, y, stream); break;
        case 13: launch_q8<13>(W, sc, y, stream); break;
        case 14: launch_q8<14>(W, sc, y, stream); break;
        case 15: launch_q8<15>(W, sc, y, stream); break;
        case 16: launch_q8<16>(W, sc, y, stream); break;
        default: break;
    }
    subprof_end("q8.gemm", stream);
}

void q8_gemm_packed_qkvz_launch(const Q8MatrixGpu& W, int O0, int O1, float* y0, float* y1,
                                int T, const DenseScratch& sc, cudaStream_t stream) {
    const int blocks = (O0 + O1) / 16;
    const int nb = W.I / 32;
    const uint4* wpack = reinterpret_cast<const uint4*>(W.w);
    const uint32_t* wsc = reinterpret_cast<const uint32_t*>(W.scale);
#define Q4_QKVZ_CASE(QB, TT, NT)                                                 \
    q8_gemm_packed_qkvz_kernel<TT, NT, QB><<<blocks, 256, 0, stream>>>(          \
        wpack, W.hi, wsc, O0, y0, O1, y1, nb, sc.bpack, sc.bscale)
#define Q4_QKVZ_DISPATCH(QB)                                                     \
    switch (T) {                                                                 \
        case 1: Q4_QKVZ_CASE(QB, 1, 1); break;                                   \
        case 2: Q4_QKVZ_CASE(QB, 2, 1); break;                                   \
        case 3: Q4_QKVZ_CASE(QB, 3, 1); break;                                   \
        case 4: Q4_QKVZ_CASE(QB, 4, 1); break;                                   \
        case 5: Q4_QKVZ_CASE(QB, 5, 1); break;                                   \
        case 6: Q4_QKVZ_CASE(QB, 6, 1); break;                                   \
        case 7: Q4_QKVZ_CASE(QB, 7, 1); break;                                   \
        case 8: Q4_QKVZ_CASE(QB, 8, 1); break;                                   \
        case 9: Q4_QKVZ_CASE(QB, 9, 2); break;                                   \
        case 10: Q4_QKVZ_CASE(QB, 10, 2); break;                                 \
        case 11: Q4_QKVZ_CASE(QB, 11, 2); break;                                 \
        case 12: Q4_QKVZ_CASE(QB, 12, 2); break;                                 \
        case 13: Q4_QKVZ_CASE(QB, 13, 2); break;                                 \
        case 14: Q4_QKVZ_CASE(QB, 14, 2); break;                                 \
        case 15: Q4_QKVZ_CASE(QB, 15, 2); break;                                 \
        case 16: Q4_QKVZ_CASE(QB, 16, 2); break;                                 \
        default: break;                                                          \
    }
    switch (W.quant) {
        case Q4: Q4_QKVZ_DISPATCH(Q4); break;
        case Q5: Q4_QKVZ_DISPATCH(Q5); break;
        case Q6: Q4_QKVZ_DISPATCH(Q6); break;
        default: Q4_QKVZ_DISPATCH(Q8); break;
    }
#undef Q4_QKVZ_DISPATCH
#undef Q4_QKVZ_CASE
}

// P5K-2C-1: fused three-matrix packed GEMM (QSA q+k+v) on one launch.
void q8_gemm_packed_qkv3_launch(const Q8MatrixGpu& Wq, float* yq, const Q8MatrixGpu& Wk,
                                float* yk, const Q8MatrixGpu& Wv, float* yv, int T,
                                const DenseScratch& sc, cudaStream_t stream) {
    const bool ok = Wq.packed && Wk.packed && Wv.packed && Wq.I == Wk.I && Wq.I == Wv.I &&
                    Wq.quant == Wk.quant && Wq.quant == Wv.quant && (Wq.O % 16) == 0 &&
                    (Wk.O % 16) == 0 && (Wv.O % 16) == 0 && T >= 1 && T <= 16;
    if (!ok) {
        q8_gemm_launch(Wq, T, sc, yq, stream);
        q8_gemm_launch(Wk, T, sc, yk, stream);
        q8_gemm_launch(Wv, T, sc, yv, stream);
        return;
    }
    const int nb = Wq.I / 32;
    const int blocks = (Wq.O + Wk.O + Wv.O) / 16;
    const uint4* wq = reinterpret_cast<const uint4*>(Wq.w);
    const uint4* wk = reinterpret_cast<const uint4*>(Wk.w);
    const uint4* wv = reinterpret_cast<const uint4*>(Wv.w);
    const uint32_t* sq = reinterpret_cast<const uint32_t*>(Wq.scale);
    const uint32_t* sk = reinterpret_cast<const uint32_t*>(Wk.scale);
    const uint32_t* sv = reinterpret_cast<const uint32_t*>(Wv.scale);
    constexpr int NT = 2;
    (void)NT;
#define Q4_QKV3_CASE(QB, TT, NTV)                                                 \
    q8_gemm_packed_qkv3_kernel<TT, NTV, QB><<<blocks, 256, 0, stream>>>(         \
        wq, Wq.hi, sq, Wq.O, yq, wk, Wk.hi, sk, Wk.O, yk, wv, Wv.hi, sv, Wv.O,   \
        yv, nb, sc.bpack, sc.bscale)
#define Q4_QKV3_DISPATCH(QB)                                                      \
    switch (T) {                                                                  \
        case 1: Q4_QKV3_CASE(QB, 1, 1); break;                                    \
        case 2: Q4_QKV3_CASE(QB, 2, 1); break;                                    \
        case 3: Q4_QKV3_CASE(QB, 3, 1); break;                                    \
        case 4: Q4_QKV3_CASE(QB, 4, 1); break;                                    \
        case 5: Q4_QKV3_CASE(QB, 5, 1); break;                                    \
        case 6: Q4_QKV3_CASE(QB, 6, 1); break;                                    \
        case 7: Q4_QKV3_CASE(QB, 7, 1); break;                                    \
        case 8: Q4_QKV3_CASE(QB, 8, 1); break;                                    \
        case 9: Q4_QKV3_CASE(QB, 9, 2); break;                                    \
        case 10: Q4_QKV3_CASE(QB, 10, 2); break;                                  \
        case 11: Q4_QKV3_CASE(QB, 11, 2); break;                                  \
        case 12: Q4_QKV3_CASE(QB, 12, 2); break;                                  \
        case 13: Q4_QKV3_CASE(QB, 13, 2); break;                                  \
        case 14: Q4_QKV3_CASE(QB, 14, 2); break;                                  \
        case 15: Q4_QKV3_CASE(QB, 15, 2); break;                                  \
        case 16: Q4_QKV3_CASE(QB, 16, 2); break;                                  \
        default: break;                                                           \
    }
    switch (Wq.quant) {
        case Q4: Q4_QKV3_DISPATCH(Q4); break;
        case Q5: Q4_QKV3_DISPATCH(Q5); break;
        case Q6: Q4_QKV3_DISPATCH(Q6); break;
        default: Q4_QKV3_DISPATCH(Q8); break;
    }
#undef Q4_QKV3_DISPATCH
#undef Q4_QKV3_CASE
}

void q8_gemm_packed_multi_t8_launch(const Q8MatrixGpu& A, float* ya, const Q8MatrixGpu& B,
                                     float* yb, const Q8MatrixGpu* C, float* yc,
                                     const DenseScratch& sc, cudaStream_t stream) {
    subprof_begin("df.gemm", stream);
    const int nb = A.O > 0 ? (A.I >> 5) : 0;
    (void)nb;
    const int blocks = (A.O + B.O + (C ? C->O : 0)) >> 4;
#define Q8_MULTI_CASE(QB)                                                        \
    q8_gemm_packed_multi_t8_kernel<QB><<<blocks, 256, 0, stream>>>(              \
        reinterpret_cast<const uint4*>(A.w), A.hi,                               \
        reinterpret_cast<const uint32_t*>(A.scale), A.O, ya,                     \
        reinterpret_cast<const uint4*>(B.w), B.hi,                               \
        reinterpret_cast<const uint32_t*>(B.scale), B.O, yb,                     \
        C ? reinterpret_cast<const uint4*>(C->w) : nullptr, C ? C->hi : nullptr,  \
        C ? reinterpret_cast<const uint32_t*>(C->scale) : nullptr, C ? C->O : 0, \
        C ? yc : nullptr, sc.bpack, sc.bscale, A.I)
    switch (A.quant) {
        case Q4: Q8_MULTI_CASE(Q4); break;
        case Q5: Q8_MULTI_CASE(Q5); break;
        case Q6: Q8_MULTI_CASE(Q6); break;
        default: Q8_MULTI_CASE(Q8); break;
    }
#undef Q8_MULTI_CASE
    subprof_end("df.gemm", stream);
}

void q8_gemm_packed_conv_t8_launch(const Q8MatrixGpu& W, const DenseScratch& sc,
                                   const float* base, const float* dyn, int which,
                                   float* hidden, cudaStream_t stream) {
    subprof_begin("df.gemm", stream);
#define Q8_CONV_CASE(QB)                                                         \
    q8_gemm_packed_conv_t8_kernel<QB><<<W.O >> 4, 256, 0, stream>>>(             \
        reinterpret_cast<const uint4*>(W.w), W.hi,                               \
        reinterpret_cast<const uint32_t*>(W.scale), W.O, W.I, sc.bpack, sc.bscale, \
        base, dyn, which, hidden)
    switch (W.quant) {
        case Q4: Q8_CONV_CASE(Q4); break;
        case Q5: Q8_CONV_CASE(Q5); break;
        case Q6: Q8_CONV_CASE(Q6); break;
        default: Q8_CONV_CASE(Q8); break;
    }
#undef Q8_CONV_CASE
    subprof_end("df.gemm", stream);
}

void q8_linear_launch(const Q8MatrixGpu& W, const float* x, int T, float* y,
                      const DenseScratch& sc, cudaStream_t stream) {
    q8_quantize_launch(x, T, W.I, sc, stream);
    q8_gemm_launch(W, T, sc, y, stream);
}

void f16_linear_launch(const uint16_t* W, int O, int I, const float* x, int T, float* y,
                       cudaStream_t stream) {
    switch (T) {
        case 1: launch_f16_v2<1>(W, O, I, x, y, stream); break;
        case 2: launch_f16_v2<2>(W, O, I, x, y, stream); break;
        case 3: launch_f16_v2<3>(W, O, I, x, y, stream); break;
        case 4: launch_f16_v2<4>(W, O, I, x, y, stream); break;
        case 5: launch_f16_v2<5>(W, O, I, x, y, stream); break;
        case 6: launch_f16_v2<6>(W, O, I, x, y, stream); break;
        case 7: launch_f16_v2<7>(W, O, I, x, y, stream); break;
        case 8: launch_f16_v2<8>(W, O, I, x, y, stream); break;
        case 9: launch_f16_v2<9>(W, O, I, x, y, stream); break;
        case 10: launch_f16_v2<10>(W, O, I, x, y, stream); break;
        case 11: launch_f16_v2<11>(W, O, I, x, y, stream); break;
        case 12: launch_f16_v2<12>(W, O, I, x, y, stream); break;
        case 13: launch_f16_v2<13>(W, O, I, x, y, stream); break;
        case 14: launch_f16_v2<14>(W, O, I, x, y, stream); break;
        case 15: launch_f16_v2<15>(W, O, I, x, y, stream); break;
        case 16: launch_f16_v2<16>(W, O, I, x, y, stream); break;
        default: break;
    }
}

bool lm_head_context_init(LmHeadContext& c, int Tmax, cudaStream_t stream, std::string& err) {
    (void)stream;
    try {
        c = LmHeadContext{};
        c.Tmax = Tmax;
        c.vocab = Qwen4Config::kVocab;
        Q4_CUDA_TRY(cudaMalloc(&c.xh, size_t(Tmax) * 2048 * sizeof(uint16_t)));
        Q4_CUDA_TRY(cudaMalloc(&c.logits, size_t(Tmax) * c.vocab * sizeof(float)));
        Q4_CUDA_TRY(cudaMalloc(&c.argmax, size_t(Tmax) * sizeof(int32_t)));
        Q4_CUDA_TRY(cudaMalloc(&c.topk_ids, size_t(Tmax) * 8 * sizeof(int32_t)));
        Q4_CUDA_TRY(cudaMalloc(&c.topk_vals, size_t(Tmax) * 8 * sizeof(float)));
        // P5K-2C-1: compact topk16 stage-2 split partials [T<=8][S=16][16].
        const size_t part_n = size_t(8) * size_t(16) * 16;
        Q4_CUDA_TRY(cudaMalloc(&c.part_vals, part_n * sizeof(float)));
        Q4_CUDA_TRY(cudaMalloc(&c.part_ids, part_n * sizeof(int32_t)));
        Q4_CUDA_TRY(cudaMalloc(&c.xpack, size_t(128) * 64 * sizeof(uint32_t)));
        // P5D fused lm_head argmax partial scratch: 1 float + 1 int per
        // (token, 128-output block); nb = vocab/128 = 1940 (248 KiB at Tmax=16).
        c.nb_argmax = (c.vocab + 127) / 128;
        Q4_CUDA_TRY(cudaMalloc(&c.pv, size_t(Tmax) * size_t(c.nb_argmax) * sizeof(float)));
        Q4_CUDA_TRY(cudaMalloc(&c.pi, size_t(Tmax) * size_t(c.nb_argmax) * sizeof(int32_t)));
        // P5B-3A draft-selector shortlist: prefix blocks 0..N-1 plus the three
        // final special-token blocks (vocab-384 .. vocab-1). Q4_DRAFT_SHORTLIST_BLOCKS
        // overrides N for A/B (0 disables the shortlist -> full vocab scan).
        const int nblocks = c.vocab / 128;
        int prefix = kDraftShortlistPrefixDefault;
        if (const char* e = std::getenv("Q4_DRAFT_SHORTLIST_BLOCKS")) prefix = std::atoi(e);
        if (prefix < 0) prefix = 0;
        if (prefix > nblocks - 3) prefix = nblocks - 3;
        if (prefix > 0) {
            c.short_blocks = prefix + 3;
            Q4_CUDA_TRY(cudaMalloc(&c.short_map, size_t(c.short_blocks) * sizeof(int32_t)));
            std::vector<int32_t> hmap;
            hmap.reserve(size_t(c.short_blocks));
            for (int b = 0; b < prefix; ++b) hmap.push_back(b);
            for (int b = nblocks - 3; b < nblocks; ++b) hmap.push_back(b);
            Q4_CUDA_TRY(cudaMemcpy(c.short_map, hmap.data(),
                                   size_t(c.short_blocks) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice));
        } else {
            c.short_blocks = 0;
            c.short_map = nullptr;
        }
        // P5K-2C-1: compact-logits scratch for the topk16 selector path:
        // [8][scan_blocks*128] floats (3.16 MB at the default 771-block
        // shortlist; replaces the 1.99 MB partial top-16 buffers).
        c.topk_blocks = c.short_blocks > 0 ? c.short_blocks : nblocks;
        Q4_CUDA_TRY(cudaMalloc(&c.topk_logits,
                               size_t(8) * size_t(c.topk_blocks) * 128 * sizeof(float)));
        std::fprintf(stderr, "[lm_head] draft shortlist prefix=%d scan_blocks=%d/%d\n", prefix,
                     c.short_blocks > 0 ? c.short_blocks : nblocks, nblocks);
        ensure_argmax_scratch(Tmax, err);
        // Match the verified q6k_bench occupancy settings (100% shared
        // carveout -> 2 CTAs/SM for the 38-47 KiB TC Q6_K kernels).
        (void)cudaFuncSetAttribute((const void*)lm_head_q6k_tc_forward_kernel<8>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void)cudaFuncSetAttribute((const void*)lm_head_q6k_tc_forward_kernel<16>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void)cudaFuncSetAttribute((const void*)lm_head_q6k_tc_argmax_kernel<8>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void)cudaFuncSetAttribute((const void*)lm_head_q6k_tc_argmax_kernel<16>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void)cudaFuncSetAttribute((const void*)lm_head_q6k_tc_compact_logits_kernel<8>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        lm_head_context_free(c);
        return false;
    }
}

void lm_head_context_free(LmHeadContext& c) {
    if (c.xh) cudaFree(c.xh);
    if (c.logits) cudaFree(c.logits);
    if (c.argmax) cudaFree(c.argmax);
    if (c.topk_ids) cudaFree(c.topk_ids);
    if (c.topk_vals) cudaFree(c.topk_vals);
    if (c.part_vals) cudaFree(c.part_vals);
    if (c.part_ids) cudaFree(c.part_ids);
    if (c.xpack) cudaFree(c.xpack);
    if (c.short_map) cudaFree(c.short_map);
    if (c.pv) cudaFree(c.pv);
    if (c.pi) cudaFree(c.pi);
    if (c.topk_logits) cudaFree(c.topk_logits);
    c = LmHeadContext{};
}

void lm_head_forward_launch(const Exl3Gpu& lm, const float* x, int T, LmHeadContext& c,
                            cudaStream_t stream) {
    if (lm.is_gguf) {
        if (T <= 0) return;
        if (lm.gguf_type != GGUF_TYPE_Q6_K || lm.gguf_raw == nullptr ||
            lm.gguf_row_bytes != 1680 || lm.I != 2048 || lm.O <= 0)
            throw std::runtime_error("lm_head_forward_launch: unsupported GGUF lm_head");
        // Phase 7C-2: Tensor Core Q6_K kernel, one CTA per 128 output rows.
        // NTOK=8 for T<=8 (also T=1..7), NTOK=16 for T=9..16.
        const int nblocks = (lm.O + 127) / 128;
        for (int t0 = 0; t0 < T; t0 += kQ6KMaxT) {
            const int tb = std::min(kQ6KMaxT, T - t0);
            subprof_begin("lm.kernel", stream);
            if (tb <= 8)
                lm_head_q6k_tc_forward_kernel<8><<<nblocks, 256, 0, stream>>>(
                    lm.gguf_raw, lm.gguf_row_bytes, lm.O,
                    x + size_t(t0) * size_t(lm.I), tb,
                    c.logits + size_t(t0) * size_t(c.vocab), c.vocab);
            else
                lm_head_q6k_tc_forward_kernel<16><<<nblocks, 256, 0, stream>>>(
                    lm.gguf_raw, lm.gguf_row_bytes, lm.O,
                    x + size_t(t0) * size_t(lm.I), tb,
                    c.logits + size_t(t0) * size_t(c.vocab), c.vocab);
            subprof_end("lm.kernel", stream);
        }
        return;
    }
    subprof_begin("lm.rotate", stream);
    lm_head_rotate_kernel<<<T * 16, 128, 0, stream>>>(x, lm.suh, c.xh, T);
    subprof_end("lm.rotate", stream);
    const int nb0 = 0;
    if (T <= 8 && c.xpack) {
        subprof_begin("lm.pack", stream);
        lm_head_pack_x_kernel<<<128, 32, 0, stream>>>(c.xh, T, c.xpack);
        subprof_end("lm.pack", stream);
        subprof_begin("lm.kernel", stream);
        if (lm.bits == 6)
            lm_head_kernel<6, true, false><<<lm.O / 128, 256, 0, stream>>>(
                lm.trellis, c.xh, c.xpack, lm.svh, T, c.logits, c.vocab, nullptr, nullptr, nb0);
        else
            lm_head_kernel<5, true, false><<<lm.O / 128, 256, 0, stream>>>(
                lm.trellis, c.xh, c.xpack, lm.svh, T, c.logits, c.vocab, nullptr, nullptr, nb0);
        subprof_end("lm.kernel", stream);
    } else {
        subprof_begin("lm.kernel", stream);
        if (lm.bits == 6)
            lm_head_kernel<6, false, false><<<lm.O / 128, 256, 0, stream>>>(
                lm.trellis, c.xh, nullptr, lm.svh, T, c.logits, c.vocab, nullptr, nullptr, nb0);
        else
            lm_head_kernel<5, false, false><<<lm.O / 128, 256, 0, stream>>>(
                lm.trellis, c.xh, nullptr, lm.svh, T, c.logits, c.vocab, nullptr, nullptr, nb0);
        subprof_end("lm.kernel", stream);
    }
}

void lm_head_forward_argmax_launch(const Exl3Gpu& lm, const float* x, int T,
                                   LmHeadContext& c, int32_t* out_idx,
                                   cudaStream_t stream) {
    if (T <= 0) return;
    if (lm.is_gguf) {
        if (T > 16 || lm.gguf_type != GGUF_TYPE_Q6_K || lm.gguf_raw == nullptr ||
            lm.gguf_row_bytes != 1680 || lm.I != 2048 || (lm.O % 128) != 0 ||
            lm.O != c.vocab || c.pv == nullptr || c.pi == nullptr ||
            c.nb_argmax != lm.O / 128) {
            // Safety fallback: full logits + two-stage argmax.
            lm_head_forward_launch(lm, x, T, c, stream);
            lm_head_argmax_launch(c.logits, T, c.vocab, out_idx, stream);
            return;
        }
        const int nb = c.nb_argmax;
        subprof_begin("lm.kernel", stream);
        if (T <= 8)
            lm_head_q6k_tc_argmax_kernel<8><<<nb, 256, 0, stream>>>(
                lm.gguf_raw, lm.gguf_row_bytes, lm.O, x, T, c.pv, c.pi, nb, c.logits,
                c.vocab);
        else
            lm_head_q6k_tc_argmax_kernel<16><<<nb, 256, 0, stream>>>(
                lm.gguf_raw, lm.gguf_row_bytes, lm.O, x, T, c.pv, c.pi, nb, c.logits,
                c.vocab);
        subprof_end("lm.kernel", stream);
        subprof_begin("lm.argmax_final", stream);
        argmax_final_kernel<<<T, 32, 0, stream>>>(c.pv, c.pi, T, nb, out_idx);
        subprof_end("lm.argmax_final", stream);
        return;
    }
    if (T > 16 || (lm.O % 128) != 0 || lm.O != c.vocab || c.pv == nullptr ||
        c.pi == nullptr || c.nb_argmax != lm.O / 128) {
        // Safety fallback: full logits + two-stage argmax.
        lm_head_forward_launch(lm, x, T, c, stream);
        lm_head_argmax_launch(c.logits, T, c.vocab, out_idx, stream);
        return;
    }
    const int nb = c.nb_argmax;
    subprof_begin("lm.rotate", stream);
    lm_head_rotate_kernel<<<T * 16, 128, 0, stream>>>(x, lm.suh, c.xh, T);
    subprof_end("lm.rotate", stream);
    if (T <= 8 && c.xpack) {
        subprof_begin("lm.pack", stream);
        lm_head_pack_x_kernel<<<128, 32, 0, stream>>>(c.xh, T, c.xpack);
        subprof_end("lm.pack", stream);
        subprof_begin("lm.kernel", stream);
        if (lm.bits == 6)
            lm_head_kernel<6, true, true><<<nb, 256, 0, stream>>>(
                lm.trellis, c.xh, c.xpack, lm.svh, T, c.logits, c.vocab, c.pv, c.pi,
                nb);
        else
            lm_head_kernel<5, true, true><<<nb, 256, 0, stream>>>(
                lm.trellis, c.xh, c.xpack, lm.svh, T, c.logits, c.vocab, c.pv, c.pi,
                nb);
        subprof_end("lm.kernel", stream);
    } else {
        subprof_begin("lm.kernel", stream);
        if (lm.bits == 6)
            lm_head_kernel<6, false, true><<<nb, 256, 0, stream>>>(
                lm.trellis, c.xh, nullptr, lm.svh, T, c.logits, c.vocab, c.pv, c.pi,
                nb);
        else
            lm_head_kernel<5, false, true><<<nb, 256, 0, stream>>>(
                lm.trellis, c.xh, nullptr, lm.svh, T, c.logits, c.vocab, c.pv, c.pi,
                nb);
        subprof_end("lm.kernel", stream);
    }
    subprof_begin("lm.argmax_final", stream);
    argmax_final_kernel<<<T, 32, 0, stream>>>(c.pv, c.pi, T, nb, out_idx);
    subprof_end("lm.argmax_final", stream);
}

void lm_head_set_materialize_logits(bool enable, cudaStream_t stream) {
    const int v = enable ? 1 : 0;
    Q4_CUDA_TRY(cudaMemcpyToSymbolAsync(g_lm_head_materialize_logits, &v, sizeof(int), 0,
                                        cudaMemcpyHostToDevice, stream));
}

void lm_head_argmax_launch(const float* logits, int T, int V, int32_t* out_idx,
                           cudaStream_t stream) {
    if (T > g_argmax_tmax) {
        // Should not happen (scratch sized for Tmax=16 in init); guard for safety.
        std::string err;
        ensure_argmax_scratch(T, err);
    }
    dim3 grid(kArgmaxBlocks, T);
    argmax_partial_kernel<<<grid, 256, 0, stream>>>(logits, T, V, kArgmaxBlocks, g_argmax_pv,
                                                    g_argmax_pi);
    argmax_final_kernel<<<T, 32, 0, stream>>>(g_argmax_pv, g_argmax_pi, T, kArgmaxBlocks, out_idx);
}

void lm_head_topk_launch(const float* logits, int T, int V, int k, int32_t* out_ids,
                         float* out_vals, cudaStream_t stream) {
    if (k < 1) return;
    if (k > 8) k = 8;
    topk_kernel<<<T, 256, 0, stream>>>(logits, T, V, k, out_ids, out_vals);
}

void lm_head_topk16_launch(const float* logits, int T, int V, int32_t* out_ids,
                           float* out_vals, cudaStream_t stream) {
    topk16_kernel<<<T, 256, 0, stream>>>(logits, T, V, out_ids, out_vals);
}

void lm_head_topk16_fused_launch(const Exl3Gpu& lm, const float* x, int T,
                                 LmHeadContext& c, int32_t* out_ids, float* out_vals,
                                 cudaStream_t stream) {
    if (T <= 0) return;
    if (T > 8 || (lm.O % 128) != 0 || lm.O != c.vocab || !c.topk_logits ||
        (!lm.is_gguf && !c.xpack) || c.topk_blocks <= 0) {
        lm_head_forward_launch(lm, x, T, c, stream);
        lm_head_topk16_launch(c.logits, T, c.vocab, out_ids, out_vals, stream);
        return;
    }
    const int nblocks = lm.O / 128;
    const bool use_short =
        (c.short_blocks > 0 && c.short_map != nullptr && c.short_blocks <= nblocks &&
         c.short_blocks <= c.topk_blocks);
    const int scan_blocks = use_short ? c.short_blocks : nblocks;
    const int N = scan_blocks * 128;
    if (lm.is_gguf) {
        if (lm.gguf_type != GGUF_TYPE_Q6_K || lm.gguf_raw == nullptr ||
            lm.gguf_row_bytes != 1680 || lm.I != 2048) {
            lm_head_forward_launch(lm, x, T, c, stream);
            lm_head_topk16_launch(c.logits, T, c.vocab, out_ids, out_vals, stream);
            return;
        }
        subprof_begin("lm.fused_topk16", stream);
        lm_head_q6k_tc_compact_logits_kernel<8><<<scan_blocks, 256, 0, stream>>>(
            lm.gguf_raw, lm.gguf_row_bytes, lm.O, x, T, N,
            use_short ? c.short_map : nullptr, c.topk_logits);
        subprof_end("lm.fused_topk16", stream);
    } else {
        subprof_begin("lm.rotate", stream);
        lm_head_rotate_kernel<<<T * 16, 128, 0, stream>>>(x, lm.suh, c.xh, T);
        subprof_end("lm.rotate", stream);
        subprof_begin("lm.pack", stream);
        lm_head_pack_x_kernel<<<128, 32, 0, stream>>>(c.xh, T, c.xpack);
        subprof_end("lm.pack", stream);
        subprof_begin("lm.fused_topk16", stream);
        if (lm.bits == 6)
            lm_head_compact_logits_kernel<6><<<scan_blocks, 256, 0, stream>>>(
                lm.trellis, c.xpack, lm.svh, T, N, use_short ? c.short_map : nullptr,
                c.topk_logits);
        else
            lm_head_compact_logits_kernel<5><<<scan_blocks, 256, 0, stream>>>(
                lm.trellis, c.xpack, lm.svh, T, N, use_short ? c.short_map : nullptr,
                c.topk_logits);
        subprof_end("lm.fused_topk16", stream);
    }
    const int S = scan_blocks >= 16 ? 16 : (scan_blocks > 0 ? scan_blocks : 1);
    subprof_begin("lm.stage2_topk16", stream);
    topk16_compact_split_kernel<<<dim3(T, S), 256, 0, stream>>>(
        c.topk_logits, use_short ? c.short_map : nullptr, scan_blocks, S, c.part_vals,
        c.part_ids);
    topk16_compact_merge_kernel<<<T, 32, 0, stream>>>(
        c.part_vals, c.part_ids, S * 16, out_ids, out_vals);
    subprof_end("lm.stage2_topk16", stream);
}

bool router_shared_scratch_init(RouterSharedScratch& s, int Tmax, cudaStream_t stream,
                                std::string& err, int Troute_max) {
    (void)stream;
    try {
        s = RouterSharedScratch{};
        s.Tmax = Tmax;
        const int tr = Troute_max > 0 ? Troute_max : Tmax;
        // P5L-4: route arrays can span the full prefill chunk (M<=1024) while
        // the shared/router compute scratch stays bounded by min(M,512).
        if (Tmax <= 16)
            Q4_CUDA_TRY(cudaMalloc(&s.router_logits, size_t(Tmax) * 256 * sizeof(float)));
        Q4_CUDA_TRY(cudaMalloc(&s.top_ids, size_t(tr) * 8 * sizeof(int32_t)));
        Q4_CUDA_TRY(cudaMalloc(&s.top_weights, size_t(tr) * 8 * sizeof(float)));
        Q4_CUDA_TRY(cudaMalloc(&s.is_cold, size_t(tr) * 8));
        // W5A: router sub-slices may exceed the shared-expert compute Tmax
        // (up to the full prefill route chunk `tr`), so size the router
        // output for max(Tmax, tr) rows to avoid overrunning on large chunks.
        const int rg_rows = (tr > Tmax) ? tr : Tmax;
        Q4_CUDA_TRY(cudaMalloc(&s.router_gate_out, size_t(rg_rows) * 257 * sizeof(float)));
        Q4_CUDA_TRY(cudaMalloc(&s.route_hot_slot, size_t(tr) * 8 * sizeof(int16_t)));
        Q4_CUDA_TRY(cudaMalloc(&s.route_cold_slot, size_t(tr) * 8 * sizeof(int16_t)));
        Q4_CUDA_TRY(cudaMalloc(&s.sh_gate, size_t(Tmax) * 512 * sizeof(float)));
        Q4_CUDA_TRY(cudaMalloc(&s.sh_up, size_t(Tmax) * 512 * sizeof(float)));
        Q4_CUDA_TRY(cudaMalloc(&s.sh_hidden, size_t(Tmax) * 512 * sizeof(float)));
        if (Tmax <= 16)
            Q4_CUDA_TRY(cudaMalloc(&s.sh_out, size_t(Tmax) * 2048 * sizeof(float)));
        Q4_CUDA_TRY(cudaMalloc(&s.sh_gate_scalar, size_t(tr) * sizeof(float)));
        Q4_CUDA_TRY(cudaMalloc(&s.sh_gated, size_t(Tmax) * 2048 * sizeof(float)));
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        router_shared_scratch_free(s);
        return false;
    }
}

void router_shared_scratch_free(RouterSharedScratch& s) {
    if (s.router_logits) cudaFree(s.router_logits);
    if (s.top_ids) cudaFree(s.top_ids);
    if (s.top_weights) cudaFree(s.top_weights);
    if (s.is_cold) cudaFree(s.is_cold);
    if (s.router_gate_out) cudaFree(s.router_gate_out);
    if (s.route_hot_slot) cudaFree(s.route_hot_slot);
    if (s.route_cold_slot) cudaFree(s.route_cold_slot);
    if (s.sh_gate) cudaFree(s.sh_gate);
    if (s.sh_up) cudaFree(s.sh_up);
    if (s.sh_hidden) cudaFree(s.sh_hidden);
    if (s.sh_out) cudaFree(s.sh_out);
    if (s.sh_gate_scalar) cudaFree(s.sh_gate_scalar);
    if (s.sh_gated) cudaFree(s.sh_gated);
    s = RouterSharedScratch{};
}

void router_launch(const uint16_t* router_f16, const float* x, int T, RouterSharedScratch& s,
                   const uint8_t* expert_hot, cudaStream_t stream) {
    f16_linear_launch(router_f16, 256, 2048, x, T, s.router_logits, stream);
    router_topk_kernel<<<T, 256, 0, stream>>>(s.router_logits, T, expert_hot, s.top_ids,
                                              s.top_weights, s.is_cold);
}

// Shared-expert packed path: x is quantized once for gate+up, then hidden
// [T][512] is quantized for down. gate_vals[t * gate_stride] is the shared
// expert sigmoid gate scalar (row 256 of router_gate_out, or sh_gate_scalar).
// P5B-4b: Q selects the packed dense mode (Q8/Q4/Q5/Q6) shared by gate/up/down.
template <int TT, DenseQuant Q, bool FUSE_COMBINE = false>
static void launch_shared_q8_q(const SharedGpu& w, const float* x,
                               const RouterSharedScratch& s, const float* gate_vals,
                               int gate_stride, const DenseScratch& dense,
                               cudaStream_t stream,
                               const float* combine_partial = nullptr,
                               float* combine_out = nullptr) {
    subprof_begin("rs.shared.gate_up", stream);
    if constexpr (TT <= 8) {
        // P5B-3A: x Q8 quantization fused into the gate/up kernel (bit-exact).
        q8_gate_up_swiglu_kernel<TT, Q><<<Qwen4Config::kSharedInter / 16, 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(w.gate.w), w.gate.hi,
            reinterpret_cast<const uint32_t*>(w.gate.scale),
            reinterpret_cast<const uint4*>(w.up.w), w.up.hi,
            reinterpret_cast<const uint32_t*>(w.up.scale), Qwen4Config::kHidden,
            Qwen4Config::kHidden / 32, x, dense.bpack, dense.bscale, s.sh_hidden);
    } else {
        q8_quantize_launch(x, TT, Qwen4Config::kHidden, dense, stream);
        q8_gate_up_swiglu_kernel<TT, Q><<<Qwen4Config::kSharedInter / 16, 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(w.gate.w), w.gate.hi,
            reinterpret_cast<const uint32_t*>(w.gate.scale),
            reinterpret_cast<const uint4*>(w.up.w), w.up.hi,
            reinterpret_cast<const uint32_t*>(w.up.scale), Qwen4Config::kHidden,
            Qwen4Config::kHidden / 32, x, dense.bpack, dense.bscale, s.sh_hidden);
    }
    subprof_end("rs.shared.gate_up", stream);
    subprof_begin("rs.shared.down", stream);
    if constexpr (TT <= 8) {
        // P5B-3A: hidden Q8 quantization fused into the down/gate kernel.
        q8_down_gated_kernel<TT, Q, FUSE_COMBINE><<<Qwen4Config::kHidden / 16, 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(w.down.w), w.down.hi,
            reinterpret_cast<const uint32_t*>(w.down.scale), Qwen4Config::kHidden,
            Qwen4Config::kSharedInter, Qwen4Config::kSharedInter / 32, gate_vals, gate_stride,
            s.sh_hidden, dense.bpack, dense.bscale, s.sh_gated, combine_partial, combine_out);
    } else {
        q8_quantize_launch(s.sh_hidden, TT, Qwen4Config::kSharedInter, dense, stream);
        q8_down_gated_kernel<TT, Q, FUSE_COMBINE><<<Qwen4Config::kHidden / 16, 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(w.down.w), w.down.hi,
            reinterpret_cast<const uint32_t*>(w.down.scale), Qwen4Config::kHidden,
            Qwen4Config::kSharedInter, Qwen4Config::kSharedInter / 32, gate_vals, gate_stride,
            s.sh_hidden, dense.bpack, dense.bscale, s.sh_gated, combine_partial, combine_out);
    }
    subprof_end("rs.shared.down", stream);
}

template <int TT>
static void launch_shared_q8(const SharedGpu& w, const float* x,
                             const RouterSharedScratch& s, const float* gate_vals,
                             int gate_stride, const DenseScratch& dense,
                             cudaStream_t stream) {
    switch (w.gate.quant) {
        case Q4: launch_shared_q8_q<TT, Q4>(w, x, s, gate_vals, gate_stride, dense, stream); break;
        case Q5: launch_shared_q8_q<TT, Q5>(w, x, s, gate_vals, gate_stride, dense, stream); break;
        case Q6: launch_shared_q8_q<TT, Q6>(w, x, s, gate_vals, gate_stride, dense, stream); break;
        default: launch_shared_q8_q<TT, Q8>(w, x, s, gate_vals, gate_stride, dense, stream); break;
    }
}

void shared_expert_launch(const SharedGpu& w, const uint16_t* gate_weight_f16, const float* x,
                          int T, RouterSharedScratch& s, const DenseScratch& dense,
                          cudaStream_t stream) {
    f16_linear_launch(gate_weight_f16, 1, Qwen4Config::kHidden, x, T, s.sh_gate_scalar, stream);
    switch (T) {
        case 1: launch_shared_q8<1>(w, x, s, s.sh_gate_scalar, 1, dense, stream); break;
        case 2: launch_shared_q8<2>(w, x, s, s.sh_gate_scalar, 1, dense, stream); break;
        case 3: launch_shared_q8<3>(w, x, s, s.sh_gate_scalar, 1, dense, stream); break;
        case 4: launch_shared_q8<4>(w, x, s, s.sh_gate_scalar, 1, dense, stream); break;
        case 5: launch_shared_q8<5>(w, x, s, s.sh_gate_scalar, 1, dense, stream); break;
        case 6: launch_shared_q8<6>(w, x, s, s.sh_gate_scalar, 1, dense, stream); break;
        case 7: launch_shared_q8<7>(w, x, s, s.sh_gate_scalar, 1, dense, stream); break;
        case 8: launch_shared_q8<8>(w, x, s, s.sh_gate_scalar, 1, dense, stream); break;
        case 9: launch_shared_q8<9>(w, x, s, s.sh_gate_scalar, 1, dense, stream); break;
        case 10: launch_shared_q8<10>(w, x, s, s.sh_gate_scalar, 1, dense, stream); break;
        case 11: launch_shared_q8<11>(w, x, s, s.sh_gate_scalar, 1, dense, stream); break;
        case 12: launch_shared_q8<12>(w, x, s, s.sh_gate_scalar, 1, dense, stream); break;
        case 13: launch_shared_q8<13>(w, x, s, s.sh_gate_scalar, 1, dense, stream); break;
        case 14: launch_shared_q8<14>(w, x, s, s.sh_gate_scalar, 1, dense, stream); break;
        case 15: launch_shared_q8<15>(w, x, s, s.sh_gate_scalar, 1, dense, stream); break;
        case 16: launch_shared_q8<16>(w, x, s, s.sh_gate_scalar, 1, dense, stream); break;
        default: break;
    }
}

void router_shared_launch(const uint16_t* router_f16, const SharedGpu& w,
                          const uint16_t* gate_weight_f16, const float* x, int T,
                          RouterSharedScratch& s, const DenseScratch& dense,
                          const uint8_t* expert_hot, cudaStream_t stream) {
    router_launch(router_f16, x, T, s, expert_hot, stream);
    shared_expert_launch(w, gate_weight_f16, x, T, s, dense, stream);
}

void router_linear_launch(const uint16_t* router_gate_f16, const float* x, int T,
                          RouterSharedScratch& s, cudaStream_t stream) {
    subprof_begin("rs.router_linear", stream);
    const int rblocks = 257;  // 257 blocks x 1 row, 128 threads (4 warps)
    switch (T) {
        case 1: f16_router_linear_kernel<1><<<rblocks, 128, 0, stream>>>(router_gate_f16, x, s.router_gate_out); break;
        case 2: f16_router_linear_kernel<2><<<rblocks, 128, 0, stream>>>(router_gate_f16, x, s.router_gate_out); break;
        case 3: f16_router_linear_kernel<3><<<rblocks, 128, 0, stream>>>(router_gate_f16, x, s.router_gate_out); break;
        case 4: f16_router_linear_kernel<4><<<rblocks, 128, 0, stream>>>(router_gate_f16, x, s.router_gate_out); break;
        case 5: f16_router_linear_kernel<5><<<rblocks, 128, 0, stream>>>(router_gate_f16, x, s.router_gate_out); break;
        case 6: f16_router_linear_kernel<6><<<rblocks, 128, 0, stream>>>(router_gate_f16, x, s.router_gate_out); break;
        case 7: f16_router_linear_kernel<7><<<rblocks, 128, 0, stream>>>(router_gate_f16, x, s.router_gate_out); break;
        case 8: f16_router_linear_kernel<8><<<rblocks, 128, 0, stream>>>(router_gate_f16, x, s.router_gate_out); break;
        case 9: f16_router_linear_kernel<9><<<rblocks, 128, 0, stream>>>(router_gate_f16, x, s.router_gate_out); break;
        case 10: f16_router_linear_kernel<10><<<rblocks, 128, 0, stream>>>(router_gate_f16, x, s.router_gate_out); break;
        case 11: f16_router_linear_kernel<11><<<rblocks, 128, 0, stream>>>(router_gate_f16, x, s.router_gate_out); break;
        case 12: f16_router_linear_kernel<12><<<rblocks, 128, 0, stream>>>(router_gate_f16, x, s.router_gate_out); break;
        case 13: f16_router_linear_kernel<13><<<rblocks, 128, 0, stream>>>(router_gate_f16, x, s.router_gate_out); break;
        case 14: f16_router_linear_kernel<14><<<rblocks, 128, 0, stream>>>(router_gate_f16, x, s.router_gate_out); break;
        case 15: f16_router_linear_kernel<15><<<rblocks, 128, 0, stream>>>(router_gate_f16, x, s.router_gate_out); break;
        case 16: f16_router_linear_kernel<16><<<rblocks, 128, 0, stream>>>(router_gate_f16, x, s.router_gate_out); break;
        default: break;
    }
    subprof_end("rs.router_linear", stream);
}

void router_launch_fused(const uint16_t* router_gate_f16, const float* x, int T,
                         RouterSharedScratch& s, const int16_t* hot_slot_map,
                         const int16_t* cold_slot_map, cudaStream_t stream,
                         int16_t* route_ids_out) {
    router_linear_launch(router_gate_f16, x, T, s, stream);
    subprof_begin("rs.router_topk", stream);
    router_topk_warp_kernel<<<T, 32, 0, stream>>>(
        s.router_gate_out, T, 257, hot_slot_map, cold_slot_map, s.top_ids, s.top_weights,
        s.route_hot_slot, s.route_cold_slot, route_ids_out);
    subprof_end("rs.router_topk", stream);
}

void shared_expert_fused_launch(const SharedGpu& w, const float* x,
                                const RouterSharedScratch& s, const DenseScratch& dense,
                                int T, cudaStream_t stream) {
    switch (T) {
        case 1: launch_shared_q8<1>(w, x, s, s.router_gate_out + 256, 257, dense, stream); break;
        case 2: launch_shared_q8<2>(w, x, s, s.router_gate_out + 256, 257, dense, stream); break;
        case 3: launch_shared_q8<3>(w, x, s, s.router_gate_out + 256, 257, dense, stream); break;
        case 4: launch_shared_q8<4>(w, x, s, s.router_gate_out + 256, 257, dense, stream); break;
        case 5: launch_shared_q8<5>(w, x, s, s.router_gate_out + 256, 257, dense, stream); break;
        case 6: launch_shared_q8<6>(w, x, s, s.router_gate_out + 256, 257, dense, stream); break;
        case 7: launch_shared_q8<7>(w, x, s, s.router_gate_out + 256, 257, dense, stream); break;
        case 8: launch_shared_q8<8>(w, x, s, s.router_gate_out + 256, 257, dense, stream); break;
        case 9: launch_shared_q8<9>(w, x, s, s.router_gate_out + 256, 257, dense, stream); break;
        case 10: launch_shared_q8<10>(w, x, s, s.router_gate_out + 256, 257, dense, stream); break;
        case 11: launch_shared_q8<11>(w, x, s, s.router_gate_out + 256, 257, dense, stream); break;
        case 12: launch_shared_q8<12>(w, x, s, s.router_gate_out + 256, 257, dense, stream); break;
        case 13: launch_shared_q8<13>(w, x, s, s.router_gate_out + 256, 257, dense, stream); break;
        case 14: launch_shared_q8<14>(w, x, s, s.router_gate_out + 256, 257, dense, stream); break;
        case 15: launch_shared_q8<15>(w, x, s, s.router_gate_out + 256, 257, dense, stream); break;
        case 16: launch_shared_q8<16>(w, x, s, s.router_gate_out + 256, 257, dense, stream); break;
        default: break;
    }
}

// P7C-5A: cold==0 fused shared expert + combined MoE+shared output. The
// shared Q8 gate/up + down path is identical to shared_expert_fused_launch
// (shared weights are always Q8 packed in both loaders), except the down
// epilogue sums the 8 routed expert partial rows in canonical k=0..7 order and
// adds the shared-expert output into `out` (d_block), removing the per-layer
// moe_combine_add kernel launch. Requires out [T][2048], combine_partial
// [T*8][2048].
template <int TT>
static void launch_shared_q8_combine_gate_up_q8(const SharedGpu& w, const float* x,
                                                const RouterSharedScratch& s,
                                                const DenseScratch& dense,
                                                cudaStream_t stream) {
    subprof_begin("rs.shared.gate_up", stream);
    if constexpr (TT > 8)
        q8_quantize_launch(x, TT, Qwen4Config::kHidden, dense, stream);
    q8_gate_up_swiglu_kernel<TT, Q8><<<Qwen4Config::kSharedInter / 16, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(w.gate.w), w.gate.hi,
        reinterpret_cast<const uint32_t*>(w.gate.scale),
        reinterpret_cast<const uint4*>(w.up.w), w.up.hi,
        reinterpret_cast<const uint32_t*>(w.up.scale), Qwen4Config::kHidden,
        Qwen4Config::kHidden / 32, x, dense.bpack, dense.bscale, s.sh_hidden);
    subprof_end("rs.shared.gate_up", stream);
}

template <int TT>
static void launch_shared_q8_combine_down_q8(const SharedGpu& w,
                                             const RouterSharedScratch& s,
                                             const DenseScratch& dense, const float* partial,
                                             float* out, cudaStream_t stream) {
    const float* gate_vals = s.router_gate_out + 256;
    subprof_begin("rs.shared.down", stream);
    if constexpr (TT <= 8) {
        q8_down_gated_kernel<TT, Q8, true><<<Qwen4Config::kHidden / 16, 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(w.down.w), w.down.hi,
            reinterpret_cast<const uint32_t*>(w.down.scale), Qwen4Config::kHidden,
            Qwen4Config::kSharedInter, Qwen4Config::kSharedInter / 32, gate_vals, 257,
            s.sh_hidden, dense.bpack, dense.bscale, nullptr, partial, out);
    } else {
        q8_quantize_launch(s.sh_hidden, TT, Qwen4Config::kSharedInter, dense, stream);
        q8_down_gated_kernel<TT, Q8, true><<<Qwen4Config::kHidden / 16, 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(w.down.w), w.down.hi,
            reinterpret_cast<const uint32_t*>(w.down.scale), Qwen4Config::kHidden,
            Qwen4Config::kSharedInter, Qwen4Config::kSharedInter / 32, gate_vals, 257,
            s.sh_hidden, dense.bpack, dense.bscale, nullptr, partial, out);
    }
    subprof_end("rs.shared.down", stream);
}

void shared_expert_fused_combine_gate_up_launch(const SharedGpu& w, const float* x,
                                                const RouterSharedScratch& s,
                                                const DenseScratch& dense, int T,
                                                cudaStream_t stream) {
    switch (T) {
        case 1: launch_shared_q8_combine_gate_up_q8<1>(w, x, s, dense, stream); break;
        case 2: launch_shared_q8_combine_gate_up_q8<2>(w, x, s, dense, stream); break;
        case 3: launch_shared_q8_combine_gate_up_q8<3>(w, x, s, dense, stream); break;
        case 4: launch_shared_q8_combine_gate_up_q8<4>(w, x, s, dense, stream); break;
        case 5: launch_shared_q8_combine_gate_up_q8<5>(w, x, s, dense, stream); break;
        case 6: launch_shared_q8_combine_gate_up_q8<6>(w, x, s, dense, stream); break;
        case 7: launch_shared_q8_combine_gate_up_q8<7>(w, x, s, dense, stream); break;
        case 8: launch_shared_q8_combine_gate_up_q8<8>(w, x, s, dense, stream); break;
        case 9: launch_shared_q8_combine_gate_up_q8<9>(w, x, s, dense, stream); break;
        case 10: launch_shared_q8_combine_gate_up_q8<10>(w, x, s, dense, stream); break;
        case 11: launch_shared_q8_combine_gate_up_q8<11>(w, x, s, dense, stream); break;
        case 12: launch_shared_q8_combine_gate_up_q8<12>(w, x, s, dense, stream); break;
        case 13: launch_shared_q8_combine_gate_up_q8<13>(w, x, s, dense, stream); break;
        case 14: launch_shared_q8_combine_gate_up_q8<14>(w, x, s, dense, stream); break;
        case 15: launch_shared_q8_combine_gate_up_q8<15>(w, x, s, dense, stream); break;
        case 16: launch_shared_q8_combine_gate_up_q8<16>(w, x, s, dense, stream); break;
        default: break;
    }
}

void shared_expert_fused_combine_down_launch(const SharedGpu& w,
                                             const RouterSharedScratch& s,
                                             const DenseScratch& dense, int T,
                                             const float* partial, float* out,
                                             cudaStream_t stream) {
    switch (T) {
        case 1: launch_shared_q8_combine_down_q8<1>(w, s, dense, partial, out, stream); break;
        case 2: launch_shared_q8_combine_down_q8<2>(w, s, dense, partial, out, stream); break;
        case 3: launch_shared_q8_combine_down_q8<3>(w, s, dense, partial, out, stream); break;
        case 4: launch_shared_q8_combine_down_q8<4>(w, s, dense, partial, out, stream); break;
        case 5: launch_shared_q8_combine_down_q8<5>(w, s, dense, partial, out, stream); break;
        case 6: launch_shared_q8_combine_down_q8<6>(w, s, dense, partial, out, stream); break;
        case 7: launch_shared_q8_combine_down_q8<7>(w, s, dense, partial, out, stream); break;
        case 8: launch_shared_q8_combine_down_q8<8>(w, s, dense, partial, out, stream); break;
        case 9: launch_shared_q8_combine_down_q8<9>(w, s, dense, partial, out, stream); break;
        case 10: launch_shared_q8_combine_down_q8<10>(w, s, dense, partial, out, stream); break;
        case 11: launch_shared_q8_combine_down_q8<11>(w, s, dense, partial, out, stream); break;
        case 12: launch_shared_q8_combine_down_q8<12>(w, s, dense, partial, out, stream); break;
        case 13: launch_shared_q8_combine_down_q8<13>(w, s, dense, partial, out, stream); break;
        case 14: launch_shared_q8_combine_down_q8<14>(w, s, dense, partial, out, stream); break;
        case 15: launch_shared_q8_combine_down_q8<15>(w, s, dense, partial, out, stream); break;
        case 16: launch_shared_q8_combine_down_q8<16>(w, s, dense, partial, out, stream); break;
        default: break;
    }
}

void shared_expert_fused_combine_launch(const SharedGpu& w, const float* x,
                                        const RouterSharedScratch& s,
                                        const DenseScratch& dense, int T,
                                        const float* partial, float* out,
                                        cudaStream_t stream) {
    shared_expert_fused_combine_gate_up_launch(w, x, s, dense, T, stream);
    shared_expert_fused_combine_down_launch(w, s, dense, T, partial, out, stream);
}
// ===========================================================================
// Phase 5C-2: large-M chunked prefill dense kernels (separate from T<=16)
// ===========================================================================
namespace {

#define Q4_PF_TRY(expr)                                                                   \
    do {                                                                                  \
        cudaError_t q4pf_err__ = (expr);                                                  \
        if (q4pf_err__ != cudaSuccess)                                                    \
            throw std::runtime_error(std::string(#expr " failed: ") + cudaGetErrorString(q4pf_err__)); \
    } while (0)

// Quantize x [M][I] into the packed Q8_0 mma B-fragment layout with NT token
// blocks of 8; per-block scales stored b-major [nb][Mmax]. One 32-thread block
// per (k-block b, NT token block): grid = (nb, NT).
__global__ void __launch_bounds__(32) q8_quantize_prefill_kernel(
    const float* __restrict__ x, int M, int I, int nb, int Mmax,
    uint2* __restrict__ bpack, float* __restrict__ bscale) {
    const int b = blockIdx.x;
    const int nt = blockIdx.y;
    if (b >= nb) return;
    const int lane = threadIdx.x;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int kbase = b * 32 + t4 * 4;
    const int tok = nt * 8 + g;
    const bool valid = tok < M;
    float4 x0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 x1 = x0;
    if (valid) {
        const float* p = x + size_t(tok) * size_t(I) + kbase;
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
        return uint32_t(uint8_t(int8_t(q0))) | (uint32_t(uint8_t(int8_t(q1))) << 8) |
               (uint32_t(uint8_t(int8_t(q2))) << 16) |
               (uint32_t(uint8_t(int8_t(q3))) << 24);
    };
    const uint32_t w0 = pack4(x0);
    const uint32_t w1 = pack4(x1);
    bpack[(size_t(nt) * size_t(nb) + size_t(b)) * 32 + lane] =
        valid ? make_uint2(w0, w1) : make_uint2(0u, 0u);
    if (t4 == 0) bscale[size_t(b) * size_t(Mmax) + size_t(tok)] = valid ? sc : 0.0f;
}

// P13E: Q8 dense prefill GEMM with 2-stage cp.async shared-memory ring and
// register running segment sum. Same CTA tile (64x128), warp tile (32x32),
// 8 deterministic K segments, and exact per-output accumulation order as
// q8_gemm_prefill_kernel: each segment accumulates fmaf over ascending b in a
// zeroed register acc, then adds the segment partial in segment order 0..7
// into a register running sum (seg0 assignment, then += for seg1..7),
// reproducing the s_tot update sequence bit-for-bit. Direct scattered epilogue
// writes (32B contiguous row strips) avoid the 32 KiB shared transpose tile.
// Weight/B/scale tiles are staged once per CTA per b via cp.async (4x fewer
// weight loads, 2x fewer B loads, coalesced scales), then read from smem.
namespace q8pf {
constexpr int kA = 2048;   // 4 row-tiles * 32 lanes * 16 B (Q8 A fragments)
constexpr int kB = 4096;   // 16 token-tiles * 32 lanes * 8 B (B fragments)
constexpr int kWS = 128;   // 4 row-tiles * 8 u32 (half2 weight scales)
constexpr int kBS = 512;   // 128 tokens * 4 B (activation scales)
constexpr int kStage = kA + kB + kWS + kBS;
// L3: 3-stage ring (2 blocks prefetched) with wait_group 1 so issue(b+2)
// overlaps compute(b) just like pipe2/pair kernels.
struct alignas(16) Smem {
    uint8_t ring[3][kStage];
};
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void wait0() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
__device__ __forceinline__ void wait1() { asm volatile("cp.async.wait_group 1;\n" ::: "memory"); }
}  // namespace q8pf

template <DenseQuant Q, int EPI, bool QKVZ>
__global__ void __launch_bounds__(256, 2) q8_gemm_prefill_pipe_kernel(
    const uint4* __restrict__ wpack, const uint8_t* __restrict__ whip,
    const uint32_t* __restrict__ wsc_pack, int O0, int O1,
    float* __restrict__ y0, float* __restrict__ y1, int nb, const uint2* __restrict__ bpack,
    const float* __restrict__ bscale, int M, int Mmax) {
    __shared__ q8pf::Smem sh;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int rg = warp >> 2;
    const int tg = warp & 3;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int tile0 = blockIdx.y;
    const int tblock = blockIdx.x;
    const int m0 = tblock * 128;
    if (m0 >= M) return;
    const int ntmax = (M + 7) >> 3;
    const int gtile_base = tile0 * 4;

    auto issue = [&](int b, int stage) {
        uint8_t* sp = sh.ring[stage];
        // B fragments: 256 x 16B chunks (thread -> token-tile l, chunk c).
        {
            const int l = tid >> 4;
            const int c = tid & 15;
            int ntg = tblock * 16 + l;
            if (ntg >= ntmax) ntg = ntmax - 1;
            const uint2* src =
                bpack + ((size_t(ntg) * size_t(nb) + size_t(b)) * 32 + 2 * c);
            cp_async_cg_16(sp + q8pf::kA + (l * 32 + 2 * c) * 8, src);
        }
        // A (weight) fragments: each row-tile gets a 512B shared slot.
        if constexpr (Q == Q8) {
            if (tid < 128) {
                const int gt = tid >> 5;
                const int lw = tid & 31;
                const uint4* src =
                    wpack + ((size_t(gtile_base + gt) * size_t(nb) + size_t(b)) * 32 + lw);
                cp_async_cg_16(sp + (gt * 32 + lw) * 16, src);
            }
        } else {
            constexpr int kHiCh = (Q == Q4) ? 0 : (Q == Q5 ? 4 : 8);
            constexpr int kCh = 16 + kHiCh;
            if (tid < 4 * kCh) {
                const int gt = tid / kCh;
                const int c = tid - gt * kCh;
                uint8_t* dstbase = sp + gt * 512;
                const size_t block = size_t(gtile_base + gt) * size_t(nb) + size_t(b);
                if (c < 16) {
                    const uint2* wlo = reinterpret_cast<const uint2*>(wpack);
                    cp_async_cg_16(dstbase + c * 16, wlo + block * 32 + 2 * c);
                } else {
                    const int hc = c - 16;
                    if constexpr (Q == Q5) {
                        const uint16_t* whi = reinterpret_cast<const uint16_t*>(whip);
                        cp_async_cg_16(dstbase + 256 + hc * 16,
                                       whi + block * 32 + hc * 8);
                    } else {
                        const uint32_t* whi = reinterpret_cast<const uint32_t*>(whip);
                        cp_async_cg_16(dstbase + 256 + hc * 16,
                                       whi + block * 32 + hc * 4);
                    }
                }
            }
        }
        // Activation scales: 128 floats = 32 x 16B (guarded for partial tiles).
        if (tid < 32) {
            if (m0 + tid * 4 < M) {
                const float* src = bscale + size_t(b) * size_t(Mmax) + m0 + tid * 4;
                cp_async_cg_16(sp + q8pf::kA + q8pf::kB + q8pf::kWS + tid * 16, src);
            } else {
                *reinterpret_cast<uint4*>(sp + q8pf::kA + q8pf::kB + q8pf::kWS + tid * 16) =
                    make_uint4(0u, 0u, 0u, 0u);
            }
        }
        // Weight scales: 4 row-tiles x 8 u32 = 8 x 16B chunks.
        if (tid >= 128 && tid < 136) {
            const int t = tid - 128;
            const int gt = t >> 1;
            const int half = t & 1;
            const uint32_t* src =
                wsc_pack + ((size_t(gtile_base + gt) * size_t(nb) + size_t(b)) * 8 +
                            half * 4);
            cp_async_cg_16(sp + q8pf::kA + q8pf::kB + (gt * 8 + half * 4) * 4, src);
        }
        q8pf::commit();
    };

    // Prefetch blocks 0 and 1 (keep exactly 2 cp.async groups in flight even
    // for a degenerate nb == 1 matrix by committing an empty second group).
    issue(0, 0);
    if (nb > 1) issue(1, 1);
    else q8pf::commit();
    int cur_stage = 0;
    int pf_stage = 2;

    float acc[2][4][4];
    float sum[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int k = 0; k < 4; ++k) sum[mt][nt][k] = 0.0f;

    for (int seg = 0; seg < 8; ++seg) {
        const int b0 = (seg * nb) / 8;
        const int b1 = ((seg + 1) * nb) / 8;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int k = 0; k < 4; ++k) acc[mt][nt][k] = 0.0f;
        for (int b = b0; b < b1; ++b) {
            // L3: wait_group 1 retires block b's group while b+1 (and after
            // issue, b+2) stay in flight; __syncthreads also guarantees every
            // thread finished reading stage (b-1)%3 before issue(b+2) reuses
            // it. Arithmetic order (segments 0..7, ascending b fmaf) is
            // unchanged.
            q8pf::wait1();
            __syncthreads();
            const int pf = b + 2;
            if (pf < nb) issue(pf, pf_stage);
            else q8pf::commit();
            if (++pf_stage == 3) pf_stage = 0;
            const uint8_t* sp = sh.ring[cur_stage];
            if (++cur_stage == 3) cur_stage = 0;
            const uint2* sB = reinterpret_cast<const uint2*>(sp + q8pf::kA);
            const uint32_t* sWS =
                reinterpret_cast<const uint32_t*>(sp + q8pf::kA + q8pf::kB);
            const float* sBS =
                reinterpret_cast<const float*>(sp + q8pf::kA + q8pf::kB + q8pf::kWS);
            uint2 bv[4];
            float xs[4][2];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int lnt = tg * 4 + nt;
                bv[nt] = sB[lnt * 32 + lane];
                const int tl = tg * 32 + nt * 8 + t4 * 2;
                const float2 x = *reinterpret_cast<const float2*>(sBS + tl);
                xs[nt][0] = x.x;
                xs[nt][1] = x.y;
            }
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int gt = rg * 2 + mt;
                const uint32_t spk = sWS[gt * 8 + g];
                const float2 ws = __half22float2(*reinterpret_cast<const __half2*>(&spk));
                uint32_t a[4];
                if constexpr (Q == Q8) {
                    const uint4 rw = *reinterpret_cast<const uint4*>(sp + gt * 512 + lane * 16);
                    unpack_w_raw<Q>(rw, a);
                } else if constexpr (Q == Q4) {
                    const uint2 rw = *reinterpret_cast<const uint2*>(sp + gt * 512 + lane * 8);
                    unpack_w_raw<Q>(rw, a);
                } else {
                    typename WFragT<Q>::type rw;
                    rw.lo = *reinterpret_cast<const uint2*>(sp + gt * 512 + lane * 8);
                    if constexpr (Q == Q5) {
                        rw.hi = *reinterpret_cast<const uint16_t*>(sp + gt * 512 + 256 + lane * 2);
                    } else {
                        rw.hi = *reinterpret_cast<const uint32_t*>(sp + gt * 512 + 256 + lane * 4);
                    }
                    unpack_w_raw<Q>(rw, a);
                }
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int32_t c[4] = {0, 0, 0, 0};
                    q4cuda::mma_m16n8k32_s8(c, a, bv[nt].x, bv[nt].y, c);
                    acc[mt][nt][0] = fmaf(float(c[0]), ws.x * xs[nt][0], acc[mt][nt][0]);
                    acc[mt][nt][1] = fmaf(float(c[1]), ws.x * xs[nt][1], acc[mt][nt][1]);
                    acc[mt][nt][2] = fmaf(float(c[2]), ws.y * xs[nt][0], acc[mt][nt][2]);
                    acc[mt][nt][3] = fmaf(float(c[3]), ws.y * xs[nt][1], acc[mt][nt][3]);
                }
            }
        }
        if (seg == 0) {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                    for (int k = 0; k < 4; ++k) sum[mt][nt][k] = acc[mt][nt][k];
        } else {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                    for (int k = 0; k < 4; ++k) sum[mt][nt][k] += acc[mt][nt][k];
        }
    }

    // Direct epilogue: each thread writes its 32 tile outputs; lanes g=0..7 of
    // each t4 group cover 8 contiguous rows (32B) per token.
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int gt = tile0 * 4 + rg * 2 + mt;
        const int row0 = gt * 16 + g;
        const int row8 = row0 + 8;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int t0 = m0 + tg * 32 + nt * 8 + t4 * 2;
            float v00 = sum[mt][nt][0];
            float v01 = sum[mt][nt][1];
            float v10 = sum[mt][nt][2];
            float v11 = sum[mt][nt][3];
            if constexpr (EPI == kPrefillEpiSilu025) {
                auto silu = [](float v) {
                    const float z = v * 0.25f;
                    return __fdividef(z, 1.0f + __expf(-z));
                };
                v00 = silu(v00);
                v01 = silu(v01);
                v10 = silu(v10);
                v11 = silu(v11);
            }
            if constexpr (QKVZ) {
                if (gt < (O0 >> 4)) {
                    if (t0 < M) {
                        y0[size_t(t0) * size_t(O0) + row0] = v00;
                        y0[size_t(t0) * size_t(O0) + row8] = v10;
                    }
                    if (t0 + 1 < M) {
                        y0[size_t(t0 + 1) * size_t(O0) + row0] = v01;
                        y0[size_t(t0 + 1) * size_t(O0) + row8] = v11;
                    }
                } else {
                    const int gl = gt - (O0 >> 4);
                    const int r0l = gl * 16 + g;
                    const int r8l = r0l + 8;
                    if (t0 < M) {
                        y1[size_t(t0) * size_t(O1) + r0l] = v00;
                        y1[size_t(t0) * size_t(O1) + r8l] = v10;
                    }
                    if (t0 + 1 < M) {
                        y1[size_t(t0 + 1) * size_t(O1) + r0l] = v01;
                        y1[size_t(t0 + 1) * size_t(O1) + r8l] = v11;
                    }
                }
            } else {
                if (t0 < M) {
                    y0[size_t(t0) * size_t(O0) + row0] = v00;
                    y0[size_t(t0) * size_t(O0) + row8] = v10;
                }
                if (t0 + 1 < M) {
                    y0[size_t(t0 + 1) * size_t(O0) + row0] = v01;
                    y0[size_t(t0 + 1) * size_t(O0) + row8] = v11;
                }
            }
        }
    }
}


// P13L: tile/occupancy-tuned 3-stage cp.async variant of the prefill Q8 GEMM.
// Same per-output arithmetic order (8 K segments, per-segment fmaf over
// ascending b, segmented register sum, direct scatter epilogue) as
// q8_gemm_prefill_pipe_kernel. Parameterized CTA/output shape:
//   BM output rows x BN = (8/(BM/32))*TW tokens, warp tile 32 rows x TW tokens.
// Weight/B/scale stages are prefetched 2 ahead via a 3-slot shared ring.
template <DenseQuant Q, int EPI, bool QKVZ, int BM, int TW>
__global__ void __launch_bounds__(256, 2) q8_gemm_prefill_pipe2_kernel(
    const uint4* __restrict__ wpack, const uint8_t* __restrict__ whip,
    const uint32_t* __restrict__ wsc_pack, int O0, int O1,
    float* __restrict__ y0, float* __restrict__ y1, int nb, const uint2* __restrict__ bpack,
    const float* __restrict__ bscale, int M, int Mmax) {
    constexpr int RG = BM / 32;       // row groups (32 rows each)
    constexpr int TG = 8 / RG;        // token groups
    constexpr int NT = TW / 8;        // 8-token tiles per warp
    constexpr int BN = TG * TW;       // tokens per CTA
    constexpr int NTILES = BM / 16;   // 16-row weight tiles per CTA
    constexpr int kA = NTILES * 512;  // 512B slot per weight tile (Q8 layout max)
    constexpr int kB = BN * 32;       // B fragments: 32B per token per 32K block
    constexpr int kWS = NTILES * 32;  // weight scales: 8 u32 per tile
    constexpr int kBS = BN * 4;       // activation scales: 4B per token
    constexpr int kStage = kA + kB + kWS + kBS;
    constexpr int STAGES = 3;
    struct alignas(16) Smem {
        uint8_t ring[STAGES][kStage];
    };
    __shared__ Smem sh;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int rg = warp / TG;
    const int tg = warp % TG;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int tile0 = blockIdx.y;
    const int tblock = blockIdx.x;
    const int m0 = tblock * BN;
    if (m0 >= M) return;
    const int ntmax = (M + 7) >> 3;
    const int gtile_base = tile0 * NTILES;

    auto issue = [&](int b, int stage) {
        uint8_t* sp = sh.ring[stage];
        // B fragments (16B pieces)
        constexpr int nB = BN * 2;
        if constexpr (nB <= 256) {
            if (tid < nB) {
                const int l = tid >> 4;
                const int c = tid & 15;
                int ntg = tblock * (BN / 8) + l;
                if (ntg >= ntmax) ntg = ntmax - 1;
                const uint2* src =
                    bpack + ((size_t(ntg) * size_t(nb) + size_t(b)) * 32 + 2 * c);
                cp_async_cg_16(sp + kA + (l * 32 + 2 * c) * 8, src);
            }
        } else {
#pragma unroll
            for (int it = 0; it < nB / 256; ++it) {
                const int p = tid + it * 256;
                const int l = p >> 4;
                const int c = p & 15;
                int ntg = tblock * (BN / 8) + l;
                if (ntg >= ntmax) ntg = ntmax - 1;
                const uint2* src =
                    bpack + ((size_t(ntg) * size_t(nb) + size_t(b)) * 32 + 2 * c);
                cp_async_cg_16(sp + kA + (l * 32 + 2 * c) * 8, src);
            }
        }
        // A (weight) fragments
        if constexpr (Q == Q8) {
            constexpr int nAp = NTILES * 32;
            if constexpr (nAp <= 256) {
                if (tid < nAp) {
                    const int gt = tid >> 5;
                    const int lw = tid & 31;
                    const uint4* src = wpack +
                        ((size_t(gtile_base + gt) * size_t(nb) + size_t(b)) * 32 + lw);
                    cp_async_cg_16(sp + (gt * 32 + lw) * 16, src);
                }
            } else {
#pragma unroll
                for (int it = 0; it < nAp / 256; ++it) {
                    const int p = tid + it * 256;
                    const int gt = p >> 5;
                    const int lw = p & 31;
                    const uint4* src = wpack +
                        ((size_t(gtile_base + gt) * size_t(nb) + size_t(b)) * 32 + lw);
                    cp_async_cg_16(sp + (gt * 32 + lw) * 16, src);
                }
            }
        } else {
            constexpr int kHiCh = (Q == Q4) ? 0 : (Q == Q5 ? 4 : 8);
            constexpr int kCh = 16 + kHiCh;
            constexpr int nPieces = NTILES * kCh;
            if constexpr (nPieces <= 256) {
                if (tid < nPieces) {
                    const int gt = tid / kCh;
                    const int c = tid - gt * kCh;
                    uint8_t* dstbase = sp + gt * 512;
                    const size_t block = size_t(gtile_base + gt) * size_t(nb) + size_t(b);
                    if (c < 16) {
                        const uint2* wlo = reinterpret_cast<const uint2*>(wpack);
                        cp_async_cg_16(dstbase + c * 16, wlo + block * 32 + 2 * c);
                    } else {
                        const int hc = c - 16;
                        if constexpr (Q == Q5) {
                            const uint16_t* whi = reinterpret_cast<const uint16_t*>(whip);
                            cp_async_cg_16(dstbase + 256 + hc * 16,
                                           whi + block * 32 + hc * 8);
                        } else {
                            const uint32_t* whi = reinterpret_cast<const uint32_t*>(whip);
                            cp_async_cg_16(dstbase + 256 + hc * 16,
                                           whi + block * 32 + hc * 4);
                        }
                    }
                }
            } else {
#pragma unroll
                for (int it = 0; it < (nPieces + 255) / 256; ++it) {
                    const int p = tid + it * 256;
                    if (p < nPieces) {
                        const int gt = p / kCh;
                        const int c = p - gt * kCh;
                        uint8_t* dstbase = sp + gt * 512;
                        const size_t block = size_t(gtile_base + gt) * size_t(nb) + size_t(b);
                        if (c < 16) {
                            const uint2* wlo = reinterpret_cast<const uint2*>(wpack);
                            cp_async_cg_16(dstbase + c * 16, wlo + block * 32 + 2 * c);
                        } else {
                            const int hc = c - 16;
                            if constexpr (Q == Q5) {
                                const uint16_t* whi = reinterpret_cast<const uint16_t*>(whip);
                                cp_async_cg_16(dstbase + 256 + hc * 16,
                                               whi + block * 32 + hc * 8);
                            } else {
                                const uint32_t* whi = reinterpret_cast<const uint32_t*>(whip);
                                cp_async_cg_16(dstbase + 256 + hc * 16,
                                               whi + block * 32 + hc * 4);
                            }
                        }
                    }
                }
            }
        }
        // activation scales
        constexpr int nBS = BN / 4;
        if (tid < nBS) {
            uint8_t* dst = sp + kA + kB + kWS + tid * 16;
            if (m0 + tid * 4 < M) {
                const float* src = bscale + size_t(b) * size_t(Mmax) + m0 + tid * 4;
                cp_async_cg_16(dst, src);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        // weight scales
        constexpr int nWSp = NTILES * 2;
        if (tid < nWSp) {
            const int gt = tid >> 1;
            const int half = tid & 1;
            const uint32_t* src =
                wsc_pack + ((size_t(gtile_base + gt) * size_t(nb) + size_t(b)) * 8 +
                            half * 4);
            cp_async_cg_16(sp + kA + kB + (gt * 8 + half * 4) * 4, src);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    issue(0, 0);
    if (nb > 1) issue(1, 1);
    else asm volatile("cp.async.commit_group;\n" ::: "memory");
    int cur_stage = 0;
    int pf_stage = 2;
    float acc[2][NT][4];
    float sum[2][NT][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int k = 0; k < 4; ++k) sum[mt][nt][k] = 0.0f;

    for (int seg = 0; seg < 8; ++seg) {
        const int b0 = (seg * nb) / 8;
        const int b1 = ((seg + 1) * nb) / 8;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                for (int k = 0; k < 4; ++k) acc[mt][nt][k] = 0.0f;
        for (int b = b0; b < b1; ++b) {
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            __syncthreads();
            const int pf = b + 2;
            if (pf < nb) issue(pf, pf_stage);
            else asm volatile("cp.async.commit_group;\n" ::: "memory");
            if (++pf_stage == STAGES) pf_stage = 0;
            const uint8_t* sp = sh.ring[cur_stage];
            if (++cur_stage == STAGES) cur_stage = 0;
            const uint2* sB = reinterpret_cast<const uint2*>(sp + kA);
            const uint32_t* sWS = reinterpret_cast<const uint32_t*>(sp + kA + kB);
            const float* sBS = reinterpret_cast<const float*>(sp + kA + kB + kWS);
            uint2 bv[NT];
            float xs[NT][2];
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int lnt = tg * NT + nt;
                bv[nt] = sB[lnt * 32 + lane];
                const int tl = tg * TW + nt * 8 + t4 * 2;
                const float2 x = *reinterpret_cast<const float2*>(sBS + tl);
                xs[nt][0] = x.x;
                xs[nt][1] = x.y;
            }
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int gt = rg * 2 + mt;
                const uint32_t spk = sWS[gt * 8 + g];
                const float2 ws = __half22float2(*reinterpret_cast<const __half2*>(&spk));
                uint32_t a[4];
                if constexpr (Q == Q8) {
                    const uint4 rw = *reinterpret_cast<const uint4*>(sp + gt * 512 + lane * 16);
                    unpack_w_raw<Q>(rw, a);
                } else if constexpr (Q == Q4) {
                    const uint2 rw = *reinterpret_cast<const uint2*>(sp + gt * 512 + lane * 8);
                    unpack_w_raw<Q>(rw, a);
                } else {
                    typename WFragT<Q>::type rw;
                    rw.lo = *reinterpret_cast<const uint2*>(sp + gt * 512 + lane * 8);
                    if constexpr (Q == Q5) {
                        rw.hi = *reinterpret_cast<const uint16_t*>(sp + gt * 512 + 256 + lane * 2);
                    } else {
                        rw.hi = *reinterpret_cast<const uint32_t*>(sp + gt * 512 + 256 + lane * 4);
                    }
                    unpack_w_raw<Q>(rw, a);
                }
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
        }
        if (seg == 0) {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                    for (int k = 0; k < 4; ++k) sum[mt][nt][k] = acc[mt][nt][k];
        } else {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                    for (int k = 0; k < 4; ++k) sum[mt][nt][k] += acc[mt][nt][k];
        }
    }

#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int gt = tile0 * NTILES + rg * 2 + mt;
        const int row0 = gt * 16 + g;
        const int row8 = row0 + 8;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int t0 = m0 + tg * TW + nt * 8 + t4 * 2;
            float v00 = sum[mt][nt][0];
            float v01 = sum[mt][nt][1];
            float v10 = sum[mt][nt][2];
            float v11 = sum[mt][nt][3];
            if constexpr (EPI == kPrefillEpiSilu025) {
                auto silu = [](float v) {
                    const float z = v * 0.25f;
                    return __fdividef(z, 1.0f + __expf(-z));
                };
                v00 = silu(v00);
                v01 = silu(v01);
                v10 = silu(v10);
                v11 = silu(v11);
            }
            if constexpr (QKVZ) {
                if (gt < (O0 >> 4)) {
                    if (t0 < M) {
                        y0[size_t(t0) * size_t(O0) + row0] = v00;
                        y0[size_t(t0) * size_t(O0) + row8] = v10;
                    }
                    if (t0 + 1 < M) {
                        y0[size_t(t0 + 1) * size_t(O0) + row0] = v01;
                        y0[size_t(t0 + 1) * size_t(O0) + row8] = v11;
                    }
                } else {
                    const int gl = gt - (O0 >> 4);
                    const int r0l = gl * 16 + g;
                    const int r8l = r0l + 8;
                    if (t0 < M) {
                        y1[size_t(t0) * size_t(O1) + r0l] = v00;
                        y1[size_t(t0) * size_t(O1) + r8l] = v10;
                    }
                    if (t0 + 1 < M) {
                        y1[size_t(t0 + 1) * size_t(O1) + r0l] = v01;
                        y1[size_t(t0 + 1) * size_t(O1) + r8l] = v11;
                    }
                }
            } else {
                if (t0 < M) {
                    y0[size_t(t0) * size_t(O0) + row0] = v00;
                    y0[size_t(t0) * size_t(O0) + row8] = v10;
                }
                if (t0 + 1 < M) {
                    y0[size_t(t0 + 1) * size_t(O0) + row0] = v01;
                    y0[size_t(t0 + 1) * size_t(O0) + row8] = v11;
                }
            }
        }
    }
}


// P13R: paired-K-block prefill Q8 GEMM (BM=128 rows x BN=64 tokens, 256 thr,
// 8 warps = 4 row groups x 2 token groups, warp tile 32x32). Two 32-K blocks
// are staged per shared slot (2 b-steps per barrier) with a 3-slot cp.async
// ring (prefetch 2 pairs ahead). Per-output arithmetic order is identical to
// q8_gemm_prefill_pipe_kernel/pipe2_kernel (8 segments, ascending-b fmaf per
// segment, segmented register sum, scatter epilogue). MODE: 0 single matrix,
// 1 combined qkv+z split output, 2 two independent matrices sharing x (fused
// shared expert gate+up). Requires nb % 16 == 0 and O/O0/O1 multiples of 128.
// NOTE: W5A A/B measured the 64x128 retile slower on 32K prefill (dense
// components +5..19%); restored the 128x64 tile which measured faster.
template <DenseQuant Q, int EPI, int MODE>
__global__ void __launch_bounds__(256, 2) q8_gemm_prefill_pair_kernel(
    const uint4* __restrict__ wp0, const uint8_t* __restrict__ wh0,
    const uint32_t* __restrict__ ws0, int O0, float* __restrict__ y0,
    const uint4* __restrict__ wp1, const uint8_t* __restrict__ wh1,
    const uint32_t* __restrict__ ws1, int O1, float* __restrict__ y1,
    int nb, const uint2* __restrict__ bpack, const float* __restrict__ bscale,
    int M, int Mmax) {
    constexpr int BM = 128, TW = 32, RG = 4, TG = 2, NT = 4, BN = 64, NTILES = 8;
    constexpr int kA = NTILES * 512, kB = BN * 32, kWS = NTILES * 32, kBS = BN * 4;
    constexpr int kStage = kA + kB + kWS + kBS;
    constexpr int PSTAGES = 3;
    struct alignas(16) Smem {
        uint8_t ring[PSTAGES][2][kStage];
    };
    __shared__ Smem sh;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int rg = warp >> 1, tg = warp & 1;
    const int g = lane >> 2, t4 = lane & 3;
    const int tile0 = blockIdx.y, tblock = blockIdx.x;
    const int m0 = tblock * BN;
    if (m0 >= M) return;
    const int ntmax = (M + 7) >> 3;
    int tile_local = tile0;
    const uint4* wp = wp0;
    const uint8_t* wh = wh0;
    const uint32_t* ws = ws0;
    if constexpr (MODE == 2) {
        const int nt0 = O0 / BM;
        if (tile0 >= nt0) {
            tile_local = tile0 - nt0;
            wp = wp1; wh = wh1; ws = ws1;
        }
    }
    const int gtile_base = tile_local * NTILES;

    auto issue_blk = [&](int b, uint8_t* sp) {
        if (tid < BN * 2) {
            const int l = tid >> 4, c = tid & 15;
            int ntg = tblock * (BN / 8) + l;
            if (ntg >= ntmax) ntg = ntmax - 1;
            const uint2* src = bpack + ((size_t(ntg) * size_t(nb) + size_t(b)) * 32 + 2 * c);
            cp_async_cg_16(sp + kA + (l * 32 + 2 * c) * 8, src);
        }
        if constexpr (Q == Q8) {
            if (tid < NTILES * 32) {
                const int gt = tid >> 5, lw = tid & 31;
                const uint4* src = wp + ((size_t(gtile_base + gt) * size_t(nb) + size_t(b)) * 32 + lw);
                cp_async_cg_16(sp + (gt * 32 + lw) * 16, src);
            }
        } else {
            constexpr int kHiCh = (Q == Q4) ? 0 : (Q == Q5 ? 4 : 8);
            constexpr int kCh = 16 + kHiCh;
            constexpr int nPieces = NTILES * kCh;
            if (tid < nPieces) {
                const int gt = tid / kCh, c = tid - gt * kCh;
                uint8_t* dstbase = sp + gt * 512;
                const size_t block = size_t(gtile_base + gt) * size_t(nb) + size_t(b);
                if (c < 16) {
                    const uint2* wlo = reinterpret_cast<const uint2*>(wp);
                    cp_async_cg_16(dstbase + c * 16, wlo + block * 32 + 2 * c);
                } else {
                    const int hc = c - 16;
                    if constexpr (Q == Q5) {
                        const uint16_t* whi = reinterpret_cast<const uint16_t*>(wh);
                        cp_async_cg_16(dstbase + 256 + hc * 16, whi + block * 32 + hc * 8);
                    } else {
                        const uint32_t* whi = reinterpret_cast<const uint32_t*>(wh);
                        cp_async_cg_16(dstbase + 256 + hc * 16, whi + block * 32 + hc * 4);
                    }
                }
            }
        }
        if (tid < BN / 4) {
            uint8_t* dst = sp + kA + kB + kWS + tid * 16;
            if (m0 + tid * 4 < M) {
                cp_async_cg_16(dst, bscale + size_t(b) * size_t(Mmax) + m0 + tid * 4);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < NTILES * 2) {
            const int gt = tid >> 1, half = tid & 1;
            const uint32_t* src = ws + ((size_t(gtile_base + gt) * size_t(nb) + size_t(b)) * 8 + half * 4);
            cp_async_cg_16(sp + kA + kB + (gt * 8 + half * 4) * 4, src);
        }
    };
    auto issue_pair = [&](int pk, int stage) {
        issue_blk(2 * pk, sh.ring[stage][0]);
        issue_blk(2 * pk + 1, sh.ring[stage][1]);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };
    const int npairs = nb / 2;
#pragma unroll
    for (int ps = 0; ps < PSTAGES - 1; ++ps) {
        if (ps < npairs) issue_pair(ps, ps);
        else asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int curp = 0, pfp = PSTAGES - 1;
    float acc[2][NT][4], sum[2][NT][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int k = 0; k < 4; ++k) sum[mt][nt][k] = 0.f;
    const int pairs_per_seg = (nb / 8) / 2;
    int seg = 0, pin = 0;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int k = 0; k < 4; ++k) acc[mt][nt][k] = 0.f;
    for (int P = 0; P < npairs; ++P) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        const int pfi = P + PSTAGES - 1;
        if (pfi < npairs) issue_pair(pfi, pfp);
        else asm volatile("cp.async.commit_group;\n" ::: "memory");
        if (++pfp == PSTAGES) pfp = 0;
        const int st = curp;
        if (++curp == PSTAGES) curp = 0;
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const uint8_t* sp = sh.ring[st][sub];
            const uint2* sB = reinterpret_cast<const uint2*>(sp + kA);
            const uint32_t* sWS = reinterpret_cast<const uint32_t*>(sp + kA + kB);
            const float* sBS = reinterpret_cast<const float*>(sp + kA + kB + kWS);
            uint2 bv[NT];
            float xs[NT][2];
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int lnt = tg * NT + nt;
                bv[nt] = sB[lnt * 32 + lane];
                const int tl = tg * TW + nt * 8 + t4 * 2;
                const float2 x = *reinterpret_cast<const float2*>(sBS + tl);
                xs[nt][0] = x.x;
                xs[nt][1] = x.y;
            }
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int gt = rg * 2 + mt;
                const uint32_t spk = sWS[gt * 8 + g];
                const float2 wsv = __half22float2(*reinterpret_cast<const __half2*>(&spk));
                uint32_t a[4];
                if constexpr (Q == Q8) {
                    const uint4 rw = *reinterpret_cast<const uint4*>(sp + gt * 512 + lane * 16);
                    unpack_w_raw<Q>(rw, a);
                } else if constexpr (Q == Q4) {
                    const uint2 rw = *reinterpret_cast<const uint2*>(sp + gt * 512 + lane * 8);
                    unpack_w_raw<Q>(rw, a);
                } else {
                    typename WFragT<Q>::type rw;
                    rw.lo = *reinterpret_cast<const uint2*>(sp + gt * 512 + lane * 8);
                    if constexpr (Q == Q5) {
                        rw.hi = *reinterpret_cast<const uint16_t*>(sp + gt * 512 + 256 + lane * 2);
                    } else {
                        rw.hi = *reinterpret_cast<const uint32_t*>(sp + gt * 512 + 256 + lane * 4);
                    }
                    unpack_w_raw<Q>(rw, a);
                }
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    int32_t c[4] = {0, 0, 0, 0};
                    q4cuda::mma_m16n8k32_s8(c, a, bv[nt].x, bv[nt].y, c);
                    acc[mt][nt][0] = fmaf(float(c[0]), wsv.x * xs[nt][0], acc[mt][nt][0]);
                    acc[mt][nt][1] = fmaf(float(c[1]), wsv.x * xs[nt][1], acc[mt][nt][1]);
                    acc[mt][nt][2] = fmaf(float(c[2]), wsv.y * xs[nt][0], acc[mt][nt][2]);
                    acc[mt][nt][3] = fmaf(float(c[3]), wsv.y * xs[nt][1], acc[mt][nt][3]);
                }
            }
        }
        if (++pin == pairs_per_seg) {
            pin = 0;
            if (seg == 0) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                        for (int k = 0; k < 4; ++k) sum[mt][nt][k] = acc[mt][nt][k];
            } else {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                        for (int k = 0; k < 4; ++k) sum[mt][nt][k] += acc[mt][nt][k];
            }
            ++seg;
            if (seg < 8) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                        for (int k = 0; k < 4; ++k) acc[mt][nt][k] = 0.f;
            }
        }
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int gt = tile_local * NTILES + rg * 2 + mt;
        const int row0 = gt * 16 + g;
        const int row8 = row0 + 8;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int t0 = m0 + tg * TW + nt * 8 + t4 * 2;
            float v00 = sum[mt][nt][0];
            float v01 = sum[mt][nt][1];
            float v10 = sum[mt][nt][2];
            float v11 = sum[mt][nt][3];
            if constexpr (EPI == kPrefillEpiSilu025) {
                auto silu = [](float v) {
                    const float z = v * 0.25f;
                    return __fdividef(z, 1.0f + __expf(-z));
                };
                v00 = silu(v00); v01 = silu(v01); v10 = silu(v10); v11 = silu(v11);
            }
            if constexpr (MODE == 1) {
                if (gt < (O0 >> 4)) {
                    if (t0 < M) {
                        y0[size_t(t0) * size_t(O0) + row0] = v00;
                        y0[size_t(t0) * size_t(O0) + row8] = v10;
                    }
                    if (t0 + 1 < M) {
                        y0[size_t(t0 + 1) * size_t(O0) + row0] = v01;
                        y0[size_t(t0 + 1) * size_t(O0) + row8] = v11;
                    }
                } else {
                    const int gl = gt - (O0 >> 4);
                    const int r0l = gl * 16 + g;
                    const int r8l = r0l + 8;
                    if (t0 < M) {
                        y1[size_t(t0) * size_t(O1) + r0l] = v00;
                        y1[size_t(t0) * size_t(O1) + r8l] = v10;
                    }
                    if (t0 + 1 < M) {
                        y1[size_t(t0 + 1) * size_t(O1) + r0l] = v01;
                        y1[size_t(t0 + 1) * size_t(O1) + r8l] = v11;
                    }
                }
            } else if constexpr (MODE == 2) {
                float* yo = (tile0 >= O0 / BM) ? y1 : y0;
                const size_t os = (tile0 >= O0 / BM) ? size_t(O1) : size_t(O0);
                if (t0 < M) {
                    yo[size_t(t0) * os + row0] = v00;
                    yo[size_t(t0) * os + row8] = v10;
                }
                if (t0 + 1 < M) {
                    yo[size_t(t0 + 1) * os + row0] = v01;
                    yo[size_t(t0 + 1) * os + row8] = v11;
                }
            } else {
                if (t0 < M) {
                    y0[size_t(t0) * size_t(O0) + row0] = v00;
                    y0[size_t(t0) * size_t(O0) + row8] = v10;
                }
                if (t0 + 1 < M) {
                    y0[size_t(t0 + 1) * size_t(O0) + row0] = v01;
                    y0[size_t(t0 + 1) * size_t(O0) + row8] = v11;
                }
            }
        }
    }
}

// P5C-2B tiled large-M packed Q8/Q4/Q5/Q6 GEMM.
// CTA tile: BM=64 output rows x BN=128 tokens, 8 warps = 2 row-groups (32 rows
// each) x 4 token-groups (32 tokens each). Each warp owns a 32x32 output tile
// (2 m-tiles of 16 x 4 n-tiles of 8) and streams the full K in 8 deterministic
// segments (seg = 0..7, b-range [seg*nb/8, (seg+1)*nb/8)) accumulating each
// segment sequentially in ascending b, then adding the 8 segment partials in
// order 0..7 into a shared per-CTA output tile. This reproduces the exact
// float accumulation order of the previous 8-warp split-K kernel (bit-exact
// per output), while reading each packed weight tile once per 128 tokens and
// each packed activation tile once per 64 output rows (4-8x less L2 traffic).
// SPLIT8: grid.z = 8 segment CTAs write fp32 partials for deterministic
// reduction (used only for small O<=512 GEMMs so the grid fills the GPU).
template <DenseQuant Q, int EPI, bool QKVZ, bool SPLIT8, bool CACHEW = false>
__global__ void __launch_bounds__(256, 2) q8_gemm_prefill_kernel(
    const uint4* __restrict__ wpack, const uint8_t* __restrict__ whip,
    const uint32_t* __restrict__ wsc_pack, int O0, int O1, float* __restrict__ y0,
    float* __restrict__ y1, int I, int nb, const uint2* __restrict__ bpack,
    const float* __restrict__ bscale, float* __restrict__ part, int M, int Mmax) {
    constexpr int BM = 64;
    constexpr int BN = 128;
    constexpr int NT = 4;  // n-tiles per warp (4 x 8 = 32 tokens)
    __shared__ float s_tot[BN][BM];  // 32 KiB epilogue / segment-accum tile
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int rg = warp >> 2;  // 0..1 -> rows rg*32 .. +31
    const int tg = warp & 3;   // 0..3 -> tokens tg*32 .. +31
    const int g = lane >> 2;   // 0..7
    const int t4 = lane & 3;   // 0..3
    // P12B: L2-aware CTA swizzle. grid.x = token block (fast-varying),
    // grid.y = output tile; consecutive CTAs reuse each quantized weight tile
    // across the M token blocks while it is hot in the 4 MiB L2.
    const int tile0 = blockIdx.y;
    const int tblock = blockIdx.x;
    const int m0 = tblock * BN;
    if (m0 >= M) return;
    const int ntmax = (M + 7) >> 3;
    int bp_base[NT];
    int bs_tok[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int ntg_true = tblock * 16 + tg * 4 + nt;
        const int ntg = (ntg_true < ntmax) ? ntg_true : (ntmax - 1);
        bp_base[nt] = int(size_t(ntg) * size_t(nb) * 32 + size_t(lane));
        bs_tok[nt] = ntg * 8 + t4 * 2;
    }
    const int gtile_base = tile0 * 4 + rg * 2;
    int gtil[2];
    gtil[0] = gtile_base;
    gtil[1] = gtile_base + 1;

    auto accum_segment = [&](int b0, int b1, float acc[2][NT][4]) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                for (int k = 0; k < 4; ++k) acc[mt][nt][k] = 0.0f;
        if (b0 >= b1) return;
        typename WFragT<Q>::type rawA[2];
        uint32_t sA[2];
        uint2 bv[NT];
        float xs[NT][2];
        auto ld_a = [&](int b, typename WFragT<Q>::type ra[2], uint32_t sa[2]) {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const size_t tbase = size_t(gtil[mt]) * size_t(nb);
                ra[mt] = load_w_raw<Q, !CACHEW>(wpack, whip,
                                               (tbase + size_t(b)) * 32 + lane);
                sa[mt] = wsc_pack[(tbase + size_t(b)) * 8 + g];
            }
        };
        auto ld_b = [&](int b, uint2 bvv[NT], float xss[NT][2]) {
            const float* bs = bscale + size_t(b) * size_t(Mmax);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                bvv[nt] = bpack[bp_base[nt] + size_t(b) * 32];
                xss[nt][0] = bs[bs_tok[nt]];
                xss[nt][1] = bs[bs_tok[nt] + 1];
            }
        };
        ld_a(b0, rawA, sA);
        ld_b(b0, bv, xs);
        for (int b = b0; b < b1; ++b) {
            typename WFragT<Q>::type nA[2];
            uint32_t nsA[2];
            uint2 nbv[NT];
            float nxs[NT][2];
            if (b + 1 < b1) {
                ld_a(b + 1, nA, nsA);
                ld_b(b + 1, nbv, nxs);
            }
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const float2 ws = __half22float2(
                    *reinterpret_cast<const __half2*>(&sA[mt]));
                uint32_t a[4];
                unpack_w_raw<Q>(rawA[mt], a);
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
                for (int mt = 0; mt < 2; ++mt) { rawA[mt] = nA[mt]; sA[mt] = nsA[mt]; }
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    bv[nt] = nbv[nt];
                    xs[nt][0] = nxs[nt][0];
                    xs[nt][1] = nxs[nt][1];
                }
            }
        }
    };

    float acc[2][NT][4];
    if constexpr (SPLIT8) {
        const int seg = blockIdx.z;
        const int b0 = (seg * nb) / 8;
        const int b1 = ((seg + 1) * nb) / 8;
        accum_segment(b0, b1, acc);
        const int O = O0;
        const size_t seg_off = size_t(seg) * size_t(M) * size_t(O);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int row = gtil[mt] * 16 + g;
            const int r8 = row + 8;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int t0 = m0 + tg * 32 + nt * 8 + t4 * 2;
                if (t0 < M) {
                    part[seg_off + size_t(t0) * O + row] = acc[mt][nt][0];
                    part[seg_off + size_t(t0) * O + r8] = acc[mt][nt][2];
                }
                if (t0 + 1 < M) {
                    part[seg_off + size_t(t0 + 1) * O + row] = acc[mt][nt][1];
                    part[seg_off + size_t(t0 + 1) * O + r8] = acc[mt][nt][3];
                }
            }
        }
        return;
    }
#pragma unroll 1
    for (int seg = 0; seg < 8; ++seg) {
        const int b0 = (seg * nb) / 8;
        const int b1 = ((seg + 1) * nb) / 8;
        accum_segment(b0, b1, acc);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int r0 = rg * 32 + mt * 16 + g;
            const int r8 = r0 + 8;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int tl = tg * 32 + nt * 8 + t4 * 2;
                if (seg == 0) {
                    s_tot[tl][r0] = acc[mt][nt][0];
                    s_tot[tl + 1][r0] = acc[mt][nt][1];
                    s_tot[tl][r8] = acc[mt][nt][2];
                    s_tot[tl + 1][r8] = acc[mt][nt][3];
                } else {
                    s_tot[tl][r0] += acc[mt][nt][0];
                    s_tot[tl + 1][r0] += acc[mt][nt][1];
                    s_tot[tl][r8] += acc[mt][nt][2];
                    s_tot[tl + 1][r8] += acc[mt][nt][3];
                }
            }
        }
    }
    __syncthreads();
    // Coalesced epilogue write: 64 contiguous output rows per token.
#pragma unroll
    for (int it = 0; it < (BN * BM) / 256; ++it) {
        const int idx = tid + it * 256;
        const int nloc = idx >> 6;
        const int r = idx & 63;
        const int tok = m0 + nloc;
        if (tok >= M) continue;
        const int sub = r >> 4;
        const int rl = r & 15;
        const int gt = tile0 * 4 + sub;
        float v = s_tot[nloc][r];
        if constexpr (EPI == kPrefillEpiSilu025) {
            const float z = v * 0.25f;
            v = __fdividef(z, 1.0f + __expf(-z));
        }
        if constexpr (QKVZ) {
            if (gt < (O0 >> 4)) {
                y0[size_t(tok) * size_t(O0) + size_t(gt * 16 + rl)] = v;
            } else {
                const int gl = gt - (O0 >> 4);
                y1[size_t(tok) * size_t(O1) + size_t(gl * 16 + rl)] = v;
            }
        } else {
            y0[size_t(tok) * size_t(O0) + size_t(gt * 16 + rl)] = v;
        }
    }
}

template <int EPI>
__global__ void __launch_bounds__(256) q8_gemm_prefill_reduce_kernel(
    const float* __restrict__ part, int M, int O, float* __restrict__ y) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(M) * size_t(O);
    if (idx >= total) return;
    const size_t seg_stride = total;
    float v = 0.0f;
#pragma unroll
    for (int s = 0; s < 8; ++s) v += part[size_t(s) * seg_stride + idx];
    if constexpr (EPI == kPrefillEpiSilu025) {
        const float z = v * 0.25f;
        v = __fdividef(z, 1.0f + __expf(-z));
    }
    y[idx] = v;
}

template <DenseQuant Q, int EPI, bool CACHEW>
void launch_prefill_gemm_q_one(const Q8MatrixGpu& W, int M, const PrefillDenseScratch& sc,
                               float* y, cudaStream_t stream) {
    const int nb = W.I / 32;
    const uint4* wpack = reinterpret_cast<const uint4*>(W.w);
    const uint32_t* wsc = reinterpret_cast<const uint32_t*>(W.scale);
    const int gx = W.O / 64;
    const int gy = (M + 127) / 128;
    const bool split = (W.O <= 512) && (gx * gy <= 8) && (sc.part != nullptr);
    if (split) {
        dim3 grid(gy, gx, 8);
        q8_gemm_prefill_kernel<Q, EPI, false, true, CACHEW>
            <<<grid, 256, 0, stream>>>(wpack, W.hi, wsc, W.O, 0, y, nullptr, W.I, nb,
                                       sc.bpack, sc.bscale, sc.part, M, sc.max_M);
        const size_t total = size_t(M) * size_t(W.O);
        q8_gemm_prefill_reduce_kernel<EPI>
            <<<int((total + 255) / 256), 256, 0, stream>>>(sc.part, M, W.O, y);
    } else if ((W.O % 128 == 0) && W.O >= 1024 && (nb % 16 == 0)) {
        // P13R: paired-K-block 128x64 tile (3-stage pair ring)
        dim3 grid((M + 63) / 64, W.O / 128);
        q8_gemm_prefill_pair_kernel<Q, EPI, 0><<<grid, 256, 0, stream>>>(
            wpack, W.hi, wsc, W.O, y, nullptr, nullptr, nullptr, 0, nullptr,
            nb, sc.bpack, sc.bscale, M, sc.max_M);
    } else {
        dim3 grid(gy, gx);
        q8_gemm_prefill_pipe_kernel<Q, EPI, false><<<grid, 256, 0, stream>>>(
            wpack, W.hi, wsc, W.O, 0, y, nullptr, nb, sc.bpack, sc.bscale, M, sc.max_M);
    }
}

template <DenseQuant Q>
void launch_prefill_gemm_q(const Q8MatrixGpu& W, int M, const PrefillDenseScratch& sc,
                           float* y, int epi, cudaStream_t stream) {
    const bool cachew = W.I <= 2048;  // weight tile working set fits the 4 MiB L2
    if (epi == kPrefillEpiSilu025) {
        if (cachew) {
            switch (W.quant) {
                case Q4: launch_prefill_gemm_q_one<Q4, kPrefillEpiSilu025, true>(W, M, sc, y, stream); break;
                case Q5: launch_prefill_gemm_q_one<Q5, kPrefillEpiSilu025, true>(W, M, sc, y, stream); break;
                case Q6: launch_prefill_gemm_q_one<Q6, kPrefillEpiSilu025, true>(W, M, sc, y, stream); break;
                default: launch_prefill_gemm_q_one<Q8, kPrefillEpiSilu025, true>(W, M, sc, y, stream); break;
            }
        } else {
            switch (W.quant) {
                case Q4: launch_prefill_gemm_q_one<Q4, kPrefillEpiSilu025, false>(W, M, sc, y, stream); break;
                case Q5: launch_prefill_gemm_q_one<Q5, kPrefillEpiSilu025, false>(W, M, sc, y, stream); break;
                case Q6: launch_prefill_gemm_q_one<Q6, kPrefillEpiSilu025, false>(W, M, sc, y, stream); break;
                default: launch_prefill_gemm_q_one<Q8, kPrefillEpiSilu025, false>(W, M, sc, y, stream); break;
            }
        }
    } else {
        if (cachew) {
            switch (W.quant) {
                case Q4: launch_prefill_gemm_q_one<Q4, kPrefillEpiNone, true>(W, M, sc, y, stream); break;
                case Q5: launch_prefill_gemm_q_one<Q5, kPrefillEpiNone, true>(W, M, sc, y, stream); break;
                case Q6: launch_prefill_gemm_q_one<Q6, kPrefillEpiNone, true>(W, M, sc, y, stream); break;
                default: launch_prefill_gemm_q_one<Q8, kPrefillEpiNone, true>(W, M, sc, y, stream); break;
            }
        } else {
            switch (W.quant) {
                case Q4: launch_prefill_gemm_q_one<Q4, kPrefillEpiNone, false>(W, M, sc, y, stream); break;
                case Q5: launch_prefill_gemm_q_one<Q5, kPrefillEpiNone, false>(W, M, sc, y, stream); break;
                case Q6: launch_prefill_gemm_q_one<Q6, kPrefillEpiNone, false>(W, M, sc, y, stream); break;
                default: launch_prefill_gemm_q_one<Q8, kPrefillEpiNone, false>(W, M, sc, y, stream); break;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// P5C-2B tiled F16 Tensor-Core linear(s): mma.sync.m16n8k16.f32.f16.
// CTA tile BM=64 output rows x BN=32 tokens; 8 warps = 4 m-tiles (16 rows) x 2
// token groups (16 tokens = 2 n-tiles). The W tile [64 rows][BK=64 halves] is
// streamed by a 3-stage cp.async ring into XOR-swizzled smem (bank-conflict
// free both for 16B writes and 4B fragment reads) and each staged weight is
// reused by all 8 warps / all 32 tokens. x (f32 [M][I]) is loaded directly by
// each warp as float2 -> half2 B fragments (no shared staging). Output tile is
// transposed through padded smem for coalesced 64-wide token-row writes.
// Supports an optional second matrix W1 in the same launch (GDN in_b + in_a).
// ---------------------------------------------------------------------------
constexpr int kF16PfBM = 64;
constexpr int kF16PfBN = 32;
constexpr int kF16PfBK = 64;
constexpr int kF16PfStages = 3;

__global__ void __launch_bounds__(256, 2) f16_gemm_prefill_kernel(
    const uint16_t* __restrict__ W0, int O0, float* __restrict__ y0, int ys0,
    const uint16_t* __restrict__ W1, int O1, float* __restrict__ y1, int ys1,
    const float* __restrict__ x, int M, int I) {
    __shared__ __align__(16) uint32_t sw[kF16PfStages][kF16PfBM * 32];
    __shared__ float sout[kF16PfBN][68];
    const int Ot = O0 + (W1 ? O1 : 0);
    const int tile = blockIdx.x;
    const int m0 = blockIdx.y * kF16PfBN;
    if (m0 >= M) return;
    const int o0 = tile * kF16PfBM;
    if (o0 >= Ot) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int wr = tid >> 2;         // 0..63 W tile row
    const int wc = (tid & 3) * 2;    // 0,2,4,6 (two 16B chunks per thread)
    const int orow = o0 + wr;
    const uint16_t* wrow = nullptr;
    if (orow < Ot) {
        if (orow < O0) wrow = W0 + size_t(orow) * size_t(I);
        else wrow = W1 + size_t(orow - O0) * size_t(I);
    }
    const int nbk = I / kF16PfBK;
    auto issue = [&](int stage, int kb) {
        uint32_t* base = sw[stage] + wr * 32;
        const int ph = wr & 7;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int ch = wc + c;
            uint32_t* dst = base + 4 * (ch ^ ph);
            if (wrow) {
                const void* src = reinterpret_cast<const void*>(
                    wrow + size_t(kb) * kF16PfBK + ch * 8);
                const unsigned sdst = static_cast<unsigned>(__cvta_generic_to_shared(dst));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                             :: "r"(sdst), "l"(src) : "memory");
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
#pragma unroll
    for (int s = 0; s < kF16PfStages - 1; ++s) {
        if (s < nbk) issue(s, s);
        cp_async_commit();
    }
    const int mg = warp >> 1;   // 0..3 m-tile (16 rows)
    const int ng = warp & 1;    // 0..1 token group (16 tokens)
    const int rbase = mg * 16;
    const int tokbase = m0 + ng * 16;
    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    for (int kb = 0; kb < nbk; ++kb) {
        const int cur = kb % kF16PfStages;
        const int pf = kb + kF16PfStages - 1;
        if (pf < nbk) issue(pf % kF16PfStages, pf);
        cp_async_commit();
        cp_async_wait<kF16PfStages - 1>();
        __syncthreads();
        const uint32_t* swc = sw[cur];
        const float* xb = x + size_t(kb) * kF16PfBK;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int r0 = rbase + g;
            const int c0 = (2 * s) ^ g;
            const int c1 = (2 * s + 1) ^ g;
            uint32_t a[4];
            a[0] = swc[r0 * 32 + 4 * c0 + t4];
            a[1] = swc[(r0 + 8) * 32 + 4 * c0 + t4];
            a[2] = swc[r0 * 32 + 4 * c1 + t4];
            a[3] = swc[(r0 + 8) * 32 + 4 * c1 + t4];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int tok = tokbase + nt * 8 + g;
                uint32_t b0 = 0u, b1 = 0u, l0 = 0u, l1 = 0u;
                if (tok < M) {
                    const float* xr = xb + size_t(tok) * size_t(I) + s * 16 + 2 * t4;
                    const float2 f0 = *reinterpret_cast<const float2*>(xr);
                    const float2 f1 = *reinterpret_cast<const float2*>(xr + 8);
                    const __half2 h0 = __floats2half2_rn(f0.x, f0.y);
                    const __half2 h1 = __floats2half2_rn(f1.x, f1.y);
                    const float2 hf0 = __half22float2(h0);
                    const float2 hf1 = __half22float2(h1);
                    const __half2 r0 = __floats2half2_rn(f0.x - hf0.x, f0.y - hf0.y);
                    const __half2 r1 = __floats2half2_rn(f1.x - hf1.x, f1.y - hf1.y);
                    b0 = *reinterpret_cast<const uint32_t*>(&h0);
                    b1 = *reinterpret_cast<const uint32_t*>(&h1);
                    l0 = *reinterpret_cast<const uint32_t*>(&r0);
                    l1 = *reinterpret_cast<const uint32_t*>(&r1);
                }
                // Two-term (hi+lo) f16 split of the f32 activation emulates
                // FP32 input precision (~2^-22 rel) while keeping F16 MMA
                // (used for index_qk; router/in_ab use exact FP32-order kernels).
                q4cuda::mma_m16n8k16_f32(acc[nt], a, b0, b1, acc[nt]);
                q4cuda::mma_m16n8k16_f32(acc[nt], a, l0, l1, acc[nt]);
            }
        }
        __syncthreads();
    }
    // Transpose warp results into sout[tl][rl]; padded 68-stride is
    // conflict-free for both the 2-float stores and the coalesced reads.
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int tl = ng * 16 + nt * 8 + t4 * 2;
        const int rl = rbase + g;
        sout[tl][rl] = acc[nt][0];
        sout[tl + 1][rl] = acc[nt][1];
        sout[tl][rl + 8] = acc[nt][2];
        sout[tl + 1][rl + 8] = acc[nt][3];
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < (kF16PfBN * kF16PfBM) / 256; ++it) {
        const int idx = tid + it * 256;
        const int tl = idx >> 6;
        const int rl = idx & 63;
        const int tok = m0 + tl;
        if (tok >= M) continue;
        const int gr = o0 + rl;
        if (gr >= Ot) continue;
        const float v = sout[tl][rl];
        if (gr < O0) y0[size_t(tok) * size_t(ys0) + size_t(gr)] = v;
        else y1[size_t(tok) * size_t(ys1) + size_t(gr - O0)] = v;
    }
}

__global__ void prefill_gate_scale_kernel(const float* __restrict__ gate_vals,
                                          int gate_stride, float* __restrict__ inout, int M,
                                          int O) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(M) * size_t(O);
    if (idx >= total) return;
    const int t = int(idx / size_t(O));
    const float gamma = 1.0f / (1.0f + expf(-gate_vals[size_t(t) * size_t(gate_stride)]));
    inout[idx] *= gamma;
}

// P5C-2B PPL-fix: router prefill with arithmetic order bit-identical to the
// T=16 decode f16_router_linear_kernel<16> (4 K-splits of 512 over 8 chunks,
// 2-row/pair warp layout, same fmaf order and split-sum order).
//
// Phase 8D: reworked for speed while preserving that exact bit order. Each
// warp owns one K split (2 chunks of 256) and reduces its 32 lanes with the
// exact 16/8/4/2/1 xor tree, handles 4 output rows x 8 tokens. W5A: 128-thread
// CTA = 4 row-tiles x 1 token group (block covers 16 rows x 8 tokens); A/B
// measured 0.1787 vs 0.1874 ms/call (M=512) at bit-identical outputs.
// Per-(row,token) accumulate sequence is unchanged: chunk 0 (8 ascending fmaf),
// chunk 1 (8 ascending fmaf), xor tree, then splits 0..3 summed in order.
__global__ void __launch_bounds__(128, 4) router_prefill_exact_kernel(
    const uint16_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
    int M) {
    constexpr int O = 257;
    constexpr int I = Qwen4Config::kHidden;  // 2048
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int rowtile = warp;
    const int rows_base = int(blockIdx.x) * 16 + rowtile * 4;
    const int tokbase = int(blockIdx.y) * 8;
    __shared__ float sp[4][4][8][4];  // [warp][ks][token 0..7][row 0..3]
    float acc[4][8];
    auto do_chunk = [&](int ch) {
        const int off = ch * 256 + lane * 8;
        float wf[4][8];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = rows_base + r;
            const uint4 wv = (row < O)
                ? __ldg(reinterpret_cast<const uint4*>(w + size_t(row) * size_t(I) + off))
                : make_uint4(0u, 0u, 0u, 0u);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&wv.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&wv.y));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&wv.z));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&wv.w));
            wf[r][0] = f0.x; wf[r][1] = f0.y; wf[r][2] = f1.x; wf[r][3] = f1.y;
            wf[r][4] = f2.x; wf[r][5] = f2.y; wf[r][6] = f3.x; wf[r][7] = f3.y;
        }
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int tok = tokbase + t;
            float4 x0 = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 x1 = x0;
            if (tok < M) {
                const float* xp = x + size_t(tok) * size_t(I) + off;
                x0 = __ldg(reinterpret_cast<const float4*>(xp));
                x1 = __ldg(reinterpret_cast<const float4*>(xp + 4));
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                float v = acc[r][t];
                v = fmaf(wf[r][0], x0.x, v);
                v = fmaf(wf[r][1], x0.y, v);
                v = fmaf(wf[r][2], x0.z, v);
                v = fmaf(wf[r][3], x0.w, v);
                v = fmaf(wf[r][4], x1.x, v);
                v = fmaf(wf[r][5], x1.y, v);
                v = fmaf(wf[r][6], x1.z, v);
                v = fmaf(wf[r][7], x1.w, v);
                acc[r][t] = v;
            }
        }
    };
    for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int t = 0; t < 8; ++t) acc[r][t] = 0.f;
        do_chunk(ks * 2 + 0);
        do_chunk(ks * 2 + 1);
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                float v = acc[r][t];
                v += __shfl_xor_sync(0xffffffffu, v, 16);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                if (lane == 0) sp[warp][ks][t][r] = v;
            }
    }
    __syncwarp();
    {
        const int r = lane & 3;
        const int t = lane >> 2;
        const int gr = rows_base + r;
        const int gt = tokbase + t;
        if (gr < O && gt < M) {
            float v = sp[warp][0][t][r];
            v += sp[warp][1][t][r];
            v += sp[warp][2][t][r];
            v += sp[warp][3][t][r];
            y[size_t(gt) * size_t(O) + size_t(gr)] = v;
        }
    }
}

}  // namespace

bool prefill_dense_scratch_init(PrefillDenseScratch& s, int max_M, int max_I,
                                cudaStream_t stream, std::string& err) {
    (void)stream;
    try {
        s = PrefillDenseScratch{};
        if (max_M < 1 || (max_M & 7) != 0)
            throw std::runtime_error("prefill_dense_scratch_init: max_M must be positive mult of 8");
        if (max_I < 32 || (max_I & 31) != 0)
            throw std::runtime_error("prefill_dense_scratch_init: max_I must be mult of 32");
        const int ntm = max_M / 8;
        const int nbm = max_I / 32;
        // P5J: split-K partials are only launched when (W.O<=512) &&
        // (O/64)*ceil(M/128) <= 8, so the needed segment width is bounded by
        // maxO = min(512, floor(8/gy)*64): O*M <= 128*512 for any M. Keep the
        // allocation at 2 MiB for M>=128 instead of scaling to 8 MiB at M=512.
        const int gy = (max_M + 127) / 128;
        const int maxO = std::min(512, (8 / std::max(1, gy)) * 64);
        size_t part_floats = size_t(8) * size_t(max_M) * size_t(std::max(64, maxO));
        part_floats = std::max(part_floats, size_t(8) * 512 * 128);
        if (maxO < 64) throw std::runtime_error("prefill_dense_scratch_init: M too large");
        Q4_PF_TRY(cudaMalloc(&s.bpack, size_t(ntm) * size_t(nbm) * 32 * sizeof(uint2)));
        Q4_PF_TRY(cudaMalloc(&s.bscale, size_t(nbm) * size_t(max_M) * sizeof(float)));
        Q4_PF_TRY(cudaMalloc(&s.part, part_floats * sizeof(float)));
        Q4_PF_TRY(cudaMemset(s.bpack, 0, size_t(ntm) * size_t(nbm) * 32 * sizeof(uint2)));
        Q4_PF_TRY(cudaMemset(s.bscale, 0, size_t(nbm) * size_t(max_M) * sizeof(float)));
        Q4_PF_TRY(cudaMemset(s.part, 0, part_floats * sizeof(float)));
        s.max_M = max_M;
        s.max_I = max_I;
        s.initialized = true;
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        prefill_dense_scratch_free(s);
        return false;
    }
}

void prefill_dense_scratch_free(PrefillDenseScratch& s) {
    if (s.bpack) cudaFree(s.bpack);
    if (s.bscale) cudaFree(s.bscale);
    if (s.part) cudaFree(s.part);
    s = PrefillDenseScratch{};
}

void q8_quantize_prefill_launch(const float* x, int M, int I, const PrefillDenseScratch& sc,
                                cudaStream_t stream) {
    const int nb = I >> 5;
    const int nt = (M + 7) >> 3;
    const dim3 grid(nb, nt);
    q8_quantize_prefill_kernel<<<grid, 32, 0, stream>>>(x, M, I, nb, sc.max_M, sc.bpack,
                                                        sc.bscale);
}

void q8_gemm_prefill_launch(const Q8MatrixGpu& W, int M, const PrefillDenseScratch& sc,
                            float* y, int epi, cudaStream_t stream) {
    switch (W.quant) {
        case Q4: launch_prefill_gemm_q<Q4>(W, M, sc, y, epi, stream); break;
        case Q5: launch_prefill_gemm_q<Q5>(W, M, sc, y, epi, stream); break;
        case Q6: launch_prefill_gemm_q<Q6>(W, M, sc, y, epi, stream); break;
        default: launch_prefill_gemm_q<Q8>(W, M, sc, y, epi, stream); break;
    }
}

void q8_gemm_prefill_qkvz_launch(const Q8MatrixGpu& W, int O0, int O1, float* y0,
                                 float* y1, int M, const PrefillDenseScratch& sc,
                                 cudaStream_t stream) {
    const int nb = W.I / 32;
    const uint4* wpack = reinterpret_cast<const uint4*>(W.w);
    const uint32_t* wsc = reinterpret_cast<const uint32_t*>(W.scale);
    const bool big = (W.quant == Q4) && ((O0 + O1) % 128 == 0) && (O0 % 128 == 0) &&
                     (nb % 16 == 0);
    const dim3 grid((M + 127) / 128, (O0 + O1) / 64);
    const dim3 grid2((M + 63) / 64, (O0 + O1) / 128);
#define Q4_PFQ_CASE(QB)                                                                    \
    q8_gemm_prefill_pipe_kernel<QB, kPrefillEpiNone, true><<<grid, 256, 0, stream>>>(      \
        wpack, W.hi, wsc, O0, O1, y0, y1, nb, sc.bpack, sc.bscale, M, sc.max_M)
#define Q4_PFQ_CASE2(QB)                                                                   \
    q8_gemm_prefill_pair_kernel<QB, kPrefillEpiNone, 1><<<grid2, 256, 0, stream>>>(        \
        wpack, W.hi, wsc, O0, y0, nullptr, nullptr, nullptr, O1, y1, nb, sc.bpack,         \
        sc.bscale, M, sc.max_M)
    if (big) {
        Q4_PFQ_CASE2(Q4);
    } else {
        switch (W.quant) {
            case Q4: Q4_PFQ_CASE(Q4); break;
            case Q5: Q4_PFQ_CASE(Q5); break;
            case Q6: Q4_PFQ_CASE(Q6); break;
            default: Q4_PFQ_CASE(Q8); break;
        }
    }
#undef Q4_PFQ_CASE
#undef Q4_PFQ_CASE2
}

void f16_linear_pair_prefill_launch(const uint16_t* W0, int O0, int I, float* y0, int ys0,
                                    const uint16_t* W1, int O1, float* y1, int ys1,
                                    const float* x, int M, cudaStream_t stream) {
    const int Ot = O0 + (W1 ? O1 : 0);
    if (Ot <= 0 || M <= 0) return;
    const dim3 grid((Ot + kF16PfBM - 1) / kF16PfBM, (M + kF16PfBN - 1) / kF16PfBN);
    f16_gemm_prefill_kernel<<<grid, 256, 0, stream>>>(
        W0, O0, y0, ys0, W1, W1 ? O1 : 0, W1 ? y1 : nullptr, ys1, x, M, I);
}

void f16_linear_prefill_launch(const uint16_t* W_f16, int O, int I, const float* x, int M,
                               int out_stride, float* y, cudaStream_t stream) {
    f16_linear_pair_prefill_launch(W_f16, O, I, y, out_stride, nullptr, 0, nullptr, 0, x, M,
                                   stream);
}

__global__ void router_prefill_extract_gate_kernel(const float* __restrict__ gate_out,
                                                   int stride, float* __restrict__ gate_scalars,
                                                   int M) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < M) gate_scalars[t] = gate_out[size_t(t) * size_t(stride) + 256];
}

void router_prefill_launch(const uint16_t* router_gate_f16, const float* x, int M,
                           RouterSharedScratch& s, const int16_t* hot_slot_map,
                           const int16_t* cold_slot_map, cudaStream_t stream,
                           int16_t* route_ids_out, float* gate_scalars_out) {
    // Wave 6A B2: hi/lo FP16 Tensor-Core router (reuses the tiled f16
    // prefill GEMM: BM=64 rows x BN=32 tokens, hi+lo x split, 2-term MMA).
    // relL2 ~5e-6 vs FP32 reference; PPL-gated (Q3_K <= 2.9112, EXL3 <= 2.9196).
    // Q4_ROUTER_TC=0 restores the exact FP32-order kernel for A/B / fallback.
    static const bool use_tc = []() {
        const char* e = std::getenv("Q4_ROUTER_TC");
        return !(e && e[0] == '0');
    }();
    subprof_begin("p.rt.linear", stream);
    if (M > 0) {
        if (use_tc) {
            f16_linear_prefill_launch(router_gate_f16, 257, Qwen4Config::kHidden, x, M, 257,
                                      s.router_gate_out, stream);
        } else {
            const dim3 rgrid((257 + 15) / 16, (M + 7) / 8);
            router_prefill_exact_kernel<<<rgrid, 128, 0, stream>>>(
                router_gate_f16, x, s.router_gate_out, M);
        }
    }
    subprof_end("p.rt.linear", stream);
    subprof_begin("p.rt.topk", stream);
    router_topk_warp_kernel<<<M, 32, 0, stream>>>(
        s.router_gate_out, M, 257, hot_slot_map, cold_slot_map, s.top_ids, s.top_weights,
        s.route_hot_slot, s.route_cold_slot, route_ids_out);
    if (gate_scalars_out) {
        const int blocks = (M + 127) / 128;
        router_prefill_extract_gate_kernel<<<blocks, 128, 0, stream>>>(
            s.router_gate_out, 257, gate_scalars_out, M);
    }
    subprof_end("p.rt.topk", stream);
}

void shared_expert_prefill_launch(const SharedGpu& w, const float* x,
                                  RouterSharedScratch& s, PrefillDenseScratch& dense,
                                  int M, cudaStream_t stream,
                                  const float* gate_vals, int gate_stride) {
    constexpr int kI = Qwen4Config::kHidden;
    constexpr int kSI = Qwen4Config::kSharedInter;
    constexpr int kO = Qwen4Config::kHidden;
    subprof_begin("p.shared.quant", stream);
    q8_quantize_prefill_launch(x, M, kI, dense, stream);
    subprof_end("p.shared.quant", stream);
    subprof_begin("p.shared.gu", stream);
    {
        const int nb = kI / 32;
        const bool dual = (w.gate.quant == Q8) && (w.up.quant == Q8) &&
                          (w.gate.O % 128 == 0) && (w.up.O % 128 == 0) && (nb % 16 == 0);
        if (dual) {
            const dim3 grid((M + 63) / 64, (w.gate.O + w.up.O) / 128);
            q8_gemm_prefill_pair_kernel<Q8, kPrefillEpiNone, 2><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const uint4*>(w.gate.w), w.gate.hi,
                reinterpret_cast<const uint32_t*>(w.gate.scale), w.gate.O, s.sh_gate,
                reinterpret_cast<const uint4*>(w.up.w), w.up.hi,
                reinterpret_cast<const uint32_t*>(w.up.scale), w.up.O, s.sh_up,
                nb, dense.bpack, dense.bscale, M, dense.max_M);
        } else {
            q8_gemm_prefill_launch(w.gate, M, dense, s.sh_gate, kPrefillEpiNone, stream);
            q8_gemm_prefill_launch(w.up, M, dense, s.sh_up, kPrefillEpiNone, stream);
        }
    }
    subprof_end("p.shared.gu", stream);
    subprof_begin("p.shared.swiglu", stream);
    const int n512 = M * kSI;
    swiglu512_kernel<<<(n512 + 255) / 256, 256, 0, stream>>>(s.sh_gate, s.sh_up, s.sh_hidden, M);
    subprof_end("p.shared.swiglu", stream);
    subprof_begin("p.shared.qhidden", stream);
    q8_quantize_prefill_launch(s.sh_hidden, M, kSI, dense, stream);
    subprof_end("p.shared.qhidden", stream);
    subprof_begin("p.shared.down", stream);
    q8_gemm_prefill_launch(w.down, M, dense, s.sh_gated, kPrefillEpiNone, stream);
    subprof_end("p.shared.down", stream);
    subprof_begin("p.shared.scale", stream);
    const size_t total = size_t(M) * size_t(kO);
    const float* gv = gate_vals ? gate_vals : (s.router_gate_out + 256);
    const int gs = gate_vals ? gate_stride : 257;
    prefill_gate_scale_kernel<<<int((total + 255) / 256), 256, 0, stream>>>(
        gv, gs, s.sh_gated, M, kO);
    subprof_end("p.shared.scale", stream);
}

}  // namespace q4
