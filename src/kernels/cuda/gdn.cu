#include "kernels/cuda/gdn.h"

#include "kernels/cuda/exl3_math.cuh"
#include "kernels/cuda/subprof.h"

#include <cuda_fp16.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace q4 {
namespace {

#define GDN_CUDA_TRY(expr)                                                                \
    do {                                                                                  \
        cudaError_t gdn_err__ = (expr);                                                   \
        if (gdn_err__ != cudaSuccess)                                                     \
            throw std::runtime_error(std::string(#expr " failed: ") + cudaGetErrorString(gdn_err__)); \
    } while (0)

constexpr int kE = 2048;
constexpr int kConvDim = 8192;
constexpr int kValueDim = 4096;
constexpr int kHq = 16;
constexpr int kHv = 32;
constexpr int kD = 128;
constexpr float kCv = 0.08838834764831845f;  // fl(1/sqrtf(128))

__device__ __forceinline__ double warp_sum_d(double v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ double warp_sum_xor_d(double v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

// Shared conv+silu step (identical expression in linear forward, tree forward
// and rollback replay so the winning-path replay is bit-exact).
__device__ __forceinline__ float gdn_conv_silu_step(float w0, float w1, float w2, float w3,
                                                    float h0, float h1, float h2, float xt) {
    // Explicit FMA chain: nvcc may otherwise choose either contraction order for
    // `w0*h0 + w1*h1`, which differed by 1 ULP between the tree forward conv
    // kernel and the rollback-restore replay / linear conv kernels (breaking
    // exact rollback). Pinning the sequence (w1*h1 mul, then fmaf w0,h0) makes
    // every kernel bit-identical while keeping the linear path unchanged.
    float y = __fmul_rn(w1, h1);
    y = fmaf(w0, h0, y);
    y = fmaf(w2, h2, y);
    y = fmaf(w3, xt, y);
    return y / (1.0f + expf(-y));
}

// P5B-3B-1 shared L2-normalize write: one warp per (t, head), lane owns dims
// {lane, lane+32, lane+64, lane+96}; exact double-sum order and reciprocal
// multiply by 1/128 matching P5B-2A gdn_l2norm_kernel and rollback-restore
// Phase A2 (bit-exact).
__device__ __forceinline__ void gdn_l2norm_store(const float* __restrict__ srow,
                                                 float* __restrict__ out,
                                                 size_t out_off, int lane) {
    const float v0 = srow[lane];
    const float v1 = srow[lane + 32];
    const float v2 = srow[lane + 64];
    const float v3 = srow[lane + 96];
    double ss = 0.0;
    ss += double(v0) * double(v0);
    ss += double(v1) * double(v1);
    ss += double(v2) * double(v2);
    ss += double(v3) * double(v3);
    ss = warp_sum_xor_d(ss);
    constexpr double kInvD = 1.0 / double(kD);
    constexpr double kEpsD = 1e-6 / double(kD);
    const float m = float(ss * kInvD);
    const float r = 1.0f / sqrtf(m + float(kEpsD));
    out[out_off + lane] = (v0 * r) * kCv;
    out[out_off + lane + 32] = (v1 * r) * kCv;
    out[out_off + lane + 64] = (v2 * r) * kCv;
    out[out_off + lane + 96] = (v3 * r) * kCv;
}

// P5B-3B-1: fused conv+silu + L2-normalize q/k (linear). Grid 64 blocks x 128
// threads; one block per 128-channel head: blocks 0..15 q, 16..31 k, 32..63 v.
// q/k blocks keep the per-token conv outputs in shared s[T][128] and normalize
// them in-block (4 warps, t = warp + 4*i), eliminating the separate l2norm
// kernel and the q/k xbar global round-trip. v blocks write xbar directly
// (the only channels the recurrence/rollback read). conv_state is updated for
// every channel exactly as before.
__global__ void __launch_bounds__(128) gdn_conv_silu_l2norm_kernel(
    const float* __restrict__ qkv, const float* __restrict__ conv_w,
    float* __restrict__ xbar, float* __restrict__ conv_state,
    float* __restrict__ qn, float* __restrict__ kn, int T) {
    __shared__ float s[16][128];
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int c = b * 128 + tid;
    const float w0 = conv_w[c * 4 + 0];
    const float w1 = conv_w[c * 4 + 1];
    const float w2 = conv_w[c * 4 + 2];
    const float w3 = conv_w[c * 4 + 3];
    float h0 = conv_state[c * 3 + 0];
    float h1 = conv_state[c * 3 + 1];
    float h2 = conv_state[c * 3 + 2];
    if (b < 32) {
        for (int t = 0; t < T; ++t) {
            const float xt = qkv[size_t(t) * kConvDim + c];
            s[t][tid] = gdn_conv_silu_step(w0, w1, w2, w3, h0, h1, h2, xt);
            h0 = h1;
            h1 = h2;
            h2 = xt;
        }
    } else {
        for (int t = 0; t < T; ++t) {
            const float xt = qkv[size_t(t) * kConvDim + c];
            xbar[size_t(t) * kConvDim + c] =
                gdn_conv_silu_step(w0, w1, w2, w3, h0, h1, h2, xt);
            h0 = h1;
            h1 = h2;
            h2 = xt;
        }
    }
    conv_state[c * 3 + 0] = h0;
    conv_state[c * 3 + 1] = h1;
    conv_state[c * 3 + 2] = h2;
    if (b >= 32) return;
    __syncthreads();
    const bool is_k = (b >= 16);
    const int head = is_k ? (b - 16) : b;
    float* out = is_k ? kn : qn;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int t = warp; t < T; t += 4)
        gdn_l2norm_store(s[t], out, size_t(t) * 2048 + size_t(head) * kD, lane);
}

// P5B-3B-1: fused tree conv+silu + L2-normalize q/k. Same 64x128 block/head
// mapping and shared s[T][128] as the linear kernel; ancestors (depth-1..-3)
// come from earlier tree nodes or the untouched committed conv_state.
__global__ void __launch_bounds__(128) gdn_conv_silu_l2norm_tree_kernel(
    const float* __restrict__ qkv, const float* __restrict__ conv_w,
    float* __restrict__ xbar, float* __restrict__ conv_state,
    float* __restrict__ qn, float* __restrict__ kn,
    const TreeMeta* __restrict__ meta, int T) {
    __shared__ float s[16][128];
    __shared__ int s_anc[16][3];  // [node][lag-1] ancestor node or -1 (committed)
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    if (tid < T) {
        const int t = tid;
        const int d = int(meta->depth[t]);
        for (int lag = 1; lag <= 3; ++lag) {
            const int td = d - lag;
            s_anc[t][lag - 1] = (td >= 0) ? tree_ancestor_at_depth(meta, t, td) : -1;
        }
    }
    __syncthreads();
    const int c = b * 128 + tid;
    const float w0 = conv_w[c * 4 + 0];
    const float w1 = conv_w[c * 4 + 1];
    const float w2 = conv_w[c * 4 + 2];
    const float w3 = conv_w[c * 4 + 3];
    float* cs = conv_state + c * 3;
    // P5B-5 root commit: snapshot the pre-verify conv state in registers, then
    // publish the exact post-root state after t==0. Nodes t>=1 read ancestor
    // taps from qkv or these saved pre-verify values (conv_state is no longer
    // read after t==0), so root commit is race-free without an extra buffer.
    const float o0 = cs[0];
    const float o1 = cs[1];
    const float o2 = cs[2];
    if (b < 32) {
        for (int t = 0; t < T; ++t) {
            const int d = int(meta->depth[t]);
            const float xt = qkv[size_t(t) * kConvDim + c];
            const int a1 = s_anc[t][0];
            const int a2 = s_anc[t][1];
            const int a3 = s_anc[t][2];
            const float h2 = (a1 >= 0) ? qkv[size_t(a1) * kConvDim + c] : o2;
            const float h1 = (a2 >= 0) ? qkv[size_t(a2) * kConvDim + c] : (d == 1 ? o2 : o1);
            const float h0 = (a3 >= 0) ? qkv[size_t(a3) * kConvDim + c]
                                       : (d == 2 ? o2 : (d == 1 ? o1 : o0));
            s[t][tid] = gdn_conv_silu_step(w0, w1, w2, w3, h0, h1, h2, xt);
            if (t == 0) {
                cs[0] = o1;
                cs[1] = o2;
                cs[2] = xt;
            }
        }
    } else {
        for (int t = 0; t < T; ++t) {
            const int d = int(meta->depth[t]);
            const float xt = qkv[size_t(t) * kConvDim + c];
            const int a1 = s_anc[t][0];
            const int a2 = s_anc[t][1];
            const int a3 = s_anc[t][2];
            const float h2 = (a1 >= 0) ? qkv[size_t(a1) * kConvDim + c] : o2;
            const float h1 = (a2 >= 0) ? qkv[size_t(a2) * kConvDim + c] : (d == 1 ? o2 : o1);
            const float h0 = (a3 >= 0) ? qkv[size_t(a3) * kConvDim + c]
                                       : (d == 2 ? o2 : (d == 1 ? o1 : o0));
            xbar[size_t(t) * kConvDim + c] =
                gdn_conv_silu_step(w0, w1, w2, w3, h0, h1, h2, xt);
            if (t == 0) {
                cs[0] = o1;
                cs[1] = o2;
                cs[2] = xt;
            }
        }
    }
    if (b >= 32) return;
    __syncthreads();
    const bool is_k = (b >= 16);
    const int head = is_k ? (b - 16) : b;
    float* out = is_k ? kn : qn;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int t = warp; t < T; t += 4)
        gdn_l2norm_store(s[t], out, size_t(t) * 2048 + size_t(head) * kD, lane);
}

__global__ void gdn_gate_prep_kernel(const float* __restrict__ beta_log,
                                     const float* __restrict__ alpha,
                                     const float* __restrict__ A,
                                     const float* __restrict__ dt,
                                     float* __restrict__ beta,
                                     float* __restrict__ decay, int T) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * kHv) return;
    const int j = idx % kHv;
    const float b = beta_log[idx];
    beta[idx] = 1.0f / (1.0f + expf(-b));
    const float x = alpha[idx] + dt[j];
    const float sp = x > 20.0f ? x : log1pf(expf(x));
    const float gamma = sp * A[j];
    decay[idx] = expf(gamma);
}

// Fused in_proj_a + in_proj_b: 64 blocks (32 alpha + 32 beta rows), 256
// threads (8 warps, one 256-element K chunk each), x read once and shared.
// P7C-5A: 9-warp CTA (288 threads). Warps 0..7 run the in_proj_a/b dot
// products; warp 8 performs the packed Q8_0 activation quantization of x
// (bit-identical to quantize_pack_kernel<NT> for I=2048, nb=64) in the same
// launch, removing the separate gdn.quantize_x kernel per GDN layer. The
// single __syncthreads() orders the quantized bpack/bscale for the subsequent
// qkvz GEMM.
template <int TT>
__global__ void __launch_bounds__(288) gdn_in_ab_kernel(
    const uint16_t* __restrict__ in_b, const uint16_t* __restrict__ in_a,
    const float* __restrict__ x, float* __restrict__ beta_log,
    float* __restrict__ alpha, uint2* __restrict__ bpack,
    float* __restrict__ bscale) {
    __shared__ float sred[8][16];
    const int tid = threadIdx.x;
    const int o = blockIdx.x;  // 0..63
    const bool is_b = o < 32;
    const int j = is_b ? o : (o - 32);
    if (tid >= 256) {
        const int lane = tid - 256;
        const int g = lane >> 2;
        const int t4 = lane & 3;
        const int kbase = o * 32 + t4 * 4;
        constexpr int NT = (TT <= 8) ? 1 : 2;
        constexpr int kNb = kE / 32;  // 64
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int tok = nt * 8 + g;
            const bool valid = tok < TT;
            float4 x0 = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 x1 = make_float4(0.f, 0.f, 0.f, 0.f);
            if (valid) {
                const float* p = x + size_t(tok) * size_t(kE) + kbase;
                x0 = *reinterpret_cast<const float4*>(p);
                x1 = *reinterpret_cast<const float4*>(p + 16);
            }
            float mx = fmaxf(fmaxf(fabsf(x0.x), fabsf(x0.y)),
                             fmaxf(fabsf(x0.z), fabsf(x0.w)));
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
            bpack[(size_t(nt) * kNb + size_t(o)) * 32 + lane] =
                valid ? make_uint2(w0, w1) : make_uint2(0u, 0u);
            if (t4 == 0) bscale[size_t(o) * 16 + tok] = valid ? sc : 0.0f;
        }
    } else {
        const int lane = tid & 31;
        const int w = tid >> 5;
        const uint16_t* wrow = (is_b ? in_b : in_a) + size_t(j) * kE;
        float acc[TT];
#pragma unroll
        for (int t = 0; t < TT; ++t) acc[t] = 0.0f;
        {
            const int ch = w;  // nch = 2048 / 256 = 8
            const size_t off = size_t(ch) * 256 + size_t(lane) * 8;
            uint32_t w0, w1, w2, w3;
            q4cuda::ld_global_cs_v4_b32(
                reinterpret_cast<const uint32_t*>(wrow + off), w0, w1, w2, w3);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&w0));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&w1));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&w2));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&w3));
            const float wf[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float* xp = x + size_t(t) * kE + off;
                const float4 xa = *reinterpret_cast<const float4*>(xp);
                const float4 xb = *reinterpret_cast<const float4*>(xp + 4);
                acc[t] = fmaf(wf[0], xa.x, acc[t]);
                acc[t] = fmaf(wf[1], xa.y, acc[t]);
                acc[t] = fmaf(wf[2], xa.z, acc[t]);
                acc[t] = fmaf(wf[3], xa.w, acc[t]);
                acc[t] = fmaf(wf[4], xb.x, acc[t]);
                acc[t] = fmaf(wf[5], xb.y, acc[t]);
                acc[t] = fmaf(wf[6], xb.z, acc[t]);
                acc[t] = fmaf(wf[7], xb.w, acc[t]);
            }
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            float v = acc[t];
            v += __shfl_xor_sync(0xffffffffu, v, 16);
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (lane == 0) sred[w][t] = v;
        }
    }
    __syncthreads();
    if (tid < TT) {
        float s = 0.0f;
#pragma unroll
        for (int ww = 0; ww < 8; ++ww) s += sred[ww][tid];
        if (is_b) beta_log[size_t(tid) * 32 + j] = s;
        else alpha[size_t(tid) * 32 + j] = s;
    }
}

// L2-normalize q/k warp-per-(t, head) was fused into gdn_conv_silu_l2norm_kernel.

// P5D row-split GDN recurrence layout (decode linear, tree, and prefill):
// grid = (kHv=32, kGdnRowSplit=4) x 256 threads. Each block owns 32 of the
// 128 state rows for one value head (8 sub-threads/row x 16 floats/thread,
// same per-row arithmetic order as the old 1024-thread kernels -> 0-ULP
// bit-identical). k/q columns for a thread's 16 columns are loaded directly
// from qn/kn into registers (const __restrict__; L1/L2 broadcast across the
// rows of a block), so no shared-memory staging or per-token __syncthreads is
// needed. Raw op*Cv is written to outv and normalized by the separate epilogue
// below (same double warp sum order as before).
constexpr int kGdnRowSplit = 4;
constexpr int kGdnRowsPerBlock = kD / kGdnRowSplit;  // 32
constexpr int kGdnRecWPB = 1;                        // decode: 1 warp/block
constexpr int kGdnPfEpiWPB = 4;                      // prefill: 4 heads/block

template <int WPB, bool SAVE_TREE = false>
__global__ void __launch_bounds__(32 * WPB) gdn_recurrence_epilogue_kernel(
    float* __restrict__ outv, const float* __restrict__ z,
    const float* __restrict__ gamma_ssm, int T, const float* __restrict__ qkv,
    const float* __restrict__ beta, const float* __restrict__ decay,
    float* __restrict__ rollback_dst) {
    const int t = blockIdx.x;
    const int j = blockIdx.y * WPB + (int(threadIdx.x) >> 5);
    if (t >= T) return;
    const int lane = int(threadIdx.x) & 31;
    if constexpr (SAVE_TREE) {
        // P7C-5A: fold gdn_save_rollback_tree into the epilogue. Grid is
        // (T, kHv / WPB); each warp owns one head j and copies its 256-float
        // qkv slice (64 float4) plus beta[j]/decay[j] into the per-node save
        // row (8192 + 64 floats), bit-identical to gdn_save_rollback_tree.
        if (j < kHv) {
            float* d = rollback_dst + size_t(t) * kGdnTreeSaveFloats;
            const float4* srcq =
                reinterpret_cast<const float4*>(qkv + size_t(t) * kConvDim) + size_t(j) * 64;
            float4* dstq = reinterpret_cast<float4*>(d) + size_t(j) * 64;
#pragma unroll
            for (int i = 0; i < 2; ++i)
                dstq[lane + 32 * i] = srcq[lane + 32 * i];
            if (lane == 0) {
                d[8192 + j] = beta[size_t(t) * 32 + j];
                d[8224 + j] = decay[size_t(t) * 32 + j];
            }
        }
    }
    const size_t base = size_t(t) * kValueDim + size_t(j) * kD;
    float o[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) o[k] = outv[base + lane + 32 * k];
    double ss = 0.0;
#pragma unroll
    for (int k = 0; k < 4; ++k) ss += double(o[k]) * double(o[k]);
    ss = warp_sum_xor_d(ss);
    constexpr double kInvD = 1.0 / double(kD);
    const float inv = 1.0f / sqrtf(float(ss * kInvD) + 1e-6f);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int col = lane + 32 * k;
        const float zval = z[base + col];
        const float gsig = 1.0f / (1.0f + expf(-zval));
        outv[base + col] = ((o[k] * inv) * gamma_ssm[col]) * gsig;
    }
}

// Phase 7C-5B: fused GDN recurrence epilogue + Q8_0 activation quantization
// for gdn.out. One 128-thread block per KV head j (32 blocks); the four warps
// own up to 8 tokens (slot g = warp or warp+4) in 8-token chunks, reproducing
// the original epilogue arithmetic (double warp sum, expf gate) per token and
// then quantizing each 32-dim block exactly like quantize_pack_kernel<NT> into
// dense.bpack/bscale. Removes the standalone gdn.rec_epi + q8.quantize launch
// pair and the outv global round-trip for the out projection.
template <bool SAVE_TREE>
__global__ void __launch_bounds__(128) gdn_epilogue_quant_kernel(
    float* __restrict__ outv, const float* __restrict__ z,
    const float* __restrict__ gamma_ssm, int T, const float* __restrict__ qkv,
    const float* __restrict__ beta, const float* __restrict__ decay,
    float* __restrict__ rollback_dst, uint2* __restrict__ bpack,
    float* __restrict__ bscale, int nb) {
    __shared__ float s[8][kD];
    const int j = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    constexpr double kInvD = 1.0 / double(kD);
    for (int base = 0; base < T; base += 8) {
#pragma unroll
        for (int h2 = 0; h2 < 2; ++h2) {
            const int gslot = warp + h2 * 4;
            const int t = base + gslot;
            if (t >= T) continue;
            if constexpr (SAVE_TREE) {
                if (j < kHv) {
                    float* d = rollback_dst + size_t(t) * kGdnTreeSaveFloats;
                    const float4* srcq =
                        reinterpret_cast<const float4*>(qkv + size_t(t) * kConvDim) +
                        size_t(j) * 64;
                    float4* dstq = reinterpret_cast<float4*>(d) + size_t(j) * 64;
#pragma unroll
                    for (int i = 0; i < 2; ++i)
                        dstq[lane + 32 * i] = srcq[lane + 32 * i];
                    if (lane == 0) {
                        d[8192 + j] = beta[size_t(t) * 32 + j];
                        d[8224 + j] = decay[size_t(t) * 32 + j];
                    }
                }
            }
            const size_t off = size_t(t) * kValueDim + size_t(j) * kD;
            float o[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) o[k] = outv[off + lane + 32 * k];
            double ss = 0.0;
#pragma unroll
            for (int k = 0; k < 4; ++k) ss += double(o[k]) * double(o[k]);
            ss = warp_sum_xor_d(ss);
            const float inv = 1.0f / sqrtf(float(ss * kInvD) + 1e-6f);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int col = lane + 32 * k;
                const float zval = z[off + col];
                const float gsig = 1.0f / (1.0f + expf(-zval));
                const float val = ((o[k] * inv) * gamma_ssm[col]) * gsig;
                outv[off + col] = val;
                s[gslot][col] = val;
            }
        }
        __syncthreads();
        {
            const int b = warp;  // 0..3 32-dim blocks within this head
            const int B = j * 4 + b;
            const int g = lane >> 2;
            const int t4 = lane & 3;
            const int tok = base + g;
            const bool valid = tok < T;
            float4 x0 = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 x1 = x0;
            if (valid) {
                const int dim0 = b * 32 + t4 * 4;
                x0 = *reinterpret_cast<const float4*>(&s[g][dim0]);
                x1 = *reinterpret_cast<const float4*>(&s[g][dim0 + 16]);
            }
            float mx = fmaxf(fmaxf(fabsf(x0.x), fabsf(x0.y)),
                             fmaxf(fabsf(x0.z), fabsf(x0.w)));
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
            const int nt = base >> 3;
            bpack[(size_t(nt) * size_t(nb) + size_t(B)) * 32 + size_t(lane)] =
                valid ? make_uint2(w0, w1) : make_uint2(0u, 0u);
            if (t4 == 0) bscale[size_t(B) * 16 + nt * 8 + g] = valid ? sc : 0.0f;
        }
        __syncthreads();
    }
}

template <int TT>
__global__ void __launch_bounds__(256, 3) gdn_recurrence_kernel(
    const float* __restrict__ xbar, const float* __restrict__ qn,
    const float* __restrict__ kn, const float* __restrict__ z,
    const float* __restrict__ beta_log, const float* __restrict__ alpha,
    const float* __restrict__ A, const float* __restrict__ dt,
    float* __restrict__ beta_out, float* __restrict__ decay_out,
    const float* __restrict__ gamma_ssm, float* __restrict__ rec_state,
    float* __restrict__ outv, int T) {
    (void)z; (void)gamma_ssm;
    __shared__ float sbeta[16];
    __shared__ float sdecay[16];
    const int Tn = (TT > 0) ? TT : T;
    const int j = blockIdx.x;
    const int rb = blockIdx.y;
    const int tid = threadIdx.x;
    const int row = rb * kGdnRowsPerBlock + (tid >> 3);
    const int sub = tid & 7;
    const int colbase = sub << 4;
    const int ihead = j >> 1;
    float* gstate = rec_state + size_t(j) * kD * kD;
    const float* grow = gstate + size_t(row) * kD + colbase;
    float st[16];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float4 v = *reinterpret_cast<const float4*>(grow + k * 4);
        st[4 * k + 0] = v.x;
        st[4 * k + 1] = v.y;
        st[4 * k + 2] = v.z;
        st[4 * k + 3] = v.w;
    }
    if (tid < Tn) {
        const float b = beta_log[size_t(tid) * 32 + j];
        const float bta = 1.0f / (1.0f + expf(-b));
        const float x = alpha[size_t(tid) * 32 + j] + dt[j];
        const float sp = x > 20.0f ? x : log1pf(expf(x));
        const float dcy = expf(sp * A[j]);
        sbeta[tid] = bta;
        sdecay[tid] = dcy;
        if (rb == 0) {
            beta_out[size_t(tid) * 32 + j] = bta;
            decay_out[size_t(tid) * 32 + j] = dcy;
        }
    }
    __syncthreads();
    // P5D: keep the token loop rolled for TT=8 (full unroll over 8 tokens with
    // st[16]+kc[16]+qc[16] exceeded the 80-reg budget of __launch_bounds__(256,3)
    // and produced 32 B spill stores/loads; arithmetic order is unchanged).
#pragma unroll 1
    for (int t = 0; t < (TT > 0 ? TT : 16); ++t) {
        if (t >= Tn) break;
        const float bta = sbeta[t];
        const float dcy = sdecay[t];
        const float vval = xbar[size_t(t) * kConvDim + 4096 + j * kD + row];
        const size_t kqbase = size_t(t) * 2048 + size_t(ihead) * kD + colbase;
        float kc[16];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float4 v = *reinterpret_cast<const float4*>(kn + kqbase + k * 4);
            kc[4 * k + 0] = v.x;
            kc[4 * k + 1] = v.y;
            kc[4 * k + 2] = v.z;
            kc[4 * k + 3] = v.w;
        }
        float dotp = 0.0f;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            st[k] *= dcy;
            dotp = fmaf(st[k], kc[k], dotp);
        }
        dotp += __shfl_xor_sync(0xffffffffu, dotp, 1);
        dotp += __shfl_xor_sync(0xffffffffu, dotp, 2);
        dotp += __shfl_xor_sync(0xffffffffu, dotp, 4);
        const float delta = (vval - dotp) * bta;
#pragma unroll
        for (int k = 0; k < 16; ++k) st[k] = fmaf(kc[k], delta, st[k]);
        float qc[16];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float4 v = *reinterpret_cast<const float4*>(qn + kqbase + k * 4);
            qc[4 * k + 0] = v.x;
            qc[4 * k + 1] = v.y;
            qc[4 * k + 2] = v.z;
            qc[4 * k + 3] = v.w;
        }
        float op = 0.0f;
#pragma unroll
        for (int k = 0; k < 16; ++k) op = fmaf(st[k], qc[k], op);
        op += __shfl_xor_sync(0xffffffffu, op, 1);
        op += __shfl_xor_sync(0xffffffffu, op, 2);
        op += __shfl_xor_sync(0xffffffffu, op, 4);
        if (sub == 0)
            outv[size_t(t) * kValueDim + size_t(j) * kD + row] = op * kCv;
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        float* dst = gstate + size_t(row) * kD + colbase + k * 4;
        *reinterpret_cast<float4*>(dst) =
            make_float4(st[4 * k + 0], st[4 * k + 1], st[4 * k + 2], st[4 * k + 3]);
    }
}

// P5H-1: HybridSpec WY compact-factor tree recurrence (root-commit).
// Instead of a serial DFS chain of T rank-1 state updates with 8 MiB branch
// save/load traffic, each head reads S_0 once into registers, computes ALL
// T matvecs S_0 k_t and S_0 q_t in one pass, solves the tiny T x T
// ancestor-tree WY recurrence in shared memory, and writes only the exact
// post-root state S_1 = alpha_0 S_0 + beta_0 (v_0 - alpha_0 S_0 k_0) k_0^T.
// The root step uses the identical operation order as the old kernel so the
// committed root state is 0-ULP bit-identical (winning-path rollback replays
// from it exactly); branch_buf is never touched during verify.
//
// Math (path A(t), masks include self; A_t = prod_{i in A(t)} dcy_i,
// G[t,i] = prod_{l in A(t)\A(i)} dcy_l, delta_t = effective u_t):
//   u_t = beta_t * (v_t - A_t*(S_0 k_t) - sum_{i<t, anc} G[t,i]*(k_t.k_i)*u_i)
//   y_t = Cv * (A_t*(S_0 q_t) + sum_{i<=t, anc} G[t,i]*(q_t.k_i)*u_i)
// T<=8 keeps every per-node scalar in shared memory; 0 spills.
template <int TT>
__global__ void __launch_bounds__(256, 3) gdn_recurrence_tree_wy_kernel(
    const float* __restrict__ xbar, const float* __restrict__ qn,
    const float* __restrict__ kn, const float* __restrict__ z,
    const float* __restrict__ beta_log, const float* __restrict__ alpha,
    const float* __restrict__ A, const float* __restrict__ dt,
    float* __restrict__ beta_out, float* __restrict__ decay_out,
    const float* __restrict__ gamma_ssm, float* __restrict__ rec_state,
    float* __restrict__ outv, int T, const TreeMeta* __restrict__ meta) {
    (void)z; (void)gamma_ssm;
    constexpr int NT = (TT > 0) ? TT : 16;
    __shared__ __align__(16) float s_k[NT][128];
    __shared__ __align__(16) float s_q[NT][128];
    __shared__ float s_sk[NT][32];
    __shared__ float s_sq[NT][32];
    __shared__ float s_d[NT][32];
    __shared__ float s_A[NT];
    __shared__ float s_beta[NT];
    __shared__ float s_dcy[NT];
    __shared__ float s_GM[NT][NT];
    __shared__ float s_GQ[NT][NT];
    __shared__ uint16_t s_mask[NT];
    const int j = blockIdx.x;
    const int rb = blockIdx.y;
    const int tid = threadIdx.x;
    const int lrow = tid >> 3;  // 0..31 local row within this row block
    const int sub = tid & 7;
    const int colbase = sub << 4;
    const int row = rb * kGdnRowsPerBlock + lrow;
    const int ihead = j >> 1;
    const int Tn = (TT > 0) ? TT : T;
    float* gstate = rec_state + size_t(j) * kD * kD;
    float st[16];
    {
        const float* grow = gstate + size_t(row) * kD + colbase;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float4 v = *reinterpret_cast<const float4*>(grow + k * 4);
            st[4 * k + 0] = v.x;
            st[4 * k + 1] = v.y;
            st[4 * k + 2] = v.z;
            st[4 * k + 3] = v.w;
        }
    }
    // Stage kn/qn for this key head in a bank-conflict-free permutation:
    // thread sub s owns original float4 chunks 4s+v (v=0..3); store chunk c
    // at shared chunk 8*(c&3)+(c>>2), so the 8 sub-threads of a row read 8
    // distinct 16B chunks spanning all 32 banks (4-row broadcast in a warp).
    {
#pragma unroll
        for (int base = 0; base < 2 * NT * 32; base += 256) {
            const int idx = base + tid;
            const int which = idx / (NT * 32);
            const int rem = idx - which * (NT * 32);
            const int t = rem >> 5;
            const int c = rem & 31;
            if (t < Tn) {
                const float* src =
                    (which ? qn : kn) + (size_t(t) * kHq + ihead) * kD + (c << 2);
                const float4 v = *reinterpret_cast<const float4*>(src);
                const int pos = ((c & 3) << 3) + (c >> 2);
                float* dst = (which ? s_q : s_k)[t] + (pos << 2);
                *reinterpret_cast<float4*>(dst) = v;
            }
        }
    }
    if (tid < Tn) {
        s_mask[tid] = meta->mask[tid];
        const float b = beta_log[size_t(tid) * 32 + j];
        const float bta = 1.0f / (1.0f + expf(-b));
        const float x = alpha[size_t(tid) * 32 + j] + dt[j];
        const float sp = x > 20.0f ? x : log1pf(expf(x));
        const float dcy = expf(sp * A[j]);
        s_beta[tid] = bta;
        s_dcy[tid] = dcy;
        if (rb == 0) {
            beta_out[size_t(tid) * 32 + j] = bta;
            decay_out[size_t(tid) * 32 + j] = dcy;
        }
    }
    __syncthreads();
    if (tid < Tn) {
        uint16_t bits = s_mask[tid];
        float a = 1.0f;
        while (bits) {
            const int l = __ffs(unsigned(bits)) - 1;
            a *= s_dcy[l];
            bits &= uint16_t(bits - 1);
        }
        s_A[tid] = a;
    }
    // Tiny T x T ancestor dots: GM[t][i] = G[t][i]*(k_t.k_i) (strict
    // ancestors, 0 otherwise), GQ[t][i] = G[t][i]*(q_t.k_i) (ancestors incl
    // self, 0 otherwise). One warp per node row, 4 elements/lane.
    {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        for (int t = warp; t < Tn; t += 8) {
            float kt[4], qt[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                kt[r] = s_k[t][lane + 32 * r];
                qt[r] = s_q[t][lane + 32 * r];
            }
            const uint16_t mt = s_mask[t];
            for (int i = 0; i <= t; ++i) {
                if (!((mt >> i) & 1)) {
                    if (lane == 0) {
                        s_GM[t][i] = 0.0f;
                        s_GQ[t][i] = 0.0f;
                    }
                    continue;
                }
                float md = 0.0f, qd = 0.0f;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float ki = s_k[i][lane + 32 * r];
                    md = fmaf(kt[r], ki, md);
                    qd = fmaf(qt[r], ki, qd);
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    md += __shfl_xor_sync(0xffffffffu, md, off);
                    qd += __shfl_xor_sync(0xffffffffu, qd, off);
                }
                if (lane == 0) {
                    uint16_t bits = uint16_t(mt & ~s_mask[i]);
                    float g = 1.0f;
                    while (bits) {
                        const int l = __ffs(unsigned(bits)) - 1;
                        g *= s_dcy[l];
                        bits &= uint16_t(bits - 1);
                    }
                    s_GM[t][i] = (i == t) ? 0.0f : g * md;
                    s_GQ[t][i] = g * qd;
                }
            }
        }
    }
    // ONE pass over S_0 in registers: all T key and value matvecs. Root t=0
    // keeps the old single-accumulator decay-then-dot order (0-ULP commit).
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (TT == 0 && t >= Tn) break;
        if (t == 0) {
            const float dcy0 = s_dcy[0];
            float dotp = 0.0f;
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const float4 kv =
                    *reinterpret_cast<const float4*>(&s_k[0][v * 32 + sub * 4]);
                dotp = fmaf(__fmul_rn(st[4 * v + 0], dcy0), kv.x, dotp);
                dotp = fmaf(__fmul_rn(st[4 * v + 1], dcy0), kv.y, dotp);
                dotp = fmaf(__fmul_rn(st[4 * v + 2], dcy0), kv.z, dotp);
                dotp = fmaf(__fmul_rn(st[4 * v + 3], dcy0), kv.w, dotp);
            }
            dotp += __shfl_xor_sync(0xffffffffu, dotp, 1);
            dotp += __shfl_xor_sync(0xffffffffu, dotp, 2);
            dotp += __shfl_xor_sync(0xffffffffu, dotp, 4);
            float aq0 = 0.0f, aq1 = 0.0f, aq2 = 0.0f, aq3 = 0.0f;
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const float4 qv =
                    *reinterpret_cast<const float4*>(&s_q[0][v * 32 + sub * 4]);
                aq0 = fmaf(st[4 * v + 0], qv.x, aq0);
                aq1 = fmaf(st[4 * v + 1], qv.y, aq1);
                aq2 = fmaf(st[4 * v + 2], qv.z, aq2);
                aq3 = fmaf(st[4 * v + 3], qv.w, aq3);
            }
            float aq = (aq0 + aq1) + (aq2 + aq3);
            aq += __shfl_xor_sync(0xffffffffu, aq, 1);
            aq += __shfl_xor_sync(0xffffffffu, aq, 2);
            aq += __shfl_xor_sync(0xffffffffu, aq, 4);
            if (sub == 0) {
                const float vv = xbar[kValueDim + size_t(j) * kD + row];
                s_d[0][lrow] = (vv - dotp) * s_beta[0];
                s_sq[0][lrow] = aq;
            }
        } else {
            float ak0 = 0.0f, ak1 = 0.0f, ak2 = 0.0f, ak3 = 0.0f;
            float aq0 = 0.0f, aq1 = 0.0f, aq2 = 0.0f, aq3 = 0.0f;
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const float4 kv =
                    *reinterpret_cast<const float4*>(&s_k[t][v * 32 + sub * 4]);
                const float4 qv =
                    *reinterpret_cast<const float4*>(&s_q[t][v * 32 + sub * 4]);
                ak0 = fmaf(st[4 * v + 0], kv.x, ak0);
                ak1 = fmaf(st[4 * v + 1], kv.y, ak1);
                ak2 = fmaf(st[4 * v + 2], kv.z, ak2);
                ak3 = fmaf(st[4 * v + 3], kv.w, ak3);
                aq0 = fmaf(st[4 * v + 0], qv.x, aq0);
                aq1 = fmaf(st[4 * v + 1], qv.y, aq1);
                aq2 = fmaf(st[4 * v + 2], qv.z, aq2);
                aq3 = fmaf(st[4 * v + 3], qv.w, aq3);
            }
            float ak = (ak0 + ak1) + (ak2 + ak3);
            float aq = (aq0 + aq1) + (aq2 + aq3);
            ak += __shfl_xor_sync(0xffffffffu, ak, 1);
            ak += __shfl_xor_sync(0xffffffffu, ak, 2);
            ak += __shfl_xor_sync(0xffffffffu, ak, 4);
            aq += __shfl_xor_sync(0xffffffffu, aq, 1);
            aq += __shfl_xor_sync(0xffffffffu, aq, 2);
            aq += __shfl_xor_sync(0xffffffffu, aq, 4);
            if (sub == 0) {
                s_sk[t][lrow] = ak;
                s_sq[t][lrow] = aq;
            }
        }
    }
    __syncthreads();
    // Exact post-root commit (bit-identical to the old t==0 state write).
    {
        const float dcy0 = s_dcy[0];
        const float delta0 = s_d[0][lrow];
        float* gdst = gstate + size_t(row) * kD + colbase;
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const float4 kv =
                *reinterpret_cast<const float4*>(&s_k[0][v * 32 + sub * 4]);
            const float s0 = fmaf(kv.x, delta0, __fmul_rn(st[4 * v + 0], dcy0));
            const float s1 = fmaf(kv.y, delta0, __fmul_rn(st[4 * v + 1], dcy0));
            const float s2 = fmaf(kv.z, delta0, __fmul_rn(st[4 * v + 2], dcy0));
            const float s3 = fmaf(kv.w, delta0, __fmul_rn(st[4 * v + 3], dcy0));
            *reinterpret_cast<float4*>(gdst + v * 4) = make_float4(s0, s1, s2, s3);
        }
    }
    // WY solve (T x T triangular) + all outputs, one thread per row.
    if (tid < 32) {
        const int wr = tid;
        const int grow_row = rb * kGdnRowsPerBlock + wr;
        const size_t xbase = kValueDim + size_t(j) * kD + grow_row;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (TT == 0 && t >= Tn) break;
            if (t > 0) {
                float acc = 0.0f;
#pragma unroll
                for (int i = 0; i < t; ++i)
                    acc = fmaf(s_GM[t][i], s_d[i][wr], acc);
                const float vv = xbar[size_t(t) * kConvDim + xbase];
                s_d[t][wr] = (vv - s_A[t] * s_sk[t][wr] - acc) * s_beta[t];
            }
            float sum = 0.0f;
#pragma unroll
            for (int i = 0; i <= t; ++i)
                sum = fmaf(s_GQ[t][i], s_d[i][wr], sum);
            const float y = fmaf(s_A[t], s_sq[t][wr], sum) * kCv;
            outv[size_t(t) * kValueDim + size_t(j) * kD + grow_row] = y;
        }
    }
}

// Save per-token rollback inputs for rows 0..min(T,Tsave)-1 into
// dst[t * kGdnRollbackTokenFloats + section]. P5B-2A: 4 blocks per token
// (28 blocks at Tsave=7) so the copy uses 28 SMs instead of 7.
__global__ void gdn_save_rollback_kernel(const float* __restrict__ qkv,
                                         const float* __restrict__ xbar,
                                         const float* __restrict__ kn,
                                         const float* __restrict__ beta,
                                         const float* __restrict__ decay, int T, int Tsave,
                                         float* __restrict__ dst) {
    const int t = blockIdx.x >> 2;
    const int q = blockIdx.x & 3;
    if (t >= T || t >= Tsave) return;
    float* d = dst + size_t(t) * kGdnRollbackTokenFloats;
    const float* qrow = qkv + size_t(t) * kConvDim;
    const float* xrow = xbar + size_t(t) * kConvDim + 4096;
    const float* krow = kn + size_t(t) * 2048;
    const float* brow = beta + size_t(t) * kHv;
    const float* drow = decay + size_t(t) * kHv;
    constexpr int kVec = kGdnRollbackTokenFloats / 4;  // 3600 float4
    constexpr int kChunk = kVec / 4;                    // 900 float4 per block
    const int lo = q * kChunk;
    const int hi = (q == 3) ? kVec : (lo + kChunk);
    for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) {
        const int e = i * 4;
        const float* src;
        if (e < 8192) src = qrow + e;
        else if (e < 12288) src = xrow + (e - 8192);
        else if (e < 14336) src = krow + (e - 12288);
        else if (e < 14368) src = brow + (e - 14336);
        else src = drow + (e - 14368);
        *reinterpret_cast<float4*>(d + e) = *reinterpret_cast<const float4*>(src);
    }
}

// GDN rollback state: snapshot rec_state + conv_state of all GDN layers.
// grid = nlayers blocks, blockDim = 1024.
__global__ void __launch_bounds__(1024) gdn_rollback_snapshot_kernel(
    float* const* __restrict__ rec_ptrs, float* const* __restrict__ conv_ptrs, int nlayers,
    float* __restrict__ rec_snap, float* __restrict__ conv_snap) {
    const int l = blockIdx.x;
    if (l >= nlayers) return;
    const int tid = threadIdx.x;
    constexpr int kRecFloats = 32 * 128 * 128;  // 524288
    {
        const float* src = rec_ptrs[l];
        float* dst = rec_snap + size_t(l) * kRecFloats;
        for (int i = tid * 4; i < kRecFloats; i += 1024 * 4) {
            const float4 v = *reinterpret_cast<const float4*>(src + i);
            *reinterpret_cast<float4*>(dst + i) = v;
        }
    }
    {
        const float* src = conv_ptrs[l];
        float* dst = conv_snap + size_t(l) * 24576;
        for (int i = tid * 4; i < 24576; i += 1024 * 4) {
            const float4 v = *reinterpret_cast<const float4*>(src + i);
            *reinterpret_cast<float4*>(dst + i) = v;
        }
    }
}

// GDN rollback restore + replay. grid = (nlayers, 32 heads), blockDim = 1024.
// Rec state: load snapshot into registers, replay `produced` rank-1 updates
// using saved per-token kn/v/beta/decay with the exact arithmetic order of
// gdn_recurrence_kernel, then write rec_state. Block (l, head 0) also restores
// conv_state from the snapshot + first `produced` saved qkv rows.
__global__ void __launch_bounds__(1024, 1) gdn_rollback_restore_kernel(
    float* const* __restrict__ rec_ptrs, float* const* __restrict__ conv_ptrs,
    const float* __restrict__ rec_snap, const float* __restrict__ conv_snap,
    const float* __restrict__ token_save, int max_save_T, int produced) {
    __shared__ float ksh[128];
    const int l = blockIdx.x;
    const int j = blockIdx.y;  // value head 0..31
    const int tid = threadIdx.x;
    const int row = tid >> 3;
    const int sub = tid & 7;
    const int colbase = sub << 4;
    const int ihead = j >> 1;
    const float* tok_layer = token_save + size_t(l) * size_t(max_save_T) * kGdnRollbackTokenFloats;
    const float* ssnap = rec_snap + size_t(l) * (32 * 128 * 128) + size_t(j) * 16384;
    const float* grow = ssnap + size_t(row) * kD + colbase;
    float st[16];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float4 v = *reinterpret_cast<const float4*>(grow + k * 4);
        st[4 * k + 0] = v.x;
        st[4 * k + 1] = v.y;
        st[4 * k + 2] = v.z;
        st[4 * k + 3] = v.w;
    }
    for (int t = 0; t < produced; ++t) {
        const float* tk = tok_layer + size_t(t) * kGdnRollbackTokenFloats;
        if (tid < 128) ksh[tid] = tk[12288 + ihead * kD + tid];
        __syncthreads();
        const float bta = tk[14336 + j];
        const float dcy = tk[14368 + j];
        const float vval = tk[8192 + j * kD + row];
        float dotp = 0.0f;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            st[k] *= dcy;
            dotp = fmaf(st[k], ksh[colbase + k], dotp);
        }
        dotp += __shfl_xor_sync(0xffffffffu, dotp, 1);
        dotp += __shfl_xor_sync(0xffffffffu, dotp, 2);
        dotp += __shfl_xor_sync(0xffffffffu, dotp, 4);
        const float delta = (vval - dotp) * bta;
#pragma unroll
        for (int k = 0; k < 16; ++k) st[k] = fmaf(ksh[colbase + k], delta, st[k]);
        __syncthreads();
    }
    float* gstate = rec_ptrs[l] + size_t(j) * 16384;
    float* gdst = gstate + size_t(row) * kD + colbase;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        *reinterpret_cast<float4*>(gdst + k * 4) =
            make_float4(st[4 * k + 0], st[4 * k + 1], st[4 * k + 2], st[4 * k + 3]);
    }
    if (j == 0) {
        float* cs = conv_ptrs[l];
        const float* csnap = conv_snap + size_t(l) * 24576;
        for (int c = tid; c < kConvDim; c += 1024) {
            float h0 = csnap[c * 3 + 0];
            float h1 = csnap[c * 3 + 1];
            float h2 = csnap[c * 3 + 2];
            for (int t = 0; t < produced; ++t) {
                const float xt =
                    tok_layer[size_t(t) * kGdnRollbackTokenFloats + size_t(c)];
                h0 = h1;
                h1 = h2;
                h2 = xt;
            }
            cs[c * 3 + 0] = h0;
            cs[c * 3 + 1] = h1;
            cs[c * 3 + 2] = h2;
        }
    }
}

// P5B-2D compact tree rollback save: raw qkv [8192] + beta [32] + decay [32]
// per node (kGdnTreeSaveFloats = 8256 floats). grid = T blocks, 256 threads.
__global__ void gdn_save_rollback_tree_kernel(const float* __restrict__ qkv,
                                              const float* __restrict__ beta,
                                              const float* __restrict__ decay, int T,
                                              float* __restrict__ dst) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    float* d = dst + size_t(t) * kGdnTreeSaveFloats;
    const float* qrow = qkv + size_t(t) * kConvDim;
    const float4* src4 = reinterpret_cast<const float4*>(qrow);
    float4* dst4 = reinterpret_cast<float4*>(d);
    for (int i = tid; i < 2048; i += 256) dst4[i] = src4[i];
    if (tid < 8) {
        reinterpret_cast<float4*>(d + 8192)[tid] =
            reinterpret_cast<const float4*>(beta + size_t(t) * 32)[tid];
        reinterpret_cast<float4*>(d + 8224)[tid] =
            reinterpret_cast<const float4*>(decay + size_t(t) * 32)[tid];
    }
}

// P5B-5 tree rollback restore (root-commit, no snapshot buffers):
// The tree forward already published the exact 0-ULP post-root state in
// rec_state and conv_state (token 0 is always accepted). For produced >= 2,
// Phase A re-derives xbar (v) and kn for the winning path nodes 1..produced-1
// from the root-committed conv_state; Phase B loads rec_state (post-root),
// replays the same rank-1 updates with the exact gdn_recurrence_tree_kernel
// arithmetic order and writes rec_state back. conv_state is restored by the
// companion gdn_conv_restore_tree_kernel launched afterwards (so this kernel
// never races with its own conv_state reads). grid = (nlayers, 32), 1024 thr.
__global__ void __launch_bounds__(1024, 1) gdn_rollback_restore_tree_kernel(
    float* const* __restrict__ rec_ptrs, float* const* __restrict__ conv_ptrs,
    float* const* __restrict__ conv_w_ptrs, const float* __restrict__ token_save,
    size_t layer_stride, RollbackPath path) {
    __shared__ float s_kx[16][128];
    __shared__ float s_vx[16][128];
    __shared__ float s_kn[16][128];
    const int l = blockIdx.x;
    const int j = blockIdx.y;
    const int produced = path.produced;
    const int tid = threadIdx.x;
    const int row = tid >> 3;
    const int sub = tid & 7;
    const int colbase = sub << 4;
    const int ihead = j >> 1;
    if (produced <= 1) return;
    const int nrep = produced - 1;
    const float* layer_save = token_save + size_t(l) * layer_stride;

    // Phase A: per-channel conv replay (path nodes 1..produced-1) from the
    // post-root conv_state (k channels of ihead for tid 0..127, v channels of
    // head j for tid 128..255).
    if (tid < 256) {
        const bool is_v = tid >= 128;
        const int c = is_v ? (4096 + j * kD + (tid - 128)) : (2048 + ihead * kD + tid);
        const float* cw = conv_w_ptrs[l] + size_t(c) * 4;
        const float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
        const float* cs = conv_ptrs[l] + size_t(c) * 3;
        float h0 = cs[0], h1 = cs[1], h2 = cs[2];
        for (int i = 0; i < nrep; ++i) {
            const int nd = path.node[i + 1];
            const float xt = layer_save[size_t(nd) * kGdnTreeSaveFloats + size_t(c)];
            const float xb = gdn_conv_silu_step(w0, w1, w2, w3, h0, h1, h2, xt);
            if (is_v) s_vx[i][tid - 128] = xb;
            else s_kx[i][tid] = xb;
            h0 = h1;
            h1 = h2;
            h2 = xt;
        }
    }
    __syncthreads();

    // Phase A2: L2-normalize each path node's 128 k channels (one warp/node).
    {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        if (warp < nrep) {
            const int i = warp;
            const float k0 = s_kx[i][lane];
            const float k1 = s_kx[i][lane + 32];
            const float k2 = s_kx[i][lane + 64];
            const float k3 = s_kx[i][lane + 96];
            double kss = 0.0;
            kss += double(k0) * double(k0);
            kss += double(k1) * double(k1);
            kss += double(k2) * double(k2);
            kss += double(k3) * double(k3);
            kss = warp_sum_xor_d(kss);
            constexpr double kInvD = 1.0 / double(kD);
            constexpr double kEpsD = 1e-6 / double(kD);
            const float km = float(kss * kInvD);
            const float kr = 1.0f / sqrtf(km + float(kEpsD));
            s_kn[i][lane] = (k0 * kr) * kCv;
            s_kn[i][lane + 32] = (k1 * kr) * kCv;
            s_kn[i][lane + 64] = (k2 * kr) * kCv;
            s_kn[i][lane + 96] = (k3 * kr) * kCv;
        }
    }
    __syncthreads();

    // Phase B: rank-1 recurrence replay in the exact gdn_recurrence order,
    // starting from the root-committed rec_state.
    float* gstate = rec_ptrs[l] + size_t(j) * 16384;
    const float* grow = gstate + size_t(row) * kD + colbase;
    float st[16];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float4 v = *reinterpret_cast<const float4*>(grow + k * 4);
        st[4 * k + 0] = v.x;
        st[4 * k + 1] = v.y;
        st[4 * k + 2] = v.z;
        st[4 * k + 3] = v.w;
    }
    for (int i = 0; i < nrep; ++i) {
        const int nd = path.node[i + 1];
        const float* tk = layer_save + size_t(nd) * kGdnTreeSaveFloats;
        const float bta = tk[8192 + j];
        const float dcy = tk[8224 + j];
        const float vval = s_vx[i][row];
        float dotp = 0.0f;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            st[k] *= dcy;
            dotp = fmaf(st[k], s_kn[i][colbase + k], dotp);
        }
        dotp += __shfl_xor_sync(0xffffffffu, dotp, 1);
        dotp += __shfl_xor_sync(0xffffffffu, dotp, 2);
        dotp += __shfl_xor_sync(0xffffffffu, dotp, 4);
        const float delta = (vval - dotp) * bta;
#pragma unroll
        for (int k = 0; k < 16; ++k) st[k] = fmaf(s_kn[i][colbase + k], delta, st[k]);
    }
    float* gdst = gstate + size_t(row) * kD + colbase;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        *reinterpret_cast<float4*>(gdst + k * 4) =
            make_float4(st[4 * k + 0], st[4 * k + 1], st[4 * k + 2], st[4 * k + 3]);
    }
}

// P5B-5 companion conv_state restore: replays path nodes 1..produced-1 from
// the root-committed conv_state for all 8192 channels. Launched after the rec
// restore kernel so it never races with Phase A's conv_state reads.
// grid = nlayers, blockDim = 1024.
__global__ void __launch_bounds__(1024) gdn_conv_restore_tree_kernel(
    float* const* __restrict__ conv_ptrs, const float* __restrict__ token_save,
    size_t layer_stride, RollbackPath path) {
    const int l = blockIdx.x;
    const int tid = threadIdx.x;
    const int produced = path.produced;
    if (produced <= 1) return;
    const int nrep = produced - 1;
    const float* layer_save = token_save + size_t(l) * layer_stride;
    float* cs_all = conv_ptrs[l];
    for (int c = tid; c < kConvDim; c += 1024) {
        float* cs = cs_all + size_t(c) * 3;
        float h0 = cs[0];
        float h1 = cs[1];
        float h2 = cs[2];
        for (int i = 0; i < nrep; ++i) {
            const int nd = path.node[i + 1];
            const float xt = layer_save[size_t(nd) * kGdnTreeSaveFloats + size_t(c)];
            h0 = h1;
            h1 = h2;
            h2 = xt;
        }
        cs[0] = h0;
        cs[1] = h1;
        cs[2] = h2;
    }
}

template <int TT>
void launch_gdn_in_ab(const GdnLayerGpu& L, const float* x, GdnContext& c,
                      const DenseScratch& dense, cudaStream_t stream) {
    gdn_in_ab_kernel<TT><<<64, 288, 0, stream>>>(
        L.in_b, L.in_a, x, c.beta_log, c.alpha, dense.bpack, dense.bscale);
}

void launch_gdn_in_ab_dispatch(const GdnLayerGpu& L, const float* x, int T, GdnContext& c,
                               const DenseScratch& dense, cudaStream_t stream) {
    switch (T) {
        case 1: launch_gdn_in_ab<1>(L, x, c, dense, stream); break;
        case 2: launch_gdn_in_ab<2>(L, x, c, dense, stream); break;
        case 3: launch_gdn_in_ab<3>(L, x, c, dense, stream); break;
        case 4: launch_gdn_in_ab<4>(L, x, c, dense, stream); break;
        case 5: launch_gdn_in_ab<5>(L, x, c, dense, stream); break;
        case 6: launch_gdn_in_ab<6>(L, x, c, dense, stream); break;
        case 7: launch_gdn_in_ab<7>(L, x, c, dense, stream); break;
        case 8: launch_gdn_in_ab<8>(L, x, c, dense, stream); break;
        case 9: launch_gdn_in_ab<9>(L, x, c, dense, stream); break;
        case 10: launch_gdn_in_ab<10>(L, x, c, dense, stream); break;
        case 11: launch_gdn_in_ab<11>(L, x, c, dense, stream); break;
        case 12: launch_gdn_in_ab<12>(L, x, c, dense, stream); break;
        case 13: launch_gdn_in_ab<13>(L, x, c, dense, stream); break;
        case 14: launch_gdn_in_ab<14>(L, x, c, dense, stream); break;
        case 15: launch_gdn_in_ab<15>(L, x, c, dense, stream); break;
        case 16: launch_gdn_in_ab<16>(L, x, c, dense, stream); break;
        default: break;
    }
}

}  // namespace

bool gdn_context_init(GdnContext& c, int Tmax, cudaStream_t stream, std::string& err,
                      int branch_slots) {
    (void)stream;
    try {
        c = GdnContext{};
        c.Tmax = Tmax;
        if (branch_slots < 0 || branch_slots > kGdnTreeBranchSlots) branch_slots = kGdnTreeBranchSlots;
        const size_t branch_bytes =
            size_t(branch_slots) * size_t(32) * 128ull * 128ull * sizeof(float);
        GDN_CUDA_TRY(cudaMalloc(&c.qkv, size_t(Tmax) * kConvDim * 4));
        GDN_CUDA_TRY(cudaMalloc(&c.z, size_t(Tmax) * kValueDim * 4));
        GDN_CUDA_TRY(cudaMalloc(&c.xbar, size_t(Tmax) * kConvDim * 4));
        GDN_CUDA_TRY(cudaMalloc(&c.beta_log, size_t(Tmax) * kHv * 4));
        GDN_CUDA_TRY(cudaMalloc(&c.alpha, size_t(Tmax) * kHv * 4));
        GDN_CUDA_TRY(cudaMalloc(&c.beta, size_t(Tmax) * kHv * 4));
        GDN_CUDA_TRY(cudaMalloc(&c.decay, size_t(Tmax) * kHv * 4));
        GDN_CUDA_TRY(cudaMalloc(&c.qn, size_t(Tmax) * 2048 * 4));
        GDN_CUDA_TRY(cudaMalloc(&c.kn, size_t(Tmax) * 2048 * 4));
        GDN_CUDA_TRY(cudaMalloc(&c.outv, size_t(Tmax) * kValueDim * 4));
        GDN_CUDA_TRY(cudaMalloc(&c.branch_buf, branch_bytes));
        c.branch_bytes = branch_bytes;
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        gdn_context_free(c);
        return false;
    }
}

void gdn_context_free(GdnContext& c) {
    if (c.overlay_owned) { c = GdnContext{}; return; }
    if (c.qkv) cudaFree(c.qkv);
    if (c.z) cudaFree(c.z);
    if (c.xbar) cudaFree(c.xbar);
    if (c.beta_log) cudaFree(c.beta_log);
    if (c.alpha) cudaFree(c.alpha);
    if (c.beta) cudaFree(c.beta);
    if (c.decay) cudaFree(c.decay);
    if (c.qn) cudaFree(c.qn);
    if (c.kn) cudaFree(c.kn);
    if (c.outv) cudaFree(c.outv);
    if (c.branch_buf) cudaFree(c.branch_buf);
    c = GdnContext{};
}

static size_t gdn_align256(size_t v) { return (v + 255ull) & ~255ull; }

uint64_t gdn_context_overlay_bytes(const GdnContext& c) {
    const size_t Tm = size_t(c.Tmax);
    uint64_t total = 0;
    total += gdn_align256(Tm * kConvDim * 4);
    total += gdn_align256(Tm * kValueDim * 4);
    total += gdn_align256(Tm * kConvDim * 4);
    total += gdn_align256(Tm * kHv * 4) * 4;
    total += gdn_align256(Tm * 2048 * 4) * 2;
    total += gdn_align256(Tm * kValueDim * 4);
    total += gdn_align256(c.branch_bytes);
    return total;
}

void* gdn_context_overlay_rebind(GdnContext& c, void* base_in) {
    if (c.overlay_owned) return base_in;  // already bound
    uint8_t* base = reinterpret_cast<uint8_t*>(base_in);
    size_t off = 0;
    auto take = [&](size_t bytes) -> void* {
        off = gdn_align256(off);
        void* p = base + off;
        off += bytes;
        return p;
    };
    const size_t Tm = size_t(c.Tmax);
    void* p_qkv = take(Tm * kConvDim * 4);
    void* p_z = take(Tm * kValueDim * 4);
    void* p_xbar = take(Tm * kConvDim * 4);
    void* p_bl = take(Tm * kHv * 4);
    void* p_al = take(Tm * kHv * 4);
    void* p_bt = take(Tm * kHv * 4);
    void* p_dc = take(Tm * kHv * 4);
    void* p_qn = take(Tm * 2048 * 4);
    void* p_kn = take(Tm * 2048 * 4);
    void* p_outv = take(Tm * kValueDim * 4);
    void* p_br = take(c.branch_bytes);
    if (c.qkv) cudaFree(c.qkv);
    if (c.z) cudaFree(c.z);
    if (c.xbar) cudaFree(c.xbar);
    if (c.beta_log) cudaFree(c.beta_log);
    if (c.alpha) cudaFree(c.alpha);
    if (c.beta) cudaFree(c.beta);
    if (c.decay) cudaFree(c.decay);
    if (c.qn) cudaFree(c.qn);
    if (c.kn) cudaFree(c.kn);
    if (c.outv) cudaFree(c.outv);
    if (c.branch_buf) cudaFree(c.branch_buf);
    c.qkv = reinterpret_cast<float*>(p_qkv);
    c.z = reinterpret_cast<float*>(p_z);
    c.xbar = reinterpret_cast<float*>(p_xbar);
    c.beta_log = reinterpret_cast<float*>(p_bl);
    c.alpha = reinterpret_cast<float*>(p_al);
    c.beta = reinterpret_cast<float*>(p_bt);
    c.decay = reinterpret_cast<float*>(p_dc);
    c.qn = reinterpret_cast<float*>(p_qn);
    c.kn = reinterpret_cast<float*>(p_kn);
    c.outv = reinterpret_cast<float*>(p_outv);
    c.branch_buf = reinterpret_cast<float*>(p_br);
    c.overlay_owned = true;
    return base + gdn_align256(off);
}

void gdn_forward_launch(const GdnLayerGpu& L, const float* x, int T, GdnContext& c,
                        const DenseScratch& dense, float* y, cudaStream_t stream,
                        float* rollback_save, int rollback_Tmax) {
    // x is shared by qkv and z: quantize once, then one fused qkvz Q8 GEMM.
    subprof_begin("gdn.in_ab", stream);
    launch_gdn_in_ab_dispatch(L, x, T, c, dense, stream);
    subprof_end("gdn.in_ab", stream);
    subprof_begin("gdn.qkvz", stream);
    q8_gemm_packed_qkvz_launch(L.qkvz, kConvDim, kValueDim, c.qkv, c.z, T, dense, stream);
    subprof_end("gdn.qkvz", stream);
    subprof_begin("gdn.conv_l2norm", stream);
    gdn_conv_silu_l2norm_kernel<<<(kConvDim + 127) / 128, 128, 0, stream>>>(
        c.qkv, L.conv, c.xbar, L.conv_state, c.qn, c.kn, T);
    subprof_end("gdn.conv_l2norm", stream);
    subprof_begin("gdn.recurrence", stream);
    subprof_begin("gdn.rec_core", stream);
    if (T == 1)
        gdn_recurrence_kernel<1><<<dim3(kHv, kGdnRowSplit), 256, 0, stream>>>(
            c.xbar, c.qn, c.kn, c.z, c.beta_log, c.alpha, L.A, L.dt, c.beta, c.decay,
            L.norm, L.rec_state, c.outv, T);
    else if (T == 8)
        gdn_recurrence_kernel<8><<<dim3(kHv, kGdnRowSplit), 256, 0, stream>>>(
            c.xbar, c.qn, c.kn, c.z, c.beta_log, c.alpha, L.A, L.dt, c.beta, c.decay,
            L.norm, L.rec_state, c.outv, T);
    else
        gdn_recurrence_kernel<0><<<dim3(kHv, kGdnRowSplit), 256, 0, stream>>>(
            c.xbar, c.qn, c.kn, c.z, c.beta_log, c.alpha, L.A, L.dt, c.beta, c.decay,
            L.norm, L.rec_state, c.outv, T);
    subprof_end("gdn.rec_core", stream);
    subprof_begin("gdn.rec_epi", stream);
    gdn_epilogue_quant_kernel<false><<<kHv, 128, 0, stream>>>(
        c.outv, c.z, L.norm, T, nullptr, nullptr, nullptr, nullptr, dense.bpack,
        dense.bscale, L.out.I / 32);
    subprof_end("gdn.rec_epi", stream);
    subprof_end("gdn.recurrence", stream);
    if (rollback_save && rollback_Tmax > 0) {
        subprof_begin("gdn.save_rollback", stream);
        gdn_save_rollback_kernel<<<rollback_Tmax * 4, 256, 0, stream>>>(
            c.qkv, c.xbar, c.kn, c.beta, c.decay, T, rollback_Tmax, rollback_save);
        subprof_end("gdn.save_rollback", stream);
    }
    subprof_begin("gdn.out", stream);
    q8_gemm_launch(L.out, T, dense, y, stream);
    subprof_end("gdn.out", stream);
}

void gdn_forward_tree_launch(const GdnLayerGpu& L, const float* x, int T, GdnContext& c,
                             const DenseScratch& dense, float* y, cudaStream_t stream,
                             const TreeMeta* meta_dev, float* tree_rollback_save) {
    subprof_begin("gdn.in_ab", stream);
    launch_gdn_in_ab_dispatch(L, x, T, c, dense, stream);
    subprof_end("gdn.in_ab", stream);
    subprof_begin("gdn.qkvz", stream);
    q8_gemm_packed_qkvz_launch(L.qkvz, kConvDim, kValueDim, c.qkv, c.z, T, dense, stream);
    subprof_end("gdn.qkvz", stream);
    subprof_begin("gdn.conv_l2norm", stream);
    gdn_conv_silu_l2norm_tree_kernel<<<(kConvDim + 127) / 128, 128, 0, stream>>>(
        c.qkv, L.conv, c.xbar, L.conv_state, c.qn, c.kn, meta_dev, T);
    subprof_end("gdn.conv_l2norm", stream);
    subprof_begin("gdn.recurrence", stream);
    subprof_begin("gdn.rec_core", stream);
    {
        const dim3 grid(kHv, kGdnRowSplit);
        switch (T) {
            case 4:
                gdn_recurrence_tree_wy_kernel<4><<<grid, 256, 0, stream>>>(
                    c.xbar, c.qn, c.kn, c.z, c.beta_log, c.alpha, L.A, L.dt, c.beta,
                    c.decay, L.norm, L.rec_state, c.outv, T, meta_dev);
                break;
            case 8:
                gdn_recurrence_tree_wy_kernel<8><<<grid, 256, 0, stream>>>(
                    c.xbar, c.qn, c.kn, c.z, c.beta_log, c.alpha, L.A, L.dt, c.beta,
                    c.decay, L.norm, L.rec_state, c.outv, T, meta_dev);
                break;
            default:  // includes T=16 (generic runtime loops, 0 spills)
                gdn_recurrence_tree_wy_kernel<0><<<grid, 256, 0, stream>>>(
                    c.xbar, c.qn, c.kn, c.z, c.beta_log, c.alpha, L.A, L.dt, c.beta,
                    c.decay, L.norm, L.rec_state, c.outv, T, meta_dev);
                break;
        }
    }
    subprof_end("gdn.rec_core", stream);
    subprof_begin("gdn.rec_epi", stream);
    if (tree_rollback_save) {
        gdn_epilogue_quant_kernel<true><<<kHv, 128, 0, stream>>>(
            c.outv, c.z, L.norm, T, c.qkv, c.beta, c.decay, tree_rollback_save,
            dense.bpack, dense.bscale, L.out.I / 32);
    } else {
        gdn_epilogue_quant_kernel<false><<<kHv, 128, 0, stream>>>(
            c.outv, c.z, L.norm, T, nullptr, nullptr, nullptr, nullptr, dense.bpack,
            dense.bscale, L.out.I / 32);
    }
    subprof_end("gdn.rec_epi", stream);
    subprof_end("gdn.recurrence", stream);
    subprof_begin("gdn.out", stream);
    q8_gemm_launch(L.out, T, dense, y, stream);
    subprof_end("gdn.out", stream);
}

bool gdn_rollback_init(GdnRollbackState& rb, const Qwen4Gpu& gpu, cudaStream_t stream,
                       std::string& err, int max_lin_tokens, int max_tree_nodes) {
    try {
        gdn_rollback_free(rb);
        std::vector<float*> rec_ptrs, conv_ptrs;
        for (int il = 0; il < int(gpu.layers.size()); ++il) {
            if (!gpu.layers[il].is_gdn) continue;
            rec_ptrs.push_back(gpu.layers[il].gdn.rec_state);
            conv_ptrs.push_back(gpu.layers[il].gdn.conv_state);
        }
        const int n = int(rec_ptrs.size());
        if (n <= 0) {
            err = "gdn_rollback_init: no GDN layers";
            return false;
        }
        rb.nlayers = n;
        rb.max_save_T = max_lin_tokens < 0 ? 0 : max_lin_tokens;
        rb.tree_max_nodes = max_tree_nodes < 0 ? 0 : max_tree_nodes;
        const size_t lin_stride = size_t(rb.max_save_T) * kGdnRollbackTokenFloats;
        const size_t tree_stride = size_t(rb.tree_max_nodes) * kGdnTreeSaveFloats;
        rb.layer_stride_floats = lin_stride > tree_stride ? lin_stride : tree_stride;
        std::vector<float*> h_rec = rec_ptrs;
        std::vector<float*> h_conv = conv_ptrs;
        std::vector<float*> h_conv_w;
        for (int il = 0; il < int(gpu.layers.size()); ++il) {
            if (!gpu.layers[il].is_gdn) continue;
            h_conv_w.push_back(gpu.layers[il].gdn.conv);
        }
        GDN_CUDA_TRY(cudaMalloc(&rb.d_rec_ptrs, size_t(n) * sizeof(float*)));
        GDN_CUDA_TRY(cudaMalloc(&rb.d_conv_ptrs, size_t(n) * sizeof(float*)));
        GDN_CUDA_TRY(cudaMalloc(&rb.d_conv_w_ptrs, size_t(n) * sizeof(float*)));
        GDN_CUDA_TRY(cudaMemcpy(rb.d_rec_ptrs, h_rec.data(), size_t(n) * sizeof(float*),
                                cudaMemcpyHostToDevice));
        GDN_CUDA_TRY(cudaMemcpy(rb.d_conv_ptrs, h_conv.data(), size_t(n) * sizeof(float*),
                                cudaMemcpyHostToDevice));
        GDN_CUDA_TRY(cudaMemcpy(rb.d_conv_w_ptrs, h_conv_w.data(), size_t(n) * sizeof(float*),
                                cudaMemcpyHostToDevice));
        // P5B-5: tree mode (max_lin_tokens == 0) uses root-commit rollback and
        // needs no rec/conv snapshot buffers (frees 30 * (524288 + 24576) * 4
        // = 62.8 MiB). Only the legacy linear chain mode allocates them.
        if (rb.max_save_T > 0) {
            GDN_CUDA_TRY(cudaMalloc(&rb.rec_snap, size_t(n) * 32 * 128 * 128 * sizeof(float)));
            GDN_CUDA_TRY(cudaMalloc(&rb.conv_snap, size_t(n) * 24576 * sizeof(float)));
        }
        if (rb.layer_stride_floats > 0)
            GDN_CUDA_TRY(cudaMalloc(&rb.token_save,
                                    size_t(n) * rb.layer_stride_floats * sizeof(float)));
        rb.initialized = true;
        (void)stream;
        return true;
    } catch (const std::exception& ex) {
        err = std::string("gdn_rollback_init: ") + ex.what();
        gdn_rollback_free(rb);
        return false;
    }
}

void gdn_rollback_free(GdnRollbackState& rb) {
    if (rb.d_rec_ptrs) cudaFree(rb.d_rec_ptrs);
    if (rb.d_conv_ptrs) cudaFree(rb.d_conv_ptrs);
    if (rb.d_conv_w_ptrs) cudaFree(rb.d_conv_w_ptrs);
    if (rb.rec_snap) cudaFree(rb.rec_snap);
    if (rb.conv_snap) cudaFree(rb.conv_snap);
    if (rb.token_save && !rb.token_save_overlaid) cudaFree(rb.token_save);
    rb = GdnRollbackState{};
}

void gdn_rollback_snapshot_launch(const GdnRollbackState& rb, cudaStream_t stream) {
    if (!rb.initialized || !rb.rec_snap || !rb.conv_snap) return;
    gdn_rollback_snapshot_kernel<<<rb.nlayers, 1024, 0, stream>>>(
        rb.d_rec_ptrs, rb.d_conv_ptrs, rb.nlayers, rb.rec_snap, rb.conv_snap);
}

void gdn_rollback_restore_launch(const GdnRollbackState& rb, int produced,
                                 cudaStream_t stream) {
    if (!rb.initialized || !rb.rec_snap || !rb.conv_snap) return;
    if (produced < 1) produced = 1;
    if (produced > rb.max_save_T) produced = rb.max_save_T;
    dim3 grid(rb.nlayers, 32);
    gdn_rollback_restore_kernel<<<grid, 1024, 0, stream>>>(
        rb.d_rec_ptrs, rb.d_conv_ptrs, rb.rec_snap, rb.conv_snap, rb.token_save,
        rb.max_save_T, produced);
}

void gdn_rollback_restore_tree_launch(const GdnRollbackState& rb, const RollbackPath& path_in,
                                      cudaStream_t stream) {
    if (!rb.initialized) return;
    RollbackPath path = path_in;
    if (path.produced < 1) path.produced = 1;
    if (path.produced > rb.tree_max_nodes) path.produced = rb.tree_max_nodes;
    // P5B-5 root commit: produced == 1 (k_acc == 0) leaves the already-exact
    // post-root rec_state/conv_state in place; skip the kernel launches.
    if (path.produced <= 1) return;
    dim3 grid(rb.nlayers, 32);
    gdn_rollback_restore_tree_kernel<<<grid, 1024, 0, stream>>>(
        rb.d_rec_ptrs, rb.d_conv_ptrs, rb.d_conv_w_ptrs, rb.token_save,
        rb.layer_stride_floats, path);
    gdn_conv_restore_tree_kernel<<<rb.nlayers, 1024, 0, stream>>>(
        rb.d_conv_ptrs, rb.token_save, rb.layer_stride_floats, path);
}

// ===========================================================================
// Phase 5L-3A: chunk-parallel conv+silu+L2norm prefill kernel
// ===========================================================================
namespace {

// Conv1d (width 4) has taps at x[t-3..t]; tokens are therefore 100% parallel
// once the 3 saved history rows are read. Grid=(64 head groups, ceil(T/16)
// token tiles), 128 threads (one per channel). Each block advances 16 tokens
// for its 128 channels in registers (exact gdn_conv_silu_step order => bit
// identical to the serial kernel), then q/k blocks L2-normalize the 16 token
// rows through shared memory with the exact gdn_l2norm_store double-sum order.
// conv_state tail is written only by tile 0 (the only tile that reads the old
// conv_state for t<3, and it reads before writing => race-free) and is
// bit-identical to the serial chain.
constexpr int kConvTile = 32;

__global__ void __launch_bounds__(128) gdn_conv_silu_l2norm_prefill_kernel(
    const float* __restrict__ qkv, const float* __restrict__ conv_w,
    float* __restrict__ xbar, float* __restrict__ conv_state, float* __restrict__ qn,
    float* __restrict__ kn, int T) {
    __shared__ __align__(16) float s[kConvTile][128];
    const int b = blockIdx.x;  // 0..63 head groups (0..15 q, 16..31 k, 32..63 v)
    const int tile = blockIdx.y;
    const int t0 = tile * kConvTile;
    const int tid = threadIdx.x;
    const int c = b * 128 + tid;
    const float w0 = conv_w[c * 4 + 0];
    const float w1 = conv_w[c * 4 + 1];
    const float w2 = conv_w[c * 4 + 2];
    const float w3 = conv_w[c * 4 + 3];
    float h0, h1, h2;
    if (t0 == 0) {
        h0 = conv_state[c * 3 + 0];
        h1 = conv_state[c * 3 + 1];
        h2 = conv_state[c * 3 + 2];
    } else {
        h0 = qkv[size_t(t0 - 3) * kConvDim + c];
        h1 = qkv[size_t(t0 - 2) * kConvDim + c];
        h2 = qkv[size_t(t0 - 1) * kConvDim + c];
    }
    const int ntok = (T - t0 < kConvTile) ? (T - t0) : kConvTile;
    if (b < 32) {
        if (ntok == kConvTile) {
            float xv[kConvTile];
#pragma unroll
            for (int t = 0; t < kConvTile; ++t)
                xv[t] = qkv[size_t(t0 + t) * kConvDim + c];
            float hh0 = h0, hh1 = h1, hh2 = h2;
#pragma unroll
            for (int t = 0; t < kConvTile; ++t) {
                const float xt = xv[t];
                s[t][tid] = gdn_conv_silu_step(w0, w1, w2, w3, hh0, hh1, hh2, xt);
                hh0 = hh1;
                hh1 = hh2;
                hh2 = xt;
            }
        } else {
            float hh0 = h0, hh1 = h1, hh2 = h2;
            for (int t = 0; t < ntok; ++t) {
                const float xt = qkv[size_t(t0 + t) * kConvDim + c];
                s[t][tid] = gdn_conv_silu_step(w0, w1, w2, w3, hh0, hh1, hh2, xt);
                hh0 = hh1;
                hh1 = hh2;
                hh2 = xt;
            }
        }
        __syncthreads();
        const bool is_k = (b >= 16);
        const int head = is_k ? (b - 16) : b;
        float* out = is_k ? kn : qn;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        for (int t = warp; t < ntok; t += 4)
            gdn_l2norm_store(s[t], out, size_t(t0 + t) * 2048 + size_t(head) * kD, lane);
    } else {
        if (ntok == kConvTile) {
            float xv[kConvTile];
#pragma unroll
            for (int t = 0; t < kConvTile; ++t)
                xv[t] = qkv[size_t(t0 + t) * kConvDim + c];
            float hh0 = h0, hh1 = h1, hh2 = h2;
#pragma unroll
            for (int t = 0; t < kConvTile; ++t) {
                const float xt = xv[t];
                const float y = gdn_conv_silu_step(w0, w1, w2, w3, hh0, hh1, hh2, xt);
                xbar[size_t(t0 + t) * kConvDim + c] = y;
                hh0 = hh1;
                hh1 = hh2;
                hh2 = xt;
            }
        } else {
            float hh0 = h0, hh1 = h1, hh2 = h2;
            for (int t = 0; t < ntok; ++t) {
                const float xt = qkv[size_t(t0 + t) * kConvDim + c];
                xbar[size_t(t0 + t) * kConvDim + c] =
                    gdn_conv_silu_step(w0, w1, w2, w3, hh0, hh1, hh2, xt);
                hh0 = hh1;
                hh1 = hh2;
                hh2 = xt;
            }
        }
    }
    // Final conv_state: logical taps x[T-3], x[T-2], x[T-1] (negative indices
    // read the pre-call conv_state). Only tile 0 writes, after all reads.
    if (tile == 0) {
        float n0, n1, n2;
        if (T >= 3) {
            n0 = qkv[size_t(T - 3) * kConvDim + c];
            n1 = qkv[size_t(T - 2) * kConvDim + c];
            n2 = qkv[size_t(T - 1) * kConvDim + c];
        } else {
            const float o1 = conv_state[c * 3 + 1];
            const float o2 = conv_state[c * 3 + 2];
            if (T == 1) {
                n0 = o1;
                n1 = o2;
                n2 = qkv[c];
            } else {  // T == 2
                n0 = o2;
                n1 = qkv[c];
                n2 = qkv[size_t(1) * kConvDim + c];
            }
        }
        conv_state[c * 3 + 0] = n0;
        conv_state[c * 3 + 1] = n1;
        conv_state[c * 3 + 2] = n2;
    }
}

// ===========================================================================
// Phase 5L-3A: hybrid chunk-16 GDN prefill recurrence (FP32, 0 spills)
// ===========================================================================
//
// Chunk length C=16, 4 value-row blocks per value head (32 value rows/CTA),
// grid = (32 value heads, 4 row blocks) x 256 threads (8 threads per row,
// 16 key dims per thread). State st[16] stays in registers across all chunks.
//
// Recurrence per token t (value head j, state S[128 value rows][128 key dims]):
//   S <- dcy_t * S + delta_t k_t^T,   delta_t = beta_t (v_t - dcy_t S k_t)
//   out_t = Cv * (S q_t)
// Chunk factorization (P_t = prod_{i<=t} dcy_i, KK = K K^T, QK = Q K^T,
// KS_t = S0 k_t, QS_t = S0 q_t, delta_t = post-update delta):
//   L[t][j] = beta_t (P_t/P_j) KK[t][j]   (j < t)
//   rhs_t   = beta_t (v_t - P_t KS_t)
//   delta   = (I + L)^{-1} rhs                     (blocked forward solve)
//   out_t   = P_t QS_t + sum_{j<=t} (P_t/P_j) QK[t][j] delta_j
// State update and output are evaluated in the exact scalar arithmetic order
// of gdn_recurrence_kernel; only the chunk-parallel KS/QK/QS dots and the
// forward solve are re-associated within FP32 (measured relL2 ~1e-7 vs the
// T=16 decode recurrence).

constexpr int kGdnPfMaxT = 512;

// Hybrid v2 GDN chunk-16 kernel:
//  - FP32 chunk-parallel deltas (KK/QK + KS/QS scalar-order dots + forward solve)
//  - exact scalar-order sequential state update in registers
//  - chunk-formula output O = P*QS + G@delta
// Grid (32 heads, 4 row-blocks of 32 value rows), 256 threads (8/row, 16 elem/thread).
__global__ void __launch_bounds__(256, 3) gdn_prefill_hybrid_kernel(
    const float* __restrict__ xbar, const float* __restrict__ qn,
    const float* __restrict__ kn, const float* __restrict__ beta_log,
    const float* __restrict__ alpha, const float* __restrict__ A_arr,
    const float* __restrict__ dt, float* __restrict__ rec_state,
    float* __restrict__ outv, int T) {
    constexpr int kC = 16;
    __shared__ float sk[kC][164];
    __shared__ float sq[kC][164];
    __shared__ float sKD[kC][32];   // KS then delta (per-row disjoint overwrite)
    __shared__ float sQS[kC][32];
    __shared__ float sL[kC][16];
    __shared__ float sG[kC][16];
    __shared__ float sbeta[kC], sdcy[kC], sP[kC];

    const int j = blockIdx.x;
    const int rb = blockIdx.y;
    const int tid = threadIdx.x;
    const int row = tid >> 3;
    const int sub = tid & 7;
    const int rowbase = rb * 32;
    const int grow = rowbase + row;
    const int colbase = sub << 4;
    const int ihead = j >> 1;
    const float Aj = A_arr[j];
    const float dtj = dt[j];
    float* gstate = rec_state + size_t(j) * kD * kD;

    float st[16];
    {
        const float* growp = gstate + size_t(grow) * kD + colbase;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float4 v = *reinterpret_cast<const float4*>(growp + k * 4);
            st[4 * k + 0] = v.x; st[4 * k + 1] = v.y;
            st[4 * k + 2] = v.z; st[4 * k + 3] = v.w;
        }
    }

    const int nchunks = (T + kC - 1) / kC;
    for (int ck = 0; ck < nchunks; ++ck) {
        const int t0 = ck * kC;
        const int valid = (T - t0 < kC) ? (T - t0) : kC;

        // Load K/Q rows for this head into padded smem (2 float4 per array/thread).
        {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int idx = tid + p * 256;
                const int t = idx >> 5;
                const int c4 = (idx & 31) << 2;
                float4 kv = make_float4(0.f, 0.f, 0.f, 0.f);
                float4 qv = kv;
                if (t < valid) {
                    const size_t off = size_t(t0 + t) * 2048 + size_t(ihead) * kD + c4;
                    kv = *reinterpret_cast<const float4*>(kn + off);
                    qv = *reinterpret_cast<const float4*>(qn + off);
                }
                const int dst = (c4 >> 4) * 20 + (c4 & 15);
                *reinterpret_cast<float4*>(&sk[t][dst]) = kv;
                *reinterpret_cast<float4*>(&sq[t][dst]) = qv;
            }
        }
        if (tid < 32) {
            if (tid < kC) {
                float bta = 0.f, gam = 0.f;
                if (tid < valid) {
                    const float b = beta_log[size_t(t0 + tid) * 32 + j];
                    bta = 1.0f / (1.0f + expf(-b));
                    const float x = alpha[size_t(t0 + tid) * 32 + j] + dtj;
                    const float spv = x > 20.0f ? x : log1pf(expf(x));
                    gam = spv * Aj;
                }
                sbeta[tid] = bta;
                sdcy[tid] = expf(gam);
            }
            __syncwarp();
            if (tid == 0) {
                float pr = 1.f;
                for (int t = 0; t < kC; ++t) {
                    pr *= sdcy[t];
                    sP[t] = pr;
                }
            }
        }
        __syncthreads();

        // Phase 1: KK / QK dots (256 threads, one 128-key dot each).
        {
            int dt_t, dt_jj, dt_kind;
            if (tid < 136) {
                int p = tid, t = 0;
                while (p > t) { p -= (t + 1); ++t; }
                dt_t = t; dt_jj = p; dt_kind = 0;
            } else {
                int p = tid - 136, t = 1;
                while (p >= t) { p -= t; ++t; }
                dt_t = t; dt_jj = p; dt_kind = 1;
            }
            const int ta = dt_t, tj = dt_jj;
            const float* pa = (dt_kind == 0 ? &sq[ta][0] : &sk[ta][0]);
            const float* pb = &sk[tj][0];
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const float* ra = pa + s * 20;
                const float* rb2 = pb + s * 20;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float4 va = *reinterpret_cast<const float4*>(ra + i * 4);
                    const float4 vb = *reinterpret_cast<const float4*>(rb2 + i * 4);
                    a0 = fmaf(va.x, vb.x, a0);
                    a1 = fmaf(va.y, vb.y, a1);
                    a2 = fmaf(va.z, vb.z, a2);
                    a3 = fmaf(va.w, vb.w, a3);
                }
            }
            const float dot = (a0 + a1) + (a2 + a3);
            float ratio = 1.f;
            for (int i = tj + 1; i <= ta; ++i) ratio *= sdcy[i];
            if (dt_kind == 0) sG[ta][tj] = ratio * dot;
            else sL[ta][tj] = sbeta[ta] * ratio * dot;
        }

        // Phase 2: KS and QS (scalar-order 8x16 dots), unrolled over tokens.
        {
#pragma unroll
            for (int t = 0; t < kC; ++t) {
                const float* kp = &sk[t][sub * 20];
                float acc = 0.f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float4 kv = *reinterpret_cast<const float4*>(kp + i * 4);
                    acc = fmaf(st[4 * i + 0], kv.x, acc);
                    acc = fmaf(st[4 * i + 1], kv.y, acc);
                    acc = fmaf(st[4 * i + 2], kv.z, acc);
                    acc = fmaf(st[4 * i + 3], kv.w, acc);
                }
                acc += __shfl_xor_sync(0xffffffffu, acc, 1);
                acc += __shfl_xor_sync(0xffffffffu, acc, 2);
                acc += __shfl_xor_sync(0xffffffffu, acc, 4);
                if (sub == 0) sKD[t][row] = acc;
            }
#pragma unroll
            for (int t = 0; t < kC; ++t) {
                const float* qp = &sq[t][sub * 20];
                float acc = 0.f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float4 qv = *reinterpret_cast<const float4*>(qp + i * 4);
                    acc = fmaf(st[4 * i + 0], qv.x, acc);
                    acc = fmaf(st[4 * i + 1], qv.y, acc);
                    acc = fmaf(st[4 * i + 2], qv.z, acc);
                    acc = fmaf(st[4 * i + 3], qv.w, acc);
                }
                acc += __shfl_xor_sync(0xffffffffu, acc, 1);
                acc += __shfl_xor_sync(0xffffffffu, acc, 2);
                acc += __shfl_xor_sync(0xffffffffu, acc, 4);
                if (sub == 0) sQS[t][row] = acc;
            }
        }
        __syncthreads();

        // Phase 3: blocked forward solve for delta (32 rows; overwrite sKD
        // in place). Two 8-token blocks so only 8 delta values are live in
        // registers at a time (0 spills) with the exact v2 FMA order.
        if (tid < 32) {
            const int r = tid;
            float d0[kC / 2];
#pragma unroll
            for (int t = 0; t < kC / 2; ++t) {
                float v = 0.f;
                if (t < valid)
                    v = xbar[size_t(t0 + t) * kConvDim + 4096 + size_t(j) * kD + rowbase + r];
                d0[t] = sbeta[t] * fmaf(-sP[t], sKD[t][r], v);
            }
#pragma unroll
            for (int t = 1; t < kC / 2; ++t) {
#pragma unroll
                for (int jj = 0; jj < t; ++jj) d0[t] = fmaf(-sL[t][jj], d0[jj], d0[t]);
            }
#pragma unroll
            for (int t = 0; t < kC / 2; ++t) sKD[t][r] = d0[t];
            float d1[kC / 2];
#pragma unroll
            for (int u = 0; u < kC / 2; ++u) {
                const int t = kC / 2 + u;
                float v = 0.f;
                if (t < valid)
                    v = xbar[size_t(t0 + t) * kConvDim + 4096 + size_t(j) * kD + rowbase + r];
                d1[u] = sbeta[t] * fmaf(-sP[t], sKD[t][r], v);
            }
#pragma unroll
            for (int jj = 0; jj < kC / 2; ++jj) {
                const float dj = sKD[jj][r];
#pragma unroll
                for (int u = 0; u < kC / 2; ++u)
                    d1[u] = fmaf(-sL[kC / 2 + u][jj], dj, d1[u]);
            }
#pragma unroll
            for (int u = 0; u < kC / 2; ++u) {
                const int t = kC / 2 + u;
#pragma unroll
                for (int jj = kC / 2; jj < t; ++jj)
                    d1[u] = fmaf(-sL[t][jj], d1[jj - kC / 2], d1[u]);
            }
#pragma unroll
            for (int u = 0; u < kC / 2; ++u) sKD[kC / 2 + u][r] = d1[u];
        }
        __syncthreads();

        // Phase 4: sequential state update (exact scalar order).
        {
            const int r = tid >> 3;
            const int sb = tid & 7;
#pragma unroll 1
            for (int t = 0; t < kC; ++t) {
                const float dcy = sdcy[t];
                const float del = sKD[t][r];
                const float* kp = &sk[t][sb * 20];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float4 kv = *reinterpret_cast<const float4*>(kp + i * 4);
                    st[4 * i + 0] = fmaf(kv.x, del, st[4 * i + 0] * dcy);
                    st[4 * i + 1] = fmaf(kv.y, del, st[4 * i + 1] * dcy);
                    st[4 * i + 2] = fmaf(kv.z, del, st[4 * i + 2] * dcy);
                    st[4 * i + 3] = fmaf(kv.w, del, st[4 * i + 3] * dcy);
                }
            }
        }

        // Phase 5: output O = P*QS + G@delta (warp owns 2 tokens, lane = row).
        {
            const int w = tid >> 5;
            const int lane = tid & 31;
            const int ta = 2 * w;
            const int tb = ta + 1;
            float oa = sP[ta] * sQS[ta][lane];
            float ob = sP[tb] * sQS[tb][lane];
            const float* ga = sG[ta];
            const float* gb = sG[tb];
#pragma unroll 1
            for (int jj = 0; jj <= tb; ++jj) {
                const float del = sKD[jj][lane];
                ob = fmaf(gb[jj], del, ob);
                if (jj <= ta) oa = fmaf(ga[jj], del, oa);
            }
            if (ta < valid)
                outv[size_t(t0 + ta) * kValueDim + size_t(j) * kD + rowbase + lane] = oa * kCv;
            if (tb < valid)
                outv[size_t(t0 + tb) * kValueDim + size_t(j) * kD + rowbase + lane] = ob * kCv;
        }
        __syncthreads();
    }
    // Store state back.
    {
        float* growp = gstate + size_t(grow) * kD + colbase;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            *reinterpret_cast<float4*>(growp + k * 4) =
                make_float4(st[4 * k + 0], st[4 * k + 1], st[4 * k + 2], st[4 * k + 3]);
        }
    }
}

// Phase 8D (O5): 2-value-row-per-thread GDN prefill hybrid kernel. Grid
// (32 heads, 2 row-blocks of 64 value rows), 256 threads. Each thread holds
// st0/st1 for rows (row, row+32) and reuses each shared K/Q float4 load for
// both rows (halves shared-memory traffic; per-row arithmetic order is
// bit-identical to gdn_prefill_hybrid_kernel).
__global__ void __launch_bounds__(256, 2) gdn_prefill_hybrid2_kernel(
    const float* __restrict__ xbar, const float* __restrict__ qn,
    const float* __restrict__ kn, const float* __restrict__ beta_log,
    const float* __restrict__ alpha, const float* __restrict__ A_arr,
    const float* __restrict__ dt, float* __restrict__ rec_state,
    float* __restrict__ outv, int T) {
    constexpr int kC = 16;
    __shared__ float sk[kC][164];
    __shared__ float sq[kC][164];
    __shared__ float sKD[kC][64];
    __shared__ float sQS[kC][64];
    __shared__ float sL[kC][16];
    __shared__ float sG[kC][16];
    __shared__ float sbeta[kC], sdcy[kC], sP[kC];

    const int j = blockIdx.x;
    const int rb = blockIdx.y;  // 0..1 -> rows [rb*64, rb*64+64)
    const int tid = threadIdx.x;
    const int row = tid >> 3;   // 0..31
    const int sub = tid & 7;
    const int rowbase = rb * 64;
    const int grow0 = rowbase + row;
    const int grow1 = grow0 + 32;
    const int colbase = sub << 4;
    const int ihead = j >> 1;
    const float Aj = A_arr[j];
    const float dtj = dt[j];
    float* gstate = rec_state + size_t(j) * kD * kD;

    float st0[16], st1[16];
    {
        const float* gp0 = gstate + size_t(grow0) * kD + colbase;
        const float* gp1 = gstate + size_t(grow1) * kD + colbase;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float4 v0 = *reinterpret_cast<const float4*>(gp0 + k * 4);
            const float4 v1 = *reinterpret_cast<const float4*>(gp1 + k * 4);
            st0[4 * k + 0] = v0.x; st0[4 * k + 1] = v0.y;
            st0[4 * k + 2] = v0.z; st0[4 * k + 3] = v0.w;
            st1[4 * k + 0] = v1.x; st1[4 * k + 1] = v1.y;
            st1[4 * k + 2] = v1.z; st1[4 * k + 3] = v1.w;
        }
    }

    const int nchunks = (T + kC - 1) / kC;
    for (int ck = 0; ck < nchunks; ++ck) {
        const int t0 = ck * kC;
        const int valid = (T - t0 < kC) ? (T - t0) : kC;
        {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int idx = tid + p * 256;
                const int t = idx >> 5;
                const int c4 = (idx & 31) << 2;
                float4 kv = make_float4(0.f, 0.f, 0.f, 0.f);
                float4 qv = kv;
                if (t < valid) {
                    const size_t off = size_t(t0 + t) * 2048 + size_t(ihead) * kD + c4;
                    kv = *reinterpret_cast<const float4*>(kn + off);
                    qv = *reinterpret_cast<const float4*>(qn + off);
                }
                const int dst = (c4 >> 4) * 20 + (c4 & 15);
                *reinterpret_cast<float4*>(&sk[t][dst]) = kv;
                *reinterpret_cast<float4*>(&sq[t][dst]) = qv;
            }
        }
        if (tid < 32) {
            if (tid < kC) {
                float bta = 0.f, gam = 0.f;
                if (tid < valid) {
                    const float b = beta_log[size_t(t0 + tid) * 32 + j];
                    bta = 1.0f / (1.0f + expf(-b));
                    const float x = alpha[size_t(t0 + tid) * 32 + j] + dtj;
                    const float spv = x > 20.0f ? x : log1pf(expf(x));
                    gam = spv * Aj;
                }
                sbeta[tid] = bta;
                sdcy[tid] = expf(gam);
            }
            __syncwarp();
            if (tid == 0) {
                float pr = 1.f;
                for (int t = 0; t < kC; ++t) {
                    pr *= sdcy[t];
                    sP[t] = pr;
                }
            }
        }
        __syncthreads();
        // Phase 1: KK / QK dots (identical to single-row kernel).
        {
            int dt_t, dt_jj, dt_kind;
            if (tid < 136) {
                int p = tid, t = 0;
                while (p > t) { p -= (t + 1); ++t; }
                dt_t = t; dt_jj = p; dt_kind = 0;
            } else {
                int p = tid - 136, t = 1;
                while (p >= t) { p -= t; ++t; }
                dt_t = t; dt_jj = p; dt_kind = 1;
            }
            const int ta = dt_t, tj = dt_jj;
            const float* pa = (dt_kind == 0 ? &sq[ta][0] : &sk[ta][0]);
            const float* pb = &sk[tj][0];
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const float* ra = pa + s * 20;
                const float* rb2 = pb + s * 20;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float4 va = *reinterpret_cast<const float4*>(ra + i * 4);
                    const float4 vb = *reinterpret_cast<const float4*>(rb2 + i * 4);
                    a0 = fmaf(va.x, vb.x, a0);
                    a1 = fmaf(va.y, vb.y, a1);
                    a2 = fmaf(va.z, vb.z, a2);
                    a3 = fmaf(va.w, vb.w, a3);
                }
            }
            const float dot = (a0 + a1) + (a2 + a3);
            float ratio = 1.f;
            for (int i = tj + 1; i <= ta; ++i) ratio *= sdcy[i];
            if (dt_kind == 0) sG[ta][tj] = ratio * dot;
            else sL[ta][tj] = sbeta[ta] * ratio * dot;
        }
        // Phase 2: KS and QS for both rows per shared load.
        {
#pragma unroll
            for (int t = 0; t < kC; ++t) {
                const float* kp = &sk[t][sub * 20];
                float acc0 = 0.f, acc1 = 0.f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float4 kv = *reinterpret_cast<const float4*>(kp + i * 4);
                    acc0 = fmaf(st0[4 * i + 0], kv.x, acc0);
                    acc0 = fmaf(st0[4 * i + 1], kv.y, acc0);
                    acc0 = fmaf(st0[4 * i + 2], kv.z, acc0);
                    acc0 = fmaf(st0[4 * i + 3], kv.w, acc0);
                    acc1 = fmaf(st1[4 * i + 0], kv.x, acc1);
                    acc1 = fmaf(st1[4 * i + 1], kv.y, acc1);
                    acc1 = fmaf(st1[4 * i + 2], kv.z, acc1);
                    acc1 = fmaf(st1[4 * i + 3], kv.w, acc1);
                }
                acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
                acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
                acc0 += __shfl_xor_sync(0xffffffffu, acc0, 4);
                acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
                acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
                acc1 += __shfl_xor_sync(0xffffffffu, acc1, 4);
                if (sub == 0) {
                    sKD[t][row] = acc0;
                    sKD[t][row + 32] = acc1;
                }
            }
#pragma unroll
            for (int t = 0; t < kC; ++t) {
                const float* qp = &sq[t][sub * 20];
                float acc0 = 0.f, acc1 = 0.f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float4 qv = *reinterpret_cast<const float4*>(qp + i * 4);
                    acc0 = fmaf(st0[4 * i + 0], qv.x, acc0);
                    acc0 = fmaf(st0[4 * i + 1], qv.y, acc0);
                    acc0 = fmaf(st0[4 * i + 2], qv.z, acc0);
                    acc0 = fmaf(st0[4 * i + 3], qv.w, acc0);
                    acc1 = fmaf(st1[4 * i + 0], qv.x, acc1);
                    acc1 = fmaf(st1[4 * i + 1], qv.y, acc1);
                    acc1 = fmaf(st1[4 * i + 2], qv.z, acc1);
                    acc1 = fmaf(st1[4 * i + 3], qv.w, acc1);
                }
                acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
                acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
                acc0 += __shfl_xor_sync(0xffffffffu, acc0, 4);
                acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
                acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
                acc1 += __shfl_xor_sync(0xffffffffu, acc1, 4);
                if (sub == 0) {
                    sQS[t][row] = acc0;
                    sQS[t][row + 32] = acc1;
                }
            }
        }
        __syncthreads();
        // Phase 3: blocked forward solve for all 64 rows (two warps).
        if (tid < 64) {
            const int r = tid;
            float d0[kC / 2];
#pragma unroll
            for (int t = 0; t < kC / 2; ++t) {
                float v = 0.f;
                if (t < valid)
                    v = xbar[size_t(t0 + t) * kConvDim + 4096 + size_t(j) * kD + rowbase + r];
                d0[t] = sbeta[t] * fmaf(-sP[t], sKD[t][r], v);
            }
#pragma unroll
            for (int t = 1; t < kC / 2; ++t) {
#pragma unroll
                for (int jj = 0; jj < t; ++jj) d0[t] = fmaf(-sL[t][jj], d0[jj], d0[t]);
            }
#pragma unroll
            for (int t = 0; t < kC / 2; ++t) sKD[t][r] = d0[t];
            float d1[kC / 2];
#pragma unroll
            for (int u = 0; u < kC / 2; ++u) {
                const int t = kC / 2 + u;
                float v = 0.f;
                if (t < valid)
                    v = xbar[size_t(t0 + t) * kConvDim + 4096 + size_t(j) * kD + rowbase + r];
                d1[u] = sbeta[t] * fmaf(-sP[t], sKD[t][r], v);
            }
#pragma unroll
            for (int jj = 0; jj < kC / 2; ++jj) {
                const float dj = sKD[jj][r];
#pragma unroll
                for (int u = 0; u < kC / 2; ++u)
                    d1[u] = fmaf(-sL[kC / 2 + u][jj], dj, d1[u]);
            }
#pragma unroll
            for (int u = 0; u < kC / 2; ++u) {
                const int t = kC / 2 + u;
#pragma unroll
                for (int jj = kC / 2; jj < t; ++jj)
                    d1[u] = fmaf(-sL[t][jj], d1[jj - kC / 2], d1[u]);
            }
#pragma unroll
            for (int u = 0; u < kC / 2; ++u) sKD[kC / 2 + u][r] = d1[u];
        }
        __syncthreads();
        // Phase 4: sequential state update for both rows (same per-row order).
        {
#pragma unroll 1
            for (int t = 0; t < kC; ++t) {
                const float dcy = sdcy[t];
                const float del0 = sKD[t][row];
                const float del1 = sKD[t][row + 32];
                const float* kp = &sk[t][sub * 20];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float4 kv = *reinterpret_cast<const float4*>(kp + i * 4);
                    st0[4 * i + 0] = fmaf(kv.x, del0, st0[4 * i + 0] * dcy);
                    st0[4 * i + 1] = fmaf(kv.y, del0, st0[4 * i + 1] * dcy);
                    st0[4 * i + 2] = fmaf(kv.z, del0, st0[4 * i + 2] * dcy);
                    st0[4 * i + 3] = fmaf(kv.w, del0, st0[4 * i + 3] * dcy);
                    st1[4 * i + 0] = fmaf(kv.x, del1, st1[4 * i + 0] * dcy);
                    st1[4 * i + 1] = fmaf(kv.y, del1, st1[4 * i + 1] * dcy);
                    st1[4 * i + 2] = fmaf(kv.z, del1, st1[4 * i + 2] * dcy);
                    st1[4 * i + 3] = fmaf(kv.w, del1, st1[4 * i + 3] * dcy);
                }
            }
        }
        // Phase 5: outputs for both rows per lane.
        {
            const int w = tid >> 5;
            const int lane = tid & 31;
            const int ta = 2 * w;
            const int tb = ta + 1;
            const float* ga = sG[ta];
            const float* gb = sG[tb];
            float oa0 = sP[ta] * sQS[ta][lane];
            float ob0 = sP[tb] * sQS[tb][lane];
            float oa1 = sP[ta] * sQS[ta][lane + 32];
            float ob1 = sP[tb] * sQS[tb][lane + 32];
#pragma unroll 1
            for (int jj = 0; jj <= tb; ++jj) {
                const float dl0 = sKD[jj][lane];
                const float dl1 = sKD[jj][lane + 32];
                ob0 = fmaf(gb[jj], dl0, ob0);
                ob1 = fmaf(gb[jj], dl1, ob1);
                if (jj <= ta) {
                    oa0 = fmaf(ga[jj], dl0, oa0);
                    oa1 = fmaf(ga[jj], dl1, oa1);
                }
            }
            const size_t obase = size_t(j) * kD + rowbase;
            if (ta < valid) {
                outv[size_t(t0 + ta) * kValueDim + obase + lane] = oa0 * kCv;
                outv[size_t(t0 + ta) * kValueDim + obase + lane + 32] = oa1 * kCv;
            }
            if (tb < valid) {
                outv[size_t(t0 + tb) * kValueDim + obase + lane] = ob0 * kCv;
                outv[size_t(t0 + tb) * kValueDim + obase + lane + 32] = ob1 * kCv;
            }
        }
        __syncthreads();
    }
    {
        float* gp0 = gstate + size_t(grow0) * kD + colbase;
        float* gp1 = gstate + size_t(grow1) * kD + colbase;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            *reinterpret_cast<float4*>(gp0 + k * 4) =
                make_float4(st0[4 * k + 0], st0[4 * k + 1], st0[4 * k + 2], st0[4 * k + 3]);
            *reinterpret_cast<float4*>(gp1 + k * 4) =
                make_float4(st1[4 * k + 0], st1[4 * k + 1], st1[4 * k + 2], st1[4 * k + 3]);
        }
    }
}

// Phase 13H: per-(head, chunk) precompute. The old hybrid3 kernel's phase 1
// (KK/QK dots + beta/dcy/P transendentals) depended only on head j and chunk,
// so all three row-block CTAs recomputed it identically. This kernel computes
// it once per (head, chunk) with the exact same per-thread 4-accumulator dot
// order, ratio loop and expf/log1pf expressions (bit-identical), storing into
// scratch[head][chunk][560]:
//   [0..255]   L[16][16] row-major (lower triangle jj<t used)
//   [256..511] G[16][16] row-major (jj<=t used)
//   [512..527] sbeta[16], [528..543] sdcy[16], [544..559] sP[16]
__global__ void __launch_bounds__(256) gdn_prefill_prep_kernel(
    const float* __restrict__ qn, const float* __restrict__ kn,
    const float* __restrict__ beta_log, const float* __restrict__ alpha,
    const float* __restrict__ A_arr, const float* __restrict__ dt,
    float* __restrict__ scr, int T) {
    constexpr int kC = 16;
    __shared__ float sk[kC][164];
    __shared__ float sq[kC][164];
    __shared__ float sbeta[2][kC], sdcy[2][kC], sP[2][kC];
    const int ih = blockIdx.x;  // head pair: j0=2*ih, j1=2*ih+1 share q/k head ih
    const int ck = blockIdx.y;
    const int nchunks = gridDim.y;
    const int t0 = ck * kC;
    const int valid = (T - t0 < kC) ? (T - t0) : kC;
    const int tid = threadIdx.x;
    const int ihead = ih;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int idx = tid + p * 256;
        const int t = idx >> 5;
        const int c4 = (idx & 31) << 2;
        float4 kv = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 qv = kv;
        if (t < valid) {
            const size_t off = size_t(t0 + t) * 2048 + size_t(ihead) * kD + c4;
            kv = *reinterpret_cast<const float4*>(kn + off);
            qv = *reinterpret_cast<const float4*>(qn + off);
        }
        const int dst = (c4 >> 4) * 20 + (c4 & 15);
        *reinterpret_cast<float4*>(&sk[t][dst]) = kv;
        *reinterpret_cast<float4*>(&sq[t][dst]) = qv;
    }
    if (tid < 32) {
        const int hj = tid >> 4;
        const int t = tid & 15;
        const int j = 2 * ih + hj;
        float bta = 0.f, gam = 0.f;
        if (t < valid) {
            const float b = beta_log[size_t(t0 + t) * 32 + j];
            bta = 1.0f / (1.0f + expf(-b));
            const float x = alpha[size_t(t0 + t) * 32 + j] + dt[j];
            const float spv = x > 20.0f ? x : log1pf(expf(x));
            gam = spv * A_arr[j];
        }
        sbeta[hj][t] = bta;
        sdcy[hj][t] = expf(gam);
        __syncwarp();
        if (tid == 0) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float pr = 1.f;
                for (int tt = 0; tt < kC; ++tt) {
                    pr *= sdcy[h][tt];
                    sP[h][tt] = pr;
                }
            }
        }
    }
    __syncthreads();
    const int task = tid;
    int dt_t, dt_jj, dt_kind;
    if (task < 136) {
        int p = task, t = 0;
        while (p > t) { p -= (t + 1); ++t; }
        dt_t = t; dt_jj = p; dt_kind = 0;
    } else {
        int p = task - 136, t = 1;
        while (p >= t) { p -= t; ++t; }
        dt_t = t; dt_jj = p; dt_kind = 1;
    }
    const int ta = dt_t, tj = dt_jj;
    const float* pa = (dt_kind == 0 ? &sq[ta][0] : &sk[ta][0]);
    const float* pb = &sk[tj][0];
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        const float* ra = pa + s * 20;
        const float* rb2 = pb + s * 20;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 va = *reinterpret_cast<const float4*>(ra + i * 4);
            const float4 vb = *reinterpret_cast<const float4*>(rb2 + i * 4);
            a0 = fmaf(va.x, vb.x, a0);
            a1 = fmaf(va.y, vb.y, a1);
            a2 = fmaf(va.z, vb.z, a2);
            a3 = fmaf(va.w, vb.w, a3);
        }
    }
    const float dot = (a0 + a1) + (a2 + a3);
    float* sp0 = scr + (size_t(2 * ih) * nchunks + ck) * 560;
    float* sp1 = sp0 + size_t(nchunks) * 560;
    {
        float r0 = 1.f, r1 = 1.f;
        for (int i = tj + 1; i <= ta; ++i) {
            r0 *= sdcy[0][i];
            r1 *= sdcy[1][i];
        }
        if (dt_kind == 0) {
            sp0[256 + ta * 16 + tj] = r0 * dot;
            sp1[256 + ta * 16 + tj] = r1 * dot;
        } else {
            sp0[ta * 16 + tj] = sbeta[0][ta] * r0 * dot;
            sp1[ta * 16 + tj] = sbeta[1][ta] * r1 * dot;
        }
    }
    if (tid < 16) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float* sp = (h == 0) ? sp0 : sp1;
            sp[512 + tid] = sbeta[h][tid];
            sp[528 + tid] = sdcy[h][tid];
            sp[544 + tid] = sP[h][tid];
        }
    }
}

// Phase 13O: async K/Q + factor prefetch helpers for hybrid4 (cp.async sm_86).
__device__ __forceinline__ void gdn_cp_async16(void* smem_dst, const void* gmem_src,
                                                int src_bytes) {
    const unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_src), "r"(src_bytes));
}
__device__ __forceinline__ void gdn_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}
__device__ __forceinline__ void gdn_cp_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}
__device__ __forceinline__ void gdn_load_kq_async(
    float (*sk)[164], float (*sq)[164], const float* __restrict__ kn,
    const float* __restrict__ qn, int ihead, int t0, int valid, int tid,
    bool do_k, bool do_q) {
#pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int idx = tid + p * 192;
        if (idx < 512) {
            const int t = idx >> 5;
            const int c4 = (idx & 31) << 2;
            const int dst = (c4 >> 4) * 20 + (c4 & 15);
            const int bytes = (t < valid) ? 16 : 0;
            const size_t off = size_t(t0 + t) * 2048 + size_t(ihead) * kD + c4;
            if (do_k) {
                const float* src = (t < valid) ? (kn + off) : kn;
                gdn_cp_async16(&sk[t][dst], src, bytes);
            }
            if (do_q) {
                const float* src = (t < valid) ? (qn + off) : qn;
                gdn_cp_async16(&sq[t][dst], src, bytes);
            }
        }
    }
}
__device__ __forceinline__ void gdn_load_fac_async(
    float* fdst, const float* __restrict__ scr, int j, int ck, int nchunks, int tid) {
    const float* sp = scr + (size_t(j) * nchunks + ck) * 560;
    if (tid < 140) gdn_cp_async16(fdst + tid * 4, sp + tid * 4, 16);
}

// Phase 13O: 3-row-block recurrence kernel with cp.async pipelining. Factors
// for chunk ck+1 prefetch into a double-buffered slot at chunk start, Q
// prefetches into sq right after phase 2 (sq dead), K prefetches into sk after
// phase 4 (after a barrier), overlapping the next chunk's global loads with
// phase 5. Arithmetic is identical to hybrid3/hybrid2 (bit-exact).
__global__ void __launch_bounds__(192, 2) gdn_prefill_hybrid4_kernel(
    const float* __restrict__ xbar, const float* __restrict__ qn,
    const float* __restrict__ kn, const float* __restrict__ scr,
    float* __restrict__ rec_state, float* __restrict__ outv, int T) {
    constexpr int kC = 16;
    constexpr int kBlockRows = 44;
    constexpr int kPadRows = 48;
    __shared__ float sk[kC][164];
    __shared__ float sq[kC][164];
    __shared__ float sKD[kC][kPadRows];
    __shared__ float sQS[kC][kPadRows];
    __shared__ __align__(16) float sFac[2][560];
    const int j = blockIdx.x;
    const int rb = blockIdx.y;
    const int tid = threadIdx.x;
    const int pair = tid >> 3;
    const int sub = tid & 7;
    const int rowbase = rb * kBlockRows;
    const int nrows = (128 - rowbase < kBlockRows) ? (128 - rowbase) : kBlockRows;
    const int lrow0 = pair * 2;
    const int lrow1 = lrow0 + 1;
    const int grow0 = rowbase + lrow0;
    const int grow1 = rowbase + lrow1;
    const int colbase = sub << 4;
    const int ihead = j >> 1;
    const int nchunks = (T + kC - 1) / kC;
    float* gstate = rec_state + size_t(j) * kD * kD;

    float st0[16], st1[16];
    {
        const bool ok0 = lrow0 < nrows;
        const bool ok1 = lrow1 < nrows;
        const float* gp0 = gstate + size_t(ok0 ? grow0 : rowbase) * kD + colbase;
        const float* gp1 = gstate + size_t(ok1 ? grow1 : rowbase) * kD + colbase;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float4 v0 = *reinterpret_cast<const float4*>(gp0 + k * 4);
            const float4 v1 = ok1 ? *reinterpret_cast<const float4*>(gp1 + k * 4)
                                  : make_float4(0.f, 0.f, 0.f, 0.f);
            st0[4 * k + 0] = v0.x; st0[4 * k + 1] = v0.y;
            st0[4 * k + 2] = v0.z; st0[4 * k + 3] = v0.w;
            st1[4 * k + 0] = v1.x; st1[4 * k + 1] = v1.y;
            st1[4 * k + 2] = v1.z; st1[4 * k + 3] = v1.w;
        }
        if (!ok0) {
#pragma unroll
            for (int i = 0; i < 16; ++i) st0[i] = 0.f;
        }
    }

    // Prologue: load chunk 0 K/Q and factors.
    {
        const int valid0 = (T < kC) ? T : kC;
        gdn_load_kq_async(sk, sq, kn, qn, ihead, 0, valid0, tid, true, true);
        gdn_load_fac_async(&sFac[0][0], scr, j, 0, nchunks, tid);
        gdn_cp_commit();
        gdn_cp_wait_all();
        __syncthreads();
    }

    for (int ck = 0; ck < nchunks; ++ck) {
        const int t0 = ck * kC;
        const int valid = (T - t0 < kC) ? (T - t0) : kC;
        const int fcur = ck & 1;
        const int fnext = fcur ^ 1;
        const float (*sL)[16] = reinterpret_cast<const float (*)[16]>(&sFac[fcur][0]);
        const float (*sG)[16] = reinterpret_cast<const float (*)[16]>(&sFac[fcur][256]);
        const float* sbeta = &sFac[fcur][512];
        const float* sdcy = &sFac[fcur][528];
        const float* sP = &sFac[fcur][544];
        const bool nxt = (ck + 1 < nchunks);
        const int t1 = t0 + kC;
        const int valid1 = (T - t1 < kC) ? (T - t1) : kC;
        if (nxt) {
            gdn_load_fac_async(&sFac[fnext][0], scr, j, ck + 1, nchunks, tid);
            gdn_cp_commit();
        }
        // Prefetch this chunk's xbar rows for phase 3 now so the 16 global
        // loads overlap with phase 2 instead of stalling phase 3.
        float xv_pf[kC];
        if (tid < nrows) {
#pragma unroll
            for (int t = 0; t < kC; ++t) {
                xv_pf[t] = 0.f;
                if (t < valid)
                    xv_pf[t] = xbar[size_t(t0 + t) * kConvDim + 4096 + size_t(j) * kD + rowbase + tid];
            }
        }

        // Phase 2: KS and QS for both rows per shared load.
        {
#pragma unroll
            for (int t = 0; t < kC; ++t) {
                const float* kp = &sk[t][sub * 20];
                float acc0 = 0.f, acc1 = 0.f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float4 kv = *reinterpret_cast<const float4*>(kp + i * 4);
                    acc0 = fmaf(st0[4 * i + 0], kv.x, acc0);
                    acc0 = fmaf(st0[4 * i + 1], kv.y, acc0);
                    acc0 = fmaf(st0[4 * i + 2], kv.z, acc0);
                    acc0 = fmaf(st0[4 * i + 3], kv.w, acc0);
                    acc1 = fmaf(st1[4 * i + 0], kv.x, acc1);
                    acc1 = fmaf(st1[4 * i + 1], kv.y, acc1);
                    acc1 = fmaf(st1[4 * i + 2], kv.z, acc1);
                    acc1 = fmaf(st1[4 * i + 3], kv.w, acc1);
                }
                acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
                acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
                acc0 += __shfl_xor_sync(0xffffffffu, acc0, 4);
                acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
                acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
                acc1 += __shfl_xor_sync(0xffffffffu, acc1, 4);
                if (sub == 0) {
                    sKD[t][lrow0] = acc0;
                    sKD[t][lrow1] = acc1;
                }
            }
#pragma unroll
            for (int t = 0; t < kC; ++t) {
                const float* qp = &sq[t][sub * 20];
                float acc0 = 0.f, acc1 = 0.f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float4 qv = *reinterpret_cast<const float4*>(qp + i * 4);
                    acc0 = fmaf(st0[4 * i + 0], qv.x, acc0);
                    acc0 = fmaf(st0[4 * i + 1], qv.y, acc0);
                    acc0 = fmaf(st0[4 * i + 2], qv.z, acc0);
                    acc0 = fmaf(st0[4 * i + 3], qv.w, acc0);
                    acc1 = fmaf(st1[4 * i + 0], qv.x, acc1);
                    acc1 = fmaf(st1[4 * i + 1], qv.y, acc1);
                    acc1 = fmaf(st1[4 * i + 2], qv.z, acc1);
                    acc1 = fmaf(st1[4 * i + 3], qv.w, acc1);
                }
                acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
                acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
                acc0 += __shfl_xor_sync(0xffffffffu, acc0, 4);
                acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
                acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
                acc1 += __shfl_xor_sync(0xffffffffu, acc1, 4);
                if (sub == 0) {
                    sQS[t][lrow0] = acc0;
                    sQS[t][lrow1] = acc1;
                }
            }
        }
        __syncthreads();
        // sq is dead now: prefetch next chunk's Q into it.
        if (nxt) {
            gdn_load_kq_async(sk, sq, kn, qn, ihead, t1, valid1, tid, false, true);
            gdn_cp_commit();
        }
        // Phase 3: blocked forward solve for this block's rows (exact order).
        if (tid < nrows) {
            const int r = tid;
            float d0[kC / 2];
#pragma unroll
            for (int t = 0; t < kC / 2; ++t) {
                d0[t] = sbeta[t] * fmaf(-sP[t], sKD[t][r], xv_pf[t]);
            }
#pragma unroll
            for (int t = 1; t < kC / 2; ++t) {
#pragma unroll
                for (int jj = 0; jj < t; ++jj) d0[t] = fmaf(-sL[t][jj], d0[jj], d0[t]);
            }
#pragma unroll
            for (int t = 0; t < kC / 2; ++t) sKD[t][r] = d0[t];
            float d1[kC / 2];
#pragma unroll
            for (int u = 0; u < kC / 2; ++u) {
                const int t = kC / 2 + u;
                d1[u] = sbeta[t] * fmaf(-sP[t], sKD[t][r], xv_pf[t]);
            }
#pragma unroll
            for (int jj = 0; jj < kC / 2; ++jj) {
                const float dj = sKD[jj][r];
#pragma unroll
                for (int u = 0; u < kC / 2; ++u)
                    d1[u] = fmaf(-sL[kC / 2 + u][jj], dj, d1[u]);
            }
#pragma unroll
            for (int u = 0; u < kC / 2; ++u) {
                const int t = kC / 2 + u;
#pragma unroll
                for (int jj = kC / 2; jj < t; ++jj)
                    d1[u] = fmaf(-sL[t][jj], d1[jj - kC / 2], d1[u]);
            }
#pragma unroll
            for (int u = 0; u < kC / 2; ++u) sKD[kC / 2 + u][r] = d1[u];
        }
        __syncthreads();
        // Phase 4: sequential state update for both rows (same per-row order).
        {
#pragma unroll 2
            for (int t = 0; t < kC; ++t) {
                const float dcy = sdcy[t];
                const float del0 = sKD[t][lrow0];
                const float del1 = sKD[t][lrow1];
                const float* kp = &sk[t][sub * 20];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float4 kv = *reinterpret_cast<const float4*>(kp + i * 4);
                    st0[4 * i + 0] = fmaf(kv.x, del0, st0[4 * i + 0] * dcy);
                    st0[4 * i + 1] = fmaf(kv.y, del0, st0[4 * i + 1] * dcy);
                    st0[4 * i + 2] = fmaf(kv.z, del0, st0[4 * i + 2] * dcy);
                    st0[4 * i + 3] = fmaf(kv.w, del0, st0[4 * i + 3] * dcy);
                    st1[4 * i + 0] = fmaf(kv.x, del1, st1[4 * i + 0] * dcy);
                    st1[4 * i + 1] = fmaf(kv.y, del1, st1[4 * i + 1] * dcy);
                    st1[4 * i + 2] = fmaf(kv.z, del1, st1[4 * i + 2] * dcy);
                    st1[4 * i + 3] = fmaf(kv.w, del1, st1[4 * i + 3] * dcy);
                }
            }
        }
        __syncthreads();
        // sk is dead now: prefetch next chunk's K into it, overlapping phase 5.
        if (nxt) {
            gdn_load_kq_async(sk, sq, kn, qn, ihead, t1, valid1, tid, true, false);
            gdn_cp_commit();
        }
        // Phase 5: outputs over 48-row slots. Each thread caches its delta
        // column once; sG rows are read as float4 (groups 0..u needed for
        // token t = tb + 4u; within group u only taps k <= tb apply).
        {
            const int r = tid % kPadRows;
            const int tb = tid / kPadRows;  // 0..3
            if (r < nrows) {
                float kd[kC];
#pragma unroll
                for (int jj = 0; jj < kC; ++jj) kd[jj] = sKD[jj][r];
                float acc[4];
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int t = tb + u * 4;
                    float a = (t < valid) ? sP[t] * sQS[t][r] : 0.f;
                    const float* gp = &sG[t][0];
#pragma unroll
                    for (int g = 0; g < u; ++g) {
                        const float4 gv = *reinterpret_cast<const float4*>(gp + g * 4);
                        a = fmaf(gv.x, kd[4 * g + 0], a);
                        a = fmaf(gv.y, kd[4 * g + 1], a);
                        a = fmaf(gv.z, kd[4 * g + 2], a);
                        a = fmaf(gv.w, kd[4 * g + 3], a);
                    }
                    {
                        const float4 gv = *reinterpret_cast<const float4*>(gp + u * 4);
                        if (0 <= tb) a = fmaf(gv.x, kd[4 * u + 0], a);
                        if (1 <= tb) a = fmaf(gv.y, kd[4 * u + 1], a);
                        if (2 <= tb) a = fmaf(gv.z, kd[4 * u + 2], a);
                        if (3 <= tb) a = fmaf(gv.w, kd[4 * u + 3], a);
                    }
                    acc[u] = a;
                }
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int t = tb + u * 4;
                    if (t < valid)
                        outv[size_t(t0 + t) * kValueDim + size_t(j) * kD + rowbase + r] =
                            acc[u] * kCv;
                }
            }
        }
        // Ensure all async copies (factors/Q/K) landed before next chunk.
        gdn_cp_wait_all();
        __syncthreads();
    }
    {
        const bool ok0 = lrow0 < nrows;
        const bool ok1 = lrow1 < nrows;
        if (ok0) {
            float* gp0 = gstate + size_t(grow0) * kD + colbase;
#pragma unroll
            for (int k = 0; k < 4; ++k)
                *reinterpret_cast<float4*>(gp0 + k * 4) =
                    make_float4(st0[4 * k + 0], st0[4 * k + 1], st0[4 * k + 2], st0[4 * k + 3]);
        }
        if (ok1) {
            float* gp1 = gstate + size_t(grow1) * kD + colbase;
#pragma unroll
            for (int k = 0; k < 4; ++k)
                *reinterpret_cast<float4*>(gp1 + k * 4) =
                    make_float4(st1[4 * k + 0], st1[4 * k + 1], st1[4 * k + 2], st1[4 * k + 3]);
        }
    }
}

// Phase 13H: fused prefill epilogue + Q8_0 activation quantization for
// gdn.out. Grid (kHv heads, ceil(M/8) token tiles), 128 threads (4 warps).
// Each warp evaluates the epilogue exact arithmetic (double 4-element sum,
// warp xor reduction, 1/sqrt(mean+1e-6), sigmoid z gate) for up to 8 tokens of
// head j into shared s[8][128]; then warp b quantizes 32-dim block b with the
// exact q8_quantize_prefill_kernel rounding and writes dense.bpack/bscale in
// the prefill layout (bscale b-major stride max_M). Removes the outv write,
// the quantize_out launch and the outv global re-read.
__global__ void __launch_bounds__(128) gdn_prefill_epilogue_quant_kernel(
    const float* __restrict__ outv, const float* __restrict__ z,
    const float* __restrict__ gamma_ssm, int T, uint2* __restrict__ bpack,
    float* __restrict__ bscale, int nb, int max_M) {
    __shared__ float s[8][kD];
    const int j = blockIdx.x;
    const int base = blockIdx.y * 8;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    constexpr double kInvD = 1.0 / double(kD);
    float gm[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) gm[k] = gamma_ssm[lane + 32 * k];
    if (base + 8 <= T) {
#pragma unroll
        for (int h2 = 0; h2 < 2; ++h2) {
            const int gslot = warp + h2 * 4;
            const int t = base + gslot;
            const size_t off = size_t(t) * kValueDim + size_t(j) * kD;
            float o[4], zv[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) o[k] = outv[off + lane + 32 * k];
#pragma unroll
            for (int k = 0; k < 4; ++k) zv[k] = z[off + lane + 32 * k];
            double ss = 0.0;
#pragma unroll
            for (int k = 0; k < 4; ++k) ss += double(o[k]) * double(o[k]);
            ss = warp_sum_xor_d(ss);
            const float inv = 1.0f / sqrtf(float(ss * kInvD) + 1e-6f);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int col = lane + 32 * k;
                const float gsig = 1.0f / (1.0f + expf(-zv[k]));
                s[gslot][col] = ((o[k] * inv) * gm[k]) * gsig;
            }
        }
    } else {
#pragma unroll
        for (int h2 = 0; h2 < 2; ++h2) {
            const int gslot = warp + h2 * 4;
            const int t = base + gslot;
            if (t >= T) continue;
            const size_t off = size_t(t) * kValueDim + size_t(j) * kD;
            float o[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) o[k] = outv[off + lane + 32 * k];
            double ss = 0.0;
#pragma unroll
            for (int k = 0; k < 4; ++k) ss += double(o[k]) * double(o[k]);
            ss = warp_sum_xor_d(ss);
            const float inv = 1.0f / sqrtf(float(ss * kInvD) + 1e-6f);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int col = lane + 32 * k;
                const float zval = z[off + col];
                const float gsig = 1.0f / (1.0f + expf(-zval));
                s[gslot][col] = ((o[k] * inv) * gm[k]) * gsig;
            }
        }
    }
    __syncthreads();
    {
        const int b = warp;  // 0..3 32-dim blocks within this head
        const int B = j * 4 + b;
        const int g = lane >> 2;
        const int t4 = lane & 3;
        const int tok = base + g;
        const int dim0 = b * 32 + t4 * 4;
        const int nt = base >> 3;
        const bool valid = tok < T;
        float4 x0 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 x1 = x0;
        if (valid) {
            x0 = *reinterpret_cast<const float4*>(&s[g][dim0]);
            x1 = *reinterpret_cast<const float4*>(&s[g][dim0 + 16]);
        }
        float mx = fmaxf(fmaxf(fabsf(x0.x), fabsf(x0.y)),
                         fmaxf(fabsf(x0.z), fabsf(x0.w)));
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
        bpack[(size_t(nt) * size_t(nb) + size_t(B)) * 32 + size_t(lane)] =
            valid ? make_uint2(w0, w1) : make_uint2(0u, 0u);
        if (t4 == 0)
            bscale[size_t(B) * size_t(max_M) + size_t(tok)] = valid ? sc : 0.0f;
    }
}

// P5C-2B PPL-fix: GDN in_b/in_a prefill with arithmetic order bit-identical
// to the T=16 decode gdn_in_ab_kernel<16> (one warp per 256-element K chunk,
// same per-token fmaf order, lane xor tree, and 8-chunk sequential sum).
// Grid (64 output rows, ceil(M/16) token batches), 256 threads.
__global__ void __launch_bounds__(256) gdn_in_ab_prefill_exact_kernel(
    const uint16_t* __restrict__ in_b, const uint16_t* __restrict__ in_a,
    const float* __restrict__ x, float* __restrict__ beta_log,
    float* __restrict__ alpha, int M) {
    // Phase 13S: 8 heads per block and TT=4 tokens per block. The x tile is
    // loaded once into registers and reused for all 8 heads (cuts x L2
    // traffic 4x vs 2-head), heads processed sequentially so weight registers
    // stay small (~64 regs -> 4 CTAs/SM). Per-head FMA order, xor shuffle
    // tree and 8-chunk sequential sum are unchanged (bit-identical to
    // gdn_in_ab_kernel<16>).
    constexpr int TT = 4;
    constexpr int NH = 8;
    __shared__ float sred[NH][2][8][TT];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int w = tid >> 5;
    const int jbase = NH * blockIdx.x;
    const int tokbase = blockIdx.y * TT;
    const size_t off = size_t(w) * 256 + size_t(lane) * 8;
    const bool full = (tokbase + TT <= M);
    {
        float xv[TT][8];
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const int tok = tokbase + t;
            float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 b = a;
            if (full || tok < M) {
                const float* xp = x + size_t(tok) * kE + off;
                a = *reinterpret_cast<const float4*>(xp);
                b = *reinterpret_cast<const float4*>(xp + 4);
            }
            xv[t][0] = a.x; xv[t][1] = a.y; xv[t][2] = a.z; xv[t][3] = a.w;
            xv[t][4] = b.x; xv[t][5] = b.y; xv[t][6] = b.z; xv[t][7] = b.w;
        }
#pragma unroll
        for (int h = 0; h < NH; ++h) {
            const int j = jbase + h;
            uint32_t wb0, wb1, wb2, wb3, wa0, wa1, wa2, wa3;
            q4cuda::ld_global_cs_v4_b32(
                reinterpret_cast<const uint32_t*>(in_b + size_t(j) * kE + off),
                wb0, wb1, wb2, wb3);
            q4cuda::ld_global_cs_v4_b32(
                reinterpret_cast<const uint32_t*>(in_a + size_t(j) * kE + off),
                wa0, wa1, wa2, wa3);
            const float2 fb0 = __half22float2(*reinterpret_cast<const __half2*>(&wb0));
            const float2 fb1 = __half22float2(*reinterpret_cast<const __half2*>(&wb1));
            const float2 fb2 = __half22float2(*reinterpret_cast<const __half2*>(&wb2));
            const float2 fb3 = __half22float2(*reinterpret_cast<const __half2*>(&wb3));
            const float2 fa0 = __half22float2(*reinterpret_cast<const __half2*>(&wa0));
            const float2 fa1 = __half22float2(*reinterpret_cast<const __half2*>(&wa1));
            const float2 fa2 = __half22float2(*reinterpret_cast<const __half2*>(&wa2));
            const float2 fa3 = __half22float2(*reinterpret_cast<const __half2*>(&wa3));
            const float wfb[8] = {fb0.x, fb0.y, fb1.x, fb1.y, fb2.x, fb2.y, fb3.x, fb3.y};
            const float wfa[8] = {fa0.x, fa0.y, fa1.x, fa1.y, fa2.x, fa2.y, fa3.x, fa3.y};
            float acc_b[TT], acc_a[TT];
#pragma unroll
            for (int t = 0; t < TT; ++t) { acc_b[t] = 0.0f; acc_a[t] = 0.0f; }
#pragma unroll
            for (int t = 0; t < TT; ++t) {
#pragma unroll
                for (int k = 0; k < 8; ++k) acc_b[t] = fmaf(wfb[k], xv[t][k], acc_b[t]);
#pragma unroll
                for (int k = 0; k < 8; ++k) acc_a[t] = fmaf(wfa[k], xv[t][k], acc_a[t]);
            }
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                float vb = acc_b[t];
                float va = acc_a[t];
                vb += __shfl_xor_sync(0xffffffffu, vb, 16);
                vb += __shfl_xor_sync(0xffffffffu, vb, 8);
                vb += __shfl_xor_sync(0xffffffffu, vb, 4);
                vb += __shfl_xor_sync(0xffffffffu, vb, 2);
                vb += __shfl_xor_sync(0xffffffffu, vb, 1);
                va += __shfl_xor_sync(0xffffffffu, va, 16);
                va += __shfl_xor_sync(0xffffffffu, va, 8);
                va += __shfl_xor_sync(0xffffffffu, va, 4);
                va += __shfl_xor_sync(0xffffffffu, va, 2);
                va += __shfl_xor_sync(0xffffffffu, va, 1);
                if (lane == 0) {
                    sred[h][0][w][t] = vb;
                    sred[h][1][w][t] = va;
                }
            }
        }
    }
    __syncthreads();
    if (tid < NH * 2 * TT) {
        const int h = tid / (2 * TT);
        const int r = tid - h * (2 * TT);
        const int mat = r / TT;
        const int t = r - mat * TT;
        const int tok = tokbase + t;
        if (tok < M) {
            float s = 0.0f;
#pragma unroll
            for (int ww = 0; ww < 8; ++ww) s += sred[h][mat][ww][t];
            const int j = jbase + h;
            if (mat == 0) beta_log[size_t(tok) * 32 + j] = s;
            else alpha[size_t(tok) * 32 + j] = s;
        }
    }
}

}  // namespace


bool gdn_prefill_context_init(GdnPrefillContext& c, int max_M, cudaStream_t stream,
                              std::string& err) {
    (void)stream;
    try {
        c = GdnPrefillContext{};
        if (max_M < 1 || max_M > kGdnPfMaxT)
            throw std::runtime_error("gdn_prefill_context_init: max_M out of range");
        c.max_M = max_M;
        GDN_CUDA_TRY(cudaMalloc(&c.qkv, size_t(max_M) * kConvDim * 4));
        GDN_CUDA_TRY(cudaMalloc(&c.z, size_t(max_M) * kValueDim * 4));
        GDN_CUDA_TRY(cudaMalloc(&c.xbar, size_t(max_M) * kConvDim * 4));
        GDN_CUDA_TRY(cudaMalloc(&c.beta_log, size_t(max_M) * kHv * 4));
        GDN_CUDA_TRY(cudaMalloc(&c.alpha, size_t(max_M) * kHv * 4));
        GDN_CUDA_TRY(cudaMalloc(&c.qn, size_t(max_M) * 2048 * 4));
        GDN_CUDA_TRY(cudaMalloc(&c.kn, size_t(max_M) * 2048 * 4));
        GDN_CUDA_TRY(cudaMalloc(&c.outv, size_t(max_M) * kValueDim * 4));
        c.initialized = true;
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        gdn_prefill_context_free(c);
        return false;
    }
}

void gdn_prefill_context_free(GdnPrefillContext& c) {
    if (c.qkv) cudaFree(c.qkv);
    if (c.z) cudaFree(c.z);
    if (c.xbar) cudaFree(c.xbar);
    if (c.beta_log) cudaFree(c.beta_log);
    if (c.alpha) cudaFree(c.alpha);
    if (c.qn) cudaFree(c.qn);
    if (c.kn) cudaFree(c.kn);
    if (c.outv) cudaFree(c.outv);
    c = GdnPrefillContext{};
}

static int g_diag_layer = -1;
void gdn_debug_set_layer(int il) { g_diag_layer = il; }

namespace {
struct GdnDiagBufs {
    bool init = false;
    float* rec_ref = nullptr;
    float* rec_init = nullptr;
    float* outv_ref = nullptr;
    float* bo = nullptr;
    float* dec = nullptr;
    float* conv_old = nullptr;
    float* xbar_old = nullptr;
    float* qn_old = nullptr;
    float* kn_old = nullptr;
    int call = 0;
};
GdnDiagBufs g_gdn_diag;

bool gdn_diag_ensure(GdnDiagBufs& d) {
    if (d.init) return true;
    auto al = [](float** p, size_t n) {
        return cudaMalloc(reinterpret_cast<void**>(p), n * sizeof(float)) == cudaSuccess;
    };
    bool ok = al(&d.rec_ref, size_t(32) * 128 * 128) && al(&d.rec_init, size_t(32) * 128 * 128) &&
              al(&d.outv_ref, size_t(512) * 4096) &&
              al(&d.bo, size_t(512) * 32) && al(&d.dec, size_t(512) * 32) &&
              al(&d.conv_old, size_t(8192) * 3) &&
              al(&d.xbar_old, size_t(512) * 8192) && al(&d.qn_old, size_t(512) * 2048) &&
              al(&d.kn_old, size_t(512) * 2048);
    d.init = ok;
    return ok;
}
}  // namespace

void gdn_prefill_forward_launch(const GdnLayerGpu& L, const float* x, int M,
                                GdnPrefillContext& c, PrefillDenseScratch& dense, float* y,
                                cudaStream_t stream) {
    static const bool diag_enabled = std::getenv("Q4_GDN_DIAG") != nullptr;
    const bool diag = diag_enabled && gdn_diag_ensure(g_gdn_diag);
    subprof_begin("p.gdn.quantize_x", stream);
    q8_quantize_prefill_launch(x, M, kE, dense, stream);
    subprof_end("p.gdn.quantize_x", stream);
    subprof_begin("p.gdn.qkvz", stream);
    q8_gemm_prefill_qkvz_launch(L.qkvz, kConvDim, kValueDim, c.qkv, c.z, M, dense, stream);
    subprof_end("p.gdn.qkvz", stream);
    subprof_begin("p.gdn.in_ab", stream);
    // P5C-2B PPL-fix: exact decode-order FP32 kernels for in_b/in_a (matches
    // the T=16 decode gdn_in_ab_kernel arithmetic bit-for-bit).
    gdn_in_ab_prefill_exact_kernel<<<dim3(4, (M + 3) / 4), 256, 0, stream>>>(
        L.in_b, L.in_a, x, c.beta_log, c.alpha, M);
    subprof_end("p.gdn.in_ab", stream);
    if (diag) {
        GdnDiagBufs& D = g_gdn_diag;
        cudaMemcpyAsync(D.conv_old, L.conv_state, size_t(8192) * 3 * 4,
                        cudaMemcpyDeviceToDevice, stream);
        for (int base = 0; base < M; base += 16) {
            const int Tb = (M - base < 16) ? (M - base) : 16;
            gdn_conv_silu_l2norm_kernel<<<64, 128, 0, stream>>>(
                c.qkv + size_t(base) * kConvDim, L.conv,
                D.xbar_old + size_t(base) * kConvDim, D.conv_old,
                D.qn_old + size_t(base) * 2048, D.kn_old + size_t(base) * 2048, Tb);
        }
    }
    subprof_begin("p.gdn.conv_l2norm", stream);
    gdn_conv_silu_l2norm_prefill_kernel<<<dim3(64, (M + kConvTile - 1) / kConvTile), 128, 0,
                                          stream>>>(c.qkv, L.conv, c.xbar, L.conv_state, c.qn,
                                                    c.kn, M);
    subprof_end("p.gdn.conv_l2norm", stream);
    if (diag) {
        GdnDiagBufs& D = g_gdn_diag;
        cudaStreamSynchronize(stream);
        std::vector<float> cs_old(8192 * 3), cs_new(8192 * 3);
        cudaMemcpy(cs_old.data(), D.conv_old, cs_old.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(cs_new.data(), L.conv_state, cs_new.size() * 4, cudaMemcpyDeviceToHost);
        std::vector<float> xa_old(size_t(M) * 8192), xa_new(size_t(M) * 8192);
        cudaMemcpy(xa_old.data(), D.xbar_old, xa_old.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(xa_new.data(), c.xbar, xa_new.size() * 4, cudaMemcpyDeviceToHost);
        std::vector<float> qa_old(size_t(M) * 2048), qa_new(size_t(M) * 2048);
        cudaMemcpy(qa_old.data(), D.qn_old, qa_old.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(qa_new.data(), c.qn, qa_new.size() * 4, cudaMemcpyDeviceToHost);
        std::vector<float> ka_old(size_t(M) * 2048), ka_new(size_t(M) * 2048);
        cudaMemcpy(ka_old.data(), D.kn_old, ka_old.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(ka_new.data(), c.kn, ka_new.size() * 4, cudaMemcpyDeviceToHost);
        size_t cdiff = 0, xdiff = 0, qdiff = 0, kdiff = 0;
        for (size_t i = 0; i < cs_old.size(); ++i)
            if (std::memcmp(&cs_old[i], &cs_new[i], 4) != 0) ++cdiff;
        for (size_t i = 0; i < xa_old.size(); ++i)
            if (std::memcmp(&xa_old[i], &xa_new[i], 4) != 0) ++xdiff;
        for (size_t i = 0; i < qa_old.size(); ++i)
            if (std::memcmp(&qa_old[i], &qa_new[i], 4) != 0) ++qdiff;
        for (size_t i = 0; i < ka_old.size(); ++i)
            if (std::memcmp(&ka_old[i], &ka_new[i], 4) != 0) ++kdiff;
        std::printf("DIAGCONV lay=%d M=%d conv_diff=%zu xbar_diff=%zu qn_diff=%zu kn_diff=%zu\n",
                    g_diag_layer, M, cdiff, xdiff, qdiff, kdiff);
        std::fflush(stdout);
    }
    subprof_begin("p.gdn.recurrence", stream);
    subprof_begin("p.gdn.rec_core", stream);
    if (diag) {
        GdnDiagBufs& D = g_gdn_diag;
        cudaMemcpyAsync(D.rec_ref, L.rec_state, size_t(32) * 128 * 128 * 4,
                        cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(D.rec_init, L.rec_state, size_t(32) * 128 * 128 * 4,
                        cudaMemcpyDeviceToDevice, stream);
        for (int base = 0; base < M; base += 16) {
            const int Tb = (M - base < 16) ? (M - base) : 16;
            gdn_recurrence_kernel<0><<<dim3(kHv, kGdnRowSplit), 256, 0, stream>>>(
                c.xbar + size_t(base) * kConvDim, c.qn + size_t(base) * 2048,
                c.kn + size_t(base) * 2048, c.z, c.beta_log + size_t(base) * 32,
                c.alpha + size_t(base) * 32, L.A, L.dt, D.bo, D.dec, L.norm, D.rec_ref,
                D.outv_ref + size_t(base) * kValueDim, Tb);
        }
    }
    // Phase 13H: per-(head, chunk) factors are computed once in prep, then the
    // 3-row-block recurrence kernel runs (96 CTAs = 2/SM on 48 SMs; exact same
    // per-row arithmetic order, 0 spills).
    const int gdn_nchunks = (M + 15) / 16;
    // Phase 13H factors (32 heads x ceil(M/16) chunks x 560 floats) reuse the
    // dense prefill bpack scratch, which is dead between qkvz and out GEMMs;
    // bpack is pm*8192 bytes >= 4480 bytes/token for every prefill chunk.
    float* gdn_scr = reinterpret_cast<float*>(dense.bpack);
    subprof_begin("p.gdn.rec_prep", stream);
    gdn_prefill_prep_kernel<<<dim3(kHv / 2, gdn_nchunks), 256, 0, stream>>>(
        c.qn, c.kn, c.beta_log, c.alpha, L.A, L.dt, gdn_scr, M);
    subprof_end("p.gdn.rec_prep", stream);
    subprof_begin("p.gdn.rec_hyb4", stream);
    gdn_prefill_hybrid4_kernel<<<dim3(kHv, 3), 192, 0, stream>>>(
        c.xbar, c.qn, c.kn, gdn_scr, L.rec_state, c.outv, M);
    subprof_end("p.gdn.rec_hyb4", stream);
    subprof_end("p.gdn.rec_core", stream);
    if (diag) {
        GdnDiagBufs& D = g_gdn_diag;
        cudaStreamSynchronize(stream);
        const int call_id = D.call++;
        const size_t nv = size_t(M) * kValueDim;
        std::vector<float> vr(nv), vg(nv), rr(size_t(32) * 128 * 128), rg(rr.size());
        std::vector<float> blo(size_t(M) * 32), alo(size_t(M) * 32), Ah(32), dth(32);
        cudaMemcpy(vr.data(), D.outv_ref, nv * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(vg.data(), c.outv, nv * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(rr.data(), D.rec_ref, rr.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(rg.data(), L.rec_state, rg.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(blo.data(), c.beta_log, blo.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(alo.data(), c.alpha, alo.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(Ah.data(), L.A, 32 * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(dth.data(), L.dt, 32 * 4, cudaMemcpyDeviceToHost);
        double d2 = 0, r2 = 0, gmax = 0, rmax = 0;
        double maxad = 0;
        size_t widx = 0;
        int nanr = 0, nang = 0;
        for (size_t i = 0; i < nv; ++i) {
            if (!std::isfinite(vr[i])) ++nanr;
            if (!std::isfinite(vg[i])) ++nang;
            const double a = vr[i], b = vg[i], d = std::fabs(b - a);
            d2 += (b - a) * (b - a);
            r2 += a * a;
            gmax = std::fmax(gmax, std::fabs(b));
            rmax = std::fmax(rmax, std::fabs(a));
            if (d > maxad) { maxad = d; widx = i; }
        }
        double rd2 = 0, rr2 = 0, rmaxad = 0;
        size_t rwidx = 0;
        for (size_t i = 0; i < rr.size(); ++i) {
            const double a = rr[i], b = rg[i], d = b - a;
            rd2 += d * d;
            rr2 += a * a;
            if (std::fabs(d) > rmaxad) { rmaxad = std::fabs(d); rwidx = i; }
        }
        double dr2 = 0, dmax = 0, r2sum = 0;
        int wsum = 0;
        for (int t = 0; t < M; ++t) {
            double dt2 = 0, rt2 = 0;
            for (int k = 0; k < kValueDim; ++k) {
                const size_t i = size_t(t) * kValueDim + k;
                const double a = vr[i], b = vg[i];
                dt2 += (b - a) * (b - a);
                rt2 += a * a;
            }
            if (dt2 / std::fmax(rt2, 1e-30) > dr2) { dr2 = dt2 / std::fmax(rt2, 1e-30); wsum = t; }
            if (dt2 > dmax) dmax = dt2;
            r2sum += rt2;
            (void)rt2;
        }
        // gamma / beta stats
        float gmin = 0.f, gmaxf = 0.f, bmax = 0.f;
        for (int t = 0; t < M; ++t)
            for (int j = 0; j < 32; ++j) {
                const float b = blo[size_t(t) * 32 + j];
                const float bta = 1.f / (1.f + std::exp(-b));
                const float xx = alo[size_t(t) * 32 + j] + dth[j];
                const float sp = xx > 20.f ? xx : std::log1p(std::exp(xx));
                const float gam = sp * Ah[j];
                gmin = std::fmin(gmin, gam);
                gmaxf = std::fmax(gmaxf, gam);
                bmax = std::fmax(bmax, bta);
            }
        const int wtok = int(widx / kValueDim);
        const int whead = int((widx % kValueDim) / kD);
        const int wrow = int(widx % kD);
        {
            static int dump_calls[64];
            const char* dump_env = std::getenv("Q4_GDN_DUMP");
            bool want_dump = false;
            if (dump_env && g_diag_layer >= 0 && g_diag_layer < 64 &&
                dump_calls[g_diag_layer] == 0) {
                char buf[64];
                std::snprintf(buf, sizeof(buf), ",%d,", g_diag_layer);
                std::string hay = std::string(",") + dump_env + ",";
                want_dump = hay.find(buf) != std::string::npos;
            }
            if (want_dump) {
                dump_calls[g_diag_layer]++;
                const std::string path =
                    std::string("/tmp/citrusmaxima_gdn_dump_L") + std::to_string(g_diag_layer) +
                    ".bin";
                FILE* fp = std::fopen(path.c_str(), "wb");
                if (fp) {
                    std::vector<float> xfull(size_t(M) * 8192);
                    cudaMemcpy(xfull.data(), c.xbar, xfull.size() * 4,
                               cudaMemcpyDeviceToHost);
                    std::vector<float> xv(size_t(M) * 4096);
                    for (int t = 0; t < M; ++t)
                        std::memcpy(xv.data() + size_t(t) * 4096,
                                    xfull.data() + size_t(t) * 8192 + 4096, 4096 * 4);
                    std::vector<float> qh(size_t(M) * 2048), kh(size_t(M) * 2048);
                    cudaMemcpy(qh.data(), c.qn, qh.size() * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(kh.data(), c.kn, kh.size() * 4, cudaMemcpyDeviceToHost);
                    std::vector<float> ri(rr.size());
                    cudaMemcpy(ri.data(), D.rec_init, ri.size() * 4, cudaMemcpyDeviceToHost);
                    const int hdr[4] = {M, 4096, 2048, 32};
                    std::fwrite(hdr, 4, 4, fp);
                    std::fwrite(xv.data(), 4, xv.size(), fp);
                    std::fwrite(qh.data(), 4, qh.size(), fp);
                    std::fwrite(kh.data(), 4, kh.size(), fp);
                    std::fwrite(blo.data(), 4, blo.size(), fp);
                    std::fwrite(alo.data(), 4, alo.size(), fp);
                    std::fwrite(Ah.data(), 4, 32, fp);
                    std::fwrite(dth.data(), 4, 32, fp);
                    std::fwrite(ri.data(), 4, ri.size(), fp);   // initial rec_state
                    std::fwrite(rr.data(), 4, rr.size(), fp);   // ref post rec_state
                    std::fwrite(vr.data(), 4, vr.size(), fp);   // ref outv
                    std::fclose(fp);
                    std::printf("DIAGDUMP layer=%d M=%d path=%s\n", g_diag_layer, M,
                                path.c_str());
                }
            }
        }
        std::printf("DIAGREC lay=%d M=%d call=%d relL2=%.3e maxabs=%.3e refmax=%.3e gotmax=%.3e nan=%d/%d wtok=%d whead=%d wrow=%d wgot=%.6g wref=%.6g rec_relL2=%.3e rec_max=%.3e rhead=%zu rrow=%zu gmin=%.1f gmax=%.3f bmax=%.3f tokmaxrel=%.3e tokt=%d\n",
                    g_diag_layer, M, call_id, r2 > 0 ? std::sqrt(d2 / r2) : std::sqrt(d2),
                    maxad, rmax, gmax, nanr, nang, wtok, whead, wrow,
                    nv ? vg[widx] : 0.f, nv ? vr[widx] : 0.f,
                    rr2 > 0 ? std::sqrt(rd2 / rr2) : std::sqrt(rd2), rmaxad,
                    rwidx / (128 * 128), rwidx % (128 * 128), gmin, gmaxf, bmax,
                    std::sqrt(dr2), wsum);
        // per-head relL2 (top 3)
        for (int j = 0; j < 32; ++j) {
            double hd2 = 0, hr2 = 0, hmax = 0;
            for (int t = 0; t < M; ++t)
                for (int k = 0; k < kD; ++k) {
                    const size_t i = size_t(t) * kValueDim + size_t(j) * kD + k;
                    const double a = vr[i], b = vg[i], d = b - a;
                    hd2 += d * d;
                    hr2 += a * a;
                    hmax = std::fmax(hmax, std::fabs(d));
                }
            const double rel = hr2 > 0 ? std::sqrt(hd2 / hr2) : std::sqrt(hd2);
            if (rel > 1e-4 || hmax > 1e-3) {
                // gamma range for this head
                float hjmin = 0.f, hjmax = 0.f;
                for (int t = 0; t < M; ++t) {
                    const float b = blo[size_t(t) * 32 + j];
                    const float bta = 1.f / (1.f + std::exp(-b));
                    (void)bta;
                    const float xx = alo[size_t(t) * 32 + j] + dth[j];
                    const float sp = xx > 20.f ? xx : std::log1p(std::exp(xx));
                    const float gam = sp * Ah[j];
                    hjmin = std::fmin(hjmin, gam);
                    hjmax = std::fmax(hjmax, gam);
                }
                std::printf("DIAGHEAD lay=%d M=%d head=%d relL2=%.3e maxabs=%.3e A=%.3f gmin=%.2f gmax=%.3f\n",
                            g_diag_layer, M, j, rel, hmax, Ah[j], hjmin, hjmax);
            }
        }
        std::fflush(stdout);
    }
    subprof_begin("p.gdn.rec_epi", stream);
    gdn_prefill_epilogue_quant_kernel<<<dim3(kHv, (M + 7) / 8), 128, 0, stream>>>(
        c.outv, c.z, L.norm, M, dense.bpack, dense.bscale, kValueDim >> 5, dense.max_M);
    subprof_end("p.gdn.rec_epi", stream);
    subprof_end("p.gdn.recurrence", stream);
    subprof_begin("p.gdn.out", stream);
    q8_gemm_prefill_launch(L.out, M, dense, y, kPrefillEpiNone, stream);
    subprof_end("p.gdn.out", stream);
}

}  // namespace q4
