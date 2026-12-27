#include "runtime/dflash2.h"

#include "kernels/cuda/dense_ops.h"
#include "kernels/cuda/subprof.h"

#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>

namespace q4 {
namespace {

constexpr int kH = dflash2::kHidden;          // 2048
constexpr int kInter = dflash2::kInter;      // 6144
constexpr int kHeads = dflash2::kHeads;      // 16
constexpr int kKv = dflash2::kKvHeads;       // 2
constexpr int kD = dflash2::kHeadDim;        // 128
constexpr int kWin = dflash2::kWindow;       // 2048
constexpr int kT = 8;                        // block size
constexpr float kAttnScale = 0.08838834764831845f;  // 1/sqrt(128)

#define DFQ8_QUANT(...) do { subprof_begin("df.quant", stream); q8_quantize_launch(__VA_ARGS__); subprof_end("df.quant", stream); } while (0)
#define DFQ8_GEMM(...) do { subprof_begin("df.gemm", stream); q8_gemm_launch(__VA_ARGS__); subprof_end("df.gemm", stream); } while (0)

__device__ __forceinline__ float h2f(uint16_t u) {
    return __half2float(__ushort_as_half(u));
}
__device__ __forceinline__ uint16_t f2h(float f) {
    return __half_as_ushort(__float2half_rn(f));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ int dev_or_scalar(int v, const int* p) { return p ? *p : v; }

__device__ __forceinline__ uint32_t pack_i8x4(float v0, float v1, float v2, float v3,
                                              float inv) {
    int q0 = __float2int_rn(v0 * inv);
    int q1 = __float2int_rn(v1 * inv);
    int q2 = __float2int_rn(v2 * inv);
    int q3 = __float2int_rn(v3 * inv);
    q0 = max(-127, min(127, q0));
    q1 = max(-127, min(127, q1));
    q2 = max(-127, min(127, q2));
    q3 = max(-127, min(127, q3));
    return uint32_t(uint8_t(int8_t(q0))) | (uint32_t(uint8_t(int8_t(q1))) << 8) |
           (uint32_t(uint8_t(int8_t(q2))) << 16) | (uint32_t(uint8_t(int8_t(q3))) << 24);
}

// Fused Q8_0 block quantization of 8 f32 activations per thread into the packed
// m16n8k32 lane layout (identical bytes to q8_quantize_launch). Each thread
// owns 8 consecutive elements of a 32-element block (4 threads per block), the
// caller's token `t` and global 32-block index `b_glob` (nb_total = I/32).
__device__ __forceinline__ void q8_pack8_store(const float* outv, int tid, int t, int b_glob,
                                               int nb_total, uint2* bpack, float* bscale) {
    const int j = tid & 3;
    const int lane = tid & 31;
    float mx = fmaxf(fmaxf(fabsf(outv[0]), fabsf(outv[1])),
                     fmaxf(fabsf(outv[2]), fabsf(outv[3])));
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(outv[4]), fabsf(outv[5])),
                         fmaxf(fabsf(outv[6]), fabsf(outv[7]))));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    const float qinv = mx > 0.0f ? 127.0f / mx : 0.0f;
    const float sc = mx / 127.0f;
    const uint32_t w_lo = pack_i8x4(outv[0], outv[1], outv[2], outv[3], qinv);
    const uint32_t w_hi = pack_i8x4(outv[4], outv[5], outv[6], outv[7], qinv);
    const int grp = lane & ~3;
    const int srcA = grp + (j >> 1);
    const int srcB = grp + 2 + (j >> 1);
    const uint32_t alo = __shfl_sync(0xffffffffu, w_lo, srcA);
    const uint32_t ahi = __shfl_sync(0xffffffffu, w_hi, srcA);
    const uint32_t blo = __shfl_sync(0xffffffffu, w_lo, srcB);
    const uint32_t bhi = __shfl_sync(0xffffffffu, w_hi, srcB);
    const uint32_t qa = (j & 1) ? ahi : alo;
    const uint32_t qb = (j & 1) ? bhi : blo;
    const int nt = t >> 3;
    const int gtok = t & 7;
    bpack[(size_t(nt) * size_t(nb_total) + size_t(b_glob)) * 32 + size_t(gtok * 4 + j)] =
        make_uint2(qa, qb);
    if (j == 0) bscale[size_t(b_glob) * 16 + size_t(t)] = sc;
}

// Copies the 8x2048 f32 noise block (anchor + 7 mask rows) into `hidden`.
__global__ void draft_copy_f4_kernel(const float4* __restrict__ src, int n4,
                                     float4* __restrict__ dst) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) dst[i] = src[i];
}

// Standard Qwen3 RMSNorm (x / rms(x) * gamma, no +1) for [T][2048] fused with
// Q8_0 packed activation quantization of the output.
__global__ void __launch_bounds__(256) draft_rmsnorm_quant_kernel(
    const float* __restrict__ x, const float* __restrict__ gamma, int T,
    float* __restrict__ y, uint2* __restrict__ bpack, float* __restrict__ bscale) {
    __shared__ float sh[8];
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int w = tid >> 5;
    const int i0 = tid * 8;
    const float* src = x + size_t(t) * kH + i0;
    const float4 a = *reinterpret_cast<const float4*>(src);
    const float4 b = *reinterpret_cast<const float4*>(src + 4);
    const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) ss = fmaf(v[k], v[k], ss);
    ss = warp_sum(ss);
    if (lane == 0) sh[w] = ss;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int i = 0; i < 8; ++i) s += sh[i];
        sh[0] = s;
    }
    __syncthreads();
    const float inv = rsqrtf(sh[0] / float(kH) + dflash2::kRmsEps);
    const float4 g0 = *reinterpret_cast<const float4*>(gamma + i0);
    const float4 g1 = *reinterpret_cast<const float4*>(gamma + i0 + 4);
    float outv[8];
    outv[0] = v[0] * inv * g0.x;
    outv[1] = v[1] * inv * g0.y;
    outv[2] = v[2] * inv * g0.z;
    outv[3] = v[3] * inv * g0.w;
    outv[4] = v[4] * inv * g1.x;
    outv[5] = v[5] * inv * g1.y;
    outv[6] = v[6] * inv * g1.z;
    outv[7] = v[7] * inv * g1.w;
    float* dst = y + size_t(t) * kH + i0;
    *reinterpret_cast<float4*>(dst) = make_float4(outv[0], outv[1], outv[2], outv[3]);
    *reinterpret_cast<float4*>(dst + 4) = make_float4(outv[4], outv[5], outv[6], outv[7]);
    q8_pack8_store(outv, tid, t, tid >> 2, kH / 32, bpack, bscale);
}

// RMSNorm [T][2048] with output either contiguous [T][2048] or scattered into
// ring rows (dest_pos0 + t) & 2047 (used by the tap projection path).
__global__ void __launch_bounds__(256) draft_rmsnorm_scatter_kernel(
    const float* __restrict__ x, const float* __restrict__ gamma, int T, int dest_pos0,
    int ring_mode, float* __restrict__ y) {
    __shared__ float sh[8];
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int w = tid >> 5;
    const int i0 = tid * 8;
    const float* src = x + size_t(t) * kH + i0;
    const float4 a = *reinterpret_cast<const float4*>(src);
    const float4 b = *reinterpret_cast<const float4*>(src + 4);
    const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) ss = fmaf(v[k], v[k], ss);
    ss = warp_sum(ss);
    if (lane == 0) sh[w] = ss;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int i = 0; i < 8; ++i) s += sh[i];
        sh[0] = s;
    }
    __syncthreads();
    const float inv = rsqrtf(sh[0] / float(kH) + dflash2::kRmsEps);
    const float4 g0 = *reinterpret_cast<const float4*>(gamma + i0);
    const float4 g1 = *reinterpret_cast<const float4*>(gamma + i0 + 4);
    const int row = ring_mode ? ((dest_pos0 + t) & (kWin - 1)) : t;
    float* dst = y + size_t(row) * kH + i0;
    *reinterpret_cast<float4*>(dst) =
        make_float4(v[0] * inv * g0.x, v[1] * inv * g0.y, v[2] * inv * g0.z, v[3] * inv * g0.w);
    *reinterpret_cast<float4*>(dst + 4) =
        make_float4(v[4] * inv * g1.x, v[5] * inv * g1.y, v[6] * inv * g1.z, v[7] * inv * g1.w);
}

// Final RMSNorm on rows 1..7 -> out [7][2048] + Q8_0 packed activation for
// hidden_proj (fuses what used to be a separate q8_quantize_launch).
__global__ void __launch_bounds__(256) draft_final_norm_quant_kernel(
    const float* __restrict__ x, const float* __restrict__ gamma, int T,
    float* __restrict__ y, uint2* __restrict__ bpack, float* __restrict__ bscale) {
    __shared__ float sh[8];
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int w = tid >> 5;
    const int i0 = tid * 8;
    const float* src = x + size_t(t + 1) * kH + i0;
    const float4 a = *reinterpret_cast<const float4*>(src);
    const float4 b = *reinterpret_cast<const float4*>(src + 4);
    const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) ss = fmaf(v[k], v[k], ss);
    ss = warp_sum(ss);
    if (lane == 0) sh[w] = ss;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int i = 0; i < 8; ++i) s += sh[i];
        sh[0] = s;
    }
    __syncthreads();
    const float inv = rsqrtf(sh[0] / float(kH) + dflash2::kRmsEps);
    const float4 g0 = *reinterpret_cast<const float4*>(gamma + i0);
    const float4 g1 = *reinterpret_cast<const float4*>(gamma + i0 + 4);
    float outv[8];
    outv[0] = v[0] * inv * g0.x;
    outv[1] = v[1] * inv * g0.y;
    outv[2] = v[2] * inv * g0.z;
    outv[3] = v[3] * inv * g0.w;
    outv[4] = v[4] * inv * g1.x;
    outv[5] = v[5] * inv * g1.y;
    outv[6] = v[6] * inv * g1.z;
    outv[7] = v[7] * inv * g1.w;
    float* dst = y + size_t(t) * kH + i0;
    *reinterpret_cast<float4*>(dst) = make_float4(outv[0], outv[1], outv[2], outv[3]);
    *reinterpret_cast<float4*>(dst + 4) = make_float4(outv[4], outv[5], outv[6], outv[7]);
    q8_pack8_store(outv, tid, t, tid >> 2, kH / 32, bpack, bscale);
}

// Grouped dynamic causal conv over T noise rows (residual path):
//   o[t,e] = r[t,e] + (base[which,0,e] + dyn[t,which,0,g]) * x[t,e]
//                   + (t>0 ? (base[which,1,e] + dyn[t,which,1,g]) * x[t-1,e] : 0)
// When out == res_add the residual add is performed in place.
__global__ void __launch_bounds__(256) draft_conv_kernel(
    const float* __restrict__ x, const float* __restrict__ base,
    const float* __restrict__ dyn, int which, int T, float* __restrict__ out,
    const float* __restrict__ res_add) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int e = tid * 8;
    const int g = e >> 4;  // group (16 channels); all 8 belong to one group
    const int dbase = which * 256;
    const int base_w = which * 4096;
    const float4 x0a = *reinterpret_cast<const float4*>(x + size_t(t) * kH + e);
    const float4 x0b = *reinterpret_cast<const float4*>(x + size_t(t) * kH + e + 4);
    float4 x1a = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 x1b = make_float4(0.f, 0.f, 0.f, 0.f);
    if (t > 0) {
        x1a = *reinterpret_cast<const float4*>(x + size_t(t - 1) * kH + e);
        x1b = *reinterpret_cast<const float4*>(x + size_t(t - 1) * kH + e + 4);
    }
    const float d0 = dyn[size_t(t) * 512 + dbase + g];
    const float d1 = dyn[size_t(t) * 512 + dbase + 128 + g];
    const float* b0 = base + base_w + e;
    const float* b1 = base + base_w + kH + e;
    const float c0[8] = {b0[0] + d0, b0[1] + d0, b0[2] + d0, b0[3] + d0,
                         b0[4] + d0, b0[5] + d0, b0[6] + d0, b0[7] + d0};
    const float c1[8] = {b1[0] + d1, b1[1] + d1, b1[2] + d1, b1[3] + d1,
                         b1[4] + d1, b1[5] + d1, b1[6] + d1, b1[7] + d1};
    const float x0[8] = {x0a.x, x0a.y, x0a.z, x0a.w, x0b.x, x0b.y, x0b.z, x0b.w};
    const float x1[8] = {x1a.x, x1a.y, x1a.z, x1a.w, x1b.x, x1b.y, x1b.z, x1b.w};
    float r[8];
    if (res_add) {
        const float4 ra = *reinterpret_cast<const float4*>(res_add + size_t(t) * kH + e);
        const float4 rb = *reinterpret_cast<const float4*>(res_add + size_t(t) * kH + e + 4);
        r[0] = ra.x; r[1] = ra.y; r[2] = ra.z; r[3] = ra.w;
        r[4] = rb.x; r[5] = rb.y; r[6] = rb.z; r[7] = rb.w;
    } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) r[k] = 0.0f;
    }
    float o[8];
#pragma unroll
    for (int k = 0; k < 8; ++k)
        o[k] = r[k] + fmaf(c0[k], x0[k], c1[k] * x1[k]);
    float* dst = out + size_t(t) * kH + e;
    *reinterpret_cast<float4*>(dst) = make_float4(o[0], o[1], o[2], o[3]);
    *reinterpret_cast<float4*>(dst + 4) = make_float4(o[4], o[5], o[6], o[7]);
}

// Grouped dynamic causal conv fused with Q8_0 packed activation quantization
// (no residual, no intermediate f32 conv buffer written).
__global__ void __launch_bounds__(256) draft_conv_quant_kernel(
    const float* __restrict__ x, const float* __restrict__ base,
    const float* __restrict__ dyn, int which, int T, uint2* __restrict__ bpack,
    float* __restrict__ bscale) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int e = tid * 8;
    const int g = e >> 4;
    const int dbase = which * 256;
    const int base_w = which * 4096;
    const float4 x0a = *reinterpret_cast<const float4*>(x + size_t(t) * kH + e);
    const float4 x0b = *reinterpret_cast<const float4*>(x + size_t(t) * kH + e + 4);
    float4 x1a = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 x1b = make_float4(0.f, 0.f, 0.f, 0.f);
    if (t > 0) {
        x1a = *reinterpret_cast<const float4*>(x + size_t(t - 1) * kH + e);
        x1b = *reinterpret_cast<const float4*>(x + size_t(t - 1) * kH + e + 4);
    }
    const float d0 = dyn[size_t(t) * 512 + dbase + g];
    const float d1 = dyn[size_t(t) * 512 + dbase + 128 + g];
    const float* b0 = base + base_w + e;
    const float* b1 = base + base_w + kH + e;
    const float c0[8] = {b0[0] + d0, b0[1] + d0, b0[2] + d0, b0[3] + d0,
                         b0[4] + d0, b0[5] + d0, b0[6] + d0, b0[7] + d0};
    const float c1[8] = {b1[0] + d1, b1[1] + d1, b1[2] + d1, b1[3] + d1,
                         b1[4] + d1, b1[5] + d1, b1[6] + d1, b1[7] + d1};
    const float x0[8] = {x0a.x, x0a.y, x0a.z, x0a.w, x0b.x, x0b.y, x0b.z, x0b.w};
    const float x1[8] = {x1a.x, x1a.y, x1a.z, x1a.w, x1b.x, x1b.y, x1b.z, x1b.w};
    float o[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) o[k] = fmaf(c0[k], x0[k], c1[k] * x1[k]);
    q8_pack8_store(o, tid, t, tid >> 2, kH / 32, bpack, bscale);
}

// Q norm (128 dims, eps 1e-6) + NeoX RoPE for noise rows, fused with K/V noise
// row RMSNorm + RoPE + f16 store: one launch per layer covering q heads
// [0, T*16) and noise kv rows [T*16, T*16 + T*2).
__global__ void __launch_bounds__(128) draft_qkv_post_kernel(
    const float* __restrict__ qraw, const float* __restrict__ kraw,
    const float* __restrict__ vraw, const float* __restrict__ q_norm,
    const float* __restrict__ k_norm, int start_scalar, const int* __restrict__ start_dev,
    uint16_t* __restrict__ k_dst, uint16_t* __restrict__ v_dst, int T, float* __restrict__ qn,
    float theta_step) {
    __shared__ float sh[4];
    __shared__ float sv[128];
    const int start = dev_or_scalar(start_scalar, start_dev);
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (bid < T * kHeads) {
        const int t = bid / kHeads;
        const int h = bid % kHeads;
        const float* src = qraw + (size_t(t) * kHeads + h) * kD;
        const float x = src[tid];
        float ss = warp_sum(x * x);
        if (lane == 0) sh[warp] = ss;
        __syncthreads();
        if (tid == 0) {
            float s = 0.0f;
            for (int i = 0; i < 4; ++i) s += sh[i];
            sh[0] = s;
        }
        __syncthreads();
        const float inv = rsqrtf(sh[0] / float(kD) + dflash2::kRmsEps);
        sv[tid] = x * inv * q_norm[tid];
        __syncthreads();
        if (tid < 64) {
            const int pos = start + t;
            float phi = float(pos);
            for (int i = 0; i < tid; ++i) phi *= theta_step;
            const float cs = cosf(phi);
            const float sn = sinf(phi);
            const float x0 = sv[tid];
            const float x1 = sv[tid + 64];
            float* dst = qn + (size_t(t) * kHeads + h) * kD;
            dst[tid] = x0 * cs - x1 * sn;
            dst[tid + 64] = x0 * sn + x1 * cs;
        }
        return;
    }
    const int b2 = bid - T * kHeads;
    const int t = b2 / kKv;
    const int g = b2 % kKv;
    if (t >= T) return;
    const float* ksrc = kraw + size_t(t) * (kKv * kD) + g * kD;
    const float* vsrc = vraw + size_t(t) * (kKv * kD) + g * kD;
    const float x = ksrc[tid];
    float ss = warp_sum(x * x);
    if (lane == 0) sh[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int i = 0; i < 4; ++i) s += sh[i];
        sh[0] = s;
    }
    __syncthreads();
    const float inv = rsqrtf(sh[0] / float(kD) + dflash2::kRmsEps);
    sv[tid] = x * inv * k_norm[tid];
    __syncthreads();
    const int pos = start + t;
    uint16_t* krow = k_dst + size_t(t) * (kKv * kD) + g * kD;
    uint16_t* vrow = v_dst + size_t(t) * (kKv * kD) + g * kD;
    if (tid < 64) {
        float phi = float(pos);
        for (int i = 0; i < tid; ++i) phi *= theta_step;
        const float cs = cosf(phi);
        const float sn = sinf(phi);
        const float x0 = sv[tid];
        const float x1 = sv[tid + 64];
        krow[tid] = f2h(x0 * cs - x1 * sn);
        krow[tid + 64] = f2h(x0 * sn + x1 * cs);
    }
    vrow[tid] = f2h(vsrc[tid]);
}

// K RMSNorm + NeoX RoPE + f16 store, and V f16 store for CONTEXT ring rows.
__global__ void __launch_bounds__(128) draft_ctx_kv_store_kernel(
    const float* __restrict__ k_in, const float* __restrict__ v_in,
    const float* __restrict__ k_norm, uint16_t* __restrict__ k_dst,
    uint16_t* __restrict__ v_dst, int pos0, int T, float theta_step) {
    __shared__ float sh[4];
    __shared__ float sv[128];
    const int b = blockIdx.x;
    const int t = b / kKv;
    const int g = b % kKv;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* ksrc = k_in + size_t(t) * (kKv * kD) + g * kD;
    const float* vsrc = v_in + size_t(t) * (kKv * kD) + g * kD;
    const float x = ksrc[tid];
    float ss = warp_sum(x * x);
    if (lane == 0) sh[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int i = 0; i < 4; ++i) s += sh[i];
        sh[0] = s;
    }
    __syncthreads();
    const float inv = rsqrtf(sh[0] / float(kD) + dflash2::kRmsEps);
    sv[tid] = x * inv * k_norm[tid];
    __syncthreads();
    const int pos = pos0 + t;
    const int row = pos & (kWin - 1);
    uint16_t* krow = k_dst + size_t(row) * (kKv * kD) + g * kD;
    uint16_t* vrow = v_dst + size_t(row) * (kKv * kD) + g * kD;
    if (tid < 64) {
        float phi = float(pos);
        for (int i = 0; i < tid; ++i) phi *= theta_step;
        const float cs = cosf(phi);
        const float sn = sinf(phi);
        const float x0 = sv[tid];
        const float x1 = sv[tid + 64];
        krow[tid] = f2h(x0 * cs - x1 * sn);
        krow[tid + 64] = f2h(x0 * sn + x1 * cs);
    }
    vrow[tid] = f2h(vsrc[tid]);
}

__device__ __forceinline__ float qk_dot4(const float q[4], const uint2& kr) {
    const __half2 kh0 = *reinterpret_cast<const __half2*>(&kr.x);
    const __half2 kh1 = *reinterpret_cast<const __half2*>(&kr.y);
    const float2 kf0 = __half22float2(kh0);
    const float2 kf1 = __half22float2(kh1);
    float dot = fmaf(q[0], kf0.x, fmaf(q[1], kf0.y, fmaf(q[2], kf1.x, q[3] * kf1.y)));
    dot += __shfl_xor_sync(0xffffffffu, dot, 16);
    dot += __shfl_xor_sync(0xffffffffu, dot, 8);
    dot += __shfl_xor_sync(0xffffffffu, dot, 4);
    dot += __shfl_xor_sync(0xffffffffu, dot, 2);
    dot += __shfl_xor_sync(0xffffffffu, dot, 1);
    return dot * kAttnScale;
}

__device__ __forceinline__ void pv_acc4(const uint2& vr, float wgt, float acc[4]) {
    const __half2 vh0 = *reinterpret_cast<const __half2*>(&vr.x);
    const __half2 vh1 = *reinterpret_cast<const __half2*>(&vr.y);
    const float2 vf0 = __half22float2(vh0);
    const float2 vf1 = __half22float2(vh1);
    acc[0] = fmaf(wgt, vf0.x, acc[0]);
    acc[1] = fmaf(wgt, vf0.y, acc[1]);
    acc[2] = fmaf(wgt, vf1.x, acc[2]);
    acc[3] = fmaf(wgt, vf1.y, acc[3]);
}

// Split-K sliding-window GQA attention over the 2048-token draft KV ring.
// One block per (split, kv_head, noise token t): 8 warps = the 8 query heads
// sharing kv head g, so each K/V tile is staged once in shared memory and
// reused 8x. Partials [S][8][16] are merged (plus transient noise keys) by
// draft_attention_combine_kernel.
constexpr int kAttnChunk = (kWin + dflash2::kAttnSplits - 1) / dflash2::kAttnSplits;
constexpr int kAttnTile = 32;                            // shared tile keys

__global__ void __launch_bounds__(256) draft_attention_split_kernel(
    const float* __restrict__ qn, const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache, int start_scalar, const int* __restrict__ start_dev,
    float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l) {
    const int split = blockIdx.x;
    const int g = blockIdx.y;
    const int t = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h = g * 8 + warp;
    const int start = dev_or_scalar(start_scalar, start_dev);
    const int qpos = start + t;
    int lo = qpos - (kWin - 1);
    if (lo < 0) lo = 0;
    const int hi = start - 1;
    const int nctx = (hi >= lo) ? (hi - lo + 1) : 0;
    const int cbeg = split * kAttnChunk;
    const int cend = min(cbeg + kAttnChunk, nctx);
    if (cbeg >= cend) return;  // nothing active; combine only reads active splits
    const int pidx = (split * kT + t) * kHeads + h;
    // 4 groups of 8 lanes per warp: each group owns 16 dims/lane and processes
    // every 4th key, so one warp handles 4 keys per iteration with only 3
    // shuffles per key (vs 32 lanes/key + 5 shuffles in the dense layout).
    const int grp = lane >> 3;
    const int sub = lane & 7;
    // Dim mapping: lane (grp,sub) owns dims 8*sub..8*sub+7 (from uint4 sub)
    // and 64+8*sub..+7 (from uint4 sub+8) so each 8-lane shared load phase is
    // a conflict-free contiguous 128 B line.
    const float* qbase = qn + (size_t(t) * kHeads + h) * kD;
    const float4 q0 = *reinterpret_cast<const float4*>(qbase + sub * 8);
    const float4 q1 = *reinterpret_cast<const float4*>(qbase + sub * 8 + 4);
    const float4 q2 = *reinterpret_cast<const float4*>(qbase + 64 + sub * 8);
    const float4 q3 = *reinterpret_cast<const float4*>(qbase + 64 + sub * 8 + 4);
    const float q[16] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w,
                         q2.x, q2.y, q2.z, q2.w, q3.x, q3.y, q3.z, q3.w};
    __shared__ __align__(16) uint4 sK[kAttnTile * 16];
    __shared__ __align__(16) uint4 sV[kAttnTile * 16];
    float m = -1.0e30f;
    float l = 0.0f;
    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;
    const size_t row_stride = size_t(kKv * kD);
    for (int kb = cbeg; kb < cend; kb += kAttnTile) {
        const int n = min(kAttnTile, cend - kb);
        for (int i = tid; i < n * 16; i += 256) {
            const int k = i >> 4;
            const int c = i & 15;
            const int slot = (lo + kb + k) & (kWin - 1);
            const size_t off = size_t(slot) * row_stride + size_t(g) * kD + c * 8;
            sK[i] = *reinterpret_cast<const uint4*>(k_cache + off);
            sV[i] = *reinterpret_cast<const uint4*>(v_cache + off);
        }
        __syncthreads();
        const uint4* sK4 = sK;
        const uint4* sV4 = sV;
        if (n == kAttnTile) {
            // Fast path: all 4 groups active in every iteration (full tile).
#pragma unroll 1
            for (int base = 0; base < n; base += 4) {
                const int k = base + grp;
                const uint4 ka = sK4[k * 16 + sub];
                const uint4 kb4 = sK4[k * 16 + sub + 8];
                const uint4 va = sV4[k * 16 + sub];
                const uint4 vb = sV4[k * 16 + sub + 8];
                const uint32_t kw[8] = {ka.x, ka.y, ka.z, ka.w, kb4.x, kb4.y, kb4.z, kb4.w};
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&kw[2 * w]));
                    const float2 f1 =
                        __half22float2(*reinterpret_cast<const __half2*>(&kw[2 * w + 1]));
                    d0 = fmaf(q[4 * w + 0], f0.x, d0);
                    d1 = fmaf(q[4 * w + 1], f0.y, d1);
                    d2 = fmaf(q[4 * w + 2], f1.x, d2);
                    d3 = fmaf(q[4 * w + 3], f1.y, d3);
                }
                float dot = (d0 + d1) + (d2 + d3);
                dot += __shfl_xor_sync(0xffffffffu, dot, 1);
                dot += __shfl_xor_sync(0xffffffffu, dot, 2);
                dot += __shfl_xor_sync(0xffffffffu, dot, 4);
                const float score = dot * kAttnScale;
                const uint32_t vw[8] = {va.x, va.y, va.z, va.w, vb.x, vb.y, vb.z, vb.w};
                if (score > m) {
                    const float alpha = __expf(m - score);
                    l *= alpha;
#pragma unroll
                    for (int i = 0; i < 16; ++i) acc[i] *= alpha;
                    m = score;
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const float2 f0 =
                            __half22float2(*reinterpret_cast<const __half2*>(&vw[2 * w]));
                        const float2 f1 =
                            __half22float2(*reinterpret_cast<const __half2*>(&vw[2 * w + 1]));
                        acc[4 * w + 0] += f0.x;
                        acc[4 * w + 1] += f0.y;
                        acc[4 * w + 2] += f1.x;
                        acc[4 * w + 3] += f1.y;
                    }
                    l += 1.0f;
                } else {
                    const float wgt = __expf(score - m);
                    l += wgt;
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const float2 f0 =
                            __half22float2(*reinterpret_cast<const __half2*>(&vw[2 * w]));
                        const float2 f1 =
                            __half22float2(*reinterpret_cast<const __half2*>(&vw[2 * w + 1]));
                        acc[4 * w + 0] = fmaf(wgt, f0.x, acc[4 * w + 0]);
                        acc[4 * w + 1] = fmaf(wgt, f0.y, acc[4 * w + 1]);
                        acc[4 * w + 2] = fmaf(wgt, f1.x, acc[4 * w + 2]);
                        acc[4 * w + 3] = fmaf(wgt, f1.y, acc[4 * w + 3]);
                    }
                }
            }
        } else {
            for (int base = 0; base < n; base += 4) {
                const int k = base + grp;
                const bool act = k < n;
                float dot = 0.0f;
                uint4 va, vb;
                if (act) {
                    const uint4 ka = sK4[k * 16 + sub];
                    const uint4 kb4 = sK4[k * 16 + sub + 8];
                    va = sV4[k * 16 + sub];
                    vb = sV4[k * 16 + sub + 8];
                    const uint32_t kw[8] = {ka.x, ka.y, ka.z, ka.w, kb4.x, kb4.y, kb4.z, kb4.w};
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const float2 f0 =
                            __half22float2(*reinterpret_cast<const __half2*>(&kw[2 * w]));
                        const float2 f1 =
                            __half22float2(*reinterpret_cast<const __half2*>(&kw[2 * w + 1]));
                        d0 = fmaf(q[4 * w + 0], f0.x, d0);
                        d1 = fmaf(q[4 * w + 1], f0.y, d1);
                        d2 = fmaf(q[4 * w + 2], f1.x, d2);
                        d3 = fmaf(q[4 * w + 3], f1.y, d3);
                    }
                    dot = (d0 + d1) + (d2 + d3);
                }
                dot += __shfl_xor_sync(0xffffffffu, dot, 1);
                dot += __shfl_xor_sync(0xffffffffu, dot, 2);
                dot += __shfl_xor_sync(0xffffffffu, dot, 4);
                if (act) {
                    const float score = dot * kAttnScale;
                    const uint32_t vw[8] = {va.x, va.y, va.z, va.w, vb.x, vb.y, vb.z, vb.w};
                    if (score > m) {
                        const float alpha = __expf(m - score);
                        l *= alpha;
#pragma unroll
                        for (int i = 0; i < 16; ++i) acc[i] *= alpha;
                        m = score;
#pragma unroll
                        for (int w = 0; w < 4; ++w) {
                            const float2 f0 =
                                __half22float2(*reinterpret_cast<const __half2*>(&vw[2 * w]));
                            const float2 f1 =
                                __half22float2(*reinterpret_cast<const __half2*>(&vw[2 * w + 1]));
                            acc[4 * w + 0] += f0.x;
                            acc[4 * w + 1] += f0.y;
                            acc[4 * w + 2] += f1.x;
                            acc[4 * w + 3] += f1.y;
                        }
                        l += 1.0f;
                    } else {
                        const float wgt = __expf(score - m);
                        l += wgt;
#pragma unroll
                        for (int w = 0; w < 4; ++w) {
                            const float2 f0 =
                                __half22float2(*reinterpret_cast<const __half2*>(&vw[2 * w]));
                            const float2 f1 =
                                __half22float2(*reinterpret_cast<const __half2*>(&vw[2 * w + 1]));
                            acc[4 * w + 0] = fmaf(wgt, f0.x, acc[4 * w + 0]);
                            acc[4 * w + 1] = fmaf(wgt, f0.y, acc[4 * w + 1]);
                            acc[4 * w + 2] = fmaf(wgt, f1.x, acc[4 * w + 2]);
                            acc[4 * w + 3] = fmaf(wgt, f1.y, acc[4 * w + 3]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    // Merge the 4 key-groups: lane (grp2, sub) holds the same 16 dims for
    // group grp2; shuffle each group's state into the grp==0 lanes.
    float mall = -1.0e30f;
    float lsum = 0.0f;
    float accm[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) accm[i] = 0.0f;
#pragma unroll
    for (int g2 = 0; g2 < 4; ++g2) {
        const float mg = __shfl_sync(0xffffffffu, m, g2 * 8 + sub);
        const float lg = __shfl_sync(0xffffffffu, l, g2 * 8 + sub);
        float ag[16];
#pragma unroll
        for (int i = 0; i < 16; ++i)
            ag[i] = __shfl_sync(0xffffffffu, acc[i], g2 * 8 + sub);
        if (lg > 0.0f) {
            const float newmax = fmaxf(mall, mg);
            const float a = __expf(mall - newmax);
            const float b = __expf(mg - newmax);
            lsum = lsum * a + lg * b;
#pragma unroll
            for (int i = 0; i < 16; ++i) accm[i] = fmaf(accm[i], a, b * ag[i]);
            mall = newmax;
        }
    }
    if (grp == 0) {
        float* dst = part_acc + size_t(pidx) * kD;
        *reinterpret_cast<float4*>(dst + sub * 8) =
            make_float4(accm[0], accm[1], accm[2], accm[3]);
        *reinterpret_cast<float4*>(dst + sub * 8 + 4) =
            make_float4(accm[4], accm[5], accm[6], accm[7]);
        *reinterpret_cast<float4*>(dst + 64 + sub * 8) =
            make_float4(accm[8], accm[9], accm[10], accm[11]);
        *reinterpret_cast<float4*>(dst + 64 + sub * 8 + 4) =
            make_float4(accm[12], accm[13], accm[14], accm[15]);
        if (sub == 0) {
            part_m[pidx] = mall;
            part_l[pidx] = lsum;
        }
    }
}

// Merges the active context partials per (t, h), folds the t+1 transient noise
// keys, and fuses the Q8_0 packed activation quantization of attn_out.
__global__ void __launch_bounds__(32) draft_attention_combine_kernel(
    const float* __restrict__ qn, const uint16_t* __restrict__ noise_k,
    const uint16_t* __restrict__ noise_v, float* __restrict__ part_acc,
    const float* __restrict__ part_m, const float* __restrict__ part_l, int start_scalar,
    const int* __restrict__ start_dev, uint2* __restrict__ bpack, float* __restrict__ bscale) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int g = h >> 3;
    const int lane = threadIdx.x;
    const float4 qv =
        *reinterpret_cast<const float4*>(qn + (size_t(t) * kHeads + h) * kD + lane * 4);
    const float q[4] = {qv.x, qv.y, qv.z, qv.w};
    float m = -1.0e30f;
    float l = 0.0f;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    const size_t nstride = size_t(kKv * kD);
    for (int j = 0; j <= t; ++j) {
        const size_t off = size_t(j) * nstride + size_t(g) * kD + lane * 4;
        const uint2 kr = *reinterpret_cast<const uint2*>(noise_k + off);
        const float score = qk_dot4(q, kr);
        const float mnew = fmaxf(m, score);
        const float alpha = __expf(m - mnew);
        const float wgt = __expf(score - mnew);
        l = fmaf(l, alpha, wgt);
        m = mnew;
        acc[0] *= alpha;
        acc[1] *= alpha;
        acc[2] *= alpha;
        acc[3] *= alpha;
        const uint2 vr = *reinterpret_cast<const uint2*>(noise_v + off);
        pv_acc4(vr, wgt, acc);
    }
    const int start = dev_or_scalar(start_scalar, start_dev);
    int lo = start + t - (kWin - 1);
    if (lo < 0) lo = 0;
    const int hi = start - 1;
    const int nctx = (hi >= lo) ? (hi - lo + 1) : 0;
    int nact = (nctx + kAttnChunk - 1) / kAttnChunk;
    if (nact > dflash2::kAttnSplits) nact = dflash2::kAttnSplits;
    for (int s = 0; s < nact; ++s) {
        const int pidx = (s * kT + t) * kHeads + h;
        const float ls = part_l[pidx];
        if (ls <= 0.0f) continue;
        const float ms = part_m[pidx];
        const float4 as = *reinterpret_cast<const float4*>(part_acc + size_t(pidx) * kD +
                                                           lane * 4);
        const float mall = fmaxf(m, ms);
        const float a = __expf(m - mall);
        const float b = __expf(ms - mall);
        l = fmaf(l, a, ls * b);
        acc[0] = fmaf(acc[0], a, b * as.x);
        acc[1] = fmaf(acc[1], a, b * as.y);
        acc[2] = fmaf(acc[2], a, b * as.z);
        acc[3] = fmaf(acc[3], a, b * as.w);
        m = mall;
    }
    const float invl = l > 0.0f ? 1.0f / l : 0.0f;
    const float o0 = acc[0] * invl;
    const float o1 = acc[1] * invl;
    const float o2 = acc[2] * invl;
    const float o3 = acc[3] * invl;
    // Quant block = 32 dims = 8 lanes x 4 floats (q = lane>>3, p = lane&7).
    float mx = fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3)));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
    const float qinv = mx > 0.0f ? 127.0f / mx : 0.0f;
    const float sc = mx / 127.0f;
    const uint32_t w = pack_i8x4(o0, o1, o2, o3, qinv);
    const uint32_t whi = __shfl_down_sync(0xffffffffu, w, 4);
    const int qblk = lane >> 3;
    const int p = lane & 7;
    const int b = h * 4 + qblk;
    if (p < 4) {
        constexpr int nb = kH / 32;
        const int nt = t >> 3;
        const int gtok = t & 7;
        bpack[(size_t(nt) * size_t(nb) + size_t(b)) * 32 + size_t(gtok * 4 + p)] =
            make_uint2(w, whi);
        if (p == 0) bscale[size_t(b) * 16 + size_t(t)] = sc;
    }
}

// SwiGLU over gate/up [T][6144] fused with Q8_0 packed activation quantization
// of the result (no intermediate f32 `mid` buffer written/read).
__global__ void __launch_bounds__(256) draft_swiglu_quant_kernel(
    const float* __restrict__ gate, const float* __restrict__ up, int T,
    uint2* __restrict__ bpack, float* __restrict__ bscale) {
    const int chunk = blockIdx.x;  // 3 x 2048-element chunks
    const int t = blockIdx.y;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int e = chunk * 2048 + tid * 8;
    const float4 g0 = *reinterpret_cast<const float4*>(gate + size_t(t) * kInter + e);
    const float4 g1 = *reinterpret_cast<const float4*>(gate + size_t(t) * kInter + e + 4);
    const float4 u0 = *reinterpret_cast<const float4*>(up + size_t(t) * kInter + e);
    const float4 u1 = *reinterpret_cast<const float4*>(up + size_t(t) * kInter + e + 4);
    float outv[8];
    outv[0] = (g0.x / (1.0f + __expf(-g0.x))) * u0.x;
    outv[1] = (g0.y / (1.0f + __expf(-g0.y))) * u0.y;
    outv[2] = (g0.z / (1.0f + __expf(-g0.z))) * u0.z;
    outv[3] = (g0.w / (1.0f + __expf(-g0.w))) * u0.w;
    outv[4] = (g1.x / (1.0f + __expf(-g1.x))) * u1.x;
    outv[5] = (g1.y / (1.0f + __expf(-g1.y))) * u1.y;
    outv[6] = (g1.z / (1.0f + __expf(-g1.z))) * u1.z;
    outv[7] = (g1.w / (1.0f + __expf(-g1.w))) * u1.w;
    const int b_glob = chunk * 64 + (tid >> 2);
    q8_pack8_store(outv, tid, t, b_glob, kInter / 32, bpack, bscale);
}

__global__ void draft_gather_ctx_kernel(const float* __restrict__ src, int ctx_start, int r0,
                                        int Tch, int is_ring, float* __restrict__ dst) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = Tch * kH;
    if (idx >= total) return;
    const int r = idx >> 11;
    const int e = idx & (kH - 1);
    const int pos = ctx_start + r0 + r;
    const int sr = is_ring ? (pos & (kWin - 1)) : (r0 + r);
    dst[idx] = src[size_t(sr) * kH + e];
}

// Commits context rows [ctx_start + r0, ctx_start + r0 + Tch) of projected
// target hidden into the draft KV ring for every draft layer. `src` is either
// the target_hidden ring (is_ring=1) or contiguous rows (is_ring=0, stride
// 2048 from row r0). Tch <= 16.
void commit_ctx_rows(DFlash2Gpu& d, const float* src, int ctx_start, int r0, int Tch,
                     int is_ring, cudaStream_t stream) {
    const float theta_step = float(std::pow(double(dflash2::kRopeTheta), -2.0 / 128.0));
    const int blocks = (Tch * kH + 255) / 256;
    draft_gather_ctx_kernel<<<blocks, 256, 0, stream>>>(src, ctx_start, r0, Tch, is_ring,
                                                        d.ctx_chunk);
    DFQ8_QUANT(d.ctx_chunk, Tch, kH, d.dense, stream);
    for (int l = 0; l < dflash2::kLayers; ++l) {
        DFlash2LayerGpu& L = d.layers[l];
        uint16_t* kcache_l = d.k_cache + size_t(l) * kWin * (kKv * kD);
        uint16_t* vcache_l = d.v_cache + size_t(l) * kWin * (kKv * kD);
        DFQ8_GEMM(L.k_proj, Tch, d.dense, d.ctx_k, stream);
        DFQ8_GEMM(L.v_proj, Tch, d.dense, d.ctx_v, stream);
        draft_ctx_kv_store_kernel<<<Tch * kKv, 128, 0, stream>>>(
            d.ctx_k, d.ctx_v, L.k_norm, kcache_l, vcache_l, ctx_start + r0, Tch, theta_step);
    }
}

// P5B-2D: quantize tap rows selected along the winning path into the packed
// Q8 mma B-fragment layout (identical bytes to q8_quantize_launch for the
// gathered rows, but reading row path.node[tok] instead of row tok).
template <int NT>
__global__ void __launch_bounds__(32) df_quantize_taps_path_kernel(
    const float* __restrict__ x, int T, int I, int nb, RollbackPath path,
    uint2* __restrict__ bpack, float* __restrict__ bscale) {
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
            const int row = path.node[tok];
            const float* p = x + size_t(row) * size_t(I) + kbase;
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
    }
}

}  // namespace

void dflash2_project_taps_to_ring_launch(DFlash2Gpu& d, const float* taps_packed, int T, int pos0,
                                         cudaStream_t stream) {
    if (!d.loaded || T <= 0) return;
    DFQ8_QUANT(taps_packed, T, dflash2::kFcIn, d.dense, stream);
    DFQ8_GEMM(d.fc, T, d.dense, d.fc_out, stream);
    draft_rmsnorm_scatter_kernel<<<T, 256, 0, stream>>>(d.fc_out, d.hidden_norm, T, pos0, 1,
                                                        d.target_hidden_ring);
}

void dflash2_project_taps_to_ring_path_launch(DFlash2Gpu& d, const float* taps_packed,
                                              const RollbackPath& path, int pos0,
                                              cudaStream_t stream) {
    const int T = path.produced;
    if (!d.loaded || T <= 0) return;
    constexpr int I = dflash2::kFcIn;
    const int nb = I / 32;
    subprof_begin("df.quant", stream);
    if (T <= 8)
        df_quantize_taps_path_kernel<1><<<nb, 32, 0, stream>>>(
            taps_packed, T, I, nb, path, d.dense.bpack, d.dense.bscale);
    else
        df_quantize_taps_path_kernel<2><<<nb, 32, 0, stream>>>(
            taps_packed, T, I, nb, path, d.dense.bpack, d.dense.bscale);
    subprof_end("df.quant", stream);
    DFQ8_GEMM(d.fc, T, d.dense, d.fc_out, stream);
    draft_rmsnorm_scatter_kernel<<<T, 256, 0, stream>>>(d.fc_out, d.hidden_norm, T, pos0, 1,
                                                        d.target_hidden_ring);
}

void dflash2_project_taps_linear_launch(DFlash2Gpu& d, const float* taps_packed, int T, float* out,
                                        cudaStream_t stream) {
    if (!d.loaded || T <= 0) return;
    DFQ8_QUANT(taps_packed, T, dflash2::kFcIn, d.dense, stream);
    DFQ8_GEMM(d.fc, T, d.dense, d.fc_out, stream);
    draft_rmsnorm_scatter_kernel<<<T, 256, 0, stream>>>(d.fc_out, d.hidden_norm, T, 0, 0, out);
}

// hidden_proj consumes the Q8 packed draft_hidden written by the fused
// draft_final_norm_quant_kernel at the end of dflash2_forward_launch.
void dflash2_hidden_proj_launch(DFlash2Gpu& d, int T, cudaStream_t stream) {
    if (!d.loaded || T <= 0) return;
    DFQ8_GEMM(d.hidden_proj, T, d.dense, d.h_proj, stream);
}

void dflash2_commit_ctx_launch(DFlash2Gpu& d, int pos0, int T, cudaStream_t stream) {
    if (!d.loaded || T <= 0) return;
    for (int r0 = 0; r0 < T; r0 += 16) {
        const int Tch = std::min(16, T - r0);
        commit_ctx_rows(d, d.target_hidden_ring, pos0 + r0, 0, Tch, 1, stream);
    }
}

void dflash2_forward_launch(DFlash2Gpu& d, int start, const float* ctx_hidden, int ctx_len,
                            bool ctx_is_ring, cudaStream_t stream, const int* start_dev) {
    if (!d.loaded) return;
    const float theta_step = float(std::pow(double(dflash2::kRopeTheta), -2.0 / 128.0));
    // Optional legacy full-context API: commit only the rows explicitly passed
    // in (callers that already committed via dflash2_commit_ctx_launch pass
    // ctx_len = 0).
    if (ctx_hidden != nullptr && ctx_len > 0) {
        const int ctx_start = start - ctx_len;
        for (int r0 = 0; r0 < ctx_len; r0 += 16) {
            const int Tch = std::min(16, ctx_len - r0);
            commit_ctx_rows(d, ctx_hidden, ctx_start, r0, Tch, ctx_is_ring ? 1 : 0, stream);
        }
    }
    // hidden = noise_embedding (copy kernel keeps the draft pass graph-capturable)
    draft_copy_f4_kernel<<<kT * kH / (4 * 256), 256, 0, stream>>>(
        reinterpret_cast<const float4*>(d.noise_embed_dev), kT * kH / 4,
        reinterpret_cast<float4*>(d.hidden));
    const size_t part_scalars = size_t(dflash2::kAttnSplits) * kT * kHeads;
    float* part_acc = d.attn_part;
    float* part_m = d.attn_part + part_scalars * kD;
    float* part_l = part_m + part_scalars;
    uint2* bp = d.dense.bpack;
    float* bs = d.dense.bscale;
    for (int l = 0; l < dflash2::kLayers; ++l) {
        DFlash2LayerGpu& L = d.layers[l];
        uint16_t* kcache_l = d.k_cache + size_t(l) * kWin * (kKv * kD);
        uint16_t* vcache_l = d.v_cache + size_t(l) * kWin * (kKv * kD);
        // ---- noise block (context K/V already resident in the ring) ----
        subprof_begin("df.rmsnorm", stream);
        draft_rmsnorm_quant_kernel<<<kT, 256, 0, stream>>>(d.hidden, L.input_layernorm, kT, d.hn,
                                                           bp, bs);
        subprof_end("df.rmsnorm", stream);
        DFQ8_GEMM(L.attn_conv_proj, kT, d.dense, d.dyn, stream);
        subprof_begin("df.conv", stream);
        draft_conv_quant_kernel<<<kT, 256, 0, stream>>>(d.hn, L.attn_base, d.dyn, 0, kT, bp, bs);
        subprof_end("df.conv", stream);
        q8_gemm_packed_multi_t8_launch(L.q_proj, d.qraw, L.k_proj, d.kraw, &L.v_proj, d.vraw,
                                       d.dense, stream);
        subprof_begin("df.rope", stream);
        draft_qkv_post_kernel<<<kT * (kHeads + kKv), 128, 0, stream>>>(
            d.qraw, d.kraw, d.vraw, L.q_norm, L.k_norm, start, start_dev, d.noise_k, d.noise_v,
            kT, d.qn, theta_step);
        subprof_end("df.rope", stream);
        subprof_begin("df.attn_split", stream);
        draft_attention_split_kernel<<<dim3(dflash2::kAttnSplits, kKv, kT), 256, 0, stream>>>(
            d.qn, kcache_l, vcache_l, start, start_dev, part_acc, part_m, part_l);
        subprof_end("df.attn_split", stream);
        subprof_begin("df.attn_comb", stream);
        draft_attention_combine_kernel<<<dim3(kHeads, kT), 32, 0, stream>>>(
            d.qn, d.noise_k, d.noise_v, part_acc, part_m, part_l, start, start_dev, bp, bs);
        subprof_end("df.attn_comb", stream);
        q8_gemm_packed_conv_t8_launch(L.o_proj, d.dense, L.attn_base, d.dyn, 1, d.hidden,
                                      stream);
        // ---- MLP ----
        subprof_begin("df.rmsnorm", stream);
        draft_rmsnorm_quant_kernel<<<kT, 256, 0, stream>>>(
            d.hidden, L.post_attention_layernorm, kT, d.hn2, bp, bs);
        subprof_end("df.rmsnorm", stream);
        DFQ8_GEMM(L.mlp_conv_proj, kT, d.dense, d.dyn2, stream);
        subprof_begin("df.conv", stream);
        draft_conv_quant_kernel<<<kT, 256, 0, stream>>>(d.hn2, L.mlp_base, d.dyn2, 0, kT, bp,
                                                        bs);
        subprof_end("df.conv", stream);
        q8_gemm_packed_multi_t8_launch(L.gate_proj, d.gate, L.up_proj, d.up, nullptr, nullptr,
                                       d.dense, stream);
        subprof_begin("df.swiglu", stream);
        draft_swiglu_quant_kernel<<<dim3(3, kT), 256, 0, stream>>>(d.gate, d.up, kT, bp, bs);
        subprof_end("df.swiglu", stream);
        q8_gemm_packed_conv_t8_launch(L.down_proj, d.dense, L.mlp_base, d.dyn2, 1, d.hidden,
                                      stream);
    }
    draft_final_norm_quant_kernel<<<7, 256, 0, stream>>>(d.hidden, d.final_norm, 7, d.draft_hidden,
                                                         bp, bs);
}

}  // namespace q4
