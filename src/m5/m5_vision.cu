// Phase M5-4: Pixtral 30-block ViT CUDA encoder (sm_86, 0 permanent VRAM).
//
// Pipeline (per image, every device allocation freed before return):
//   patches -> patch_embd GEMM -> pre_ln RMSNorm -> 30 x {
//     ln1 RMSNorm, Q/K/V GEMMs, 2D RoPE (adjacent pairs, halves 64/32),
//     non-causal FlashAttention (online softmax, explicit m16n8k16 MMA),
//     out-proj residual GEMM, ln2 RMSNorm, gate/up GEMM+SwiGLU, down residual
//   } -> mm.input_norm -> 2x2 patch merger gather -> 8192->2048 GEMM ->
//   2048->3072 GELU GEMM -> 3072->3072 GEMM -> D2H F32 rows.
//
// All weight tiles are streamed raw (Q8_0/BF16/F32) from the host mmap into a
// double-buffered pinned H2D ring (2 x 8 MiB) and dequantized once on GPU
// into a single 16 MiB (F32 mode: 32 MiB) staging tile consumed by the GEMM.
// Peak transient VRAM is dominated by a 5*S2 activation arena (S2 =
// Np*2048*element_size) and is <= ~269 MiB for the 1540x1540 max square.
//
// A runtime FP32 reference path (CUDA-core SGEMM/attention/norms) is provided
// for exactness verification; it is selected by M5VisionOptions::f32_reference.

#include "m5/m5_vision.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace m5 {
namespace detail {

namespace {

namespace wmma = nvcuda::wmma;

double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

inline float host_half_to_float(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            float v = float(mant) * 5.9604644775390625e-8f;  // 2^-24
            return sign ? -v : v;
        }
    } else if (exp == 31) {
        f = sign | 0x7f800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

// Saturate F16 conversions to the finite F16 range. Pixtral ViT residual
// streams can contain large activation outliers; SwiGLU / GELU products on
// such tokens can exceed 65504, and an Inf stored in F16 turns into NaN in the
// following GEMM (Inf * 0 weights). Saturating keeps the value finite while
// leaving every in-range activation bit-identical (NaN still propagates).
__device__ __forceinline__ float f16_sat(float v) {
    if (v > 65504.0f) return 65504.0f;
    if (v < -65504.0f) return -65504.0f;
    return v;
}

__device__ __forceinline__ __half to_half_sat(float v) {
    return __float2half_rn(f16_sat(v));
}

__device__ __forceinline__ unsigned pack_half2(float a, float b) {
    __half2 h = __floats2half2_rn(f16_sat(a), f16_sat(b));
    return *reinterpret_cast<unsigned*>(&h);
}

__device__ __forceinline__ void mma_m16n8k16(float d[4], const unsigned a[4],
                                             const unsigned b[2], const float c[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__device__ __forceinline__ void unpack8_half(uint4 raw, float v[8]) {
    float2 p0 = __half22float2(*reinterpret_cast<__half2*>(&raw.x));
    float2 p1 = __half22float2(*reinterpret_cast<__half2*>(&raw.y));
    float2 p2 = __half22float2(*reinterpret_cast<__half2*>(&raw.z));
    float2 p3 = __half22float2(*reinterpret_cast<__half2*>(&raw.w));
    v[0] = p0.x; v[1] = p0.y;
    v[2] = p1.x; v[3] = p1.y;
    v[4] = p2.x; v[5] = p2.y;
    v[6] = p3.x; v[7] = p3.y;
}

__device__ __forceinline__ uint4 pack8_half(const float v[8]) {
    uint4 out;
    out.x = pack_half2(v[0], v[1]);
    out.y = pack_half2(v[2], v[3]);
    out.z = pack_half2(v[4], v[5]);
    out.w = pack_half2(v[6], v[7]);
    return out;
}

__device__ __forceinline__ void cp_async16(void* smem_dst, const void* gmem_src) {
    unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem_src));
}

__device__ __forceinline__ void epi_store_f16(__half* p, float v, int epi) {
    switch (epi) {
        case 0:
            *p = to_half_sat(v);
            break;
        case 1:
            *p = to_half_sat(__half2float(*p) + v);
            break;
        case 2: {
            const float g = __half2float(*p);
            const float silu = g / (1.0f + expf(-g));
            *p = to_half_sat(silu * v);
            break;
        }
        default: {
            const float k = 0.7978845608028654f;
            const float y = 0.5f * v * (1.0f + tanhf(k * (v + 0.044715f * v * v * v)));
            *p = to_half_sat(y);
            break;
        }
    }
}

__device__ __forceinline__ void epi_store_f32(float* p, float v, int epi) {
    switch (epi) {
        case 0:
            *p = v;
            break;
        case 1:
            *p = *p + v;
            break;
        case 2: {
            const float g = *p;
            const float silu = g / (1.0f + expf(-g));
            *p = silu * v;
            break;
        }
        default: {
            const float k = 0.7978845608028654f;
            *p = 0.5f * v * (1.0f + tanhf(k * (v + 0.044715f * v * v * v)));
            break;
        }
    }
}

// ---------------------------------------------------------------------------
// Weight tile dequantization kernels: raw GGUF tile -> staging F16/F32.
// ---------------------------------------------------------------------------

template <bool OUT_F32>
__global__ void __launch_bounds__(256) dequant_q8_tile_kernel(
    const uint8_t* __restrict__ raw, void* __restrict__ out, int K, int Kpad) {
    __shared__ __align__(16) uint8_t sraw[8192];
    const int row = blockIdx.x;
    const int nblk = K / 32;
    const int row_bytes = nblk * 34;
    const uint8_t* rp = raw + size_t(row) * size_t(row_bytes);
    const int tid = threadIdx.x;
    const bool use_smem = row_bytes <= 8192;
    if (use_smem) {
        const int nvec = row_bytes / 16;
        for (int v = tid; v < nvec; v += 256) {
            reinterpret_cast<uint4*>(sraw)[v] = reinterpret_cast<const uint4*>(rp)[v];
        }
        for (int b = nvec * 16 + tid; b < row_bytes; b += 256) sraw[b] = rp[b];
        __syncthreads();
    }
    const uint8_t* src = use_smem ? sraw : rp;
    for (int b = tid; b < nblk; b += 256) {
        const uint8_t* blk = src + size_t(b) * 34;
        const __half* scale = reinterpret_cast<const __half*>(blk);
        const float d = __half2float(*scale);
        const int8_t* q = reinterpret_cast<const int8_t*>(blk + 2);
        if (OUT_F32) {
            float* dst = reinterpret_cast<float*>(out) + size_t(row) * size_t(Kpad) + b * 32;
            for (int i = 0; i < 32; i += 4) {
                float4 v;
                v.x = d * float(q[i + 0]);
                v.y = d * float(q[i + 1]);
                v.z = d * float(q[i + 2]);
                v.w = d * float(q[i + 3]);
                *reinterpret_cast<float4*>(dst + i) = v;
            }
        } else {
            __half* dst = reinterpret_cast<__half*>(out) + size_t(row) * size_t(Kpad) + b * 32;
            for (int i = 0; i < 32; i += 8) {
                uint4 v;
                v.x = pack_half2(d * float(q[i + 0]), d * float(q[i + 1]));
                v.y = pack_half2(d * float(q[i + 2]), d * float(q[i + 3]));
                v.z = pack_half2(d * float(q[i + 4]), d * float(q[i + 5]));
                v.w = pack_half2(d * float(q[i + 6]), d * float(q[i + 7]));
                *reinterpret_cast<uint4*>(dst + i) = v;
            }
        }
    }
    if (Kpad > K) {
        for (int c = K + tid; c < Kpad; c += 256) {
            if (OUT_F32)
                reinterpret_cast<float*>(out)[size_t(row) * size_t(Kpad) + c] = 0.0f;
            else
                reinterpret_cast<__half*>(out)[size_t(row) * size_t(Kpad) + c] =
                    __float2half_rn(0.0f);
        }
    }
}

template <bool OUT_F32>
__global__ void __launch_bounds__(256) dequant_bf16_tile_kernel(
    const uint8_t* __restrict__ raw, void* __restrict__ out, int K, int Kpad) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const uint4* rp = reinterpret_cast<const uint4*>(raw + size_t(row) * size_t(K) * 2);
    const int nvec = K / 8;  // 8 bf16 per 16B chunk
    for (int v = tid; v < nvec; v += 256) {
        const uint4 x = rp[v];
        const unsigned w[4] = {x.x, x.y, x.z, x.w};
        float f[8];
        for (int i = 0; i < 4; ++i) {
            const uint32_t lo = w[i] & 0xffffu;
            const uint32_t hi = w[i] >> 16;
            f[2 * i + 0] = __uint_as_float(lo << 16);
            f[2 * i + 1] = __uint_as_float(hi << 16);
        }
        if (OUT_F32) {
            float* dst = reinterpret_cast<float*>(out) + size_t(row) * size_t(Kpad) + v * 8;
            float4 a, b;
            a.x = f[0]; a.y = f[1]; a.z = f[2]; a.w = f[3];
            b.x = f[4]; b.y = f[5]; b.z = f[6]; b.w = f[7];
            *reinterpret_cast<float4*>(dst) = a;
            *reinterpret_cast<float4*>(dst + 4) = b;
        } else {
            __half* dst = reinterpret_cast<__half*>(out) + size_t(row) * size_t(Kpad) + v * 8;
            *reinterpret_cast<uint4*>(dst) = pack8_half(f);
        }
    }
    if (Kpad > K) {
        for (int c = K + tid; c < Kpad; c += 256) {
            if (OUT_F32)
                reinterpret_cast<float*>(out)[size_t(row) * size_t(Kpad) + c] = 0.0f;
            else
                reinterpret_cast<__half*>(out)[size_t(row) * size_t(Kpad) + c] =
                    __float2half_rn(0.0f);
        }
    }
}

template <bool OUT_F32>
__global__ void __launch_bounds__(256) dequant_f32_tile_kernel(
    const uint8_t* __restrict__ raw, void* __restrict__ out, int K, int Kpad) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float4* rp = reinterpret_cast<const float4*>(raw + size_t(row) * size_t(K) * 4);
    const int nvec = K / 4;
    for (int v = tid; v < nvec; v += 256) {
        const float4 x = rp[v];
        if (OUT_F32) {
            float* dst = reinterpret_cast<float*>(out) + size_t(row) * size_t(Kpad) + v * 4;
            *reinterpret_cast<float4*>(dst) = x;
        } else {
            __half* dst = reinterpret_cast<__half*>(out) + size_t(row) * size_t(Kpad) + v * 4;
            const float f[4] = {x.x, x.y, x.z, x.w};
            __half2 a = __floats2half2_rn(f[0], f[1]);
            __half2 b = __floats2half2_rn(f[2], f[3]);
            uint2 packed;
            packed.x = *reinterpret_cast<unsigned*>(&a);
            packed.y = *reinterpret_cast<unsigned*>(&b);
            *reinterpret_cast<uint2*>(dst) = packed;
        }
    }
    if (Kpad > K) {
        for (int c = K + tid; c < Kpad; c += 256) {
            if (OUT_F32)
                reinterpret_cast<float*>(out)[size_t(row) * size_t(Kpad) + c] = 0.0f;
            else
                reinterpret_cast<__half*>(out)[size_t(row) * size_t(Kpad) + c] =
                    __float2half_rn(0.0f);
        }
    }
}

// ---------------------------------------------------------------------------
// RMSNorm (width 2048, 256 threads x 8 elements).
// ---------------------------------------------------------------------------

template <bool T_F32>
__global__ void __launch_bounds__(256) rmsnorm_kernel(
    const void* __restrict__ src, void* __restrict__ dst,
    const float* __restrict__ weight, float eps) {
    constexpr int W = 2048;
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int col = tid * 8;
    float v[8];
    if constexpr (T_F32) {
        const float* sp = reinterpret_cast<const float*>(src) + size_t(row) * W + col;
        const float4 a = *reinterpret_cast<const float4*>(sp);
        const float4 b = *reinterpret_cast<const float4*>(sp + 4);
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
        v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    } else {
        const __half* sp = reinterpret_cast<const __half*>(src) + size_t(row) * W + col;
        unpack8_half(*reinterpret_cast<const uint4*>(sp), v);
    }
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += v[i] * v[i];
    __shared__ float red[8];
    __shared__ float sinv;
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
    if (lane == 0) red[warp] = s;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) total += red[i];
        sinv = 1.0f / sqrtf(total / float(W) + eps);
    }
    __syncthreads();
    const float inv = sinv;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = v[i] * inv * __ldg(weight + col + i);
    if constexpr (T_F32) {
        float* dp = reinterpret_cast<float*>(dst) + size_t(row) * W + col;
        float4 a = {v[0], v[1], v[2], v[3]};
        float4 b = {v[4], v[5], v[6], v[7]};
        *reinterpret_cast<float4*>(dp) = a;
        *reinterpret_cast<float4*>(dp + 4) = b;
    } else {
        __half* dp = reinterpret_cast<__half*>(dst) + size_t(row) * W + col;
        *reinterpret_cast<uint4*>(dp) = pack8_half(v);
    }
}

// F32 residual RMSNorm: x F32 -> h F16 (optional inv_out[row] F32), or
// inv_out-only (dst == nullptr) for the fused-norm GEMMs.
__global__ void __launch_bounds__(256) rmsnorm_f32_to_f16_kernel(
    const float* __restrict__ src, __half* __restrict__ dst,
    const float* __restrict__ weight, float* __restrict__ inv_out, float eps) {
    constexpr int W = 2048;
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int col = tid * 8;
    const float* sp = src + size_t(row) * W + col;
    const float4 a = *reinterpret_cast<const float4*>(sp);
    const float4 b = *reinterpret_cast<const float4*>(sp + 4);
    float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += v[i] * v[i];
    __shared__ float red[8];
    __shared__ float sinv;
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
    if (lane == 0) red[warp] = s;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) total += red[i];
        sinv = 1.0f / sqrtf(total / float(W) + eps);
        if (inv_out) inv_out[row] = sinv;
    }
    __syncthreads();
    const float inv = sinv;
    if (dst) {
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = v[i] * inv * __ldg(weight + col + i);
        __half* dp = dst + size_t(row) * W + col;
        *reinterpret_cast<uint4*>(dp) = pack8_half(v);
    }
}

// Inverse-RMS only (no weight/output): x F32 -> inv_out[N] F32.
__global__ void __launch_bounds__(256) rms_inv_kernel(
    const float* __restrict__ src, float* __restrict__ inv_out, float eps) {
    constexpr int W = 2048;
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int col = tid * 8;
    const float* sp = src + size_t(row) * W + col;
    const float4 a = *reinterpret_cast<const float4*>(sp);
    const float4 b = *reinterpret_cast<const float4*>(sp + 4);
    const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += v[i] * v[i];
    __shared__ float red[8];
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
    if (lane == 0) red[warp] = s;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) total += red[i];
        inv_out[row] = 1.0f / sqrtf(total / float(W) + eps);
    }
}

// ---------------------------------------------------------------------------
// 2D RoPE: pairs inside each 64-dim half; dims [0..63] use patch row y with
// freq base^(-2j/64); dims [64..127] use patch col x with base^(-(2j+1)/64).
// ---------------------------------------------------------------------------

template <bool T_F32>
__global__ void __launch_bounds__(256) rope2d_kernel(
    void* __restrict__ buf, int n_tokens, int gx, const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl) {
    const int tok = blockIdx.x;
    if (tok >= n_tokens) return;
    const int tid = threadIdx.x;
    const int dim0 = tid * 8;
    const int y = tok / gx;
    const int x = tok - y * gx;
    const int d_in_head = dim0 & 127;
    const bool second = d_in_head >= 64;
    const int within = second ? (d_in_head - 64) : d_in_head;
    const int j0 = within >> 1;
    const int pos = second ? x : y;
    const float* ct = cos_tbl + pos * 64;
    const float* st = sin_tbl + pos * 64;
    float v[8];
    if constexpr (T_F32) {
        float* p = reinterpret_cast<float*>(buf) + size_t(tok) * 2048 + dim0;
        float4 a = *reinterpret_cast<const float4*>(p);
        float4 b = *reinterpret_cast<const float4*>(p + 4);
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
        v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int m = second ? (2 * (j0 + i) + 1) : (2 * (j0 + i));
            const float c = ct[m];
            const float s = st[m];
            const float a0 = v[2 * i];
            const float b0 = v[2 * i + 1];
            v[2 * i] = a0 * c - b0 * s;
            v[2 * i + 1] = a0 * s + b0 * c;
        }
        float4 oa = {v[0], v[1], v[2], v[3]};
        float4 ob = {v[4], v[5], v[6], v[7]};
        *reinterpret_cast<float4*>(p) = oa;
        *reinterpret_cast<float4*>(p + 4) = ob;
    } else {
        __half* p = reinterpret_cast<__half*>(buf) + size_t(tok) * 2048 + dim0;
        unpack8_half(*reinterpret_cast<const uint4*>(p), v);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int m = second ? (2 * (j0 + i) + 1) : (2 * (j0 + i));
            const float c = ct[m];
            const float s = st[m];
            const float a0 = v[2 * i];
            const float b0 = v[2 * i + 1];
            v[2 * i] = a0 * c - b0 * s;
            v[2 * i + 1] = a0 * s + b0 * c;
        }
        *reinterpret_cast<uint4*>(p) = pack8_half(v);
    }
}

// ---------------------------------------------------------------------------
// 2x2 spatial merge gather: z[m][4*c + 2*dy + dx] = h[patch(2by+dy,2bx+dx)][c]
// ---------------------------------------------------------------------------

template <bool T_F32>
__global__ void __launch_bounds__(256) merge_gather_kernel(
    const void* __restrict__ h, void* __restrict__ z, int gx) {
    const int px = gx / 2;
    const int m = blockIdx.x;
    const int by = m / px;
    const int bx = m - by * px;
    const int p00 = (2 * by) * gx + 2 * bx;
    const int p01 = p00 + 1;
    const int p10 = p00 + gx;
    const int p11 = p10 + 1;
    const int tid = threadIdx.x;
    const int c0 = tid * 8;
    float v[4][8];
    const int pidx[4] = {p00, p01, p10, p11};
    if constexpr (T_F32) {
        const float* base = reinterpret_cast<const float*>(h);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float* p = base + size_t(pidx[q]) * 2048 + c0;
            float4 a = *reinterpret_cast<const float4*>(p);
            float4 b = *reinterpret_cast<const float4*>(p + 4);
            v[q][0] = a.x; v[q][1] = a.y; v[q][2] = a.z; v[q][3] = a.w;
            v[q][4] = b.x; v[q][5] = b.y; v[q][6] = b.z; v[q][7] = b.w;
        }
        float* out = reinterpret_cast<float*>(z) + size_t(m) * 8192 + size_t(c0) * 4;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
#pragma unroll
            for (int q = 0; q < 4; ++q) out[c * 4 + q] = v[q][c];
        }
    } else {
        const __half* base = reinterpret_cast<const __half*>(h);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const __half* p = base + size_t(pidx[q]) * 2048 + c0;
            unpack8_half(*reinterpret_cast<const uint4*>(p), v[q]);
        }
        __half* out = reinterpret_cast<__half*>(z) + size_t(m) * 8192 + size_t(c0) * 4;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            out[c * 4 + 0] = to_half_sat(v[0][c]);
            out[c * 4 + 1] = to_half_sat(v[1][c]);
            out[c * 4 + 2] = to_half_sat(v[2][c]);
            out[c * 4 + 3] = to_half_sat(v[3][c]);
        }
    }
}

// ---------------------------------------------------------------------------
// F16 tensor-core GEMM: C[M, N] (+= / SwiGLU / GELU / fused 2D RoPE) =
// A[M,K] * W[N,K]^T. Block tile 128x64x32, 256 threads (8 warps; each warp
// 32x32 with 2x2 wmma). W points at the dequantized weight tile
// [tile_rows, Kpad]; C points at C_full + n_start with row stride ldc.
// OUT_F32 selects F32 output epilogue (residual stream x); otherwise F16.
// ---------------------------------------------------------------------------

template <bool OUT_F32>
__global__ void __launch_bounds__(256) gemm_f16_kernel(
    const __half* __restrict__ A, const __half* __restrict__ W,
    void* __restrict__ Cv, int M, int Kpad, int lda, int ldc, int epi,
    const float* __restrict__ rope_cos, const float* __restrict__ rope_sin,
    int rope_gx, int rope_second) {
    constexpr int BM = 128;
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int LDA_S = 40;  // BK + 8 padding (16B aligned)
    const int bm = blockIdx.x * BM;
    const int bn = blockIdx.y * BN;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int warp_m = warp >> 1;  // 0..3 -> 32 rows each
    const int warp_n = warp & 1;   // 0..1 -> 32 cols each

    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* sA = reinterpret_cast<__half*>(smem_raw);
    __half* sW = sA + 2 * BM * LDA_S;
    float* sC = reinterpret_cast<float*>(smem_raw);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) wmma::fill_fragment(acc[mi][ni], 0.0f);

    auto issue_stage = [&](int stage, int k0) {
        __half* dA = sA + stage * BM * LDA_S;
        __half* dW = sW + stage * BN * LDA_S;
        // A: BM rows x BK=32 halfs = 4 x 16B chunks per row -> 512 chunks.
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int c = tid + it * 256;
            const int row = c >> 2;
            const int ch = c & 3;
            const int gm = bm + row;
            __half* dst = dA + row * LDA_S + ch * 8;
            if (gm < M) {
                cp_async16(dst, A + size_t(gm) * size_t(lda) + k0 + ch * 8);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        // W: BN rows x BK=32 halfs = 4 chunks per row -> 256 chunks.
        {
            const int row = tid >> 2;
            const int ch = tid & 3;
            __half* dst = dW + row * LDA_S + ch * 8;
            cp_async16(dst, W + size_t(bn + row) * size_t(Kpad) + k0 + ch * 8);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    const int ktiles = Kpad / BK;
    issue_stage(0, 0);
    int cur = 0;
    for (int kt = 0; kt < ktiles; ++kt) {
        if (kt + 1 < ktiles) issue_stage(cur ^ 1, (kt + 1) * BK);
        if (kt + 1 < ktiles)
            asm volatile("cp.async.wait_group 1;\n");
        else
            asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        const __half* cA = sA + cur * BM * LDA_S;
        const __half* cW = sW + cur * BN * LDA_S;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int ko = kk * 16;
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bf[2];
            wmma::load_matrix_sync(af[0], cA + (warp_m * 32 + 0) * LDA_S + ko, LDA_S);
            wmma::load_matrix_sync(af[1], cA + (warp_m * 32 + 16) * LDA_S + ko, LDA_S);
            wmma::load_matrix_sync(bf[0], cW + (warp_n * 32 + 0) * LDA_S + ko, LDA_S);
            wmma::load_matrix_sync(bf[1], cW + (warp_n * 32 + 16) * LDA_S + ko, LDA_S);
            wmma::mma_sync(acc[0][0], af[0], bf[0], acc[0][0]);
            wmma::mma_sync(acc[0][1], af[0], bf[1], acc[0][1]);
            wmma::mma_sync(acc[1][0], af[1], bf[0], acc[1][0]);
            wmma::mma_sync(acc[1][1], af[1], bf[1], acc[1][1]);
        }
        __syncthreads();
        cur ^= 1;
    }
    // Epilogue via shared memory (alias the stage buffers; 32 KiB).
    __syncthreads();
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            wmma::store_matrix_sync(sC + (warp_m * 32 + mi * 16) * BN + (warp_n * 32 + ni * 16),
                                    acc[mi][ni], BN, wmma::mem_row_major);
        }
    __syncthreads();
    if constexpr (!OUT_F32) {
        if (epi == 4) {  // fused 2D RoPE on Q/K (tile = one 64-dim half of a head)
            __half* C = reinterpret_cast<__half*>(Cv);
            for (int idx = tid; idx < BM * BN / 2; idx += 256) {
                const int r = idx >> 5;
                const int pr = idx & 31;
                const int gm = bm + r;
                if (gm >= M) continue;
                const int ypos = gm / rope_gx;
                const int xpos = gm - ypos * rope_gx;
                const int pos = rope_second ? xpos : ypos;
                const int mf = 2 * pr + (rope_second ? 1 : 0);
                const float cs = rope_cos[size_t(pos) * 64 + mf];
                const float sn = rope_sin[size_t(pos) * 64 + mf];
                const float v0 = sC[r * BN + 2 * pr];
                const float v1 = sC[r * BN + 2 * pr + 1];
                __half* cp = C + size_t(gm) * size_t(ldc) + bn + 2 * pr;
                cp[0] = to_half_sat(v0 * cs - v1 * sn);
                cp[1] = to_half_sat(v0 * sn + v1 * cs);
            }
            return;
        }
    }
    for (int idx = tid; idx < BM * BN; idx += 256) {
        const int r = idx >> 6;
        const int c = idx & 63;
        const int gm = bm + r;
        if (gm >= M) continue;
        const int gn = bn + c;
        const float v = sC[idx];
        if constexpr (OUT_F32) {
            epi_store_f32(reinterpret_cast<float*>(Cv) + size_t(gm) * size_t(ldc) + gn, v, epi);
        } else {
            epi_store_f16(reinterpret_cast<__half*>(Cv) + size_t(gm) * size_t(ldc) + gn, v,
                          epi);
        }
    }
}

// ---------------------------------------------------------------------------
// Fused RMSNorm-A F16 GEMM: A is produced on the fly from x (F32 residual)
// via inv_row[t] * norm_w[k], converted to F16 in shared memory; W staged
// F16; C F16 (Write or SwiGLU). Used for V, gate, up (eliminates h2 buffer).
// ---------------------------------------------------------------------------

constexpr int kNormASmemBytes = 2 * (128 * 40 * 2 + 64 * 40) * 2;  // 51200 B

__global__ void __launch_bounds__(256) gemm_f16_normA_kernel(
    const float* __restrict__ X, const float* __restrict__ inv_row,
    const float* __restrict__ norm_w, const __half* __restrict__ W,
    __half* __restrict__ C, int M, int Kpad, int lda_x, int ldc, int epi,
    const float* __restrict__ rope_cos, const float* __restrict__ rope_sin,
    int rope_gx, int col_base) {
    constexpr int BM = 128;
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int LDA_S = 40;
    const int bm = blockIdx.x * BM;
    const int bn = blockIdx.y * BN;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int warp_m = warp >> 1;
    const int warp_n = warp & 1;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* sAhi = reinterpret_cast<__half*>(smem_raw);
    __half* sAlo = sAhi + 2 * BM * LDA_S;
    __half* sW = sAlo + 2 * BM * LDA_S;
    float* sC = reinterpret_cast<float*>(smem_raw);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) wmma::fill_fragment(acc[mi][ni], 0.0f);

    auto issue_stage = [&](int stage, int k0) {
        __half* dAhi = sAhi + stage * BM * LDA_S;
        __half* dAlo = sAlo + stage * BM * LDA_S;
        __half* dW = sW + stage * BN * LDA_S;
        {
            const int row = tid >> 2;
            const int ch = tid & 3;
            __half* dst = dW + row * LDA_S + ch * 8;
            cp_async16(dst, W + size_t(bn + row) * size_t(Kpad) + k0 + ch * 8);
        }
        asm volatile("cp.async.commit_group;\n");
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int c = tid + it * 256;
            const int row = c >> 2;
            const int ch = c & 3;
            const int gm = bm + row;
            __half* dst_hi = dAhi + row * LDA_S + ch * 8;
            __half* dst_lo = dAlo + row * LDA_S + ch * 8;
            if (gm < M) {
                const float inv = __ldg(inv_row + gm);
                const int kcol = k0 + ch * 8;
                const float* xp = X + size_t(gm) * size_t(lda_x) + kcol;
                const float4 a = *reinterpret_cast<const float4*>(xp);
                const float4 b = *reinterpret_cast<const float4*>(xp + 4);
                const float* wp = norm_w + kcol;
                const float4 wa = *reinterpret_cast<const float4*>(wp);
                const float4 wb = *reinterpret_cast<const float4*>(wp + 4);
                float v[8];
                v[0] = a.x * inv * wa.x;
                v[1] = a.y * inv * wa.y;
                v[2] = a.z * inv * wa.z;
                v[3] = a.w * inv * wa.w;
                v[4] = b.x * inv * wb.x;
                v[5] = b.y * inv * wb.y;
                v[6] = b.z * inv * wb.z;
                v[7] = b.w * inv * wb.w;
                // Split each normalized value into F16 hi + F16 lo (~22-bit).
                __half2 h0 = __floats2half2_rn(v[0], v[1]);
                __half2 h1 = __floats2half2_rn(v[2], v[3]);
                __half2 h2 = __floats2half2_rn(v[4], v[5]);
                __half2 h3 = __floats2half2_rn(v[6], v[7]);
                uint4 hi;
                hi.x = *reinterpret_cast<unsigned*>(&h0);
                hi.y = *reinterpret_cast<unsigned*>(&h1);
                hi.z = *reinterpret_cast<unsigned*>(&h2);
                hi.w = *reinterpret_cast<unsigned*>(&h3);
                float r[8];
                r[0] = v[0] - __low2float(h0);
                r[1] = v[1] - __high2float(h0);
                r[2] = v[2] - __low2float(h1);
                r[3] = v[3] - __high2float(h1);
                r[4] = v[4] - __low2float(h2);
                r[5] = v[5] - __high2float(h2);
                r[6] = v[6] - __low2float(h3);
                r[7] = v[7] - __high2float(h3);
                *reinterpret_cast<uint4*>(dst_hi) = hi;
                *reinterpret_cast<uint4*>(dst_lo) = pack8_half(r);
            } else {
                *reinterpret_cast<uint4*>(dst_hi) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(dst_lo) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    const int ktiles = Kpad / BK;
    issue_stage(0, 0);
    int cur = 0;
    for (int kt = 0; kt < ktiles; ++kt) {
        if (kt + 1 < ktiles) issue_stage(cur ^ 1, (kt + 1) * BK);
        if (kt + 1 < ktiles)
            asm volatile("cp.async.wait_group 1;\n");
        else
            asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        const __half* cAhi = sAhi + cur * BM * LDA_S;
        const __half* cAlo = sAlo + cur * BM * LDA_S;
        const __half* cW = sW + cur * BN * LDA_S;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int ko = kk * 16;
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> ahi[2], alo[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bf[2];
            wmma::load_matrix_sync(ahi[0], cAhi + (warp_m * 32 + 0) * LDA_S + ko, LDA_S);
            wmma::load_matrix_sync(ahi[1], cAhi + (warp_m * 32 + 16) * LDA_S + ko, LDA_S);
            wmma::load_matrix_sync(alo[0], cAlo + (warp_m * 32 + 0) * LDA_S + ko, LDA_S);
            wmma::load_matrix_sync(alo[1], cAlo + (warp_m * 32 + 16) * LDA_S + ko, LDA_S);
            wmma::load_matrix_sync(bf[0], cW + (warp_n * 32 + 0) * LDA_S + ko, LDA_S);
            wmma::load_matrix_sync(bf[1], cW + (warp_n * 32 + 16) * LDA_S + ko, LDA_S);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    wmma::mma_sync(acc[mi][ni], ahi[mi], bf[ni], acc[mi][ni]);
                    wmma::mma_sync(acc[mi][ni], alo[mi], bf[ni], acc[mi][ni]);
                }
        }
        __syncthreads();
        cur ^= 1;
    }
    __syncthreads();
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            wmma::store_matrix_sync(sC + (warp_m * 32 + mi * 16) * BN + (warp_n * 32 + ni * 16),
                                    acc[mi][ni], BN, wmma::mem_row_major);
        }
    __syncthreads();
    if (epi == 4) {  // fused 2D RoPE on Q/K
        const bool rope_second = ((col_base + bn) & 64) != 0;
        for (int idx = tid; idx < BM * BN / 2; idx += 256) {
            const int r = idx >> 5;
            const int pr = idx & 31;
            const int gm = bm + r;
            if (gm >= M) continue;
            const int ypos = gm / rope_gx;
            const int xpos = gm - ypos * rope_gx;
            const int pos = rope_second ? xpos : ypos;
            const int mf = 2 * pr + (rope_second ? 1 : 0);
            const float cs = rope_cos[size_t(pos) * 64 + mf];
            const float sn = rope_sin[size_t(pos) * 64 + mf];
            const float v0 = sC[r * BN + 2 * pr];
            const float v1 = sC[r * BN + 2 * pr + 1];
            __half* cp = C + size_t(gm) * size_t(ldc) + bn + 2 * pr;
            cp[0] = to_half_sat(v0 * cs - v1 * sn);
            cp[1] = to_half_sat(v0 * sn + v1 * cs);
        }
        return;
    }
    for (int idx = tid; idx < BM * BN; idx += 256) {
        const int r = idx >> 6;
        const int c = idx & 63;
        const int gm = bm + r;
        if (gm >= M) continue;
        const int gn = bn + c;
        epi_store_f16(C + size_t(gm) * size_t(ldc) + gn, sC[idx], epi);
    }
}

// ---------------------------------------------------------------------------
// Q8_0 exact-scale path: raw Q8_0 tile -> stage F16 q (exact int8 values) +
// F16 scales [rows][K/32]. The GEMM multiplies A * q in F16 tensor cores per
// 32-k block and applies the fp16 scale in FP32 per output column, avoiding
// the F16 rounding of the dequantized product (scale * q).
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256) dequant_q8_split_kernel(
    const uint8_t* __restrict__ raw, __half* __restrict__ out_q,
    __half* __restrict__ out_scales, int K) {
    __shared__ __align__(16) uint8_t sraw[8192];
    const int row = blockIdx.x;
    const int nblk = K / 32;
    const int row_bytes = nblk * 34;
    const uint8_t* rp = raw + size_t(row) * size_t(row_bytes);
    const int tid = threadIdx.x;
    const bool use_smem = row_bytes <= 8192;
    if (use_smem) {
        const int nvec = row_bytes / 16;
        for (int v = tid; v < nvec; v += 256)
            reinterpret_cast<uint4*>(sraw)[v] = reinterpret_cast<const uint4*>(rp)[v];
        for (int b = nvec * 16 + tid; b < row_bytes; b += 256) sraw[b] = rp[b];
        __syncthreads();
    }
    const uint8_t* src = use_smem ? sraw : rp;
    __half* qrow = out_q + size_t(row) * size_t(K);
    __half* srow = out_scales + size_t(row) * size_t(nblk);
    for (int b = tid; b < nblk; b += 256) {
        const uint8_t* blk = src + size_t(b) * 34;
        srow[b] = *reinterpret_cast<const __half*>(blk);  // exact scale copy
        const int8_t* q = reinterpret_cast<const int8_t*>(blk + 2);
        __half* dst = qrow + b * 32;
#pragma unroll
        for (int i = 0; i < 32; i += 8) {
            uint4 v;
            v.x = pack_half2(float(q[i + 0]), float(q[i + 1]));
            v.y = pack_half2(float(q[i + 2]), float(q[i + 3]));
            v.z = pack_half2(float(q[i + 4]), float(q[i + 5]));
            v.w = pack_half2(float(q[i + 6]), float(q[i + 7]));
            *reinterpret_cast<uint4*>(dst + i) = v;
        }
    }
}

__device__ __forceinline__ float gelu_tanh_f(float v) {
    const float k = 0.7978845608028654f;
    return 0.5f * v * (1.0f + tanhf(k * (v + 0.044715f * v * v * v)));
}

template <bool NORM_A>
__global__ void __launch_bounds__(256, 1) gemm_q8_kernel(
    const __half* __restrict__ A16, const float* __restrict__ X,
    const float* __restrict__ inv_row, const float* __restrict__ norm_w,
    const __half* __restrict__ Wq, const __half* __restrict__ Ws,
    void* __restrict__ Cv, int M, int K, int lda, int ldc, int epi_,
    const float* __restrict__ rope_cos, const float* __restrict__ rope_sin,
    int rope_gx, int col_base) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int SA = 40;  // 32 + 8 pad
    const int bm = blockIdx.x * BM;
    const int bn = blockIdx.y * BN;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int warp_m = warp >> 1;  // 0..3: 16 rows each
    const int warp_n = warp & 1;   // 0..1: 32 cols each
    const int nblk = K / BK;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    unsigned char* sp = smem_raw;
    __half* sA = reinterpret_cast<__half*>(sp);  // [2][64][40]
    sp += 2 * BM * SA * 2;
    __half* sAlo = nullptr;
    if constexpr (NORM_A) {
        sAlo = reinterpret_cast<__half*>(sp);  // [2][64][40]
        sp += 2 * BM * SA * 2;
    }
    __half* sW = reinterpret_cast<__half*>(sp);  // [2][64][32] (stride 32)
    sp += 2 * BN * BK * 2;
    float* sSc = reinterpret_cast<float*>(sp);  // [2][64]
    sp += 2 * BN * 4;

    float acc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0f;

    auto issue_stage = [&](int stage, int kb) {
        __half* dW = sW + stage * BN * BK;
        __half* dA = sA + stage * BM * SA;
        __half* dAlo = NORM_A ? (sAlo + stage * BM * SA) : nullptr;
        const int k0 = kb * BK;
        // W q values: 64 rows x 32 halfs = 256 chunks of 16B.
        {
            const int row = tid >> 2;
            const int ch = tid & 3;
            __half* dst = dW + row * BK + ch * 8;
            cp_async16(dst, Wq + size_t(bn + row) * size_t(K) + k0 + ch * 8);
        }
        if constexpr (!NORM_A) {
            // A F16: 64 rows x 32 halfs = 256 chunks of 16B.
            const int row = tid >> 2;
            const int ch = tid & 3;
            const int gm = bm + row;
            __half* dst = dA + row * SA + ch * 8;
            if (gm < M) {
                cp_async16(dst, A16 + size_t(gm) * size_t(lda) + k0 + ch * 8);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        asm volatile("cp.async.commit_group;\n");
        // Scales: 64 fp16 -> fp32.
        if (tid < 64) {
            sSc[stage * BN + tid] = __half2float(Ws[size_t(bn + tid) * size_t(nblk) + kb]);
        }
        if constexpr (NORM_A) {
            const int row = tid >> 2;
            const int ch = tid & 3;
            const int gm = bm + row;
            __half* dst_hi = dA + row * SA + ch * 8;
            __half* dst_lo = dAlo + row * SA + ch * 8;
            if (gm < M) {
                const float inv = __ldg(inv_row + gm);
                const int kcol = k0 + ch * 8;
                const float* xp = X + size_t(gm) * size_t(lda) + kcol;
                const float4 a = *reinterpret_cast<const float4*>(xp);
                const float4 b = *reinterpret_cast<const float4*>(xp + 4);
                const float* wp = norm_w + kcol;
                const float4 wa = *reinterpret_cast<const float4*>(wp);
                const float4 wb = *reinterpret_cast<const float4*>(wp + 4);
                float v[8];
                v[0] = a.x * inv * wa.x;
                v[1] = a.y * inv * wa.y;
                v[2] = a.z * inv * wa.z;
                v[3] = a.w * inv * wa.w;
                v[4] = b.x * inv * wb.x;
                v[5] = b.y * inv * wb.y;
                v[6] = b.z * inv * wb.z;
                v[7] = b.w * inv * wb.w;
                __half2 h0 = __floats2half2_rn(v[0], v[1]);
                __half2 h1 = __floats2half2_rn(v[2], v[3]);
                __half2 h2 = __floats2half2_rn(v[4], v[5]);
                __half2 h3 = __floats2half2_rn(v[6], v[7]);
                uint4 hi;
                hi.x = *reinterpret_cast<unsigned*>(&h0);
                hi.y = *reinterpret_cast<unsigned*>(&h1);
                hi.z = *reinterpret_cast<unsigned*>(&h2);
                hi.w = *reinterpret_cast<unsigned*>(&h3);
                float r[8];
                r[0] = v[0] - __low2float(h0);
                r[1] = v[1] - __high2float(h0);
                r[2] = v[2] - __low2float(h1);
                r[3] = v[3] - __high2float(h1);
                r[4] = v[4] - __low2float(h2);
                r[5] = v[5] - __high2float(h2);
                r[6] = v[6] - __low2float(h3);
                r[7] = v[7] - __high2float(h3);
                *reinterpret_cast<uint4*>(dst_hi) = hi;
                uint4 lo = pack8_half(r);
                *reinterpret_cast<uint4*>(dst_lo) = lo;
            } else {
                *reinterpret_cast<uint4*>(dst_hi) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(dst_lo) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    issue_stage(0, 0);
    int cur = 0;
    for (int kb = 0; kb < nblk; ++kb) {
        if (kb + 1 < nblk) issue_stage(cur ^ 1, kb + 1);
        if (kb + 1 < nblk)
            asm volatile("cp.async.wait_group 1;\n");
        else
            asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        const __half* cA = sA + cur * BM * SA;
        const __half* cAlo = NORM_A ? (sAlo + cur * BM * SA) : nullptr;
        const __half* cW = sW + cur * BN * BK;
        float temp[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) temp[nt][i] = 0.0f;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int ko = kk * 16;
            const __half* row0 = cA + (warp_m * 16 + g) * SA + ko + 2 * t;
            const __half* row1 = row0 + 8 * SA;
            unsigned a[4];
            a[0] = *reinterpret_cast<const unsigned*>(row0);
            a[1] = *reinterpret_cast<const unsigned*>(row1);
            a[2] = *reinterpret_cast<const unsigned*>(row0 + 8);
            a[3] = *reinterpret_cast<const unsigned*>(row1 + 8);
            unsigned alo[4];
            if constexpr (NORM_A) {
                const __half* lrow0 = cAlo + (warp_m * 16 + g) * SA + ko + 2 * t;
                const __half* lrow1 = lrow0 + 8 * SA;
                alo[0] = *reinterpret_cast<const unsigned*>(lrow0);
                alo[1] = *reinterpret_cast<const unsigned*>(lrow1);
                alo[2] = *reinterpret_cast<const unsigned*>(lrow0 + 8);
                alo[3] = *reinterpret_cast<const unsigned*>(lrow1 + 8);
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const __half* br =
                    cW + (warp_n * 32 + nt * 8 + g) * BK + ko + 2 * t;
                unsigned b[2];
                b[0] = *reinterpret_cast<const unsigned*>(br);
                b[1] = *reinterpret_cast<const unsigned*>(br + 8);
                mma_m16n8k16(temp[nt], a, b, temp[nt]);
                if constexpr (NORM_A) mma_m16n8k16(temp[nt], alo, b, temp[nt]);
            }
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int ncol0 = warp_n * 32 + nt * 8 + 2 * t;
            const float sc0 = sSc[cur * BN + ncol0];
            const float sc1 = sSc[cur * BN + ncol0 + 1];
            acc[nt][0] += temp[nt][0] * sc0;
            acc[nt][1] += temp[nt][1] * sc1;
            acc[nt][2] += temp[nt][2] * sc0;
            acc[nt][3] += temp[nt][3] * sc1;
        }
        __syncthreads();
        cur ^= 1;
    }

    // Direct register epilogue (known mma fragment layout, no smem staging).
    const int r0 = bm + warp_m * 16 + g;
    const int r1 = r0 + 8;
    const int epi = epi_;
    if (epi == 1) {  // Residual add into F32 residual stream
        float* C = reinterpret_cast<float*>(Cv);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int col = bn + warp_n * 32 + nt * 8 + 2 * t;
            if (r0 < M) {
                float2* cp = reinterpret_cast<float2*>(C + size_t(r0) * size_t(ldc) + col);
                float2 v = *cp;
                v.x += acc[nt][0];
                v.y += acc[nt][1];
                *cp = v;
            }
            if (r1 < M) {
                float2* cp = reinterpret_cast<float2*>(C + size_t(r1) * size_t(ldc) + col);
                float2 v = *cp;
                v.x += acc[nt][2];
                v.y += acc[nt][3];
                *cp = v;
            }
        }
        return;
    }
    __half* C = reinterpret_cast<__half*>(Cv);
    if (epi == 4) {  // fused 2D RoPE
        const bool rope_second = ((col_base + bn) & 64) != 0;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int lcol = warp_n * 32 + nt * 8 + 2 * t;
            const int col = bn + lcol;
            const int j = lcol >> 1;
            const int mf = 2 * j + (rope_second ? 1 : 0);
            if (r0 < M) {
                const int ypos = r0 / rope_gx;
                const int xpos = r0 - ypos * rope_gx;
                const int pos = rope_second ? xpos : ypos;
                const float cs = rope_cos[size_t(pos) * 64 + mf];
                const float sn = rope_sin[size_t(pos) * 64 + mf];
                const float v0 = acc[nt][0], v1 = acc[nt][1];
                const unsigned h = pack_half2(v0 * cs - v1 * sn, v0 * sn + v1 * cs);
                *reinterpret_cast<unsigned*>(C + size_t(r0) * size_t(ldc) + col) = h;
            }
            if (r1 < M) {
                const int ypos = r1 / rope_gx;
                const int xpos = r1 - ypos * rope_gx;
                const int pos = rope_second ? xpos : ypos;
                const float cs = rope_cos[size_t(pos) * 64 + mf];
                const float sn = rope_sin[size_t(pos) * 64 + mf];
                const float v0 = acc[nt][2], v1 = acc[nt][3];
                const unsigned h = pack_half2(v0 * cs - v1 * sn, v0 * sn + v1 * cs);
                *reinterpret_cast<unsigned*>(C + size_t(r1) * size_t(ldc) + col) = h;
            }
        }
        return;
    }
    if (epi == 2) {  // SwiGLU: g stored in C, out = silu(g) * up_acc
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int col = bn + warp_n * 32 + nt * 8 + 2 * t;
            if (r0 < M) {
                const unsigned gbits =
                    *reinterpret_cast<const unsigned*>(C + size_t(r0) * size_t(ldc) + col);
                __half2 gh = *reinterpret_cast<const __half2*>(&gbits);
                const float g0 = __low2float(gh), g1 = __high2float(gh);
                const float o0 = (g0 / (1.0f + expf(-g0))) * acc[nt][0];
                const float o1 = (g1 / (1.0f + expf(-g1))) * acc[nt][1];
                *reinterpret_cast<unsigned*>(C + size_t(r0) * size_t(ldc) + col) =
                    pack_half2(o0, o1);
            }
            if (r1 < M) {
                const unsigned gbits =
                    *reinterpret_cast<const unsigned*>(C + size_t(r1) * size_t(ldc) + col);
                __half2 gh = *reinterpret_cast<const __half2*>(&gbits);
                const float g0 = __low2float(gh), g1 = __high2float(gh);
                const float o0 = (g0 / (1.0f + expf(-g0))) * acc[nt][2];
                const float o1 = (g1 / (1.0f + expf(-g1))) * acc[nt][3];
                *reinterpret_cast<unsigned*>(C + size_t(r1) * size_t(ldc) + col) =
                    pack_half2(o0, o1);
            }
        }
        return;
    }
    if (epi == 3) {  // GELU tanh
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int col = bn + warp_n * 32 + nt * 8 + 2 * t;
            if (r0 < M) {
                *reinterpret_cast<unsigned*>(C + size_t(r0) * size_t(ldc) + col) =
                    pack_half2(gelu_tanh_f(acc[nt][0]), gelu_tanh_f(acc[nt][1]));
            }
            if (r1 < M) {
                *reinterpret_cast<unsigned*>(C + size_t(r1) * size_t(ldc) + col) =
                    pack_half2(gelu_tanh_f(acc[nt][2]), gelu_tanh_f(acc[nt][3]));
            }
        }
        return;
    }
    // epi == 0: plain F16 write
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int col = bn + warp_n * 32 + nt * 8 + 2 * t;
        if (r0 < M) {
            *reinterpret_cast<unsigned*>(C + size_t(r0) * size_t(ldc) + col) =
                pack_half2(acc[nt][0], acc[nt][1]);
        }
        if (r1 < M) {
            *reinterpret_cast<unsigned*>(C + size_t(r1) * size_t(ldc) + col) =
                pack_half2(acc[nt][2], acc[nt][3]);
        }
    }
}

// ---------------------------------------------------------------------------
// F32 reference GEMM (CUDA cores, 64x64x16 tile, 256 threads, 4x4/thread).
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256) gemm_f32_kernel(
    const float* __restrict__ A, const float* __restrict__ W, float* __restrict__ C,
    int M, int Kpad, int lda, int ldc, int epi) {
    constexpr int BM = 64, BN = 64, BK = 16;
    __shared__ float sA[BM][BK];
    __shared__ float sW[BN][BK];
    const int bm = blockIdx.x * BM;
    const int bn = blockIdx.y * BN;
    const int tid = threadIdx.x;
    const int tx = tid & 15;
    const int ty = tid >> 4;
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    for (int k0 = 0; k0 < Kpad; k0 += BK) {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * 256;
            const int r = idx >> 4;
            const int c = idx & 15;
            const int gm = bm + r;
            sA[r][c] = (gm < M) ? A[size_t(gm) * size_t(lda) + k0 + c] : 0.0f;
            sW[r][c] = W[size_t(bn + r) * size_t(Kpad) + k0 + c];
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            float a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                a[i] = sA[ty * 4 + i][kk];
                b[i] = sW[tx * 4 + i][kk];
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gm = bm + ty * 4 + i;
        if (gm >= M) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int gn = bn + tx * 4 + j;
            epi_store_f32(C + size_t(gm) * size_t(ldc) + gn, acc[i][j], epi);
        }
    }
}

// ---------------------------------------------------------------------------
// F16 FlashAttention (non-causal, head dim 128, explicit m16n8k16 MMA).
// One block: 8 warps (256 threads) x 128 query rows, one head.
// Each warp owns 16 query rows; each thread holds rows g and g+8 of the m16
// fragment across 16 n8 dim-tiles (O) and 4 n8 key-tiles (S for BN=32).
// Online softmax rescales O inside the known MMA fragment layout.
// Grid: (ceil(Np/128), 16 heads). Dynamic smem 52736 B.
// ---------------------------------------------------------------------------

constexpr int kAttnTileSmemBytes = 128 * 136 * 2 + 32 * 136 * 2 + 128 * 36 * 2;  // 52736

__global__ void __launch_bounds__(256, 2) attention_f16_kernel(
    const __half* __restrict__ qbuf, const __half* __restrict__ kbuf,
    const __half* __restrict__ vbuf, __half* __restrict__ obuf, int np) {
    constexpr int BN = 32;
    constexpr int STRIDE_Q = 136;
    constexpr int STRIDE_VT = 36;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int head = blockIdx.y;
    const int hdim = head * 128;
    const int q_base = blockIdx.x * 128;

    extern __shared__ __align__(16) unsigned char attn_smem[];
    __half* sQ = reinterpret_cast<__half*>(attn_smem);           // 128 x 136
    __half* sK = sQ + 128 * STRIDE_Q;                            // 32 x 136
    __half* sVT = sK + 32 * STRIDE_Q;                            // 128 x 36

    // Load Q tile [128, 128] (head slice) into smem.
    for (int c = tid; c < 128 * 16; c += 256) {
        const int r = c >> 4;
        const int d8 = (c & 15) * 8;
        const int tok = q_base + r;
        __half* dst = sQ + r * STRIDE_Q + d8;
        if (tok < np) {
            *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(
                qbuf + size_t(tok) * 2048 + hdim + d8);
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    float o[16][4];
#pragma unroll
    for (int nd = 0; nd < 16; ++nd)
#pragma unroll
        for (int i = 0; i < 4; ++i) o[nd][i] = 0.0f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;
    const float scale = 0.08838834764831845f;  // 1/sqrt(128)

    for (int kv = 0; kv < np; kv += BN) {
        const int valid = (np - kv) < BN ? (np - kv) : BN;
        // Load K [32,128] row-major and V transposed into sVT [128,36].
        for (int c = tid; c < 32 * 16; c += 256) {
            const int kr = c >> 4;
            const int d8 = (c & 15) * 8;
            const int tok = kv + kr;
            uint4 kvvec = make_uint4(0u, 0u, 0u, 0u);
            uint4 vvvec = make_uint4(0u, 0u, 0u, 0u);
            if (tok < np) {
                kvvec = *reinterpret_cast<const uint4*>(
                    kbuf + size_t(tok) * 2048 + hdim + d8);
                vvvec = *reinterpret_cast<const uint4*>(
                    vbuf + size_t(tok) * 2048 + hdim + d8);
            }
            *reinterpret_cast<uint4*>(sK + kr * STRIDE_Q + d8) = kvvec;
            float fv[8];
            unpack8_half(vvvec, fv);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                sVT[(d8 + i) * STRIDE_VT + kr] = to_half_sat(fv[i]);
            }
        }
        __syncthreads();

        // S = Q K^T (16 x 32 per warp), FP32 accumulation.
        float s[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) s[nt][i] = 0.0f;
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const int ko = kk * 16;
            const __half* qr0 = sQ + (warp * 16 + g) * STRIDE_Q + ko + 2 * t;
            const __half* qr1 = qr0 + 8 * STRIDE_Q;
            unsigned a[4];
            a[0] = *reinterpret_cast<const unsigned*>(qr0);
            a[1] = *reinterpret_cast<const unsigned*>(qr1);
            a[2] = *reinterpret_cast<const unsigned*>(qr0 + 8);
            a[3] = *reinterpret_cast<const unsigned*>(qr1 + 8);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const __half* krp = sK + (nt * 8 + g) * STRIDE_Q + ko + 2 * t;
                unsigned b[2];
                b[0] = *reinterpret_cast<const unsigned*>(krp);
                b[1] = *reinterpret_cast<const unsigned*>(krp + 8);
                mma_m16n8k16(s[nt], a, b, s[nt]);
            }
        }

        // Scale + mask, row max (rows g and g+8).
        float loc0 = -1e30f, loc1 = -1e30f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int k0 = nt * 8 + 2 * t;
            const int k1 = k0 + 1;
            float v0 = s[nt][0] * scale;
            float v1 = s[nt][1] * scale;
            float v2 = s[nt][2] * scale;
            float v3 = s[nt][3] * scale;
            if (k0 >= valid) { v0 = -INFINITY; v2 = -INFINITY; }
            if (k1 >= valid) { v1 = -INFINITY; v3 = -INFINITY; }
            s[nt][0] = v0; s[nt][1] = v1; s[nt][2] = v2; s[nt][3] = v3;
            loc0 = fmaxf(loc0, fmaxf(v0, v1));
            loc1 = fmaxf(loc1, fmaxf(v2, v3));
        }
        loc0 = fmaxf(loc0, __shfl_xor_sync(0xffffffffu, loc0, 1));
        loc0 = fmaxf(loc0, __shfl_xor_sync(0xffffffffu, loc0, 2));
        loc1 = fmaxf(loc1, __shfl_xor_sync(0xffffffffu, loc1, 1));
        loc1 = fmaxf(loc1, __shfl_xor_sync(0xffffffffu, loc1, 2));
        const float nm0 = fmaxf(m0, loc0);
        const float nm1 = fmaxf(m1, loc1);
        const float alpha0 = __expf(m0 - nm0);
        const float alpha1 = __expf(m1 - nm1);
        m0 = nm0;
        m1 = nm1;

        // P = exp(S - m); row sums.
        float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int k0 = nt * 8 + 2 * t;
            const int k1 = k0 + 1;
            float p0 = (k0 < valid) ? __expf(s[nt][0] - nm0) : 0.0f;
            float p1 = (k1 < valid) ? __expf(s[nt][1] - nm0) : 0.0f;
            float p2 = (k0 < valid) ? __expf(s[nt][2] - nm1) : 0.0f;
            float p3 = (k1 < valid) ? __expf(s[nt][3] - nm1) : 0.0f;
            s[nt][0] = p0; s[nt][1] = p1; s[nt][2] = p2; s[nt][3] = p3;
            sum0 += p0 + p1;
            sum1 += p2 + p3;
        }
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
        l0 = l0 * alpha0 + sum0;
        l1 = l1 * alpha1 + sum1;

        // Rescale O accumulators by alpha per row.
#pragma unroll
        for (int nd = 0; nd < 16; ++nd) {
            o[nd][0] *= alpha0;
            o[nd][1] *= alpha0;
            o[nd][2] *= alpha1;
            o[nd][3] *= alpha1;
        }

        // O += P V (two k16 steps over the 32 keys; 16 n8 tiles over dim 128).
#pragma unroll
        for (int kp = 0; kp < 2; ++kp) {
            const int nt0 = kp * 2;
            const int nt1 = nt0 + 1;
            unsigned a[4];
            a[0] = pack_half2(s[nt0][0], s[nt0][1]);
            a[1] = pack_half2(s[nt0][2], s[nt0][3]);
            a[2] = pack_half2(s[nt1][0], s[nt1][1]);
            a[3] = pack_half2(s[nt1][2], s[nt1][3]);
#pragma unroll
            for (int nd = 0; nd < 16; ++nd) {
                const int dim_row = nd * 8 + g;
                const __half* vr = sVT + dim_row * STRIDE_VT + kp * 16 + 2 * t;
                unsigned b[2];
                b[0] = *reinterpret_cast<const unsigned*>(vr);
                b[1] = *reinterpret_cast<const unsigned*>(vr + 8);
                mma_m16n8k16(o[nd], a, b, o[nd]);
            }
        }
        __syncthreads();
    }

    const float inv_l0 = 1.0f / l0;
    const float inv_l1 = 1.0f / l1;
    const int row0 = q_base + warp * 16 + g;
    const int row1 = row0 + 8;
#pragma unroll
    for (int nd = 0; nd < 16; ++nd) {
        const int col = hdim + nd * 8 + 2 * t;
        if (row0 < np) {
            const unsigned h = pack_half2(o[nd][0] * inv_l0, o[nd][1] * inv_l0);
            *reinterpret_cast<unsigned*>(obuf + size_t(row0) * 2048 + col) = h;
        }
        if (row1 < np) {
            const unsigned h = pack_half2(o[nd][2] * inv_l1, o[nd][3] * inv_l1);
            *reinterpret_cast<unsigned*>(obuf + size_t(row1) * 2048 + col) = h;
        }
    }
}

// ---------------------------------------------------------------------------
// F32 reference attention: one block (128 threads = head dim) per (query,head),
// two-pass exact softmax. Correctness reference path; not optimized.
// ---------------------------------------------------------------------------

__device__ __forceinline__ float block_reduce_128(float v, float* s) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) s[warp] = v;
    __syncthreads();
    if (threadIdx.x == 0) s[4] = s[0] + s[1] + s[2] + s[3];
    __syncthreads();
    const float r = s[4];
    __syncthreads();
    return r;
}

__global__ void __launch_bounds__(128) attention_f32_kernel(
    const float* __restrict__ qbuf, const float* __restrict__ kbuf,
    const float* __restrict__ vbuf, float* __restrict__ obuf, int np) {
    const int qrow = blockIdx.x;
    const int head = blockIdx.y;
    const int tid = threadIdx.x;
    __shared__ float red[8];
    const float* qp = qbuf + size_t(qrow) * 2048 + head * 128;
    const float q = qp[tid];
    const float scale = 0.08838834764831845f;
    float m = -INFINITY;
    for (int j = 0; j < np; ++j) {
        const float dot = q * kbuf[size_t(j) * 2048 + head * 128 + tid];
        const float sc = block_reduce_128(dot, red) * scale;
        m = fmaxf(m, sc);
    }
    float sum = 0.0f;
    float acc = 0.0f;
    for (int j = 0; j < np; ++j) {
        const float dot = q * kbuf[size_t(j) * 2048 + head * 128 + tid];
        const float sc = block_reduce_128(dot, red) * scale;
        const float e = expf(sc - m);
        sum += e;
        acc += e * vbuf[size_t(j) * 2048 + head * 128 + tid];
    }
    obuf[size_t(qrow) * 2048 + head * 128 + tid] = acc / sum;
}

__global__ void warmup_kernel(int* p) {
    if (threadIdx.x == 0 && p) *p = 1;
}

// ---------------------------------------------------------------------------
// Transient allocation tracker + RAII resource holder.
// ---------------------------------------------------------------------------

struct ScratchTracker {
    uint64_t cur = 0;
    uint64_t peak = 0;
    bool alloc(void** ptr, size_t bytes, std::string& err, const char* what) {
        cudaError_t e = cudaMalloc(ptr, bytes);
        if (e != cudaSuccess) {
            // Clear the sticky last-error state so a caller can recover (e.g.
            // retry with a borrowed scratch buffer) without a stale CUDA error.
            (void)cudaGetLastError();
            err = std::string("cudaMalloc(") + what + ", " + std::to_string(bytes) +
                  "): " + cudaGetErrorString(e);
            return false;
        }
        cur += bytes;
        if (cur > peak) peak = cur;
        return true;
    }
    void track_borrowed(size_t bytes) {
        cur += bytes;
        if (cur > peak) peak = cur;
    }
    void release(void** ptr, size_t bytes) {
        if (*ptr) {
            cudaFree(*ptr);
            *ptr = nullptr;
            cur -= bytes;
        }
    }
};

struct EncoderResources {
    ScratchTracker scratch;
    void* arena = nullptr;
    size_t arena_bytes = 0;
    void* raw_ring = nullptr;
    size_t raw_ring_bytes = 0;
    size_t raw_slot_bytes = 0;
    void* stage = nullptr;
    size_t stage_bytes = 0;
    void* small = nullptr;
    size_t small_bytes = 0;
    uint8_t* pinned[2] = {nullptr, nullptr};
    size_t pinned_slot_bytes = 0;
    cudaStream_t compute = nullptr;
    cudaStream_t copy = nullptr;
    cudaEvent_t ev_copy[2] = {nullptr, nullptr};
    cudaEvent_t ev_raw_free[2] = {nullptr, nullptr};
    bool streams_ready = false;
    bool borrowed = false;  // all four scratch buffers alias a caller loan

    ~EncoderResources() {
        if (compute) cudaStreamDestroy(compute);
        if (copy) cudaStreamDestroy(copy);
        for (int i = 0; i < 2; ++i) {
            if (ev_copy[i]) cudaEventDestroy(ev_copy[i]);
            if (ev_raw_free[i]) cudaEventDestroy(ev_raw_free[i]);
            if (pinned[i]) cudaFreeHost(pinned[i]);
        }
        if (!borrowed) {
            scratch.release(&arena, arena_bytes);
            scratch.release(&raw_ring, raw_ring_bytes);
            scratch.release(&stage, stage_bytes);
            scratch.release(&small, small_bytes);
        }
    }

    bool init(size_t arena_b, size_t stage_b, size_t small_b, std::string& err,
              void* loan_base = nullptr, size_t loan_bytes = 0) {
        arena_bytes = arena_b;
        stage_bytes = stage_b;
        small_bytes = small_b;
        raw_slot_bytes = kM5VisionRawTileBytes;
        raw_ring_bytes = 2 * raw_slot_bytes;
        if (loan_base) {
            auto al = [](size_t v) { return (v + 255) & ~size_t(255); };
            const size_t off_arena = 0;
            const size_t off_raw = al(arena_bytes);
            const size_t off_stage = off_raw + al(raw_ring_bytes);
            const size_t off_small = off_stage + al(stage_bytes);
            const size_t need = off_small + al(small_bytes);
            if (loan_bytes < need) {
                err = "borrowed scratch too small (" + std::to_string(loan_bytes) +
                      " < " + std::to_string(need) + ")";
                return false;
            }
            borrowed = true;
            uint8_t* b = reinterpret_cast<uint8_t*>(loan_base);
            arena = b + off_arena;
            raw_ring = b + off_raw;
            stage = b + off_stage;
            small = b + off_small;
            scratch.track_borrowed(arena_bytes);
            scratch.track_borrowed(raw_ring_bytes);
            scratch.track_borrowed(stage_bytes);
            scratch.track_borrowed(small_bytes);
        } else {
            if (!scratch.alloc(&arena, arena_bytes, err, "arena")) return false;
            if (!scratch.alloc(&raw_ring, raw_ring_bytes, err, "raw_ring")) return false;
            if (!scratch.alloc(&stage, stage_bytes, err, "stage")) return false;
            if (!scratch.alloc(&small, small_bytes, err, "small")) return false;
        }
        pinned_slot_bytes = kM5VisionRawTileBytes;
        for (int i = 0; i < 2; ++i) {
            cudaError_t e = cudaHostAlloc(reinterpret_cast<void**>(&pinned[i]),
                                          pinned_slot_bytes, cudaHostAllocDefault);
            if (e != cudaSuccess) {
                err = std::string("cudaHostAlloc: ") + cudaGetErrorString(e);
                return false;
            }
        }
        if (cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking) != cudaSuccess) {
            err = "cudaStreamCreateWithFlags failed";
            return false;
        }
        streams_ready = true;
        for (int i = 0; i < 2; ++i) {
            if (cudaEventCreateWithFlags(&ev_copy[i], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev_raw_free[i], cudaEventDisableTiming) !=
                    cudaSuccess) {
                err = "cudaEventCreateWithFlags failed";
                return false;
            }
        }
        return true;
    }
};

enum OpType { OP_NORM = 0, OP_ROPE = 1, OP_ATTN = 2, OP_MERGE = 3, OP_GEMM = 4 };
enum EpiKind { EPI_WRITE = 0, EPI_RESIDUAL = 1, EPI_SWIGLU = 2, EPI_GELU = 3, EPI_ROPE = 4 };

struct GemmOp {
    const M5VisionMatrixView* W = nullptr;
    int64_t n_start = 0;
    int64_t n_rows = 0;
    void* A = nullptr;
    void* C = nullptr;
    int M = 0;
    int K = 0;
    int Kpad = 0;
    int lda = 0;
    int ldc = 0;
    int epi = 0;
    bool c_f32 = false;    // C epilogue/output is F32 (residual stream x)
    bool f32_gemm = false; // F32 A/W/F32 GEMM path (patch_embd in prod, all in ref)
    // Fused RMSNorm-A source (A computed from X*inv*norm_w, F32 -> F16 hi/lo).
    bool a_norm = false;
    const float* norm_x = nullptr;
    const float* norm_inv = nullptr;
    const float* norm_w = nullptr;
    int norm_lda = 0;
    // Fused 2D RoPE epilogue parameters (Q/K GEMMs).
    const float* rope_cos = nullptr;
    const float* rope_sin = nullptr;
    int rope_gx = 0;
};

struct Op {
    int type = OP_NORM;
    // norm: src/dst/w/inv_out/norm_kind; rope: q/k/np/gx/cos/sin;
    // attn: q/k/v/np; merge: src/dst/gx
    const void* src = nullptr;
    void* dst = nullptr;
    const float* w = nullptr;
    float* inv_out = nullptr;
    int norm_kind = 0;  // 0: F32 in-place, 1: F32->F16+inv, 2: F32->F16, 3: inv only
    void* q = nullptr;
    void* k = nullptr;
    void* v = nullptr;
    int np = 0;
    int gx = 0;
    const float* cos_tbl = nullptr;
    const float* sin_tbl = nullptr;
    GemmOp gemm;
};

}  // namespace

struct GemmSpec {
    int epi = EPI_WRITE;
    bool c_f32 = false;
    bool f32_gemm = false;
    bool a_norm = false;
    const float* norm_inv = nullptr;
    const float* norm_w = nullptr;
    int norm_lda = 0;
    const float* rope_cos = nullptr;
    const float* rope_sin = nullptr;
    int rope_gx = 0;
};

bool m5_vision_cuda_encode(const M5VisionModelView& model,
                           const M5VisionPrepared& prep, bool f32_reference,
                           bool verbose, void* scratch_borrow,
                           size_t scratch_borrow_bytes, M5VisionCudaResult& out,
                           std::string& err) {
    const double t_start = now_ms();
    err.clear();
    const int gx = prep.gx, gy = prep.gy, np = prep.np;
    if (np <= 0 || np != gx * gy || (gx & 1) || (gy & 1) || gx < 2 || gy < 2) {
        err = "m5_vision_cuda: invalid patch grid";
        return false;
    }
    const int kpad_patch = prep.patch_kpad;
    if (!prep.patch_f32 || kpad_patch < kM5VisionPatchDim || (kpad_patch % 32) != 0 ||
        prep.patch_data.size() < size_t(np) * size_t(kpad_patch) * 4u) {
        err = "m5_vision_cuda: invalid patch buffer (expects padded F32 patches)";
        return false;
    }
    const size_t es = f32_reference ? 4 : 2;
    const size_t S2 = size_t(np) * 2048 * es;
    const int n_merged = (gx / 2) * (gy / 2);
    const int maxdim = std::max(gx, gy);
    const size_t n_small_base = size_t(2048) * 62 + size_t(128) * size_t(maxdim);
    const size_t n_small_floats = n_small_base + (f32_reference ? 0 : size_t(np));
    const size_t small_bytes = ((n_small_floats * 4 + 255) / 256) * 256;
    const size_t stage_bytes = f32_reference ? (32ull << 20) : (16ull << 20);
    const size_t arena_bytes = 5 * S2;
    const M5VisionScratchLayout sl = m5_vision_scratch_layout(gx, gy, f32_reference);

    // F32 reference mode is a verification path; guard against absurd images.
    if (f32_reference && sl.total_bytes > (4ull * 1024 * 1024 * 1024)) {
        err = "m5_vision_cuda: image too large for f32_reference mode";
        return false;
    }

    EncoderResources res;
    if (!res.init(arena_bytes, stage_bytes, small_bytes, err, scratch_borrow,
                  scratch_borrow_bytes))
        return false;
    const cudaStream_t cs = res.compute;
    auto launch_check = [&](const char* what) -> bool {
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("m5_vision_cuda: ") + what + ": " + cudaGetErrorString(e);
            return false;
        }
        return true;
    };
    auto call_check = [&](cudaError_t e, const char* what) -> bool {
        if (e != cudaSuccess) {
            err = std::string("m5_vision_cuda: ") + what + ": " + cudaGetErrorString(e);
            return false;
        }
        return true;
    };

    // Device buffer pointers into the single 5*S2 activation arena.
    // Production (F16 TC) layout: x is F32 residual [Np,2048] (2*S2 bytes);
    // three F16 slots A/B/C at 2/3/4*S2. Attention: V=A, Q=slotB->O, K=slotC.
    // FFN: act = A..C (3*S2 [Np,6144] F16). Merger: h=A, z=B, m/y/out=C.
    // Reference layout keeps five equal F32 buffers (x,h,q,k,v).
    unsigned char* arena = reinterpret_cast<unsigned char*>(res.arena);
    void *xbuf = nullptr, *hbuf = nullptr, *qbuf = nullptr, *kbuf = nullptr,
         *vbuf = nullptr, *actbuf = nullptr, *zdev = nullptr, *mdev = nullptr,
         *ydev = nullptr, *outdev = nullptr, *patchdev = nullptr;
    if (f32_reference) {
        xbuf = arena;
        hbuf = arena + S2;
        qbuf = arena + 2 * S2;
        kbuf = arena + 3 * S2;
        vbuf = arena + 4 * S2;
        actbuf = qbuf;
        zdev = arena + 2 * S2;
        mdev = arena + 3 * S2;
        ydev = arena + 3 * S2 + S2 / 4;
        outdev = arena + 3 * S2 + (5 * S2) / 8;
        patchdev = arena + 2 * S2;
    } else {
        xbuf = arena;  // F32 residual, 2*S2 bytes
        hbuf = arena + 2 * S2;  // F16 slot A (also V, act base, input_norm h)
        vbuf = arena + 2 * S2;
        qbuf = arena + 3 * S2;  // F16 slot B (Q -> O, z)
        kbuf = arena + 4 * S2;  // F16 slot C (K, merger/projector outputs)
        actbuf = arena + 2 * S2;  // [Np,6144] F16 covers slots A..C
        zdev = arena + 3 * S2;
        mdev = arena + 4 * S2;
        ydev = arena + 4 * S2 + S2 / 4;
        outdev = arena + 4 * S2 + (5 * S2) / 8;
        patchdev = arena + 2 * S2;
    }

    // Small weight vectors + RoPE tables + inv_rms scratch (single upload).
    std::vector<float> small_host(n_small_floats, 0.0f);
    std::memcpy(&small_host[0], model.pre_ln, 2048 * sizeof(float));
    std::memcpy(&small_host[2048], model.input_norm, 2048 * sizeof(float));
    for (int l = 0; l < kM5VisionLayers; ++l) {
        float* ln1 = &small_host[4096 + l * 4096];
        float* ln2 = ln1 + 2048;
        std::memcpy(ln1, model.layers[l].ln1, 2048 * sizeof(float));
        std::memcpy(ln2, model.layers[l].ln2, 2048 * sizeof(float));
    }
    const size_t cos_off = size_t(2048) * 62;
    const size_t sin_off = cos_off + size_t(64) * size_t(maxdim);
    {
        double freq[64];
        for (int m = 0; m < 64; ++m) freq[m] = std::pow(model.rope_base, -double(m) / 64.0);
        for (int pos = 0; pos < maxdim; ++pos) {
            for (int m = 0; m < 64; ++m) {
                const double ang = double(pos) * freq[m];
                small_host[cos_off + size_t(pos) * 64 + m] = float(std::cos(ang));
                small_host[sin_off + size_t(pos) * 64 + m] = float(std::sin(ang));
            }
        }
    }
    if (!call_check(cudaMemcpyAsync(res.small, small_host.data(), small_bytes,
                                    cudaMemcpyHostToDevice, cs),
                    "upload small weights"))
        return false;
    const size_t patch_bytes = size_t(np) * size_t(kpad_patch) * 4u;
    if (!call_check(cudaMemcpyAsync(patchdev, prep.patch_data.data(), patch_bytes,
                                    cudaMemcpyHostToDevice, cs),
                    "upload patches"))
        return false;
    if (!call_check(cudaStreamSynchronize(cs), "sync small/patch upload")) return false;

    const float* small_dev = reinterpret_cast<const float*>(res.small);
    const float* pre_ln_dev = small_dev + 0;
    const float* input_norm_dev = small_dev + 2048;
    auto ln1_dev = [&](int l) { return small_dev + 4096 + l * 4096; };
    auto ln2_dev = [&](int l) { return small_dev + 4096 + l * 4096 + 2048; };
    const float* cos_dev = small_dev + cos_off;
    const float* sin_dev = small_dev + sin_off;
    float* inv_dev = f32_reference ? nullptr : const_cast<float*>(small_dev + n_small_base);

    // Build the operation list.
    std::vector<Op> ops;
    ops.reserve(1200);
    auto add_norm = [&](int kind, const void* src, void* dst, const float* w, float* inv) {
        Op o;
        o.type = OP_NORM;
        o.norm_kind = kind;
        o.src = src;
        o.dst = dst;
        o.w = w;
        o.inv_out = inv;
        o.np = np;
        ops.push_back(o);
    };
    auto add_gemm = [&](const M5VisionMatrixView& Wm, int64_t Nfull, void* A, void* C,
                        int M, int K, int lda, int ldc, const GemmSpec& gs) -> bool {
        if (Wm.cols != K || Wm.rows != Nfull || (Nfull % 64) != 0) {
            err = "m5_vision_cuda: matrix shape mismatch";
            return false;
        }
        const int Kpad = ((K + 31) / 32) * 32;
        const uint64_t rr = Wm.row_bytes;
        int max_rows = int(kM5VisionRawTileBytes / rr);
        if (max_rows > Nfull) max_rows = int(Nfull);
        max_rows = (max_rows / 64) * 64;
        if (max_rows < 64) {
            err = "m5_vision_cuda: weight row too large for staging tile";
            return false;
        }
        const bool stage_f32 = f32_reference || gs.f32_gemm;
        const bool q8_split = !stage_f32 && Wm.format == M5VisionMatrixFormat::Q8_0;
        for (int64_t n0 = 0; n0 < Nfull; n0 += max_rows) {
            int64_t rows = Nfull - n0;
            if (rows > max_rows) rows = max_rows;
            size_t out_tile_bytes;
            if (q8_split)
                out_tile_bytes = size_t(rows) * size_t(K) * 2u +
                                 size_t(rows) * size_t(K / 32) * 2u;
            else
                out_tile_bytes = size_t(rows) * size_t(Kpad) * (stage_f32 ? 4u : 2u);
            if (out_tile_bytes > res.stage_bytes) {
                err = "m5_vision_cuda: staged weight tile exceeds staging buffer";
                return false;
            }
            Op o;
            o.type = OP_GEMM;
            o.gemm.W = &Wm;
            o.gemm.n_start = n0;
            o.gemm.n_rows = rows;
            o.gemm.A = A;
            o.gemm.C = C;
            o.gemm.M = M;
            o.gemm.K = K;
            o.gemm.Kpad = Kpad;
            o.gemm.lda = lda;
            o.gemm.ldc = ldc;
            o.gemm.epi = gs.epi;
            o.gemm.c_f32 = f32_reference || gs.c_f32;
            o.gemm.f32_gemm = stage_f32;
            o.gemm.a_norm = gs.a_norm && !f32_reference;
            o.gemm.norm_x = reinterpret_cast<const float*>(A);
            o.gemm.norm_inv = gs.norm_inv;
            o.gemm.norm_w = gs.norm_w;
            o.gemm.norm_lda = gs.norm_lda;
            o.gemm.rope_cos = gs.rope_cos;
            o.gemm.rope_sin = gs.rope_sin;
            o.gemm.rope_gx = gs.rope_gx;
            ops.push_back(o);
        }
        return true;
    };
    auto add_rope = [&]() {
        Op o;
        o.type = OP_ROPE;
        o.q = qbuf;
        o.k = kbuf;
        o.np = np;
        o.gx = gx;
        o.cos_tbl = cos_dev;
        o.sin_tbl = sin_dev;
        ops.push_back(o);
    };
    auto add_attn = [&]() {
        Op o;
        o.type = OP_ATTN;
        o.q = qbuf;
        o.k = kbuf;
        o.v = vbuf;
        o.np = np;
        ops.push_back(o);
    };
    auto add_merge = [&]() {
        Op o;
        o.type = OP_MERGE;
        o.src = hbuf;
        o.dst = zdev;
        o.np = n_merged;
        o.gx = gx;
        ops.push_back(o);
    };

    if (f32_reference) {
        GemmSpec gs;
        if (!add_gemm(model.patch_embd, 2048, patchdev, xbuf, np, kM5VisionPatchDim,
                      kpad_patch, 2048, gs))
            return false;
        add_norm(0, xbuf, xbuf, pre_ln_dev, nullptr);
        for (int l = 0; l < kM5VisionLayers; ++l) {
            const auto& L = model.layers[l];
            add_norm(0, xbuf, hbuf, ln1_dev(l), nullptr);
            gs = GemmSpec{};
            if (!add_gemm(L.q, 2048, hbuf, qbuf, np, 2048, 2048, 2048, gs)) return false;
            if (!add_gemm(L.k, 2048, hbuf, kbuf, np, 2048, 2048, 2048, gs)) return false;
            if (!add_gemm(L.v, 2048, hbuf, vbuf, np, 2048, 2048, 2048, gs)) return false;
            add_rope();
            add_attn();
            gs = GemmSpec{};
            gs.epi = EPI_RESIDUAL;
            gs.c_f32 = true;
            if (!add_gemm(L.o, 2048, qbuf, xbuf, np, 2048, 2048, 2048, gs)) return false;
            add_norm(0, xbuf, hbuf, ln2_dev(l), nullptr);
            gs = GemmSpec{};
            if (!add_gemm(L.gate, 6144, hbuf, actbuf, np, 2048, 2048, 6144, gs))
                return false;
            gs.epi = EPI_SWIGLU;
            if (!add_gemm(L.up, 6144, hbuf, actbuf, np, 2048, 2048, 6144, gs))
                return false;
            gs = GemmSpec{};
            gs.epi = EPI_RESIDUAL;
            gs.c_f32 = true;
            if (!add_gemm(L.down, 2048, actbuf, xbuf, np, 6144, 6144, 2048, gs))
                return false;
        }
        add_norm(0, xbuf, hbuf, input_norm_dev, nullptr);
        add_merge();
        GemmSpec gs2;
        if (!add_gemm(model.patch_merger, 2048, zdev, mdev, n_merged, 8192, 8192, 2048,
                      gs2))
            return false;
        gs2.epi = EPI_GELU;
        if (!add_gemm(model.mm1, 3072, mdev, ydev, n_merged, 2048, 2048, 3072, gs2))
            return false;
        gs2 = GemmSpec{};
        if (!add_gemm(model.mm2, 3072, ydev, outdev, n_merged, 3072, 3072, 3072, gs2))
            return false;
    } else {
        // Production F16 tensor-core path with F32 residual stream.
        {
            GemmSpec gs;
            gs.epi = EPI_WRITE;
            gs.f32_gemm = true;
            gs.c_f32 = true;
            if (!add_gemm(model.patch_embd, 2048, patchdev, xbuf, np, kM5VisionPatchDim,
                          kpad_patch, 2048, gs))
                return false;
        }
        add_norm(0, xbuf, xbuf, pre_ln_dev, nullptr);  // pre_ln F32 in place
        for (int l = 0; l < kM5VisionLayers; ++l) {
            const auto& L = model.layers[l];
            add_norm(3, xbuf, nullptr, nullptr, inv_dev);  // ln1 inv_rms
            {
                GemmSpec gs;
                gs.a_norm = true;
                gs.norm_inv = inv_dev;
                gs.norm_w = ln1_dev(l);
                gs.norm_lda = 2048;
                gs.epi = EPI_ROPE;
                gs.rope_cos = cos_dev;
                gs.rope_sin = sin_dev;
                gs.rope_gx = gx;
                if (!add_gemm(L.q, 2048, xbuf, qbuf, np, 2048, 2048, 2048, gs)) return false;
                if (!add_gemm(L.k, 2048, xbuf, kbuf, np, 2048, 2048, 2048, gs)) return false;
                gs.epi = EPI_WRITE;
                gs.rope_cos = nullptr;
                gs.rope_sin = nullptr;
                if (!add_gemm(L.v, 2048, xbuf, vbuf, np, 2048, 2048, 2048, gs)) return false;
            }
            add_attn();
            {
                GemmSpec gs;
                gs.epi = EPI_RESIDUAL;
                gs.c_f32 = true;
                if (!add_gemm(L.o, 2048, qbuf, xbuf, np, 2048, 2048, 2048, gs)) return false;
            }
            add_norm(3, xbuf, nullptr, nullptr, inv_dev);  // ln2 inv_rms
            {
                GemmSpec gs;
                gs.a_norm = true;
                gs.norm_inv = inv_dev;
                gs.norm_w = ln2_dev(l);
                gs.norm_lda = 2048;
                gs.epi = EPI_WRITE;
                if (!add_gemm(L.gate, 6144, xbuf, actbuf, np, 2048, 2048, 6144, gs))
                    return false;
                gs.epi = EPI_SWIGLU;
                if (!add_gemm(L.up, 6144, xbuf, actbuf, np, 2048, 2048, 6144, gs))
                    return false;
            }
            {
                GemmSpec gs;
                gs.epi = EPI_RESIDUAL;
                gs.c_f32 = true;
                if (!add_gemm(L.down, 2048, actbuf, xbuf, np, 6144, 6144, 2048, gs))
                    return false;
            }
        }
        add_norm(2, xbuf, hbuf, input_norm_dev, nullptr);  // x F32 -> h F16
        add_merge();
        GemmSpec gs;
        if (!add_gemm(model.patch_merger, 2048, zdev, mdev, n_merged, 8192, 8192, 2048,
                      gs))
            return false;
        gs.epi = EPI_GELU;
        if (!add_gemm(model.mm1, 3072, mdev, ydev, n_merged, 2048, 2048, 3072, gs))
            return false;
        gs = GemmSpec{};
        if (!add_gemm(model.mm2, 3072, ydev, outdev, n_merged, 3072, 3072, 3072, gs))
            return false;
    }

    // Configure dynamic shared memory for attention + fused-norm GEMM.
    if (!f32_reference) {
        if (!call_check(cudaFuncSetAttribute(attention_f16_kernel,
                                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             kAttnTileSmemBytes),
                        "cudaFuncSetAttribute(attention)"))
            return false;
        if (!call_check(cudaFuncSetAttribute(gemm_f16_normA_kernel,
                                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             kNormASmemBytes),
                        "cudaFuncSetAttribute(normA gemm)"))
            return false;
    }

    // Locate GEMM ops for lookahead prefetch.
    std::vector<int> next_gemm(ops.size(), -1);
    {
        int next = -1;
        for (int i = int(ops.size()) - 1; i >= 0; --i) {
            next_gemm[size_t(i)] = next;
            if (ops[size_t(i)].type == OP_GEMM) next = i;
        }
    }
    int first_gemm = -1;
    for (int i = 0; i < int(ops.size()); ++i) {
        if (ops[size_t(i)].type == OP_GEMM) {
            first_gemm = i;
            break;
        }
    }
    if (first_gemm < 0) {
        err = "m5_vision_cuda: no GEMM operations";
        return false;
    }

    bool pinned_pending[2] = {false, false};
    bool raw_slot_used[2] = {false, false};
    auto prefetch_gemm = [&](int op_index, int slot) -> bool {
        const GemmOp& g = ops[size_t(op_index)].gemm;
        const M5VisionMatrixView& W = *g.W;
        const uint64_t raw_bytes = uint64_t(g.n_rows) * W.row_bytes;
        if (raw_bytes > res.raw_slot_bytes) {
            err = "m5_vision_cuda: raw weight tile exceeds ring slot";
            return false;
        }
        if (pinned_pending[slot]) {
            if (!call_check(cudaEventSynchronize(res.ev_copy[slot]),
                            "wait pinned slot"))
                return false;
        }
        std::memcpy(res.pinned[slot], W.data + uint64_t(g.n_start) * W.row_bytes,
                    size_t(raw_bytes));
        if (raw_slot_used[slot]) {
            if (!call_check(cudaStreamWaitEvent(res.copy, res.ev_raw_free[slot], 0),
                            "wait raw slot free"))
                return false;
        }
        void* dst = reinterpret_cast<unsigned char*>(res.raw_ring) +
                    size_t(slot) * res.raw_slot_bytes;
        if (!call_check(cudaMemcpyAsync(dst, res.pinned[slot], size_t(raw_bytes),
                                        cudaMemcpyHostToDevice, res.copy),
                        "H2D raw weight tile"))
            return false;
        if (!call_check(cudaEventRecord(res.ev_copy[slot], res.copy), "record copy event"))
            return false;
        pinned_pending[slot] = true;
        return true;
    };

    if (!prefetch_gemm(first_gemm, 0)) return false;
    int gemm_counter = 0;

    for (int oi = 0; oi < int(ops.size()); ++oi) {
        const Op& op = ops[size_t(oi)];
        switch (op.type) {
            case OP_NORM: {
                if (f32_reference || op.norm_kind == 0) {
                    rmsnorm_kernel<true><<<np, 256, 0, cs>>>(
                        op.src, op.dst, op.w, model.rms_eps);
                } else if (op.norm_kind == 1) {
                    rmsnorm_f32_to_f16_kernel<<<np, 256, 0, cs>>>(
                        reinterpret_cast<const float*>(op.src),
                        reinterpret_cast<__half*>(op.dst), op.w, op.inv_out,
                        model.rms_eps);
                } else if (op.norm_kind == 2) {
                    rmsnorm_f32_to_f16_kernel<<<np, 256, 0, cs>>>(
                        reinterpret_cast<const float*>(op.src),
                        reinterpret_cast<__half*>(op.dst), op.w, nullptr,
                        model.rms_eps);
                } else {
                    rms_inv_kernel<<<np, 256, 0, cs>>>(
                        reinterpret_cast<const float*>(op.src), op.inv_out, model.rms_eps);
                }
                if (!launch_check("rmsnorm")) return false;
                break;
            }
            case OP_ROPE: {
                if (!f32_reference) {
                    err = "m5_vision_cuda: unexpected separate RoPE op in F16 path";
                    return false;
                }
                rope2d_kernel<true><<<np, 256, 0, cs>>>(op.q, np, gx, op.cos_tbl,
                                                        op.sin_tbl);
                rope2d_kernel<true><<<np, 256, 0, cs>>>(op.k, np, gx, op.cos_tbl,
                                                        op.sin_tbl);
                if (!launch_check("rope2d")) return false;
                break;
            }
            case OP_ATTN: {
                if (f32_reference) {
                    attention_f32_kernel<<<dim3(np, kM5VisionHeads), 128, 0, cs>>>(
                        reinterpret_cast<const float*>(op.q),
                        reinterpret_cast<const float*>(op.k),
                        reinterpret_cast<const float*>(op.v),
                        reinterpret_cast<float*>(op.q), np);
                } else {
                    const int grid_x = (np + 127) / 128;
                    attention_f16_kernel<<<dim3(grid_x, kM5VisionHeads), 256,
                                           kAttnTileSmemBytes, cs>>>(
                        reinterpret_cast<const __half*>(op.q),
                        reinterpret_cast<const __half*>(op.k),
                        reinterpret_cast<const __half*>(op.v),
                        reinterpret_cast<__half*>(op.q), np);
                }
                if (!launch_check("attention")) return false;
                break;
            }
            case OP_MERGE: {
                if (f32_reference) {
                    merge_gather_kernel<true><<<n_merged, 256, 0, cs>>>(
                        op.src, op.dst, gx);
                } else {
                    merge_gather_kernel<false><<<n_merged, 256, 0, cs>>>(
                        op.src, op.dst, gx);
                }
                if (!launch_check("merge_gather")) return false;
                break;
            }
            case OP_GEMM: {
                const GemmOp& g = op.gemm;
                const int slot = gemm_counter & 1;
                const int ngi = next_gemm[size_t(oi)];
                if (ngi >= 0) {
                    if (!prefetch_gemm(ngi, (gemm_counter + 1) & 1)) return false;
                }
                if (!call_check(cudaStreamWaitEvent(cs, res.ev_copy[slot], 0),
                                "compute wait copy"))
                    return false;
                void* raw_ptr = reinterpret_cast<unsigned char*>(res.raw_ring) +
                                size_t(slot) * res.raw_slot_bytes;
                const M5VisionMatrixView& W = *g.W;
                const int64_t rows = g.n_rows;
                const bool q8_split =
                    !g.f32_gemm && W.format == M5VisionMatrixFormat::Q8_0;
                if (g.f32_gemm) {
                    switch (W.format) {
                        case M5VisionMatrixFormat::Q8_0:
                            dequant_q8_tile_kernel<true><<<int(rows), 256, 0, cs>>>(
                                reinterpret_cast<const uint8_t*>(raw_ptr), res.stage,
                                g.K, g.Kpad);
                            break;
                        case M5VisionMatrixFormat::BF16:
                            dequant_bf16_tile_kernel<true><<<int(rows), 256, 0, cs>>>(
                                reinterpret_cast<const uint8_t*>(raw_ptr), res.stage,
                                g.K, g.Kpad);
                            break;
                        default:
                            dequant_f32_tile_kernel<true><<<int(rows), 256, 0, cs>>>(
                                reinterpret_cast<const uint8_t*>(raw_ptr), res.stage,
                                g.K, g.Kpad);
                            break;
                    }
                } else if (q8_split) {
                    __half* qptr = reinterpret_cast<__half*>(res.stage);
                    __half* sptr = qptr + size_t(rows) * size_t(g.K);
                    dequant_q8_split_kernel<<<int(rows), 256, 0, cs>>>(
                        reinterpret_cast<const uint8_t*>(raw_ptr), qptr, sptr, g.K);
                } else {
                    switch (W.format) {
                        case M5VisionMatrixFormat::Q8_0:
                            dequant_q8_tile_kernel<false><<<int(rows), 256, 0, cs>>>(
                                reinterpret_cast<const uint8_t*>(raw_ptr), res.stage,
                                g.K, g.Kpad);
                            break;
                        case M5VisionMatrixFormat::BF16:
                            dequant_bf16_tile_kernel<false><<<int(rows), 256, 0, cs>>>(
                                reinterpret_cast<const uint8_t*>(raw_ptr), res.stage,
                                g.K, g.Kpad);
                            break;
                        default:
                            dequant_f32_tile_kernel<false><<<int(rows), 256, 0, cs>>>(
                                reinterpret_cast<const uint8_t*>(raw_ptr), res.stage,
                                g.K, g.Kpad);
                            break;
                    }
                }
                if (!launch_check("dequant")) return false;
                if (!call_check(cudaEventRecord(res.ev_raw_free[slot], cs),
                                "record raw free event"))
                    return false;
                raw_slot_used[slot] = true;
                const dim3 grid((g.M + 127) / 128, int(rows / 64));
                const dim3 grid64((g.M + 63) / 64, int(rows / 64));
                if (g.f32_gemm) {
                    float* cptr = reinterpret_cast<float*>(g.C) + g.n_start;
                    gemm_f32_kernel<<<grid64, 256, 0, cs>>>(
                        reinterpret_cast<const float*>(g.A),
                        reinterpret_cast<const float*>(res.stage), cptr, g.M, g.Kpad,
                        g.lda, g.ldc, g.epi);
                } else if (q8_split) {
                    const __half* qptr = reinterpret_cast<const __half*>(res.stage);
                    const __half* sptr = qptr + size_t(rows) * size_t(g.K);
                    void* cptr = g.c_f32
                                     ? static_cast<void*>(reinterpret_cast<float*>(g.C) + g.n_start)
                                     : static_cast<void*>(reinterpret_cast<__half*>(g.C) + g.n_start);
                    if (g.a_norm) {
                        gemm_q8_kernel<true><<<grid64, 256, 29184, cs>>>(
                            nullptr, g.norm_x, g.norm_inv, g.norm_w, qptr, sptr, cptr,
                            g.M, g.K, g.norm_lda, g.ldc, g.epi, g.rope_cos,
                            g.rope_sin, g.rope_gx, int(g.n_start));
                    } else {
                        gemm_q8_kernel<false><<<grid64, 256, 18944, cs>>>(
                            reinterpret_cast<const __half*>(g.A), nullptr, nullptr,
                            nullptr, qptr, sptr, cptr, g.M, g.K, g.lda, g.ldc,
                            g.epi, g.rope_cos, g.rope_sin, g.rope_gx,
                            int(g.n_start));
                    }
                } else if (g.a_norm) {
                    __half* cptr = reinterpret_cast<__half*>(g.C) + g.n_start;
                    gemm_f16_normA_kernel<<<grid, 256, kNormASmemBytes, cs>>>(
                        g.norm_x, g.norm_inv, g.norm_w,
                        reinterpret_cast<const __half*>(res.stage), cptr, g.M, g.Kpad,
                        g.norm_lda, g.ldc, g.epi, g.rope_cos, g.rope_sin, g.rope_gx,
                        int(g.n_start));
                } else if (g.c_f32) {
                    float* cptr = reinterpret_cast<float*>(g.C) + g.n_start;
                    gemm_f16_kernel<true><<<grid, 256, 32768, cs>>>(
                        reinterpret_cast<const __half*>(g.A),
                        reinterpret_cast<const __half*>(res.stage), cptr, g.M, g.Kpad,
                        g.lda, g.ldc, g.epi, nullptr, nullptr, 0, 0);
                } else {
                    __half* cptr = reinterpret_cast<__half*>(g.C) + g.n_start;
                    gemm_f16_kernel<false><<<grid, 256, 32768, cs>>>(
                        reinterpret_cast<const __half*>(g.A),
                        reinterpret_cast<const __half*>(res.stage), cptr, g.M, g.Kpad,
                        g.lda, g.ldc, g.epi, g.rope_cos, g.rope_sin, g.rope_gx,
                        int(g.n_start));
                }
                if (!launch_check("gemm")) return false;
                if (verbose && (gemm_counter % 60) == 0) {
                    std::fprintf(stderr, "[m5_vision.cu] gemm %d/%d M=%d Ntile=%lld K=%d\n",
                                 gemm_counter, int(ops.size()), g.M, (long long)rows, g.K);
                }
                ++gemm_counter;
                break;
            }
            default:
                err = "m5_vision_cuda: unknown op";
                return false;
        }
    }

    if (!call_check(cudaStreamSynchronize(cs), "compute sync")) return false;
    if (!call_check(cudaStreamSynchronize(res.copy), "copy sync")) return false;

    // D2H projected rows through the pinned ring slots, converting to F32.
    const size_t out_elems = size_t(n_merged) * kM5VisionProjection;
    const size_t out_bytes = out_elems * es;
    out.merged_rows.resize(out_elems);
    size_t done = 0;
    while (done < out_bytes) {
        const size_t chunk = std::min(out_bytes - done, res.pinned_slot_bytes);
        if (!call_check(cudaMemcpy(res.pinned[0],
                                   reinterpret_cast<const unsigned char*>(outdev) + done,
                                   chunk, cudaMemcpyDeviceToHost),
                        "D2H output chunk"))
            return false;
        if (f32_reference) {
            std::memcpy(reinterpret_cast<unsigned char*>(out.merged_rows.data()) + done,
                        res.pinned[0], chunk);
        } else {
            const uint16_t* src = reinterpret_cast<const uint16_t*>(res.pinned[0]);
            // `done` is a byte offset into the F16 device output; destination
            // is F32 (2x element size), so element offset is done/2.
            float* dst = out.merged_rows.data() + (done / 2);
            const size_t n = chunk / 2;
            for (size_t i = 0; i < n; ++i) dst[i] = host_half_to_float(src[i]);
        }
        done += chunk;
    }

    out.grid_h = gy / 2;
    out.grid_w = gx / 2;
    out.peak_device_bytes = res.scratch.peak;
    out.cuda_ms = now_ms() - t_start;
    if (verbose) {
        std::fprintf(stderr,
                     "[m5_vision.cu] done: np=%d merged=%d peak=%.2f MiB cuda=%.1f ms\n",
                     np, n_merged, double(res.scratch.peak) / (1024.0 * 1024.0),
                     out.cuda_ms);
    }
    return true;
}

}  // namespace detail

void m5_vision_cuda_warmup() {
    // Force CUDA context + module load so cudaMemGetInfo baselines are stable.
    int* dummy = nullptr;
    if (cudaMalloc(&dummy, 64) == cudaSuccess) {
        detail::warmup_kernel<<<1, 1>>>(dummy);
        cudaDeviceSynchronize();
        cudaFree(dummy);
    }
    cudaGetLastError();
}

}  // namespace m5
