// M5 target KV modes for the 8 DSA NoPE MQA layers: K8V4 + Hadamard (FWHT-256)
// rotation of K/V/Q/attn-out, plus Q8_0 indexer cache (136 B/token/layer).
//   target KV row (416 B): K scales fp16[8] (16 B) + K int8[256] (256 B)
//                          + V scales fp16[8] (16 B) + V nibbles[128] (128 B)
//   indexer row  (136 B): scales fp16[4] (8 B) + int8[128] (128 B)
// Rotation is the orthonormal 256-point Walsh-Hadamard transform (1/16 scale);
// q_rot . k_rot = q . k, and applying FWHT once more to the attention output
// restores the unrotated V-weighted sum because H = H^T = H^{-1}.
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>

namespace m5 { namespace kvrot {

constexpr int kHeadDim = 256;
constexpr int kKVRow = 416;
constexpr int kIdxDim = 128;
constexpr int kIdxRow = 136;
// Maximum split count for the k8v4 sparse attention kernel. The part buffer
// is sized for kAttnSplitsMax; the active split count is chosen per call.
constexpr int kAttnSplitsMax = 32;

__device__ __forceinline__ float exp2_approx_kv(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ double warp_sum_d_kv(double v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_sum_f_kv(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ void s8x4_to_f4_kv(uint32_t w, float* v) {
    w ^= 0x80808080u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t bits = __byte_perm(w, 0x4B000000u, 0x7440u + j);
        v[j] = __uint_as_float(bits) - 8388736.0f;
    }
}

// In-place orthonormal FWHT-256 on the 8 values held by each lane of a warp
// (global vector index = lane * 8 + j).
__device__ __forceinline__ void fwht256_warp(float v[8], int lane) {
#pragma unroll
    for (int s = 1; s < 8; s <<= 1) {
#pragma unroll
        for (int base = 0; base < 8; base += 2 * s) {
#pragma unroll
            for (int j = 0; j < s; ++j) {
                const float a = v[base + j], b = v[base + j + s];
                v[base + j] = a + b;
                v[base + j + s] = a - b;
            }
        }
    }
#pragma unroll
    for (int bit = 1; bit < 32; bit <<= 1) {
        const bool hi = (lane & bit) != 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float other = __shfl_xor_sync(0xffffffffu, v[j], bit);
            v[j] = hi ? (other - v[j]) : (v[j] + other);
        }
    }
    const float inv = 1.0f / 16.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] *= inv;
}

// Quantize already-rotated K (8 values per lane) into row scales+codes.
__device__ __forceinline__ void quant_k_row(const float x[8], int lane,
                                            uint8_t* __restrict__ row) {
    float amax = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(x[j]));
#pragma unroll
    for (int m = 1; m <= 2; m <<= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
    const float scale = amax / 127.0f;
    const float inv = (amax > 0.f) ? (127.0f / amax) : 0.f;
    if ((lane & 3) == 0) {
        *reinterpret_cast<uint16_t*>(row + 2 * (lane >> 2)) =
            __half_as_ushort(__float2half_rn(scale));
    }
    int8_t* codes = reinterpret_cast<int8_t*>(row + 16 + lane * 8);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int q = __float2int_rn(x[j] * inv);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        codes[j] = int8_t(q);
    }
}

// Quantize already-rotated V (8 values per lane) into Q4 nibbles.
__device__ __forceinline__ void quant_v_row(const float x[8], int lane,
                                            uint8_t* __restrict__ row) {
    float amax = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(x[j]));
#pragma unroll
    for (int m = 1; m <= 2; m <<= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
    const float scale = amax / 7.0f;
    const float inv = (amax > 0.f) ? (7.0f / amax) : 0.f;
    if ((lane & 3) == 0) {
        *reinterpret_cast<uint16_t*>(row + 272 + 2 * (lane >> 2)) =
            __half_as_ushort(__float2half_rn(scale));
    }
    uint8_t* nib = row + 288 + lane * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int q0 = __float2int_rn(x[2 * j] * inv);
        int q1 = __float2int_rn(x[2 * j + 1] * inv);
        if (q0 > 7) q0 = 7;
        if (q0 < -8) q0 = -8;
        if (q1 > 7) q1 = 7;
        if (q1 < -8) q1 = -8;
        nib[j] = uint8_t((q0 + 8) | ((q1 + 8) << 4));
    }
}

// Append M tokens: k_b/v_b are [M][256] floats; rows written at pos0+t.
static __global__ void __launch_bounds__(64) kv_append_k8v4_kernel(
    uint8_t* __restrict__ kv, int pos0, const float* __restrict__ k_b,
    const float* __restrict__ v_b) {
    const int t = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    uint8_t* row = kv + size_t(pos0 + t) * kKVRow;
    const float* src = (warp == 0 ? k_b : v_b) + size_t(t) * kHeadDim;
    float x[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) x[j] = src[lane * 8 + j];
    fwht256_warp(x, lane);
    if (warp == 0) quant_k_row(x, lane, row);
    else quant_v_row(x, lane, row);
}

// Rotate/unrotate nvec contiguous 256-dim vectors (heads) in place.
static __global__ void __launch_bounds__(256) fwht_rows_kernel(float* __restrict__ q, int nvec) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int v = blockIdx.x * 8 + warp;
    if (v >= nvec) return;
    float* p = q + size_t(v) * 256 + lane * 8;
    float x[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) x[j] = p[j];
    fwht256_warp(x, lane);
#pragma unroll
    for (int j = 0; j < 8; ++j) p[j] = x[j];
}
inline void fwht_rows(float* q, int nvec, cudaStream_t stream = 0) {
    if (nvec <= 0) return;
    const int blocks = (nvec + 7) / 8;
    fwht_rows_kernel<<<blocks, 256, 0, stream>>>(q, nvec);
}

// LayerNorm (exact float/double reduction order matching layernorm_kernel) +
// Q8_0 quantization into kIdxRow bytes per row.
static __global__ void __launch_bounds__(128) layernorm_q8_kernel(
    const float* __restrict__ x_b, const float* __restrict__ w,
    const float* __restrict__ b, int M, int N, float eps, uint8_t* __restrict__ out,
    int out_stride, int x_stride) {
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;  // 0..127
    __shared__ float sx[128];
    __shared__ double sw[4];
    __shared__ double sw2[4];
    const float* x = x_b + size_t(t) * x_stride;
    double sum = double(x[tid]);
    double ws = warp_sum_d_kv(sum);
    if ((tid & 31) == 0) sw[tid >> 5] = ws;
    __syncthreads();
    const double total = sw[0] + sw[1] + sw[2] + sw[3];
    const double mean = total / double(N);
    const double d = double(x[tid]) - mean;
    double var = warp_sum_d_kv(d * d);
    if ((tid & 31) == 0) sw2[tid >> 5] = var;
    __syncthreads();
    const double vtot = sw2[0] + sw2[1] + sw2[2] + sw2[3];
    const float inv = 1.0f / sqrtf(float(vtot / double(N)) + eps);
    const float meanf = float(mean);
    sx[tid] = (x[tid] - meanf) * inv * w[tid] + b[tid];
    __syncthreads();
    if (tid < 32) {
        const int d0 = tid * 4;
        float v4[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v4[j] = sx[d0 + j];
        float amax = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(v4[j]));
#pragma unroll
        for (int m = 1; m < 8; m <<= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
        const float scale = amax / 127.0f;
        const float sinv = (amax > 0.f) ? (127.0f / amax) : 0.f;
        uint8_t* row = out + size_t(t) * out_stride;
        if ((tid & 7) == 0) {
            *reinterpret_cast<uint16_t*>(row + 2 * (tid >> 3)) =
                __half_as_ushort(__float2half_rn(scale));
        }
        int8_t* codes = reinterpret_cast<int8_t*>(row + 8 + d0);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int q = __float2int_rn(v4[j] * sinv);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            codes[j] = int8_t(q);
        }
    }
}

// Indexer scoring over a Q8_0 indexer cache. Same accumulation order as the
// fp32 fast kernel except the per-lane dot is scaled by the block scale.
template <int M>
static __global__ void __launch_bounds__(256) idx_score_q8_batch_kernel(
    const uint8_t* __restrict__ idx_cache, const float* __restrict__ qi,
    const float* __restrict__ iw, float* __restrict__ scores, int n, int stride_n) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int wg = blockIdx.x * 8 + warp;
    const int wstride = gridDim.x * 8;
    float4 qv[M][4];
#pragma unroll
    for (int t = 0; t < M; ++t)
#pragma unroll
        for (int h = 0; h < 4; ++h)
            qv[t][h] = *reinterpret_cast<const float4*>(
                qi + (int64_t(t) * 4 + h) * kIdxDim + lane * 4);
    float iwv[M][4];
#pragma unroll
    for (int t = 0; t < M; ++t)
#pragma unroll
        for (int h = 0; h < 4; ++h) iwv[t][h] = iw[t * 4 + h];
    const int blk = lane >> 3;
    // Row layout: 4 fp16 block scales [8 B] then 128 contiguous int8 codes.
    // Lane l owns codes l*4..l*4+3 (block blk = l>>3 supplies its scale).
    const int off = lane * 4;
    for (int j = wg; j < n; j += wstride) {
        const uint8_t* row = idx_cache + size_t(j) * kIdxRow;
        const float kscale = __half2float(*reinterpret_cast<const __half*>(row + 2 * blk));
        const uint32_t code = *reinterpret_cast<const uint32_t*>(row + 8 + off);
        float kv4[4];
        s8x4_to_f4_kv(code, kv4);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            float s[4];
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                float a = 0.f;
                a = fmaf(qv[t][h].x, kv4[0], a);
                a = fmaf(qv[t][h].y, kv4[1], a);
                a = fmaf(qv[t][h].z, kv4[2], a);
                a = fmaf(qv[t][h].w, kv4[3], a);
                s[h] = warp_sum_f_kv(a * kscale);
            }
            if (lane == 0) {
                float sc = 0.f;
#pragma unroll
                for (int h = 0; h < 4; ++h)
                    if (s[h] > 0.f) sc += iwv[t][h] * s[h];
                scores[size_t(t) * stride_n + j] = sc;
            }
        }
    }
}

inline void idx_score_q8_fast(const uint8_t* idx_cache, const float* qi, const float* iw,
                              float* scores, int n, int M, int stride_n = 0,
                              cudaStream_t stream = 0) {
    if (M <= 0 || n <= 0) return;
    if (stride_n <= 0) stride_n = n;
    int blocks = (n + 7) / 8;
    if (blocks > 2048) blocks = 2048;
    if (M <= 4) {
        if (M == 1) idx_score_q8_batch_kernel<1><<<blocks, 256, 0, stream>>>(idx_cache, qi, iw, scores, n, stride_n);
        else if (M == 2) idx_score_q8_batch_kernel<2><<<blocks, 256, 0, stream>>>(idx_cache, qi, iw, scores, n, stride_n);
        else if (M == 3) idx_score_q8_batch_kernel<3><<<blocks, 256, 0, stream>>>(idx_cache, qi, iw, scores, n, stride_n);
        else idx_score_q8_batch_kernel<4><<<blocks, 256, 0, stream>>>(idx_cache, qi, iw, scores, n, stride_n);
        return;
    }
    if (M <= 8) {
        // Rows 5..8 are processed as two M=4 launches (buffers are padded to
        // the batch size), matching fast::attn::idx_score_batch_fast.
        idx_score_q8_batch_kernel<4><<<blocks, 256, 0, stream>>>(idx_cache, qi, iw,
                                                                 scores, n, stride_n);
        idx_score_q8_batch_kernel<4><<<blocks, 256, 0, stream>>>(
            idx_cache, qi + int64_t(4) * 4 * kIdxDim, iw + 4 * 4,
            scores + size_t(4) * size_t(stride_n), n, stride_n);
        return;
    }
    throw std::runtime_error("idx_score_q8_fast: M>8");
}

// Choose the sparse attention split count for the k8v4 kernel. More splits
// increase the number of resident warps (the old S=8 launch was only 128
// one-warp blocks on 48 SMs) and shorten each warp's serial online-softmax
// loop. Override with M5_KVROT_SPLITS for tuning.
inline int attn_splits_k8v4(int nsel) {
    static const int env_s = []() {
        const char* e = std::getenv("M5_KVROT_SPLITS");
        int v = e ? std::atoi(e) : 0;
        if (v < 1) v = 0;
        if (v > kAttnSplitsMax) v = kAttnSplitsMax;
        return v;
    }();
    if (env_s > 0) return env_s;
    if (nsel >= 1024) return 32;
    if (nsel >= 256) return 16;
    return 8;
}

// Attention over K8V4 KV rows (q already FWHT-rotated; output stays rotated).
// Vectorized per-key loop: 64-bit coalesced K code load, byte-perm int8->f32
// dequant, byte-perm nibble->f32 dequant, log2-domain softmax with exp2.
// Output m is stored in natural-log units (m * ln 2) so the existing
// attn_combine_kernel consumes it unchanged.
static __global__ void __launch_bounds__(32) attn_split_k8v4_kernel(
    const uint8_t* __restrict__ kv, const int32_t* __restrict__ sel, int nsel,
    const float* __restrict__ q, float* __restrict__ part, int S) {
    const int h = blockIdx.x / S;
    const int s = blockIdx.x % S;
    const int lane = threadIdx.x;
    const int chunk = (nsel + S - 1) / S;
    const int j0 = s * chunk;
    const int j1 = min(nsel, j0 + chunk);
    const int d0 = lane * 8;
    constexpr float kLog2e = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;
    constexpr float kQScale = (1.0f / 16.0f) * kLog2e;
    constexpr float kNibBias = 8388616.0f;  // 2^23 + 8
    float qv[8];
    const float* qh = q + h * kHeadDim;
#pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = qh[d0 + i] * kQScale;
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.f;
    float m = -1e30f;
    float l = 0.f;
    const int blk = lane >> 2;
    for (int jj = j0; jj < j1; ++jj) {
        const int key = sel ? sel[jj] : jj;
        const uint8_t* row = kv + size_t(key) * kKVRow;
        const float kscale = __half2float(*reinterpret_cast<const __half*>(row + 2 * blk));
        const uint2 c = *reinterpret_cast<const uint2*>(row + 16 + lane * 8);
        float k0[4], k1[4];
        s8x4_to_f4_kv(c.x, k0);
        s8x4_to_f4_kv(c.y, k1);
        float dot = qv[0] * k0[0] + qv[1] * k0[1] + qv[2] * k0[2] + qv[3] * k0[3] +
                    qv[4] * k1[0] + qv[5] * k1[1] + qv[6] * k1[2] + qv[7] * k1[3];
        dot = warp_sum_f_kv(dot * kscale);
        const float score = dot;  // log2-domain logit (already includes 1/16*log2e)
        const float new_m = fmaxf(m, score);
        const float corr = exp2_approx_kv(m - new_m);
        const float w = exp2_approx_kv(score - new_m);
        l = l * corr + w;
        m = new_m;
        const float vscale =
            __half2float(*reinterpret_cast<const __half*>(row + 272 + 2 * blk));
        const uint32_t nw = *reinterpret_cast<const uint32_t*>(row + 288 + lane * 4);
        const uint32_t lo = nw & 0x0F0F0F0Fu;
        const uint32_t hi = (nw >> 4) & 0x0F0F0F0Fu;
        const float ws = w * vscale;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t b0 = __byte_perm(lo, 0x4B000000u, 0x7440u + j);
            const uint32_t b1 = __byte_perm(hi, 0x4B000000u, 0x7440u + j);
            const float v0 = __uint_as_float(b0) - kNibBias;
            const float v1 = __uint_as_float(b1) - kNibBias;
            acc[2 * j] = acc[2 * j] * corr + ws * v0;
            acc[2 * j + 1] = acc[2 * j + 1] * corr + ws * v1;
        }
    }
    float* pout = part + (size_t(h) * S + s) * (kHeadDim + 2);
#pragma unroll
    for (int i = 0; i < 8; ++i) pout[d0 + i] = acc[i];
    if (lane == 0) {
        pout[kHeadDim] = m * kLn2;
        pout[kHeadDim + 1] = l;
    }
}

// Reverse conversion: expand K8V4 rotated KV rows + Q8 indexer rows into the
// prefill module's fp16 KV [layer][src_stride/2][512] and fp32 indexer
// [layer][...][128] device state (inverse FWHT restores the unrotated basis,
// which is orthogonal so attention products are preserved).
static __global__ void __launch_bounds__(64) state_expand_k8v4_kernel(
    const uint8_t* __restrict__ src_kv, const uint8_t* __restrict__ src_idx,
    __half* __restrict__ dst_kv, float* __restrict__ dst_idx, int pos,
    size_t src_kv_layer_stride, size_t src_idx_layer_stride,
    size_t dst_kv_layer_stride, size_t dst_idx_layer_stride) {
    const int t = blockIdx.x;
    const int ai = blockIdx.y;
    if (t >= pos) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint8_t* srow = src_kv + size_t(ai) * src_kv_layer_stride + size_t(t) * kKVRow;
    __half* dk = dst_kv + size_t(ai) * dst_kv_layer_stride + size_t(t) * 512;
    if (warp == 0) {
        const int blk = lane >> 2;
        const float kscale = __half2float(*reinterpret_cast<const __half*>(srow + 2 * blk));
        const uint2 c = *reinterpret_cast<const uint2*>(srow + 16 + lane * 8);
        float k0[4], k1[4];
        s8x4_to_f4_kv(c.x, k0);
        s8x4_to_f4_kv(c.y, k1);
        float x[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) { x[i] = k0[i] * kscale; x[i + 4] = k1[i] * kscale; }
        fwht256_warp(x, lane);
#pragma unroll
        for (int i = 0; i < 8; ++i) dk[lane * 8 + i] = __float2half_rn(x[i]);
        if (!src_idx) return;
        const uint8_t* irow =
            src_idx + size_t(ai) * src_idx_layer_stride + size_t(t) * kIdxRow;
        const float iscale =
            __half2float(*reinterpret_cast<const __half*>(irow + 2 * (lane >> 3)));
        const uint32_t code = *reinterpret_cast<const uint32_t*>(irow + 8 + lane * 4);
        float f4[4];
        s8x4_to_f4_kv(code, f4);
        float* di = dst_idx + size_t(ai) * dst_idx_layer_stride + size_t(t) * 128;
#pragma unroll
        for (int j = 0; j < 4; ++j) di[lane * 4 + j] = f4[j] * iscale;
    } else {
        const int blk = lane >> 2;
        const float vscale =
            __half2float(*reinterpret_cast<const __half*>(srow + 272 + 2 * blk));
        const uint32_t nw = *reinterpret_cast<const uint32_t*>(srow + 288 + lane * 4);
        const uint32_t lo = nw & 0x0F0F0F0Fu;
        const uint32_t hi = (nw >> 4) & 0x0F0F0F0Fu;
        float x[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t b0 = __byte_perm(lo, 0x4B000000u, 0x7440u + j);
            const uint32_t b1 = __byte_perm(hi, 0x4B000000u, 0x7440u + j);
            x[2 * j] = (__uint_as_float(b0) - 8388616.0f) * vscale;
            x[2 * j + 1] = (__uint_as_float(b1) - 8388616.0f) * vscale;
        }
        fwht256_warp(x, lane);
#pragma unroll
        for (int i = 0; i < 8; ++i) dk[256 + lane * 8 + i] = __float2half_rn(x[i]);
    }
}

// Convert prefill-module state (fp16 KV [L][ctx][512], fp32 idx [L][ctx][128])
// into K8V4 rotated KV and Q8 indexer rows. src pointers may be host-pinned
// (UVA) or device memory; only token positions [0, pos) are converted.
static __global__ void __launch_bounds__(64) state_convert_k8v4_kernel(
    const __half* __restrict__ src_kv, const float* __restrict__ src_idx,
    uint8_t* __restrict__ dst_kv, uint8_t* __restrict__ dst_idx, int pos,
    size_t src_kv_layer_stride, size_t dst_kv_layer_stride, size_t src_idx_layer_stride,
    size_t dst_idx_layer_stride) {
    const int t = blockIdx.x;
    const int ai = blockIdx.y;
    if (t >= pos) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const __half* sk = src_kv + size_t(ai) * src_kv_layer_stride + size_t(t) * 512;
    uint8_t* drow = dst_kv + size_t(ai) * dst_kv_layer_stride + size_t(t) * kKVRow;
    if (warp == 0) {
        float x[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) x[j] = __half2float(sk[lane * 8 + j]);
        fwht256_warp(x, lane);
        quant_k_row(x, lane, drow);
        // Q8 indexer row.
        if (!src_idx) return;
        const float* si =
            src_idx + size_t(ai) * src_idx_layer_stride + size_t(t) * kIdxDim;
        const int d0 = lane * 4;
        float v4[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v4[j] = si[d0 + j];
        float amax = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(v4[j]));
#pragma unroll
        for (int m = 1; m < 8; m <<= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
        const float scale = amax / 127.0f;
        const float sinv = (amax > 0.f) ? (127.0f / amax) : 0.f;
        uint8_t* irow = dst_idx + size_t(ai) * dst_idx_layer_stride + size_t(t) * kIdxRow;
        if ((lane & 7) == 0) {
            *reinterpret_cast<uint16_t*>(irow + 2 * (lane >> 3)) =
                __half_as_ushort(__float2half_rn(scale));
        }
        int8_t* codes = reinterpret_cast<int8_t*>(irow + 8 + d0);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int q = __float2int_rn(v4[j] * sinv);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            codes[j] = int8_t(q);
        }
    } else {
        float x[8];
        const __half* sv = sk + kHeadDim;
#pragma unroll
        for (int j = 0; j < 8; ++j) x[j] = __half2float(sv[lane * 8 + j]);
        fwht256_warp(x, lane);
        quant_v_row(x, lane, drow);
    }
}

} }  // namespace m5::kvrot
