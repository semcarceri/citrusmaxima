// Muse Glimmer 1.5 30B GSQ-RCO dynamic vision encoder (Q8_0 mmproj).
//
// Clean-room implementation of the 50-layer ViT (hidden 1536, ffn 8960,
// 16 heads x 96) + 2x2 spatial merge + 3-layer adapter (6144->4096->4096->6656)
// with:
//   * host-only mmap GGUF validation (24 KVs, 810 tensors) -> 0 MiB VRAM,
//   * bounded transient GPU workspace (<= 96 MiB at 896x896) released before
//     return, or a caller-supplied external device scratch buffer,
//   * Q8_0 weight slabs streamed through one small device staging buffer,
//   * mma.m16n8k16.f32.f16.f16.f32 GEMM kernels + warp-level online-softmax
//     attention, exact LayerNorm + exact erf GELU, zero ptxas spills,
//   * host RAM SHA-256 LRU embedding cache (encoded rows, 6656 F32).

#include "mg/mg_vision.h"

#include "vision/image_io.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <set>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace mg {
namespace vision {

// ===========================================================================
// Device helpers and kernels
// ===========================================================================
#if defined(__CUDACC__)
namespace {

__device__ __forceinline__ float gelu_erf(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

__device__ __forceinline__ int dp4a_s8(unsigned a, unsigned b, int c) {
    return __dp4a(int(a), int(b), c);
}

// Reference-matching Q8_1 activation quantization for a 32-element block
// (scale d = 1 / (127 / amax) in F32, roundf half-away-from-zero), identical
// to the quantize contract used by llama.cpp's MMQ path for Q8_0 weights.
__device__ __forceinline__ void q8_block_from_lane(float v, float amax, int lane,
                                                   int8_t* dst, float* scale_dst) {
    const float d_inv = amax == 0.0f ? 0.0f : 127.0f / amax;
    const float qf = roundf(v * d_inv);
    int qi = int(qf);
    if (qi > 127) qi = 127;
    if (qi < -127) qi = -127;
    dst[lane] = int8_t(qi);
    if (lane == 0) *scale_dst = amax == 0.0f ? 0.0f : 1.0f / d_inv;
}

__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __constant__ float c_rope_inv_freq[24] = {
    1.0f,          0.681292069f,  0.464158883f,  0.316227766f,
    0.215443469f,  0.146779927f,  0.1f,          0.0681292069f,
    0.0464158883f, 0.0316227766f, 0.0215443469f, 0.0146779927f,
    0.01f,         0.00681292069f, 0.00464158883f, 0.00316227766f,
    0.00215443469f, 0.00146779927f, 0.001f,       0.000681292069f,
    0.000464158883f, 0.000316227766f, 0.000215443469f, 0.000146779927f,
};

// ---------------------------------------------------------------------------
// 1. Patch embedding + learned position embedding + sp_perm scatter.
//    Each block: 16 raster tokens x 128 output channels (one channel/thread).
//    588-dim patch vector order matches the GGUF conv2d kernel layout
//    (kw fastest, then kh, then channel).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) patch_embed_pos_kernel(
    const float* __restrict__ patches,   // [chunk_tokens, 588] normalized
    const float* __restrict__ weight,    // [1536, 588] = w + w.1
    const float* __restrict__ pos_table, // [32*32, 1536] F32
    const int* __restrict__ tok_dst,     // raster token -> ViT seq index
    float* __restrict__ x_out,           // [N, 1536] F32 (ViT order)
    int chunk_start, int chunk_tokens, int grid_w, int grid_h, int n_tokens) {
    __shared__ float sPatch[16][588];
    const int tid = threadIdx.x;
    const int tok_local0 = int(blockIdx.x) * 16;
    const int o = int(blockIdx.y) * 128 + tid;
    const int k_tokens = min(16, chunk_tokens - tok_local0);
    if (k_tokens <= 0) return;
    // Cooperative load of up to 16 patches into shared memory.
    const int total = k_tokens * 588;
    for (int idx = tid; idx < total; idx += 128) {
        const int t = idx / 588;
        const int k = idx - t * 588;
        sPatch[t][k] = patches[size_t(tok_local0 + t) * 588 + k];
    }
    __syncthreads();
    float acc[16];
#pragma unroll
    for (int t = 0; t < 16; ++t) acc[t] = 0.0f;
    const float* wrow = weight + size_t(o) * 588;
    for (int k = 0; k < 588; ++k) {
        const float w = wrow[k];
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            if (t < k_tokens) acc[t] += w * sPatch[t][k];
        }
    }
    // Bilinear position embedding add + scatter into ViT sequence order.
    const double sx = double(kPosSide) / double(grid_w);
    const double sy = double(kPosSide) / double(grid_h);
    for (int t = 0; t < k_tokens; ++t) {
        const int r = chunk_start + tok_local0 + t;
        if (r >= n_tokens) continue;
        const int py = r / grid_w;
        const int px = r - py * grid_w;
        const double fx = (double(px) + 0.5) * sx - 0.5;
        const double fy = (double(py) + 0.5) * sy - 0.5;
        const int x0 = int(floor(fx));
        const int y0 = int(floor(fy));
        const double wx = fx - double(x0);
        const double wy = fy - double(y0);
        int xa = x0, xb = x0 + 1, ya = y0, yb = y0 + 1;
        if (xa < 0) xa = 0;
        if (xa >= kPosSide) xa = kPosSide - 1;
        if (xb < 0) xb = 0;
        if (xb >= kPosSide) xb = kPosSide - 1;
        if (ya < 0) ya = 0;
        if (ya >= kPosSide) ya = kPosSide - 1;
        if (yb < 0) yb = 0;
        if (yb >= kPosSide) yb = kPosSide - 1;
        const float w00 = float((1.0 - wx) * (1.0 - wy));
        const float w10 = float(wx * (1.0 - wy));
        const float w01 = float((1.0 - wx) * wy);
        const float w11 = float(wx * wy);
        const float p00 = pos_table[(size_t(xa) + kPosSide * size_t(ya)) * kHidden + o];
        const float p10 = pos_table[(size_t(xb) + kPosSide * size_t(ya)) * kHidden + o];
        const float p01 = pos_table[(size_t(xa) + kPosSide * size_t(yb)) * kHidden + o];
        const float p11 = pos_table[(size_t(xb) + kPosSide * size_t(yb)) * kHidden + o];
        const float v = acc[t] + (w00 * p00 + w10 * p10 + w01 * p01 + w11 * p11);
        const int dst = tok_dst[r];
        x_out[size_t(dst) * kHidden + o] = v;
    }
}

// ---------------------------------------------------------------------------
// 2. LayerNorm (weight+bias, eps): two-pass mean/variance in F32.
//    One block (256 threads) per token; K = 1536 (6 elems/thread).
//    * inplace: writes F32 back to x (pre_ln / post_ln).
//    * to_q8:   writes reference-semantics Q8_1 activations (int8 + F32 block
//               scales) for the Q8_0xQ8 int8-dot GEMM path.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float block_sum_8warps(float v, int tid, float* smem) {
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float t = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) t += smem[i];
    __syncthreads();
    return t;
}

__global__ void __launch_bounds__(256) layernorm_f32_inplace_kernel(
    float* __restrict__ x, const float* __restrict__ w,
    const float* __restrict__ b, int n_tokens, float eps) {
    __shared__ float sred[8];
    const int tok = int(blockIdx.x);
    if (tok >= n_tokens) return;
    const int tid = threadIdx.x;
    float* xr = x + size_t(tok) * kHidden;
    float xv[6];
#pragma unroll
    for (int j = 0; j < 6; ++j) xv[j] = xr[tid + j * 256];
    float s = 0.0f;
#pragma unroll
    for (int j = 0; j < 6; ++j) s += xv[j];
    const float mean = block_sum_8warps(s, tid, sred) / float(kHidden);
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 6; ++j) {
        const float d = xv[j] - mean;
        ss += d * d;
    }
    const float var = block_sum_8warps(ss, tid, sred) / float(kHidden);
    const float inv = rsqrtf(var + eps);
#pragma unroll
    for (int j = 0; j < 6; ++j) {
        const int i = tid + j * 256;
        xr[i] = (xv[j] - mean) * inv * w[i] + b[i];
    }
}

__global__ void __launch_bounds__(256) layernorm_f32_to_q8_kernel(
    const float* __restrict__ x, const float* __restrict__ w,
    const float* __restrict__ b, int8_t* __restrict__ q,
    float* __restrict__ scales, int n_tokens, float eps) {
    __shared__ float sred[8];
    __shared__ float sval[kHidden];
    const int tok = int(blockIdx.x);
    if (tok >= n_tokens) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* xr = x + size_t(tok) * kHidden;
    float xv[6];
#pragma unroll
    for (int j = 0; j < 6; ++j) xv[j] = xr[tid + j * 256];
    float s = 0.0f;
#pragma unroll
    for (int j = 0; j < 6; ++j) s += xv[j];
    const float mean = block_sum_8warps(s, tid, sred) / float(kHidden);
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 6; ++j) {
        const float d = xv[j] - mean;
        ss += d * d;
    }
    const float var = block_sum_8warps(ss, tid, sred) / float(kHidden);
    const float inv = rsqrtf(var + eps);
#pragma unroll
    for (int j = 0; j < 6; ++j) {
        const int i = tid + j * 256;
        sval[i] = (xv[j] - mean) * inv * w[i] + b[i];
    }
    __syncthreads();
    // 48 blocks of 32 values; 8 warps x 6 blocks each.
    int8_t* qrow = q + size_t(tok) * kHidden;
    float* srow = scales + size_t(tok) * (kHidden / 32);
#pragma unroll
    for (int bi = 0; bi < 6; ++bi) {
        const int blk = warp + bi * 8;
        const int col = blk * 32 + lane;
        const float v = sval[col];
        const float amax = warp_max_f32(fabsf(v));
        q8_block_from_lane(v, amax, lane, qrow + blk * 32, srow + blk);
    }
}

// ---------------------------------------------------------------------------
// 3. 2D "ij" RoPE on Q and K (in place), 16 heads x 96 dims.
//    Dims [0,48) rotate with pos_w, dims [48,96) with pos_h, adjacent pairs.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) rope2d_kernel(
    __half* __restrict__ q, __half* __restrict__ k,
    const int* __restrict__ pos_w, const int* __restrict__ pos_h, int n_tokens) {
    const int tok = int(blockIdx.x);
    if (tok >= n_tokens) return;
    const bool is_k = blockIdx.y != 0;
    __half* base = (is_k ? k : q) + size_t(tok) * kHidden;
    const int pw = pos_w[tok];
    const int ph = pos_h[tok];
    for (int p = threadIdx.x; p < kHeads * 48; p += 256) {
        const int h = p / 48;
        const int jj = p - h * 48;
        const int j = (jj < 24) ? jj : (jj - 24);
        const int pos = (jj < 24) ? pw : ph;
        const int off = (jj < 24) ? (2 * jj) : (48 + 2 * j);
        const float ang = float(pos) * c_rope_inv_freq[j];
        const float c = cosf(ang);
        const float s = sinf(ang);
        __half* e = base + h * kHeadDim + off;
        const float x0 = __half2float(e[0]);
        const float x1 = __half2float(e[1]);
        e[0] = __float2half_rn(x0 * c - x1 * s);
        e[1] = __float2half_rn(x0 * s + x1 * c);
    }
}

// ---------------------------------------------------------------------------
// 4. Warp-level FlashAttention (non-causal, window or full).
//    Block: 32 query tokens x 256 threads (8 warps x 4 queries).
//    Each query is owned by 8 consecutive lanes; each lane keeps 12 output
//    dims (8 * 12 = 96) and 8 key scores per 64-key tile.
// ---------------------------------------------------------------------------
template <bool WINDOW>
__global__ void __launch_bounds__(256) attention_kernel(
    const __half* q, const __half* __restrict__ k,
    const __half* __restrict__ v, __half* out,
    const int* __restrict__ win_start, const int* __restrict__ win_end,
    int n_tokens) {
    // q and out may alias: each block loads its 32x96 query tile into shared
    // memory before writing its own (token, head) output slice in place.
    __shared__ float sQ[32][96];
    __shared__ __align__(16) __half sK[64][96];
    __shared__ __align__(16) __half sV[64][96];
    __shared__ float sP[32][64];
    __shared__ int sMinWs;
    __shared__ int sMaxWe;

    const int head = int(blockIdx.y);
    const int q_base = int(blockIdx.x) * 32;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    // Load Q tile into shared memory.
    for (int idx = tid; idx < 32 * 96; idx += 256) {
        const int row = idx / 96;
        const int d = idx - row * 96;
        const int tok = q_base + row;
        sQ[row][d] = (tok < n_tokens)
                         ? __half2float(q[size_t(tok) * kHidden + head * 96 + d])
                         : 0.0f;
    }
    if (tid == 0) {
        sMinWs = n_tokens;
        sMaxWe = 0;
    }
    __syncthreads();
    if (tid < 32) {
        const int tok = q_base + tid;
        if (tok < n_tokens) {
            const int ws = WINDOW ? win_start[tok] : 0;
            const int we = WINDOW ? win_end[tok] : n_tokens;
            atomicMin(&sMinWs, ws);
            atomicMax(&sMaxWe, we);
        }
    }
    __syncthreads();
    const int k_begin = (sMinWs / 64) * 64;
    int k_end = ((sMaxWe + 63) / 64) * 64;
    if (k_end < k_begin) k_end = k_begin;

    const int q_local = warp * 4 + (lane >> 3);
    const int lq = lane & 7;
    const int q_tok = q_base + q_local;
    const int q_ws = (WINDOW && q_tok < n_tokens) ? win_start[q_tok] : 0;
    const int q_we = (WINDOW && q_tok < n_tokens) ? win_end[q_tok] : n_tokens;

    float m = -INFINITY;
    float l = 0.0f;
    float acc[12];
#pragma unroll
    for (int i = 0; i < 12; ++i) acc[i] = 0.0f;

    for (int k0 = k_begin; k0 < k_end; k0 += 64) {
        // Cooperative K/V tile load (64 x 96 half = 64 x 12 uint4).
        for (int chunk = tid; chunk < 64 * 12; chunk += 256) {
            const int row = chunk / 12;
            const int c8 = chunk - row * 12;
            const int ktok = k0 + row;
            uint4 kv = make_uint4(0u, 0u, 0u, 0u);
            uint4 vv = make_uint4(0u, 0u, 0u, 0u);
            if (ktok < n_tokens) {
                const size_t base = size_t(ktok) * kHidden + head * 96;
                kv = *reinterpret_cast<const uint4*>(k + base + c8 * 8);
                vv = *reinterpret_cast<const uint4*>(v + base + c8 * 8);
            }
            *reinterpret_cast<uint4*>(&sK[row][c8 * 8]) = kv;
            *reinterpret_cast<uint4*>(&sV[row][c8 * 8]) = vv;
        }
        __syncthreads();

        // Each lane of a query group scores 8 of the 64 keys.
        const int krow0 = lq * 8;
        float sc[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) sc[j] = 0.0f;
        for (int d = 0; d < 96; ++d) {
            const float qv = sQ[q_local][d];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                sc[j] += qv * __half2float(sK[krow0 + j][d]);
            }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int key = k0 + krow0 + j;
            const bool ok = (q_tok < n_tokens) && (key >= q_ws) && (key < q_we) &&
                            (key < n_tokens);
            sc[j] = ok ? sc[j] * 0.10206207261596575f : -INFINITY;
        }
        float lmax = -INFINITY;
#pragma unroll
        for (int j = 0; j < 8; ++j) lmax = fmaxf(lmax, sc[j]);
        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 1));
        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 2));
        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 4));
        const float new_m = fmaxf(m, lmax);
        float alpha = 0.0f;
        if (m != -INFINITY && new_m != -INFINITY) alpha = expf(m - new_m);
#pragma unroll
        for (int i = 0; i < 12; ++i) acc[i] *= alpha;
        l *= alpha;
        if (new_m != -INFINITY) {
            float lsum = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float p = (sc[j] == -INFINITY) ? 0.0f : expf(sc[j] - new_m);
                sP[q_local][krow0 + j] = p;
                lsum += p;
            }
            l += lsum;
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) sP[q_local][krow0 + j] = 0.0f;
        }
        __syncwarp();
        if (new_m != -INFINITY) {
            // Every lane accumulates all 64 keys for its 12 owned dims.
            const int dim0 = lq * 12;
            for (int row = 0; row < 64; ++row) {
                const float p = sP[q_local][row];
                if (p != 0.0f) {
#pragma unroll
                    for (int i = 0; i < 12; ++i) {
                        acc[i] += p * __half2float(sV[row][dim0 + i]);
                    }
                }
            }
        }
        m = new_m;
        __syncthreads();
    }

    float lt = l;
    lt += __shfl_xor_sync(0xffffffffu, lt, 1);
    lt += __shfl_xor_sync(0xffffffffu, lt, 2);
    lt += __shfl_xor_sync(0xffffffffu, lt, 4);
    if (q_tok < n_tokens) {
        const float inv = (lt > 0.0f) ? (1.0f / lt) : 0.0f;
        __half* dst = out + size_t(q_tok) * kHidden + head * 96 + lq * 12;
#pragma unroll
        for (int i = 0; i < 12; ++i) dst[i] = __float2half_rn(acc[i] * inv);
    }
}

// ---------------------------------------------------------------------------
// 5. Fused Q8_0 x Q8_1 integer-dot GEMM (reference-parity numerics).
//    A: [M, K] int8 with per-32-block F32 scales Ad [M, K/32] (Q8_1 quantized
//    like llama.cpp MMQ: d = 1/(127/amax), q = roundf(x*d_inv)).
//    Wraw: slab of output rows, each row (K/32)*34 bytes Q8_0.
//    Block: 64 tokens x 64 output rows, 256 threads; thread (ty, tx) owns
//    4 tokens x 4 output cols. K is walked one 32-block at a time: exact
//    int8 dot via __dp4a, then F32 accumulation of (dA*dW)*int_dot.
//    EPI: 0 = F32 plain (+bias), 1 = F32 residual add (+bias),
//         2 = F16 plain (+bias), 3 = GELU(erf)(+bias) then per-32-block Q8
//         quantize (int8 out + F32 scales out; N_total multiple of 64).
// ---------------------------------------------------------------------------
template <int EPI>
__global__ void __launch_bounds__(256) gemm_q8_q8_kernel(
    const int8_t* __restrict__ Aq, const float* __restrict__ Ad,
    const uint8_t* __restrict__ Wraw,
    int M, int K, int N_total, int out_row_base, int slab_rows,
    void* __restrict__ out, int out_ld, float* __restrict__ out_scales,
    const float* __restrict__ bias) {
    __shared__ __align__(16) int8_t sA[64][48];
    __shared__ __align__(16) int8_t sW[64][36];
    __shared__ float sDA[64];
    __shared__ float sDW[64];
    const int tid = int(threadIdx.x);
    const int ty = tid >> 4;  // 0..15 -> tokens 4*ty..4*ty+3
    const int tx = tid & 15;  // 0..15 -> cols 4*tx..4*tx+3
    const int m0 = int(blockIdx.x) * 64;
    const int n0_local = int(blockIdx.y) * 64;
    const int row_bytes = (K >> 5) * 34;
    const int kblocks = K >> 5;

    float acc[4][4];
#pragma unroll
    for (int t = 0; t < 4; ++t)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[t][c] = 0.0f;

    for (int kb = 0; kb < kblocks; ++kb) {
        // Load A tile: 64 rows x 32 bytes = 128 uint4.
        if (tid < 128) {
            const int row = tid >> 1;
            const int half = tid & 1;
            const int gm = m0 + row;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (gm < M) {
                v = *reinterpret_cast<const uint4*>(
                    Aq + size_t(gm) * K + kb * 32 + half * 16);
            }
            *reinterpret_cast<uint4*>(&sA[row][half * 16]) = v;
        }
        if (tid >= 192) {
            const int row = tid - 192;
            const int gm = m0 + row;
            sDA[row] = (gm < M) ? Ad[size_t(gm) * kblocks + kb] : 0.0f;
        }
        // W scales for the 64 slab rows.
        if (tid < 64) {
            const int lrow = n0_local + tid;
            float d = 0.0f;
            if (lrow < slab_rows) {
                const uint8_t* p =
                    Wraw + size_t(lrow) * row_bytes + size_t(kb) * 34;
                d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(p)));
            }
            sDW[tid] = d;
        }
        // W int8 quants: 64 rows x 32 bytes = 1024 uint16 units.
        for (int u = tid; u < 64 * 16; u += 256) {
            const int row = u >> 4;
            const int i16 = u & 15;
            const int lrow = n0_local + row;
            uint16_t val = 0;
            if (lrow < slab_rows) {
                const uint8_t* p =
                    Wraw + size_t(lrow) * row_bytes + size_t(kb) * 34 + 2;
                val = *reinterpret_cast<const uint16_t*>(p + 2 * i16);
            }
            *reinterpret_cast<uint16_t*>(&sW[row][2 * i16]) = val;
        }
        __syncthreads();

        int partial[4][4];
#pragma unroll
        for (int t = 0; t < 4; ++t)
#pragma unroll
            for (int c = 0; c < 4; ++c) partial[t][c] = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[4 * ty + 0][4 * j]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[4 * ty + 1][4 * j]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[4 * ty + 2][4 * j]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[4 * ty + 3][4 * j]);
            const uint32_t w0 = *reinterpret_cast<const uint32_t*>(&sW[4 * tx + 0][4 * j]);
            const uint32_t w1 = *reinterpret_cast<const uint32_t*>(&sW[4 * tx + 1][4 * j]);
            const uint32_t w2 = *reinterpret_cast<const uint32_t*>(&sW[4 * tx + 2][4 * j]);
            const uint32_t w3 = *reinterpret_cast<const uint32_t*>(&sW[4 * tx + 3][4 * j]);
            partial[0][0] = dp4a_s8(a0, w0, partial[0][0]);
            partial[0][1] = dp4a_s8(a0, w1, partial[0][1]);
            partial[0][2] = dp4a_s8(a0, w2, partial[0][2]);
            partial[0][3] = dp4a_s8(a0, w3, partial[0][3]);
            partial[1][0] = dp4a_s8(a1, w0, partial[1][0]);
            partial[1][1] = dp4a_s8(a1, w1, partial[1][1]);
            partial[1][2] = dp4a_s8(a1, w2, partial[1][2]);
            partial[1][3] = dp4a_s8(a1, w3, partial[1][3]);
            partial[2][0] = dp4a_s8(a2, w0, partial[2][0]);
            partial[2][1] = dp4a_s8(a2, w1, partial[2][1]);
            partial[2][2] = dp4a_s8(a2, w2, partial[2][2]);
            partial[2][3] = dp4a_s8(a2, w3, partial[2][3]);
            partial[3][0] = dp4a_s8(a3, w0, partial[3][0]);
            partial[3][1] = dp4a_s8(a3, w1, partial[3][1]);
            partial[3][2] = dp4a_s8(a3, w2, partial[3][2]);
            partial[3][3] = dp4a_s8(a3, w3, partial[3][3]);
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const float da = sDA[4 * ty + t];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float s = da * sDW[4 * tx + c];
                acc[t][c] = __fmaf_rn(s, __int2float_rn(partial[t][c]), acc[t][c]);
            }
        }
        __syncthreads();
    }

    const int col0 = out_row_base + n0_local + 4 * tx;
    float bv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (bias != nullptr) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (col0 + c < N_total) bv[c] = bias[col0 + c];
        }
    }

    if constexpr (EPI == 0 || EPI == 1) {
        float* o = reinterpret_cast<float*>(out);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int gm = m0 + 4 * ty + t;
            if (gm >= M) continue;
            float v[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) v[c] = acc[t][c] + bv[c];
            float* p = o + size_t(gm) * out_ld + col0;
            if (col0 + 3 < N_total) {
                if constexpr (EPI == 0) {
                    *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
                } else {
                    const float4 old = *reinterpret_cast<const float4*>(p);
                    *reinterpret_cast<float4*>(p) =
                        make_float4(old.x + v[0], old.y + v[1], old.z + v[2], old.w + v[3]);
                }
            } else {
                for (int c = 0; c < 4; ++c) {
                    if (col0 + c < N_total) {
                        if constexpr (EPI == 0) p[c] = v[c];
                        else p[c] += v[c];
                    }
                }
            }
        }
    } else if constexpr (EPI == 2) {
        __half* o = reinterpret_cast<__half*>(out);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int gm = m0 + 4 * ty + t;
            if (gm >= M) continue;
            float v[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) v[c] = acc[t][c] + bv[c];
            __half h[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) h[c] = __float2half_rn(v[c]);
            __half* p = o + size_t(gm) * out_ld + col0;
            if (col0 + 3 < N_total) {
                const __half2 a = __halves2half2(h[0], h[1]);
                const __half2 b = __halves2half2(h[2], h[3]);
                *reinterpret_cast<__half2*>(p) = a;
                *reinterpret_cast<__half2*>(p + 2) = b;
            } else {
                for (int c = 0; c < 4; ++c) {
                    if (col0 + c < N_total) p[c] = h[c];
                }
            }
        }
    } else {
        // EPI 3: GELU(erf) then per-32-column-block Q8 quantize.
        int8_t* oq = reinterpret_cast<int8_t*>(out);
        const int sblocks = N_total >> 5;
        float gv[4][4];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
#pragma unroll
            for (int c = 0; c < 4; ++c) gv[t][c] = gelu_erf(acc[t][c] + bv[c]);
        }
        // Lanes tx in [0,8) / [8,16) own 32-column blocks 0 / 1 of this tile.
        const bool leader = (tx & 7) == 0;
        const int blk = col0 >> 5;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            float amax = fabsf(gv[t][0]);
            amax = fmaxf(amax, fabsf(gv[t][1]));
            amax = fmaxf(amax, fabsf(gv[t][2]));
            amax = fmaxf(amax, fabsf(gv[t][3]));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            const float d_inv = amax == 0.0f ? 0.0f : 127.0f / amax;
            uint32_t packed = 0;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                int qi = int(roundf(gv[t][c] * d_inv));
                if (qi > 127) qi = 127;
                if (qi < -127) qi = -127;
                packed |= uint32_t(uint8_t(int8_t(qi))) << (8 * c);
            }
            const int gm = m0 + 4 * ty + t;
            if (gm >= M) continue;
            if (col0 + 3 < N_total) {
                *reinterpret_cast<uint32_t*>(oq + size_t(gm) * out_ld + col0) = packed;
            } else {
                for (int c = 0; c < 4; ++c) {
                    if (col0 + c < N_total) {
                        oq[size_t(gm) * out_ld + col0 + c] = int8_t((packed >> (8 * c)) & 0xff);
                    }
                }
            }
            if (leader && col0 < N_total && blk < sblocks) {
                const float d = amax == 0.0f ? 0.0f : 1.0f / d_inv;
                out_scales[size_t(gm) * sblocks + blk] = d;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Post-LayerNorm x_f32 (ViT order) -> interleaved 2x2 merged [nm, 6144] F32.
//    merge_src[g*4 + r] = ViT-sequence index of merge-order token r.
//    Output coordinate: 4*h + r (matches the GGML merge graph layout).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) merge_f32_kernel(
    const float* __restrict__ x_f32, const int* __restrict__ merge_src,
    float* __restrict__ out, int n_merged) {
    const long total = long(n_merged) * kHidden;
    const long idx = long(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;
    const int g = int(idx / kHidden);
    const int h = int(idx - long(g) * kHidden);
    const float v0 = x_f32[size_t(merge_src[g * 4 + 0]) * kHidden + h];
    const float v1 = x_f32[size_t(merge_src[g * 4 + 1]) * kHidden + h];
    const float v2 = x_f32[size_t(merge_src[g * 4 + 2]) * kHidden + h];
    const float v3 = x_f32[size_t(merge_src[g * 4 + 3]) * kHidden + h];
    *reinterpret_cast<float4*>(out + size_t(g) * kMergedDim + 4 * h) =
        make_float4(v0, v1, v2, v3);
}

// ---------------------------------------------------------------------------
// 7. Weightless RMSNorm (perception_emb_norm, eps=1e-5) on [nm, 6656] F32.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) rmsnorm_f32_inplace_kernel(
    float* __restrict__ x, int n_tokens, float eps) {
    __shared__ float ssum[8];
    const int tok = int(blockIdx.x);
    if (tok >= n_tokens) return;
    float* xr = x + size_t(tok) * kProjection;
    const int tid = threadIdx.x;
    float sq = 0.0f;
    for (int i = tid; i < kProjection; i += 256) {
        const float v = xr[i];
        sq += v * v;
    }
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, off);
    if (lane == 0) ssum[warp] = sq;
    __syncthreads();
    float ts = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ts += ssum[i];
    const float inv = rsqrtf(ts / float(kProjection) + eps);
    for (int i = tid; i < kProjection; i += 256) xr[i] *= inv;
}

// ---------------------------------------------------------------------------
// 8. Standalone activation quantizers (F32 / F16 -> Q8_1 int8 + F32 scales).
//    One warp per 32-element block; block count = ceil(rows*(cols/32) / 8).
// ---------------------------------------------------------------------------
template <typename T>
__device__ __forceinline__ float load_act(const T* p);

template <>
__device__ __forceinline__ float load_act<float>(const float* p) {
    return *p;
}
template <>
__device__ __forceinline__ float load_act<__half>(const __half* p) {
    return __half2float(*p);
}

template <typename T>
__device__ __forceinline__ void quantize_to_q8_impl(const T* x, int8_t* q,
                                                    float* scales,
                                                    long total_blocks, int cols) {
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const long g = long(blockIdx.x) * 8 + long(warp);
    if (g >= total_blocks) return;
    const int kblocks = cols >> 5;
    const long row = g / long(kblocks);
    const int bcol = int(g - row * long(kblocks));
    const long blk_idx = row * long(cols) + long(bcol) * 32;
    const long idx = blk_idx + long(lane);
    const float v = load_act<T>(x + idx);
    const float amax = warp_max_f32(fabsf(v));
    q8_block_from_lane(v, amax, lane, q + blk_idx, scales + g);
}

__global__ void __launch_bounds__(256) quantize_f32_to_q8_kernel(
    const float* __restrict__ x, int8_t* __restrict__ q,
    float* __restrict__ scales, long total_blocks, int cols) {
    quantize_to_q8_impl<float>(x, q, scales, total_blocks, cols);
}

__global__ void __launch_bounds__(256) quantize_f16_to_q8_kernel(
    const __half* __restrict__ x, int8_t* __restrict__ q,
    float* __restrict__ scales, long total_blocks, int cols) {
    quantize_to_q8_impl<__half>(x, q, scales, total_blocks, cols);
}

__global__ void warmup_kernel(int* p) {
    if (p != nullptr && threadIdx.x == 0 && blockIdx.x == 0) *p = 1;
}

// ===========================================================================
// Host-side mmap GGUF reader / validator (no CUDA calls)
// ===========================================================================
enum class MatFmt : uint8_t { F32 = 0, Q8_0 = 1 };

struct MatrixView {
    const uint8_t* data = nullptr;
    int64_t rows = 0;  // output rows (ne1 for 2D matrix weights)
    int64_t cols = 0;  // input K (ne0)
    uint64_t row_bytes = 0;
    MatFmt fmt = MatFmt::F32;
};

struct LayerView {
    MatrixView q, k, v, o, up, down;
    const float *bq = nullptr, *bk = nullptr, *bv = nullptr, *bo = nullptr;
    const float *bup = nullptr, *bdown = nullptr;
    const float *ln1w = nullptr, *ln1b = nullptr;
    const float *ln2w = nullptr, *ln2b = nullptr;
};

struct ModelView {
    const uint8_t* map = nullptr;
    size_t map_size = 0;
    uint64_t data_base = 0;
    int n_kvs = 0, n_tensors = 0;
    uint32_t file_type = 7;
    uint32_t version = 0;
    const float* patch_w = nullptr;    // [1536, 588] F32
    const float* patch_w1 = nullptr;   // [1536, 588] F32
    const float* pos = nullptr;        // [1024, 1536] F32
    const float *pre_ln_w = nullptr, *pre_ln_b = nullptr;
    const float *post_ln_w = nullptr, *post_ln_b = nullptr;
    LayerView layers[kLayers];
    MatrixView mm0, mm1, mm2;
    float image_mean[3] = {0.5f, 0.5f, 0.5f};
    float image_std[3] = {0.5f, 0.5f, 0.5f};
    float eps = 1e-5f;
    double rope_theta = 10000.0;
};

struct Ptensor {
    std::string name;
    uint32_t type = 0;
    uint32_t ndims = 0;
    uint64_t dims[4] = {1, 1, 1, 1};
    uint64_t offset = 0;
    uint64_t nbytes = 0;
};

struct BufR {
    const uint8_t* p = nullptr;
    size_t n = 0;
    size_t off = 0;
    bool need(size_t k) const { return k <= n - off; }
    bool rd(void* dst, size_t k) {
        if (!need(k)) return false;
        std::memcpy(dst, p + off, k);
        off += k;
        return true;
    }
    template <typename T>
    bool rd(T& v) {
        return rd(&v, sizeof(T));
    }
    bool rstr(std::string& s) {
        uint64_t len = 0;
        if (!rd(len)) return false;
        if (len > n - off) return false;
        s.assign(reinterpret_cast<const char*>(p + off), size_t(len));
        off += size_t(len);
        return true;
    }
};

struct KvVal {
    uint32_t type = 0;
    uint32_t elem_type = 0;
    uint64_t count = 0;
    double num = 0.0;
    bool b = false;
    std::string str;
    std::vector<double> nums;
    std::vector<std::string> strs;
};

bool kv_read(BufR& r, uint32_t type, KvVal& out, std::string& err) {
    out.type = type;
    auto scalar = [&](double& v) -> bool {
        switch (type) {
            case 0: { uint8_t x; if (!r.rd(x)) return false; v = x; return true; }
            case 1: { int8_t x; if (!r.rd(x)) return false; v = x; return true; }
            case 2: { uint16_t x; if (!r.rd(x)) return false; v = x; return true; }
            case 3: { int16_t x; if (!r.rd(x)) return false; v = x; return true; }
            case 4: { uint32_t x; if (!r.rd(x)) return false; v = x; return true; }
            case 5: { int32_t x; if (!r.rd(x)) return false; v = x; return true; }
            case 6: { float x; if (!r.rd(x)) return false; v = x; return true; }
            case 10: { uint64_t x; if (!r.rd(x)) return false; v = double(x); return true; }
            case 11: { int64_t x; if (!r.rd(x)) return false; v = double(x); return true; }
            case 12: { double x; if (!r.rd(x)) return false; v = x; return true; }
            default: return false;
        }
    };
    if (type == 7) {
        uint8_t x = 0;
        if (!r.rd(x)) return false;
        out.b = (x != 0);
        return true;
    }
    if (type == 8) {
        if (!r.rstr(out.str)) return false;
        return true;
    }
    if (type == 9) {
        if (!r.rd(out.elem_type) || !r.rd(out.count)) return false;
        if (out.count > (1ull << 24)) {
            err = "mmproj: array KV too large";
            return false;
        }
        if (out.elem_type == 8) {
            out.strs.resize(size_t(out.count));
            for (uint64_t i = 0; i < out.count; ++i) {
                if (!r.rstr(out.strs[size_t(i)])) return false;
            }
            return true;
        }
        if (out.elem_type == 9) {
            err = "mmproj: nested array KV unsupported";
            return false;
        }
        out.nums.resize(size_t(out.count));
        for (uint64_t i = 0; i < out.count; ++i) {
            KvVal tmp;
            if (!kv_read(r, out.elem_type, tmp, err)) return false;
            out.nums[size_t(i)] = tmp.num;
        }
        return true;
    }
    if (!scalar(out.num)) {
        err = "mmproj: bad KV scalar type";
        return false;
    }
    return true;
}

bool kv_is_int(const KvVal& kv, int64_t want, const char* key, std::string& err) {
    if (kv.type == 7 || kv.type == 8 || kv.type == 9) {
        err = std::string("mmproj: KV '") + key + "' type mismatch";
        return false;
    }
    if (int64_t(std::llround(kv.num)) != want) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "mmproj: KV '%s' expected %lld got %.0f",
                      key, (long long)want, kv.num);
        err = buf;
        return false;
    }
    return true;
}

bool kv_is_float(const KvVal& kv, double want, double tol, const char* key,
                 std::string& err, float* out = nullptr) {
    if (kv.type != 6 && kv.type != 12) {
        err = std::string("mmproj: KV '") + key + "' not float";
        return false;
    }
    if (std::fabs(kv.num - want) > tol) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "mmproj: KV '%s' expected %g got %g",
                      key, want, kv.num);
        err = buf;
        return false;
    }
    if (out) *out = float(kv.num);
    return true;
}

bool kv_is_str(const KvVal& kv, const char* want, const char* key, std::string& err) {
    if (kv.type != 8 || kv.str != want) {
        err = std::string("mmproj: KV '") + key + "' expected '" + want + "'";
        return false;
    }
    return true;
}

bool kv_is_bool(const KvVal& kv, bool want, const char* key, std::string& err) {
    if (kv.type != 7 || kv.b != want) {
        err = std::string("mmproj: KV '") + key + "' expected bool";
        return false;
    }
    return true;
}

uint64_t tensor_nbytes(uint64_t elems, uint32_t type, std::string& err) {
    if (type == 0) return elems * 4u;
    if (type == 8) {
        if (elems % 32u != 0) {
            err = "mmproj: Q8_0 tensor elems not multiple of 32";
            return 0;
        }
        return (elems / 32u) * 34u;
    }
    err = "mmproj: unsupported tensor type";
    return 0;
}

bool parse_mmproj(const std::string& path, ModelView& mv, std::string& err) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        err = "mmproj: cannot open " + path;
        return false;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        ::close(fd);
        err = "mmproj: cannot stat";
        return false;
    }
    const size_t fsize = size_t(st.st_size);
    void* mp = ::mmap(nullptr, fsize, PROT_READ, MAP_SHARED, fd, 0);
    if (mp == MAP_FAILED) {
        ::close(fd);
        err = "mmproj: mmap failed";
        return false;
    }
    mv.map = static_cast<const uint8_t*>(mp);
    mv.map_size = fsize;

    BufR r{mv.map, fsize, 0};
    char magic[4];
    if (!r.rd(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
        err = "mmproj: bad magic";
        ::close(fd);
        return false;
    }
    uint32_t version = 0;
    uint64_t nt = 0, nkv = 0;
    if (!r.rd(version) || !r.rd(nt) || !r.rd(nkv)) {
        err = "mmproj: truncated header";
        ::close(fd);
        return false;
    }
    if (version != 3) {
        err = "mmproj: expected GGUF v3";
        ::close(fd);
        return false;
    }
    if (nt != uint64_t(kMmVisionTensors) || nkv != uint64_t(kMmVisionKvs)) {
        char buf[128];
        std::snprintf(buf, sizeof(buf),
                      "mmproj: expected %d KVs / %d tensors, got %llu / %llu",
                      kMmVisionKvs, kMmVisionTensors, (unsigned long long)nkv,
                      (unsigned long long)nt);
        err = buf;
        ::close(fd);
        return false;
    }

    std::map<std::string, KvVal> kvs;
    for (uint64_t i = 0; i < nkv; ++i) {
        std::string key;
        if (!r.rstr(key)) {
            err = "mmproj: truncated KV key";
            ::close(fd);
            return false;
        }
        uint32_t type = 0;
        if (!r.rd(type)) {
            err = "mmproj: truncated KV type";
            ::close(fd);
            return false;
        }
        KvVal v;
        if (!kv_read(r, type, v, err)) {
            ::close(fd);
            return false;
        }
        if (!kvs.emplace(key, std::move(v)).second) {
            err = "mmproj: duplicate KV " + key;
            ::close(fd);
            return false;
        }
    }

    static const std::set<std::string> kExpectedKv = {
        "general.architecture",
        "general.type",
        "general.sampling.top_k",
        "general.sampling.top_p",
        "general.sampling.temp",
        "general.size_label",
        "general.license",
        "general.tags",
        "general.file_type",
        "general.quantization_version",
        "general.name",
        "clip.has_vision_encoder",
        "clip.vision.projection_dim",
        "clip.vision.image_size",
        "clip.vision.patch_size",
        "clip.vision.embedding_length",
        "clip.vision.feed_forward_length",
        "clip.vision.block_count",
        "clip.vision.attention.head_count",
        "clip.vision.image_mean",
        "clip.vision.image_std",
        "clip.vision.projector_type",
        "clip.vision.attention.layer_norm_epsilon",
        "clip.vision.spatial_merge_size",
    };
    for (const auto& kv : kvs) {
        if (!kExpectedKv.count(kv.first)) {
            err = "mmproj: unexpected KV " + kv.first;
            ::close(fd);
            return false;
        }
    }
    for (const auto& key : kExpectedKv) {
        if (!kvs.count(key)) {
            err = "mmproj: missing KV " + key;
            ::close(fd);
            return false;
        }
    }
    auto at = [&](const char* key) -> const KvVal& { return kvs.at(key); };
    bool ok = true;
    ok &= kv_is_str(at("general.architecture"), "clip", "general.architecture", err);
    ok &= kv_is_str(at("general.type"), "mmproj", "general.type", err);
    ok &= kv_is_int(at("general.sampling.top_k"), 64, "general.sampling.top_k", err);
    ok &= kv_is_float(at("general.sampling.top_p"), 0.95, 1e-6, "general.sampling.top_p", err);
    ok &= kv_is_float(at("general.sampling.temp"), 1.0, 1e-6, "general.sampling.temp", err);
    ok &= kv_is_str(at("general.size_label"), "1.9B", "general.size_label", err);
    ok &= kv_is_str(at("general.license"), "apache-2.0", "general.license", err);
    {
        const KvVal& tags = at("general.tags");
        if (tags.type != 9 || tags.elem_type != 8 || tags.strs.size() != 1 ||
            tags.strs[0] != "image-text-to-text") {
            err = "mmproj: general.tags mismatch";
            ok = false;
        }
    }
    int64_t ftype = 0;
    {
        const KvVal& ft = at("general.file_type");
        if (ft.type == 4 || ft.type == 5 || ft.type == 10 || ft.type == 11)
            ftype = int64_t(ft.num);
        else {
            err = "mmproj: general.file_type wrong type";
            ok = false;
        }
    }
    if (ok && ftype != 7) {
        char buf[96];
        std::snprintf(buf, sizeof(buf),
                      "mmproj: file_type %lld unsupported (need 7 = Q8_0)",
                      (long long)ftype);
        err = buf;
        ok = false;
    }
    ok &= kv_is_int(at("general.quantization_version"), 2, "general.quantization_version", err);
    ok &= kv_is_str(at("general.name"), "Muse Glimmer 1.5 30B", "general.name", err);
    ok &= kv_is_bool(at("clip.has_vision_encoder"), true, "clip.has_vision_encoder", err);
    ok &= kv_is_int(at("clip.vision.projection_dim"), kProjection, "clip.vision.projection_dim", err);
    ok &= kv_is_int(at("clip.vision.image_size"), kImageSize, "clip.vision.image_size", err);
    ok &= kv_is_int(at("clip.vision.patch_size"), kPatch, "clip.vision.patch_size", err);
    ok &= kv_is_int(at("clip.vision.embedding_length"), kHidden, "clip.vision.embedding_length", err);
    ok &= kv_is_int(at("clip.vision.feed_forward_length"), kFfn, "clip.vision.feed_forward_length", err);
    ok &= kv_is_int(at("clip.vision.block_count"), kLayers, "clip.vision.block_count", err);
    ok &= kv_is_int(at("clip.vision.attention.head_count"), kHeads, "clip.vision.attention.head_count", err);
    ok &= kv_is_str(at("clip.vision.projector_type"), "muse-glimmer-1.5", "clip.vision.projector_type", err);
    float eps = 0.0f;
    ok &= kv_is_float(at("clip.vision.attention.layer_norm_epsilon"), 1e-5, 1e-8,
                      "clip.vision.attention.layer_norm_epsilon", err, &eps);
    ok &= kv_is_int(at("clip.vision.spatial_merge_size"), kMerge, "clip.vision.spatial_merge_size", err);
    auto check_stats = [&](const char* key, float out[3]) -> bool {
        const KvVal& kv = at(key);
        if (kv.type != 9 || kv.elem_type != 6 || kv.nums.size() != 3) {
            err = std::string("mmproj: ") + key + " expected 3 floats";
            return false;
        }
        for (int i = 0; i < 3; ++i) {
            if (std::fabs(kv.nums[size_t(i)] - 0.5) > 1e-6) {
                err = std::string("mmproj: ") + key + " expected 0.5";
                return false;
            }
            out[i] = float(kv.nums[size_t(i)]);
        }
        return true;
    };
    ok &= check_stats("clip.vision.image_mean", mv.image_mean);
    ok &= check_stats("clip.vision.image_std", mv.image_std);
    if (!ok) {
        ::close(fd);
        return false;
    }

    std::map<std::string, Ptensor> tensors;
    for (uint64_t i = 0; i < nt; ++i) {
        Ptensor t;
        if (!r.rstr(t.name)) {
            err = "mmproj: truncated tensor name";
            ::close(fd);
            return false;
        }
        if (!r.rd(t.ndims) || t.ndims == 0 || t.ndims > 4) {
            err = "mmproj: bad tensor ndims for " + t.name;
            ::close(fd);
            return false;
        }
        for (uint32_t d = 0; d < t.ndims; ++d) {
            if (!r.rd(t.dims[d])) {
                err = "mmproj: truncated dims for " + t.name;
                ::close(fd);
                return false;
            }
        }
        for (uint32_t d = t.ndims; d < 4; ++d) t.dims[d] = 1;
        if (!r.rd(t.type) || !r.rd(t.offset)) {
            err = "mmproj: truncated tensor info for " + t.name;
            ::close(fd);
            return false;
        }
        uint64_t elems = 1;
        for (uint32_t d = 0; d < t.ndims; ++d) elems *= t.dims[d];
        t.nbytes = tensor_nbytes(elems, t.type, err);
        if (t.nbytes == 0 && !err.empty()) {
            err += " (" + t.name + ")";
            ::close(fd);
            return false;
        }
        if (!tensors.emplace(t.name, t).second) {
            err = "mmproj: duplicate tensor " + t.name;
            ::close(fd);
            return false;
        }
    }
    const uint64_t data_base = (uint64_t(r.off) + 31u) & ~uint64_t(31u);
    if (data_base > fsize) {
        err = "mmproj: tensor data beyond EOF";
        ::close(fd);
        return false;
    }
    // Intervals: bounds + non-overlap + 32-byte alignment.
    struct Iv {
        uint64_t a, b;
        const char* name;
    };
    std::vector<Iv> ivs;
    ivs.reserve(tensors.size());
    for (const auto& kp : tensors) {
        const Ptensor& t = kp.second;
        if ((t.offset & 31u) != 0) {
            err = "mmproj: tensor offset not 32-byte aligned: " + t.name;
            ::close(fd);
            return false;
        }
        if (t.offset > fsize - data_base ||
            t.nbytes > fsize - data_base - t.offset) {
            err = "mmproj: tensor payload outside file: " + t.name;
            ::close(fd);
            return false;
        }
        ivs.push_back({t.offset, t.offset + t.nbytes, t.name.c_str()});
    }
    std::sort(ivs.begin(), ivs.end(),
              [](const Iv& x, const Iv& y) { return x.a < y.a; });
    for (size_t i = 1; i < ivs.size(); ++i) {
        if (ivs[i].a < ivs[i - 1].b) {
            err = "mmproj: overlapping tensors";
            ::close(fd);
            return false;
        }
    }

    const uint8_t* base = mv.map + data_base;
    auto take = [&](const std::string& name, uint32_t type, uint32_t ndims,
                    std::initializer_list<uint64_t> dims) -> const Ptensor* {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            err = "mmproj: missing tensor " + name;
            return nullptr;
        }
        const Ptensor& t = it->second;
        if (t.type != type) {
            err = "mmproj: tensor type mismatch: " + name;
            return nullptr;
        }
        if (t.ndims != ndims) {
            err = "mmproj: tensor ndims mismatch: " + name;
            return nullptr;
        }
        size_t di = 0;
        for (uint64_t d : dims) {
            if (t.dims[di] != d) {
                err = "mmproj: tensor dims mismatch: " + name;
                return nullptr;
            }
            ++di;
        }
        return &t;
    };
    auto mat = [&](const Ptensor* t, int64_t rows, int64_t cols, MatFmt fmt) {
        MatrixView m;
        m.data = base + t->offset;
        m.rows = rows;
        m.cols = cols;
        m.row_bytes = t->nbytes / uint64_t(rows);
        m.fmt = fmt;
        return m;
    };
    auto f32vec = [&](const std::string& name, uint64_t n) -> const float* {
        const Ptensor* t = take(name, 0, 1, {n});
        if (!t) return nullptr;
        return reinterpret_cast<const float*>(base + t->offset);
    };

    // Validate and resolve the exact 810-tensor set.
    std::set<std::string> expected;
    expected.insert("mm.0.weight");
    expected.insert("mm.1.weight");
    expected.insert("mm.2.weight");
    expected.insert("v.patch_embd.weight");
    expected.insert("v.patch_embd.weight.1");
    expected.insert("v.position_embd.weight");
    expected.insert("v.pre_ln.weight");
    expected.insert("v.pre_ln.bias");
    expected.insert("v.post_ln.weight");
    expected.insert("v.post_ln.bias");
    for (int l = 0; l < kLayers; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        for (const char* suffix : {
                 "attn_q.weight", "attn_q.bias", "attn_k.weight", "attn_k.bias",
                 "attn_v.weight", "attn_v.bias", "attn_out.weight", "attn_out.bias",
                 "ffn_up.weight", "ffn_up.bias", "ffn_down.weight", "ffn_down.bias",
                 "ln1.weight", "ln1.bias", "ln2.weight", "ln2.bias"}) {
            expected.insert(p + suffix);
        }
    }
    if (expected.size() != size_t(kMmVisionTensors)) {
        err = "mmproj: internal expected tensor count mismatch";
        ::close(fd);
        return false;
    }
    for (const auto& kp : tensors) {
        if (!expected.count(kp.first)) {
            err = "mmproj: unexpected tensor " + kp.first;
            ::close(fd);
            return false;
        }
    }
    for (const auto& name : expected) {
        if (!tensors.count(name)) {
            err = "mmproj: missing tensor " + name;
            ::close(fd);
            return false;
        }
    }

    const Ptensor* t_pw = take("v.patch_embd.weight", 0, 4, {14, 14, 3, 1536});
    if (!t_pw) { ::close(fd); return false; }
    mv.patch_w = reinterpret_cast<const float*>(base + t_pw->offset);
    const Ptensor* t_pw1 = take("v.patch_embd.weight.1", 0, 4, {14, 14, 3, 1536});
    if (!t_pw1) { ::close(fd); return false; }
    mv.patch_w1 = reinterpret_cast<const float*>(base + t_pw1->offset);
    const Ptensor* t_pos = take("v.position_embd.weight", 0, 2, {1536, 1024});
    if (!t_pos) { ::close(fd); return false; }
    mv.pos = reinterpret_cast<const float*>(base + t_pos->offset);
    mv.pre_ln_w = f32vec("v.pre_ln.weight", kHidden);
    mv.pre_ln_b = f32vec("v.pre_ln.bias", kHidden);
    mv.post_ln_w = f32vec("v.post_ln.weight", kHidden);
    mv.post_ln_b = f32vec("v.post_ln.bias", kHidden);
    if (!mv.pre_ln_w || !mv.pre_ln_b || !mv.post_ln_w || !mv.post_ln_b) {
        ::close(fd);
        return false;
    }

    auto mat2 = [&](const std::string& name, int64_t cols, int64_t rows,
                    uint32_t type) -> MatrixView {
        const Ptensor* t = take(name, type, 2, {uint64_t(cols), uint64_t(rows)});
        if (!t) return MatrixView{};
        return mat(t, rows, cols, type == 0 ? MatFmt::F32 : MatFmt::Q8_0);
    };
    for (int l = 0; l < kLayers; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        LayerView& L = mv.layers[l];
        L.q = mat2(p + "attn_q.weight", kHidden, kHidden, 8);
        L.k = mat2(p + "attn_k.weight", kHidden, kHidden, 8);
        L.v = mat2(p + "attn_v.weight", kHidden, kHidden, 8);
        L.o = mat2(p + "attn_out.weight", kHidden, kHidden, 8);
        L.up = mat2(p + "ffn_up.weight", kHidden, kFfn, 8);
        L.down = mat2(p + "ffn_down.weight", kFfn, kHidden, 8);
        if (!err.empty()) { ::close(fd); return false; }
        L.bq = f32vec(p + "attn_q.bias", kHidden);
        L.bk = f32vec(p + "attn_k.bias", kHidden);
        L.bv = f32vec(p + "attn_v.bias", kHidden);
        L.bo = f32vec(p + "attn_out.bias", kHidden);
        L.bup = f32vec(p + "ffn_up.bias", kFfn);
        L.bdown = f32vec(p + "ffn_down.bias", kHidden);
        L.ln1w = f32vec(p + "ln1.weight", kHidden);
        L.ln1b = f32vec(p + "ln1.bias", kHidden);
        L.ln2w = f32vec(p + "ln2.weight", kHidden);
        L.ln2b = f32vec(p + "ln2.bias", kHidden);
        if (!L.bq || !L.bk || !L.bv || !L.bo || !L.bup || !L.bdown ||
            !L.ln1w || !L.ln1b || !L.ln2w || !L.ln2b) {
            ::close(fd);
            return false;
        }
    }
    mv.mm0 = mat2("mm.0.weight", kMergedDim, kAdapterMid, 8);
    mv.mm1 = mat2("mm.1.weight", kAdapterMid, kAdapterMid, 8);
    mv.mm2 = mat2("mm.2.weight", kAdapterMid, kProjection, 8);
    if (!err.empty() || !mv.mm0.data || !mv.mm1.data || !mv.mm2.data) {
        ::close(fd);
        return false;
    }
    mv.data_base = data_base;
    mv.n_kvs = int(kvs.size());
    mv.n_tensors = int(tensors.size());
    mv.file_type = uint32_t(ftype);
    mv.version = version;
    mv.eps = eps;
    mv.rope_theta = 10000.0;
    ::close(fd);  // mapping stays valid after close
    return true;
}

double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch())
        .count();
}

// Env-gated diagnostic trace (MG_VISION_TRACE=1): prints min/max/mean/rms/first
// of an intermediate device tensor to stderr. No effect when unset.
void trace_f32(const char* name, const float* dev, size_t n) {
    static const bool on = std::getenv("MG_VISION_TRACE") != nullptr;
    if (!on || dev == nullptr || n == 0) return;
    cudaDeviceSynchronize();
    std::vector<float> h(n);
    if (cudaMemcpy(h.data(), dev, n * sizeof(float), cudaMemcpyDeviceToHost) !=
        cudaSuccess) {
        std::fprintf(stderr, "[mg_vision trace] %s: copy failed\n", name);
        return;
    }
    double mn = 1e300, mx = -1e300, sum = 0.0, ss = 0.0;
    for (float v : h) {
        if (v < mn) mn = v;
        if (v > mx) mx = v;
        sum += double(v);
        ss += double(v) * double(v);
    }
    std::fprintf(stderr,
                 "[mg_vision trace] %-24s n=%zu min=%.5g max=%.5g mean=%.5g "
                 "rms=%.5g first=[%.4g,%.4g,%.4g,%.4g]\n",
                 name, n, mn, mx, sum / double(n),
                 std::sqrt(ss / double(n)), h[0], n > 1 ? h[1] : 0.f,
                 n > 2 ? h[2] : 0.f, n > 3 ? h[3] : 0.f);
}

void trace_f16(const char* name, const __half* dev, size_t n) {
    static const bool on = std::getenv("MG_VISION_TRACE") != nullptr;
    if (!on || dev == nullptr || n == 0) return;
    cudaDeviceSynchronize();
    std::vector<__half> h(n);
    if (cudaMemcpy(h.data(), dev, n * sizeof(__half), cudaMemcpyDeviceToHost) !=
        cudaSuccess) {
        std::fprintf(stderr, "[mg_vision trace] %s: copy failed\n", name);
        return;
    }
    double mn = 1e300, mx = -1e300, sum = 0.0, ss = 0.0;
    float first[4] = {0, 0, 0, 0};
    for (size_t i = 0; i < n; ++i) {
        const float v = __half2float(h[i]);
        if (i < 4) first[i] = v;
        if (v < mn) mn = v;
        if (v > mx) mx = v;
        sum += double(v);
        ss += double(v) * double(v);
    }
    std::fprintf(stderr,
                 "[mg_vision trace] %-24s n=%zu min=%.5g max=%.5g mean=%.5g "
                 "rms=%.5g first=[%.4g,%.4g,%.4g,%.4g]\n",
                 name, n, mn, mx, sum / double(n),
                 std::sqrt(ss / double(n)), first[0], first[1], first[2],
                 first[3]);
}

// Env-gated raw F32 tensor dump (MG_VISION_DUMP_DIR): writes
// <dir>/<name>.f32 for offline parity checks. No effect when unset.
void dump_f32(const char* name, const float* dev, size_t n) {
    const char* dir = std::getenv("MG_VISION_DUMP_DIR");
    if (dir == nullptr || dir[0] == '\0' || dev == nullptr || n == 0) return;
    cudaDeviceSynchronize();
    std::vector<float> h(n);
    if (cudaMemcpy(h.data(), dev, n * sizeof(float), cudaMemcpyDeviceToHost) !=
        cudaSuccess)
        return;
    char path[512];
    std::snprintf(path, sizeof(path), "%s/%s.f32", dir, name);
    FILE* f = std::fopen(path, "wb");
    if (!f) return;
    std::fwrite(h.data(), sizeof(float), n, f);
    std::fclose(f);
}

void dump_q8(const char* name, const int8_t* q, const float* scales, int rows,
             int cols) {
    const char* dir = std::getenv("MG_VISION_DUMP_DIR");
    if (dir == nullptr || dir[0] == '\0' || q == nullptr || scales == nullptr)
        return;
    cudaDeviceSynchronize();
    std::vector<int8_t> hq(size_t(rows) * cols);
    std::vector<float> hs(size_t(rows) * (cols / 32));
    if (cudaMemcpy(hq.data(), q, hq.size(), cudaMemcpyDeviceToHost) != cudaSuccess)
        return;
    if (cudaMemcpy(hs.data(), scales, hs.size() * sizeof(float),
                   cudaMemcpyDeviceToHost) != cudaSuccess)
        return;
    char path[512];
    std::snprintf(path, sizeof(path), "%s/%s.q8", dir, name);
    if (FILE* f = std::fopen(path, "wb")) {
        std::fwrite(hq.data(), 1, hq.size(), f);
        std::fclose(f);
    }
    std::snprintf(path, sizeof(path), "%s/%s.scales.f32", dir, name);
    if (FILE* f = std::fopen(path, "wb")) {
        std::fwrite(hs.data(), sizeof(float), hs.size(), f);
        std::fclose(f);
    }
}

void dump_f16(const char* name, const __half* dev, size_t n) {
    const char* dir = std::getenv("MG_VISION_DUMP_DIR");
    if (dir == nullptr || dir[0] == '\0' || dev == nullptr || n == 0) return;
    cudaDeviceSynchronize();
    std::vector<__half> h(n);
    if (cudaMemcpy(h.data(), dev, n * sizeof(__half), cudaMemcpyDeviceToHost) !=
        cudaSuccess)
        return;
    std::vector<float> f(n);
    for (size_t i = 0; i < n; ++i) f[i] = __half2float(h[i]);
    char path[512];
    std::snprintf(path, sizeof(path), "%s/%s.f32", dir, name);
    FILE* out = std::fopen(path, "wb");
    if (!out) return;
    std::fwrite(f.data(), sizeof(float), n, out);
    std::fclose(out);
}

bool cuda_ok(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

// ===========================================================================
// Encoder implementation
// ===========================================================================
struct Prepared {
    int src_w = 0, src_h = 0;
    int rw = 0, rh = 0;
    int gw = 0, gh = 0;
    int n = 0;
    int nm = 0;
    std::vector<float> patches;  // [n, 588]
};

}  // namespace
#endif  // __CUDACC__

// Host-side sections that do not need CUDA intrinsics are compiled for the
// host pass of nvcc (__CUDACC__ is defined for the whole translation unit).
#if defined(__CUDACC__)

namespace {

// Pillow-compatible separable Lanczos3 resampler (fixed-point 22-bit weights,
// horizontal pass then vertical pass) matching the reference vision
// preprocessor's resize filter and byte rounding.
inline int32_t res_shr_floor(int32_t v, int s) {
    const int64_t q = v;
    return int32_t(q >= 0 ? q >> s : -((-q + ((int64_t(1) << s) - 1)) >> s));
}
inline uint8_t res_clip8(int32_t v) {
    return uint8_t(v < 0 ? 0 : (v > 255 ? 255 : v));
}
inline double res_lanczos3(double x) {
    if (x < -3.0 || x >= 3.0) return 0.0;
    auto sinc = [](double v) -> double {
        if (v == 0.0) return 1.0;
        const double pi_v = v * 3.14159265358979323846;
        return std::sin(pi_v) / pi_v;
    };
    return sinc(x) * sinc(x / 3.0);
}

struct ResizePlan {
    int ksize = 0;
    std::vector<int> bounds;      // [out_size*2] (xmin, count)
    std::vector<int32_t> weights; // [out_size*ksize] fixed point 22-bit
};

ResizePlan plan_lanczos3(int in_size, int out_size) {
    constexpr double kSupport = 3.0;
    constexpr int kPrecBits = 22;
    ResizePlan plan;
    double filterscale = double(in_size) / double(out_size);
    const double scale = filterscale;
    if (filterscale < 1.0) filterscale = 1.0;
    const double support = kSupport * filterscale;
    const int ksize = int(std::ceil(support)) * 2 + 1;
    plan.ksize = ksize;
    std::vector<double> pre(size_t(out_size) * size_t(ksize), 0.0);
    plan.bounds.resize(size_t(out_size) * 2);
    for (int xx = 0; xx < out_size; ++xx) {
        const double center = (xx + 0.5) * scale;
        const double ss = 1.0 / filterscale;
        int xmin = int(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = int(center + support + 0.5);
        if (xmax > in_size) xmax = in_size;
        xmax -= xmin;
        double ww = 0.0;
        double* k = pre.data() + size_t(xx) * size_t(ksize);
        for (int x = 0; x < xmax; ++x) {
            const double w = res_lanczos3((double(x + xmin) - center + 0.5) * ss);
            k[x] = w;
            ww += w;
        }
        for (int x = 0; x < xmax; ++x) {
            if (ww != 0.0) k[x] /= ww;
        }
        plan.bounds[size_t(xx) * 2 + 0] = xmin;
        plan.bounds[size_t(xx) * 2 + 1] = xmax;
    }
    plan.weights.resize(pre.size());
    const double fxp = std::ldexp(1.0, kPrecBits);
    for (size_t i = 0; i < pre.size(); ++i) {
        // Pillow adds +/- 0.5 then truncates toward zero.
        const double rounded = pre[i] * fxp + (pre[i] < 0.0 ? -0.5 : 0.5);
        plan.weights[i] = int32_t(rounded);
    }
    (void)kPrecBits;
    return plan;
}

bool resize_lanczos3_rgb(const uint8_t* src, int sw, int sh, int dw, int dh,
                         std::vector<uint8_t>& out, std::string& err) {
    constexpr int kPrecBits = 22;
    if (sw <= 0 || sh <= 0 || dw <= 0 || dh <= 0) {
        err = "vision: invalid resize dims";
        return false;
    }
    const size_t npix = size_t(sw) * size_t(sh);
    if (npix / size_t(sw) != size_t(sh)) {
        err = "vision: invalid resize source";
        return false;
    }
    if (sw == dw && sh == dh) {
        out.assign(src, src + npix * 3);
        return true;
    }
    const bool need_h = dw != sw;
    const bool need_v = dh != sh;
    ResizePlan ph, pv;
    if (need_h) ph = plan_lanczos3(sw, dw);
    if (need_v) pv = plan_lanczos3(sh, dh);
    std::vector<uint8_t> cur;
    int cur_w = sw, cur_h = sh;
    if (need_h) {
        std::vector<uint8_t> tmp(size_t(dw) * size_t(sh) * 3);
        for (int yy = 0; yy < sh; ++yy) {
            const uint8_t* src_row = src + size_t(yy) * size_t(sw) * 3;
            uint8_t* dst_row = tmp.data() + size_t(yy) * size_t(dw) * 3;
            for (int xx = 0; xx < dw; ++xx) {
                const int xmin = ph.bounds[size_t(xx) * 2 + 0];
                const int xcnt = ph.bounds[size_t(xx) * 2 + 1];
                const int32_t* k = ph.weights.data() + size_t(xx) * size_t(ph.ksize);
                const uint8_t* p = src_row + size_t(xmin) * 3;
                int32_t ss0 = 1 << (kPrecBits - 1);
                int32_t ss1 = ss0, ss2 = ss0;
                for (int x = 0; x < xcnt; ++x) {
                    ss0 += p[0] * k[x];
                    ss1 += p[1] * k[x];
                    ss2 += p[2] * k[x];
                    p += 3;
                }
                dst_row[size_t(xx) * 3 + 0] = res_clip8(res_shr_floor(ss0, kPrecBits));
                dst_row[size_t(xx) * 3 + 1] = res_clip8(res_shr_floor(ss1, kPrecBits));
                dst_row[size_t(xx) * 3 + 2] = res_clip8(res_shr_floor(ss2, kPrecBits));
            }
        }
        cur.swap(tmp);
        cur_w = dw;
    } else {
        cur.assign(src, src + npix * 3);
    }
    if (need_v) {
        const size_t row_elems = size_t(cur_w) * 3;
        std::vector<uint8_t> tmp(row_elems * size_t(dh));
        std::vector<int32_t> acc(row_elems);
        for (int yy = 0; yy < dh; ++yy) {
            const int ymin = pv.bounds[size_t(yy) * 2 + 0];
            const int ycnt = pv.bounds[size_t(yy) * 2 + 1];
            const int32_t* k = pv.weights.data() + size_t(yy) * size_t(pv.ksize);
            std::fill(acc.begin(), acc.end(), 1 << (kPrecBits - 1));
            for (int y = 0; y < ycnt; ++y) {
                const uint8_t* srow = cur.data() + size_t(ymin + y) * row_elems;
                const int32_t w = k[y];
                for (size_t i = 0; i < row_elems; ++i) acc[i] += srow[i] * w;
            }
            uint8_t* drow = tmp.data() + size_t(yy) * row_elems;
            for (size_t i = 0; i < row_elems; ++i)
                drow[i] = res_clip8(res_shr_floor(acc[i], kPrecBits));
        }
        cur.swap(tmp);
        cur_h = dh;
    }
    (void)cur_h;
    out.swap(cur);
    return true;
}

bool preprocess_rgb(const uint8_t* rgb, int width, int height, int max_tokens,
                    Prepared& prep, std::string& err) {
    const size_t npix = size_t(width) * size_t(height);
    if (!rgb || width <= 0 || height <= 0 ||
        npix / size_t(width) != size_t(height)) {
        err = "vision: invalid RGB image";
        return false;
    }
    int rw = 0, rh = 0;
    if (!grid_size(width, height, max_tokens, rw, rh, err)) return false;
    prep.src_w = width;
    prep.src_h = height;
    prep.rw = rw;
    prep.rh = rh;
    prep.gw = rw / kPatch;
    prep.gh = rh / kPatch;
    if (prep.gw < 2 || prep.gh < 2 || (prep.gw & 1) || (prep.gh & 1)) {
        err = "vision: invalid patch grid";
        return false;
    }
    prep.n = prep.gw * prep.gh;
    prep.nm = prep.n / 4;

    std::vector<uint8_t> resized;
    if (!resize_lanczos3_rgb(rgb, width, height, rw, rh, resized, err))
        return false;
    if (resized.size() != size_t(rw) * size_t(rh) * 3) {
        err = "vision: resize returned bad image";
        return false;
    }

    prep.patches.assign(size_t(prep.n) * kPatchDim, 0.0f);
    const uint8_t* px = resized.data();
    for (int r = 0; r < prep.n; ++r) {
        const int py = r / prep.gw;
        const int pxx = r - py * prep.gw;
        float* dst = prep.patches.data() + size_t(r) * kPatchDim;
        int idx = 0;
        for (int c = 0; c < 3; ++c) {
            for (int kh = 0; kh < kPatch; ++kh) {
                const uint8_t* row =
                    px + (size_t(py * kPatch + kh) * size_t(rw) +
                          size_t(pxx * kPatch)) * 3;
                for (int kw = 0; kw < kPatch; ++kw) {
                    dst[idx++] = normalize_pixel(row[kw * 3 + c]);
                }
            }
        }
    }
    return true;
}

}  // namespace

struct MgVisionEncoder::Impl {
    MkVisionOptions opts;
    MkVisionMeta meta;
    ModelView view;
    std::vector<float> patch_w_sum;  // [1536, 588] = w + w.1
    MkVisionEmbeddingCache cache;

    void unmap() {
        if (view.map) {
            ::munmap(const_cast<uint8_t*>(view.map), view.map_size);
            view.map = nullptr;
        }
    }
    ~Impl() { unmap(); }
};

MgVisionEncoder::MgVisionEncoder() = default;
MgVisionEncoder::~MgVisionEncoder() = default;
MgVisionEncoder::MgVisionEncoder(MgVisionEncoder&&) noexcept = default;
MgVisionEncoder& MgVisionEncoder::operator=(MgVisionEncoder&&) noexcept = default;

bool MgVisionEncoder::load(const std::string& mmproj_path, std::string& err) {
    MkVisionOptions o;
    return load(mmproj_path, o, err);
}

bool MgVisionEncoder::load(const std::string& mmproj_path,
                           const MkVisionOptions& opts, std::string& err) {
    err.clear();
    auto impl = std::make_unique<Impl>();
    impl->opts = opts;
    if (opts.max_merged_tokens < 1) {
        err = "vision: max_merged_tokens must be >= 1";
        return false;
    }
    ModelView mv;
    if (!parse_mmproj(mmproj_path, mv, err)) {
        if (mv.map) ::munmap(const_cast<uint8_t*>(mv.map), mv.map_size);
        return false;
    }
    // Pre-sum the two temporal patch embedding conv kernels (single image
    // repeats the frame twice: conv(x, w) + conv(x, w.1)).
    impl->patch_w_sum.resize(size_t(kHidden) * kPatchDim);
    for (size_t i = 0; i < impl->patch_w_sum.size(); ++i) {
        impl->patch_w_sum[i] = mv.patch_w[i] + mv.patch_w1[i];
    }
    impl->view = mv;
    impl->cache.configure(opts.cache_max_entries, opts.cache_max_bytes);
    MkVisionMeta& m = impl->meta;
    m.path = mmproj_path;
    m.file_bytes = mv.map_size;
    m.data_base = mv.data_base;
    m.n_kvs = mv.n_kvs;
    m.n_tensors = mv.n_tensors;
    m.file_type = mv.file_type;
    m.hidden = kHidden;
    m.ffn = kFfn;
    m.layers = kLayers;
    m.heads = kHeads;
    m.head_dim = kHeadDim;
    m.patch = kPatch;
    m.merge = kMerge;
    m.projection = kProjection;
    m.image_size = kImageSize;
    m.layer_norm_eps = mv.eps;
    m.rope_theta = float(mv.rope_theta);
    for (int i = 0; i < 3; ++i) {
        m.image_mean[i] = mv.image_mean[i];
        m.image_std[i] = mv.image_std[i];
    }
    if (opts.verbose) {
        std::fprintf(stderr,
                     "[mg_vision] loaded %s (Q8_0, %llu bytes, %d KVs, %d tensors; "
                     "host-only mmap, 0 MiB VRAM)\n",
                     mmproj_path.c_str(), (unsigned long long)mv.map_size,
                     mv.n_kvs, mv.n_tensors);
    }
    impl_ = std::move(impl);
    return true;
}

bool MgVisionEncoder::ready() const { return impl_ != nullptr && impl_->view.map != nullptr; }
const MkVisionMeta& MgVisionEncoder::meta() const {
    static const MkVisionMeta empty;
    return impl_ ? impl_->meta : empty;
}
const MkVisionOptions& MgVisionEncoder::options() const {
    static const MkVisionOptions empty;
    return impl_ ? impl_->opts : empty;
}
MkVisionCacheStats MgVisionEncoder::cache_stats() const {
    static const MkVisionCacheStats empty;
    return impl_ ? impl_->cache.stats() : empty;
}
void MgVisionEncoder::cache_clear() {
    if (impl_) impl_->cache.clear();
}

bool MgVisionEncoder::scratch_bytes_for_image(int width, int height,
                                              const MkVisionOptions& opts,
                                              size_t& out_bytes, std::string& err) {
    out_bytes = 0;
    int rw = 0, rh = 0;
    if (!grid_size(width, height, opts.max_merged_tokens, rw, rh, err)) return false;
    const int gw = rw / kPatch;
    const int gh = rh / kPatch;
    if (gw < 2 || gh < 2 || (gw & 1) || (gh & 1)) {
        err = "vision: invalid patch grid";
        return false;
    }
    out_bytes = scratch_layout(gw, gh).total_bytes;
    return true;
}

bool MgVisionEncoder::encode_rgb_image(const uint8_t* rgb, int width, int height,
                                       MkVisionEmbedding& out, std::string& err) {
    MkVisionEncodeResult r;
    if (!encode_rgb_image_ex(rgb, width, height, r, err)) return false;
    out = std::move(r.embedding);
    return true;
}

bool MgVisionEncoder::encode_rgb_image_ex(const uint8_t* rgb, int width, int height,
                                          MkVisionEncodeResult& out,
                                          std::string& err) {
    return encode_rgb_image_ex_scratch(rgb, width, height, nullptr, 0, out, err);
}

bool MgVisionEncoder::encode_rgb_image_ex_scratch(
    const uint8_t* rgb, int width, int height, void* external_scratch,
    size_t external_scratch_bytes, MkVisionEncodeResult& out, std::string& err) {
    err.clear();
    if (!ready()) {
        err = "vision: encoder not initialized";
        return false;
    }
    const double t0 = now_ms();
    Prepared prep;
    if (!preprocess_rgb(rgb, width, height, impl_->opts.max_merged_tokens, prep, err))
        return false;
    const int n = prep.n;
    const int nm = prep.nm;
    const int gw = prep.gw;
    const int gh = prep.gh;
    const MkVisionScratchLayout L = scratch_layout(gw, gh);

    // Host index arrays.
    std::vector<int> sp_perm, inv_perm, pos_w, pos_h, win_start, win_end;
    tile_perm(gw, gh, kWindowPatches, sp_perm, inv_perm);
    pos_hw_from_perm(sp_perm, gw, pos_w, pos_h);
    window_ranges(sp_perm, gw, gh, kWindowPatches, win_start, win_end);
    std::vector<int> merge_idx;
    merge2x2_indices(gw, gh, merge_idx);
    std::vector<int> merge_src(size_t(nm) * 4);
    for (int g = 0; g < nm; ++g) {
        for (int r = 0; r < 4; ++r) {
            merge_src[size_t(g) * 4 + r] =
                inv_perm[size_t(merge_idx[size_t(g) * 4 + r])];
        }
    }

    // Acquire workspace.
    const bool owns_scratch = external_scratch == nullptr;
    uint8_t* base_dev = nullptr;
    if (owns_scratch) {
        if (!cuda_ok(cudaMalloc(reinterpret_cast<void**>(&base_dev), L.total_bytes),
                     "cudaMalloc vision workspace", err))
            return false;
    } else {
        if (external_scratch_bytes < L.total_bytes) {
            char buf[160];
            std::snprintf(buf, sizeof(buf),
                          "vision: external scratch %zu bytes < required %zu",
                          external_scratch_bytes, L.total_bytes);
            err = buf;
            return false;
        }
        base_dev = static_cast<uint8_t*>(external_scratch);
    }
    struct ScratchGuard {
        uint8_t* p = nullptr;
        bool owns = false;
        ~ScratchGuard() {
            if (owns && p) cudaFree(p);
        }
    } guard{base_dev, owns_scratch};

    const double t_pre_end = now_ms();
    float* x_f32 = reinterpret_cast<float*>(base_dev + L.x_f32_off);
    __half* q_f16 = reinterpret_cast<__half*>(base_dev + L.q_f16_off);
    __half* k_f16 = reinterpret_cast<__half*>(base_dev + L.k_f16_off);
    __half* v_f16 = reinterpret_cast<__half*>(base_dev + L.v_f16_off);
    float* enc_f32 = reinterpret_cast<float*>(base_dev + L.enc_f32_off);
    float* proj_f32 = reinterpret_cast<float*>(base_dev + L.proj_f32_off);
    int8_t* ffn_q8 = reinterpret_cast<int8_t*>(base_dev + L.ffn_q8_off);
    float* ffn_q8_scales = reinterpret_cast<float*>(base_dev + L.ffn_q8_scale_off);
    int8_t* q8_data = reinterpret_cast<int8_t*>(base_dev + L.q8_off);
    float* q8_scales = reinterpret_cast<float*>(base_dev + L.q8_scale_off);
    float* pos_dev = reinterpret_cast<float*>(base_dev + L.pos_off);
    uint8_t* raw_dev = base_dev + L.raw_off;
    uint8_t* small_dev = base_dev + L.small_off;
    int* tok_dst = reinterpret_cast<int*>(small_dev + L.tok_dst_off);
    int* pos_w_dev = reinterpret_cast<int*>(small_dev + L.pos_w_off);
    int* pos_h_dev = reinterpret_cast<int*>(small_dev + L.pos_h_off);
    int* win_start_dev = reinterpret_cast<int*>(small_dev + L.win_start_off);
    int* win_end_dev = reinterpret_cast<int*>(small_dev + L.win_end_off);
    int* merge_src_dev = reinterpret_cast<int*>(small_dev + L.merge_src_off);
    float* weights_dev = reinterpret_cast<float*>(small_dev + L.weights_off);

    // Upload static host data.
    if (!cuda_ok(cudaMemcpy(pos_dev, impl_->view.pos,
                            size_t(kPosCount) * kHidden * sizeof(float),
                            cudaMemcpyHostToDevice), "copy pos table", err))
        return false;
    if (!cuda_ok(cudaMemcpy(tok_dst, inv_perm.data(), size_t(n) * sizeof(int),
                            cudaMemcpyHostToDevice), "copy tok_dst", err))
        return false;
    if (!cuda_ok(cudaMemcpy(pos_w_dev, pos_w.data(), size_t(n) * sizeof(int),
                            cudaMemcpyHostToDevice), "copy pos_w", err))
        return false;
    if (!cuda_ok(cudaMemcpy(pos_h_dev, pos_h.data(), size_t(n) * sizeof(int),
                            cudaMemcpyHostToDevice), "copy pos_h", err))
        return false;
    if (!cuda_ok(cudaMemcpy(win_start_dev, win_start.data(), size_t(n) * sizeof(int),
                            cudaMemcpyHostToDevice), "copy win_start", err))
        return false;
    if (!cuda_ok(cudaMemcpy(win_end_dev, win_end.data(), size_t(n) * sizeof(int),
                            cudaMemcpyHostToDevice), "copy win_end", err))
        return false;
    if (!cuda_ok(cudaMemcpy(merge_src_dev, merge_src.data(),
                            size_t(nm) * 4 * sizeof(int), cudaMemcpyHostToDevice),
                 "copy merge_src", err))
        return false;

    // Patch embedding + position embedding + scatter into ViT order.
    const size_t patch_w_bytes = size_t(kHidden) * kPatchDim * sizeof(float);
    const size_t patch_chunk_off = align256(patch_w_bytes);
    if (!cuda_ok(cudaMemcpy(raw_dev, impl_->patch_w_sum.data(), patch_w_bytes,
                            cudaMemcpyHostToDevice), "copy patch weights", err))
        return false;
    for (int cs = 0; cs < n; cs += kPatchChunk) {
        const int cn = std::min(kPatchChunk, n - cs);
        if (!cuda_ok(cudaMemcpy(raw_dev + patch_chunk_off,
                                prep.patches.data() + size_t(cs) * kPatchDim,
                                size_t(cn) * kPatchDim * sizeof(float),
                                cudaMemcpyHostToDevice), "copy patch chunk", err))
            return false;
        const dim3 grid((cn + 15) / 16, kHidden / 128);
        patch_embed_pos_kernel<<<grid, 128>>>(
            reinterpret_cast<const float*>(raw_dev + patch_chunk_off),
            reinterpret_cast<const float*>(raw_dev), pos_dev, tok_dst, x_f32,
            cs, cn, gw, gh, n);
    }
    if (!cuda_ok(cudaGetLastError(), "patch_embed kernel", err)) return false;
    trace_f32("after_sp_perm", x_f32, size_t(n) * kHidden);
    dump_f32("after_sp_perm", x_f32, size_t(n) * kHidden);

    const float eps = impl_->view.eps;
    // pre_ln LayerNorm in place on the residual stream (ViT order).
    {
        std::vector<float> wb(size_t(2) * kHidden);
        std::memcpy(wb.data(), impl_->view.pre_ln_w, kHidden * sizeof(float));
        std::memcpy(wb.data() + kHidden, impl_->view.pre_ln_b,
                    kHidden * sizeof(float));
        if (!cuda_ok(cudaMemcpy(weights_dev, wb.data(), wb.size() * sizeof(float),
                                cudaMemcpyHostToDevice), "copy pre_ln", err))
            return false;
        layernorm_f32_inplace_kernel<<<n, 256>>>(x_f32, weights_dev,
                                                 weights_dev + kHidden, n, eps);
    }
    if (!cuda_ok(cudaGetLastError(), "pre_ln kernel", err)) return false;
    trace_f32("pre_ln", x_f32, size_t(n) * kHidden);

    // Q8_0 x Q8 integer-dot GEMM helper (slab-streamed Q8_0 weights).
    auto run_gemm_q8 = [&](int epi, const int8_t* Aq, const float* Ad,
                           const MatrixView& W, int M, int K, int N_total,
                           void* out_ptr, int out_ld, float* out_scales,
                           const float* bias_dev, const char* tag) -> bool {
        const size_t row_bytes = W.row_bytes;
        for (int r0 = 0; r0 < N_total; r0 += kGemmSlabRows) {
            const int rows = std::min(kGemmSlabRows, N_total - r0);
            if (!cuda_ok(cudaMemcpy(raw_dev, W.data + size_t(r0) * row_bytes,
                                    size_t(rows) * row_bytes,
                                    cudaMemcpyHostToDevice), tag, err))
                return false;
            const dim3 grid((M + 63) / 64, rows / 64);
            switch (epi) {
                case 0:
                    gemm_q8_q8_kernel<0><<<grid, 256>>>(
                        Aq, Ad, raw_dev, M, K, N_total, r0, rows, out_ptr,
                        out_ld, out_scales, bias_dev);
                    break;
                case 1:
                    gemm_q8_q8_kernel<1><<<grid, 256>>>(
                        Aq, Ad, raw_dev, M, K, N_total, r0, rows, out_ptr,
                        out_ld, out_scales, bias_dev);
                    break;
                case 2:
                    gemm_q8_q8_kernel<2><<<grid, 256>>>(
                        Aq, Ad, raw_dev, M, K, N_total, r0, rows, out_ptr,
                        out_ld, out_scales, bias_dev);
                    break;
                default:
                    gemm_q8_q8_kernel<3><<<grid, 256>>>(
                        Aq, Ad, raw_dev, M, K, N_total, r0, rows, out_ptr,
                        out_ld, out_scales, bias_dev);
                    break;
            }
        }
        return cuda_ok(cudaGetLastError(), tag, err);
    };

    // Layer F32 weight blob layout (order must match kSmallWeightsFloats).
    std::vector<float> blob(kSmallWeightsFloats);
    auto off_ln1w = 0, off_ln1b = kHidden;
    auto off_ln2w = 2 * kHidden, off_ln2b = 3 * kHidden;
    auto off_bq = 4 * kHidden, off_bk = 5 * kHidden;
    auto off_bv = 6 * kHidden, off_bo = 7 * kHidden;
    auto off_bup = 8 * kHidden, off_bdown = 8 * kHidden + kFfn;
    auto copy_f = [&](int dst_off, const float* src, int count) {
        if (src) std::memcpy(blob.data() + dst_off, src, size_t(count) * sizeof(float));
    };

    const long h_blocks = long(n) * (kHidden / 32);
    const dim3 q8_warp_grid(unsigned((h_blocks + 7) / 8));
    for (int l = 0; l < kLayers; ++l) {
        const LayerView& Lw = impl_->view.layers[l];
        copy_f(off_ln1w, Lw.ln1w, kHidden);
        copy_f(off_ln1b, Lw.ln1b, kHidden);
        copy_f(off_ln2w, Lw.ln2w, kHidden);
        copy_f(off_ln2b, Lw.ln2b, kHidden);
        copy_f(off_bq, Lw.bq, kHidden);
        copy_f(off_bk, Lw.bk, kHidden);
        copy_f(off_bv, Lw.bv, kHidden);
        copy_f(off_bo, Lw.bo, kHidden);
        copy_f(off_bup, Lw.bup, kFfn);
        copy_f(off_bdown, Lw.bdown, kHidden);
        if (!cuda_ok(cudaMemcpy(weights_dev, blob.data(),
                                blob.size() * sizeof(float),
                                cudaMemcpyHostToDevice), "copy layer blob", err))
            return false;

        // ln1 -> Q8_1 activations.
        layernorm_f32_to_q8_kernel<<<n, 256>>>(
            x_f32, weights_dev + off_ln1w, weights_dev + off_ln1b, q8_data,
            q8_scales, n, eps);
        if (!cuda_ok(cudaGetLastError(), "ln1 kernel", err)) return false;

        // Q, K, V projections (F16 outputs with bias).
        if (!run_gemm_q8(2, q8_data, q8_scales, Lw.q, n, kHidden, kHidden,
                         q_f16, kHidden, nullptr, weights_dev + off_bq,
                         "gemm q")) return false;
        if (!run_gemm_q8(2, q8_data, q8_scales, Lw.k, n, kHidden, kHidden,
                         k_f16, kHidden, nullptr, weights_dev + off_bk,
                         "gemm k")) return false;
        if (!run_gemm_q8(2, q8_data, q8_scales, Lw.v, n, kHidden, kHidden,
                         v_f16, kHidden, nullptr, weights_dev + off_bv,
                         "gemm v")) return false;
        if (l == 0) {
            trace_f16("l0_q", q_f16, size_t(n) * kHidden);
            trace_f16("l0_k", k_f16, size_t(n) * kHidden);
            trace_f16("l0_v", v_f16, size_t(n) * kHidden);
        }

        // 2D ij RoPE on Q and K.
        rope2d_kernel<<<dim3(n, 2), 256>>>(q_f16, k_f16, pos_w_dev, pos_h_dev, n);
        if (!cuda_ok(cudaGetLastError(), "rope kernel", err)) return false;
        if (l == 0) {
            trace_f16("l0_q_rope", q_f16, size_t(n) * kHidden);
            trace_f16("l0_k_rope", k_f16, size_t(n) * kHidden);
        }

        // Attention -> Q buffer (in place, F16).
        if (vis_full_attention(l)) {
            attention_kernel<false><<<dim3((n + 31) / 32, kHeads), 256>>>(
                q_f16, k_f16, v_f16, q_f16, win_start_dev, win_end_dev, n);
        } else {
            attention_kernel<true><<<dim3((n + 31) / 32, kHeads), 256>>>(
                q_f16, k_f16, v_f16, q_f16, win_start_dev, win_end_dev, n);
        }
        if (!cuda_ok(cudaGetLastError(), "attention kernel", err)) return false;
        if (l == 0) trace_f16("l0_attn", q_f16, size_t(n) * kHidden);
        if (l == 0) dump_f16("l0_attn", q_f16, size_t(n) * kHidden);

        // Quantize attention output for the o_proj GEMM.
        quantize_f16_to_q8_kernel<<<q8_warp_grid, 256>>>(
            q_f16, q8_data, q8_scales, h_blocks, kHidden);
        if (!cuda_ok(cudaGetLastError(), "quant attn kernel", err)) return false;
        if (l == 0) {
            dump_q8("l0_attn_q8", q8_data, q8_scales, n, kHidden);
            dump_f32("l0_x_pre_o", x_f32, size_t(n) * kHidden);
        }

        // Output projection + residual.
        if (!run_gemm_q8(1, q8_data, q8_scales, Lw.o, n, kHidden, kHidden,
                         x_f32, kHidden, nullptr, weights_dev + off_bo,
                         "gemm o")) return false;
        if (l == 0) {
            trace_f32("l0_x_after_o", x_f32, size_t(n) * kHidden);
            dump_f32("l0_x_after_o", x_f32, size_t(n) * kHidden);
        }

        // ln2 -> Q8_1 activations.
        layernorm_f32_to_q8_kernel<<<n, 256>>>(
            x_f32, weights_dev + off_ln2w, weights_dev + off_ln2b, q8_data,
            q8_scales, n, eps);
        if (!cuda_ok(cudaGetLastError(), "ln2 kernel", err)) return false;
        if (l == 0) dump_q8("l0_ln2_q8", q8_data, q8_scales, n, kHidden);

        // FFN in token chunks: up GELU+q8, then down residual.
        const int chunk_max = L.ffn_chunk;
        for (int cs = 0; cs < n; cs += chunk_max) {
            const int C = std::min(chunk_max, n - cs);
            const int8_t* Aq = q8_data + size_t(cs) * kHidden;
            const float* Ad = q8_scales + size_t(cs) * (kHidden / 32);
            if (!run_gemm_q8(3, Aq, Ad, Lw.up, C, kHidden, kFfn, ffn_q8, kFfn,
                             ffn_q8_scales, weights_dev + off_bup,
                             "gemm ffn_up")) return false;
            if (l == 0 && cs == 0)
                dump_q8("l0_ffn_gelu_q8", ffn_q8, ffn_q8_scales, C, kFfn);
            float* dst_x = x_f32 + size_t(cs) * kHidden;
            if (!run_gemm_q8(1, ffn_q8, ffn_q8_scales, Lw.down, C, kFfn,
                             kHidden, dst_x, kHidden, nullptr,
                             weights_dev + off_bdown, "gemm ffn_down")) return false;
        }
        if (std::getenv("MG_VISION_TRACE") != nullptr) {
            char tname[64];
            std::snprintf(tname, sizeof(tname), "layer_out_%d", l);
            trace_f32(tname, x_f32, size_t(n) * kHidden);
        }
        if (std::getenv("MG_VISION_DUMP_DIR") != nullptr) {
            char dname[64];
            std::snprintf(dname, sizeof(dname), "layer_out_%d", l);
            dump_f32(dname, x_f32, size_t(n) * kHidden);
        }
    }

    // post_ln LayerNorm in place (F32).
    {
        std::vector<float> wb(size_t(2) * kHidden);
        std::memcpy(wb.data(), impl_->view.post_ln_w, kHidden * sizeof(float));
        std::memcpy(wb.data() + kHidden, impl_->view.post_ln_b,
                    kHidden * sizeof(float));
        if (!cuda_ok(cudaMemcpy(weights_dev, wb.data(), wb.size() * sizeof(float),
                                cudaMemcpyHostToDevice), "copy post_ln", err))
            return false;
        layernorm_f32_inplace_kernel<<<n, 256>>>(
            x_f32, weights_dev, weights_dev + kHidden, n, eps);
        if (!cuda_ok(cudaGetLastError(), "post_ln kernel", err)) return false;
    }
    trace_f32("post_ln", x_f32, size_t(n) * kHidden);
    dump_f32("post_ln", x_f32, size_t(n) * kHidden);

    // 2x2 merge (post_ln F32 ViT order -> interleaved 6144 F32).
    {
        const long total = long(nm) * kHidden;
        const dim3 grid(unsigned((total + 255) / 256));
        merge_f32_kernel<<<grid, 256>>>(x_f32, merge_src_dev, enc_f32, nm);
        if (!cuda_ok(cudaGetLastError(), "merge kernel", err)) return false;
    }
    trace_f32("encoder_out", enc_f32, size_t(nm) * kMergedDim);
    dump_f32("encoder_out", enc_f32, size_t(nm) * kMergedDim);

    // Adapter: 6144 -> 4096 -> 4096 -> 6656 (GELU+q8 between layers).
    {
        const long enc_blocks = long(nm) * (kMergedDim / 32);
        const dim3 enc_grid(unsigned((enc_blocks + 7) / 8));
        quantize_f32_to_q8_kernel<<<enc_grid, 256>>>(
            enc_f32, q8_data, q8_scales, enc_blocks, kMergedDim);
        if (!cuda_ok(cudaGetLastError(), "quant enc kernel", err)) return false;
        int8_t* mm0_q = reinterpret_cast<int8_t*>(base_dev + L.arena_off);
        float* mm0_q_s = reinterpret_cast<float*>(
            base_dev + L.arena_off + align256(size_t(nm) * kAdapterMid));
        if (!run_gemm_q8(3, q8_data, q8_scales, impl_->view.mm0, nm, kMergedDim,
                         kAdapterMid, mm0_q, kAdapterMid, mm0_q_s, nullptr,
                         "gemm mm0")) return false;
        if (!run_gemm_q8(3, mm0_q, mm0_q_s, impl_->view.mm1, nm, kAdapterMid,
                         kAdapterMid, q8_data, kAdapterMid, q8_scales, nullptr,
                         "gemm mm1")) return false;
        if (!run_gemm_q8(0, q8_data, q8_scales, impl_->view.mm2, nm, kAdapterMid,
                         kProjection, proj_f32, kProjection, nullptr, nullptr,
                         "gemm mm2")) return false;
    }

    if (impl_->opts.apply_perception_norm) {
        rmsnorm_f32_inplace_kernel<<<nm, 256>>>(proj_f32, nm, kPerceptionNormEps);
        if (!cuda_ok(cudaGetLastError(), "perception norm kernel", err)) return false;
        trace_f32("projected_normed", proj_f32, size_t(nm) * kProjection);
    }
    trace_f32("projected", proj_f32, size_t(nm) * kProjection);
    dump_f32("projected", proj_f32, size_t(nm) * kProjection);

    // Download embeddings to host RAM and release transient VRAM.
    std::vector<float> host_rows(size_t(nm) * kProjection);
    if (!cuda_ok(cudaMemcpy(host_rows.data(), proj_f32,
                            host_rows.size() * sizeof(float),
                            cudaMemcpyDeviceToHost), "copy embeddings D2H", err))
        return false;
    if (!cuda_ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize", err)) return false;
    const double t_end = now_ms();
    if (owns_scratch) {
        if (!cuda_ok(cudaFree(base_dev), "cudaFree vision workspace", err))
            return false;
        guard.p = nullptr;
    }

    out = MkVisionEncodeResult{};
    out.src_w = prep.src_w;
    out.src_h = prep.src_h;
    out.resized_w = prep.rw;
    out.resized_h = prep.rh;
    out.patch_grid_w = gw;
    out.patch_grid_h = gh;
    out.grid_w = gw / 2;
    out.grid_h = gh / 2;
    out.n_patches = n;
    out.n_merged = nm;
    out.embedding.grid_h = out.grid_h;
    out.embedding.grid_w = out.grid_w;
    out.embedding.n_merged = nm;
    out.embedding.rows = std::move(host_rows);
    out.cache_hit = false;
    out.preprocess_ms = t_pre_end - t0;
    out.cuda_ms = t_end - t_pre_end;
    out.total_ms = t_end - t0;
    out.peak_device_bytes = L.total_bytes;
    out.scratch_bytes = L.total_bytes;
    return true;
}

bool MgVisionEncoder::encode_image_bytes(const uint8_t* data, size_t len,
                                         MkVisionEncodeResult& out,
                                         std::string& err) {
    err.clear();
    if (!ready()) {
        err = "vision: encoder not initialized";
        return false;
    }
    if (!data || len == 0) {
        err = "vision: empty image bytes";
        return false;
    }
    const double t0 = now_ms();
    std::string key;
    if (impl_->opts.use_cache) {
        key = sha256_hex(data, len);
        const MkVisionEmbedding* hit = nullptr;
        if (impl_->cache.get(key, hit) && hit != nullptr) {
            out = MkVisionEncodeResult{};
            out.grid_w = hit->grid_w;
            out.grid_h = hit->grid_h;
            out.n_merged = hit->n_merged;
            out.patch_grid_w = hit->grid_w * 2;
            out.patch_grid_h = hit->grid_h * 2;
            out.resized_w = out.patch_grid_w * kPatch;
            out.resized_h = out.patch_grid_h * kPatch;
            out.n_patches = out.patch_grid_w * out.patch_grid_h;
            out.embedding = *hit;
            out.cache_hit = true;
            out.total_ms = now_ms() - t0;
            return true;
        }
    }
    q4::vision::rgb_image img;
    if (!q4::vision::decode_image_memory(data, len, img, err)) return false;
    MkVisionEncodeResult res;
    if (!encode_rgb_image_ex(img.rgb.data(), img.width, img.height, res, err))
        return false;
    out = std::move(res);
    if (impl_->opts.use_cache && !key.empty()) {
        MkVisionEmbedding copy = out.embedding;
        impl_->cache.put(key, std::move(copy));
    }
    return true;
}

bool MgVisionEncoder::encode_image_ref(const std::string& ref,
                                       MkVisionEncodeResult& out,
                                       std::string& err, const std::string& image_root) {
    std::vector<uint8_t> bytes;
    if (!q4::vision::resolve_image_ref_bytes(ref, bytes, err, image_root)) return false;
    return encode_image_bytes(bytes.data(), bytes.size(), out, err);
}

bool decode_image_rgb(const uint8_t* data, size_t len, int& width, int& height,
                      std::vector<uint8_t>& rgb, std::string& err) {
    q4::vision::rgb_image img;
    if (!q4::vision::decode_image_memory(data, len, img, err)) return false;
    width = img.width;
    height = img.height;
    rgb = std::move(img.rgb);
    return true;
}

bool resolve_image_ref(const std::string& ref, std::vector<uint8_t>& raw_bytes,
                       std::string& err, const std::string& image_root) {
    return q4::vision::resolve_image_ref_bytes(ref, raw_bytes, err, image_root);
}

void mg_vision_cuda_warmup() {
    cudaFree(nullptr);
    int* dummy = nullptr;
    warmup_kernel<<<1, 1>>>(dummy);
    cudaDeviceSynchronize();
}

#else  // !__CUDACC__ (host compiler pass: nothing to define here)

// Nothing: this translation unit is compiled by nvcc.

#endif  // __CUDACC__

}  // namespace vision
}  // namespace mg
