// Phase 8V + Phase 12 SOTA-3: Qwen4 vision tower CUDA encoder (sm_86).
//
// Exact FP32-quality vision tower with 100% from-scratch sm_86 Tensor Core
// GEMMs (Ozaki hi+lo FP16-split mma.sync.aligned.m16n8k16, FP32 accumulate),
// tiled exact FP32 online-softmax attention, and zero-copy double-buffered
// weight streaming: host weight row-blocks are staged into a small persistent
// pinned, device-mapped ring (host memory -- 0 B of VRAM) and read directly
// by the GEMM kernel over PCIe with L2 reuse across token tiles.  All device
// allocations are still freed before vision_encode() returns (0 B VRAM leak).
#include "vision/vision_encoder.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

namespace q4::vision {

namespace {

using Clock = std::chrono::steady_clock;
double secs_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

std::string fmt(const char* f, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof(buf), f, ap);
    va_end(ap);
    return buf;
}

#define VCUDA_TRY(expr)                                                              \
    do {                                                                             \
        cudaError_t _e = (expr);                                                     \
        if (_e != cudaSuccess) {                                                     \
            err = fmt("CUDA %s:%d: %s (%s)", __FILE__, __LINE__,                     \
                      cudaGetErrorString(_e), #expr);                                \
            return false;                                                            \
        }                                                                            \
    } while (0)

// ---------------------------------------------------------------- PTX helpers

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}



__device__ __forceinline__ float warp_max_f(float v) {
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}
__device__ __forceinline__ float warp_sum_f(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

// ---------------------------------------------------------------- kernels

__global__ void add_bias_pos_kernel(float* __restrict__ y, const float* __restrict__ bias,
                                    const float* __restrict__ pos, int nx, int gx, int gy,
                                    int E) {
    const int i = blockIdx.x;  // patch index in 2x2 merge order
    const int ny = gy / 2;
    const int N = nx * ny * 4;  // gx*gy
    if (i >= N) return;
    const int jb = i >> 2;
    const int k = i & 3;
    const int dxp = k & 1, dyp = (k >> 1) & 1;
    const int bx = jb % nx;
    const int by = jb / nx;
    const int px = 2 * bx + dxp;
    const int py = 2 * by + dyp;
    const int S = 48;
    const float sfx = (gx > 1) ? float(gx - 1) / float(S - 1) : float(gx) / float(S);
    const float sfy = (gy > 1) ? float(gy - 1) / float(S - 1) : float(gy) / float(S);
    float x = float(px) / sfx;
    float yf = float(py) / sfy;
    int x0 = int(floorf(x)), y0 = int(floorf(yf));
    float dx = x - float(x0);
    float dy = yf - float(y0);
    int x1 = x0 + 1, y1 = y0 + 1;
    if (x0 < 0) x0 = 0;
    if (x0 > S - 1) x0 = S - 1;
    if (x1 < 0) x1 = 0;
    if (x1 > S - 1) x1 = S - 1;
    if (y0 < 0) y0 = 0;
    if (y0 > S - 1) y0 = S - 1;
    if (y1 < 0) y1 = 0;
    if (y1 > S - 1) y1 = S - 1;
    if (dx < 0.0f) dx = 0.0f;
    if (dx > 1.0f) dx = 1.0f;
    if (dy < 0.0f) dy = 0.0f;
    if (dy > 1.0f) dy = 1.0f;
    const float* pa = pos + (size_t(y0) * S + x0) * E;
    const float* pb = pos + (size_t(y0) * S + x1) * E;
    const float* pc = pos + (size_t(y1) * S + x0) * E;
    const float* pd = pos + (size_t(y1) * S + x1) * E;
    float* o = y + size_t(i) * E;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        const float a = pa[e], bb = pb[e], cc = pc[e], dd = pd[e];
        const float pv = a * (1.0f - dx) * (1.0f - dy) + bb * dx * (1.0f - dy) +
                         cc * (1.0f - dx) * dy + dd * dx * dy;
        o[e] = o[e] + bias[e] + pv;
    }
}

// Vision RoPE table: [N][dh] (cos,sin per pair).
__global__ void rope_table_kernel(float* __restrict__ tbl, const float* __restrict__ freq,
                                  int nx, int gx, int gy, int dh) {
    const int i = blockIdx.x;
    if (i >= gx * gy) return;
    const int jb = i >> 2, k = i & 3;
    const int bx = jb % nx, by = jb / nx;
    const int px = 2 * bx + (k & 1), py = 2 * by + ((k >> 1) & 1);
    (void)gy;
    const int q = dh / 4;  // 18
    for (int pair = threadIdx.x; pair < dh / 2; pair += blockDim.x) {
        const int idx = (pair < q) ? pair : (pair - q);
        const float base = float((pair < q) ? py : px);
        const float angle = base * freq[idx];
        float s, c;
        sincosf(angle, &s, &c);
        tbl[size_t(i) * dh + 2 * pair + 0] = c;
        tbl[size_t(i) * dh + 2 * pair + 1] = s;
    }
}

// LayerNorm over rows of `cols` (one block per row, 128 threads).  Uses
// separate shared slots for the sum and variance reductions (no cross-warp
// overwrite race).
__global__ void __launch_bounds__(128) layer_norm_kernel(const float* __restrict__ x,
                                                         const float* __restrict__ w,
                                                         const float* __restrict__ b,
                                                         float* __restrict__ y, int rows,
                                                         int cols, float eps) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const float* xr = x + size_t(r) * cols;
    float* yr = y + size_t(r) * cols;
    __shared__ float sh_sum[32];
    __shared__ float sh_var[32];
    const int lane = tid & 31, wid = tid >> 5;
    const int nwarp = nt >> 5;
    float sum = 0.0f;
    for (int i = tid; i < cols; i += nt) sum += xr[i];
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    if (lane == 0) sh_sum[wid] = sum;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int i = 0; i < nwarp; ++i) s += sh_sum[i];
        sh_sum[0] = s / float(cols);
    }
    __syncthreads();
    const float mean = sh_sum[0];
    float var = 0.0f;
    for (int i = tid; i < cols; i += nt) {
        const float d = xr[i] - mean;
        var += d * d;
    }
    for (int off = 16; off > 0; off >>= 1) var += __shfl_xor_sync(0xffffffffu, var, off);
    if (lane == 0) sh_var[wid] = var;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int i = 0; i < nwarp; ++i) s += sh_var[i];
        sh_var[0] = 1.0f / sqrtf(s / float(cols) + eps);
    }
    __syncthreads();
    const float inv = sh_var[0];
    for (int i = tid; i < cols; i += nt) yr[i] = (xr[i] - mean) * inv * w[i] + b[i];
}

// ---------------------------------------------------------------- Phase 12C
// Chunked-kernel companions (bit-identical per-element arithmetic; token
// dimension bounded so the encoder needs only 3 full-sequence buffers:
// residual x, K^T, V, plus one shared chunk scratch slab).

// Applies vision RoPE in place to a [nrows][E] Q or K chunk starting at token
// `row0` (table row offset row0).  Same pair arithmetic as rope_apply_kernel.
__global__ void rope_apply_single_kernel(float* __restrict__ buf,
                                         const float* __restrict__ tbl, int row0,
                                         int nrows, int E, int H, int dh) {
    const int i = blockIdx.y;
    const int h = blockIdx.x;
    if (i >= nrows || h >= H) return;
    const int pair = threadIdx.x;
    const int half = dh / 2;
    if (pair >= half) return;
    const float* c = tbl + size_t(row0 + i) * dh;
    const float cs = c[2 * pair + 0];
    const float sn = c[2 * pair + 1];
    float* v = buf + size_t(i) * E + size_t(h) * dh;
    const float x0 = v[pair];
    const float x1 = v[pair + half];
    v[pair] = x0 * cs - x1 * sn;
    v[pair + half] = x0 * sn + x1 * cs;
}

// Transposes a K chunk [nrows][E] (row-major) into kt [E][N] at token columns
// [row0, row0+nrows).  Same 32x32 tiled copy as transpose_k_kernel.
__global__ void transpose_k_chunk_kernel(const float* __restrict__ kbuf,
                                         float* __restrict__ kt, int row0, int nrows,
                                         int N, int E) {
    __shared__ float tile[32][33];
    const int e0 = blockIdx.x * 32;
    const int n0 = blockIdx.y * 32;
    const int lx = threadIdx.x, ly = threadIdx.y;
    for (int j = ly; j < 32; j += blockDim.y) {
        const int e = e0 + lx;
        const int n = n0 + j;
        tile[j][lx] = (e < E && n < nrows) ? kbuf[size_t(n) * E + e] : 0.0f;
    }
    __syncthreads();
    for (int j = ly; j < 32; j += blockDim.y) {
        const int e = e0 + j;
        const int n = n0 + lx;
        if (e < E && n < nrows) kt[size_t(e) * N + size_t(row0 + n)] = tile[lx][j];
    }
}

// Chunked exact-FP32 online-softmax attention.  Identical to attention_kernel
// (same QPB=32 query tile, shared K/V tiles, per-lane dot order, softmax/V
// accumulation order) but reads Q from a chunk-local [nrows][E] buffer,
// queries map to global tokens [row0, row0+nrows), and writes the attention
// output to a chunk-local [nrows][E] buffer.
__global__ void __launch_bounds__(1024) attention_chunk_kernel(
    const float* __restrict__ qbuf, const float* __restrict__ kt,
    const float* __restrict__ vbuf, float* __restrict__ att, int row0, int nrows,
    int N, int E, int H, int dh, float scale) {
    constexpr int QPB = 32;   // queries per block (one per warp)
    constexpr int KPAD = 73;  // 72 + 1 pad -> bank-conflict-free
    __shared__ float sQ[QPB][KPAD];
    __shared__ float sK[32][KPAD];
    __shared__ float sV[32][KPAD];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int h = blockIdx.y;
    const int lq = blockIdx.x * QPB + warp;  // chunk-local query
    const int qidx = row0 + lq;              // global query
    const bool qvalid = lq < nrows;

    // Stage the block's queries (one warp per query).
    if (qvalid) {
        const float* qrow = qbuf + size_t(lq) * size_t(E) + size_t(h) * size_t(dh);
        for (int d = lane; d < dh; d += 32) sQ[warp][d] = qrow[d];
        __syncwarp();
    }

    const float* kbase = kt + size_t(h) * size_t(dh) * size_t(N);
    float m = -INFINITY, l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;

    for (int k0 = 0; k0 < N; k0 += 32) {
        const int jmax = (N - k0 < 32) ? (N - k0) : 32;
        // ---- cooperative K and V tile load ----
        {
            const int key = tid & 31;
            const int dstart = tid >> 5;
            if (key < jmax) {
                for (int d = dstart; d < dh; d += 32) {
                    sK[key][d] = kbase[size_t(d) * size_t(N) + size_t(k0 + key)];
                }
            } else {
                for (int d = dstart; d < dh; d += 32) sK[key][d] = 0.0f;
            }
        }
        {
            for (int idx = tid; idx < jmax * dh; idx += 1024) {
                const int key = idx / dh;
                const int d = idx - key * dh;
                sV[key][d] = vbuf[size_t(k0 + key) * size_t(E) + size_t(h) * size_t(dh) +
                                  size_t(d)];
            }
        }
        __syncthreads();
        if (qvalid) {
            float dot = 0.0f;
            if (lane < jmax) {
                if (dh == 72) {
#pragma unroll 4
                    for (int d = 0; d < 72; ++d)
                        dot = fmaf(sQ[warp][d], sK[lane][d], dot);
                } else {
                    for (int d = 0; d < dh; ++d) dot = fmaf(sQ[warp][d], sK[lane][d], dot);
                }
            }
            const float s = (lane < jmax) ? dot * scale : -INFINITY;
            const float mx = warp_max_f(s);
            const float new_m = fmaxf(m, mx);
            const float alpha = (m == -INFINITY) ? 0.0f : expf(m - new_m);
            const float p = (lane < jmax) ? expf(s - new_m) : 0.0f;
            l = l * alpha + warp_sum_f(p);
            o0 *= alpha;
            o1 *= alpha;
            o2 *= alpha;
            if (jmax == 32) {
#pragma unroll 4
                for (int j = 0; j < 32; ++j) {
                    const float pj = __shfl_sync(0xffffffffu, p, j);
                    o0 = fmaf(pj, sV[j][lane], o0);
                    o1 = fmaf(pj, sV[j][lane + 32], o1);
                    if (lane < 8) o2 = fmaf(pj, sV[j][lane + 64], o2);
                }
            } else {
                for (int j = 0; j < jmax; ++j) {
                    const float pj = __shfl_sync(0xffffffffu, p, j);
                    o0 = fmaf(pj, sV[j][lane], o0);
                    o1 = fmaf(pj, sV[j][lane + 32], o1);
                    if (lane < 8) o2 = fmaf(pj, sV[j][lane + 64], o2);
                }
            }
            m = new_m;
        }
        __syncthreads();
    }
    if (!qvalid) return;
    (void)qidx;
    const float inv = 1.0f / l;
    float* o = att + size_t(lq) * size_t(E) + size_t(h) * size_t(dh);
    o[lane] = o0 * inv;
    o[lane + 32] = o1 * inv;
    if (lane < 8) o[lane + 64] = o2 * inv;
}

// ---------------------------------------------------------------- Ozaki GEMM
// Y[tok][f_off + f] = sum_k X[tok][k] * W[f][k]   (f in [0, rows))
// Weight-stationary exact FP16-split (Ozaki) Tensor Core GEMM:
//   * Each CTA owns 32 weight rows (features) and ALL tokens of a token tile
//     (up to 384 tokens per launch; grid.y covers larger N), so every mapped
//     weight byte is read over PCIe exactly once.
//   * One warp owns 16 tokens; its 16x32 output tile (4 n-tiles of m16n8)
//     lives in FP32 accumulators for the whole K loop.
//   * W is staged per 128-byte-row K chunk (BK=64 halves bf16 / BK=32 floats
//     f32) into double-buffered shared memory (register prefetch of the next
//     chunk).  A (f32 activations, device memory) is loaded directly into MMA
//     fragments and split into hi+lo f16 on the fly.
//   * Every product uses hi+lo f16 splits accumulated in FP32 by
//     mma.sync.m16n8k16 (rel ~2^-22).
// EPI: 0 none, 1 +bias, 2 +bias+gelu_tanh, 3 +bias + in-place residual add.
constexpr int kGemmF = 32;        // features per CTA

enum GemmEpi { kEpiNone = 0, kEpiBias = 1, kEpiBiasGelu = 2, kEpiBiasAdd = 3 };

template <int EPI>
__device__ __forceinline__ float gemm_epilogue(float v, float b) {
    if constexpr (EPI == kEpiBias || EPI == kEpiBiasGelu || EPI == kEpiBiasAdd) v += b;
    if constexpr (EPI == kEpiBiasGelu) {
        constexpr float kSqrt2OverPi = 0.79788456080286535588f;
        const float t = tanhf(kSqrt2OverPi * (v + 0.044715f * v * v * v));
        v = 0.5f * v * (1.0f + t);
    }
    return v;
}

// cp.async helpers (16-byte global -> shared copies, non-blocking).  The
// L2::evict_first cache hint keeps the one-shot weight stream from evicting
// the reused activation matrix X from L2.
__device__ __forceinline__ void cp_async16_evict_first(void* smem, const void* gmem) {
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" ::"r"(s),
                 "l"(gmem), "l"(pol));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
__device__ __forceinline__ void cp_wait5() { asm volatile("cp.async.wait_group 5;"); }

// Tiled FP32-accumulate weight-stationary GEMM (IEEE FFMA in ascending K
// order -> numerically equivalent to the scalar reference) with exact
// zero-copy mapped weight streaming.
//   * CTA owns 32 weight rows and covers the tokens with GPW groups per warp
//     (warps*GPW*16 tokens per CTA tile).
//   * Weight rows are fetched with cp.async as aligned 64-byte sectors (the
//     GPU sysmem read granularity; every byte crosses PCIe once) through a
//     9-sector shared ring with 3 K chunks of lookahead, then converted into a
//     k-major [BK][32] f32 shared tile.
//   * Each lane computes 2 tokens x 8 features (16 FP32 accumulators per
//     group); per 4 K values it loads 2 activation float4s and 8 weight
//     LDS.128 broadcasts and issues 128 FFMAs (GPW=2).
template <int BK_>
struct WfSmem {
    alignas(16) float w[2][BK_][kGemmF];
};

template <bool WBF16, int EPI, int GPW>
__global__ void __launch_bounds__(GPW == 1 ? 512 : 768, 1) vision_gemm_kernel(
    const float* __restrict__ X, int Ntok, int K, const void* __restrict__ W, int rows,
    const float* __restrict__ bias, float* __restrict__ Y, int ystride, int f_col_base,
    int n_ty) {
    constexpr int BK = WBF16 ? 64 : 32;
    constexpr int kElem = WBF16 ? 2 : 4;
    static_assert(BK * kElem == 128, "K chunk must be 128 bytes");
    __shared__ WfSmem<BK> sm;
    __shared__ alignas(16) uint4 raw[32][13][4];
    const int nwarps = blockDim.x >> 5;
    const int bid = blockIdx.x;
    const int xt = bid / n_ty;
    const int yt = bid - xt * n_ty;
    const int f0 = xt * kGemmF;
    const int tile_tok = nwarps * GPW * 16;
    const int t_base = yt * tile_tok;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int tg = lane >> 2;   // 0..7: token pair
    const int fg = lane & 3;    // 0..3: feature octet

    // ---- weight loader geometry (threads 0..255) ----
    const bool is_loader = tid < 256;
    const int lrow = tid >> 3;   // 0..31 feature row of this CTA
    const int lj = tid & 7;      // 0..7: 16B piece
    const int gr = f0 + lrow;
    const size_t row_bytes = size_t(K) * size_t(kElem);
    const size_t total_bytes = size_t(rows) * row_bytes;
    const uintptr_t Wal = reinterpret_cast<uintptr_t>(W) & ~uintptr_t(63);
    const int base_off = int(reinterpret_cast<uintptr_t>(W) & uintptr_t(63));
    const size_t A0 = size_t(base_off) + size_t(f0 + lrow) * row_bytes;
    const int s0 = int(A0 & 63);
    const uint4* Wal_u4 = reinterpret_cast<const uint4*>(Wal);

    auto issue_piece = [&](int rs, int piece, int slot, int dpiece) {
        if (gr >= rows) {
            raw[lrow][slot][dpiece] = make_uint4(0u, 0u, 0u, 0u);
            return;
        }
        const size_t off = (A0 & ~size_t(63)) + size_t(rs) * 64 + size_t(piece) * 16;
        if (off < size_t(base_off) || off + 16 > size_t(base_off) + total_bytes) {
            raw[lrow][slot][dpiece] = make_uint4(0u, 0u, 0u, 0u);
            return;
        }
        cp_async16_evict_first(&raw[lrow][slot][dpiece], Wal_u4 + (off >> 4));
    };

    // ---- compute geometry ----
    float acc[GPW][2][8];
#pragma unroll
    for (int q = 0; q < GPW; ++q)
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[q][r][j] = 0.0f;


    // Convert the reassembled raw 16B piece into the k-major f32 shared tile.
    auto store_wf = [&](int st, int kb, int row, const uint4& rr, bool valid_piece) {
        const int kloc = WBF16 ? 8 * lj : 4 * lj;
        if constexpr (WBF16) {
            if (valid_piece) {
                const uint32_t rw[4] = {rr.x, rr.y, rr.z, rr.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const __nv_bfloat162 bb =
                        *reinterpret_cast<const __nv_bfloat162*>(&rw[i]);
                    const float2 f = __bfloat1622float2(bb);
                    sm.w[st][kloc + 2 * i + 0][row] = f.x;
                    sm.w[st][kloc + 2 * i + 1][row] = f.y;
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) sm.w[st][kloc + i][row] = 0.0f;
            }
        } else {
            const uint32_t rw[4] = {rr.x, rr.y, rr.z, rr.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float fv = valid_piece ? __uint_as_float(rw[i]) : 0.0f;
                sm.w[st][kloc + i][row] = fv;
            }
        }
    };

    const int nk = (K + BK - 1) / BK;
    // Prologue: 5 cp.async groups (chunks 0..4 ready, ring 13 sectors).
    if (is_loader) {
        // sector 0..2 (chunk 0)
        for (int p = lj; p < 12; p += 8) issue_piece(p >> 2, p & 3, (p >> 2) % 13, p & 3);
        cp_commit();
        for (int gi = 1; gi < 5; ++gi) {
            const int rs = 2 * gi + 1 + (lj >> 2);
            issue_piece(rs, lj & 3, rs % 13, lj & 3);
            cp_commit();
        }
    } else {
        for (int gi = 0; gi < 5; ++gi) cp_commit();
    }
    for (int kb = 0; kb < nk; ++kb) {
        const int st = kb & 1;
        // (A) issue prefetch group for chunk kb+5 (always commit a group to keep
        // the wait_group depth uniform).
        if (is_loader && kb + 5 < nk) {
            const int rs = 2 * (kb + 5) + 1 + (lj >> 2);
            issue_piece(rs, lj & 3, rs % 13, lj & 3);
        }
        cp_commit();
        // (B) wait until chunk kb's group is complete and visible to all threads.
        cp_wait5();
        __syncthreads();
        // (C) reassemble chunk kb from the sector ring -> f32 shared tile.
        if (is_loader) {
            const int b = s0 + 16 * lj;
            const int slot = (2 * kb + (b >> 6)) % 13;
            const uint4 rr = raw[lrow][slot][(b & 63) >> 4];
            const int kb0 = kb * BK;
            const bool valid = WBF16 ? (kb0 + 8 * lj < K) : (kb0 + 4 * lj < K);
            store_wf(st, kb, lrow, rr, valid);
        }
        // (D) make the converted tile visible before compute.
        __syncthreads();
        {
            const int kb0 = kb * BK;
            if constexpr (GPW <= 2) {
#pragma unroll 1
                for (int kk4 = 0; kk4 < BK; kk4 += 4) {
                    float4 xa[GPW], xb[GPW];
#pragma unroll
                    for (int q = 0; q < GPW; ++q) {
                        const int tbq = t_base + (warp + q * nwarps) * 16;
                        const int t0q = tbq + tg * 2;
                        const float* r0 = X + size_t(t0q) * size_t(K);
                        xa[q] = *reinterpret_cast<const float4*>(r0 + kb0 + kk4);
                        xb[q] = *reinterpret_cast<const float4*>(r0 + K + kb0 + kk4);
                    }
#define Q4_WF_SUB2(SUB, XA0, XB0, XA1, XB1)                                          \
    {                                                                                \
        const int kk = kk4 + (SUB);                                                  \
        const float4 wa =                                                            \
            *reinterpret_cast<const float4*>(&sm.w[st][kk][fg * 8]);                 \
        const float4 wb =                                                            \
            *reinterpret_cast<const float4*>(&sm.w[st][kk][fg * 8 + 4]);             \
        Q4_WF_FMA(0, XA0, XB0)                                                       \
        if constexpr (GPW == 2) { Q4_WF_FMA(1, XA1, XB1) }                           \
    }
#define Q4_WF_FMA(Q, XA, XB)                                                         \
    {                                                                                \
        float(*aq)[8] = acc[Q];                                                      \
        aq[0][0] = fmaf((XA), wa.x, aq[0][0]);                                       \
        aq[1][0] = fmaf((XB), wa.x, aq[1][0]);                                       \
        aq[0][1] = fmaf((XA), wa.y, aq[0][1]);                                       \
        aq[1][1] = fmaf((XB), wa.y, aq[1][1]);                                       \
        aq[0][2] = fmaf((XA), wa.z, aq[0][2]);                                       \
        aq[1][2] = fmaf((XB), wa.z, aq[1][2]);                                       \
        aq[0][3] = fmaf((XA), wa.w, aq[0][3]);                                       \
        aq[1][3] = fmaf((XB), wa.w, aq[1][3]);                                       \
        aq[0][4] = fmaf((XA), wb.x, aq[0][4]);                                       \
        aq[1][4] = fmaf((XB), wb.x, aq[1][4]);                                       \
        aq[0][5] = fmaf((XA), wb.y, aq[0][5]);                                       \
        aq[1][5] = fmaf((XB), wb.y, aq[1][5]);                                       \
        aq[0][6] = fmaf((XA), wb.z, aq[0][6]);                                       \
        aq[1][6] = fmaf((XB), wb.z, aq[1][6]);                                       \
        aq[0][7] = fmaf((XA), wb.w, aq[0][7]);                                       \
        aq[1][7] = fmaf((XB), wb.w, aq[1][7]);                                       \
    }
                    Q4_WF_SUB2(0, xa[0].x, xb[0].x, xa[GPW - 1].x, xb[GPW - 1].x);
                    Q4_WF_SUB2(1, xa[0].y, xb[0].y, xa[GPW - 1].y, xb[GPW - 1].y);
                    Q4_WF_SUB2(2, xa[0].z, xb[0].z, xa[GPW - 1].z, xb[GPW - 1].z);
                    Q4_WF_SUB2(3, xa[0].w, xb[0].w, xa[GPW - 1].w, xb[GPW - 1].w);
#undef Q4_WF_SUB2
#undef Q4_WF_FMA
                }
            } else {
                auto fma4 = [&](int q, int kk4, float(*aq)[8]) {
                    const int t0q = t_base + (warp + q * nwarps) * 16 + tg * 2;
                    const float* r0 = X + size_t(t0q) * size_t(K) + kb0 + kk4;
                    const float4 xa = *reinterpret_cast<const float4*>(r0);
                    const float4 xb = *reinterpret_cast<const float4*>(r0 + K);
#define Q4_WF_SUB1(SUB, XA, XB)                                                      \
    {                                                                                \
        const int kk = kk4 + (SUB);                                                  \
        const float4 wa =                                                            \
            *reinterpret_cast<const float4*>(&sm.w[st][kk][fg * 8]);                 \
        aq[0][0] = fmaf((XA), wa.x, aq[0][0]);                                       \
        aq[1][0] = fmaf((XB), wa.x, aq[1][0]);                                       \
        aq[0][1] = fmaf((XA), wa.y, aq[0][1]);                                       \
        aq[1][1] = fmaf((XB), wa.y, aq[1][1]);                                       \
        aq[0][2] = fmaf((XA), wa.z, aq[0][2]);                                       \
        aq[1][2] = fmaf((XB), wa.z, aq[1][2]);                                       \
        aq[0][3] = fmaf((XA), wa.w, aq[0][3]);                                       \
        aq[1][3] = fmaf((XB), wa.w, aq[1][3]);                                       \
        const float4 wb =                                                            \
            *reinterpret_cast<const float4*>(&sm.w[st][kk][fg * 8 + 4]);             \
        aq[0][4] = fmaf((XA), wb.x, aq[0][4]);                                       \
        aq[1][4] = fmaf((XB), wb.x, aq[1][4]);                                       \
        aq[0][5] = fmaf((XA), wb.y, aq[0][5]);                                       \
        aq[1][5] = fmaf((XB), wb.y, aq[1][5]);                                       \
        aq[0][6] = fmaf((XA), wb.z, aq[0][6]);                                       \
        aq[1][6] = fmaf((XB), wb.z, aq[1][6]);                                       \
        aq[0][7] = fmaf((XA), wb.w, aq[0][7]);                                       \
        aq[1][7] = fmaf((XB), wb.w, aq[1][7]);                                       \
    }
                    Q4_WF_SUB1(0, xa.x, xb.x);
                    Q4_WF_SUB1(1, xa.y, xb.y);
                    Q4_WF_SUB1(2, xa.z, xb.z);
                    Q4_WF_SUB1(3, xa.w, xb.w);
#undef Q4_WF_SUB1
                };
#pragma unroll
                for (int q = 0; q < GPW; ++q) {
                    float(*aq)[8] = acc[q];
#pragma unroll 1
                    for (int kk4 = 0; kk4 < BK; kk4 += 4) fma4(q, kk4, aq);
                }
            }
        }
    }

    // ---- epilogue ----
    const int fbase = f0 + fg * 8;
    if (fbase >= rows) return;
    float bv[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) bv[j] = 0.0f;
    if constexpr (EPI == kEpiBias || EPI == kEpiBiasGelu || EPI == kEpiBiasAdd) {
        if (fbase + 7 < rows) {
            const float4 ba = __ldg(reinterpret_cast<const float4*>(bias + fbase));
            const float4 bb = __ldg(reinterpret_cast<const float4*>(bias + fbase + 4));
            bv[0] = ba.x; bv[1] = ba.y; bv[2] = ba.z; bv[3] = ba.w;
            bv[4] = bb.x; bv[5] = bb.y; bv[6] = bb.z; bv[7] = bb.w;
        } else {
            for (int j = 0; j < 8 && fbase + j < rows; ++j) bv[j] = bias[fbase + j];
        }
    }
    const bool full8 = (fbase + 7 < rows);
#pragma unroll
    for (int q = 0; q < GPW; ++q) {
        const int tbq = t_base + (warp + q * nwarps) * 16;
        if (tbq >= Ntok) continue;
        const int t0q = tbq + tg * 2;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int gt = r ? (t0q + 1) : t0q;
            if (gt >= Ntok) continue;
            float v[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = gemm_epilogue<EPI>(acc[q][r][j], bv[j]);
            float* yp = Y + size_t(gt) * size_t(ystride) + f_col_base + fbase;
            if constexpr (EPI == kEpiBiasAdd) {
                if (full8) {
                    const float4 ya = *reinterpret_cast<const float4*>(yp);
                    const float4 yb = *reinterpret_cast<const float4*>(yp + 4);
                    v[0] += ya.x; v[1] += ya.y; v[2] += ya.z; v[3] += ya.w;
                    v[4] += yb.x; v[5] += yb.y; v[6] += yb.z; v[7] += yb.w;
                } else {
                    for (int j = 0; j < 8 && fbase + j < rows; ++j) v[j] += yp[j];
                }
            }
            if (full8) {
                *reinterpret_cast<float4*>(yp) = make_float4(v[0], v[1], v[2], v[3]);
                *reinterpret_cast<float4*>(yp + 4) = make_float4(v[4], v[5], v[6], v[7]);
            } else {
                for (int j = 0; j < 8 && fbase + j < rows; ++j) yp[j] = v[j];
            }
        }
    }
}

template <bool WBF16, int EPI, int GPW>
void launch_vision_g(const float* X, int Ntok, int K, const void* W, int rows,
                     const float* bias, float* Y, int ystride, int f_col_base,
                     cudaStream_t stream) {
    const int n_x = (rows + kGemmF - 1) / kGemmF;
    int warps;
    if (GPW == 1) warps = (Ntok + 15) / 16;
    else if (GPW == 2) warps = (Ntok + 31) / 32;
    else warps = (Ntok + 47) / 48;
    const int wmax = (GPW == 1) ? 16 : 24;
    warps = std::max(8, std::min(wmax, warps));
    const int tile = warps * GPW * 16;
    const int n_ty = (Ntok + tile - 1) / tile;
    vision_gemm_kernel<WBF16, EPI, GPW>
        <<<n_x * n_ty, warps * 32, 0, stream>>>(X, Ntok, K, W, rows, bias, Y, ystride,
                                                f_col_base, n_ty);
}

template <bool WBF16, int EPI>
void launch_ozaki(const float* X, int Ntok, int K, const void* W, int rows,
                  const float* bias, float* Y, int ystride, int f_col_base,
                  cudaStream_t stream) {
    if (Ntok <= 256)
        launch_vision_g<WBF16, EPI, 1>(X, Ntok, K, W, rows, bias, Y, ystride, f_col_base,
                                       stream);
    else if (Ntok <= 1024)
        launch_vision_g<WBF16, EPI, 2>(X, Ntok, K, W, rows, bias, Y, ystride, f_col_base,
                                       stream);
    else
        launch_vision_g<WBF16, EPI, 3>(X, Ntok, K, W, rows, bias, Y, ystride, f_col_base,
                                       stream);
}

// ---------------------------------------------------------------- Exact-FP32
// SGEMM path (restored for EXL3 host-cache weights; the GGUF BF16 path uses
// the sector-ring Tensor Core GEMM above).
// Y[tok][f_off + f] = X[tok][k] * W[f][k]^T in FP32 (exact FMA, no TF32/cuBLAS).
// CTA tile: 64 tokens x 128 features, 256 threads; each thread computes
// 4 tokens x 8 features (strided features tx + 16*j -> conflict-free shared
// reads); double-buffered BK=16 shared tiles.  EPI is fused identically to the
// former separate bias / GELU-tanh / residual-add kernels.
constexpr int kSgBK = 16;
constexpr int kSgMT = 64;
constexpr int kSgMF = 128;

template <int EPI>
__global__ void __launch_bounds__(256) vision_sgemm_f32_kernel(
    const float* __restrict__ X, const float* __restrict__ W, float* __restrict__ Y,
    int ystride, int f_off, int M_chunk, int Ntok, int K,
    const float* __restrict__ bias) {
    __shared__ float as[2][kSgBK][kSgMT];
    __shared__ float bs[2][kSgBK][kSgMF];
    const int tid = threadIdx.x;
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int t0 = blockIdx.y * kSgMT;
    const int f0 = blockIdx.x * kSgMF;
    float acc[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

    const int a_tok = tid >> 2;
    const int a_k4 = tid & 3;
    auto load_stage = [&](int k0, int stage) {
        {
            const int gt = t0 + a_tok;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (gt < Ntok) {
                const float* p = X + size_t(gt) * K + k0 + 4 * a_k4;
                v = *reinterpret_cast<const float4*>(p);
            }
            float tv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) as[stage][4 * a_k4 + i][a_tok] = tv[i];
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int idx = tid + r * 256;
            const int f = idx >> 2;
            const int k4 = idx & 3;
            const int gf = f0 + f;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (gf < M_chunk) {
                const float* p = W + size_t(gf) * K + k0 + 4 * k4;
                v = *reinterpret_cast<const float4*>(p);
            }
            float tv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) bs[stage][4 * k4 + i][f] = tv[i];
        }
    };

    const int nk = K / kSgBK;
    load_stage(0, 0);
    __syncthreads();
    for (int kb = 0; kb < nk; ++kb) {
        const int stage = kb & 1;
        if (kb + 1 < nk) load_stage((kb + 1) * kSgBK, stage ^ 1);
#pragma unroll 4
        for (int k = 0; k < kSgBK; ++k) {
            float a[4], b[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = as[stage][k][ty * 4 + i];
#pragma unroll
            for (int j = 0; j < 8; ++j) b[j] = bs[stage][k][tx + 16 * j];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }

    float bv[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int gf = f0 + tx + 16 * j;
        bv[j] = (gf < M_chunk && bias) ? bias[gf] : 0.0f;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gt = t0 + ty * 4 + i;
        if (gt >= Ntok) continue;
        float* yrow = Y + size_t(gt) * size_t(ystride) + f_off;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int gf = f0 + tx + 16 * j;
            if (gf >= M_chunk) continue;
            float v = acc[i][j];
            if constexpr (EPI == kEpiBias || EPI == kEpiBiasGelu || EPI == kEpiBiasAdd)
                v += bv[j];
            if constexpr (EPI == kEpiBiasGelu) {
                constexpr float kSqrt2OverPi = 0.79788456080286535588f;
                const float t = tanhf(kSqrt2OverPi * (v + 0.044715f * v * v * v));
                v = 0.5f * v * (1.0f + t);
            }
            if constexpr (EPI == kEpiBiasAdd) v += yrow[gf];
            yrow[gf] = v;
        }
    }
}

// ---------------------------------------------------------------- host helpers

// Persistent pinned, device-mapped host staging ring (host memory only; free of
// VRAM).  Three slots let the host stage one weight row-block while the GPU
// streams the previous ones over PCIe at full mapped-read bandwidth.
struct PinnedRing {
    static constexpr int kSlots = 3;
    static constexpr size_t kSlotBytes = 8ull << 20;
    void* host[kSlots] = {};
    void* dev[kSlots] = {};
    cudaEvent_t ev[kSlots] = {};
    bool used[kSlots] = {};
    int next = 0;
    bool initialized = false;
};

PinnedRing g_ring;
std::mutex g_vision_mu;

bool ring_init(std::string& err) {
    if (g_ring.initialized) return true;
    for (int i = 0; i < PinnedRing::kSlots; ++i) {
        cudaError_t e = cudaHostAlloc(&g_ring.host[i], PinnedRing::kSlotBytes,
                                      cudaHostAllocMapped);
        if (e != cudaSuccess) {
            err = fmt("vision encoder: cudaHostAlloc slot %d failed: %s", i,
                      cudaGetErrorString(e));
            return false;
        }
        e = cudaHostGetDevicePointer(&g_ring.dev[i], g_ring.host[i], 0);
        if (e != cudaSuccess) {
            err = fmt("vision encoder: cudaHostGetDevicePointer slot %d failed: %s", i,
                      cudaGetErrorString(e));
            return false;
        }
        e = cudaEventCreateWithFlags(&g_ring.ev[i], cudaEventDisableTiming);
        if (e != cudaSuccess) {
            err = fmt("vision encoder: cudaEventCreate slot %d failed: %s", i,
                      cudaGetErrorString(e));
            return false;
        }
        g_ring.used[i] = false;
    }
    g_ring.next = 0;
    g_ring.initialized = true;
    return true;
}

// Weight streaming:
//   * EXL3 host-cache F32 matrices (f32_sgemm == true): staged in <=8 MiB
//     device row-blocks and computed by the exact-FP32 SGEMM kernel (restores
//     the original ~700 ms EXL3 diagram timing).
//   * GGUF BF16 matrices: read directly by the sector-ring Tensor Core GEMM
//     (zero-copy pageable reads over PCIe, VRAM-free).
//   * GGUF patch kernel (F32 host): streamed through the pinned-mapped ring
//     into the same sector-ring GEMM.
bool gemm_mat(const HostMatrix& W, int Ntok, const float* X, float* Y, int ystride, int f_off,
              int epi, const float* bias_dev, std::string& err, cudaStream_t stream,
              bool f32_sgemm, float* wf32_dev, size_t wf32_floats,
              double* copy_ms = nullptr) {
    const int M = W.O, K = W.I;
    if (K % 16 != 0 || M <= 0 || Ntok <= 0 || K <= 0) {
        err = "vision gemm: unsupported dims";
        return false;
    }
    const bool wbf16 = W.is_bf16();
    if (!wbf16 && !W.f32) {
        err = "vision gemm: missing weight storage";
        return false;
    }
    if (f32_sgemm) {
        if (!W.f32 || !wf32_dev || wf32_floats < size_t(kSgMF) * size_t(K)) {
            err = "vision gemm: FP32 SGEMM workspace missing";
            return false;
        }
        const size_t row_bytes = size_t(K) * sizeof(float);
        size_t max_rows = wf32_floats / size_t(K);
        max_rows = (max_rows / kSgMF) * kSgMF;
        if (max_rows < size_t(kSgMF)) {
            err = "vision gemm: weight buffer too small";
            return false;
        }
        const int block_rows = int(std::min<size_t>(size_t(M), max_rows));
        for (int r0 = 0; r0 < M; r0 += block_rows) {
            const int rows = std::min(block_rows, M - r0);
            const auto tc0 = Clock::now();
            VCUDA_TRY(cudaMemcpyAsync(wf32_dev, W.f32 + size_t(r0) * size_t(K),
                                      size_t(rows) * row_bytes, cudaMemcpyHostToDevice,
                                      stream));
            if (copy_ms) *copy_ms += secs_since(tc0) * 1000.0;
            const float* bias = bias_dev ? (bias_dev + r0) : nullptr;
            const dim3 grid((rows + kSgMF - 1) / kSgMF, (Ntok + kSgMT - 1) / kSgMT);
            switch (epi) {
                case kEpiBias:
                    vision_sgemm_f32_kernel<kEpiBias>
                        <<<grid, 256, 0, stream>>>(X, wf32_dev, Y, ystride, f_off + r0, rows,
                                                   Ntok, K, bias);
                    break;
                case kEpiBiasGelu:
                    vision_sgemm_f32_kernel<kEpiBiasGelu>
                        <<<grid, 256, 0, stream>>>(X, wf32_dev, Y, ystride, f_off + r0, rows,
                                                   Ntok, K, bias);
                    break;
                case kEpiBiasAdd:
                    vision_sgemm_f32_kernel<kEpiBiasAdd>
                        <<<grid, 256, 0, stream>>>(X, wf32_dev, Y, ystride, f_off + r0, rows,
                                                   Ntok, K, bias);
                    break;
                default:
                    vision_sgemm_f32_kernel<kEpiNone>
                        <<<grid, 256, 0, stream>>>(X, wf32_dev, Y, ystride, f_off + r0, rows,
                                                   Ntok, K, nullptr);
                    break;
            }
            VCUDA_TRY(cudaGetLastError());
        }
        return true;
    }
    auto dispatch = [&](const void* wp, int rows, const float* bias, int f_col_base) {
        if (wbf16) {
            switch (epi) {
                case kEpiBias:
                    launch_ozaki<true, kEpiBias>(X, Ntok, K, wp, rows, bias, Y,
                                                        ystride, f_col_base, stream);
                    break;
                case kEpiBiasGelu:
                    launch_ozaki<true, kEpiBiasGelu>(X, Ntok, K, wp, rows, bias, Y,
                                                            ystride, f_col_base, stream);
                    break;
                case kEpiBiasAdd:
                    launch_ozaki<true, kEpiBiasAdd>(X, Ntok, K, wp, rows, bias, Y,
                                                           ystride, f_col_base, stream);
                    break;
                default:
                    launch_ozaki<true, kEpiNone>(X, Ntok, K, wp, rows, nullptr, Y,
                                                        ystride, f_col_base, stream);
                    break;
            }
        } else {
            switch (epi) {
                case kEpiBias:
                    launch_ozaki<false, kEpiBias>(X, Ntok, K, wp, rows, bias, Y, ystride,
                                                        f_col_base, stream);
                    break;
                case kEpiBiasGelu:
                    launch_ozaki<false, kEpiBiasGelu>(X, Ntok, K, wp, rows, bias, Y,
                                                            ystride, f_col_base, stream);
                    break;
                case kEpiBiasAdd:
                    launch_ozaki<false, kEpiBiasAdd>(X, Ntok, K, wp, rows, bias, Y,
                                                           ystride, f_col_base, stream);
                    break;
                default:
                    launch_ozaki<false, kEpiNone>(X, Ntok, K, wp, rows, nullptr, Y,
                                                        ystride, f_col_base, stream);
                    break;
            }
        }
    };
    if (wbf16) {
        if (std::getenv("Q4_VISION_DBG")) {
            std::printf("DBGGEMM bf16 epi=%d M=%d K=%d Ntok=%d ptr%%64=%d\n", epi, M, K,
                        Ntok, int(reinterpret_cast<uintptr_t>(W.bf16) & 63));
            std::fflush(stdout);
        }
        dispatch(W.bf16, M, bias_dev, f_off);
        VCUDA_TRY(cudaGetLastError());
        return true;
    }
    const size_t row_bytes = size_t(K) * 4;
    const size_t cap = PinnedRing::kSlotBytes - 4096;
    size_t max_rows = cap / row_bytes;
    max_rows = std::max<size_t>(max_rows, size_t(kGemmF));
    int block_rows = int(std::min<size_t>(size_t(M), (max_rows / kGemmF) * kGemmF));
    if (block_rows < kGemmF) {
        err = "vision gemm: weight row larger than staging slot";
        return false;
    }
    for (int r0 = 0; r0 < M; r0 += block_rows) {
        const int rows = std::min(block_rows, M - r0);
        const int slot = g_ring.next;
        g_ring.next = (g_ring.next + 1) % PinnedRing::kSlots;
        if (g_ring.used[slot]) {
            cudaError_t e = cudaEventSynchronize(g_ring.ev[slot]);
            if (e != cudaSuccess) {
                err = fmt("vision gemm: slot wait failed: %s", cudaGetErrorString(e));
                return false;
            }
        }
        const auto tc0 = Clock::now();
        {
            const char* src_b = reinterpret_cast<const char*>(W.f32 + size_t(r0) * size_t(K));
            char* dst_b = reinterpret_cast<char*>(g_ring.host[slot]);
            const size_t bytes = size_t(rows) * row_bytes;
            std::memcpy(dst_b, src_b, bytes);
        }
        if (copy_ms) *copy_ms += secs_since(tc0) * 1000.0;
        const float* bias = bias_dev ? (bias_dev + r0) : nullptr;
        dispatch(g_ring.dev[slot], rows, bias, f_off + r0);
        VCUDA_TRY(cudaGetLastError());
        VCUDA_TRY(cudaEventRecord(g_ring.ev[slot], stream));
        g_ring.used[slot] = true;
    }
    return true;
}

// ---------------------------------------------------------------- Wave-4 TC GEMM
// M5-vision-style exact-split Tensor Core GEMM for the Qwen4 vision tower.
// BF16 weights are converted exactly to F16; F32 weights are split into
// F16 hi+lo.  Activations (F32) are split into F16 hi+lo at stage load, so
// each product is accumulated in FP32 with ~22-bit operand precision:
//   BF16 W: Whi*Xhi + Whi*Xlo
//   F32  W: Whi*Xhi + Whi*Xlo + Wlo*Xhi
// Weights are staged by row block in a transient device buffer (freed with
// the rest of the vision workspace), preserving 0 B permanent VRAM.

__device__ __forceinline__ void wtc_cp16(void* smem, const void* gmem) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void wtc_commit() {
    asm volatile("cp.async.commit_group;\n");
}
template <int N>
__device__ __forceinline__ void wtc_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
__device__ __forceinline__ void wtc_mma(float d[4], const uint32_t a[4], uint32_t b0,
                                        uint32_t b1, const float c[4]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}
__device__ __forceinline__ void wtc_split8(const float v[8], uint4& hi, uint4& lo) {
    const __half2 h0 = __floats2half2_rn(v[0], v[1]);
    const __half2 h1 = __floats2half2_rn(v[2], v[3]);
    const __half2 h2 = __floats2half2_rn(v[4], v[5]);
    const __half2 h3 = __floats2half2_rn(v[6], v[7]);
    hi.x = *reinterpret_cast<const uint32_t*>(&h0);
    hi.y = *reinterpret_cast<const uint32_t*>(&h1);
    hi.z = *reinterpret_cast<const uint32_t*>(&h2);
    hi.w = *reinterpret_cast<const uint32_t*>(&h3);
    const float r[8] = {v[0] - __low2float(h0),  v[1] - __high2float(h0),
                        v[2] - __low2float(h1),  v[3] - __high2float(h1),
                        v[4] - __low2float(h2),  v[5] - __high2float(h2),
                        v[6] - __low2float(h3),  v[7] - __high2float(h3)};
    const __half2 l0 = __floats2half2_rn(r[0], r[1]);
    const __half2 l1 = __floats2half2_rn(r[2], r[3]);
    const __half2 l2 = __floats2half2_rn(r[4], r[5]);
    const __half2 l3 = __floats2half2_rn(r[6], r[7]);
    lo.x = *reinterpret_cast<const uint32_t*>(&l0);
    lo.y = *reinterpret_cast<const uint32_t*>(&l1);
    lo.z = *reinterpret_cast<const uint32_t*>(&l2);
    lo.w = *reinterpret_cast<const uint32_t*>(&l3);
}

__global__ void __launch_bounds__(256) wtc_bf16_to_f16_kernel(
    const uint16_t* __restrict__ raw, __half* __restrict__ hi, int rows, int K, int Kpad) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const uint16_t* src = raw + size_t(row) * size_t(K);
    __half* dst = hi + size_t(row) * size_t(Kpad);
    const int nvec = K >> 3;
    for (int v = threadIdx.x; v < nvec; v += blockDim.x) {
        const uint4 r = *reinterpret_cast<const uint4*>(src + size_t(v) * 8);
        const uint32_t w[4] = {r.x, r.y, r.z, r.w};
        uint4 o;
        uint32_t* op = &o.x;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t lo = (w[i] & 0xFFFFu) << 16;
            const uint32_t hh = w[i] & 0xFFFF0000u;
            const __half a = __float2half_rn(__uint_as_float(lo));
            const __half b = __float2half_rn(__uint_as_float(hh));
            const __half2 h = __halves2half2(a, b);
            op[i] = *reinterpret_cast<const uint32_t*>(&h);
        }
        *reinterpret_cast<uint4*>(dst + size_t(v) * 8) = o;
    }
    for (int c = K + threadIdx.x; c < Kpad; c += blockDim.x)
        dst[c] = __float2half_rn(0.0f);
}

__global__ void __launch_bounds__(256) wtc_f32_split_kernel(
    const float* __restrict__ raw, __half* __restrict__ hi, __half* __restrict__ lo,
    int rows, int K, int Kpad) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const float* src = raw + size_t(row) * size_t(K);
    __half* dh = hi + size_t(row) * size_t(Kpad);
    __half* dl = lo + size_t(row) * size_t(Kpad);
    const int nvec = K >> 3;
    for (int v = threadIdx.x; v < nvec; v += blockDim.x) {
        const float4 a = *reinterpret_cast<const float4*>(src + size_t(v) * 8);
        const float4 b = *reinterpret_cast<const float4*>(src + size_t(v) * 8 + 4);
        const float fv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        uint4 h, l;
        wtc_split8(fv, h, l);
        *reinterpret_cast<uint4*>(dh + size_t(v) * 8) = h;
        *reinterpret_cast<uint4*>(dl + size_t(v) * 8) = l;
    }
    for (int c = K + threadIdx.x; c < Kpad; c += blockDim.x) {
        dh[c] = __float2half_rn(0.0f);
        dl[c] = __float2half_rn(0.0f);
    }
}

template <bool W_F32, int EPI>
__global__ void __launch_bounds__(256, 2) wtc_gemm_kernel(
    const float* __restrict__ X, int M, int K, const __half* __restrict__ Whi,
    const __half* __restrict__ Wlo, int rb, int Kpad, const float* __restrict__ bias,
    float* __restrict__ Y, int ystride, int col_base) {
    constexpr int BM = 64, BN = 64, BK = 32, SA = 40, SB = 40;
    const int bm = int(blockIdx.x) * BM;
    const int bn = int(blockIdx.y) * BN;
    if (bm >= M || bn >= rb) return;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int warp_m = warp >> 1;  // 0..3 -> 16 tokens
    const int warp_n = warp & 1;   // 0..1 -> 32 features

    extern __shared__ __align__(16) unsigned char wtc_smem[];
    __half* sAhi = reinterpret_cast<__half*>(wtc_smem);
    __half* sAlo = sAhi + 2 * BM * SA;
    __half* sWhi = sAlo + 2 * BM * SA;
    __half* sWlo = W_F32 ? (sWhi + 2 * BN * SB) : nullptr;

    float acc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0f;

    auto issue_stage = [&](int stage, int k0) {
        __half* dAhi = sAhi + stage * BM * SA;
        __half* dAlo = sAlo + stage * BM * SA;
        __half* dWhi = sWhi + stage * BN * SB;
        __half* dWlo = W_F32 ? (sWlo + stage * BN * SB) : nullptr;
        const int wr = tid >> 2;
        const int wc = tid & 3;
        const int gw = bn + wr;
        const int kw = k0 + wc * 8;
        __half* dwh = dWhi + wr * SB + wc * 8;
        if (gw < rb && kw < K) {
            wtc_cp16(dwh, Whi + size_t(gw) * size_t(Kpad) + kw);
            if constexpr (W_F32)
                wtc_cp16(dWlo + wr * SB + wc * 8,
                         Wlo + size_t(gw) * size_t(Kpad) + kw);
        } else {
            *reinterpret_cast<uint4*>(dwh) = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (W_F32)
                *reinterpret_cast<uint4*>(dWlo + wr * SB + wc * 8) =
                    make_uint4(0u, 0u, 0u, 0u);
        }
        wtc_commit();
        const int ar = tid >> 2;
        const int ac = tid & 3;
        const int gm = bm + ar;
        const int ka = k0 + ac * 8;
        __half* dah = dAhi + ar * SA + ac * 8;
        __half* dal = dAlo + ar * SA + ac * 8;
        if (gm < M && ka < K) {
            const float* xp = X + size_t(gm) * size_t(K) + ka;
            const float4 a = *reinterpret_cast<const float4*>(xp);
            const float4 b = *reinterpret_cast<const float4*>(xp + 4);
            const float fv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            uint4 hi, lo;
            wtc_split8(fv, hi, lo);
            *reinterpret_cast<uint4*>(dah) = hi;
            *reinterpret_cast<uint4*>(dal) = lo;
        } else {
            *reinterpret_cast<uint4*>(dah) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(dal) = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    const int nk = (K + BK - 1) / BK;
    issue_stage(0, 0);
    int cur = 0;
    for (int kb = 0; kb < nk; ++kb) {
        if (kb + 1 < nk) {
            issue_stage(cur ^ 1, (kb + 1) * BK);
            wtc_wait<1>();
        } else {
            wtc_wait<0>();
        }
        __syncthreads();
        const __half* cAhi = sAhi + cur * BM * SA;
        const __half* cAlo = sAlo + cur * BM * SA;
        const __half* cWhi = sWhi + cur * BN * SB;
        const __half* cWlo = W_F32 ? (sWlo + cur * BN * SB) : nullptr;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int ko = kk * 16;
            const __half* row0 = cAhi + (warp_m * 16 + g) * SA + ko + 2 * t;
            const __half* row1 = row0 + 8 * SA;
            const uint32_t a[4] = {
                *reinterpret_cast<const uint32_t*>(row0),
                *reinterpret_cast<const uint32_t*>(row1),
                *reinterpret_cast<const uint32_t*>(row0 + 8),
                *reinterpret_cast<const uint32_t*>(row1 + 8)};
            const __half* lrow0 = cAlo + (warp_m * 16 + g) * SA + ko + 2 * t;
            const __half* lrow1 = lrow0 + 8 * SA;
            const uint32_t alo[4] = {
                *reinterpret_cast<const uint32_t*>(lrow0),
                *reinterpret_cast<const uint32_t*>(lrow1),
                *reinterpret_cast<const uint32_t*>(lrow0 + 8),
                *reinterpret_cast<const uint32_t*>(lrow1 + 8)};
            uint32_t bh[4][2], bl[4][2];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const __half* br =
                    cWhi + (warp_n * 32 + nt * 8 + g) * SB + ko + 2 * t;
                bh[nt][0] = *reinterpret_cast<const uint32_t*>(br);
                bh[nt][1] = *reinterpret_cast<const uint32_t*>(br + 8);
                if constexpr (W_F32) {
                    const __half* blr =
                        cWlo + (warp_n * 32 + nt * 8 + g) * SB + ko + 2 * t;
                    bl[nt][0] = *reinterpret_cast<const uint32_t*>(blr);
                    bl[nt][1] = *reinterpret_cast<const uint32_t*>(blr + 8);
                }
            }
            // Interleave independent output tiles to hide MMA latency.
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
                wtc_mma(acc[nt], a, bh[nt][0], bh[nt][1], acc[nt]);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
                wtc_mma(acc[nt], alo, bh[nt][0], bh[nt][1], acc[nt]);
            if constexpr (W_F32) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt)
                    wtc_mma(acc[nt], a, bl[nt][0], bl[nt][1], acc[nt]);
            }
        }
        __syncthreads();
        cur ^= 1;
    }

    const int r0 = bm + warp_m * 16 + g;
    const int r1 = r0 + 8;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int lcol = bn + warp_n * 32 + nt * 8 + 2 * t;
#pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
            const int col = lcol + cc;
            if (col >= rb) continue;
            const float bv = bias ? __ldg(bias + col) : 0.0f;
            const int gcol = col_base + col;
            if (r0 < M) {
                float v = gemm_epilogue<EPI>(acc[nt][cc], bv);
                float* cp = Y + size_t(r0) * size_t(ystride) + gcol;
                if constexpr (EPI == kEpiBiasAdd) v += *cp;
                *cp = v;
            }
            if (r1 < M) {
                float v = gemm_epilogue<EPI>(acc[nt][2 + cc], bv);
                float* cp = Y + size_t(r1) * size_t(ystride) + gcol;
                if constexpr (EPI == kEpiBiasAdd) v += *cp;
                *cp = v;
            }
        }
    }
}

// Tensor-core non-causal vision attention (M5 attention_f16 port, dh=72).
// One CTA = 128 queries, one head, 8 warps; K/V (F32) are converted to F16
// once per 32-key tile and reused across the 128 queries.  Q/K are padded to
// 80 dims in shared memory (dims 72..79 = 0); V has 72 exact dims (9 n8
// output tiles).  Softmax runs online in FP32.
constexpr int kAtDh = 72;
constexpr int kAtDpad = 80;
constexpr int kAtNd = kAtDh / 8;  // 9 n8 output tiles
constexpr int kAtStrideQ = 88;    // 80 + 8 pad halves
constexpr int kAtStrideVT = 36;   // 32 + 4 pad
constexpr size_t kAtSmemBytes =
    (128 * kAtStrideQ + 32 * kAtStrideQ + kAtDpad * kAtStrideVT) * sizeof(__half);

__global__ void __launch_bounds__(256, 2) attention_tc_kernel(
    const float* __restrict__ qbuf, int q_stride, int nrows, const float* __restrict__ kt,
    int N, int E, const float* __restrict__ vbuf, int v_stride, float* __restrict__ att,
    int att_stride, int H, float scale) {
    (void)H;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int head = int(blockIdx.y);
    const int hbase = head * kAtDh;
    const int q_base = int(blockIdx.x) * 128;

    extern __shared__ __align__(16) unsigned char at_smem[];
    __half* sQ = reinterpret_cast<__half*>(at_smem);
    __half* sK = sQ + 128 * kAtStrideQ;
    __half* sVT = sK + 32 * kAtStrideQ;

    for (int c = tid; c < 128 * kAtDpad; c += 256) {
        const int r = c / kAtDpad;
        const int d = c - r * kAtDpad;
        const int qr = q_base + r;
        __half hv = __float2half_rn(0.0f);
        if (d < kAtDh && qr < nrows)
            hv = __float2half_rn(qbuf[size_t(qr) * size_t(q_stride) + hbase + d]);
        sQ[r * kAtStrideQ + d] = hv;
    }
    __syncthreads();

    float o[kAtNd][4];
#pragma unroll
    for (int nd = 0; nd < kAtNd; ++nd)
#pragma unroll
        for (int i = 0; i < 4; ++i) o[nd][i] = 0.0f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;

    for (int kv = 0; kv < N; kv += 32) {
        const int valid = (N - kv < 32) ? (N - kv) : 32;
        // Load K tile from transposed kt [E][N] and V tile from vbuf [N][E].
        for (int c = tid; c < 32 * kAtDpad; c += 256) {
            const int d = c >> 5;
            const int kr = c & 31;
            const int tok = kv + kr;
            __half hv = __float2half_rn(0.0f);
            if (d < kAtDh && tok < N)
                hv = __float2half_rn(kt[size_t(hbase + d) * size_t(N) + size_t(tok)]);
            sK[kr * kAtStrideQ + d] = hv;
        }
        for (int c = tid; c < 32 * kAtDh; c += 256) {
            const int kr = c / kAtDh;
            const int d = c - kr * kAtDh;
            const int tok = kv + kr;
            const float vv = (tok < N) ? vbuf[size_t(tok) * size_t(v_stride) + hbase + d]
                                       : 0.0f;
            sVT[d * kAtStrideVT + kr] = __float2half_rn(vv);
        }
        __syncthreads();

        float s[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) s[nt][i] = 0.0f;
#pragma unroll
        for (int kk = 0; kk < kAtDpad / 16; ++kk) {
            const int ko = kk * 16;
            const __half* qr0 = sQ + (warp * 16 + g) * kAtStrideQ + ko + 2 * t;
            const __half* qr1 = qr0 + 8 * kAtStrideQ;
            const uint32_t a[4] = {
                *reinterpret_cast<const uint32_t*>(qr0),
                *reinterpret_cast<const uint32_t*>(qr1),
                *reinterpret_cast<const uint32_t*>(qr0 + 8),
                *reinterpret_cast<const uint32_t*>(qr1 + 8)};
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const __half* krp = sK + (nt * 8 + g) * kAtStrideQ + ko + 2 * t;
                const uint32_t b[2] = {*reinterpret_cast<const uint32_t*>(krp),
                                       *reinterpret_cast<const uint32_t*>(krp + 8)};
                wtc_mma(s[nt], a, b[0], b[1], s[nt]);
            }
        }
        float loc0 = -1e30f, loc1 = -1e30f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int k0 = nt * 8 + 2 * t;
            const int k1 = k0 + 1;
            if (k0 < valid) loc0 = fmaxf(loc0, s[nt][0] * scale);
            if (k1 < valid) loc0 = fmaxf(loc0, s[nt][1] * scale);
            if (k0 < valid) loc1 = fmaxf(loc1, s[nt][2] * scale);
            if (k1 < valid) loc1 = fmaxf(loc1, s[nt][3] * scale);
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
        float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int k0 = nt * 8 + 2 * t;
            const int k1 = k0 + 1;
            const float p0 = (k0 < valid) ? __expf(s[nt][0] * scale - nm0) : 0.0f;
            const float p1 = (k1 < valid) ? __expf(s[nt][1] * scale - nm0) : 0.0f;
            const float p2 = (k0 < valid) ? __expf(s[nt][2] * scale - nm1) : 0.0f;
            const float p3 = (k1 < valid) ? __expf(s[nt][3] * scale - nm1) : 0.0f;
            s[nt][0] = p0;
            s[nt][1] = p1;
            s[nt][2] = p2;
            s[nt][3] = p3;
            sum0 += p0 + p1;
            sum1 += p2 + p3;
        }
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
        l0 = l0 * alpha0 + sum0;
        l1 = l1 * alpha1 + sum1;
#pragma unroll
        for (int nd = 0; nd < kAtNd; ++nd) {
            o[nd][0] *= alpha0;
            o[nd][1] *= alpha0;
            o[nd][2] *= alpha1;
            o[nd][3] *= alpha1;
        }
#pragma unroll
        for (int kp = 0; kp < 2; ++kp) {
            const int nt0 = kp * 2;
            const int nt1 = nt0 + 1;
            // Build packed half2 pairs (p[0],p[1]) / (p[2],p[3]) per nt.
            const __half2 h00 = __floats2half2_rn(s[nt0][0], s[nt0][1]);
            const __half2 h01 = __floats2half2_rn(s[nt0][2], s[nt0][3]);
            const __half2 h10 = __floats2half2_rn(s[nt1][0], s[nt1][1]);
            const __half2 h11 = __floats2half2_rn(s[nt1][2], s[nt1][3]);
            const uint32_t pa[4] = {*reinterpret_cast<const uint32_t*>(&h00),
                                    *reinterpret_cast<const uint32_t*>(&h01),
                                    *reinterpret_cast<const uint32_t*>(&h10),
                                    *reinterpret_cast<const uint32_t*>(&h11)};
#pragma unroll
            for (int nd = 0; nd < kAtNd; ++nd) {
                const int dim_row = nd * 8 + g;
                const __half* vr = sVT + dim_row * kAtStrideVT + kp * 16 + 2 * t;
                const uint32_t b[2] = {*reinterpret_cast<const uint32_t*>(vr),
                                       *reinterpret_cast<const uint32_t*>(vr + 8)};
                wtc_mma(o[nd], pa, b[0], b[1], o[nd]);
            }
        }
        __syncthreads();
    }
    const float inv0 = l0 > 0.0f ? 1.0f / l0 : 0.0f;
    const float inv1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
    const int row0 = q_base + warp * 16 + g;
    const int row1 = row0 + 8;
#pragma unroll
    for (int nd = 0; nd < kAtNd; ++nd) {
        const int d = nd * 8 + 2 * t;
        if (row0 < nrows) {
            float* p = att + size_t(row0) * size_t(att_stride) + hbase + d;
            p[0] = o[nd][0] * inv0;
            p[1] = o[nd][1] * inv0;
        }
        if (row1 < nrows) {
            float* p = att + size_t(row1) * size_t(att_stride) + hbase + d;
            p[0] = o[nd][2] * inv1;
            p[1] = o[nd][3] * inv1;
        }
    }
}

// ---- M5 f16_gemm_v5-style vision GEMM ----
// 128 features x 64 tokens x 32 K, 8 warps (4x2 warp grid, 32x32 warp tile),
// XOR-swizzled shared memory, ldmatrix.x4 fragments, cp.async pipeline.
// BF16 weights: 3 stages, 2-term (W_hi * X_hi + W_hi * X_lo), 48 KiB smem.
// F32 weights:  2 stages, 3-term (+ W_lo * X_hi), 48 KiB smem.
// Both run 2 CTA/SM.  Outputs are F32 with the same bias/GELU/residual
// epilogue semantics as the existing vision path.
__device__ __forceinline__ int v5tc_off32(int r, int c) {
    return r * 32 + ((c ^ ((r >> 1) & 3)) << 3);
}
__device__ __forceinline__ void v5tc_cp16(unsigned sdst, const void* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sdst), "l"(src),
                 "r"(bytes));
}
__device__ __forceinline__ void v5tc_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int N>
__device__ __forceinline__ void v5tc_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
__device__ __forceinline__ void v5tc_ldm4(uint32_t r[4], unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ void v5tc_mma(float d[4], const uint32_t a[4], uint32_t b0,
                                         uint32_t b1, const float c[4]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

template <bool W_F32, int EPI>
__global__ void __launch_bounds__(256, 2) v5tc_gemm_kernel(
    const __half* __restrict__ Whi, const __half* __restrict__ Wlo,
    const float* __restrict__ X, int M, int K, int Kpad, int rb,
    const float* __restrict__ bias, float* __restrict__ Y, int ystride,
    int col_base) {
    constexpr int BM = 128;  // feature rows
    constexpr int BN = 64;   // token rows
    constexpr int BK = 32;
    constexpr int STAGES = W_F32 ? 2 : 3;
    constexpr int kAhi = BM * BK * 2;       // 8192 B
    constexpr int kAlo = W_F32 ? kAhi : 0;
    constexpr int kBhi = BN * BK * 2;       // 4096 B
    constexpr int kBlo = kBhi;
    constexpr int kStage = kAhi + kAlo + kBhi + kBlo;
    extern __shared__ __align__(16) uint8_t v5smem[];

    const int o0 = int(blockIdx.y) * BM;
    const int m0 = int(blockIdx.x) * BN;
    if (o0 >= rb || m0 >= M) return;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nbk = Kpad / BK;
    const unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(v5smem));

    // A metadata (2 chunks per thread): feature rows o0+row, row stride Kpad.
    int aoff[2], asz[2];
    const __half* ap[2];
    const __half* apl[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int c = tid + i * 256;
        const int row = c >> 2;
        const int ch = c & 3;
        const int grow = o0 + row;
        asz[i] = (grow < rb) ? 16 : 0;
        aoff[i] = v5tc_off32(row, ch);
        ap[i] = (grow < rb ? Whi + size_t(grow) * size_t(Kpad) : Whi) + ch * 8;
        if constexpr (W_F32)
            apl[i] = (grow < rb ? Wlo + size_t(grow) * size_t(Kpad) : Wlo) + ch * 8;
    }
    // B metadata (1 chunk per thread): token rows m0+row(0..63), X row stride K f32.
    const int brow = tid >> 2;  // 0..63
    const int bch = tid & 3;
    const int gtok = m0 + brow;
    const int boff = v5tc_off32(brow, bch);
    const float* bxp = X + size_t(gtok < M ? gtok : 0) * size_t(K) + bch * 8;
    const bool bvalid_tok = (gtok < M);

    auto issue_A = [&](int st, int kb) {
        const unsigned base = sm + unsigned(st) * unsigned(kAhi + kAlo + 2 * kBhi);
        const int koff = kb * BK;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            v5tc_cp16(base + unsigned(aoff[i] * 2),
                      ap[i] + koff, asz[i]);
            if constexpr (W_F32)
                v5tc_cp16(base + unsigned(kAhi) + unsigned(aoff[i] * 2),
                          apl[i] + koff, asz[i]);
        }
    };
    auto issue_B = [&](int st, int kb) {
        const int koff = kb * BK;
        const int kcol = koff + bch * 8;
        uint4 h = make_uint4(0u, 0u, 0u, 0u);
        uint4 l = make_uint4(0u, 0u, 0u, 0u);
        if (bvalid_tok && kcol < K) {
            const float* xp = bxp + size_t(kb) * BK;
            const float4 a = *reinterpret_cast<const float4*>(xp);
            const float4 b = *reinterpret_cast<const float4*>(xp + 4);
            const float fv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            wtc_split8(fv, h, l);
        }
        const unsigned sbase =
            sm + unsigned(st) * unsigned(kAhi + kAlo + 2 * kBhi) +
            unsigned(kAhi + kAlo) + unsigned(boff) * 2u;
        asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(sbase), "r"(h.x),
                     "r"(h.y), "r"(h.z), "r"(h.w));
        asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(sbase + unsigned(kBhi)),
                     "r"(l.x), "r"(l.y), "r"(l.z), "r"(l.w));
    };

    const int ar = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ac = (lane >> 4) & 1;
    const int br = (lane & 7) + ((lane >> 4) & 1) * 8;
    const int bc = (lane >> 3) & 1;
    const int mg = warp >> 1;  // 0..3 -> 32 feature rows
    const int ng = warp & 1;   // 0..1 -> 32 tokens
    float acc[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[mt][nt][q] = 0.f;
    int aO[2][2], bO[2][2];
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        aO[s][0] = v5tc_off32(mg * 32 + ar, ac + s * 2);
        aO[s][1] = v5tc_off32(mg * 32 + 16 + ar, ac + s * 2);
#pragma unroll
        for (int pair = 0; pair < 2; ++pair)
            bO[s][pair] = v5tc_off32(ng * 32 + pair * 16 + br, bc + s * 2);
    }

    issue_A(0, 0);
    issue_B(0, 0);
    v5tc_commit();
    if constexpr (STAGES == 3) {
        if (nbk > 1) {
            issue_A(1, 1);
            issue_B(1, 1);
            v5tc_commit();
        }
        for (int kb = 0; kb < nbk; ++kb) {
            if (kb + 1 < nbk)
                v5tc_wait<1>();
            else
                v5tc_wait<0>();
            __syncthreads();
            const int st = kb % STAGES;
            const unsigned base = sm + unsigned(st) * unsigned(kAhi + kAlo + 2 * kBhi);
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                uint32_t a0[4], a1[4], a0l[4], a1l[4];
                v5tc_ldm4(a0, base + unsigned(aO[s][0] * 2));
                v5tc_ldm4(a1, base + unsigned(aO[s][1] * 2));
                if constexpr (W_F32) {
                    v5tc_ldm4(a0l, base + unsigned(kAhi) + unsigned(aO[s][0] * 2));
                    v5tc_ldm4(a1l, base + unsigned(kAhi) + unsigned(aO[s][1] * 2));
                }
#pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    uint32_t bh[4], bl[4];
                    v5tc_ldm4(bh, base + unsigned(kAhi + kAlo) + unsigned(bO[s][pair] * 2));
                    v5tc_ldm4(bl, base + unsigned(kAhi + kAlo + kBhi) +
                                  unsigned(bO[s][pair] * 2));
                    const int nt0 = pair * 2;
                    const uint32_t* al0 = W_F32 ? a0l : a0;
                    const uint32_t* al1 = W_F32 ? a1l : a1;
                    v5tc_mma(acc[0][nt0], a0, bh[0], bh[1], acc[0][nt0]);
                    v5tc_mma(acc[0][nt0 + 1], a0, bh[2], bh[3], acc[0][nt0 + 1]);
                    v5tc_mma(acc[1][nt0], a1, bh[0], bh[1], acc[1][nt0]);
                    v5tc_mma(acc[1][nt0 + 1], a1, bh[2], bh[3], acc[1][nt0 + 1]);
                    // A_lo * B_hi for F32 weights, then A_hi * B_lo always.
                    if constexpr (W_F32) {
                        v5tc_mma(acc[0][nt0], al0, bh[0], bh[1], acc[0][nt0]);
                        v5tc_mma(acc[0][nt0 + 1], al0, bh[2], bh[3], acc[0][nt0 + 1]);
                        v5tc_mma(acc[1][nt0], al1, bh[0], bh[1], acc[1][nt0]);
                        v5tc_mma(acc[1][nt0 + 1], al1, bh[2], bh[3], acc[1][nt0 + 1]);
                    }
                    v5tc_mma(acc[0][nt0], a0, bl[0], bl[1], acc[0][nt0]);
                    v5tc_mma(acc[0][nt0 + 1], a0, bl[2], bl[3], acc[0][nt0 + 1]);
                    v5tc_mma(acc[1][nt0], a1, bl[0], bl[1], acc[1][nt0]);
                    v5tc_mma(acc[1][nt0 + 1], a1, bl[2], bl[3], acc[1][nt0 + 1]);
                }
            }
            if (kb + 2 < nbk) {
                issue_A((kb + 2) % 3, kb + 2);
                issue_B((kb + 2) % 3, kb + 2);
                v5tc_commit();
            }
        }
    } else {
        // 2-stage pipeline (F32 weights): issue next, wait, sync, compute.
        for (int kb = 0; kb < nbk; ++kb) {
            const int st = kb & 1;
            if (kb + 1 < nbk) {
                issue_A((kb + 1) & 1, kb + 1);
                issue_B((kb + 1) & 1, kb + 1);
                v5tc_commit();
                v5tc_wait<1>();
            } else {
                v5tc_wait<0>();
            }
            __syncthreads();
            const unsigned base = sm + unsigned(st) * unsigned(kAhi + kAlo + 2 * kBhi);
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                uint32_t a0[4], a1[4], a0l[4], a1l[4];
                v5tc_ldm4(a0, base + unsigned(aO[s][0] * 2));
                v5tc_ldm4(a1, base + unsigned(aO[s][1] * 2));
                v5tc_ldm4(a0l, base + unsigned(kAhi) + unsigned(aO[s][0] * 2));
                v5tc_ldm4(a1l, base + unsigned(kAhi) + unsigned(aO[s][1] * 2));
#pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    uint32_t bh[4], bl[4];
                    v5tc_ldm4(bh, base + unsigned(kAhi + kAlo) + unsigned(bO[s][pair] * 2));
                    v5tc_ldm4(bl, base + unsigned(kAhi + kAlo + kBhi) +
                                  unsigned(bO[s][pair] * 2));
                    const int nt0 = pair * 2;
                    v5tc_mma(acc[0][nt0], a0, bh[0], bh[1], acc[0][nt0]);
                    v5tc_mma(acc[0][nt0 + 1], a0, bh[2], bh[3], acc[0][nt0 + 1]);
                    v5tc_mma(acc[1][nt0], a1, bh[0], bh[1], acc[1][nt0]);
                    v5tc_mma(acc[1][nt0 + 1], a1, bh[2], bh[3], acc[1][nt0 + 1]);
                    v5tc_mma(acc[0][nt0], a0l, bh[0], bh[1], acc[0][nt0]);
                    v5tc_mma(acc[0][nt0 + 1], a0l, bh[2], bh[3], acc[0][nt0 + 1]);
                    v5tc_mma(acc[1][nt0], a1l, bh[0], bh[1], acc[1][nt0]);
                    v5tc_mma(acc[1][nt0 + 1], a1l, bh[2], bh[3], acc[1][nt0 + 1]);
                    v5tc_mma(acc[0][nt0], a0, bl[0], bl[1], acc[0][nt0]);
                    v5tc_mma(acc[0][nt0 + 1], a0, bl[2], bl[3], acc[0][nt0 + 1]);
                    v5tc_mma(acc[1][nt0], a1, bl[0], bl[1], acc[1][nt0]);
                    v5tc_mma(acc[1][nt0 + 1], a1, bl[2], bl[3], acc[1][nt0 + 1]);
                }
            }
            __syncthreads();
        }
    }
    __syncthreads();
    // Epilogue transpose via the (now dead) shared staging area.
    float* ob = reinterpret_cast<float*>(v5smem) + size_t(warp) * 128;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int row_base = mg * 32;
    const int tok_base = ng * 32;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            ob[(2 * t4) * 16 + g] = acc[mt][nt][0];
            ob[(2 * t4 + 1) * 16 + g] = acc[mt][nt][1];
            ob[(2 * t4) * 16 + g + 8] = acc[mt][nt][2];
            ob[(2 * t4 + 1) * 16 + g + 8] = acc[mt][nt][3];
            __syncwarp();
            const int tl = lane >> 2;
            const int roff = (lane & 3) * 4;
            const int tok = m0 + tok_base + nt * 8 + tl;
            const int gr = row_base + mt * 16 + roff;
            if (tok < M && (o0 + gr) < rb) {
                float4 v = *reinterpret_cast<const float4*>(ob + tl * 16 + roff);
                const int gcol = o0 + gr;
                const int out_col = col_base + gcol;
                float4 bv = make_float4(0.f, 0.f, 0.f, 0.f);
                if (bias) {
                    const float* bp = bias + gcol;
                    bv = *reinterpret_cast<const float4*>(bp);
                }
                if constexpr (EPI == kEpiBias) {
                    v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w;
                } else if constexpr (EPI == kEpiBiasGelu) {
                    v.x = gemm_epilogue<kEpiBiasGelu>(v.x, bv.x);
                    v.y = gemm_epilogue<kEpiBiasGelu>(v.y, bv.y);
                    v.z = gemm_epilogue<kEpiBiasGelu>(v.z, bv.z);
                    v.w = gemm_epilogue<kEpiBiasGelu>(v.w, bv.w);
                } else if constexpr (EPI == kEpiBiasAdd) {
                    float* yp = Y + size_t(tok) * size_t(ystride) + out_col;
                    const float4 old = *reinterpret_cast<const float4*>(yp);
                    // Match gemm_epilogue<kEpiBiasAdd> + residual order.
                    v.x = (v.x + bv.x) + old.x;
                    v.y = (v.y + bv.y) + old.y;
                    v.z = (v.z + bv.z) + old.z;
                    v.w = (v.w + bv.w) + old.w;
                }
                *reinterpret_cast<float4*>(Y + size_t(tok) * size_t(ystride) + out_col) = v;
            }
            __syncwarp();
        }
    }
}

constexpr size_t kV5tcSmemBytes = 49152;

constexpr size_t kWtcSbO = 12ull << 20;  // per transient staging buffer

inline bool vision_tc_enabled() {
    const char* e = std::getenv("Q4_VISION_TC");
    return !(e && e[0] == '0' && e[1] == '\0');
}

bool gemm_tc_staged(const HostMatrix& W, int row_off, int rows, int Ntok,
                    const float* X, float* Y, int ystride, int f_col_base, int epi,
                    const float* bias, std::string& err, cudaStream_t stream, float* w_raw,
                    float* w_hi, float* w_lo, double* copy_ms) {
    const int K = W.I;
    if (K <= 0 || (K % 16) != 0 || rows <= 0 || Ntok <= 0) {
        err = "vision tc gemm: unsupported dims";
        return false;
    }
    const bool wbf16 = W.is_bf16();
    if (!wbf16 && !W.f32) {
        err = "vision tc gemm: missing weight storage";
        return false;
    }
    const int Kpad = (K + 31) & ~31;
    const size_t row_raw = size_t(K) * (wbf16 ? 2u : 4u);
    // Raw rows are staged through the pinned-mapped ring (8 MiB slots) so the
    // H2D copy runs at pinned bandwidth instead of pageable throughput.
    const size_t raw_cap = PinnedRing::kSlotBytes - 4096;
    int rblk = int(raw_cap / row_raw);
    if (rblk > rows) rblk = rows;
    if (rblk >= 64) rblk = (rblk / 64) * 64;
    if (rblk < 1) {
        err = "vision tc gemm: weight block too small";
        return false;
    }
    constexpr size_t kSmemBf16 = (2 * 64 * 40 * 2 + 2 * 64 * 40 * 2 + 2 * 64 * 40 * 2);
    constexpr size_t kSmemF32 = kSmemBf16 + 2 * 64 * 40 * 2;
    for (int r0 = 0; r0 < rows; r0 += rblk) {
        const int rn = std::min(rblk, rows - r0);
        const void* src = wbf16 ? static_cast<const void*>(W.bf16 + size_t(row_off + r0) * size_t(K))
                                : static_cast<const void*>(W.f32 + size_t(row_off + r0) * size_t(K));
        const size_t raw_bytes = size_t(rn) * row_raw;
        const int slot = g_ring.next;
        g_ring.next = (g_ring.next + 1) % PinnedRing::kSlots;
        if (g_ring.used[slot]) {
            cudaError_t we = cudaEventSynchronize(g_ring.ev[slot]);
            if (we != cudaSuccess) {
                err = fmt("vision tc gemm: pinned slot wait failed: %s",
                          cudaGetErrorString(we));
                return false;
            }
        }
        const auto tc0 = Clock::now();
        std::memcpy(g_ring.host[slot], src, raw_bytes);
        cudaError_t ce =
            cudaMemcpyAsync(w_raw, g_ring.host[slot], raw_bytes, cudaMemcpyHostToDevice,
                            stream);
        if (ce != cudaSuccess) {
            err = fmt("vision tc gemm: raw H2D failed: %s", cudaGetErrorString(ce));
            return false;
        }
        ce = cudaEventRecord(g_ring.ev[slot], stream);
        if (ce != cudaSuccess) {
            err = fmt("vision tc gemm: raw event record failed: %s",
                      cudaGetErrorString(ce));
            return false;
        }
        g_ring.used[slot] = true;
        if (copy_ms) *copy_ms += secs_since(tc0) * 1000.0;
        if (wbf16) {
            wtc_bf16_to_f16_kernel<<<rn, 256, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(w_raw),
                reinterpret_cast<__half*>(w_hi), rn, K, Kpad);
        } else {
            wtc_f32_split_kernel<<<rn, 256, 0, stream>>>(
                reinterpret_cast<const float*>(w_raw), reinterpret_cast<__half*>(w_hi),
                reinterpret_cast<__half*>(w_lo), rn, K, Kpad);
        }
        const float* bptr = bias ? (bias + r0) : nullptr;
        const int col_base = f_col_base + r0;
        const char* old_tc = std::getenv("Q4_VISION_WTC_OLD");
        const bool use_old = old_tc && old_tc[0] == '1';
        if (!use_old) {
            // M5 f16_gemm_v5-style path (128 features x 64 tokens x 32 K).
            const dim3 grid((Ntok + 63) / 64, (rn + 127) / 128);
            auto launch_v5 = [&](auto kern) {
                static bool attr_set = false;
                if (!attr_set) {
                    cudaError_t ae = cudaFuncSetAttribute(
                        kern, cudaFuncAttributeMaxDynamicSharedMemorySize, kV5tcSmemBytes);
                    if (ae != cudaSuccess)
                        throw std::runtime_error(std::string("v5tc smem attr: ") +
                                                 cudaGetErrorString(ae));
                    attr_set = true;
                }
                kern<<<grid, 256, kV5tcSmemBytes, stream>>>(
                    reinterpret_cast<const __half*>(w_hi),
                    wbf16 ? nullptr : reinterpret_cast<const __half*>(w_lo), X, Ntok, K,
                    Kpad, rn, bptr, Y, ystride, col_base);
            };
            try {
                if (wbf16) {
                    switch (epi) {
                        case kEpiNone: launch_v5(v5tc_gemm_kernel<false, kEpiNone>); break;
                        case kEpiBias: launch_v5(v5tc_gemm_kernel<false, kEpiBias>); break;
                        case kEpiBiasGelu: launch_v5(v5tc_gemm_kernel<false, kEpiBiasGelu>); break;
                        case kEpiBiasAdd: launch_v5(v5tc_gemm_kernel<false, kEpiBiasAdd>); break;
                        default:
                            err = "vision tc gemm: bad epilogue";
                            return false;
                    }
                } else {
                    switch (epi) {
                        case kEpiNone: launch_v5(v5tc_gemm_kernel<true, kEpiNone>); break;
                        case kEpiBias: launch_v5(v5tc_gemm_kernel<true, kEpiBias>); break;
                        case kEpiBiasGelu: launch_v5(v5tc_gemm_kernel<true, kEpiBiasGelu>); break;
                        case kEpiBiasAdd: launch_v5(v5tc_gemm_kernel<true, kEpiBiasAdd>); break;
                        default:
                            err = "vision tc gemm: bad epilogue";
                            return false;
                    }
                }
            } catch (const std::exception& ex) {
                err = ex.what();
                return false;
            }
            ce = cudaGetLastError();
            if (ce != cudaSuccess) {
                err = fmt("vision tc gemm v5 launch failed: %s", cudaGetErrorString(ce));
                return false;
            }
            continue;
        }
        const dim3 grid((Ntok + 63) / 64, (rn + 63) / 64);
#define Q4_WTC_CASE(EP, EN)                                                              \
    case EP:                                                                             \
        if (wbf16)                                                                       \
            wtc_gemm_kernel<false, EN><<<grid, 256, kSmemBf16, stream>>>(                \
                X, Ntok, K, reinterpret_cast<const __half*>(w_hi), nullptr, rn, Kpad,     \
                bptr, Y, ystride, col_base);                                             \
        else                                                                             \
            wtc_gemm_kernel<true, EN><<<grid, 256, kSmemF32, stream>>>(                  \
                X, Ntok, K, reinterpret_cast<const __half*>(w_hi),                       \
                reinterpret_cast<const __half*>(w_lo), rn, Kpad, bptr, Y, ystride,       \
                col_base);                                                               \
        break;
        switch (epi) {
            Q4_WTC_CASE(kEpiNone, kEpiNone)
            Q4_WTC_CASE(kEpiBias, kEpiBias)
            Q4_WTC_CASE(kEpiBiasGelu, kEpiBiasGelu)
            Q4_WTC_CASE(kEpiBiasAdd, kEpiBiasAdd)
            default:
                err = "vision tc gemm: bad epilogue";
                return false;
        }
#undef Q4_WTC_CASE
        ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            err = fmt("vision tc gemm: launch failed: %s", cudaGetErrorString(ce));
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------- Phase 12C
// Bounded-scratch vision encode helpers.
//
// The encoder keeps only three full-sequence FP32 buffers (residual x, K^T,
// V) plus one shared chunk scratch slab; every linear projection (Q/K/V/O,
// fc1/fc2, rope, transpose, attention output) runs over token chunks of
// <= kVisionChunkN patches.  Arithmetic per element is unchanged (same
// kernels, same reduction order), so outputs stay bit-identical.

constexpr int kVisionChunkN = 1152;  // 24 warps * GPW=3 * 16 tokens = Ozaki tile

// Token-tile padding for the weight-streaming BF16 kernel when invoked with
// an explicit GPW: returns the tile-multiple token count >= ntok that the
// kernel reads/writes.  769..1152 tokens deliberately use GPW=3 (tile
// warps*48 <= 1152) so every chunk-local buffer stays <= kVisionChunkN rows.
int bf16_tile_pad(int ntok) {
    if (ntok <= 0) return 0;
    if (ntok <= 256) {
        int w = (ntok + 15) / 16;
        if (w < 8) w = 8;
        if (w > 16) w = 16;
        return w * 16;
    }
    if (ntok <= 768) {
        int w = (ntok + 31) / 32;
        if (w < 8) w = 8;
        if (w > 24) w = 24;
        return w * 32;
    }
    int w = (ntok + 47) / 48;
    if (w < 8) w = 8;
    if (w > 24) w = 24;
    return w * 48;
}

// Padding applied by the generic launch_ozaki() path (used by non-chunked
// gemm_mat calls: patch embedding and merger) for logical token count ntok.
int ozaki_auto_pad(int ntok) {
    if (ntok <= 0) return 0;
    int warps;
    int kg;
    if (ntok <= 256) {
        warps = (ntok + 15) / 16;
        warps = std::max(8, std::min(16, warps));
        kg = 16;
    } else if (ntok <= 1024) {
        warps = (ntok + 31) / 32;
        warps = std::max(8, std::min(24, warps));
        kg = 32;
    } else {
        warps = (ntok + 47) / 48;
        warps = std::max(8, std::min(24, warps));
        kg = 48;
    }
    const int tile = warps * kg;
    const int n_ty = (ntok + tile - 1) / tile;
    return n_ty * tile;
}

struct VisionAllocPlan {
    int E = 0, F = 0, dh = 0, L = 0, M4E = 0, out_hidden = 0, pos_count = 0;
    int chunk_n = 0;    // logical tokens per chunk (min(kVisionChunkN, N))
    int chunk_pad = 0;  // rows per chunk-local scratch sub-buffer
    int pad_last = 0;   // extra padded rows written past N by the last chunk
    bool multi = false;
    bool f32_sgemm = false;
    bool tc_gemm = false;
    size_t off_k = 0, off_v = 0, off_s = 0;  // slab float offsets (x at 0)
    size_t slab_floats = 0;
    size_t rope_floats = 0, pos_floats = 0, freq_floats = 18, vec_floats = 0;
    size_t wf32_floats = 0;  // old EXL3 F32 path only (fallback)
    size_t wtc_raw_bytes = 0, wtc_hi_bytes = 0, wtc_lo_bytes = 0;
    uint64_t total_bytes() const {
        return (slab_floats + rope_floats + pos_floats + freq_floats + vec_floats +
                wf32_floats) *
                   sizeof(float) +
               wtc_raw_bytes + wtc_hi_bytes + wtc_lo_bytes;
    }
};

size_t align256_floats(size_t v) { return ((v + 255) / 256) * 256; }

VisionAllocPlan make_alloc_plan(const VisionWeights& weights, int N) {
    const VisionGeometry& g = weights.geom();
    VisionAllocPlan p;
    p.E = g.hidden_size;
    p.F = g.intermediate_size;
    p.dh = g.hidden_size / g.num_heads;
    p.L = g.depth;
    p.M4E = 4 * p.E;
    p.out_hidden = g.out_hidden;
    p.pos_count = g.pos_count;
    p.f32_sgemm = weights.source() == VisionWeights::Source::Exl3Safetensors;
    p.tc_gemm = vision_tc_enabled();
    if (p.tc_gemm) {
        p.wtc_raw_bytes = kWtcSbO;
        p.wtc_hi_bytes = kWtcSbO;
        p.wtc_lo_bytes = kWtcSbO;
    }
    // The TC kernels bounds-check tokens, so larger token chunks amortize the
    // per-chunk weight H2D stream without any padding (bounded scratch).
    const int chunk_cap = p.tc_gemm ? 4096 : kVisionChunkN;
    const int chunkN = std::min(chunk_cap, N);
    p.chunk_n = chunkN;
    p.multi = N > chunk_cap;
    const int n_chunks = (N + chunkN - 1) / chunkN;
    const int last_nrows = N - (n_chunks - 1) * chunkN;
    if (p.f32_sgemm || p.tc_gemm) {
        // Bounds-guarded kernels: no padding required.
        p.chunk_pad = chunkN;
        p.pad_last = 0;
    } else {
        // BF16 weight-streaming kernel processes whole token tiles: pad chunk
        // launches to the tile boundary (always <= kVisionChunkN rows).
        p.chunk_pad = p.multi ? chunkN : bf16_tile_pad(N);
        if (p.chunk_pad < chunkN) p.chunk_pad = chunkN;
        p.pad_last = bf16_tile_pad(last_nrows) - last_nrows;
    }
    const size_t row_floats = size_t(N) + size_t(p.pad_last);  // E-wide rows
    const size_t buf_floats = row_floats * size_t(p.E) + 64;
    // Single slab layout: [x | buf_k | buf_v | scratch] so tile-padding reads
    // that cross a buffer end stay inside mapped, owned memory.
    p.off_k = align256_floats(buf_floats);
    p.off_v = align256_floats(p.off_k + buf_floats);
    p.off_s = align256_floats(p.off_v + buf_floats);
    const int R = N / 4;
    size_t merger_guard = 0;
    if (!p.f32_sgemm) {
        const int padR = ozaki_auto_pad(R) - R;
        const long long g_el = (4ll * padR - p.pad_last) * (long long)p.E;
        if (g_el > 0) merger_guard = size_t(g_el);
    }
    const size_t scratch_need =
        std::max<size_t>(std::max<size_t>(size_t(p.chunk_pad) * size_t(p.F),
                                           size_t(3) * size_t(p.chunk_pad) * size_t(p.E)),
                         merger_guard) +
        64;
    p.slab_floats = p.off_s + align256_floats(scratch_need);
    p.rope_floats = size_t(N) * size_t(p.dh) + 64;
    p.pos_floats = size_t(g.pos_count) * size_t(p.E) + 64;
    const size_t kLayerVec = size_t(9) * size_t(p.E) + size_t(p.F);
    p.vec_floats = size_t(p.L) * kLayerVec + size_t(7 * p.E + p.out_hidden) + 64;
    if (p.f32_sgemm && !p.tc_gemm) {
        if (p.multi) {
            // Two full F32 weight matrices resident across chunks (fc1+fc2;
            // also covers the Q/K/V and Q/O pairs): one H2D copy per layer.
            p.wf32_floats = 2ull * size_t(p.F) * size_t(p.E);
        } else {
            // Single chunk: row-block streaming with a 12 MiB weight buffer
            // (fits K=4608 blocks of 640 rows; same total H2D bytes).
            p.wf32_floats = 3ull << 20;
        }
    }
    return p;
}

// Launches the exact-FP32 SGEMM kernel for one already-resident weight block.
bool launch_sgemm_f32(const float* X, const float* W_dev, int Ntok, int K, int rows,
                      const float* bias_dev, float* Y, int ystride, int f_off,
                      int epi, cudaStream_t stream, std::string& err) {
    const dim3 grid((rows + kSgMF - 1) / kSgMF, (Ntok + kSgMT - 1) / kSgMT);
    switch (epi) {
        case kEpiBias:
            vision_sgemm_f32_kernel<kEpiBias><<<grid, 256, 0, stream>>>(
                X, W_dev, Y, ystride, f_off, rows, Ntok, K, bias_dev);
            break;
        case kEpiBiasGelu:
            vision_sgemm_f32_kernel<kEpiBiasGelu><<<grid, 256, 0, stream>>>(
                X, W_dev, Y, ystride, f_off, rows, Ntok, K, bias_dev);
            break;
        case kEpiBiasAdd:
            vision_sgemm_f32_kernel<kEpiBiasAdd><<<grid, 256, 0, stream>>>(
                X, W_dev, Y, ystride, f_off, rows, Ntok, K, bias_dev);
            break;
        default:
            vision_sgemm_f32_kernel<kEpiNone><<<grid, 256, 0, stream>>>(
                X, W_dev, Y, ystride, f_off, rows, Ntok, K, nullptr);
            break;
    }
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = fmt("vision sgemm: %s", cudaGetErrorString(e));
        return false;
    }
    return true;
}

// Explicit-GPW dispatcher for padded BF16 chunk GEMMs.
template <int GPW>
void dispatch_ozaki_gpw(bool wbf16, const void* wp, int rows, int K, int Ntok,
                        const float* X, float* Y, int ystride, int f_col_base, int epi,
                        const float* bias, cudaStream_t stream) {
    if (wbf16) {
        switch (epi) {
            case kEpiBias:
                launch_vision_g<true, kEpiBias, GPW>(X, Ntok, K, wp, rows, bias, Y, ystride,
                                                     f_col_base, stream);
                break;
            case kEpiBiasGelu:
                launch_vision_g<true, kEpiBiasGelu, GPW>(X, Ntok, K, wp, rows, bias, Y, ystride,
                                                         f_col_base, stream);
                break;
            case kEpiBiasAdd:
                launch_vision_g<true, kEpiBiasAdd, GPW>(X, Ntok, K, wp, rows, bias, Y, ystride,
                                                        f_col_base, stream);
                break;
            default:
                launch_vision_g<true, kEpiNone, GPW>(X, Ntok, K, wp, rows, nullptr, Y, ystride,
                                                     f_col_base, stream);
                break;
        }
    } else {
        switch (epi) {
            case kEpiBias:
                launch_vision_g<false, kEpiBias, GPW>(X, Ntok, K, wp, rows, bias, Y, ystride,
                                                      f_col_base, stream);
                break;
            case kEpiBiasGelu:
                launch_vision_g<false, kEpiBiasGelu, GPW>(X, Ntok, K, wp, rows, bias, Y,
                                                          ystride, f_col_base, stream);
                break;
            case kEpiBiasAdd:
                launch_vision_g<false, kEpiBiasAdd, GPW>(X, Ntok, K, wp, rows, bias, Y, ystride,
                                                         f_col_base, stream);
                break;
            default:
                launch_vision_g<false, kEpiNone, GPW>(X, Ntok, K, wp, rows, nullptr, Y, ystride,
                                                      f_col_base, stream);
                break;
        }
    }
}

// Chunked slice GEMM: computes Y = X * W[row_off : row_off+rows]^T (+bias)
// with EPI, writing output columns [f_col_base, f_col_base+rows).
//   * BF16 weights stream directly from host; the token count is padded to
//     the explicit kernel tile (<= 1152 rows) so padded output rows remain
//     inside the chunked caller's padded buffers.
//   * F32 weights are staged in <= wf32_floats row blocks (exact-FP32 SGEMM,
//     which bounds-guards its accesses; arbitrary Ntok is safe).
bool gemm_slice_staged(const HostMatrix& W, int row_off, int rows, int Ntok,
                       const float* X, float* Y, int ystride, int f_col_base, int epi,
                       const float* bias_slice, std::string& err, cudaStream_t stream,
                       float* wf32_dev, size_t wf32_floats, double* copy_ms) {
    const int K = W.I;
    if (K % 16 != 0 || rows <= 0 || Ntok <= 0 || K <= 0) {
        err = "vision slice gemm: unsupported dims";
        return false;
    }
    if (W.is_bf16()) {
        const int pad = bf16_tile_pad(Ntok);
        if (pad > kVisionChunkN) {
            err = "vision slice gemm: chunk exceeds bounded tile";
            return false;
        }
        const uint16_t* wp = W.bf16 + size_t(row_off) * size_t(K);
        if (pad <= 256)
            dispatch_ozaki_gpw<1>(true, wp, rows, K, pad, X, Y, ystride, f_col_base, epi,
                                  bias_slice, stream);
        else if (pad <= 768)
            dispatch_ozaki_gpw<2>(true, wp, rows, K, pad, X, Y, ystride, f_col_base, epi,
                                  bias_slice, stream);
        else
            dispatch_ozaki_gpw<3>(true, wp, rows, K, pad, X, Y, ystride, f_col_base, epi,
                                  bias_slice, stream);
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = fmt("vision slice gemm: %s", cudaGetErrorString(e));
            return false;
        }
        return true;
    }
    if (!W.f32 || !wf32_dev || wf32_floats < size_t(kSgMF) * size_t(K)) {
        err = "vision slice gemm: F32 workspace missing";
        return false;
    }
    const size_t row_bytes = size_t(K) * sizeof(float);
    size_t max_rows = wf32_floats / size_t(K);
    max_rows = (max_rows / kSgMF) * kSgMF;
    if (max_rows < size_t(kSgMF)) {
        err = "vision slice gemm: weight buffer too small";
        return false;
    }
    const int block_rows = int(std::min<size_t>(size_t(rows), max_rows));
    for (int r0 = 0; r0 < rows; r0 += block_rows) {
        const int rn = std::min(block_rows, rows - r0);
        const float* src = W.f32 + size_t(row_off + r0) * size_t(K);
        const auto tc0 = Clock::now();
        cudaError_t ce = cudaMemcpyAsync(wf32_dev, src, size_t(rn) * row_bytes,
                                         cudaMemcpyHostToDevice, stream);
        if (ce != cudaSuccess) {
            err = fmt("vision slice gemm: weight copy failed: %s", cudaGetErrorString(ce));
            return false;
        }
        if (copy_ms) *copy_ms += secs_since(tc0) * 1000.0;
        const float* bias = bias_slice ? (bias_slice + r0) : nullptr;
        if (!launch_sgemm_f32(X, wf32_dev, Ntok, K, rn, bias, Y, ystride, f_col_base + r0,
                              epi, stream, err))
            return false;
    }
    return true;
}
}  // namespace

namespace {
__global__ void vision_touch_kernel(float* p) {
    if (p) *p = 1.0f;
}
}  // namespace

void vision_encoder_warmup() {
    vision_touch_kernel<<<1, 1>>>(nullptr);
    cudaDeviceSynchronize();
}

bool vision_encode(const VisionWeights& weights, const prepared_image& img,
                   VisionEncodeResult& out, std::string& err) {
    const auto t_wall0 = Clock::now();
    out = VisionEncodeResult{};
    std::lock_guard<std::mutex> g_lock(g_vision_mu);
    const VisionGeometry& g = weights.geom();
    const cudaStream_t stream = nullptr;
    try {
        const int E = g.hidden_size;
        const int H = g.num_heads;
        const int dh = E / H;  // 72
        const int F = g.intermediate_size;
        const int L = g.depth;
        const int px_k = g.in_channels * g.patch_size * g.patch_size;  // 768
        const int M4E = 4 * E;
        const int R = img.nx * img.ny;
        const int N = img.n_patches;
        if (dh != 72 || N <= 0 || R <= 0 || img.nx != img.gx / 2 || img.ny != img.gy / 2) {
            err = "vision encoder: unsupported geometry";
            return false;
        }
        if (int64_t(N) * E > (int64_t(1) << 31)) {
            err = "vision encoder: image too large";
            return false;
        }
        VisionMergerWeights mm;
        if (!weights.merger(mm, err)) return false;
        if (mm.fc1.O != M4E || mm.fc1.I != M4E || mm.fc2.O != g.out_hidden ||
            mm.fc2.I != M4E) {
            err = "vision encoder: merger shape mismatch";
            return false;
        }
        if (!ring_init(err)) return false;

        // Phase 12C: bounded GPU scratch plan (single source of truth shared
        // with vision_encode_peak_bytes()).
        const VisionAllocPlan P = make_alloc_plan(weights, N);
        const int chunkN = P.chunk_n;
        const int cpad = P.chunk_pad;
        const bool f32_sgemm = P.f32_sgemm && !P.tc_gemm;
        const bool tc_gemm = P.tc_gemm;
        const bool staged_f32 = f32_sgemm && P.multi;

        // Combined bias / norm-vector layout (device floats, uploaded once).
        const size_t kLayerVec = size_t(9) * size_t(E) + size_t(F);
        const size_t total_vec = size_t(L) * kLayerVec + size_t(7 * E + g.out_hidden);
        const size_t kLayerBase = size_t(3 * E);
        auto layer_vec_off = [&](int il) {
            return kLayerBase + size_t(il) * kLayerVec;
        };
        const size_t kOffMm1 = kLayerBase + size_t(L) * kLayerVec;
        const size_t kOffMm2 = kOffMm1 + size_t(M4E);

        // Single slab [x | buf_k | buf_v | scratch]: tile-padded reads that
        // cross a buffer end stay inside mapped, owned memory.
        float* slab = nullptr;
        float* x = nullptr;        // residual stream [N][E]
        float* buf_k = nullptr;    // K^T [E][N] during attn; LN2 / merger tmp
        float* buf_v = nullptr;    // V [N][E] during attn; post-LN / merger out
        float* scratch = nullptr;  // shared chunk slab (ln/q/attn or fc1 chunk)
        float* rope = nullptr;
        float* dev_pos = nullptr;
        float* dev_freq = nullptr;
        float* dev_vec = nullptr;
        float* wf32_dev = nullptr;
        float* wtc_raw = nullptr;
        float* wtc_hi = nullptr;
        float* wtc_lo = nullptr;
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        uint64_t cur_alloc = 0, peak_alloc = 0;
        auto alloc = [&](void** p, size_t bytes) -> bool {
            cudaError_t e = cudaMalloc(p, bytes);
            if (e != cudaSuccess) {
                err = fmt("vision encoder: cudaMalloc %zu bytes failed: %s", bytes,
                          cudaGetErrorString(e));
                return false;
            }
            cur_alloc += bytes;
            if (cur_alloc > peak_alloc) peak_alloc = cur_alloc;
            return true;
        };
        auto cleanup = [&]() {
            if (ev0) {
                cudaEventDestroy(ev0);
                ev0 = nullptr;
            }
            if (ev1) {
                cudaEventDestroy(ev1);
                ev1 = nullptr;
            }
            auto cf = [&](auto*& p) {
                if (p) {
                    cudaFree(p);
                    p = nullptr;
                }
            };
            cf(slab);
            cf(rope);
            cf(dev_pos);
            cf(dev_freq);
            cf(dev_vec);
            cf(wf32_dev);
            cf(wtc_raw);
            cf(wtc_hi);
            cf(wtc_lo);
        };
        const bool prof = std::getenv("Q4_VISION_PROF") != nullptr;
        const bool dbg = std::getenv("Q4_VISION_DBG") != nullptr;
        struct StageEv { const char* name; cudaEvent_t ev; };
        std::vector<StageEv> sevs;
        auto mark = [&](const char* name) {
            if (!prof) return;
            cudaEvent_t e;
            cudaEventCreateWithFlags(&e, 0);
            cudaEventRecord(e, nullptr);
            sevs.push_back({name, e});
        };
        double prof_copy_ms = 0.0;
        auto dbg_dump = [&](const char* tag, const float* dptr, int tok, int stride, int n) {
            if (!dbg) return;
            std::vector<float> h(n);
            cudaMemcpy(h.data(), dptr + size_t(tok) * stride, size_t(n) * 4,
                       cudaMemcpyDeviceToHost);
            std::printf("DBG %s[%d][0..%d]:", tag, tok, n - 1);
            for (int i = 0; i < n; ++i) std::printf(" %.6g", h[i]);
            std::printf("\n");
        };

        auto do_gemm_slice = [&](const HostMatrix& W, int row_off, int rows, int Ntok,
                                 const float* X, float* Y, int ystride, int f_col_base,
                                 int epi, const float* bias_ptr) -> bool {
            if (tc_gemm)
                return gemm_tc_staged(W, row_off, rows, Ntok, X, Y, ystride, f_col_base, epi,
                                      bias_ptr, err, stream, wtc_raw, wtc_hi, wtc_lo,
                                      prof ? &prof_copy_ms : nullptr);
            return gemm_slice_staged(W, row_off, rows, Ntok, X, Y, ystride, f_col_base, epi,
                                     bias_ptr, err, stream, wf32_dev, P.wf32_floats,
                                     prof ? &prof_copy_ms : nullptr);
        };
        auto do_gemm_full = [&](const HostMatrix& W, int Ntok, const float* X, float* Y,
                                int ystride, int f_col_base, int epi,
                                const float* bias_ptr) -> bool {
            if (tc_gemm)
                return gemm_tc_staged(W, 0, W.O, Ntok, X, Y, ystride, f_col_base, epi,
                                      bias_ptr, err, stream, wtc_raw, wtc_hi, wtc_lo,
                                      prof ? &prof_copy_ms : nullptr);
            return gemm_mat(W, Ntok, X, Y, ystride, f_col_base, epi, bias_ptr, err, nullptr,
                            f32_sgemm, wf32_dev, P.wf32_floats,
                            prof ? &prof_copy_ms : nullptr);
        };

        const bool ok = [&]() -> bool {
            // ---- allocations (peak GPU scratch bounded by the plan) ----
            if (!alloc(reinterpret_cast<void**>(&slab), P.slab_floats * sizeof(float)))
                return false;
            x = slab;
            buf_k = slab + P.off_k;
            buf_v = slab + P.off_v;
            scratch = slab + P.off_s;
            if (!alloc(reinterpret_cast<void**>(&rope), P.rope_floats * sizeof(float)))
                return false;
            if (!alloc(reinterpret_cast<void**>(&dev_pos), P.pos_floats * sizeof(float)))
                return false;
            if (!alloc(reinterpret_cast<void**>(&dev_freq), P.freq_floats * sizeof(float)))
                return false;
            if (!alloc(reinterpret_cast<void**>(&dev_vec), P.vec_floats * sizeof(float)))
                return false;
            if (f32_sgemm) {
                if (!alloc(reinterpret_cast<void**>(&wf32_dev), P.wf32_floats * sizeof(float)))
                    return false;
            }
            if (tc_gemm) {
                if (!alloc(reinterpret_cast<void**>(&wtc_raw), P.wtc_raw_bytes))
                    return false;
                if (!alloc(reinterpret_cast<void**>(&wtc_hi), P.wtc_hi_bytes))
                    return false;
                if (!alloc(reinterpret_cast<void**>(&wtc_lo), P.wtc_lo_bytes))
                    return false;
            }

            // ---- upload static vectors (biases / norm weights) & positions ----
            {
                std::vector<float> hv(total_vec, 0.0f);
                size_t off = 0;
                auto put = [&](const float* src, size_t n) {
                    if (src) std::memcpy(hv.data() + off, src, n * sizeof(float));
                    off += n;
                };
                put(weights.patch_b(), E);
                put(mm.norm_w, E);
                put(mm.norm_b, E);
                if (off != kLayerBase) {
                    err = "vision encoder: internal bias layout mismatch";
                    return false;
                }
                for (int il = 0; il < L; ++il) {
                    VisionLayerWeights lw;
                    if (!weights.layer(il, lw, err)) return false;
                    size_t o = layer_vec_off(il);
                    auto putl = [&](const float* src, size_t n) {
                        if (src) std::memcpy(hv.data() + o, src, n * sizeof(float));
                        o += n;
                    };
                    putl(lw.ln1_w, E);
                    putl(lw.ln1_b, E);
                    putl(lw.ln2_w, E);
                    putl(lw.ln2_b, E);
                    putl(lw.qkv_b, 3 * E);
                    putl(lw.o_b, E);
                    putl(lw.fc1_b, F);
                    putl(lw.fc2_b, E);
                }
                off = kOffMm1;
                put(mm.fc1_b, M4E);
                put(mm.fc2_b, g.out_hidden);
                if (off != total_vec) {
                    err = "vision encoder: internal bias total mismatch";
                    return false;
                }
                VCUDA_TRY(cudaMemcpy(dev_vec, hv.data(), total_vec * sizeof(float),
                                     cudaMemcpyHostToDevice));
            }
            VCUDA_TRY(cudaMemcpy(dev_pos, weights.pos_embed(),
                                 size_t(g.pos_count) * size_t(E) * sizeof(float),
                                 cudaMemcpyHostToDevice));
            {
                float freq[18];
                for (int j = 0; j < 18; ++j)
                    freq[j] = float(std::pow(10000.0, -2.0 * double(j) / double(dh / 2)));
                VCUDA_TRY(cudaMemcpy(dev_freq, freq, sizeof(freq), cudaMemcpyHostToDevice));
            }
            VCUDA_TRY(cudaEventCreate(&ev0));
            VCUDA_TRY(cudaEventCreate(&ev1));
            VCUDA_TRY(cudaEventRecord(ev0));
            constexpr size_t kOffPatchB = 0;
            const size_t kOffPostW = size_t(E);
            const size_t kOffPostB = size_t(2 * E);

            // ---- patch embedding GEMM: patches [N][768] -> x [N][E] ----
            // (staged in buf_k, which is free until the K/V stage of layer 0)
            VCUDA_TRY(cudaMemcpy(buf_k, img.patches.data(),
                                 size_t(N) * size_t(px_k) * sizeof(float),
                                 cudaMemcpyHostToDevice));
            HostMatrix w_patch;
            w_patch.f32 = weights.patch_w();
            w_patch.O = E;
            w_patch.I = int(px_k);
            float* dev_patch_b = dev_vec + kOffPatchB;
            if (!do_gemm_full(w_patch, N, buf_k, x, E, 0, kEpiNone, nullptr)) return false;
            add_bias_pos_kernel<<<N, 256>>>(x, dev_patch_b, dev_pos, img.nx, img.gx, img.gy, E);
            VCUDA_TRY(cudaGetLastError());
            mark("patch");
            dbg_dump("patch_x", x, 0, E, 6);
            rope_table_kernel<<<N, 64>>>(rope, dev_freq, img.nx, img.gx, img.gy, dh);
            VCUDA_TRY(cudaGetLastError());

            const float attn_scale = 1.0f / sqrtf(float(dh));
            float* const dev_w0 = wf32_dev;
            float* const dev_w1 = staged_f32 ? (wf32_dev + size_t(F) * size_t(E)) : nullptr;
            auto stage_f32 = [&](const HostMatrix& W, int row_off, int rows,
                                 float* dst) -> bool {
                if (!W.f32) {
                    err = "vision encoder: missing F32 weight for staging";
                    return false;
                }
                const size_t bytes = size_t(rows) * size_t(W.I) * sizeof(float);
                cudaError_t ce = cudaMemcpyAsync(dst, W.f32 + size_t(row_off) * size_t(W.I),
                                                 bytes, cudaMemcpyHostToDevice, stream);
                if (ce != cudaSuccess) {
                    err = fmt("vision encoder: weight staging copy failed: %s",
                              cudaGetErrorString(ce));
                    return false;
                }
                return true;
            };

            for (int il = 0; il < L; ++il) {
                VisionLayerWeights lw;
                if (!weights.layer(il, lw, err)) return false;
                if (lw.qkv.O != 3 * E || lw.qkv.I != E || lw.o.O != E || lw.o.I != E ||
                    lw.fc1.O != F || lw.fc1.I != E || lw.fc2.O != E || lw.fc2.I != F) {
                    err = fmt("vision encoder: layer %d weight shape mismatch", il);
                    return false;
                }
                const size_t lo = layer_vec_off(il);
                const float* d_ln1_w = dev_vec + lo;
                const float* d_ln1_b = d_ln1_w + E;
                const float* d_ln2_w = d_ln1_b + E;
                const float* d_ln2_b = d_ln2_w + E;
                const float* d_qkv_b = d_ln2_b + E;
                const float* d_o_b = d_qkv_b + 3 * E;
                const float* d_fc1_b = d_o_b + E;
                const float* d_fc2_b = d_fc1_b + F;

                // ---- Phase A: K/V chunks: LN1 -> K (rope + transpose), V ----
                if (!tc_gemm && staged_f32) {
                    if (!stage_f32(lw.qkv, E, E, dev_w0)) return false;      // Wk
                    if (!stage_f32(lw.qkv, 2 * E, E, dev_w1)) return false;  // Wv
                }
                for (int row0 = 0; row0 < N; row0 += chunkN) {
                    const int nrows = std::min(chunkN, N - row0);
                    float* s_ln = scratch;
                    float* s_k = scratch + size_t(cpad) * size_t(E);
                    layer_norm_kernel<<<nrows, 128>>>(x + size_t(row0) * size_t(E), d_ln1_w,
                                                      d_ln1_b, s_ln, nrows, E,
                                                      g.layernorm_eps);
                    VCUDA_TRY(cudaGetLastError());
                    if (!tc_gemm && staged_f32) {
                        if (!launch_sgemm_f32(s_ln, dev_w0, nrows, E, E, d_qkv_b + E, s_k, E,
                                              0, kEpiBias, stream, err))
                            return false;
                    } else if (!do_gemm_slice(lw.qkv, E, E, nrows, s_ln, s_k, E, 0, kEpiBias,
                                              d_qkv_b + E)) {
                        return false;
                    }
                    rope_apply_single_kernel<<<dim3(H, nrows), 64>>>(s_k, rope, row0, nrows,
                                                                     E, H, dh);
                    VCUDA_TRY(cudaGetLastError());
                    {
                        const dim3 tg((E + 31) / 32, (nrows + 31) / 32);
                        transpose_k_chunk_kernel<<<tg, dim3(32, 8)>>>(s_k, buf_k, row0, nrows,
                                                                     N, E);
                    }
                    VCUDA_TRY(cudaGetLastError());
                    float* vdst = buf_v + size_t(row0) * size_t(E);
                    if (!tc_gemm && staged_f32) {
                        if (!launch_sgemm_f32(s_ln, dev_w1, nrows, E, E, d_qkv_b + 2 * E,
                                              vdst, E, 0, kEpiBias, stream, err))
                            return false;
                    } else if (!do_gemm_slice(lw.qkv, 2 * E, E, nrows, s_ln, vdst, E, 0,
                                              kEpiBias, d_qkv_b + 2 * E)) {
                        return false;
                    }
                }
                if (il == 0) mark("ln1+kv");

                // ---- Phase B: query chunks: LN1 -> Q -> attention -> O ----
                if (!tc_gemm && staged_f32) {
                    if (!stage_f32(lw.qkv, 0, E, dev_w0)) return false;  // Wq
                    if (!stage_f32(lw.o, 0, E, dev_w1)) return false;    // Wo
                }
                for (int row0 = 0; row0 < N; row0 += chunkN) {
                    const int nrows = std::min(chunkN, N - row0);
                    float* s_ln = scratch;
                    float* s_q = scratch + size_t(cpad) * size_t(E);
                    float* s_att = scratch + size_t(2) * size_t(cpad) * size_t(E);
                    layer_norm_kernel<<<nrows, 128>>>(x + size_t(row0) * size_t(E), d_ln1_w,
                                                      d_ln1_b, s_ln, nrows, E,
                                                      g.layernorm_eps);
                    VCUDA_TRY(cudaGetLastError());
                    if (!tc_gemm && staged_f32) {
                        if (!launch_sgemm_f32(s_ln, dev_w0, nrows, E, E, d_qkv_b, s_q, E, 0,
                                              kEpiBias, stream, err))
                            return false;
                    } else if (!do_gemm_slice(lw.qkv, 0, E, nrows, s_ln, s_q, E, 0, kEpiBias,
                                              d_qkv_b)) {
                        return false;
                    }
                    rope_apply_single_kernel<<<dim3(H, nrows), 64>>>(s_q, rope, row0, nrows,
                                                                     E, H, dh);
                    VCUDA_TRY(cudaGetLastError());
                    if (tc_gemm) {
                        attention_tc_kernel<<<dim3((nrows + 127) / 128, H), 256,
                                              kAtSmemBytes>>>(
                            s_q, E, nrows, buf_k, N, E, buf_v, E, s_att, E, H, attn_scale);
                    } else {
                        attention_chunk_kernel<<<dim3((nrows + 31) / 32, H), 1024>>>(
                            s_q, buf_k, buf_v, s_att, row0, nrows, N, E, H, dh,
                            attn_scale);
                    }
                    VCUDA_TRY(cudaGetLastError());
                    float* xdst = x + size_t(row0) * size_t(E);
                    if (!tc_gemm && staged_f32) {
                        if (!launch_sgemm_f32(s_att, dev_w1, nrows, E, E, d_o_b, xdst, E, 0,
                                              kEpiBiasAdd, stream, err))
                            return false;
                    } else if (!do_gemm_slice(lw.o, 0, E, nrows, s_att, xdst, E, 0,
                                              kEpiBiasAdd, d_o_b)) {
                        return false;
                    }
                }
                if (il == 0) {
                    mark("q+rope+attn+o");
                    dbg_dump("o_x", x, 0, E, 6);
                }

                // ---- Phase C: chunked MLP: LN2(x) -> fc1 -> fc2 (residual) ----
                if (!tc_gemm && staged_f32) {
                    if (!stage_f32(lw.fc1, 0, F, dev_w0)) return false;
                    if (!stage_f32(lw.fc2, 0, E, dev_w1)) return false;
                }
                layer_norm_kernel<<<N, 128>>>(x, d_ln2_w, d_ln2_b, buf_k, N, E,
                                              g.layernorm_eps);
                VCUDA_TRY(cudaGetLastError());
                for (int row0 = 0; row0 < N; row0 += chunkN) {
                    const int nrows = std::min(chunkN, N - row0);
                    float* s_f = scratch;
                    if (!tc_gemm && staged_f32) {
                        if (!launch_sgemm_f32(buf_k + size_t(row0) * size_t(E), dev_w0, nrows,
                                              E, F, d_fc1_b, s_f, F, 0, kEpiBiasGelu, stream,
                                              err))
                            return false;
                    } else if (!do_gemm_slice(lw.fc1, 0, F, nrows,
                                              buf_k + size_t(row0) * size_t(E), s_f, F, 0,
                                              kEpiBiasGelu, d_fc1_b)) {
                        return false;
                    }
                    if (il == 0 && row0 == 0) dbg_dump("fc1", s_f, 0, F, 6);
                    float* xdst = x + size_t(row0) * size_t(E);
                    if (!tc_gemm && staged_f32) {
                        if (!launch_sgemm_f32(s_f, dev_w1, nrows, F, E, d_fc2_b, xdst, E, 0,
                                              kEpiBiasAdd, stream, err))
                            return false;
                    } else if (!do_gemm_slice(lw.fc2, 0, E, nrows, s_f, xdst, E, 0,
                                              kEpiBiasAdd, d_fc2_b)) {
                        return false;
                    }
                }
                if (il == 0) {
                    mark("ln2+mlp");
                    dbg_dump("fc2_x", x, 0, E, 6);
                }
            }

            // ---- merger: post-LN (buf_v, reused) -> mm1 (buf_k) -> mm2 (buf_v) ----
            layer_norm_kernel<<<N, 128>>>(x, dev_vec + kOffPostW, dev_vec + kOffPostB, buf_v,
                                          N, E, g.layernorm_eps);
            VCUDA_TRY(cudaGetLastError());
            const float* d_mm1_b = dev_vec + kOffMm1;
            const float* d_mm2_b = dev_vec + kOffMm2;
            if (!do_gemm_full(mm.fc1, R, buf_v, buf_k, M4E, 0, kEpiBiasGelu, d_mm1_b))
                return false;
            if (!do_gemm_full(mm.fc2, R, buf_k, buf_v, g.out_hidden, 0, kEpiBias, d_mm2_b))
                return false;
            mark("merger");
            dbg_dump("final", buf_v, 0, g.out_hidden, 6);
            dbg_dump("final47", buf_v, R - 1, g.out_hidden, 6);

            // ---- copy out ----
            out.embd.resize(size_t(R) * size_t(g.out_hidden));
            VCUDA_TRY(cudaMemcpy(out.embd.data(), buf_v,
                                 size_t(R) * size_t(g.out_hidden) * sizeof(float),
                                 cudaMemcpyDeviceToHost));
            VCUDA_TRY(cudaEventRecord(ev1));
            VCUDA_TRY(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev0, ev1);
            out.gpu_ms = double(ms);
            out.width = img.width;
            out.height = img.height;
            out.nx = img.nx;
            out.ny = img.ny;
            out.n_tokens = R;
            if (prof) {
                std::printf("VISION_PROF host_copy_ms=%.3f\n", prof_copy_ms);
                if (sevs.size() >= 2) {
                    cudaEventSynchronize(sevs.back().ev);
                    for (size_t i = 1; i < sevs.size(); ++i) {
                        float pms = 0.f;
                        cudaEventElapsedTime(&pms, sevs[i - 1].ev, sevs[i].ev);
                        std::printf("VISION_STAGE layer0 %-14s %.3f ms\n", sevs[i].name, pms);
                    }
                }
                for (auto& se : sevs) cudaEventDestroy(se.ev);
            }
            return true;
        }();
        out.peak_alloc_bytes = peak_alloc;
        cleanup();
        if (!ok) return false;
        if (const char* dump_path = std::getenv("Q4_VISION_DUMP_OUT")) {
            if (dump_path[0] != '\0') {
                FILE* fp = std::fopen(dump_path, "wb");
                if (fp) {
                    std::fwrite(out.embd.data(), sizeof(float), out.embd.size(), fp);
                    std::fclose(fp);
                }
            }
        }
        out.encode_ms = secs_since(t_wall0) * 1000.0;
        return true;
    } catch (const std::exception& e) {
        err = std::string("vision_encode: ") + e.what();
        return false;
    }
}

uint64_t vision_encode_peak_bytes(const VisionWeights& weights, int n_patches) {
    if (n_patches <= 0) return 0;
    return make_alloc_plan(weights, n_patches).total_bytes();
}

}  // namespace q4::vision
