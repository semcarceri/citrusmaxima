// Clean-room Muse Glimmer 1.5 30B DFlash-2 5-layer bidirectional drafter.
// See mg_dflash.h for the interface and logging/M3 report for equations.
//
// All kernels are original CitrusMaxima sm_86 implementations; zero cuBLAS,
// zero third-party engine code. Build with -Xptxas=-O3,-v and verify zero
// stack frame / spill stores / spill loads for every kernel.

#include "mg/mg_dflash.h"
#include "mg/mg_config.h"
#include "mg/mg_dflash_fast.cuh"
#include "mg/mg_quant.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace mg {
namespace df {

namespace {

// ---------------------------------------------------------------------------
// Constants mirrored from mg::dflash (mg_config.h)
// ---------------------------------------------------------------------------
constexpr int kH = mg::kHidden;                 // 6656
constexpr int kF = mg::kFfn;                    // 19968
constexpr int kLayers = dflash::kLayers;        // 5
constexpr int kQHeads = dflash::kQHeads;        // 32
constexpr int kKVHeads = dflash::kKVHeads;      // 8
constexpr int kHeadDim = dflash::kHeadDim;      // 128
constexpr int kBlock = dflash::kBlockSize;      // 16
constexpr int kConvG = kH / dflash::kConvGroup; // 416 conv groups
constexpr int kConvProj = dflash::kConvProjRows;  // 1664
constexpr int kConvSideStride = 2 * kConvG;     // 832
constexpr int kQDim = kQHeads * kHeadDim;       // 4096
constexpr int kKVDim = kKVHeads * kHeadDim;     // 1024
constexpr int kFcIn = dflash::kFcOut;           // 33280
constexpr int kRank = dflash::kSelectorRank;    // 256
constexpr int kTopK = dflash::kSelectorTopK;    // 16
constexpr int kSwa = dflash::kSwaWindow;        // 2048
constexpr int kV = mg::kVocab;                  // 202048
constexpr int kMaskTok = dflash::kMaskToken;    // 201818
constexpr float kEps = 1e-5f;
constexpr float kAttnScale = mg::kAttnScale;    // 1/sqrt(128)
constexpr float kRopeTheta = mg::kRopeTheta;    // 500000

// Attention split-K configuration.
constexpr int kSplits = 16;
constexpr int kAttnTileKeys = 32;

// Head screen layout (IQ4_XS lm_head SoA tiles, mg_head.cuh layout).
constexpr int kHeadTileRows = 64;
constexpr int kHeadTileBytes = 64 * 136;  // 8704
constexpr int kHeadOffD2 = 0;
constexpr int kHeadOffSl = 256;
constexpr int kHeadOffQs = 512;
constexpr int kScreenWords = kH / 32;  // 208 uint32 per row
// Two-stage candidate shortlist: rough 1-bit screen keeps chunk top-64 over
// 4096-row chunks (50 chunks x 64 = 3200 partials) merged to top-512 per
// column; exact head unaries are then evaluated for those <=512 candidates and
// reduced to the exact top-16 per column used by the selector path. This gives
// ~100% top-16 recall (the 1-bit screen alone only reaches ~6/16).
constexpr int kCandTopK = 512;
constexpr int kScreenChunk = 4096;
constexpr int kScreenChunks = (kV + kScreenChunk - 1) / kScreenChunk;  // 50
constexpr int kChunkTopK = 64;
constexpr int kScreenPartial = kScreenChunks * kChunkTopK;  // 3200
constexpr int kHeadChunks = kH / 256;                       // 26

// ---------------------------------------------------------------------------
// Device constants (initialized once by ensure_tables)
// ---------------------------------------------------------------------------
__constant__ int8_t c_iq4[16];
__constant__ float c_iq4_abs[16];

bool g_tables_ready = false;
std::mutex g_tables_mu;

constexpr int8_t kHostIq4[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};
constexpr float kHostIq4Abs[16] = {
    127.f, 104.f, 83.f, 65.f, 49.f, 35.f, 22.f, 10.f, 1.f, 13.f, 25.f, 38.f, 53.f, 69.f, 89.f,
    113.f,
};

bool ensure_tables(std::string& err) {
    std::lock_guard<std::mutex> lk(g_tables_mu);
    if (g_tables_ready) return true;
    if (cudaMemcpyToSymbol(c_iq4, kHostIq4, sizeof(kHostIq4)) != cudaSuccess) {
        err = "dflash: cudaMemcpyToSymbol c_iq4 failed";
        return false;
    }
    if (cudaMemcpyToSymbol(c_iq4_abs, kHostIq4Abs, sizeof(kHostIq4Abs)) != cudaSuccess) {
        err = "dflash: cudaMemcpyToSymbol c_iq4_abs failed";
        return false;
    }
    g_tables_ready = true;
    return true;
}

// ---------------------------------------------------------------------------
// Basic device helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(uint32_t(b) << 16);
}
__device__ __forceinline__ float ld_f16_dev(const uint8_t* p) {
    uint16_t u;
    memcpy(&u, p, 2);
    return __half2float(__ushort_as_half(u));
}
__device__ __forceinline__ float warp_sum_f(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}
__device__ __forceinline__ void q4k_scale_min(int j, const uint8_t* q, uint32_t& d,
                                               uint32_t& m) {
    if (j < 4) {
        d = uint32_t(q[j] & 63u);
        m = uint32_t(q[j + 4] & 63u);
    } else {
        d = uint32_t((q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4));
        m = uint32_t((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}
// m16n8k16 FP32-accumulate FP16 MMA (row-major A, col-major B).
__device__ __forceinline__ void mma_m16n8k16(float c[4], const uint32_t a[4], uint32_t b0,
                                             uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Pack two Q4_K nibbles (consecutive K elements) into half2 bits.
__device__ __forceinline__ uint32_t q4k_pack_half2(uint16_t bytes, float d1, float m1,
                                                   int shift) {
    const int n0 = int((uint32_t(bytes) >> shift) & 0xFu);
    const int n1 = int((uint32_t(bytes) >> (8 + shift)) & 0xFu);
    const float w0 = fmaf(d1, float(n0), -m1);
    const float w1 = fmaf(d1, float(n1), -m1);
    const __half2 h = __floats2half2_rn(w0, w1);
    uint32_t u;
    memcpy(&u, &h, 4);
    return u;
}

// ---------------------------------------------------------------------------
// Q4_K GEMM for fixed BN=16 tokens: Y[T][O] = X[T][K] @ W[O][K]^T.
// Weights are pre-repacked into 16-row tile-major blocks at load:
//   W[(rt * nbk + kb) * 2304 bytes] = 16 rows x 144-byte Q4_K blocks.
// Each warp owns one 16-row tile, prefetches the next K-block into registers
// while computing the current one from shared memory, and double-buffers the
// shared FP16 X tile. Accumulation order (K-blocks ascending, k16 steps
// ascending) is identical to the original on-the-fly decoder.
// ---------------------------------------------------------------------------
template <int NW>
__global__ void __launch_bounds__(NW * 32) q4k_gemm16_kernel(
    const uint8_t* __restrict__ W0, const uint8_t* __restrict__ W1,
    const uint8_t* __restrict__ W2, int O0, int O1, int O2, int nt0, int nt1, int K,
    int valid_T, const float* __restrict__ X, float* __restrict__ Y0, float* __restrict__ Y1,
    float* __restrict__ Y2) {
    __shared__ __align__(16) uint16_t sX[2][16][264];
    __shared__ __align__(16) uint8_t sW[NW][2304];

    const int tid = int(threadIdx.x);
    const int bdim = NW * 32;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int gt = int(blockIdx.x) * NW + warp;
    const int nbk = K >> 8;
    const uint8_t* W = W0;
    float* Y = Y0;
    int O = O0;
    int rt = gt;
    if (gt >= nt0) {
        if (W1 != nullptr && gt < nt0 + nt1) {
            W = W1;
            Y = Y1;
            O = O1;
            rt = gt - nt0;
        } else if (W2 != nullptr) {
            W = W2;
            Y = Y2;
            O = O2;
            rt = gt - nt0 - nt1;
        } else {
            rt = 1 << 30;
        }
    }
    const int ntiles = O >> 4;
    const bool warp_active = (W != nullptr && rt < ntiles);

    float acc[2][4];
#pragma unroll
    for (int n = 0; n < 2; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[n][i] = 0.0f;

    uint4 pref[5];
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int i = 0; i < 5; ++i) pref[i] = zero4;

    auto load_w = [&](int kb) {
        if (!warp_active) return;
        const uint8_t* base = W + (size_t(rt) * size_t(nbk) + size_t(kb)) * 2304;
#pragma unroll
        for (int i = 0; i < 5; ++i) {
            const int chunk = lane + i * 32;
            if (chunk < 144) {
                pref[i] = *reinterpret_cast<const uint4*>(base + size_t(chunk) * 16);
            }
        }
    };
    auto store_w = [&]() {
        if (!warp_active) return;
        uint8_t* dst = sW[warp];
#pragma unroll
        for (int i = 0; i < 5; ++i) {
            const int chunk = lane + i * 32;
            if (chunk < 144) {
                *reinterpret_cast<uint4*>(dst + size_t(chunk) * 16) = pref[i];
            }
        }
    };
    auto load_x = [&](int kb, int buf) {
        const int k0 = kb * 256;
        for (int idx4 = tid; idx4 < 1024; idx4 += bdim) {
            const int t = idx4 >> 6;
            const int k4 = idx4 & 63;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t < valid_T) {
                v = *reinterpret_cast<const float4*>(X + size_t(t) * size_t(K) +
                                                     size_t(k0 + k4 * 4));
            }
            const __half2 h0 = __floats2half2_rn(v.x, v.y);
            const __half2 h1 = __floats2half2_rn(v.z, v.w);
            uint2 pk;
            memcpy(&pk.x, &h0, 4);
            memcpy(&pk.y, &h1, 4);
            *reinterpret_cast<uint2*>(&sX[buf][t][k4 * 4]) = pk;
        }
    };

    load_w(0);
    __syncwarp();
    store_w();
    load_x(0, 0);
    __syncthreads();

    for (int kb = 0; kb < nbk; ++kb) {
        const int buf = kb & 1;
        if (kb + 1 < nbk) {
            load_w(kb + 1);
            load_x(kb + 1, buf ^ 1);
        }
        if (warp_active) {
            const uint16_t* xg = &sX[buf][g][0];
            const uint16_t* x8 = &sX[buf][g + 8][0];
            const uint8_t* w0 = sW[warp] + g * 144;
            const uint8_t* w1 = sW[warp] + (g + 8) * 144;
            const float dbase0 = ld_f16_dev(w0);
            const float mbase0 = ld_f16_dev(w0 + 2);
            const float dbase1 = ld_f16_dev(w1);
            const float mbase1 = ld_f16_dev(w1 + 2);
#pragma unroll 4
            for (int sb = 0; sb < 8; ++sb) {
                uint32_t ds0, ms0, ds1, ms1;
                q4k_scale_min(sb, w0 + 4, ds0, ms0);
                q4k_scale_min(sb, w1 + 4, ds1, ms1);
                const float d0 = dbase0 * float(ds0);
                const float m0 = mbase0 * float(ms0);
                const float d1 = dbase1 * float(ds1);
                const float m1 = mbase1 * float(ms1);
                const int shift = (sb & 1) ? 4 : 0;
                const int base_off = (sb >> 1) * 32 + t4 * 2;
#pragma unroll
                for (int half16 = 0; half16 < 2; ++half16) {
                    const int qoff = base_off + (half16 ? 16 : 0);
                    const uint16_t q0a = *reinterpret_cast<const uint16_t*>(w0 + 16 + qoff);
                    const uint16_t q1a = *reinterpret_cast<const uint16_t*>(w1 + 16 + qoff);
                    const uint16_t q0b =
                        *reinterpret_cast<const uint16_t*>(w0 + 16 + qoff + 8);
                    const uint16_t q1b =
                        *reinterpret_cast<const uint16_t*>(w1 + 16 + qoff + 8);
                    const uint32_t avec[4] = {
                        q4k_pack_half2(q0a, d0, m0, shift),
                        q4k_pack_half2(q1a, d1, m1, shift),
                        q4k_pack_half2(q0b, d0, m0, shift),
                        q4k_pack_half2(q1b, d1, m1, shift),
                    };
                    const int kk = (sb * 2 + half16) * 16 + t4 * 2;
                    const uint32_t b00 =
                        *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(xg) +
                                                           size_t(kk) * 2);
                    const uint32_t b01 = *reinterpret_cast<const uint32_t*>(
                        reinterpret_cast<const uint8_t*>(xg) + size_t(kk + 8) * 2);
                    const uint32_t b10 =
                        *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(x8) +
                                                           size_t(kk) * 2);
                    const uint32_t b11 = *reinterpret_cast<const uint32_t*>(
                        reinterpret_cast<const uint8_t*>(x8) + size_t(kk + 8) * 2);
                    mma_m16n8k16(acc[0], avec, b00, b01);
                    mma_m16n8k16(acc[1], avec, b10, b11);
                }
            }
        }
        if (kb + 1 < nbk) {
            __syncwarp();
            store_w();
            __syncwarp();
            __syncthreads();
        }
    }

    if (!warp_active) return;
    // Epilogue: stage [16 tokens][16 output rows] in this warp's sW slice.
    float* sh = reinterpret_cast<float*>(&sW[warp][0]);
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        const int tok0 = n * 8 + 2 * t4;
        sh[tok0 * 16 + g] = acc[n][0];
        sh[(tok0 + 1) * 16 + g] = acc[n][1];
        sh[tok0 * 16 + g + 8] = acc[n][2];
        sh[(tok0 + 1) * 16 + g + 8] = acc[n][3];
    }
    __syncwarp();
    const int row_base = rt * 16;
    for (int i = lane; i < 256; i += 32) {
        const int tok = i >> 4;
        const int r = i & 15;
        const int orow = row_base + r;
        if (tok < valid_T && orow < O) {
            Y[size_t(tok) * size_t(O) + size_t(orow)] = sh[i];
        }
    }
}

void launch_q4k_gemm16_multi(const uint8_t* W0, const uint8_t* W1, const uint8_t* W2,
                             int O0, int O1, int O2, int K, int valid_T, const float* X,
                             float* Y0, float* Y1, float* Y2, cudaStream_t stream) {
    const int nt = (O0 + O1 + O2) / 16;
    const int nt0 = O0 / 16;
    const int nt1 = O1 / 16;
    if (nt <= 64) {
        const int blocks = (nt + 1) / 2;
        q4k_gemm16_kernel<2><<<blocks, 64, 0, stream>>>(
            W0, W1, W2, O0, O1, O2, nt0, nt1, K, valid_T, X, Y0, Y1, Y2);
    } else if (nt <= 512) {
        const int blocks = (nt + 3) / 4;
        q4k_gemm16_kernel<4><<<blocks, 128, 0, stream>>>(
            W0, W1, W2, O0, O1, O2, nt0, nt1, K, valid_T, X, Y0, Y1, Y2);
    } else {
        const int blocks = (nt + 7) / 8;
        q4k_gemm16_kernel<8><<<blocks, 256, 0, stream>>>(
            W0, W1, W2, O0, O1, O2, nt0, nt1, K, valid_T, X, Y0, Y1, Y2);
    }
}

void launch_q4k_gemm16(const uint8_t* W, int O, int K, int valid_T, const float* X, float* Y,
                       cudaStream_t stream) {
    launch_q4k_gemm16_multi(W, nullptr, nullptr, O, 0, 0, K, valid_T, X, Y, nullptr, nullptr,
                            stream);
}

// ---------------------------------------------------------------------------
// BF16 GEMM for fixed BN=16 tokens: Y[T][O] = X[T][K] @ W[O][K]^T.
// Scalar FP32 accumulate, 8 output rows per CTA, shared X tile 16x256 F32.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) bf16_gemm16_kernel(
    const uint16_t* __restrict__ W, int O, int K, int valid_T, const float* __restrict__ X,
    float* __restrict__ Y) {
    __shared__ float sX[16][256];
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int orow = int(blockIdx.x) * 8 + warp;

    float acc[16];
#pragma unroll
    for (int t = 0; t < 16; ++t) acc[t] = 0.0f;
    const bool active = (orow < O);

    for (int k0 = 0; k0 < K; k0 += 256) {
        for (int idx = tid; idx < 16 * 256; idx += 256) {
            const int t = idx >> 8;
            const int kk = idx & 255;
            const float v = (t < valid_T && k0 + kk < K) ? X[size_t(t) * K + k0 + kk] : 0.0f;
            sX[t][kk] = v;
        }
        __syncthreads();
        if (active) {
            float wv[8];
            const int k = k0 + lane * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                wv[j] = (k + j < K) ? bf16_to_f32(W[size_t(orow) * K + k + j]) : 0.0f;
            }
            const int kb = lane * 8;
#pragma unroll
            for (int t = 0; t < 16; ++t) {
                float s = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) s = fmaf(wv[j], sX[t][kb + j], s);
                acc[t] += s;
            }
        }
        __syncthreads();
    }
    if (!active) return;
#pragma unroll
    for (int t = 0; t < 16; ++t) {
        float v = warp_sum_f(acc[t]);
        if (lane == 0) Y[size_t(t) * O + orow] = v;
    }
}

void launch_bf16_gemm16(const uint16_t* W, int O, int K, int valid_T, const float* X, float* Y,
                        cudaStream_t stream) {
    const int blocks = (O + 7) / 8;
    bf16_gemm16_kernel<<<blocks, 256, 0, stream>>>(W, O, K, valid_T, X, Y);
}

// In-place BF16 -> FP16 conversion for the conv projections at load.
__global__ void __launch_bounds__(256) bf16_to_f16_inplace_kernel(uint16_t* __restrict__ p,
                                                                  size_t n) {
    const size_t i = size_t(blockIdx.x) * 256 + size_t(threadIdx.x);
    if (i >= n) return;
    const uint32_t u = uint32_t(p[i]) << 16;
    float f;
    memcpy(&f, &u, 4);
    p[i] = __half_as_ushort(__float2half_rn(f));
}

// FP16 tensor-core GEMM for fixed BN=16 tokens:
//   Y[T][O] = X[T][K] @ W[O][K]^T, W row-major FP16.
// One block owns one 16-row output tile; NW warps split K in blocks of 64 and
// reduce their FP32 partials in fixed warp order.
template <int NW>
__global__ void __launch_bounds__(NW * 32) f16_gemm16_kernel(
    const uint16_t* __restrict__ W, int O, int K, int valid_T,
    const float* __restrict__ X, float* __restrict__ Y) {
    __shared__ __align__(16) uint16_t sW[NW][16][64];
    __shared__ __align__(16) uint16_t sXv[NW][16][64];
    __shared__ float sPart[NW][16][16];
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int orow_base = int(blockIdx.x) * 16;
    const int nchunks = K >> 6;
    const int c0 = (nchunks * warp) / NW;
    const int c1 = (nchunks * (warp + 1)) / NW;
    const uint8_t* Wb = reinterpret_cast<const uint8_t*>(W);
    float acc[2][4];
#pragma unroll
    for (int n = 0; n < 2; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[n][i] = 0.0f;
    for (int ch = c0; ch < c1; ++ch) {
        const int k0 = ch * 64;
        uint16_t* sw = &sW[warp][0][0];
        for (int i = lane; i < 128; i += 32) {
            const int r = i >> 3;
            const int c = i & 7;
            const int orow = orow_base + r;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (orow < O) {
                v = *reinterpret_cast<const uint4*>(Wb + (size_t(orow) * size_t(K) + k0) * 2 +
                                                    size_t(c) * 16);
            }
            *reinterpret_cast<uint4*>(sw + (r * 64 + c * 8)) = v;
        }
        uint16_t* sx = &sXv[warp][0][0];
        for (int idx4 = lane; idx4 < 256; idx4 += 32) {
            const int t = idx4 >> 4;
            const int kf = idx4 & 15;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t < valid_T) {
                v = *reinterpret_cast<const float4*>(X + size_t(t) * size_t(K) +
                                                     size_t(k0 + kf * 4));
            }
            const __half2 h0 = __floats2half2_rn(v.x, v.y);
            const __half2 h1 = __floats2half2_rn(v.z, v.w);
            uint2 pk;
            memcpy(&pk.x, &h0, 4);
            memcpy(&pk.y, &h1, 4);
            *reinterpret_cast<uint2*>(sx + (t * 64 + kf * 4)) = pk;
        }
        __syncwarp();
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int kk = ks * 16 + t4 * 2;
            const uint8_t* w0 = reinterpret_cast<const uint8_t*>(sw + g * 64);
            const uint8_t* w1 = reinterpret_cast<const uint8_t*>(sw + (g + 8) * 64);
            const uint32_t a[4] = {
                *reinterpret_cast<const uint32_t*>(w0 + kk * 2),
                *reinterpret_cast<const uint32_t*>(w1 + kk * 2),
                *reinterpret_cast<const uint32_t*>(w0 + (kk + 8) * 2),
                *reinterpret_cast<const uint32_t*>(w1 + (kk + 8) * 2),
            };
            const uint8_t* x0 = reinterpret_cast<const uint8_t*>(sx + g * 64);
            const uint8_t* x8 = reinterpret_cast<const uint8_t*>(sx + (g + 8) * 64);
            const uint32_t b00 = *reinterpret_cast<const uint32_t*>(x0 + kk * 2);
            const uint32_t b01 = *reinterpret_cast<const uint32_t*>(x0 + (kk + 8) * 2);
            const uint32_t b10 = *reinterpret_cast<const uint32_t*>(x8 + kk * 2);
            const uint32_t b11 = *reinterpret_cast<const uint32_t*>(x8 + (kk + 8) * 2);
            mma_m16n8k16(acc[0], a, b00, b01);
            mma_m16n8k16(acc[1], a, b10, b11);
        }
        __syncwarp();
    }
    float* sp = &sPart[warp][0][0];
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        const int tok0 = n * 8 + 2 * t4;
        sp[tok0 * 16 + g] = acc[n][0];
        sp[(tok0 + 1) * 16 + g] = acc[n][1];
        sp[tok0 * 16 + g + 8] = acc[n][2];
        sp[(tok0 + 1) * 16 + g + 8] = acc[n][3];
    }
    __syncthreads();
    for (int i = tid; i < 256; i += NW * 32) {
        const int tok = i >> 4;
        const int r = i & 15;
        const int orow = orow_base + r;
        if (tok < valid_T && orow < O) {
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < NW; ++w) v += sPart[w][tok][r];
            Y[size_t(tok) * size_t(O) + size_t(orow)] = v;
        }
    }
}

void launch_f16_gemm16(const uint16_t* W, int O, int K, int valid_T, const float* X, float* Y,
                       cudaStream_t stream) {
    const int blocks = (O + 15) / 16;
    f16_gemm16_kernel<8><<<blocks, 256, 0, stream>>>(W, O, K, valid_T, X, Y);
}

// ---------------------------------------------------------------------------
// Norm / conv / SwiGLU / RoPE / embedding kernels
// ---------------------------------------------------------------------------
// Centered RMSNorm with gamma raw (applies 1 + w unless direct != 0):
// Y[t] = x/sqrt(mean(x^2)+eps) * (direct ? w : 1+w).
__global__ void __launch_bounds__(256) center_norm_kernel(
    const float* __restrict__ X, const float* __restrict__ gamma, int valid_T, int H,
    int direct, float* __restrict__ Y) {
    __shared__ float sh[8];
    const int t = int(blockIdx.x);
    if (t >= valid_T) return;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* src = X + size_t(t) * H;
    float ss = 0.0f;
    for (int i = tid; i < H; i += 256) {
        const float v = src[i];
        ss = fmaf(v, v, ss);
    }
    ss = warp_sum_f(ss);
    if (lane == 0) sh[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? sh[lane] : 0.0f;
        s = warp_sum_f(s);
        if (lane == 0) sh[0] = s;
    }
    __syncthreads();
    const float inv = rsqrtf(sh[0] / float(H) + kEps);
    float* dst = Y + size_t(t) * H;
    for (int i = tid; i < H; i += 256) {
        const float g = direct ? gamma[i] : (1.0f + gamma[i]);
        dst[i] = src[i] * inv * g;
    }
}

// Final norm for draft columns 1..15 -> out rows 0..14; row 15 zero.
__global__ void __launch_bounds__(256) draft_final_norm_kernel(
    const float* __restrict__ X, const float* __restrict__ gamma, int H, int direct,
    float* __restrict__ Y) {
    __shared__ float sh[8];
    const int r = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (r >= 15) {
        for (int i = tid; i < H; i += 256) Y[size_t(r) * H + i] = 0.0f;
        return;
    }
    const float* src = X + size_t(r + 1) * H;  // block columns 1..15
    float ss = 0.0f;
    for (int i = tid; i < H; i += 256) {
        const float v = src[i];
        ss = fmaf(v, v, ss);
    }
    ss = warp_sum_f(ss);
    if (lane == 0) sh[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? sh[lane] : 0.0f;
        s = warp_sum_f(s);
        if (lane == 0) sh[0] = s;
    }
    __syncthreads();
    const float inv = rsqrtf(sh[0] / float(H) + kEps);
    float* dst = Y + size_t(r) * H;
    for (int i = tid; i < H; i += 256) {
        const float g = direct ? gamma[i] : (1.0f + gamma[i]);
        dst[i] = src[i] * inv * g;
    }
}

// Per-head weightless RMSNorm * learned gain (direct w, or 1+w when centered).
__global__ void __launch_bounds__(256) head_norm_gain_kernel(
    const float* __restrict__ src, const float* __restrict__ gain, float* __restrict__ dst,
    int nrows, int centered_gain) {
    const int row = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    if (row >= nrows) return;
    const int lane = int(threadIdx.x) & 31;
    const float4 v = *reinterpret_cast<const float4*>(src + size_t(row) * kHeadDim + lane * 4);
    float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    ss = warp_sum_f(ss);
    const float inv = rsqrtf(ss / float(kHeadDim) + kEps);
    float4 g = *reinterpret_cast<const float4*>(gain + lane * 4);
    if (centered_gain) {
        g.x += 1.0f;
        g.y += 1.0f;
        g.z += 1.0f;
        g.w += 1.0f;
    }
    float4 o;
    o.x = v.x * inv * g.x;
    o.y = v.y * inv * g.y;
    o.z = v.z * inv * g.z;
    o.w = v.w * inv * g.w;
    *reinterpret_cast<float4*>(dst + size_t(row) * kHeadDim + lane * 4) = o;
}

// (M6 Rank 5: the legacy FP32-sincosf rope_neox_kernel was replaced by
// dfast::rope_neox_f64tab_kernel in mg/mg_dflash_fast.cuh, which reads the
// FP64-precomputed cos/sin table shared with the target engine.)

// Convert F32 [16][1024] -> FP16 noise K/V buffers.
__global__ void __launch_bounds__(256) f32_to_f16_kernel(
    const float* __restrict__ src, uint16_t* __restrict__ dst, int total) {
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i < total) dst[i] = __half_as_ushort(__float2half_rn(src[i]));
}

// Input block construction: x[0] = anchor, x[1..15] = mask embedding.
__global__ void __launch_bounds__(256) init_x_kernel(
    const float* __restrict__ anchor, const float* __restrict__ mask,
    float* __restrict__ x) {
    const int idx = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int total = 16 * kH;
    if (idx >= total) return;
    const int t = idx / kH;
    const int e = idx - t * kH;
    x[idx] = (t == 0) ? anchor[e] : mask[e];
}

__device__ __forceinline__ int conv_base_off(int side, int tap, int swap) {
    return swap ? (tap * 2 + side) * kH : (side * 2 + tap) * kH;
}
__device__ __forceinline__ int conv_dyn_off(int side, int tap, int g, int layout) {
    if (layout == 0) return (side * 2 + tap) * kConvG + g;
    if (layout == 1) return (tap * 2 + side) * kConvG + g;
    if (layout == 2) return g * 4 + side * 2 + tap;
    return side * 2 * kConvG + g * 2 + tap;
}

// Grouped dynamic causal convolution, prepare side (side=0).
// xconv[t,e] = c0(t,e)*hn[t,e] + (t>0 ? c1(t,e)*hn[t-1,e] : 0)
// c = (base_plus1 ? 1 : 0) + base[side,tap,e] + dyn[t, layout(side,tap,e/16)]
__global__ void __launch_bounds__(256) conv_prep_kernel(
    const float* __restrict__ hn, const float* __restrict__ base,
    const float* __restrict__ dyn, int base_plus1, int base_swap, int dyn_layout,
    float* __restrict__ xconv) {
    const int t = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const float add1 = base_plus1 ? 1.0f : 0.0f;
    for (int e = tid; e < kH; e += 256) {
        const int g = e >> 4;
        const float base0 = add1 + base[conv_base_off(0, 0, base_swap) + e];
        const float base1 = add1 + base[conv_base_off(0, 1, base_swap) + e];
        const float c0 =
            base0 + dyn[size_t(t) * kConvProj + conv_dyn_off(0, 0, g, dyn_layout)];
        const float c1 =
            base1 + dyn[size_t(t) * kConvProj + conv_dyn_off(0, 1, g, dyn_layout)];
        float v = c0 * hn[size_t(t) * kH + e];
        if (t > 0) v = fmaf(c1, hn[size_t(t - 1) * kH + e], v);
        xconv[size_t(t) * kH + e] = v;
    }
}

// Finish-side conv (side=1) + residual add into X.
__global__ void __launch_bounds__(256) conv_finish_add_kernel(
    const float* __restrict__ proj, const float* __restrict__ base,
    const float* __restrict__ dyn, int base_plus1, int base_swap, int dyn_layout,
    float* __restrict__ x) {
    const int t = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const float add1 = base_plus1 ? 1.0f : 0.0f;
    const float* base0s = base + conv_base_off(1, 0, base_swap);
    const float* base1s = base + conv_base_off(1, 1, base_swap);
    for (int e = tid; e < kH; e += 256) {
        const int g = e >> 4;
        const float c0 =
            add1 + base0s[e] + dyn[size_t(t) * kConvProj + conv_dyn_off(1, 0, g, dyn_layout)];
        const float c1 =
            add1 + base1s[e] + dyn[size_t(t) * kConvProj + conv_dyn_off(1, 1, g, dyn_layout)];
        const float p0 = proj[size_t(t) * kH + e];
        float v = c0 * p0;
        if (t > 0) v = fmaf(c1, proj[size_t(t - 1) * kH + e], v);
        x[size_t(t) * kH + e] += v;
    }
}

__global__ void __launch_bounds__(256) res_add_kernel(
    const float* __restrict__ proj, float* __restrict__ x, int T, int H) {
    const int t = int(blockIdx.x);
    if (t >= T) return;
    const int tid = int(threadIdx.x);
    for (int e = tid; e < H; e += 256) x[size_t(t) * H + e] += proj[size_t(t) * H + e];
}

__global__ void __launch_bounds__(256) swiglu_kernel(
    const float* __restrict__ gate, const float* __restrict__ up, int total,
    float* __restrict__ out) {
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i >= total) return;
    const float g = gate[i];
    const float silu = g / (1.0f + __expf(-g));
    out[i] = silu * up[i];
}

// Debug: reorder fc input tap slots per token (reverse 5 slots).
__global__ void __launch_bounds__(256) fc_rev_kernel(
    const float* __restrict__ src, float* __restrict__ dst, int T, int rev) {
    const size_t total = size_t(T) * size_t(kFcIn);
    for (size_t i = size_t(blockIdx.x) * 256 + size_t(threadIdx.x); i < total;
         i += size_t(gridDim.x) * 256) {
        const int e = int(i % size_t(kH));
        const int slot = int((i / size_t(kH)) % 5);
        const int t = int(i / size_t(kFcIn));
        const int ns = rev ? (4 - slot) : slot;
        dst[(size_t(t) * 5 + size_t(ns)) * size_t(kH) + size_t(e)] = src[i];
    }
}

// (M6 Rank 5: the legacy FP32-sincosf ctx_kv_store_kernel was replaced by
// dfast::ctx_kv_store_f64tab_kernel in mg/mg_dflash_fast.cuh.)

// ---------------------------------------------------------------------------
// Split-K bidirectional sliding-window GQA attention.
//   grid = (kSplits, 8 kv heads, 2 token groups); block = 256 (8 warps).
//   Warp w handles noise token t = token_group*8 + w and all 4 Q heads of
//   kv_head g. Context keys cover the common range [ctx_lo, pos-1] split
//   across kSplits; per-query window masking skips keys with
//   (pos + t - kpos) > 2047. Split 0 additionally includes all 16 noise keys
//   (bidirectional; sliding window includes pos..pos+15).
// ---------------------------------------------------------------------------
__device__ __forceinline__ void load_half4_shared(const uint16_t* row, int lane, float* out) {
    const uint32_t h0 = *reinterpret_cast<const uint32_t*>(row + lane * 4);
    const uint32_t h1 = *reinterpret_cast<const uint32_t*>(row + lane * 4 + 2);
    __half2 a, b;
    memcpy(&a, &h0, 4);
    memcpy(&b, &h1, 4);
    const float2 fa = __half22float2(a);
    const float2 fb = __half22float2(b);
    out[0] = fa.x;
    out[1] = fa.y;
    out[2] = fb.x;
    out[3] = fb.y;
}

__global__ void __launch_bounds__(256) attn_split_kernel(
    const float* __restrict__ qpost, const uint16_t* __restrict__ k_ring,
    const uint16_t* __restrict__ v_ring, const uint16_t* __restrict__ noise_k,
    const uint16_t* __restrict__ noise_v, const int* __restrict__ pos_dev,
    float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l,
    int flags) {
    __shared__ __align__(16) uint4 sK[kAttnTileKeys][16];
    __shared__ __align__(16) uint4 sV[kAttnTileKeys][16];

    const int split = int(blockIdx.x);
    const int g = int(blockIdx.y);
    const int tgroup = int(blockIdx.z);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int t = tgroup * 8 + warp;
    const int pos = *pos_dev;

    // Query vectors for 4 heads of this kv head.
    float qv[4][4];
#pragma unroll
    for (int hh = 0; hh < 4; ++hh) {
        const int qh = g * 4 + hh;
        const float4 q4 = *reinterpret_cast<const float4*>(
            qpost + size_t(t) * kQDim + qh * kHeadDim + lane * 4);
        qv[hh][0] = q4.x;
        qv[hh][1] = q4.y;
        qv[hh][2] = q4.z;
        qv[hh][3] = q4.w;
    }
    float acc[4][4];
    float m[4], l[4];
#pragma unroll
    for (int hh = 0; hh < 4; ++hh) {
        m[hh] = -1.0e30f;
        l[hh] = 0.0f;
#pragma unroll
        for (int d = 0; d < 4; ++d) acc[hh][d] = 0.0f;
    }

    const int ctx_lo = (pos > (kSwa - 1)) ? (pos - (kSwa - 1)) : 0;
    const int ctx_hi = pos - 1;
    const int nctx = (flags & 2) ? 0 : ((ctx_hi >= ctx_lo) ? (ctx_hi - ctx_lo + 1) : 0);
    const int chunk = (nctx + kSplits - 1) / kSplits;
    const int cbeg = split * chunk;
    const int cend = (cbeg + chunk < nctx) ? (cbeg + chunk) : nctx;

    // ---- context keys for this split ----
    for (int ci = cbeg; ci < cend; ci += kAttnTileKeys) {
        const int n = (cend - ci < kAttnTileKeys) ? (cend - ci) : kAttnTileKeys;
        for (int i = tid; i < n * 16; i += 256) {
            const int key = i >> 4;
            const int chunk16 = i & 15;
            const int slot = (ctx_lo + ci + key) & (kSwa - 1);
            const size_t off = size_t(slot) * kKVDim + size_t(g) * kHeadDim + chunk16 * 8;
            sK[key][chunk16] = *reinterpret_cast<const uint4*>(k_ring + off);
            sV[key][chunk16] = *reinterpret_cast<const uint4*>(v_ring + off);
        }
        __syncthreads();
        for (int key = 0; key < n; ++key) {
            const int kpos = ctx_lo + ci + key;
            const bool in_win = (pos + t - kpos) <= (kSwa - 1);
            if (in_win) {
                float kv[4];
                load_half4_shared(reinterpret_cast<const uint16_t*>(sK[key]), lane, kv);
                float vv[4];
                load_half4_shared(reinterpret_cast<const uint16_t*>(sV[key]), lane, vv);
#pragma unroll
                for (int hh = 0; hh < 4; ++hh) {
                    float dot = qv[hh][0] * kv[0] + qv[hh][1] * kv[1] + qv[hh][2] * kv[2] +
                                qv[hh][3] * kv[3];
                    dot = warp_sum_f(dot);
                    const float score = dot * kAttnScale;
                    if (score > m[hh]) {
                        const float alpha = __expf(m[hh] - score);
                        l[hh] = l[hh] * alpha + 1.0f;
                        m[hh] = score;
#pragma unroll
                        for (int d = 0; d < 4; ++d) acc[hh][d] = fmaf(acc[hh][d], alpha, vv[d]);
                    } else {
                        const float wgt = __expf(score - m[hh]);
                        l[hh] += wgt;
#pragma unroll
                        for (int d = 0; d < 4; ++d) acc[hh][d] = fmaf(wgt, vv[d], acc[hh][d]);
                    }
                }
            }
        }
        __syncthreads();
    }

    // ---- noise keys (all 16 columns, bidirectional; split 0 only) ----
    if (split == 0) {
        for (int j0 = 0; j0 < kBlock; j0 += kAttnTileKeys) {
            const int n = (kBlock - j0 < kAttnTileKeys) ? (kBlock - j0) : kAttnTileKeys;
            for (int i = tid; i < n * 16; i += 256) {
                const int key = i >> 4;
                const int chunk16 = i & 15;
                const size_t off = size_t(j0 + key) * kKVDim + size_t(g) * kHeadDim + chunk16 * 8;
                sK[key][chunk16] = *reinterpret_cast<const uint4*>(noise_k + off);
                sV[key][chunk16] = *reinterpret_cast<const uint4*>(noise_v + off);
            }
            __syncthreads();
            for (int key = 0; key < n; ++key) {
                if ((flags & 1) && (j0 + key) > t) continue;
                float kv[4];
                load_half4_shared(reinterpret_cast<const uint16_t*>(sK[key]), lane, kv);
                float vv[4];
                load_half4_shared(reinterpret_cast<const uint16_t*>(sV[key]), lane, vv);
#pragma unroll
                for (int hh = 0; hh < 4; ++hh) {
                    float dot = qv[hh][0] * kv[0] + qv[hh][1] * kv[1] + qv[hh][2] * kv[2] +
                                qv[hh][3] * kv[3];
                    dot = warp_sum_f(dot);
                    const float score = dot * kAttnScale;
                    if (score > m[hh]) {
                        const float alpha = __expf(m[hh] - score);
                        l[hh] = l[hh] * alpha + 1.0f;
                        m[hh] = score;
#pragma unroll
                        for (int d = 0; d < 4; ++d) acc[hh][d] = fmaf(acc[hh][d], alpha, vv[d]);
                    } else {
                        const float wgt = __expf(score - m[hh]);
                        l[hh] += wgt;
#pragma unroll
                        for (int d = 0; d < 4; ++d) acc[hh][d] = fmaf(wgt, vv[d], acc[hh][d]);
                    }
                }
            }
            __syncthreads();
        }
    }

    // Write per-(split, token, head) partials.
#pragma unroll
    for (int hh = 0; hh < 4; ++hh) {
        const int qh = g * 4 + hh;
        const size_t pidx = (size_t(split) * kBlock + t) * kQHeads + qh;
        float* dst = part_acc + pidx * kHeadDim + lane * 4;
        *reinterpret_cast<float4*>(dst) =
            make_float4(acc[hh][0], acc[hh][1], acc[hh][2], acc[hh][3]);
        if (lane == 0) {
            part_m[pidx] = m[hh];
            part_l[pidx] = l[hh];
        }
    }
}

// Merge partials across splits; writes attn_out[token][4096] F32.
__global__ void __launch_bounds__(128) attn_combine_kernel(
    const float* __restrict__ part_acc, const float* __restrict__ part_m,
    const float* __restrict__ part_l, float* __restrict__ attn_out) {
    const int t = int(blockIdx.x);
    const int g = int(blockIdx.y);
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qh = g * 4 + warp;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m = -1.0e30f;
    float l = 0.0f;
    for (int s = 0; s < kSplits; ++s) {
        const size_t pidx = (size_t(s) * kBlock + t) * kQHeads + qh;
        const float ls = part_l[pidx];
        if (ls <= 0.0f) continue;
        const float ms = part_m[pidx];
        const float4 a4 =
            *reinterpret_cast<const float4*>(part_acc + pidx * kHeadDim + lane * 4);
        const float mn = fmaxf(m, ms);
        const float am = __expf(m - mn);
        const float as = __expf(ms - mn);
        l = l * am + ls * as;
        acc[0] = fmaf(acc[0], am, as * a4.x);
        acc[1] = fmaf(acc[1], am, as * a4.y);
        acc[2] = fmaf(acc[2], am, as * a4.z);
        acc[3] = fmaf(acc[3], am, as * a4.w);
        m = mn;
    }
    const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float4 o = make_float4(acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv);
    *reinterpret_cast<float4*>(attn_out + size_t(t) * kQDim + size_t(qh) * kHeadDim +
                               lane * 4) = o;
}

// ---------------------------------------------------------------------------
// IQ4_XS head screen + exact candidate raw unaries
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(32) build_hsign_kernel(
    const float* __restrict__ h, uint32_t* __restrict__ out) {
    const int col = int(blockIdx.x);
    const int word = int(blockIdx.y);
    const int lane = int(threadIdx.x);
    if (col >= 15 || word >= kScreenWords) return;
    const float v = h[size_t(col) * kH + size_t(word) * 32 + lane];
    const unsigned mask = __ballot_sync(0xffffffffu, v >= 0.0f);
    if (lane == 0) out[size_t(col) * kScreenWords + word] = mask;
}

// Build 1-bit IQ4_XS sign screen + per-row mean |w| from shared SoA head tiles.
__global__ void __launch_bounds__(256) build_screen_kernel(
    const uint8_t* __restrict__ head_soa, int V, int K, uint32_t* __restrict__ screen,
    float* __restrict__ row_scale_acc) {
    const int tile_row = int(blockIdx.x);
    const int c = int(blockIdx.y);
    const int nb = K >> 8;
    const int words = K >> 5;
    const int tid = int(threadIdx.x);
    for (int wi = tid; wi < 64 * 8; wi += 256) {
        const int row_in = wi >> 3;
        const int ib = wi & 7;
        const int row = tile_row * 64 + row_in;
        if (row >= V) continue;
        const uint8_t* tile =
            head_soa + (size_t(tile_row) * size_t(nb) + size_t(c)) * size_t(kHeadTileBytes);
        const uint32_t d2 = *reinterpret_cast<const uint32_t*>(tile + kHeadOffD2 + row_in * 4);
        const uint32_t sl4 = *reinterpret_cast<const uint32_t*>(tile + kHeadOffSl + row_in * 4);
        const float d = __half2float(__ushort_as_half(uint16_t(d2 & 0xFFFFu)));
        const uint32_t sh = d2 >> 16;
        const int ls = int((sl4 >> (8 * (ib >> 1)) >> (4 * (ib & 1))) & 0xFu) |
                       (int((sh >> (2 * ib)) & 3u) << 4);
        const float A = d * float(ls - 32);
        uint4 raw = *reinterpret_cast<const uint4*>(
            tile + kHeadOffQs + row_in * 128 + ib * 16);
        uint8_t qb[16];
        memcpy(qb, &raw, 16);
        uint32_t word = 0;
        float sumabs = 0.0f;
        // IQ4_XS k32 block layout (matches decode_chunk / soa_decode8):
        //   bytes 0..7  low nibbles  -> elements  0.. 7
        //   bytes 8..15 low nibbles  -> elements  8..15
        //   bytes 0..7  high nibbles -> elements 16..23
        //   bytes 8..15 high nibbles -> elements 24..31
        for (int j = 0; j < 8; ++j) {
            const int n0 = int(qb[j] & 0xFu);
            const int n1 = int(qb[8 + j] & 0xFu);
            const int n2 = int(qb[j] >> 4);
            const int n3 = int(qb[8 + j] >> 4);
            if (n0 >= 8) word |= (1u << j);
            if (n1 >= 8) word |= (1u << (8 + j));
            if (n2 >= 8) word |= (1u << (16 + j));
            if (n3 >= 8) word |= (1u << (24 + j));
            sumabs += fabsf(A) * (c_iq4_abs[n0] + c_iq4_abs[n1] + c_iq4_abs[n2] + c_iq4_abs[n3]);
        }
        if (A < 0.0f) word ^= 0xFFFFFFFFu;
        screen[size_t(row) * size_t(words) + size_t(c) * 8 + ib] = word;
        atomicAdd(&row_scale_acc[row], sumabs);
    }
}

__global__ void __launch_bounds__(256) row_scale_finalize_kernel(
    float* __restrict__ row_scale, int V, float invK) {
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i < V) row_scale[i] *= invK;
}

// Approximate unary scores for all 15 columns over the whole vocab:
// score = row_scale[row] * (K - 2 * popcount(sign(row) XOR sign(h))).
// hsign (15 x 208 words) is staged in shared memory once per block and both
// the screen words and hsign reads are consecutive-word coalesced (32 lanes
// read 128 contiguous bytes per warp instruction).
__global__ void __launch_bounds__(256) screen_scores_kernel(
    const uint32_t* __restrict__ screen, const float* __restrict__ row_scale,
    const uint32_t* __restrict__ hsign, int V, float* __restrict__ scores) {
    __shared__ uint32_t shs[15 * kScreenWords];
    const int tid = int(threadIdx.x);
    for (int i = tid; i < 15 * kScreenWords; i += 256) shs[i] = hsign[i];
    __syncthreads();
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (int(blockIdx.x) * 8 + warp) * 2;
    if (row0 >= V) return;
    const int row1 = row0 + 1;
    const bool has1 = row1 < V;
    int mism[15];  // packed: low 16 bits = row0 mismatches, high 16 = row1
#pragma unroll
    for (int c = 0; c < 15; ++c) mism[c] = 0;
    const uint32_t* s0 = screen + size_t(row0) * kScreenWords;
    const uint32_t* s1 = has1 ? (screen + size_t(row1) * kScreenWords) : s0;
    for (int w = lane; w < kScreenWords; w += 32) {
        const uint32_t w0 = s0[w];
        const uint32_t w1 = s1[w];
#pragma unroll
        for (int c = 0; c < 15; ++c) {
            const uint32_t h = shs[c * kScreenWords + w];
            mism[c] += __popc(w0 ^ h) + (__popc(w1 ^ h) << 16);
        }
    }
    const float sc0 = row_scale[row0];
    const float sc1 = has1 ? row_scale[row1] : 0.0f;
#pragma unroll
    for (int c = 0; c < 15; ++c) {
        int mm = mism[c];
        for (int off = 16; off > 0; off >>= 1)
            mm += __shfl_xor_sync(0xffffffffu, mm, off);
        if (lane == 0) {
            const int sm0 = mm & 0xFFFF;
            const int sm1 = (mm >> 16) & 0xFFFF;
            scores[size_t(c) * V + row0] = sc0 * (float(kH) - 2.0f * float(sm0));
            if (has1) scores[size_t(c) * V + row1] = sc1 * (float(kH) - 2.0f * float(sm1));
        }
    }
}

// Chunk top-64 selection over kScreenChunk (4096) approximate scores.
// (Repeated selection scans only 16 shared floats/thread/pass = 256 LDS/thread;
// a full 4096 bitonic network touched ~34x more shared traffic and measured
// 1.74 ms vs 0.62 ms, so partial keeps the scan while merge uses bitonic.)
__global__ void __launch_bounds__(256) topk_partial_kernel(
    const float* __restrict__ scores, int V, float* __restrict__ pvals,
    int* __restrict__ pids) {
    __shared__ float sv[kScreenChunk];
    __shared__ float rv[8];
    __shared__ int ri[8];
    const int chunk = int(blockIdx.x);
    const int col = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int start = chunk * kScreenChunk;
    const int n = (V - start < kScreenChunk) ? (V - start) : kScreenChunk;
    for (int i = tid; i < kScreenChunk; i += 256) {
        sv[i] = (i < n) ? scores[size_t(col) * V + start + i] : -3.4e38f;
    }
    __syncthreads();
    for (int pass = 0; pass < kChunkTopK; ++pass) {
        float best = -3.4e38f;
        int bi = 0;
        for (int i = tid; i < kScreenChunk; i += 256) {
            const float v = sv[i];
            if (v > best || (v == best && i < bi)) {
                best = v;
                bi = i;
            }
        }
        const int lane = tid & 31;
        const int warp = tid >> 5;
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > best || (ov == best && oi < bi)) {
                best = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            rv[warp] = best;
            ri[warp] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float b = rv[0];
            int bidx = ri[0];
            for (int w = 1; w < 8; ++w) {
                if (rv[w] > b || (rv[w] == b && ri[w] < bidx)) {
                    b = rv[w];
                    bidx = ri[w];
                }
            }
            const size_t pidx =
                (size_t(col) * kScreenChunks + size_t(chunk)) * kChunkTopK + pass;
            pvals[pidx] = b;
            pids[pidx] = start + bidx;
            sv[bidx] = -3.4e38f;
        }
        __syncthreads();
    }
}

// Deterministic top-K pre-sort: shared-memory bitonic sort of
// (value, tag) pairs ordered by (value desc, original position asc), where
// tag = (pos << 18) | token_id. Produces the exact same selected candidates
// and ordering as repeated-max selection, in a single sorted network.
template <int MAXN>
__device__ __forceinline__ void bitonic_topk_sort(float* sv, uint32_t* stag, int tid) {
    auto better = [](float va, uint32_t ta, float vb, uint32_t tb) {
        return (va > vb) || (va == vb && ta < tb);
    };
    for (int k = 2; k <= MAXN; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < MAXN; i += 256) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const bool pr = better(sv[i], stag[i], sv[ixj], stag[ixj]);
                    const bool asc_block = ((i & k) == 0);
                    if (asc_block ? !pr : pr) {
                        const float tv = sv[i];
                        sv[i] = sv[ixj];
                        sv[ixj] = tv;
                        const uint32_t tt = stag[i];
                        stag[i] = stag[ixj];
                        stag[ixj] = tt;
                    }
                }
            }
            __syncthreads();
        }
    }
}

// Merge kScreenPartial per-chunk candidates into the top-kCandTopK (512)
// exact-unary candidates per column.
__global__ void __launch_bounds__(256) topk_merge_kernel(
    const float* __restrict__ pvals, const int* __restrict__ pids, int* __restrict__ out_ids,
    float* __restrict__ out_vals) {
    constexpr int kPad = 4096;  // >= kScreenPartial (3200)
    __shared__ float sv[kPad];
    __shared__ uint32_t stag[kPad];
    const int col = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    for (int i = tid; i < kPad; i += 256) {
        if (i < kScreenPartial) {
            sv[i] = pvals[size_t(col) * kScreenPartial + i];
            stag[i] = (uint32_t(i) << 18) |
                      (uint32_t(pids[size_t(col) * kScreenPartial + i]) & 0x3FFFFu);
        } else {
            sv[i] = -3.4e38f;
            stag[i] = 0xFFFFFFFFu;
        }
    }
    __syncthreads();
    bitonic_topk_sort<kPad>(sv, stag, tid);
    const size_t obase = size_t(col) * kCandTopK;
    for (int i = tid; i < kCandTopK; i += 256) {
        out_vals[obase + i] = sv[i];
        out_ids[obase + i] = int(stag[i] & 0x3FFFFu);
    }
}

// Exact top-16 reduction over the <=512 exact unary logits per column.
__global__ void __launch_bounds__(256) topk_exact_kernel(
    const int32_t* __restrict__ big_ids, const float* __restrict__ big_vals,
    int* __restrict__ out_ids, float* __restrict__ out_vals) {
    __shared__ float sv[kCandTopK];
    __shared__ int si[kCandTopK];
    __shared__ float rv[8];
    __shared__ int ri[8];
    const int col = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    for (int i = tid; i < kCandTopK; i += 256) {
        sv[i] = big_vals[size_t(col) * kCandTopK + i];
        si[i] = big_ids[size_t(col) * kCandTopK + i];
    }
    __syncthreads();
    for (int pass = 0; pass < kTopK; ++pass) {
        float best = -3.4e38f;
        int bi = 0;
        for (int i = tid; i < kCandTopK; i += 256) {
            const float v = sv[i];
            if (v > best || (v == best && i < bi)) {
                best = v;
                bi = i;
            }
        }
        const int lane = tid & 31;
        const int warp = tid >> 5;
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > best || (ov == best && oi < bi)) {
                best = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            rv[warp] = best;
            ri[warp] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float b = rv[0];
            int bidx = ri[0];
            for (int w = 1; w < 8; ++w) {
                if (rv[w] > b || (rv[w] == b && ri[w] < bidx)) {
                    b = rv[w];
                    bidx = ri[w];
                }
            }
            const size_t oidx = size_t(col) * kTopK + pass;
            out_vals[oidx] = b;
            out_ids[oidx] = si[bidx];
            sv[bidx] = -3.4e38f;
        }
        __syncthreads();
    }
}

// Exact raw unary logits for the <= 240 shortlisted candidates, decoded from
// the shared main-engine IQ4_XS SoA head tiles (no weight duplication).
__global__ void __launch_bounds__(256) head_exact_unary_kernel(
    const uint8_t* __restrict__ head_soa, const float* __restrict__ h_draft,
    const int* __restrict__ cand_ids, float* __restrict__ cand_unary) {
    // Cache the 16-entry IQ4 codebook in shared memory: c_iq4 is __constant__
    // and the per-lane nibble index differs across lanes (constant-cache
    // replays), whereas the smem LUT is conflict-free broadcast-capable.
    __shared__ float s_iq4[16];
    if (int(threadIdx.x) < 16) s_iq4[int(threadIdx.x)] = float(c_iq4[int(threadIdx.x)]);
    __syncthreads();
    const int widx = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    if (widx >= 15 * kCandTopK) return;
    const int lane = int(threadIdx.x) & 31;
    const int col = widx / kCandTopK;
    const int k = widx - col * kCandTopK;
    const int cand = cand_ids[col * kCandTopK + k];
    float acc = 0.0f;
    if (cand >= 0 && cand < kV) {
        const int nb = kH >> 8;
        const int tile_row = cand >> 6;
        const int r_in = cand & 63;
        const int ib = lane >> 2;
        const int e = lane & 3;
        const int halfsel = e >> 1;
        const int eh = e & 1;
        const int shift = halfsel ? 4 : 0;
        const float* hrow = h_draft + size_t(col) * kH;
        for (int c = 0; c < kHeadChunks; ++c) {
            const uint8_t* tile =
                head_soa + (size_t(tile_row) * size_t(nb) + size_t(c)) * size_t(kHeadTileBytes);
            const uint32_t d2 =
                *reinterpret_cast<const uint32_t*>(tile + kHeadOffD2 + r_in * 4);
            const uint32_t sl4 =
                *reinterpret_cast<const uint32_t*>(tile + kHeadOffSl + r_in * 4);
            const float d = __half2float(__ushort_as_half(uint16_t(d2 & 0xFFFFu)));
            const uint32_t sh = d2 >> 16;
            const int ls = int((sl4 >> (8 * (ib >> 1)) >> (4 * (ib & 1))) & 0xFu) |
                           (int((sh >> (2 * ib)) & 3u) << 4);
            const float A = d * float(ls - 32);
            const uint64_t q64 = *reinterpret_cast<const uint64_t*>(
                tile + kHeadOffQs + r_in * 128 + ib * 16 + eh * 8);
            const int kbase = c * 256 + lane * 8;
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint8_t by = uint8_t(q64 >> (8 * j));
                const int nib = int((uint32_t(by) >> shift) & 0xFu);
                dot = fmaf(A * s_iq4[nib], hrow[kbase + j], dot);
            }
            acc += dot;
        }
        acc = warp_sum_f(acc);
    }
    if (lane == 0) cand_unary[col * kCandTopK + k] = acc;
}

// Debug-only: exact raw unary logits for every vocab row against column 0 of
// h_draft (used to measure the 1-bit screen shortlist recall).
__global__ void __launch_bounds__(256) debug_exact_unary_all_kernel(
    const uint8_t* __restrict__ head_soa, const float* __restrict__ h_draft, int V,
    float* __restrict__ out) {
    const int row = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    if (row >= V) return;
    const int lane = int(threadIdx.x) & 31;
    const int ib = lane >> 2;
    const int e = lane & 3;
    const int halfsel = e >> 1;
    const int eh = e & 1;
    const int shift = halfsel ? 4 : 0;
    const int nb = kH >> 8;
    const int tile_row = row >> 6;
    const int r_in = row & 63;
    const float* hrow = h_draft;
    float acc = 0.0f;
    for (int c = 0; c < kHeadChunks; ++c) {
        const uint8_t* tile =
            head_soa + (size_t(tile_row) * size_t(nb) + size_t(c)) * size_t(kHeadTileBytes);
        const uint32_t d2 = *reinterpret_cast<const uint32_t*>(tile + kHeadOffD2 + r_in * 4);
        const uint32_t sl4 = *reinterpret_cast<const uint32_t*>(tile + kHeadOffSl + r_in * 4);
        const float d = __half2float(__ushort_as_half(uint16_t(d2 & 0xFFFFu)));
        const uint32_t sh = d2 >> 16;
        const int ls = int((sl4 >> (8 * (ib >> 1)) >> (4 * (ib & 1))) & 0xFu) |
                       (int((sh >> (2 * ib)) & 3u) << 4);
        const float A = d * float(ls - 32);
        const uint64_t q64 = *reinterpret_cast<const uint64_t*>(
            tile + kHeadOffQs + r_in * 128 + ib * 16 + eh * 8);
        const int kbase = c * 256 + lane * 8;
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint8_t by = uint8_t(q64 >> (8 * j));
            const int nib = int((uint32_t(by) >> shift) & 0xFu);
            dot = fmaf(A * float(c_iq4[nib]), hrow[kbase + j], dot);
        }
        acc += dot;
    }
    acc = warp_sum_f(acc);
    if (lane == 0) out[row] = acc;
}

// ---------------------------------------------------------------------------
// Host-side selector walk (pinned BF16 codebooks)
// ---------------------------------------------------------------------------
inline float host_bf16_to_f32(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint64_t selector_splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
inline double selector_uniform01(uint64_t& x) {
    return double(selector_splitmix64(x) >> 11) * (1.0 / 9007199254740992.0);
}

void selector_chain_host(const uint16_t* pred_cb, const uint16_t* succ_cb,
                         uint32_t anchor_token, const int32_t* cand_ids,
                         const float* cand_unary, const float* h_proj, uint32_t* out_tokens,
                         MgDFlashSampling* sampling, double* q_out) {
    static const bool no_cb = []() {
        const char* e = std::getenv("MG_DFLASH_NO_CODEBOOK");
        return e && std::atoi(e) != 0;
    }();
    const bool stochastic = sampling != nullptr && sampling->temperature > 1e-6;
    float pvec[kRank];
    uint32_t pred = anchor_token;
    for (int col = 0; col < 15; ++col) {
        const float* hp = h_proj + size_t(col) * kRank;
        const uint16_t* prow = pred_cb + size_t(pred) * kRank;
#if defined(__AVX2__)
        // Vector bf16->f32 conversion (bit-exact: u16 << 16) and per-element
        // multiply; each pvec[r] value is identical to the scalar version.
        for (int r = 0; r < kRank; r += 8) {
            const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(prow + r));
            const __m256 v = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b), 16));
            _mm256_storeu_ps(pvec + r, _mm256_mul_ps(v, _mm256_loadu_ps(hp + r)));
        }
#else
        for (int r = 0; r < kRank; ++r) pvec[r] = host_bf16_to_f32(prow[r]) * hp[r];
#endif
        const int32_t* cids = cand_ids + size_t(col) * kTopK;
        const float* cun = cand_unary + size_t(col) * kTopK;
        float best = -3.4e38f;
        uint32_t best_tok = 0;
        int best_k = 0;
        float scores[kTopK];
        if (q_out != nullptr) {
            for (int k = 0; k < kTopK; ++k) q_out[size_t(col) * kTopK + k] = 0.0;
        }
        for (int k = 0; k < kTopK; ++k) {
            scores[k] = -3.4e38f;
            const int32_t cand = cids[k];
            if (cand < 0 || cand >= kV) continue;
            float dot = 0.0f;
            if (!no_cb) {
                const uint16_t* srow = succ_cb + size_t(cand) * kRank;
#if defined(__AVX2__)
                // Vector bf16->f32 conversion only; the fmaf chain stays in
                // the original r = 0..255 sequential order so the FP32 sum is
                // bit-identical to the scalar implementation.
                for (int r = 0; r < kRank; r += 8) {
                    const __m128i b =
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(srow + r));
                    const __m256 v =
                        _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b), 16));
                    alignas(32) float f8[8];
                    _mm256_store_ps(f8, v);
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        dot = std::fma(pvec[r + j], f8[j], dot);
                }
#else
                for (int r = 0; r < kRank; ++r)
                    dot = std::fma(pvec[r], host_bf16_to_f32(srow[r]), dot);
#endif
            }
            const float score = cun[k] + dot;
            scores[k] = score;
            if (score > best) {
                best = score;
                best_tok = uint32_t(cand);
                best_k = k;
            }
        }
        if (!stochastic) {
            // Exact M7 greedy argmax chain (bit-identical token stream).
            out_tokens[col] = best_tok;
            if (q_out != nullptr) q_out[size_t(col) * kTopK + best_k] = 1.0;
            pred = best_tok;
            continue;
        }
        // M8 Rank 2: stochastic drafting from the top-16 selector-candidate
        // distribution. Selector scores S_t = U_t(b) + pair_dot are draft-logit
        // estimates; apply temperature and top_k, and retain the full top-16
        // proposal support (target top_p/top_k remain exact at verification;
        // keeping all proposal candidates measured higher acceptance than
        // truncating q with top_p). The proposal q is sampled with the
        // deterministic request-seeded stream and returned exactly for p/q
        // rejection in MgSpecRunner.
        int order[kTopK];
        int nv = 0;
        double qlog[kTopK];
        int32_t ocid[kTopK];
        for (int k = 0; k < kTopK; ++k) {
            const int32_t cand = cids[k];
            if (cand < 0 || cand >= kV) continue;
            if (!std::isfinite(scores[k])) continue;
            qlog[k] = double(scores[k]);
            ocid[k] = cand;
            order[nv++] = k;
        }
        uint32_t chosen_tok = best_tok;
        if (nv > 0) {
            std::sort(order, order + nv, [&](int a, int b) {
                if (qlog[a] != qlog[b]) return qlog[a] > qlog[b];
                return a < b;
            });
            const int kk = (sampling->top_k > 0) ? std::min(sampling->top_k, nv) : nv;
            const double T = sampling->temperature;
            const double mx = qlog[order[0]];
            double pf[kTopK];
            double sum = 0.0;
            for (int i = 0; i < kk; ++i) {
                const double e = std::exp((qlog[order[i]] - mx) / T);
                pf[i] = e;
                sum += e;
            }
            int keep = 0;
            if (sum > 0.0) {
                for (int i = 0; i < kk; ++i) pf[i] /= sum;
                keep = kk;
            }
            if (keep > 0) {
                if (q_out != nullptr) {
                    for (int i = 0; i < keep; ++i)
                        q_out[size_t(col) * kTopK + order[i]] = pf[i];
                }
                const double u = selector_uniform01(sampling->rng_state);
                double acc = 0.0;
                int pick = order[keep - 1];
                for (int i = 0; i < keep; ++i) {
                    acc += pf[i];
                    if (u <= acc || i + 1 == keep) {
                        pick = order[i];
                        break;
                    }
                }
                chosen_tok = uint32_t(ocid[pick]);
            }
        }
        out_tokens[col] = chosen_tok;
        pred = chosen_tok;
    }
}

// ---------------------------------------------------------------------------
// Device tensor map for the DFlash-2 GGUF
// ---------------------------------------------------------------------------
struct LayerGpu {
    const uint8_t* q = nullptr;
    const uint8_t* k = nullptr;
    const uint8_t* v = nullptr;
    const uint8_t* o = nullptr;
    const uint8_t* gate = nullptr;
    const uint8_t* up = nullptr;
    const uint8_t* down = nullptr;
    const uint16_t* attn_conv_proj = nullptr;
    const uint16_t* ffn_conv_proj = nullptr;
    const float* attn_norm = nullptr;
    const float* ffn_norm = nullptr;
    const float* attn_q_norm = nullptr;
    const float* attn_k_norm = nullptr;
    const float* attn_conv_base = nullptr;
    const float* ffn_conv_base = nullptr;
};

}  // namespace

// ---------------------------------------------------------------------------
// Impl
// ---------------------------------------------------------------------------
struct MgDFlashEngine::Impl {
    MgDFlashInfo info;
    bool loaded = false;
    bool attached = false;
    bool graph_ready = false;
    // Diagnostic equation toggles (env MG_DFLASH_ROPE_ADJ / MG_DFLASH_EMBED_NORM).
    int dbg_rope_adj = 0;
    int dbg_embed_norm = 0;
    int dbg_conv_before_norm = 0;
    int dbg_no_prep = 0;
    int dbg_no_finish = 0;
    int dbg_gamma_direct = 7;   // bit0 layer norms, bit1 enc norm, bit2 output norm
    int dbg_qk_centered = 0;
    int dbg_base_plus1 = 0;
    int dbg_base_swap = 0;
    int dbg_dyn_layout = 0;
    int dbg_causal_noise = 0;
    int dbg_no_ctx = 0;
    int dbg_no_graph = 0;
    int dbg_layer_debug = 0;
    int dbg_prof = 0;
    int dbg_fc_rev = 0;
    float* dbg_fc_in = nullptr;
    int dbg_print = 0;
    int dbg_printed = 0;
    float* dbg_scores = nullptr;
    float* dbg_pvals = nullptr;
    int32_t* dbg_pids = nullptr;
    int32_t* dbg_ids = nullptr;
    float* dbg_vals = nullptr;
    int32_t* dbg16_ids = nullptr;
    float* dbg16_vals = nullptr;

    // Device weight arena + small tensors.
    uint8_t* weight_arena = nullptr;
    uint64_t weight_bytes = 0;
    const uint8_t* fc_w = nullptr;
    const float* enc_out_norm = nullptr;
    const float* output_norm = nullptr;
    const uint16_t* sel_hidden = nullptr;
    LayerGpu layers[kLayers];

    // Host-pinned selector codebooks.
    uint16_t* pred_cb = nullptr;
    uint16_t* succ_cb = nullptr;

    // Head screen (built from shared main lm_head SoA).
    uint32_t* screen_bits = nullptr;
    float* head_row_scale = nullptr;
    uint64_t screen_bytes = 0;
    const uint8_t* head_soa = nullptr;
    int64_t head_vocab = 0;
    int64_t head_k = 0;

    // Shared host embedding pointer + anchor/mask device embeddings.
    const uint16_t* embed_host = nullptr;
    float* anchor_dev = nullptr;
    float* mask_dev = nullptr;
    float* anchor_host_pin = nullptr;
    int* pos_dev = nullptr;
    int* pos_host_pin = nullptr;

    // M6 Rank 5: FP64-precomputed RoPE cos/sin tables ([rope_max_pos][64] F32).
    // rope_cos/rope_sin either point at the shared target-engine table (0
    // extra VRAM) or at rope_tab's internally owned allocation.
    dfast::MgDFlashRopeTable rope_tab;
    const float* rope_cos = nullptr;
    const float* rope_sin = nullptr;
    int rope_max_pos = 0;
    bool rope_shared = false;

    // Context rings + scratch.
    uint16_t* k_ring = nullptr;
    uint16_t* v_ring = nullptr;
    uint64_t ring_bytes = 0;

    // Scratch pointers.
    float* x = nullptr;
    float* hn = nullptr;
    float* xconv = nullptr;
    float* dyn = nullptr;
    float* dyn2 = nullptr;
    float* qraw = nullptr;
    float* kraw = nullptr;
    float* vraw = nullptr;
    float* attn_out = nullptr;
    float* proj_out = nullptr;
    float* gate = nullptr;
    float* up = nullptr;
    float* fc_out = nullptr;
    float* ctx_hidden = nullptr;
    float* ctx_k_tmp = nullptr;
    float* ctx_v_tmp = nullptr;
    float* draft_hidden = nullptr;
    float* h_proj = nullptr;
    uint16_t* noise_k = nullptr;
    uint16_t* noise_v = nullptr;
    uint64_t scratch_bytes = 0;

    // Attention partials.
    float* part_acc = nullptr;
    float* part_m = nullptr;
    float* part_l = nullptr;

    // Screen scratch.
    uint32_t* h_sign = nullptr;
    float* screen_scores = nullptr;
    int32_t* cand_ids = nullptr;
    float* cand_vals = nullptr;
    float* cand_unary = nullptr;
    int32_t* cand_big_ids = nullptr;
    float* cand_big_unary = nullptr;

    // Pinned D2H output staging (captured inside the CUDA graph).
    float* host_hproj = nullptr;
    int32_t* host_cand_ids = nullptr;
    float* host_cand_unary = nullptr;

    // Draft token H2D staging + host last tokens.
    uint32_t* host_tokens16_pin = nullptr;
    uint32_t* token_dev_stage = nullptr;  // persistent 16-token device buffer
    uint32_t last_tokens_host[15] = {};
    // M8 Rank 2: per-column stochastic proposal q ([15][16], row-major,
    // indexed by the matching host_cand_ids slot). Written by
    // selector_chain_host.
    double draft_q_probs_host[15 * MgDFlashEngine::kDraftQMax] = {};
    int dbg_hostprof = 0;

    cudaGraphExec_t graph_exec = nullptr;
    cudaStream_t capture_stream = nullptr;

    ~Impl() { free_all(); }

    void free_all() {
        if (graph_exec) {
            cudaGraphExecDestroy(graph_exec);
            graph_exec = nullptr;
        }
        graph_ready = false;
        if (weight_arena) cudaFree(weight_arena);
        weight_arena = nullptr;
        if (pred_cb) cudaFreeHost(pred_cb);
        pred_cb = nullptr;
        if (succ_cb) cudaFreeHost(succ_cb);
        succ_cb = nullptr;
        if (screen_bits) cudaFree(screen_bits);
        screen_bits = nullptr;
        if (head_row_scale) cudaFree(head_row_scale);
        head_row_scale = nullptr;
        if (anchor_dev) cudaFree(anchor_dev);
        anchor_dev = nullptr;
        if (mask_dev) cudaFree(mask_dev);
        mask_dev = nullptr;
        if (anchor_host_pin) cudaFreeHost(anchor_host_pin);
        anchor_host_pin = nullptr;
        if (pos_dev) cudaFree(pos_dev);
        pos_dev = nullptr;
        if (pos_host_pin) cudaFreeHost(pos_host_pin);
        pos_host_pin = nullptr;
        rope_tab.free();
        rope_cos = nullptr;
        rope_sin = nullptr;
        rope_max_pos = 0;
        rope_shared = false;
        if (k_ring) cudaFree(k_ring);
        k_ring = nullptr;
        if (v_ring) cudaFree(v_ring);
        v_ring = nullptr;
        if (x) cudaFree(x);
        x = nullptr;
        auto cf = [](auto*& p) {
            if (p) {
                cudaFree(p);
                p = nullptr;
            }
        };
        cf(hn); cf(xconv); cf(dyn); cf(dyn2); cf(qraw); cf(kraw); cf(vraw);
        cf(attn_out); cf(proj_out); cf(gate); cf(up); cf(fc_out); cf(ctx_hidden);
        cf(ctx_k_tmp); cf(ctx_v_tmp); cf(draft_hidden); cf(h_proj); cf(noise_k); cf(noise_v);
        cf(part_acc); cf(part_m); cf(part_l); cf(h_sign); cf(screen_scores);
        cf(cand_ids); cf(cand_vals); cf(cand_unary);
        cf(cand_big_ids); cf(cand_big_unary);
        cf(dbg_scores); cf(dbg_pvals); cf(dbg_pids); cf(dbg_ids); cf(dbg_vals);
        cf(dbg16_ids); cf(dbg16_vals); cf(dbg_fc_in);
        if (host_hproj) cudaFreeHost(host_hproj);
        host_hproj = nullptr;
        if (host_cand_ids) cudaFreeHost(host_cand_ids);
        host_cand_ids = nullptr;
        if (host_cand_unary) cudaFreeHost(host_cand_unary);
        host_cand_unary = nullptr;
        if (host_tokens16_pin) cudaFreeHost(host_tokens16_pin);
        host_tokens16_pin = nullptr;
        if (token_dev_stage) cudaFree(token_dev_stage);
        token_dev_stage = nullptr;
        loaded = false;
        attached = false;
        info = MgDFlashInfo{};
        weight_bytes = 0;
        scratch_bytes = 0;
        ring_bytes = 0;
        screen_bytes = 0;
        embed_host = nullptr;
        head_soa = nullptr;
    }

    bool launch_backbone_head(cudaStream_t stream, std::string& err);
    bool build_screen_from_shared(cudaStream_t stream, std::string& err);
    bool commit_taps_device(const float* d_taps, int T, int pos0, cudaStream_t stream,
                            std::string& err);
};

// Device scratch arena allocation helper.
namespace {
template <typename T>
bool dev_alloc(T** ptr, size_t count, uint64_t& counter, std::string& err, const char* name) {
    if (cudaMalloc(reinterpret_cast<void**>(ptr), count * sizeof(T)) != cudaSuccess) {
        err = std::string("dflash: cudaMalloc failed for ") + name;
        return false;
    }
    counter += uint64_t(count) * sizeof(T);
    return true;
}
}  // namespace

// ---------------------------------------------------------------------------
// load()
// ---------------------------------------------------------------------------
bool MgDFlashEngine::load(const std::string& gguf_path, std::string& err) {
    last_error_.clear();
    impl_.reset(new Impl());
    Impl& I = *impl_;
    const auto t0 = std::chrono::steady_clock::now();
    if (!ensure_tables(err)) {
        last_error_ = err;
        return false;
    }

    MgGgufFile f;
    if (!f.open(gguf_path, err)) {
        last_error_ = err;
        return false;
    }
    // ---- KV validation (all 44 keys) ----
    auto kv_u64 = [&](const char* key, uint64_t want) -> bool {
        uint64_t v = 0;
        if (!f.get_u64(key, v)) {
            err = std::string("dflash: missing/invalid KV ") + key;
            return false;
        }
        if (v != want) {
            err = std::string("dflash: KV mismatch ") + key + " = " + std::to_string(v) +
                  " expected " + std::to_string(want);
            return false;
        }
        return true;
    };
    auto kv_f64 = [&](const char* key, double want, double tol) -> bool {
        double v = 0.0;
        if (!f.get_f64(key, v)) {
            err = std::string("dflash: missing/invalid KV ") + key;
            return false;
        }
        if (std::fabs(v - want) > tol) {
            err = std::string("dflash: KV mismatch ") + key + " = " + std::to_string(v);
            return false;
        }
        return true;
    };
    auto kv_str = [&](const char* key, const char* want) -> bool {
        std::string v;
        if (!f.get_string(key, v)) {
            err = std::string("dflash: missing/invalid KV ") + key;
            return false;
        }
        if (v != want) {
            err = std::string("dflash: KV mismatch ") + key + " = " + v;
            return false;
        }
        return true;
    };
    auto kv_bool = [&](const char* key, bool want) -> bool {
        bool v = false;
        if (!f.get_bool(key, v)) {
            err = std::string("dflash: missing/invalid KV ") + key;
            return false;
        }
        if (v != want) {
            err = std::string("dflash: KV mismatch ") + key;
            return false;
        }
        return true;
    };

    if (f.kvs().size() != uint64_t(dflash::kKvCount)) {
        err = "dflash: KV count " + std::to_string(f.kvs().size()) + " expected " +
              std::to_string(dflash::kKvCount);
        last_error_ = err;
        return false;
    }
    if (!kv_str("general.architecture", "dflash") || !kv_str("general.type", "model") ||
        !kv_u64("dflash.block_count", 5) || !kv_u64("dflash.context_length", 1048576) ||
        !kv_u64("dflash.embedding_length", 6656) ||
        !kv_u64("dflash.feed_forward_length", 19968) ||
        !kv_u64("dflash.attention.head_count", 32) ||
        !kv_u64("dflash.attention.head_count_kv", 8) ||
        !kv_bool("dflash.attention.causal", false) ||
        !kv_f64("dflash.rope.freq_base", 500000.0, 1e-3) ||
        !kv_f64("dflash.attention.layer_norm_rms_epsilon", 1e-5, 1e-9) ||
        !kv_u64("dflash.attention.key_length", 128) ||
        !kv_u64("dflash.attention.value_length", 128) ||
        !kv_u64("dflash.block_size", 16) || !kv_u64("dflash.conv_kernel_size", 2) ||
        !kv_u64("dflash.conv_group_size", 16) ||
        !kv_u64("dflash.selector_rank", 256) || !kv_u64("dflash.selector_top_k", 16) ||
        !kv_u64("dflash.attention.sliding_window", 2048) ||
        !kv_u64("tokenizer.ggml.bos_token_id", 200000) ||
        !kv_u64("tokenizer.ggml.eos_token_id", 200001) ||
        !kv_u64("tokenizer.ggml.padding_token_id", 200018) ||
        !kv_u64("tokenizer.ggml.eot_token_id", 200008) ||
        !kv_u64("tokenizer.ggml.mask_token_id", 201818) ||
        !kv_u64("general.base_model.count", 1) ||
        !kv_u64("general.quantization_version", 2) ||
        !kv_str("general.name", "Muse Glimmer 1.5 30B Assistant") ||
        !kv_str("general.size_label", "2.8B") || !kv_str("general.license", "apache-2.0") ||
        !kv_str("general.base_model.0.name", "Muse Glimmer 1.5 30B") ||
        !kv_str("general.base_model.0.organization", "Meta Models") ||
        !kv_str("general.base_model.0.repo_url",
                "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B") ||
        !kv_str("tokenizer.ggml.model", "gpt2") || !kv_str("tokenizer.ggml.pre", "llama4") ||
        !kv_bool("tokenizer.ggml.add_bos_token", true) ||
        !kv_bool("tokenizer.ggml.add_sep_token", false) ||
        !kv_u64("general.file_type", 15)) {
        last_error_ = err;
        return false;
    }
    {
        auto kv_arr_count = [&](const char* key, uint64_t want) -> bool {
            const MgKv* kv = f.find_kv(key);
            if (!kv || !kv->is_array || kv->count != want) {
                err = std::string("dflash: KV array count mismatch for ") + key;
                return false;
            }
            return true;
        };
        auto kv_str_len = [&](const char* key, size_t want) -> bool {
            std::string v;
            if (!f.get_string(key, v) || v.size() != want) {
                err = std::string("dflash: KV string length mismatch for ") + key;
                return false;
            }
            return true;
        };
        if (!kv_arr_count("tokenizer.ggml.tokens", 202048) ||
            !kv_arr_count("tokenizer.ggml.token_type", 202048) ||
            !kv_arr_count("tokenizer.ggml.merges", 439802) ||
            !kv_str_len("tokenizer.chat_template", 17034)) {
            last_error_ = err;
            return false;
        }
        const MgKv* tags = f.find_kv("general.tags");
        if (!tags || !tags->is_array || tags->strs.size() != 2 ||
            tags->strs[0] != "speculative-decoding" || tags->strs[1] != "dflash") {
            err = "dflash: general.tags mismatch";
            last_error_ = err;
            return false;
        }
    }
    // target_layers [2,14,26,38,50] (1-indexed) -> 0-indexed [1,13,25,37,49].
    {
        std::vector<int64_t> tl;
        if (!f.get_i64_array("dflash.target_layers", tl) || tl.size() != 5) {
            err = "dflash: invalid target_layers";
            last_error_ = err;
            return false;
        }
        for (int i = 0; i < 5; ++i) {
            if (tl[size_t(i)] != int64_t(dflash::kTargetLayers1Based[i])) {
                err = "dflash: target_layers mismatch";
                last_error_ = err;
                return false;
            }
            I.info.target_layers[i] = int(tl[size_t(i)]) - 1;
        }
        std::vector<uint8_t> swp;
        if (!f.get_bool_array("dflash.attention.sliding_window_pattern", swp) ||
            swp.size() != 5) {
            err = "dflash: invalid sliding_window_pattern";
            last_error_ = err;
            return false;
        }
        for (int i = 0; i < 5; ++i) {
            if (!swp[size_t(i)]) {
                err = "dflash: sliding_window_pattern must be all true";
                last_error_ = err;
                return false;
            }
        }
    }
    // Check every remaining KV key from the expected 44-key set exists.
    {
        static const char* kExpectedKv[] = {
            "general.architecture", "general.type", "general.name", "general.size_label",
            "general.license", "general.base_model.count", "general.base_model.0.name",
            "general.base_model.0.organization", "general.base_model.0.repo_url",
            "general.tags", "dflash.block_count", "dflash.context_length",
            "dflash.embedding_length", "dflash.feed_forward_length",
            "dflash.attention.head_count", "dflash.attention.head_count_kv",
            "dflash.attention.causal", "dflash.rope.freq_base",
            "dflash.attention.layer_norm_rms_epsilon", "dflash.attention.key_length",
            "dflash.attention.value_length", "dflash.block_size", "dflash.conv_kernel_size",
            "dflash.conv_group_size", "dflash.selector_rank", "dflash.selector_top_k",
            "dflash.target_layers", "dflash.attention.sliding_window",
            "dflash.attention.sliding_window_pattern", "tokenizer.ggml.model",
            "tokenizer.ggml.pre", "tokenizer.ggml.tokens", "tokenizer.ggml.token_type",
            "tokenizer.ggml.merges", "tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id",
            "tokenizer.ggml.padding_token_id", "tokenizer.ggml.add_bos_token",
            "tokenizer.ggml.add_sep_token", "tokenizer.chat_template",
            "tokenizer.ggml.eot_token_id", "tokenizer.ggml.mask_token_id",
            "general.quantization_version", "general.file_type",
        };
        for (const char* k : kExpectedKv) {
            if (!f.has_kv(k)) {
                err = std::string("dflash: missing KV ") + k;
                last_error_ = err;
                return false;
            }
        }
    }
    I.info.layers = dflash::kLayers;
    I.info.hidden = kH;
    I.info.ffn = kF;
    I.info.q_heads = kQHeads;
    I.info.kv_heads = kKVHeads;
    I.info.head_dim = kHeadDim;
    I.info.block_size = kBlock;
    I.info.conv_kernel = 2;
    I.info.conv_group = 16;
    I.info.conv_sides = 2;
    I.info.conv_taps = 2;
    I.info.conv_proj_rows = kConvProj;
    I.info.selector_rank = kRank;
    I.info.selector_top_k = kTopK;
    I.info.swa_window = kSwa;
    I.info.mask_token_id = kMaskTok;
    I.info.causal = false;
    I.info.eps = kEps;
    I.info.rope_freq_base = kRopeTheta;
    I.info.kv_count = int(f.kvs().size());

    // ---- Tensor map validation (all 81 tensors) ----
    if (f.tensors().size() != uint64_t(dflash::kTensorCount)) {
        err = "dflash: tensor count " + std::to_string(f.tensors().size()) + " expected " +
              std::to_string(dflash::kTensorCount);
        last_error_ = err;
        return false;
    }
    struct TSpec {
        std::string name;
        uint32_t type;
        std::vector<uint64_t> dims;
    };
    std::vector<TSpec> specs;
    auto add = [&](const std::string& name, uint32_t type, std::vector<uint64_t> dims) {
        specs.push_back({name, type, std::move(dims)});
    };
    add("enc.output_norm.weight", T_F32, {6656, 1, 1, 1});
    add("fc.weight", T_Q4_K, {33280, 6656, 1, 1});
    add("output_norm.weight", T_F32, {6656, 1, 1, 1});
    add("selector_hidden.weight", T_BF16, {6656, 256, 1, 1});
    add("selector_predecessor.weight", T_BF16, {256, 202048, 1, 1});
    add("selector_successor.weight", T_BF16, {256, 202048, 1, 1});
    for (int l = 0; l < kLayers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add(p + "attn_conv_base", T_F32, {6656, 2, 2, 1});
        add(p + "attn_conv_proj.weight", T_BF16, {6656, 1664, 1, 1});
        add(p + "attn_k.weight", T_Q4_K, {6656, 1024, 1, 1});
        add(p + "attn_k_norm.weight", T_F32, {128, 1, 1, 1});
        add(p + "attn_norm.weight", T_F32, {6656, 1, 1, 1});
        add(p + "attn_output.weight", T_Q4_K, {4096, 6656, 1, 1});
        add(p + "attn_q.weight", T_Q4_K, {6656, 4096, 1, 1});
        add(p + "attn_q_norm.weight", T_F32, {128, 1, 1, 1});
        add(p + "attn_v.weight", T_Q4_K, {6656, 1024, 1, 1});
        add(p + "ffn_conv_base", T_F32, {6656, 2, 2, 1});
        add(p + "ffn_conv_proj.weight", T_BF16, {6656, 1664, 1, 1});
        add(p + "ffn_down.weight", T_Q4_K, {19968, 6656, 1, 1});
        add(p + "ffn_gate.weight", T_Q4_K, {6656, 19968, 1, 1});
        add(p + "ffn_norm.weight", T_F32, {6656, 1, 1, 1});
        add(p + "ffn_up.weight", T_Q4_K, {6656, 19968, 1, 1});
    }
    if (specs.size() != size_t(dflash::kTensorCount)) {
        err = "dflash: internal spec count mismatch";
        last_error_ = err;
        return false;
    }
    std::unordered_map<std::string, const MgTensor*> tmap;
    for (const auto& t : f.tensors()) tmap[t.name] = &t;
    if (tmap.size() != specs.size()) {
        err = "dflash: duplicate tensor names";
        last_error_ = err;
        return false;
    }
    uint64_t gpu_bytes = 0;
    uint64_t codebook_bytes = 0;
    for (const auto& sp : specs) {
        auto it = tmap.find(sp.name);
        if (it == tmap.end()) {
            err = "dflash: missing tensor " + sp.name;
            last_error_ = err;
            return false;
        }
        const MgTensor& t = *it->second;
        if (t.type != sp.type) {
            err = "dflash: type mismatch for " + sp.name;
            last_error_ = err;
            return false;
        }
        if (t.dims.size() != sp.dims.size()) {
            err = "dflash: dims rank mismatch for " + sp.name;
            last_error_ = err;
            return false;
        }
        for (size_t i = 0; i < sp.dims.size(); ++i) {
            if (t.dims[i] != sp.dims[i]) {
                err = "dflash: dims mismatch for " + sp.name;
                last_error_ = err;
                return false;
            }
        }
        if (f.data_base() + t.offset + t.nbytes > f.file_size()) {
            err = "dflash: tensor out of file bounds: " + sp.name;
            last_error_ = err;
            return false;
        }
        if (sp.name == "selector_predecessor.weight" ||
            sp.name == "selector_successor.weight") {
            codebook_bytes += t.nbytes;
        } else {
            gpu_bytes += t.nbytes;
        }
    }
    I.weight_bytes = (gpu_bytes + 255ull) & ~255ull;
    I.info.gpu_weight_bytes = I.weight_bytes;
    I.info.selector_host_bytes = codebook_bytes;

    // ---- Pinned host selector codebooks ----
    {
        const auto* pred = f.find("selector_predecessor.weight");
        const auto* succ = f.find("selector_successor.weight");
        if (!pred || !succ) {
            err = "dflash: missing selector codebooks";
            last_error_ = err;
            return false;
        }
        const size_t cb_bytes = size_t(pred->nbytes);
        if (cudaHostAlloc(reinterpret_cast<void**>(&I.pred_cb), cb_bytes,
                          cudaHostAllocPortable) != cudaSuccess ||
            cudaHostAlloc(reinterpret_cast<void**>(&I.succ_cb), cb_bytes,
                          cudaHostAllocPortable) != cudaSuccess) {
            err = "dflash: cudaHostAlloc selector codebooks failed";
            last_error_ = err;
            return false;
        }
        std::memcpy(I.pred_cb, pred->data, cb_bytes);
        std::memcpy(I.succ_cb, succ->data, cb_bytes);
    }

    // ---- GPU weight upload ----
    {
        if (cudaMalloc(reinterpret_cast<void**>(&I.weight_arena), size_t(I.weight_bytes)) !=
            cudaSuccess) {
            err = "dflash: cudaMalloc weight arena failed";
            last_error_ = err;
            return false;
        }
        uint64_t pos = 0;
        std::vector<uint8_t> repack_tmp;
        auto place = [&](const char* name) -> const void* {
            const MgTensor* t = f.find(name);
            pos = (pos + 255ull) & ~255ull;
            uint8_t* dst = I.weight_arena + pos;
            if (t->type == T_Q4_K) {
                // Repack Q4_K rows into 16-row tile-major blocks:
                //   dst[(rt * nbk + kb) * 2304] = 16 rows of 144-byte blocks.
                const int O = int(t->rows());
                const int K = int(t->cols());
                const int nbk = K / 256;
                const int ntiles = O / 16;
                if (O % 16 != 0 || K % 256 != 0 || nbk * 144 * O != int(t->nbytes)) {
                    err = std::string("dflash: unsupported Q4_K shape for ") + name;
                    return nullptr;
                }
                repack_tmp.resize(size_t(t->nbytes));
                const int row_bytes = nbk * 144;
                const int nthreads = 4;
                auto worker = [&](int tid) {
                    for (int rt = tid; rt < ntiles; rt += nthreads) {
                        for (int kb = 0; kb < nbk; ++kb) {
                            uint8_t* d = repack_tmp.data() +
                                         (size_t(rt) * size_t(nbk) + size_t(kb)) * 2304;
                            for (int r = 0; r < 16; ++r) {
                                const uint8_t* s =
                                    t->data + size_t(rt * 16 + r) * size_t(row_bytes) +
                                    size_t(kb) * 144;
                                std::memcpy(d + r * 144, s, 144);
                            }
                        }
                    }
                };
                std::thread th[3];
                for (int i = 1; i < nthreads; ++i) th[i - 1] = std::thread(worker, i);
                worker(0);
                for (int i = 0; i < nthreads - 1; ++i) th[i].join();
                if (cudaMemcpy(dst, repack_tmp.data(), size_t(t->nbytes),
                               cudaMemcpyHostToDevice) != cudaSuccess) {
                    return nullptr;
                }
            } else if (cudaMemcpy(dst, t->data, size_t(t->nbytes), cudaMemcpyHostToDevice) !=
                       cudaSuccess) {
                return nullptr;
            }
            pos += t->nbytes;
            return dst;
        };
        const auto* p_fc = reinterpret_cast<const uint8_t*>(place("fc.weight"));
        const auto* p_eon = reinterpret_cast<const float*>(place("enc.output_norm.weight"));
        const auto* p_on = reinterpret_cast<const float*>(place("output_norm.weight"));
        const auto* p_sh = reinterpret_cast<const uint16_t*>(place("selector_hidden.weight"));
        if (!p_fc || !p_eon || !p_on || !p_sh) {
            err = "dflash: weight upload failed";
            last_error_ = err;
            return false;
        }
        I.fc_w = p_fc;
        I.enc_out_norm = p_eon;
        I.output_norm = p_on;
        I.sel_hidden = p_sh;
        for (int l = 0; l < kLayers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            LayerGpu& L = I.layers[l];
            L.q = reinterpret_cast<const uint8_t*>(place((p + "attn_q.weight").c_str()));
            L.k = reinterpret_cast<const uint8_t*>(place((p + "attn_k.weight").c_str()));
            L.v = reinterpret_cast<const uint8_t*>(place((p + "attn_v.weight").c_str()));
            L.o = reinterpret_cast<const uint8_t*>(place((p + "attn_output.weight").c_str()));
            L.gate = reinterpret_cast<const uint8_t*>(place((p + "ffn_gate.weight").c_str()));
            L.up = reinterpret_cast<const uint8_t*>(place((p + "ffn_up.weight").c_str()));
            L.down = reinterpret_cast<const uint8_t*>(place((p + "ffn_down.weight").c_str()));
            L.attn_conv_proj =
                reinterpret_cast<const uint16_t*>(place((p + "attn_conv_proj.weight").c_str()));
            L.ffn_conv_proj =
                reinterpret_cast<const uint16_t*>(place((p + "ffn_conv_proj.weight").c_str()));
            L.attn_norm = reinterpret_cast<const float*>(place((p + "attn_norm.weight").c_str()));
            L.ffn_norm = reinterpret_cast<const float*>(place((p + "ffn_norm.weight").c_str()));
            L.attn_q_norm =
                reinterpret_cast<const float*>(place((p + "attn_q_norm.weight").c_str()));
            L.attn_k_norm =
                reinterpret_cast<const float*>(place((p + "attn_k_norm.weight").c_str()));
            L.attn_conv_base =
                reinterpret_cast<const float*>(place((p + "attn_conv_base").c_str()));
            L.ffn_conv_base =
                reinterpret_cast<const float*>(place((p + "ffn_conv_base").c_str()));
            if (!L.q || !L.k || !L.v || !L.o || !L.gate || !L.up || !L.down ||
                !L.attn_conv_proj || !L.ffn_conv_proj || !L.attn_norm || !L.ffn_norm ||
                !L.attn_q_norm || !L.attn_k_norm || !L.attn_conv_base || !L.ffn_conv_base) {
                err = "dflash: layer weight upload failed";
                last_error_ = err;
                return false;
            }
        }
        // Convert conv-projection BF16 weights to FP16 in place (same 2-byte
        // footprint, exact for normal-range values) for the FP16 TC GEMM.
        {
            const size_t n = size_t(kH) * size_t(kConvProj);
            const int nb = int((n + 255) / 256);
            for (int l = 0; l < kLayers; ++l) {
                uint16_t* p1 = const_cast<uint16_t*>(I.layers[l].attn_conv_proj);
                uint16_t* p2 = const_cast<uint16_t*>(I.layers[l].ffn_conv_proj);
                bf16_to_f16_inplace_kernel<<<nb, 256, 0, nullptr>>>(p1, n);
                bf16_to_f16_inplace_kernel<<<nb, 256, 0, nullptr>>>(p2, n);
            }
            if (cudaDeviceSynchronize() != cudaSuccess) {
                err = "dflash: conv_proj BF16->FP16 conversion failed";
                last_error_ = err;
                return false;
            }
        }
    }

    // ---- Temporary diagnostic: verify Q4_K / BF16 drafter GEMMs vs CPU ----
    if (std::getenv("MG_DFLASH_SELFTEST")) {
        const int T = 16;
        std::vector<float> xh(size_t(T) * kH);
        for (size_t i = 0; i < xh.size(); ++i) {
            xh[i] = 0.01f * float(int(i % 37) - 18);
        }
        float* dX = nullptr;
        float* dY = nullptr;
        cudaMalloc(reinterpret_cast<void**>(&dX), xh.size() * sizeof(float));
        cudaMemcpy(dX, xh.data(), xh.size() * sizeof(float), cudaMemcpyHostToDevice);
        // Q4_K check on blk.0.attn_v.weight [K=6656, O=1024].
        {
            const MgTensor* tv = f.find("blk.0.attn_v.weight");
            const int O = kKVDim;
            cudaMalloc(reinterpret_cast<void**>(&dY), size_t(T) * O * sizeof(float));
            launch_q4k_gemm16(I.layers[0].v, O, kH, T, dX, dY, nullptr);
            cudaDeviceSynchronize();
            std::vector<float> yh(size_t(T) * O);
            cudaMemcpy(yh.data(), dY, yh.size() * sizeof(float), cudaMemcpyDeviceToHost);
            std::vector<float> row(kH);
            double max_abs = 0.0, max_ref = 0.0;
            const int rb = (kH / 256) * 144;
            for (int o : {0, 17, 255, 1023}) {
                dequant_row(T_Q4_K, tv->data + size_t(o) * size_t(rb), kH, row.data());
                for (int t : {0, 5, 15}) {
                    double ref = 0.0;
                    for (int k = 0; k < kH; ++k) {
                        ref += double(row[size_t(k)]) * double(xh[size_t(t) * kH + k]);
                    }
                    const double got = double(yh[size_t(t) * O + o]);
                    max_abs = std::max(max_abs, std::fabs(got - ref));
                    max_ref = std::max(max_ref, std::fabs(ref));
                }
            }
            std::fprintf(stderr, "[dflash-selftest] Q4_K gemm max_abs=%.6e max_ref=%.4f\n",
                         max_abs, max_ref);
            cudaFree(dY);
            dY = nullptr;
        }
        // BF16 check on selector_hidden.weight [K=6656, O=256].
        {
            const MgTensor* th = f.find("selector_hidden.weight");
            const int O = kRank;
            std::vector<uint16_t> wh(size_t(O) * kH);
            std::memcpy(wh.data(), th->data, wh.size() * sizeof(uint16_t));
            uint16_t* dW = nullptr;
            cudaMalloc(reinterpret_cast<void**>(&dW), wh.size() * sizeof(uint16_t));
            cudaMemcpy(dW, wh.data(), wh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
            cudaMalloc(reinterpret_cast<void**>(&dY), size_t(16) * O * sizeof(float));
            launch_bf16_gemm16(dW, O, kH, 15, dX, dY, nullptr);
            cudaDeviceSynchronize();
            std::vector<float> yh(size_t(16) * O);
            cudaMemcpy(yh.data(), dY, yh.size() * sizeof(float), cudaMemcpyDeviceToHost);
            double max_abs = 0.0, max_ref = 0.0;
            for (int o : {0, 3, 127, 255}) {
                std::vector<float> row(kH);
                for (int k = 0; k < kH; ++k) {
                    const uint32_t u = uint32_t(wh[size_t(o) * kH + k]) << 16;
                    float fv;
                    std::memcpy(&fv, &u, 4);
                    row[size_t(k)] = fv;
                }
                for (int t : {0, 7, 14}) {
                    double ref = 0.0;
                    for (int k = 0; k < kH; ++k) {
                        ref += double(row[size_t(k)]) * double(xh[size_t(t) * kH + k]);
                    }
                    const double got = double(yh[size_t(t) * O + o]);
                    max_abs = std::max(max_abs, std::fabs(got - ref));
                    max_ref = std::max(max_ref, std::fabs(ref));
                }
            }
            std::fprintf(stderr, "[dflash-selftest] BF16 gemm max_abs=%.6e max_ref=%.4f\n",
                         max_abs, max_ref);
            cudaFree(dW);
            cudaFree(dY);
            dY = nullptr;
        }
        cudaFree(dX);
    }

    // ---- Context rings + scratch ----
    {
        I.ring_bytes = uint64_t(kLayers) * kSwa * kKVDim * 2ull;  // f16
        if (cudaMalloc(reinterpret_cast<void**>(&I.k_ring), size_t(I.ring_bytes)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&I.v_ring), size_t(I.ring_bytes)) != cudaSuccess) {
            err = "dflash: ring cudaMalloc failed";
            last_error_ = err;
            return false;
        }
        I.info.kv_ring_bytes = 2ull * I.ring_bytes;
        uint64_t sb = 0;
        auto alloc_f = [&](float** p, size_t n, const char* name) {
            return dev_alloc<float>(p, n, sb, err, name);
        };
        auto alloc_h = [&](uint16_t** p, size_t n, const char* name) {
            return dev_alloc<uint16_t>(p, n, sb, err, name);
        };
        auto alloc_i = [&](int32_t** p, size_t n, const char* name) {
            return dev_alloc<int32_t>(p, n, sb, err, name);
        };
        auto alloc_u = [&](uint32_t** p, size_t n, const char* name) {
            return dev_alloc<uint32_t>(p, n, sb, err, name);
        };
        if (!alloc_f(&I.x, 16ull * kH, "x") || !alloc_f(&I.hn, 16ull * kH, "hn") ||
            !alloc_f(&I.xconv, 16ull * kH, "xconv") || !alloc_f(&I.dyn, 16ull * kConvProj, "dyn") ||
            !alloc_f(&I.dyn2, 16ull * kConvProj, "dyn2") ||
            !alloc_f(&I.qraw, 16ull * kQDim, "qraw") ||
            !alloc_f(&I.kraw, 16ull * kKVDim, "kraw") ||
            !alloc_f(&I.vraw, 16ull * kKVDim, "vraw") ||
            !alloc_f(&I.attn_out, 16ull * kQDim, "attn_out") ||
            !alloc_f(&I.proj_out, 16ull * kH, "proj_out") ||
            !alloc_f(&I.gate, 16ull * kF, "gate") || !alloc_f(&I.up, 16ull * kF, "up") ||
            !alloc_f(&I.fc_out, 16ull * kH, "fc_out") ||
            !alloc_f(&I.ctx_hidden, 16ull * kH, "ctx_hidden") ||
            !alloc_f(&I.ctx_k_tmp, 16ull * kKVDim, "ctx_k_tmp") ||
            !alloc_f(&I.ctx_v_tmp, 16ull * kKVDim, "ctx_v_tmp") ||
            !alloc_f(&I.draft_hidden, 16ull * kH, "draft_hidden") ||
            !alloc_f(&I.h_proj, 16ull * kRank, "h_proj") ||
            !alloc_h(&I.noise_k, 16ull * kKVDim, "noise_k") ||
            !alloc_h(&I.noise_v, 16ull * kKVDim, "noise_v") ||
            !alloc_f(&I.part_acc, size_t(kSplits) * kBlock * kQHeads * kHeadDim, "part_acc") ||
            !alloc_f(&I.part_m, size_t(kSplits) * kBlock * kQHeads, "part_m") ||
            !alloc_f(&I.part_l, size_t(kSplits) * kBlock * kQHeads, "part_l") ||
            !alloc_u(&I.h_sign, 15ull * kScreenWords, "h_sign") ||
            !alloc_f(&I.screen_scores, 15ull * kScreenChunk * kScreenChunks, "screen_scores") ||
            !alloc_i(&I.cand_ids, 15ull * kTopK, "cand_ids") ||
            !alloc_f(&I.cand_vals, 15ull * kTopK, "cand_vals") ||
            !alloc_f(&I.cand_unary, 15ull * kTopK, "cand_unary") ||
            !alloc_i(&I.cand_big_ids, 15ull * kCandTopK, "cand_big_ids") ||
            !alloc_f(&I.cand_big_unary, 15ull * kCandTopK, "cand_big_unary")) {
            last_error_ = err;
            return false;
        }
        I.scratch_bytes = sb;
        I.info.scratch_bytes = sb;
        // M6 Rank 5: default internal FP64-precomputed RoPE table (4096 rows =
        // 2 MiB) for standalone use; the target engine overrides this with its
        // shared zero-VRAM table via set_rope_table() before capture_graph().
        if (I.rope_cos == nullptr) {
            if (!I.rope_tab.init(4096, &err)) {
                last_error_ = err;
                return false;
            }
            I.rope_cos = I.rope_tab.cos_dev;
            I.rope_sin = I.rope_tab.sin_dev;
            I.rope_max_pos = I.rope_tab.max_pos;
            I.rope_shared = false;
        }
        if (cudaMalloc(reinterpret_cast<void**>(&I.pos_dev), sizeof(int)) != cudaSuccess ||
            cudaHostAlloc(reinterpret_cast<void**>(&I.pos_host_pin), sizeof(int),
                          cudaHostAllocPortable) != cudaSuccess) {
            err = "dflash: pos allocation failed";
            last_error_ = err;
            return false;
        }
        *I.pos_host_pin = 0;
        if (cudaHostAlloc(reinterpret_cast<void**>(&I.host_tokens16_pin),
                          16 * sizeof(uint32_t), cudaHostAllocPortable) != cudaSuccess) {
            err = "dflash: host token pin failed";
            last_error_ = err;
            return false;
        }
        std::memset(I.host_tokens16_pin, 0, 16 * sizeof(uint32_t));
    }
    I.info.tensor_count = int(f.tensors().size());
    if (const char* e = std::getenv("MG_DFLASH_ROPE_ADJ")) I.dbg_rope_adj = std::atoi(e) != 0;
    if (const char* e = std::getenv("MG_DFLASH_EMBED_NORM")) I.dbg_embed_norm = std::atoi(e) != 0;
    if (const char* e = std::getenv("MG_DFLASH_CONV_BEFORE_NORM"))
        I.dbg_conv_before_norm = std::atoi(e) != 0;
    if (const char* e = std::getenv("MG_DFLASH_NO_PREP"))
        I.dbg_no_prep = std::atoi(e) != 0;
    if (const char* e = std::getenv("MG_DFLASH_NO_FINISH"))
        I.dbg_no_finish = std::atoi(e) != 0;
    if (const char* e = std::getenv("MG_DFLASH_GAMMA_DIRECT"))
        I.dbg_gamma_direct = std::atoi(e);
    if (const char* e = std::getenv("MG_DFLASH_QK_CENTERED"))
        I.dbg_qk_centered = std::atoi(e) != 0;
    if (const char* e = std::getenv("MG_DFLASH_BASE_PLUS1"))
        I.dbg_base_plus1 = std::atoi(e);
    if (const char* e = std::getenv("MG_DFLASH_BASE_SWAP"))
        I.dbg_base_swap = std::atoi(e) != 0;
    if (const char* e = std::getenv("MG_DFLASH_DYN_LAYOUT"))
        I.dbg_dyn_layout = std::atoi(e);
    if (const char* e = std::getenv("MG_DFLASH_CAUSAL_NOISE"))
        I.dbg_causal_noise = std::atoi(e) != 0;
    if (const char* e = std::getenv("MG_DFLASH_NO_CTX"))
        I.dbg_no_ctx = std::atoi(e) != 0;
    if (const char* e = std::getenv("MG_DFLASH_NO_GRAPH"))
        I.dbg_no_graph = std::atoi(e) != 0;
    if (const char* e = std::getenv("MG_DFLASH_LAYER_DEBUG"))
        I.dbg_layer_debug = std::atoi(e) != 0;
    if (const char* e = std::getenv("MG_DFLASH_PROF")) I.dbg_prof = std::atoi(e) != 0;
    if (const char* e = std::getenv("MG_DFLASH_HOSTPROF"))
        I.dbg_hostprof = std::atoi(e) != 0;
    if (const char* e = std::getenv("MG_DFLASH_FC_REV"))
        I.dbg_fc_rev = std::atoi(e) != 0;
    if (I.dbg_fc_rev) {
        if (cudaMalloc(reinterpret_cast<void**>(&I.dbg_fc_in),
                       size_t(16) * size_t(kFcIn) * sizeof(float)) != cudaSuccess) {
            err = "dflash: dbg_fc_in alloc failed";
            last_error_ = err;
            return false;
        }
    }
    if (const char* e = std::getenv("MG_DFLASH_DEBUG")) I.dbg_print = std::atoi(e) != 0;
    I.info.load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    I.loaded = true;
    return true;
}

bool MgDFlashEngine::load(const std::string& gguf_path) {
    std::string err;
    if (!load(gguf_path, err)) {
        last_error_ = err;
        return false;
    }
    return true;
}

bool MgDFlashEngine::Impl::build_screen_from_shared(cudaStream_t stream, std::string& err) {
    if (head_soa == nullptr || head_vocab != kV || head_k != kH) {
        err = "dflash: attach_shared_embed_and_head requires IQ4_XS SoA head [202048,6656]";
        return false;
    }
    const size_t screen_words_total = size_t(kV) * size_t(kScreenWords);
    screen_bytes = 0;
    if (!dev_alloc<uint32_t>(&screen_bits, screen_words_total, screen_bytes, err,
                             "screen_bits"))
        return false;
    if (!dev_alloc<float>(&head_row_scale, size_t(kV), screen_bytes, err, "head_row_scale"))
        return false;
    info.gpu_screen_bytes = screen_bytes;
    if (cudaMemsetAsync(head_row_scale, 0, size_t(kV) * sizeof(float), stream) != cudaSuccess) {
        err = "dflash: memset row_scale failed";
        return false;
    }
    const int row_tiles = (kV + kHeadTileRows - 1) / kHeadTileRows;
    dim3 grid(row_tiles, kHeadChunks);
    build_screen_kernel<<<grid, 256, 0, stream>>>(head_soa, kV, kH, screen_bits,
                                                  head_row_scale);
    row_scale_finalize_kernel<<<(kV + 255) / 256, 256, 0, stream>>>(
        head_row_scale, kV, 1.0f / float(kH));
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        err = "dflash: build screen sync failed";
        return false;
    }
    return true;
}

bool MgDFlashEngine::attach_shared_embed_and_head(const uint16_t* embed_bf16_host,
                                                  const uint8_t* head_soa_dev,
                                                  int64_t head_vocab, int64_t head_k,
                                                  cudaStream_t stream, std::string& err) {
    last_error_.clear();
    if (!impl_ || !impl_->loaded) {
        err = "dflash: load() must be called before attach_shared_embed_and_head()";
        last_error_ = err;
        return false;
    }
    Impl& I = *impl_;
    if (embed_bf16_host == nullptr) {
        err = "dflash: host embedding pointer is null";
        last_error_ = err;
        return false;
    }
    if (head_soa_dev == nullptr || head_vocab != kV || head_k != kH) {
        err = "dflash: invalid shared lm_head SoA attachment (expected [202048,6656] IQ4_XS)";
        last_error_ = err;
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    I.embed_host = embed_bf16_host;
    I.head_vocab = head_vocab;
    I.head_k = head_k;
    I.head_soa = head_soa_dev;
    if (!I.build_screen_from_shared(stream, err)) {
        last_error_ = err;
        return false;
    }
    // Anchor + mask embedding device buffers + pinned staging.
    if (cudaMalloc(reinterpret_cast<void**>(&I.anchor_dev), size_t(kH) * sizeof(float)) !=
            cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&I.mask_dev), size_t(kH) * sizeof(float)) !=
            cudaSuccess ||
        cudaHostAlloc(reinterpret_cast<void**>(&I.anchor_host_pin), size_t(kH) * sizeof(float),
                      cudaHostAllocPortable) != cudaSuccess) {
        err = "dflash: anchor/mask embedding allocation failed";
        last_error_ = err;
        return false;
    }
    std::vector<float> mask_row(static_cast<size_t>(kH));
    const uint16_t* mrow = embed_bf16_host + size_t(kMaskTok) * size_t(kH);
    for (int i = 0; i < kH; ++i) mask_row[size_t(i)] = host_bf16_to_f32(mrow[i]);
    if (I.dbg_embed_norm) {
        double ss = 0.0;
        for (int i = 0; i < kH; ++i) ss += double(mask_row[size_t(i)]) * double(mask_row[size_t(i)]);
        const float inv = float(1.0 / std::sqrt(ss / double(kH) + double(kEps)));
        for (int i = 0; i < kH; ++i) mask_row[size_t(i)] *= inv;
    }
    if (cudaMemcpyAsync(I.mask_dev, mask_row.data(), size_t(kH) * sizeof(float),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        err = "dflash: mask embedding copy failed";
        last_error_ = err;
        return false;
    }
    if (cudaHostAlloc(reinterpret_cast<void**>(&I.host_hproj), 15ull * kRank * sizeof(float),
                      cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc(reinterpret_cast<void**>(&I.host_cand_ids),
                      15ull * kTopK * sizeof(int32_t), cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc(reinterpret_cast<void**>(&I.host_cand_unary),
                      15ull * kTopK * sizeof(float), cudaHostAllocPortable) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&I.token_dev_stage), 16 * sizeof(uint32_t)) !=
            cudaSuccess) {
        err = "dflash: pinned output staging allocation failed";
        last_error_ = err;
        return false;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        err = "dflash: attach sync failed";
        last_error_ = err;
        return false;
    }
    I.attached = true;
    I.info.attach_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

// ---------------------------------------------------------------------------
// GPU launch body: initial block -> 5 layers -> final norm -> selector_hidden
// -> screen scores -> topK -> exact candidate unary -> pinned D2H.
// Uses only fixed device buffers and pos_dev/anchor_dev so it is capturable.
// ---------------------------------------------------------------------------
bool MgDFlashEngine::Impl::launch_backbone_head(cudaStream_t stream, std::string& err) {
    cudaEvent_t pev[24] = {};
    if (dbg_prof) {
        for (int i = 0; i < 24; ++i) cudaEventCreate(&pev[i]);
        cudaEventRecord(pev[18], stream);
    }
    auto mark = [&](int i) {
        if (dbg_prof) cudaEventRecord(pev[i], stream);
    };
    init_x_kernel<<<(16 * kH + 255) / 256, 256, 0, stream>>>(anchor_dev, mask_dev, x);
    for (int l = 0; l < kLayers; ++l) {
        const LayerGpu& L = layers[l];
        uint16_t* kring_l = k_ring + size_t(l) * kSwa * kKVDim;
        uint16_t* vring_l = v_ring + size_t(l) * kSwa * kKVDim;
        if (l == 0) mark(0);
        // ---- attention ----
        const int gamma_layer = dbg_gamma_direct & 1;
        if (!dbg_conv_before_norm) {
            center_norm_kernel<<<kBlock, 256, 0, stream>>>(x, L.attn_norm, kBlock, kH,
                                                           gamma_layer, hn);
            launch_f16_gemm16(L.attn_conv_proj, kConvProj, kH, kBlock, hn, dyn, stream);
            conv_prep_kernel<<<kBlock, 256, 0, stream>>>(hn, L.attn_conv_base, dyn,
                                                         dbg_base_plus1, dbg_base_swap,
                                                         dbg_dyn_layout, xconv);
        } else {
            launch_f16_gemm16(L.attn_conv_proj, kConvProj, kH, kBlock, x, dyn, stream);
            conv_prep_kernel<<<kBlock, 256, 0, stream>>>(x, L.attn_conv_base, dyn,
                                                         dbg_base_plus1, dbg_base_swap,
                                                         dbg_dyn_layout, xconv);
            center_norm_kernel<<<kBlock, 256, 0, stream>>>(xconv, L.attn_norm, kBlock, kH,
                                                           gamma_layer, hn);
        }
        const float* sub_in =
            dbg_no_prep ? hn : (dbg_conv_before_norm ? hn : xconv);
        if (l == 0) mark(1);
        dfast::launch_q4k_gemm16_multi_fast(L.q, L.k, L.v, kQDim, kKVDim, kKVDim, kH,
                                            kBlock, sub_in, qraw, kraw, vraw, stream);
        if (l == 0) mark(2);
        head_norm_gain_kernel<<<(kBlock * kQHeads + 7) / 8, 256, 0, stream>>>(
            qraw, L.attn_q_norm, qraw, kBlock * kQHeads, dbg_qk_centered);
        head_norm_gain_kernel<<<(kBlock * kKVHeads + 7) / 8, 256, 0, stream>>>(
            kraw, L.attn_k_norm, kraw, kBlock * kKVHeads, dbg_qk_centered);
        dfast::rope_neox_f64tab_kernel<<<(kBlock * kQHeads + 7) / 8, 256, 0, stream>>>(
            qraw, kBlock * kQHeads, kQHeads, rope_cos, rope_sin, rope_max_pos, pos_dev,
            dbg_rope_adj);
        dfast::rope_neox_f64tab_kernel<<<(kBlock * kKVHeads + 7) / 8, 256, 0, stream>>>(
            kraw, kBlock * kKVHeads, kKVHeads, rope_cos, rope_sin, rope_max_pos, pos_dev,
            dbg_rope_adj);
        f32_to_f16_kernel<<<(kBlock * kKVDim + 255) / 256, 256, 0, stream>>>(
            kraw, noise_k, kBlock * kKVDim);
        f32_to_f16_kernel<<<(kBlock * kKVDim + 255) / 256, 256, 0, stream>>>(
            vraw, noise_v, kBlock * kKVDim);
        if (l == 0) mark(3);
        dim3 agrid(kSplits, kKVHeads, 2);
        attn_split_kernel<<<agrid, 256, 0, stream>>>(
            qraw, kring_l, vring_l, noise_k, noise_v, pos_dev, part_acc, part_m, part_l,
            (dbg_causal_noise ? 1 : 0) | (dbg_no_ctx ? 2 : 0));
        dim3 cgrid(kBlock, kKVHeads);
        attn_combine_kernel<<<cgrid, 128, 0, stream>>>(part_acc, part_m, part_l, attn_out);
        if (l == 0) mark(4);
        if (dbg_layer_debug && l == 0) {
            cudaStreamSynchronize(stream);
            static int once = 0;
            if (once == 0) {
                once = 1;
                auto rms_of = [&](const float* ptr, size_t n) {
                    std::vector<float> h(n);
                    cudaMemcpy(h.data(), ptr, n * sizeof(float), cudaMemcpyDeviceToHost);
                    double ss = 0.0;
                    for (float v : h) ss += double(v) * v;
                    return std::sqrt(ss / double(n));
                };
                std::fprintf(stderr,
                             "[layer-debug] hn=%.3f dyn=%.3f xconv=%.3f kraw=%.3f "
                             "vraw=%.3f attn=%.3f proj=%.3f\n",
                             rms_of(hn, size_t(kBlock) * kH),
                             rms_of(dyn, size_t(kBlock) * kConvProj),
                             rms_of(xconv, size_t(kBlock) * kH),
                             rms_of(kraw, size_t(kBlock) * kKVDim),
                             rms_of(vraw, size_t(kBlock) * kKVDim),
                             rms_of(attn_out, size_t(kBlock) * kQDim),
                             rms_of(proj_out, size_t(kBlock) * kH));
                {
                    auto cos_sim = [&](const float* ptr, int stride, int t0, int t1,
                                       int n) {
                        std::vector<float> a(n), b(n);
                        cudaMemcpy(a.data(), ptr + size_t(t0) * stride, n * sizeof(float),
                                   cudaMemcpyDeviceToHost);
                        cudaMemcpy(b.data(), ptr + size_t(t1) * stride, n * sizeof(float),
                                   cudaMemcpyDeviceToHost);
                        double ab = 0.0, aa = 0.0, bb = 0.0;
                        for (int i = 0; i < n; ++i) {
                            ab += double(a[size_t(i)]) * b[size_t(i)];
                            aa += double(a[size_t(i)]) * a[size_t(i)];
                            bb += double(b[size_t(i)]) * b[size_t(i)];
                        }
                        return ab / std::sqrt((aa * bb) + 1e-30);
                    };
                    std::fprintf(stderr,
                                 "[layer-debug] cos q(t1,t2)=%.4f attn(t0,t1)=%.4f "
                                 "attn(t1,t2)=%.4f attn(t2,t3)=%.4f\n",
                                 cos_sim(qraw, kQDim, 1, 2, kQDim),
                                 cos_sim(attn_out, kQDim, 0, 1, kQDim),
                                 cos_sim(attn_out, kQDim, 1, 2, kQDim),
                                 cos_sim(attn_out, kQDim, 2, 3, kQDim));
                }
                {
                    // CPU reference attention for token t=1, head qh=0 (kv head 0).
                    const int t = 1;
                    const int qh = 0;
                    std::vector<float> qrow(kHeadDim);
                    cudaMemcpy(qrow.data(), qraw + size_t(t) * kQDim + qh * kHeadDim,
                               kHeadDim * sizeof(float), cudaMemcpyDeviceToHost);
                    std::vector<uint16_t> nk(size_t(kBlock) * kKVDim);
                    std::vector<uint16_t> nv(size_t(kBlock) * kKVDim);
                    cudaMemcpy(nk.data(), noise_k, nk.size() * sizeof(uint16_t),
                               cudaMemcpyDeviceToHost);
                    cudaMemcpy(nv.data(), noise_v, nv.size() * sizeof(uint16_t),
                               cudaMemcpyDeviceToHost);
                    std::vector<uint16_t> ck(size_t(kSwa) * kKVDim);
                    std::vector<uint16_t> cv(size_t(kSwa) * kKVDim);
                    cudaMemcpy(ck.data(), k_ring, ck.size() * sizeof(uint16_t),
                               cudaMemcpyDeviceToHost);
                    cudaMemcpy(cv.data(), v_ring, cv.size() * sizeof(uint16_t),
                               cudaMemcpyDeviceToHost);
                    auto h2f = [](uint16_t u) {
                        const __half hh = *reinterpret_cast<const __half*>(&u);
                        return __half2float(hh);
                    };
                    auto dot_key = [&](const uint16_t* krow) {
                        double dot = 0.0;
                        for (int d = 0; d < kHeadDim; ++d)
                            dot += double(qrow[size_t(d)]) * double(h2f(krow[d]));
                        return dot * double(kAttnScale);
                    };
                    std::vector<std::pair<double, int>> scores;
                    // context keys 0..pos_ctx-1 (use pos_dev host? assume 64 from global pos)
                    int pos_now = 0;
                    cudaMemcpy(&pos_now, pos_dev, sizeof(int), cudaMemcpyDeviceToHost);
                    const int ctx_n = pos_now > 0 ? pos_now : 0;
                    for (int kp = 0; kp < ctx_n; ++kp) {
                        const int slot = kp & (kSwa - 1);
                        scores.push_back({dot_key(ck.data() + size_t(slot) * kKVDim), kp});
                    }
                    for (int kp = 0; kp < kBlock; ++kp) {
                        scores.push_back(
                            {dot_key(nk.data() + size_t(kp) * kKVDim), 100000 + kp});
                    }
                    double mx = -1e30;
                    for (auto& s : scores) mx = std::max(mx, s.first);
                    double sum = 0.0;
                    std::vector<double> o(kHeadDim, 0.0);
                    for (auto& s : scores) {
                        const double w = std::exp(s.first - mx);
                        sum += w;
                        const uint16_t* vrow =
                            s.second >= 100000
                                ? nv.data() + size_t(s.second - 100000) * kKVDim
                                : cv.data() + size_t(s.second & (kSwa - 1)) * kKVDim;
                        for (int d = 0; d < kHeadDim; ++d)
                            o[size_t(d)] += w * double(h2f(vrow[d]));
                    }
                    std::vector<float> arow(kHeadDim);
                    cudaMemcpy(arow.data(), attn_out + size_t(t) * kQDim + qh * kHeadDim,
                               kHeadDim * sizeof(float), cudaMemcpyDeviceToHost);
                    double aa = 0.0, bb = 0.0, ab = 0.0, err2 = 0.0;
                    for (int d = 0; d < kHeadDim; ++d) {
                        const double r = o[size_t(d)] / sum;
                        const double a = arow[size_t(d)];
                        aa += a * a;
                        bb += r * r;
                        ab += a * r;
                        err2 += (a - r) * (a - r);
                    }
                    std::fprintf(stderr,
                                 "[layer-debug] attn ref vs ker t1 h0: ref_rms=%.4f "
                                 "ker_rms=%.4f cos=%.5f relerr=%.5f nkeys=%zu pos=%d\n",
                                 std::sqrt(bb / kHeadDim), std::sqrt(aa / kHeadDim),
                                 ab / std::sqrt((aa * bb) + 1e-30),
                                 std::sqrt(err2 / (aa + 1e-30)), scores.size(), pos_now);
                }
                {
                    std::vector<float> h0(kH);
                    std::vector<uint16_t> wr(kH);
                    cudaMemcpy(h0.data(), hn, kH * sizeof(float),
                               cudaMemcpyDeviceToHost);
                    cudaMemcpy(wr.data(), L.attn_conv_proj, kH * sizeof(uint16_t),
                               cudaMemcpyDeviceToHost);
                    double dot = 0.0, wss = 0.0, hss = 0.0;
                    for (int k = 0; k < kH; ++k) {
                        const uint32_t u = uint32_t(wr[size_t(k)]) << 16;
                        float wv;
                        std::memcpy(&wv, &u, 4);
                        dot += double(wv) * double(h0[size_t(k)]);
                        wss += double(wv) * wv;
                        hss += double(h0[size_t(k)]) * h0[size_t(k)];
                    }
                    float got = 0.f;
                    cudaMemcpy(&got, dyn, sizeof(float), cudaMemcpyDeviceToHost);
                    std::fprintf(stderr,
                                 "[layer-debug] conv_proj row0 host dot=%.3f got=%.3f "
                                 "w_rms=%.4f h_rms=%.4f h_max=%.3f\n",
                                 dot, got, std::sqrt(wss / kH), std::sqrt(hss / kH),
                                 *std::max_element(h0.begin(), h0.end()));
                    std::vector<float> dv(size_t(kBlock) * kConvProj);
                    cudaMemcpy(dv.data(), dyn, dv.size() * sizeof(float),
                               cudaMemcpyDeviceToHost);
                    double dss = 0.0;
                    float dmn = 1e30f, dmx = -1e30f;
                    int imx = 0;
                    for (size_t i = 0; i < dv.size(); ++i) {
                        dss += double(dv[i]) * dv[i];
                        if (dv[i] < dmn) dmn = dv[i];
                        if (dv[i] > dmx) {
                            dmx = dv[i];
                            imx = int(i);
                        }
                    }
                    std::fprintf(stderr,
                                 "[layer-debug] dyn all n=%zu rms=%.3f min=%.2f max=%.2f "
                                 "at (t=%d,o=%d) first4=%.2f %.2f %.2f %.2f\n",
                                 dv.size(), std::sqrt(dss / double(dv.size())), dmn, dmx,
                                 imx / kConvProj, imx % kConvProj, dv[0], dv[1], dv[2],
                                 dv[3]);
                    {
                        const int m_t = imx / kConvProj;
                        const int m_o = imx % kConvProj;
                        std::vector<float> hm(kH);
                        std::vector<uint16_t> wm(kH);
                        cudaMemcpy(hm.data(), hn + size_t(m_t) * kH, kH * sizeof(float),
                                   cudaMemcpyDeviceToHost);
                        cudaMemcpy(wm.data(), L.attn_conv_proj + size_t(m_o) * kH,
                                   kH * sizeof(uint16_t), cudaMemcpyDeviceToHost);
                        double dot = 0.0, wss = 0.0, hss = 0.0;
                        float hmax = 0.f;
                        for (int k = 0; k < kH; ++k) {
                            const uint32_t u = uint32_t(wm[size_t(k)]) << 16;
                            float wv;
                            std::memcpy(&wv, &u, 4);
                            dot += double(wv) * double(hm[size_t(k)]);
                            wss += double(wv) * wv;
                            hss += double(hm[size_t(k)]) * hm[size_t(k)];
                            hmax = std::max(hmax, std::fabs(hm[size_t(k)]));
                        }
                        std::fprintf(stderr,
                                     "[layer-debug] max entry (t=%d,o=%d) got=%.2f hostdot=%.2f "
                                     "w_rms=%.4f h_rms=%.4f h_max=%.2f\n",
                                     m_t, m_o, dv[size_t(imx)], dot,
                                     std::sqrt(wss / kH), std::sqrt(hss / kH), hmax);
                        for (int t = 0; t < 4; ++t) {
                            cudaMemcpy(hm.data(), hn + size_t(t) * kH, kH * sizeof(float),
                                       cudaMemcpyDeviceToHost);
                            double ss = 0.0;
                            float mx = 0.f;
                            for (int k = 0; k < kH; ++k) {
                                ss += double(hm[size_t(k)]) * hm[size_t(k)];
                                mx = std::max(mx, std::fabs(hm[size_t(k)]));
                            }
                            std::fprintf(stderr, "[layer-debug] hn t%d rms=%.4f max=%.2f\n",
                                         t, std::sqrt(ss / kH), mx);
                        }
                    }
                }
            }
        }
        dfast::launch_q4k_gemm16_fast(L.o, kH, kQDim, kBlock, attn_out, proj_out, stream);
        if (dbg_no_finish) {
            res_add_kernel<<<kBlock, 256, 0, stream>>>(proj_out, x, kBlock, kH);
        } else {
            conv_finish_add_kernel<<<kBlock, 256, 0, stream>>>(
                proj_out, L.attn_conv_base, dyn, dbg_base_plus1, dbg_base_swap,
                dbg_dyn_layout, x);
        }
        if (l == 0) mark(5);
        // ---- MLP ----
        if (!dbg_conv_before_norm) {
            center_norm_kernel<<<kBlock, 256, 0, stream>>>(x, L.ffn_norm, kBlock, kH,
                                                           gamma_layer, hn);
            launch_f16_gemm16(L.ffn_conv_proj, kConvProj, kH, kBlock, hn, dyn2, stream);
            conv_prep_kernel<<<kBlock, 256, 0, stream>>>(hn, L.ffn_conv_base, dyn2,
                                                         dbg_base_plus1, dbg_base_swap,
                                                         dbg_dyn_layout, xconv);
        } else {
            launch_f16_gemm16(L.ffn_conv_proj, kConvProj, kH, kBlock, x, dyn2, stream);
            conv_prep_kernel<<<kBlock, 256, 0, stream>>>(x, L.ffn_conv_base, dyn2,
                                                         dbg_base_plus1, dbg_base_swap,
                                                         dbg_dyn_layout, xconv);
            center_norm_kernel<<<kBlock, 256, 0, stream>>>(xconv, L.ffn_norm, kBlock, kH,
                                                           gamma_layer, hn);
        }
        const float* sub_in2 =
            dbg_no_prep ? hn : (dbg_conv_before_norm ? hn : xconv);
        if (l == 0) mark(6);
        dfast::launch_q4k_gemm16_multi_fast(L.gate, L.up, nullptr, kF, kF, 0, kH, kBlock,
                                            sub_in2, gate, up, nullptr, stream);
        swiglu_kernel<<<(kBlock * kF + 255) / 256, 256, 0, stream>>>(
            gate, up, kBlock * kF, gate);
        dfast::launch_q4k_gemm16_fast(L.down, kH, kF, kBlock, gate, proj_out, stream);
        if (l == 0) mark(7);
        if (dbg_no_finish) {
            res_add_kernel<<<kBlock, 256, 0, stream>>>(proj_out, x, kBlock, kH);
        } else {
            conv_finish_add_kernel<<<kBlock, 256, 0, stream>>>(
                proj_out, L.ffn_conv_base, dyn2, dbg_base_plus1, dbg_base_swap,
                dbg_dyn_layout, x);
        }
    }
    if (dbg_prof) {
        // record layer0-end before the post-layer stages
        cudaEventRecord(pev[8], stream);
        cudaEventRecord(pev[9], stream);
    }
    // Final norm for columns 1..15 -> rows 0..14 (+ zero row 15).
    draft_final_norm_kernel<<<16, 256, 0, stream>>>(
        x, output_norm, kH, (dbg_gamma_direct >> 2) & 1, draft_hidden);
    // Selector hidden projection: [16][6656] -> [16][256] F32.
    launch_bf16_gemm16(sel_hidden, kRank, kH, 15, draft_hidden, h_proj, stream);
    mark(10);
    // Per-column sign bits.
    dim3 hgrid(15, kScreenWords);
    build_hsign_kernel<<<hgrid, 32, 0, stream>>>(draft_hidden, h_sign);
    mark(11);
    // Approximate head scores + top-16 shortlist per column.
    screen_scores_kernel<<<(kV + 15) / 16, 256, 0, stream>>>(
        screen_bits, head_row_scale, h_sign, kV, screen_scores);
    mark(12);
    dfast::launch_topk_fused_2pass(screen_scores, kV, cand_big_ids, cand_big_unary,
                                   stream);
    mark(13);
    mark(14);
    // Exact raw unary logits for the <= 512 screen candidates per column from
    // the shared SoA head, then exact top-16 per column for the selector path.
    head_exact_unary_kernel<<<(15 * kCandTopK + 7) / 8, 256, 0, stream>>>(
        head_soa, draft_hidden, cand_big_ids, cand_big_unary);
    mark(15);
    topk_exact_kernel<<<15, 256, 0, stream>>>(cand_big_ids, cand_big_unary, cand_ids,
                                              cand_unary);
    mark(16);
    // Compact D2H staging (capturable because destinations are pinned).
    if (cudaMemcpyAsync(host_hproj, h_proj, 15ull * kRank * sizeof(float),
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaMemcpyAsync(host_cand_ids, cand_ids, 15ull * kTopK * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaMemcpyAsync(host_cand_unary, cand_unary, 15ull * kTopK * sizeof(float),
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        err = "dflash: compact D2H copies failed";
        return false;
    }
    if (dbg_prof) {
        mark(17);
        cudaStreamSynchronize(stream);
        float ms[24] = {};
        for (int i = 1; i < 18; ++i) {
            if (pev[i - 1] != nullptr && pev[i] != nullptr)
                cudaEventElapsedTime(&ms[i], pev[i - 1], pev[i]);
        }
        float total = 0.f;
        cudaEventElapsedTime(&total, pev[18], pev[17]);
        std::fprintf(stderr,
                     "[df-prof] total=%.2f norm+conv=%.2f qkv=%.2f qknorm+rope=%.2f attn=%.2f "
                     "o+fin=%.2f ffnconv=%.2f ffgate+up+down=%.2f l0end=%.2f layers1-4=%.2f "
                     "postnorm+hproj=%.2f hsign=%.2f screen=%.2f toppart=%.2f topmerge=%.2f "
                     "exactunary=%.2f topkexact=%.2f d2h=%.2f\n",
                     total, ms[1], ms[2], ms[3], ms[4], ms[5], ms[6], ms[7], ms[8], ms[9],
                     ms[10], ms[11], ms[12], ms[13], ms[14], ms[15], ms[16], ms[17]);
        for (int i = 0; i < 24; ++i) cudaEventDestroy(pev[i]);
    }
    return true;
}

bool MgDFlashEngine::Impl::commit_taps_device(const float* d_taps, int T, int pos0,
                                              cudaStream_t stream, std::string& err) {
    if (!loaded) {
        err = "dflash: not loaded";
        return false;
    }
    if (T <= 0 || T > 16 || pos0 < 0) {
        err = "dflash: commit_target_hidden expects 1<=T<=16 and pos0>=0";
        return false;
    }
    // fc: [T][33280] -> [T][6656] Q4_K MMA (padded to 16 columns internally).
    const float* fc_in = d_taps;
    if (dbg_fc_rev && dbg_fc_in) {
        const size_t total = size_t(T) * size_t(kFcIn);
        const int blocks = int((total + 255) / 256);
        fc_rev_kernel<<<blocks, 256, 0, stream>>>(d_taps, dbg_fc_in, T, 1);
        fc_in = dbg_fc_in;
    }
    dfast::launch_q4k_gemm16_fast(fc_w, kH, kFcIn, T, fc_in, fc_out, stream);
    center_norm_kernel<<<T, 256, 0, stream>>>(fc_out, enc_out_norm, T, kH,
                                              (dbg_gamma_direct >> 1) & 1, ctx_hidden);
    static const bool ctx_dbg = []() {
        const char* e = std::getenv("MG_DFLASH_CTXDEBUG");
        return e && std::atoi(e) != 0;
    }();
    if (ctx_dbg) {
        cudaStreamSynchronize(stream);
        std::vector<float> h(size_t(T) * kH);
        cudaMemcpy(h.data(), fc_out, h.size() * sizeof(float), cudaMemcpyDeviceToHost);
        double ss = 0.0;
        for (float v : h) ss += double(v) * v;
        std::fprintf(stderr, "[ctx-debug] fc_out rms=%.5f\n", std::sqrt(ss / double(h.size())));
        cudaMemcpy(h.data(), ctx_hidden, h.size() * sizeof(float), cudaMemcpyDeviceToHost);
        ss = 0.0;
        for (float v : h) ss += double(v) * v;
        std::fprintf(stderr, "[ctx-debug] ctx_hidden rms=%.5f\n",
                     std::sqrt(ss / double(h.size())));
    }
    for (int l = 0; l < kLayers; ++l) {
        const LayerGpu& L = layers[l];
        dfast::launch_q4k_gemm16_fast(L.k, kKVDim, kH, T, ctx_hidden, ctx_k_tmp, stream);
        dfast::launch_q4k_gemm16_fast(L.v, kKVDim, kH, T, ctx_hidden, ctx_v_tmp, stream);
        uint16_t* kring_l = k_ring + size_t(l) * kSwa * kKVDim;
        uint16_t* vring_l = v_ring + size_t(l) * kSwa * kKVDim;
        dfast::ctx_kv_store_f64tab_kernel<<<(T * kKVHeads + 3) / 4, 128, 0, stream>>>(
            ctx_k_tmp, ctx_v_tmp, L.attn_k_norm, rope_cos, rope_sin, rope_max_pos, kring_l,
            vring_l, pos0, T, dbg_rope_adj, dbg_qk_centered);
        if (ctx_dbg && l == 0) {
            cudaStreamSynchronize(stream);
            std::vector<float> kv(size_t(T) * kKVDim);
            cudaMemcpy(kv.data(), ctx_k_tmp, kv.size() * sizeof(float),
                       cudaMemcpyDeviceToHost);
            double ss = 0.0;
            for (float v : kv) ss += double(v) * v;
            std::fprintf(stderr, "[ctx-debug] L0 k_tmp rms=%.5f\n",
                         std::sqrt(ss / double(kv.size())));
            std::vector<uint16_t> hk(size_t(T) * kKVDim);
            cudaMemcpy(hk.data(), kring_l, hk.size() * sizeof(uint16_t),
                       cudaMemcpyDeviceToHost);
            ss = 0.0;
            for (uint16_t u : hk) {
                const float v = __half2float(*reinterpret_cast<const __half*>(&u));
                ss += double(v) * v;
            }
            std::fprintf(stderr, "[ctx-debug] L0 k_ring[r0..] rms=%.5f\n",
                         std::sqrt(ss / double(hk.size())));
        }
    }
    return true;
}

bool MgDFlashEngine::commit_target_hidden(const float* d_taps_5, int T, int pos0,
                                          cudaStream_t stream, std::string& err) {
    last_error_.clear();
    if (!impl_ || !impl_->attached) {
        err = "dflash: engine not loaded/attached";
        last_error_ = err;
        return false;
    }
    if (d_taps_5 == nullptr) {
        err = "dflash: null target hidden pointer";
        last_error_ = err;
        return false;
    }
    if (!impl_->commit_taps_device(d_taps_5, T, pos0, stream, err)) {
        last_error_ = err;
        return false;
    }
    return true;
}

bool MgDFlashEngine::capture_graph(cudaStream_t stream, std::string& err) {
    last_error_.clear();
    if (!impl_ || !impl_->loaded || !impl_->attached) {
        err = "dflash: capture_graph requires load() and attach_shared_embed_and_head()";
        last_error_ = err;
        return false;
    }
    Impl& I = *impl_;
    if (I.graph_exec) {
        cudaGraphExecDestroy(I.graph_exec);
        I.graph_exec = nullptr;
    }
    if (I.dbg_no_graph) {
        I.graph_ready = true;
        return true;
    }
    // Warm up all backbone/head kernels once outside capture (lazy module load
    // and first-touch buffers) and establish a valid pos/anchor state.
    *I.pos_host_pin = 0;
    if (cudaMemcpyAsync(I.pos_dev, I.pos_host_pin, sizeof(int), cudaMemcpyHostToDevice,
                        stream) != cudaSuccess ||
        cudaMemsetAsync(I.anchor_dev, 0, size_t(kH) * sizeof(float), stream) != cudaSuccess) {
        err = "dflash: pre-capture state init failed";
        last_error_ = err;
        return false;
    }
    {
        std::string werr;
        if (!I.launch_backbone_head(stream, werr)) {
            err = "dflash: pre-capture warmup failed: " + werr;
            last_error_ = err;
            return false;
        }
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        err = "dflash: pre-capture sync failed";
        last_error_ = err;
        return false;
    }
    cudaGraph_t graph = nullptr;
    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "dflash: cudaStreamBeginCapture failed";
        last_error_ = err;
        return false;
    }
    if (!I.launch_backbone_head(stream, err)) {
        cudaStreamEndCapture(stream, &graph);
        if (graph) cudaGraphDestroy(graph);
        last_error_ = err;
        return false;
    }
    if (cudaStreamEndCapture(stream, &graph) != cudaSuccess || graph == nullptr) {
        err = "dflash: cudaStreamEndCapture failed";
        last_error_ = err;
        return false;
    }
    cudaGraphExec_t exec = nullptr;
    cudaError_t ce = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    cudaGraphDestroy(graph);
    if (ce != cudaSuccess || exec == nullptr) {
        err = std::string("dflash: cudaGraphInstantiate failed: ") + cudaGetErrorString(ce);
        last_error_ = err;
        return false;
    }
    I.graph_exec = exec;
    I.capture_stream = stream;
    I.graph_ready = true;
    return true;
}

bool MgDFlashEngine::graph_captured() const {
    return impl_ && impl_->graph_ready && impl_->graph_exec != nullptr;
}

bool MgDFlashEngine::set_rope_table(const float* cos_dev, const float* sin_dev, int rows,
                                    std::string& err) {
    last_error_.clear();
    if (!impl_ || !impl_->loaded) {
        err = "dflash: set_rope_table requires load()";
        last_error_ = err;
        return false;
    }
    if (rows <= 0) {
        err = "dflash: set_rope_table rows must be > 0";
        last_error_ = err;
        return false;
    }
    Impl& I = *impl_;
    if (I.graph_ready && (I.graph_exec != nullptr)) {
        err = "dflash: set_rope_table must be called before capture_graph";
        last_error_ = err;
        return false;
    }
    if (cos_dev != nullptr && sin_dev != nullptr) {
        // Share the target engine's table by pointer (0 extra VRAM).
        I.rope_tab.free();
        I.rope_cos = cos_dev;
        I.rope_sin = sin_dev;
        I.rope_max_pos = rows;
        I.rope_shared = true;
        return true;
    }
    if (!I.rope_tab.init(rows, &err)) {
        last_error_ = err;
        return false;
    }
    I.rope_cos = I.rope_tab.cos_dev;
    I.rope_sin = I.rope_tab.sin_dev;
    I.rope_max_pos = I.rope_tab.max_pos;
    I.rope_shared = false;
    return true;
}

bool MgDFlashEngine::draft_step(const float* d_target_hidden_5, int last_token_id, int pos,
                                uint32_t* d_draft_tokens_16, cudaStream_t stream,
                                std::string& err, MgDFlashSampling* sampling) {
    last_error_.clear();
    if (!impl_ || !impl_->loaded || !impl_->attached) {
        err = "dflash: draft_step requires load() + attach_shared_embed_and_head()";
        last_error_ = err;
        return false;
    }
    if (d_draft_tokens_16 == nullptr) {
        err = "dflash: null output token pointer";
        last_error_ = err;
        return false;
    }
    if (last_token_id < 0 || last_token_id >= kV) {
        err = "dflash: last_token_id out of vocab";
        last_error_ = err;
        return false;
    }
    Impl& I = *impl_;
    using HpClock = std::chrono::steady_clock;
    const bool hp = I.dbg_hostprof != 0;
    HpClock::time_point ht0{}, ht1{}, ht2{}, ht3{}, ht4{}, ht5{}, ht6{};
    if (hp) ht0 = HpClock::now();
    // 1. Optional commit of the newest verified target-hidden features [5][H]
    //    at absolute position pos-1.
    if (d_target_hidden_5 != nullptr) {
        if (pos <= 0) {
            err = "dflash: draft_step with target hidden at pos=0 is invalid";
            last_error_ = err;
            return false;
        }
        if (!I.commit_taps_device(d_target_hidden_5, 1, pos - 1, stream, err)) {
            last_error_ = err;
            return false;
        }
    }
    // 2. Anchor embedding: host raw-BF16 -> F32 -> pinned -> device.
    const uint16_t* erow = I.embed_host + size_t(last_token_id) * size_t(kH);
#if defined(__AVX2__)
    for (int i = 0; i < kH; i += 8) {
        const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(erow + i));
        const __m256 v = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b), 16));
        _mm256_storeu_ps(I.anchor_host_pin + i, v);
    }
#else
    for (int i = 0; i < kH; ++i) I.anchor_host_pin[i] = host_bf16_to_f32(erow[i]);
#endif
    if (I.dbg_embed_norm) {
        double ss = 0.0;
        for (int i = 0; i < kH; ++i) {
            const double v = I.anchor_host_pin[i];
            ss += v * v;
        }
        const float inv = float(1.0 / std::sqrt(ss / double(kH) + double(kEps)));
        for (int i = 0; i < kH; ++i) I.anchor_host_pin[i] *= inv;
    }
    if (hp) ht1 = HpClock::now();
    *I.pos_host_pin = pos;
    if (cudaMemcpyAsync(I.anchor_dev, I.anchor_host_pin, size_t(kH) * sizeof(float),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(I.pos_dev, I.pos_host_pin, sizeof(int), cudaMemcpyHostToDevice,
                        stream) != cudaSuccess) {
        err = "dflash: anchor/pos H2D copy failed";
        last_error_ = err;
        return false;
    }
    if (hp) ht2 = HpClock::now();
    // 3. GPU draft body (graph replay when captured).
    if (I.graph_exec) {
        if (cudaGraphLaunch(I.graph_exec, stream) != cudaSuccess) {
            err = "dflash: cudaGraphLaunch failed";
            last_error_ = err;
            return false;
        }
    } else {
        if (!I.launch_backbone_head(stream, err)) {
            last_error_ = err;
            return false;
        }
    }
    if (hp) ht3 = HpClock::now();
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        err = "dflash: draft stream sync failed";
        last_error_ = err;
        return false;
    }
    if (hp) ht4 = HpClock::now();
    // 4. CPU sequential selector walk over 15 columns (pinned codebooks).
    // Greedy sampling==nullptr keeps the exact M7 argmax chain; stochastic
    // sampling draws each column from its top-16 distribution and writes q
    // into draft_probs_host for exact p/q verification in MgSpecRunner.
    uint32_t out15[15];
    selector_chain_host(I.pred_cb, I.succ_cb, uint32_t(last_token_id), I.host_cand_ids,
                        I.host_cand_unary, I.host_hproj, out15, sampling,
                        I.draft_q_probs_host);
    for (int i = 0; i < 15; ++i) {
        I.last_tokens_host[i] = out15[i];
        I.host_tokens16_pin[i] = out15[i];
    }
    I.host_tokens16_pin[15] = 0u;
    if (hp) ht5 = HpClock::now();
    if (I.dbg_print) {
        std::fprintf(stderr,
                     "[dflash-debug] pos=%d anchor=%d drafts:", pos, last_token_id);
        for (int i = 0; i < 15; ++i) std::fprintf(stderr, " %u", out15[i]);
        {
            std::vector<uint16_t> kr(static_cast<size_t>(kKVDim), uint16_t(0));
            cudaMemcpy(kr.data(), I.k_ring, kr.size() * sizeof(uint16_t),
                       cudaMemcpyDeviceToHost);
            double ss = 0.0;
            int nz = 0;
            for (uint16_t h : kr) {
                const float v = __half2float(*reinterpret_cast<const __half*>(&h));
                ss += double(v) * double(v);
                if (h & 0x7FFFu) nz++;
            }
            std::fprintf(stderr, "[dflash-debug] ctx K slot0 rms=%.4f nz=%d/%d\n",
                         std::sqrt(ss / double(kKVDim)), nz, kKVDim);
        }
        std::fprintf(stderr, "\n[dflash-debug] col top1:");
        for (int c = 0; c < 15; ++c) {
            std::fprintf(stderr, " %d(%.1f)", I.host_cand_ids[c * kTopK],
                         I.host_cand_unary[c * kTopK]);
        }
        std::fprintf(stderr, "\n[dflash-debug] col0 cands/unary:");
        for (int k = 0; k < 6; ++k) {
            std::fprintf(stderr, " (%d:%.4f)", I.host_cand_ids[k], I.host_cand_unary[k]);
        }
        float hp0 = 0.f, hp1 = 0.f;
        for (int r = 0; r < kRank; ++r) {
            hp0 += I.host_hproj[r] * I.host_hproj[r];
            hp1 += I.host_hproj[kRank + r] * I.host_hproj[kRank + r];
        }
        std::fprintf(stderr, " hproj_norms=[%.4f %.4f]\n", std::sqrt(hp0), std::sqrt(hp1));
        if (!I.dbg_printed && I.head_soa) {
            I.dbg_printed = 1;
            if (!I.dbg_scores) {
                cudaMalloc(reinterpret_cast<void**>(&I.dbg_scores), size_t(kV) * sizeof(float));
                cudaMalloc(reinterpret_cast<void**>(&I.dbg_pvals),
                           size_t(kScreenPartial) * sizeof(float));
                cudaMalloc(reinterpret_cast<void**>(&I.dbg_pids),
                           size_t(kScreenPartial) * sizeof(int32_t));
                cudaMalloc(reinterpret_cast<void**>(&I.dbg_ids),
                           size_t(kCandTopK) * sizeof(int32_t));
                cudaMalloc(reinterpret_cast<void**>(&I.dbg_vals),
                           size_t(kCandTopK) * sizeof(float));
                cudaMalloc(reinterpret_cast<void**>(&I.dbg16_ids),
                           size_t(kTopK) * sizeof(int32_t));
                cudaMalloc(reinterpret_cast<void**>(&I.dbg16_vals),
                           size_t(kTopK) * sizeof(float));
            }
            debug_exact_unary_all_kernel<<<(kV + 7) / 8, 256, 0, stream>>>(
                I.head_soa, I.draft_hidden, kV, I.dbg_scores);
            topk_partial_kernel<<<dim3(kScreenChunks, 1), 256, 0, stream>>>(
                I.dbg_scores, kV, I.dbg_pvals, I.dbg_pids);
            topk_merge_kernel<<<1, 256, 0, stream>>>(I.dbg_pvals, I.dbg_pids, I.dbg_ids,
                                                     I.dbg_vals);
            topk_exact_kernel<<<1, 256, 0, stream>>>(I.dbg_ids, I.dbg_vals, I.dbg16_ids,
                                                     I.dbg16_vals);
            cudaStreamSynchronize(stream);
            int32_t ids[kTopK];
            float vals[kTopK];
            cudaMemcpy(ids, I.dbg16_ids, sizeof(ids), cudaMemcpyDeviceToHost);
            cudaMemcpy(vals, I.dbg16_vals, sizeof(vals), cudaMemcpyDeviceToHost);
            std::fprintf(stderr, "[dflash-debug] exact full-vocab top16 col0:");
            for (int k = 0; k < kTopK; ++k) std::fprintf(stderr, " (%d:%.3f)", ids[k], vals[k]);
            std::fprintf(stderr, "\n[dflash-debug] shortlist col0:");
            for (int k = 0; k < kTopK; ++k) {
                std::fprintf(stderr, " (%d:%.3f)", I.host_cand_ids[k], I.host_cand_unary[k]);
            }
            int overlap = 0;
            for (int k = 0; k < kTopK; ++k) {
                for (int q = 0; q < kTopK; ++q) {
                    if (I.host_cand_ids[k] == ids[q]) overlap++;
                }
            }
            std::fprintf(stderr, " overlap=%d/16\n", overlap);
            {
                std::vector<float> sc(static_cast<size_t>(kV));
                cudaMemcpy(sc.data(), I.screen_scores, sc.size() * sizeof(float),
                           cudaMemcpyDeviceToHost);
                int ranks[kTopK];
                for (int k = 0; k < kTopK; ++k) {
                    int rk = 0;
                    const float th = sc[size_t(ids[k])];
                    for (int r = 0; r < kV; ++r)
                        if (sc[size_t(r)] > th) rk++;
                    ranks[k] = rk;
                }
                std::fprintf(stderr, "[dflash-debug] exact top16 screen ranks:");
                for (int k = 0; k < kTopK; ++k) std::fprintf(stderr, " %d", ranks[k]);
                std::fprintf(stderr, "\n");
            }
        }
    }
    if (cudaMemcpyAsync(d_draft_tokens_16, I.host_tokens16_pin, 16 * sizeof(uint32_t),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        err = "dflash: token H2D copy failed";
        last_error_ = err;
        return false;
    }
    if (hp) {
        ht6 = HpClock::now();
        auto dms = [](HpClock::time_point a, HpClock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        static double acc[7] = {};
        static int cnt = 0;
        acc[0] += dms(ht0, ht1);
        acc[1] += dms(ht1, ht2);
        acc[2] += dms(ht2, ht3);
        acc[3] += dms(ht3, ht4);
        acc[4] += dms(ht4, ht5);
        acc[5] += dms(ht5, ht6);
        acc[6] += dms(ht0, ht6);
        ++cnt;
        if (cnt <= 4 || (cnt & 15) == 0) {
            const double n = double(cnt);
            std::fprintf(stderr,
                         "[df-hostprof] n=%d graph=%d emb=%.3f h2d=%.3f launch=%.3f "
                         "sync=%.3f selector=%.3f tokH2D=%.3f total=%.3f ms\n",
                         cnt, I.graph_exec != nullptr ? 1 : 0, acc[0] / n, acc[1] / n,
                         acc[2] / n, acc[3] / n, acc[4] / n, acc[5] / n, acc[6] / n);
        }
    }
    return true;
}

bool MgDFlashEngine::draft_step_host(const float* d_target_hidden_5, int last_token_id, int pos,
                                     uint32_t out_tokens_15[15], cudaStream_t stream,
                                     std::string& err, MgDFlashSampling* sampling) {
    // Persistent device staging buffer: no per-round cudaMalloc/cudaFree (an
    // implicit device sync) and no D2H round-trip (the selector tokens are
    // already on the host after draft_step()'s stream sync).
    if (!impl_ || impl_->token_dev_stage == nullptr) {
        err = "dflash: draft_step_host requires loaded engine";
        last_error_ = err;
        return false;
    }
    Impl& I = *impl_;
    const bool ok = draft_step(d_target_hidden_5, last_token_id, pos, I.token_dev_stage,
                               stream, err, sampling);
    if (ok) {
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            err = "dflash: draft_step_host sync failed";
            last_error_ = err;
            return false;
        }
        for (int i = 0; i < 15; ++i) out_tokens_15[i] = I.last_tokens_host[i];
    }
    if (!ok) last_error_ = err;
    return ok;
}

bool MgDFlashEngine::reset_context(cudaStream_t stream, std::string& err) {
    last_error_.clear();
    if (!impl_ || !impl_->loaded) {
        err = "dflash: reset_context requires load()";
        last_error_ = err;
        return false;
    }
    Impl& I = *impl_;
    if (cudaMemsetAsync(I.k_ring, 0, size_t(I.ring_bytes), stream) != cudaSuccess ||
        cudaMemsetAsync(I.v_ring, 0, size_t(I.ring_bytes), stream) != cudaSuccess) {
        err = "dflash: reset_context memset failed";
        last_error_ = err;
        return false;
    }
    return true;
}

const uint32_t* MgDFlashEngine::last_draft_tokens_host() const {
    return impl_ ? impl_->last_tokens_host : nullptr;
}

const double* MgDFlashEngine::last_draft_probs_host() const {
    return impl_ ? impl_->draft_q_probs_host : nullptr;
}

const int32_t* MgDFlashEngine::last_draft_cand_ids_host() const {
    return impl_ ? impl_->host_cand_ids : nullptr;
}

size_t MgDFlashEngine::context_ring_elems() const {
    if (!impl_ || impl_->ring_bytes == 0) return 0;
    return 2u * size_t(impl_->ring_bytes / sizeof(uint16_t));
}

bool MgDFlashEngine::snapshot_context(uint16_t* dst_pinned, size_t elems,
                                      cudaStream_t stream, std::string& err) {
    last_error_.clear();
    if (!impl_ || !impl_->loaded || impl_->k_ring == nullptr || impl_->v_ring == nullptr) {
        err = "dflash: snapshot_context requires loaded engine";
        last_error_ = err;
        return false;
    }
    Impl& I = *impl_;
    const size_t per = size_t(I.ring_bytes / sizeof(uint16_t));
    if (dst_pinned == nullptr || elems < 2u * per) {
        err = "dflash: snapshot_context invalid host buffer";
        last_error_ = err;
        return false;
    }
    cudaError_t e = cudaMemcpyAsync(dst_pinned, I.k_ring, size_t(I.ring_bytes),
                                    cudaMemcpyDeviceToHost, stream);
    if (e == cudaSuccess)
        e = cudaMemcpyAsync(dst_pinned + per, I.v_ring, size_t(I.ring_bytes),
                            cudaMemcpyDeviceToHost, stream);
    if (e == cudaSuccess) e = cudaStreamSynchronize(stream);
    if (e != cudaSuccess) {
        err = std::string("dflash: snapshot_context failed: ") + cudaGetErrorString(e);
        last_error_ = err;
        return false;
    }
    return true;
}

bool MgDFlashEngine::restore_context(const uint16_t* src_pinned, size_t elems,
                                     cudaStream_t stream, std::string& err) {
    last_error_.clear();
    if (!impl_ || !impl_->loaded || impl_->k_ring == nullptr || impl_->v_ring == nullptr) {
        err = "dflash: restore_context requires loaded engine";
        last_error_ = err;
        return false;
    }
    Impl& I = *impl_;
    const size_t per = size_t(I.ring_bytes / sizeof(uint16_t));
    if (src_pinned == nullptr || elems < 2u * per) {
        err = "dflash: restore_context invalid snapshot buffer";
        last_error_ = err;
        return false;
    }
    cudaError_t e = cudaMemcpyAsync(I.k_ring, src_pinned, size_t(I.ring_bytes),
                                    cudaMemcpyHostToDevice, stream);
    if (e == cudaSuccess)
        e = cudaMemcpyAsync(I.v_ring, src_pinned + per, size_t(I.ring_bytes),
                            cudaMemcpyHostToDevice, stream);
    if (e == cudaSuccess) e = cudaStreamSynchronize(stream);
    if (e != cudaSuccess) {
        err = std::string("dflash: restore_context failed: ") + cudaGetErrorString(e);
        last_error_ = err;
        return false;
    }
    return true;
}

const MgDFlashInfo& MgDFlashEngine::info() const {
    static const MgDFlashInfo empty;
    return impl_ ? impl_->info : empty;
}

const std::string& MgDFlashEngine::last_error() const { return last_error_; }

MgDFlashEngine::MgDFlashEngine() : impl_(new Impl()) {}
MgDFlashEngine::~MgDFlashEngine() = default;

}  // namespace df
}  // namespace mg
